from __future__ import annotations

import json
import os

import lightning as pl
import torch
import torchaudio
from ema_pytorch import EMA

from scripts.moss_audio_tokenizer_flow.models import MossAudioTokenizerFlow


class MossAudioTokenizerFlowTrainingWrapper(pl.LightningModule):
    def __init__(
        self,
        model: MossAudioTokenizerFlow,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        use_ema: bool = True,
        ema_beta: float = 0.9999,
        ema_update_after_step: int = 1000,
        ema_update_every: int = 1,
        refresh_dataset_every: int = 10000,
        warmup_steps: int = 0,
    ):
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.use_ema = use_ema
        self.refresh_dataset_every = refresh_dataset_every
        self.warmup_steps = max(int(warmup_steps), 0)
        if use_ema:
            self.ema = EMA(
                self.model,
                beta=ema_beta,
                update_after_step=ema_update_after_step,
                update_every=ema_update_every,
            )

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.warmup_steps <= 0:
            return optimizer

        def lr_lambda(step: int) -> float:
            return min(float(step + 1) / float(self.warmup_steps), 1.0)

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }

    def training_step(self, batch, batch_idx):
        clean = batch["clean"]
        coarse = batch["coarse"]
        loss = self.model.flow_matching_loss(clean, coarse)
        self.log("loss", loss, prog_bar=True, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        clean = batch["clean"]
        coarse = batch["coarse"]
        loss = self.model.flow_matching_loss(clean, coarse)
        self.log("val_loss", loss, prog_bar=True, on_step=False, on_epoch=True, sync_dist=True)
        return loss

    def on_train_batch_end(self, outputs, batch, batch_idx):
        if self.trainer.optimizers:
            lr = self.trainer.optimizers[0].param_groups[0]["lr"]
            self.log("lr", lr, prog_bar=True, on_step=True, on_epoch=False, sync_dist=True)
        if self.use_ema:
            self.ema.update()
        if self.refresh_dataset_every and self.global_step > 0 and self.global_step % self.refresh_dataset_every == 0:
            dataset = getattr(self.trainer.datamodule, "dataset", None)
            if hasattr(dataset, "refresh_filenames"):
                dataset.refresh_filenames()

    def export_model(self, path: str, export_ema: bool = True) -> None:
        model = self.ema.ema_model if export_ema and self.use_ema else self.model
        torch.save({"state_dict": model.state_dict()}, path)


class MossAudioTokenizerFlowDemoCallback(pl.Callback):
    def __init__(
        self,
        demo_dir: str,
        demo_every: int = 1000,
        demo_num: int = 2,
        sample_rate: int = 48000,
        inference_steps: int = 32,
        demo_first: bool = True,
    ):
        self.demo_dir = demo_dir
        self.demo_every = demo_every
        self.demo_num = demo_num
        self.sample_rate = sample_rate
        self.inference_steps = inference_steps
        self.demo_first = demo_first
        self.last_step = -1
        self._demo_first_done = False

    @staticmethod
    def _pick_demo_items(batch, demo_num: int):
        clean = batch.get("clean")
        coarse = batch.get("coarse")
        if not isinstance(clean, torch.Tensor) or not isinstance(coarse, torch.Tensor):
            return []
        if clean.dim() != 3 or coarse.dim() != 3:
            raise ValueError(
                f"Expected batch clean/coarse to have shape (B,C,T), got {tuple(clean.shape)} and {tuple(coarse.shape)}"
            )
        count = min(int(clean.shape[0]), int(coarse.shape[0]), int(demo_num))
        demo_items = []
        ids = batch.get("id")
        clean_paths = batch.get("clean_path")
        coarse_paths = batch.get("coarse_path")
        crop_indices = batch.get("crop_index")
        batch_item_indices = batch.get("batch_item_index")
        for i in range(count):
            demo_items.append(
                {
                    "clean": clean[i].detach(),
                    "coarse": coarse[i].detach(),
                    "id": ids[i] if ids is not None else "",
                    "clean_path": clean_paths[i] if clean_paths is not None else "",
                    "coarse_path": coarse_paths[i] if coarse_paths is not None else "",
                    "crop_index": int(crop_indices[i]) if crop_indices is not None else -1,
                    "batch_item_index": int(batch_item_indices[i]) if batch_item_indices is not None else i,
                }
            )
        return demo_items


    @torch.no_grad()
    def on_train_batch_end(self, trainer, module, outputs, batch, batch_idx):
        if trainer.global_step == self.last_step:
            return
        step = trainer.global_step
        # Lightning typically reports global_step==1 after the first optimizer step (not 0);
        # ``demo_first`` must run on that step, not only when step % demo_every == 0.
        do_first = self.demo_first and not self._demo_first_done and step in (0, 1)
        do_periodic = step > 0 and step % self.demo_every == 0
        if not do_first and not do_periodic:
            return
        if do_first:
            self._demo_first_done = True
        self.last_step = step
        os.makedirs(self.demo_dir, exist_ok=True)
        model = module.ema.ema_model if module.use_ema else module.model
        was_training = model.training
        model.eval()
        demo_items = self._pick_demo_items(batch, self.demo_num)
        if not demo_items:
            if was_training:
                model.train()
            return
        coarse = torch.stack([item["coarse"] for item in demo_items], dim=0).to(module.device)
        clean = torch.stack([item["clean"] for item in demo_items], dim=0).to(module.device)
        enhanced = model.enhance(coarse, steps=self.inference_steps)
        for i in range(enhanced.shape[0]):
            audio = torch.cat([coarse[i], enhanced[i], clean[i]], dim=-1).detach().cpu().float()
            stem = f"step_{trainer.global_step:08d}_{i}_coarse_enhanced_clean"
            wav_path = os.path.join(self.demo_dir, f"{stem}.wav")
            torchaudio.save(wav_path, audio, self.sample_rate)
            meta = {
                "global_step": int(trainer.global_step),
                "demo_index": int(i),
                "batch_item_index": int(demo_items[i]["batch_item_index"]),
                "crop_index": int(demo_items[i]["crop_index"]),
                "id": demo_items[i]["id"],
                "clean_path": demo_items[i]["clean_path"],
                "coarse_path": demo_items[i]["coarse_path"],
                "sample_rate": int(self.sample_rate),
                "segment_num_samples": int(coarse[i].shape[-1]),
            }
            json_path = os.path.join(self.demo_dir, f"{stem}.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False, indent=2)
                f.write("\n")
        if was_training:
            model.train()
