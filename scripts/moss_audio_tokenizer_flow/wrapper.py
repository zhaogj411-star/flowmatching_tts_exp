from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torchaudio
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from ema_pytorch import EMA
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import LinearLR, SequentialLR
from tqdm.auto import tqdm

from scripts.moss_audio_tokenizer_flow.models import MossAudioTokenizerFlow


def _to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=True)
    return dict(value)


def _flatten_tracker_config(value: Any, prefix: str = "") -> dict[str, int | float | str | bool | torch.Tensor]:
    if isinstance(value, DictConfig):
        value = OmegaConf.to_container(value, resolve=True)
    if isinstance(value, dict):
        flat = {}
        for key, item in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            flat.update(_flatten_tracker_config(item, next_prefix))
        return flat
    if isinstance(value, (int, float, str, bool, torch.Tensor)):
        return {prefix: value}
    if value is None:
        return {prefix: "null"}
    try:
        return {prefix: json.dumps(value, ensure_ascii=False)}
    except TypeError:
        return {prefix: str(value)}


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _elapsed_since(start: float, device: torch.device) -> float:
    _sync_if_cuda(device)
    return time.perf_counter() - start


def _distributed_startup_message(accelerator: Accelerator) -> str:
    env_keys = ("WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    env = ", ".join(f"{key}={os.environ.get(key, '<unset>')}" for key in env_keys)
    return (
        "Accelerate distributed state: "
        f"num_processes={accelerator.num_processes}, "
        f"process_index={accelerator.process_index}, "
        f"local_process_index={accelerator.local_process_index}, "
        f"distributed_type={accelerator.distributed_type}; "
        f"env: {env}"
    )


def _grad_norm(parameters, norm_type: float = 2.0, device: torch.device | None = None) -> torch.Tensor:
    grad_norms = [param.grad.detach().float().norm(norm_type) for param in parameters if param.grad is not None]
    if not grad_norms:
        return torch.zeros((), device=device)
    return torch.stack(grad_norms).norm(norm_type)


def _as_float(value: Any) -> float:
    if torch.is_tensor(value):
        return float(value.detach().float().cpu().item())
    if value is None:
        return 0.0
    return float(value)


def _batch_size_stats(accelerator: Accelerator, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    local_size = torch.tensor(float(batch["clean"].shape[0]), device=accelerator.device)
    gathered_sizes = accelerator.gather(local_size.reshape(1)).float()
    return {
        "batch/local_size": local_size,
        "batch/avg_size": gathered_sizes.mean(),
    }


def _waveform_pair_stats(clean: torch.Tensor, coarse: torch.Tensor) -> dict[str, torch.Tensor]:
    clean_f = clean.detach().float()
    coarse_f = coarse.detach().float()
    diff = clean_f - coarse_f
    return {
        "audio/clean_mean": clean_f.mean(),
        "audio/clean_std": clean_f.std(unbiased=False),
        "audio/coarse_mean": coarse_f.mean(),
        "audio/coarse_std": coarse_f.std(unbiased=False),
        "audio/coarse_clean_l1": diff.abs().mean(),
        "audio/coarse_clean_rms": diff.pow(2).mean().sqrt(),
    }


def _format_count(value: int) -> str:
    if value >= 1_000_000_000:
        return f"{value / 1_000_000_000:.3f}B"
    return f"{value / 1_000_000:.3f}M"


def _format_bytes(value: int) -> str:
    units = ("B", "KiB", "MiB", "GiB", "TiB")
    size = float(value)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TiB"


def _model_parameter_info(model: torch.nn.Module) -> dict[str, Any]:
    params = list(model.parameters())
    buffers = list(model.buffers())
    total_params = sum(param.numel() for param in params)
    trainable_params = sum(param.numel() for param in params if param.requires_grad)
    total_param_bytes = sum(param.numel() * param.element_size() for param in params)
    trainable_param_bytes = sum(param.numel() * param.element_size() for param in params if param.requires_grad)
    buffer_bytes = sum(buffer.numel() * buffer.element_size() for buffer in buffers)
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": total_params - trainable_params,
        "total_params_readable": _format_count(total_params),
        "trainable_params_readable": _format_count(trainable_params),
        "total_param_bytes": total_param_bytes,
        "trainable_param_bytes": trainable_param_bytes,
        "buffer_bytes": buffer_bytes,
        "model_state_bytes": total_param_bytes + buffer_bytes,
        "total_param_size_readable": _format_bytes(total_param_bytes),
        "trainable_param_size_readable": _format_bytes(trainable_param_bytes),
        "buffer_size_readable": _format_bytes(buffer_bytes),
        "model_state_size_readable": _format_bytes(total_param_bytes + buffer_bytes),
    }


def _clean_state_dict_keys(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    prefixes = ("module.", "model.", "_orig_mod.", "ema.ema_model.")
    for key, value in state_dict.items():
        new_key = key
        changed = True
        while changed:
            changed = False
            for prefix in prefixes:
                if new_key.startswith(prefix):
                    new_key = new_key[len(prefix) :]
                    changed = True
        cleaned[new_key] = value
    return cleaned


class MossAudioTokenizerFlowTrainingWrapper:
    """Accelerate trainer used by scripts/train.py.

    The name intentionally matches the old Lightning wrapper target so older
    configs can switch trainer backends without changing the class path.
    """

    def __init__(
        self,
        model: MossAudioTokenizerFlow,
        output_dir: str | os.PathLike[str],
        project_name: str = "moss_audio_tokenizer_flow",
        trainer_cfg: dict[str, Any] | DictConfig | None = None,
        logger_cfg: dict[str, Any] | DictConfig | None = None,
        checkpoint_every_n_train_steps: int = 5000,
        resume_from_ckpt: str | None = None,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.0,
        num_warmup_updates: int | None = None,
        warmup_steps: int | None = None,
        use_lr_decay: bool = True,
        fused_adamw: bool = False,
        use_ema: bool = True,
        ema_beta: float = 0.9999,
        ema_update_after_step: int = 1000,
        ema_update_every: int = 1,
        ema_include_online_model: bool = False,
        refresh_dataset_every: int = 0,
        log_samples: bool = True,
        sample: dict[str, Any] | DictConfig | None = None,
        **_: Any,
    ) -> None:
        self.model = model
        self.output_dir = Path(output_dir)
        self.project_name = project_name
        self.trainer_cfg = _to_dict(trainer_cfg)
        self.logger_cfg = _to_dict(logger_cfg)
        self.checkpoint_every_n_train_steps = int(checkpoint_every_n_train_steps)
        self.resume_from_ckpt = resume_from_ckpt
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        if num_warmup_updates is None:
            num_warmup_updates = warmup_steps or 0
        self.num_warmup_updates = max(int(num_warmup_updates), 0)
        self.use_lr_decay = bool(use_lr_decay)
        self.fused_adamw = bool(fused_adamw)
        self.use_ema = bool(use_ema)
        self.ema_kwargs = {
            "beta": ema_beta,
            "update_after_step": ema_update_after_step,
            "update_every": ema_update_every,
            "include_online_model": ema_include_online_model,
        }
        self.refresh_dataset_every = max(int(refresh_dataset_every), 0)
        self.log_samples = bool(log_samples)
        self.sample_cfg = _to_dict(sample)
        self.ema: EMA | None = None
        self._sampled_first = False

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    def _accelerator(self) -> Accelerator:
        precision = str(self.trainer_cfg.get("precision", "16-mixed"))
        mixed_precision = {"16-mixed": "fp16", "bf16-mixed": "bf16"}.get(precision, precision)
        if mixed_precision in {"32", "32-true", "none", "null"}:
            mixed_precision = "no"

        log_with = []
        if self.logger_cfg.get("wandb", {}).get("enabled", True):
            log_with.append("wandb")
            if self.logger_cfg.get("wandb", {}).get("offline", False):
                os.environ.setdefault("WANDB_MODE", "offline")
        if self.logger_cfg.get("tensorboard", {}).get("enabled", True):
            log_with.append("tensorboard")

        ddp_kwargs = DistributedDataParallelKwargs(
            find_unused_parameters=bool(self.trainer_cfg.get("find_unused_parameters", False))
        )
        return Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=int(self.trainer_cfg.get("accumulate_grad_batches", 1)),
            log_with=log_with or None,
            project_dir=str(self.output_dir),
            kwargs_handlers=[ddp_kwargs],
        )

    def _init_trackers(self, accelerator: Accelerator, cfg: DictConfig | None) -> None:
        if not accelerator.log_with:
            return
        wandb_cfg = self.logger_cfg.get("wandb", {})
        init_kwargs = {}
        if wandb_cfg.get("enabled", True):
            wandb_kwargs = {
                "name": wandb_cfg.get("name"),
                "tags": wandb_cfg.get("tags"),
                "id": wandb_cfg.get("id"),
                "resume": "allow" if wandb_cfg.get("id") else None,
                "dir": wandb_cfg.get("save_dir") or str(self.output_dir),
            }
            init_kwargs["wandb"] = {key: value for key, value in wandb_kwargs.items() if value is not None}
        accelerator.init_trackers(self.project_name, config=None, init_kwargs=init_kwargs)
        config = _flatten_tracker_config(cfg) if cfg is not None else {}
        if accelerator.is_main_process and wandb_cfg.get("enabled", True) and config:
            try:
                import wandb

                if wandb.run is not None:
                    wandb.config.update(config, allow_val_change=True)
            except ImportError:
                pass

    def _configure_optimizer(self, accelerator: Accelerator):
        trainable_params = [param for param in self.model.parameters() if param.requires_grad]
        adamw_kwargs = {"lr": self.learning_rate, "weight_decay": self.weight_decay}
        gradient_clip_val = self.trainer_cfg.get("gradient_clip_val")
        amp_clip = accelerator.mixed_precision == "fp16" and gradient_clip_val is not None and gradient_clip_val > 0
        if self.fused_adamw and torch.cuda.is_available() and not amp_clip:
            adamw_kwargs["fused"] = True
        return torch.optim.AdamW(trainable_params, **adamw_kwargs)

    def _configure_scheduler(self, accelerator: Accelerator, optimizer, train_dataloader):
        if not self.use_lr_decay:
            return None
        max_steps = int(self.trainer_cfg.get("max_steps", -1) or -1)
        if max_steps > 0:
            total_steps = max_steps
        else:
            max_epochs = int(self.trainer_cfg.get("max_epochs", 1) or 1)
            grad_accum = int(self.trainer_cfg.get("accumulate_grad_batches", 1) or 1)
            total_steps = math.ceil(len(train_dataloader) / grad_accum) * max_epochs
        if total_steps <= 1:
            return None
        warmup_steps = min(self.num_warmup_updates * accelerator.num_processes, max(total_steps - 1, 0))
        decay_steps = max(total_steps - warmup_steps, 1)
        schedulers = []
        milestones = []
        if warmup_steps > 0:
            schedulers.append(LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps))
            milestones.append(warmup_steps)
        schedulers.append(LinearLR(optimizer, start_factor=1.0, end_factor=1e-8, total_iters=decay_steps))
        if len(schedulers) == 1:
            return schedulers[0]
        return SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)

    def _make_ema(self, model: torch.nn.Module) -> EMA | None:
        if not self.use_ema:
            return None
        ema = EMA(model, **self.ema_kwargs)
        ema.to(next(model.parameters()).device)
        return ema

    def _log_model_info(self, accelerator: Accelerator, model: torch.nn.Module) -> None:
        info = _model_parameter_info(model)
        accelerator.print(
            "Model parameters: "
            f"total={info['total_params_readable']} ({info['total_params']:,}), "
            f"trainable={info['trainable_params_readable']} ({info['trainable_params']:,}), "
            f"state_size={info['model_state_size_readable']}"
        )
        if not accelerator.is_main_process:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with (self.output_dir / "model_info.json").open("w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)

    def _checkpoint_payload(self, accelerator: Accelerator, model, optimizer, scheduler, epoch: int, global_step: int):
        payload = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": accelerator.get_state_dict(model),
            "optimizer_state_dict": optimizer.state_dict(),
        }
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if self.ema is not None:
            payload["ema_model_state_dict"] = self.ema.ema_model.state_dict()
        return payload

    def _save_checkpoint(
        self,
        accelerator: Accelerator,
        model,
        optimizer,
        scheduler,
        epoch: int,
        global_step: int,
        *,
        last: bool = False,
    ) -> None:
        if not accelerator.is_main_process:
            return
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        filename = "last.pt" if last else f"update_{global_step}.pt"
        payload = self._checkpoint_payload(accelerator, model, optimizer, scheduler, epoch, global_step)
        accelerator.save(payload, self.checkpoint_dir / filename)

    def _load_checkpoint(self, accelerator: Accelerator, model, optimizer, scheduler) -> tuple[int, int]:
        if not self.resume_from_ckpt:
            return 0, 0
        checkpoint = torch.load(self.resume_from_ckpt, map_location="cpu", weights_only=False)
        state_dict = (
            checkpoint.get("model_state_dict")
            or checkpoint.get("ema_model_state_dict")
            or checkpoint.get("state_dict")
            or checkpoint.get("module")
            or checkpoint
        )
        accelerator.unwrap_model(model).load_state_dict(_clean_state_dict_keys(state_dict), strict=False)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if self.ema is not None and "ema_model_state_dict" in checkpoint:
            self.ema.ema_model.load_state_dict(_clean_state_dict_keys(checkpoint["ema_model_state_dict"]), strict=False)
        return int(checkpoint.get("epoch", 0)), int(checkpoint.get("global_step", 0))

    def _train_step(self, model, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        device = next(model.parameters()).device
        clean = batch["clean"].to(device=device, dtype=torch.float32, non_blocking=True)
        coarse = batch["coarse"].to(device=device, dtype=torch.float32, non_blocking=True)
        _sync_if_cuda(device)
        start = time.perf_counter()
        output = model(clean, coarse, return_metrics=True)
        forward_sec = _elapsed_since(start, device)
        if isinstance(output, tuple):
            loss, model_metrics = output
        else:
            loss, model_metrics = output, {}
        metrics = _waveform_pair_stats(clean, coarse)
        metrics.update(model_metrics)
        metrics["time/model_forward_sec"] = torch.tensor(forward_sec, device=device)
        return loss, metrics

    @torch.no_grad()
    def _save_samples(self, accelerator: Accelerator, model, batch: dict[str, Any], global_step: int) -> None:
        if not self.log_samples or not accelerator.is_main_process:
            return
        sample_every = int(self.sample_cfg.get("sample_every", self.checkpoint_every_n_train_steps))
        sample_first = bool(self.sample_cfg.get("sample_first", True))
        do_first = sample_first and not self._sampled_first and global_step in (0, 1)
        do_periodic = sample_every > 0 and global_step > 0 and global_step % sample_every == 0
        if not do_first and not do_periodic:
            return
        self._sampled_first = True

        sample_dir = Path(self.sample_cfg.get("sample_dir", self.output_dir / "samples"))
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_num = int(self.sample_cfg.get("sample_num", 2))
        steps = int(self.sample_cfg.get("steps", 32))
        sample_rate = int(self.sample_cfg.get("sample_rate", getattr(accelerator.unwrap_model(model), "sample_rate", 48000)))

        sample_model = self.ema.ema_model if self.ema is not None else accelerator.unwrap_model(model)
        was_training = sample_model.training
        sample_model.eval()
        try:
            coarse = batch["coarse"][:sample_num].to(accelerator.device, dtype=torch.float32)
            clean = batch["clean"][:sample_num].to(accelerator.device, dtype=torch.float32)
            enhanced = sample_model.enhance(coarse, steps=steps, progress=False)
            ids = batch.get("id", [""] * int(coarse.shape[0]))
            clean_paths = batch.get("clean_path", [""] * int(coarse.shape[0]))
            coarse_paths = batch.get("coarse_path", [""] * int(coarse.shape[0]))
            crop_indices = batch.get("crop_index")
            batch_item_indices = batch.get("batch_item_index")
            for i in range(int(enhanced.shape[0])):
                audio = torch.cat([coarse[i], enhanced[i], clean[i]], dim=-1).detach().cpu().float()
                stem = f"step_{global_step:08d}_{i}_coarse_enhanced_clean"
                wav_path = sample_dir / f"{stem}.wav"
                torchaudio.save(str(wav_path), audio.clamp(-1.0, 1.0), sample_rate)
                meta = {
                    "global_step": int(global_step),
                    "demo_index": int(i),
                    "id": ids[i] if isinstance(ids, list) else "",
                    "clean_path": clean_paths[i] if isinstance(clean_paths, list) else "",
                    "coarse_path": coarse_paths[i] if isinstance(coarse_paths, list) else "",
                    "crop_index": int(crop_indices[i]) if torch.is_tensor(crop_indices) else -1,
                    "batch_item_index": int(batch_item_indices[i]) if torch.is_tensor(batch_item_indices) else i,
                    "sample_rate": sample_rate,
                    "segment_num_samples": int(coarse[i].shape[-1]),
                    "layout": "coarse | enhanced | clean",
                }
                with (sample_dir / f"{stem}.json").open("w", encoding="utf-8") as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2)
                    f.write("\n")
        finally:
            if was_training:
                sample_model.train()

    def _maybe_refresh_dataset(self, datamodule, global_step: int) -> None:
        if self.refresh_dataset_every <= 0 or global_step <= 0 or global_step % self.refresh_dataset_every != 0:
            return
        dataset = getattr(datamodule, "dataset", None)
        if hasattr(dataset, "refresh_filenames"):
            dataset.refresh_filenames()

    def train(self, datamodule, cfg: DictConfig | None = None) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if cfg is not None:
            OmegaConf.save(cfg, self.output_dir / "train_config.yaml")

        accelerator = self._accelerator()
        self._init_trackers(accelerator, cfg)
        self._log_model_info(accelerator, self.model)

        train_dataloader = datamodule.train_dataloader()
        optimizer = self._configure_optimizer(accelerator)
        self.model, optimizer = accelerator.prepare(self.model, optimizer)
        scheduler = self._configure_scheduler(accelerator, optimizer, train_dataloader)
        if scheduler is None:
            train_dataloader = accelerator.prepare(train_dataloader)
        else:
            train_dataloader, scheduler = accelerator.prepare(train_dataloader, scheduler)

        self.ema = self._make_ema(accelerator.unwrap_model(self.model))
        start_epoch, global_step = self._load_checkpoint(accelerator, self.model, optimizer, scheduler)

        max_epochs = int(self.trainer_cfg.get("max_epochs", 1))
        max_steps = int(self.trainer_cfg.get("max_steps", -1) or -1)
        log_every_n_steps = int(self.trainer_cfg.get("log_every_n_steps", 10))
        gradient_clip_val = self.trainer_cfg.get("gradient_clip_val")

        accelerator.print(_distributed_startup_message(accelerator))
        accelerator.print(f"Starting MOSS flow Accelerate training with {accelerator.num_processes} process(es).")
        for epoch in range(start_epoch, max_epochs):
            sampler = getattr(train_dataloader, "sampler", None)
            if hasattr(sampler, "set_epoch"):
                sampler.set_epoch(epoch)

            progress = tqdm(
                train_dataloader,
                disable=not accelerator.is_local_main_process,
                desc=f"Epoch {epoch + 1}/{max_epochs}",
            )
            self.model.train()
            for batch in progress:
                iter_device = next(self.model.parameters()).device
                _sync_if_cuda(iter_device)
                iter_start = time.perf_counter()
                with accelerator.accumulate(self.model):
                    loss, stats = self._train_step(self.model, batch)
                    accelerator.backward(loss)

                    grad_norm = torch.zeros((), device=accelerator.device)
                    grad_norm_clipped = torch.zeros((), device=accelerator.device)
                    if accelerator.sync_gradients:
                        if gradient_clip_val is not None and gradient_clip_val > 0:
                            grad_norm = accelerator.clip_grad_norm_(self.model.parameters(), float(gradient_clip_val))
                            grad_norm_clipped = _grad_norm(self.model.parameters(), device=accelerator.device)
                        else:
                            accelerator.unscale_gradients(optimizer)
                            grad_norm = _grad_norm(self.model.parameters(), device=accelerator.device)
                            grad_norm_clipped = grad_norm

                    optimizer.step()
                    if scheduler is not None:
                        scheduler.step()
                    optimizer.zero_grad()

                stats["time/iter_sec"] = torch.tensor(_elapsed_since(iter_start, iter_device), device=iter_device)

                if accelerator.sync_gradients:
                    global_step += 1
                    if self.ema is not None:
                        self.ema.update()
                    self._maybe_refresh_dataset(datamodule, global_step)

                    metrics = {
                        "loss": _as_float(loss),
                        "lr": optimizer.param_groups[0]["lr"],
                        "gradnorm/before_clip": _as_float(grad_norm),
                        "gradnorm/after_clip": _as_float(grad_norm_clipped),
                        **{key: _as_float(value) for key, value in _batch_size_stats(accelerator, batch).items()},
                        **{key: _as_float(value) for key, value in stats.items()},
                    }
                    if global_step % log_every_n_steps == 0:
                        accelerator.log(metrics, step=global_step)
                    progress.set_postfix(
                        loss=f"{metrics['loss']:.4f}",
                        bridge=f"{metrics.get('flow/source_target_mse', 0.0):.4f}",
                        step=global_step,
                    )

                    should_checkpoint = (
                        self.checkpoint_every_n_train_steps > 0
                        and global_step % self.checkpoint_every_n_train_steps == 0
                    )
                    if should_checkpoint:
                        self._save_checkpoint(accelerator, self.model, optimizer, scheduler, epoch, global_step)
                    self._save_samples(accelerator, self.model, batch, global_step)

                    if max_steps > 0 and global_step >= max_steps:
                        self._save_checkpoint(accelerator, self.model, optimizer, scheduler, epoch, global_step, last=True)
                        accelerator.end_training()
                        return

            self._save_checkpoint(accelerator, self.model, optimizer, scheduler, epoch + 1, global_step, last=True)

        accelerator.end_training()


class MossAudioTokenizerFlowDemoCallback:
    """Compatibility shim for old configs.

    Sampling is now configured under ``wrapper.sample`` because training no
    longer uses Lightning callbacks.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
