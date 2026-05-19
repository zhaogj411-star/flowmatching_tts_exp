from __future__ import annotations

import csv
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs, DistributedType, FullyShardedDataParallelPlugin
from ema_pytorch import EMA
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import ConstantLR, LinearLR, SequentialLR
from tqdm.auto import tqdm

from scripts.f5_tts.model.cfm import CFM
from scripts.f5_tts.representations.audio import MelAudioCodec


def _to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=True)
    return dict(value)


def _raw_optimizer(optimizer):
    return getattr(optimizer, "optimizer", optimizer)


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
        serialized = json.dumps(value, ensure_ascii=False)
    except TypeError:
        serialized = str(value)
    return {prefix: serialized}


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _elapsed_since(start: float, device: torch.device) -> float:
    _sync_if_cuda(device)
    return time.perf_counter() - start


def _clear_cuda_cache(device: torch.device | str | None = None) -> None:
    gc.collect()
    if not torch.cuda.is_available():
        return
    if device is None:
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        return
    device = torch.device(device)
    if device.type != "cuda":
        return
    _sync_if_cuda(device)
    with torch.cuda.device(device):
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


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


def _is_tensorboard_backup(path: Path) -> bool:
    name = path.name
    return name.startswith(".") or name.endswith(".bak") or ".bak." in name or name.endswith(".tmp")


def _tensorboard_event_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(path for path in root.rglob("events.out.tfevents.*") if path.is_file() and not _is_tensorboard_backup(path))


def _backup_path(path: Path) -> Path:
    backup = path.with_name(f"{path.name}.bak")
    if not backup.exists():
        return backup
    stamp = int(time.time())
    index = 0
    while True:
        candidate = path.with_name(f"{path.name}.bak.{stamp}.{index}")
        if not candidate.exists():
            return candidate
        index += 1


def _truncate_tensorboard_event_file(path: Path, max_step: int) -> tuple[int, int, int | None]:
    from tensorboard.backend.event_processing.event_file_loader import EventFileLoader
    from tensorboard.summary.writer.record_writer import RecordWriter

    kept_events = []
    dropped = 0
    max_seen: int | None = None
    for event in EventFileLoader(str(path)).Load():
        event_step = int(event.step)
        max_seen = event_step if max_seen is None else max(max_seen, event_step)
        if event_step <= max_step:
            kept_events.append(event)
        else:
            dropped += 1

    if dropped == 0:
        return len(kept_events), 0, max_seen

    tmp_path = path.with_name(f".{path.name}.tmp")
    with tmp_path.open("wb") as f:
        writer = RecordWriter(f)
        for event in kept_events:
            writer.write(event.SerializeToString())
        writer.flush()

    backup = _backup_path(path)
    path.replace(backup)
    tmp_path.replace(path)
    return len(kept_events), dropped, max_seen


def _load_vocoder(
    vocoder_name: str,
    is_local: bool,
    local_path: str | os.PathLike[str] | None,
    device: torch.device,
):
    if vocoder_name == "vocos":
        from huggingface_hub import hf_hub_download
        from vocos import Vocos

        if is_local:
            if local_path is None:
                raise ValueError("local_path is required when is_local=True for vocos.")
            local_path = Path(local_path)
            config_path = local_path / "config.yaml"
            model_path = local_path / "pytorch_model.bin"
        else:
            repo_id = "charactr/vocos-mel-24khz"
            config_path = hf_hub_download(repo_id=repo_id, filename="config.yaml")
            model_path = hf_hub_download(repo_id=repo_id, filename="pytorch_model.bin")

        vocoder = Vocos.from_hparams(config_path)
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)

        from vocos.feature_extractors import EncodecFeatures

        if isinstance(vocoder.feature_extractor, EncodecFeatures):
            encodec_parameters = {
                "feature_extractor.encodec." + key: value
                for key, value in vocoder.feature_extractor.encodec.state_dict().items()
            }
            state_dict.update(encodec_parameters)

        vocoder.load_state_dict(state_dict)
        return vocoder.eval().to(device)

    if vocoder_name == "bigvgan":
        try:
            from third_party.BigVGAN import bigvgan
        except ImportError:
            repo_src = Path(__file__).resolve().parents[2] / "F5-TTS-main" / "src"
            if repo_src.exists():
                sys.path.append(str(repo_src))
            from third_party.BigVGAN import bigvgan

        if is_local:
            if local_path is None:
                raise ValueError("local_path is required when is_local=True for bigvgan.")
            vocoder = bigvgan.BigVGAN.from_pretrained(local_path, use_cuda_kernel=False)
        else:
            vocoder = bigvgan.BigVGAN.from_pretrained("nvidia/bigvgan_v2_24khz_100band_256x", use_cuda_kernel=False)

        vocoder.remove_weight_norm()
        return vocoder.eval().to(device)

    raise ValueError(f"Unsupported vocoder_name: {vocoder_name}")


def _ensure_audio_2d(audio: torch.Tensor) -> torch.Tensor:
    audio = audio.detach().cpu()
    while audio.ndim > 2 and audio.shape[0] == 1:
        audio = audio.squeeze(0)
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    return audio


def _concat_with_silence(segments: list[torch.Tensor], sample_rate: int, silence_seconds: float = 0.35) -> torch.Tensor:
    if not segments:
        raise ValueError("segments must not be empty.")
    channel_count = max(segment.shape[0] for segment in segments)
    aligned_segments = []
    for segment in segments:
        if segment.shape[0] == 1 and channel_count > 1:
            segment = segment.expand(channel_count, -1)
        aligned_segments.append(segment)

    silence = torch.zeros(channel_count, int(sample_rate * silence_seconds))
    output = aligned_segments[0]
    for segment in aligned_segments[1:]:
        output = torch.cat((output, silence, segment), dim=-1)
    return output


def _split_text_segments(text: Any) -> list[str]:
    if isinstance(text, (list, tuple)):
        text = "".join(str(item) for item in text)
    else:
        text = str(text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentence_end = set(".!?;。！？；")
    segments: list[str] = []
    start = 0
    for idx, char in enumerate(text):
        if char not in sentence_end:
            continue
        segment = text[start : idx + 1].strip()
        if segment:
            segments.append(segment)
        start = idx + 1
    tail = text[start:].strip()
    if tail:
        segments.append(tail)
    return segments


def _insert_silence_by_text_segments(
    audio: torch.Tensor,
    text: Any,
    sample_rate: int,
    silence_seconds: float,
) -> torch.Tensor:
    if silence_seconds <= 0:
        return audio
    segments = _split_text_segments(text)
    if len(segments) <= 1:
        return audio

    total_samples = int(audio.shape[-1])
    if total_samples <= len(segments):
        return audio

    weights = [max(1, len(segment)) for segment in segments]
    total_weight = float(sum(weights))
    chunks = []
    start = 0
    for idx, weight in enumerate(weights):
        if idx == len(weights) - 1:
            end = total_samples
        else:
            raw_end = round(total_samples * sum(weights[: idx + 1]) / total_weight)
            remaining = len(weights) - idx - 1
            end = max(start + 1, min(raw_end, total_samples - remaining))
        chunks.append(audio[..., start:end])
        start = end
    return _concat_with_silence(chunks, sample_rate=sample_rate, silence_seconds=silence_seconds)


def _serialize_sample_text(text: Any) -> str:
    if isinstance(text, str):
        return text
    if isinstance(text, (list, tuple)):
        try:
            return json.dumps(text, ensure_ascii=False)
        except TypeError:
            return json.dumps([str(item) for item in text], ensure_ascii=False)
    return str(text)


def _masked_audio_stats(
    audio: torch.Tensor,
    audio_lengths: torch.Tensor,
    prefix: str,
    include_length: bool = False,
) -> dict[str, torch.Tensor]:
    audio_lengths = audio_lengths.to(audio.device)
    valid_mask = torch.arange(audio.shape[1], device=audio.device).unsqueeze(0) < audio_lengths.unsqueeze(1)
    valid_audio = audio[valid_mask].float()
    stats = {
        f"audio/{prefix}_mean": valid_audio.mean(),
        f"audio/{prefix}_std": valid_audio.std(unbiased=False),
    }
    if include_length:
        stats["audio/length"] = audio_lengths.float().mean()
    return stats


def _grad_norm(parameters, norm_type: float = 2.0, device: torch.device | None = None) -> torch.Tensor:
    grad_norms = [param.grad.detach().float().norm(norm_type) for param in parameters if param.grad is not None]
    if not grad_norms:
        return torch.zeros((), device=device)
    return torch.stack(grad_norms).norm(norm_type)


def _batch_size_stats(accelerator: Accelerator, batch: dict[str, Any]) -> dict[str, torch.Tensor]:
    local_size = torch.tensor(float(batch["audio"].shape[0]), device=accelerator.device)
    gathered_sizes = accelerator.gather(local_size.reshape(1)).float()
    return {
        "batch/local_size": local_size,
        "batch/avg_size": gathered_sizes.mean(),
    }


def _pop_text_embedding_stats(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    model = getattr(model, "module", model)
    transformer = getattr(model, "transformer", None)
    if transformer is None:
        return {}

    pop_stats = getattr(transformer, "pop_text_embedding_stats", None)
    if callable(pop_stats):
        return pop_stats()

    return {}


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


class _FSDPStateDictEMA:
    """Rank-zero CPU EMA for FSDP full-state checkpoints."""

    def __init__(
        self,
        *,
        accelerator: Accelerator,
        model: torch.nn.Module,
        beta: float = 0.9999,
        update_after_step: int = 0,
        update_every: int = 1,
        inv_gamma: float = 1.0,
        power: float = 2 / 3,
        min_value: float = 0.0,
    ) -> None:
        self.accelerator = accelerator
        self.model = model
        self.beta = float(beta)
        self.update_after_step = int(update_after_step)
        self.update_every = max(int(update_every), 1)
        self.inv_gamma = float(inv_gamma)
        self.power = float(power)
        self.min_value = float(min_value)
        self.step = 0
        self.initted = False
        self._state_dict: dict[str, torch.Tensor] | None = None

    @property
    def has_state(self) -> bool:
        return self._state_dict is not None

    def _current_decay(self) -> float:
        epoch = max(float(self.step - self.update_after_step - 1), 0.0)
        if epoch <= 0:
            return 0.0
        value = 1.0 - (1.0 + epoch / self.inv_gamma) ** (-self.power)
        return min(max(value, self.min_value), self.beta)

    @staticmethod
    def _clone_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {key: value.detach().cpu().clone() for key, value in state_dict.items()}

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], *, step: int | None = None) -> None:
        if self.accelerator.is_main_process:
            self._state_dict = self._clone_state_dict(state_dict)
        self.initted = True
        if step is not None:
            self.step = int(step)

    def state_dict(self) -> dict[str, torch.Tensor]:
        if self._state_dict is None:
            return {}
        return self._state_dict

    @torch.no_grad()
    def update(self) -> None:
        step = self.step
        self.step += 1

        should_copy = not self.initted or step <= self.update_after_step
        should_update = should_copy or step % self.update_every == 0
        if not should_update:
            return

        current_state = self.accelerator.get_state_dict(self.model)
        if not self.accelerator.is_main_process:
            self.initted = True
            return

        if should_copy or self._state_dict is None:
            self._state_dict = self._clone_state_dict(current_state)
            self.initted = True
            return

        decay = self._current_decay()
        for key, current_value in current_state.items():
            current_value = current_value.detach().cpu()
            ema_value = self._state_dict.get(key)
            if ema_value is None or tuple(ema_value.shape) != tuple(current_value.shape):
                self._state_dict[key] = current_value.clone()
                continue
            if torch.is_floating_point(ema_value) or torch.is_complex(ema_value):
                ema_value.lerp_(current_value.to(dtype=ema_value.dtype), 1.0 - decay)
            else:
                ema_value.copy_(current_value.to(dtype=ema_value.dtype))
        self.initted = True


class _EMAStateModelAdapter:
    def __init__(self, ema_model: torch.nn.Module) -> None:
        self.ema_model = ema_model


class F5TTSAccelerateTrainer:
    def __init__(
        self,
        model: CFM,
        output_dir: str | os.PathLike[str],
        project_name: str = "f5_tts",
        trainer_cfg: dict[str, Any] | DictConfig | None = None,
        logger_cfg: dict[str, Any] | DictConfig | None = None,
        checkpoint_every_n_train_steps: int = 5000,
        resume_from_ckpt: str | None = None,
        learning_rate: float = 7.5e-5,
        weight_decay: float = 0.0,
        num_warmup_updates: int = 20000,
        noise_scheduler: str | None = None,
        bnb_optimizer: bool = False,
        fused_adamw: bool = False,
        lr_schedule: str | None = None,
        use_ema: bool = True,
        ema_beta: float = 0.9999,
        ema_update_after_step: int = 0,
        ema_update_every: int = 1,
        ema_include_online_model: bool = False,
        log_samples: bool = False,
        audio_codec: Any | None = None,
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
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_warmup_updates = max(int(num_warmup_updates), 0)
        self.noise_scheduler = noise_scheduler
        self.bnb_optimizer = bnb_optimizer
        self.fused_adamw = fused_adamw
        self.lr_schedule = None if lr_schedule is None else str(lr_schedule).strip().lower()
        if self.lr_schedule in {"", "none", "null"}:
            self.lr_schedule = None
        valid_lr_schedules = {None, "constant", "warmup_constant", "warmup_linear_decay"}
        if self.lr_schedule not in valid_lr_schedules:
            raise ValueError(
                f"Unsupported lr_schedule={lr_schedule!r}. "
                "Expected one of: constant, warmup_constant, warmup_linear_decay."
            )
        self.use_ema = use_ema
        self.ema_kwargs = {
            "beta": ema_beta,
            "update_after_step": ema_update_after_step,
            "update_every": ema_update_every,
            "include_online_model": ema_include_online_model,
        }
        self.log_samples = log_samples
        self.sample_cfg = _to_dict(sample)
        self.audio_codec = audio_codec
        model_codec = getattr(model, "audio_codec", None)
        if self.audio_codec is not None and model_codec is not None:
            for stat_name in ("mean_scale", "std_scale"):
                if hasattr(model_codec, stat_name):
                    setattr(self.audio_codec, stat_name, getattr(model_codec, stat_name))
        self.ema: EMA | None = None
        self.vocoder = None
        self.vocoder_device = None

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

        find_unused_parameters = bool(self.trainer_cfg.get("find_unused_parameters", False))
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=find_unused_parameters)
        accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=int(self.trainer_cfg.get("accumulate_grad_batches", 1)),
            log_with=log_with or None,
            project_dir=str(self.output_dir),
            kwargs_handlers=[ddp_kwargs],
        )
        return accelerator

    def _configure_optimizer(self, accelerator: Accelerator):
        trainable_params = [param for param in self.model.parameters() if param.requires_grad]
        if self.bnb_optimizer:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(trainable_params, lr=self.learning_rate, weight_decay=self.weight_decay)

        adamw_kwargs = {"lr": self.learning_rate, "weight_decay": self.weight_decay}
        gradient_clip_val = self.trainer_cfg.get("gradient_clip_val")
        amp_gradient_clipping = accelerator.mixed_precision == "fp16" and gradient_clip_val is not None and gradient_clip_val > 0
        if self.fused_adamw and torch.cuda.is_available() and not amp_gradient_clipping:
            adamw_kwargs["fused"] = True
        return torch.optim.AdamW(trainable_params, **adamw_kwargs)

    def _configure_scheduler(self, accelerator: Accelerator, optimizer, train_dataloader):
        lr_schedule = self.lr_schedule
        if lr_schedule is None or lr_schedule == "constant":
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

        # AcceleratedScheduler advances the wrapped scheduler once per process
        # when split_batches=False. Keep config values expressed in logged
        # global optimizer steps by expanding the underlying scheduler horizon.
        scheduler_step_multiplier = 1 if getattr(accelerator, "split_batches", False) else accelerator.num_processes
        total_scheduler_steps = max(total_steps * scheduler_step_multiplier, 1)
        warmup_updates = self.num_warmup_updates * scheduler_step_multiplier
        warmup_steps = min(warmup_updates, max(total_scheduler_steps - 1, 0))

        if lr_schedule == "warmup_constant":
            if warmup_steps <= 0:
                return None
            warmup = LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps)
            constant = ConstantLR(optimizer, factor=1.0, total_iters=max(total_scheduler_steps - warmup_steps, 1))
            return SequentialLR(optimizer, schedulers=[warmup, constant], milestones=[warmup_steps])

        decay_steps = max(total_scheduler_steps - warmup_steps, 1)
        schedulers = []
        milestones = []
        if warmup_steps > 0:
            schedulers.append(LinearLR(optimizer, start_factor=1e-8, end_factor=1.0, total_iters=warmup_steps))
            milestones.append(warmup_steps)
        schedulers.append(LinearLR(optimizer, start_factor=1.0, end_factor=1e-8, total_iters=decay_steps))
        if len(schedulers) == 1:
            return schedulers[0]
        return SequentialLR(optimizer, schedulers=schedulers, milestones=milestones)

    def _init_trackers(self, accelerator: Accelerator, cfg: DictConfig | None) -> None:
        if not accelerator.log_with:
            return
        config = _flatten_tracker_config(cfg) if cfg is not None else {}
        init_kwargs = {}
        wandb_cfg = self.logger_cfg.get("wandb", {})
        if wandb_cfg.get("enabled", True):
            wandb_kwargs = {
                "name": wandb_cfg.get("name"),
                "tags": wandb_cfg.get("tags"),
                "id": wandb_cfg.get("id"),
                "resume": "allow" if wandb_cfg.get("id") else None,
                "dir": wandb_cfg.get("save_dir") or str(self.output_dir),
            }
            init_kwargs["wandb"] = {key: value for key, value in wandb_kwargs.items() if value is not None}
        # Passing config to Accelerate's TensorBoard tracker calls add_hparams(), which creates extra timestamp
        # subdirectories. Keep TensorBoard clean and update W&B config explicitly instead.
        accelerator.init_trackers(self.project_name, config=None, init_kwargs=init_kwargs)
        if accelerator.is_main_process and wandb_cfg.get("enabled", True) and config:
            try:
                import wandb

                if wandb.run is not None:
                    wandb.config.update(config, allow_val_change=True)
            except ImportError:
                pass

    def _make_ema(self, model) -> EMA | None:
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
            f"param_size={info['total_param_size_readable']}, "
            f"state_size={info['model_state_size_readable']}"
        )
        if not accelerator.is_main_process:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        info_path = self.output_dir / "model_info.json"
        with info_path.open("w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        text_path = self.output_dir / "model_info.txt"
        with text_path.open("w", encoding="utf-8") as f:
            f.write(
                "Model parameters\n"
                f"total: {info['total_params_readable']} ({info['total_params']:,})\n"
                f"trainable: {info['trainable_params_readable']} ({info['trainable_params']:,})\n"
                f"non_trainable: {info['non_trainable_params']:,}\n"
                f"param_size: {info['total_param_size_readable']}\n"
                f"trainable_param_size: {info['trainable_param_size_readable']}\n"
                f"buffer_size: {info['buffer_size_readable']}\n"
                f"model_state_size: {info['model_state_size_readable']}\n"
            )

    def _log_distributed_info(self, accelerator: Accelerator) -> None:
        env_keys = (
            "WORLD_SIZE",
            "RANK",
            "LOCAL_RANK",
            "LOCAL_WORLD_SIZE",
            "MASTER_ADDR",
            "MASTER_PORT",
            "CUDA_VISIBLE_DEVICES",
            "NUM_PROCESSES",
            "PET_NNODES",
            "PET_NODE_RANK",
            "PET_NPROC_PER_NODE",
        )
        info = {
            "distributed_type": str(accelerator.distributed_type),
            "num_processes": accelerator.num_processes,
            "process_index": accelerator.process_index,
            "local_process_index": accelerator.local_process_index,
            "num_machines": getattr(accelerator.state, "num_machines", None),
            "machine_rank": getattr(accelerator.state, "machine_rank", None),
            "mixed_precision": accelerator.mixed_precision,
            "device": str(accelerator.device),
            "is_main_process": accelerator.is_main_process,
            "is_local_main_process": accelerator.is_local_main_process,
            "env": {key: os.environ.get(key) for key in env_keys if os.environ.get(key) is not None},
        }
        accelerator.print(
            "Distributed training: "
            f"type={info['distributed_type']}, "
            f"num_processes={info['num_processes']}, "
            f"num_machines={info['num_machines']}, "
            f"machine_rank={info['machine_rank']}, "
            f"mixed_precision={info['mixed_precision']}"
        )
        if not accelerator.is_main_process:
            return
        self.output_dir.mkdir(parents=True, exist_ok=True)
        json_path = self.output_dir / "distributed_info.json"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(info, f, indent=2)
        text_path = self.output_dir / "distributed_info.txt"
        with text_path.open("w", encoding="utf-8") as f:
            f.write("Distributed training\n")
            f.write(f"type: {info['distributed_type']}\n")
            f.write(f"num_processes: {info['num_processes']}\n")
            f.write(f"num_machines: {info['num_machines']}\n")
            f.write(f"machine_rank: {info['machine_rank']}\n")
            f.write(f"mixed_precision: {info['mixed_precision']}\n")
            f.write(f"device: {info['device']}\n")
            for key, value in info["env"].items():
                f.write(f"env.{key}: {value}\n")

    def _checkpoint_payload(self, accelerator: Accelerator, model, optimizer, scheduler, epoch: int, global_step: int):
        unwrapped_model = accelerator.unwrap_model(model)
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
        payload["model_name"] = getattr(unwrapped_model, "name", "f5_tts")
        return payload

    def _save_checkpoint(self, accelerator: Accelerator, model, optimizer, scheduler, epoch: int, global_step: int, last: bool = False) -> None:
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
        unwrapped_model = accelerator.unwrap_model(model)
        state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint.get("module")
        if state_dict is None:
            raise KeyError(f"No model state dict found in checkpoint: {self.resume_from_ckpt}")
        unwrapped_model.load_state_dict(state_dict, strict=False)
        if "optimizer_state_dict" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if self.ema is not None and "ema_model_state_dict" in checkpoint:
            self.ema.ema_model.load_state_dict(checkpoint["ema_model_state_dict"], strict=False)
        return int(checkpoint.get("epoch", 0)), int(checkpoint.get("global_step", 0))

    def _truncate_tensorboard_logs_after_step(self, accelerator: Accelerator, global_step: int) -> None:
        if not self.resume_from_ckpt:
            return
        if not self.logger_cfg.get("tensorboard", {}).get("enabled", True):
            return
        if not accelerator.is_main_process:
            return

        event_files = _tensorboard_event_files(self.output_dir)
        if not event_files:
            return

        total_dropped = 0
        touched = 0
        for event_file in event_files:
            kept, dropped, max_seen = _truncate_tensorboard_event_file(event_file, global_step)
            if dropped > 0:
                touched += 1
                total_dropped += dropped
                accelerator.print(
                    "Truncated TensorBoard event file after resume checkpoint step "
                    f"{global_step}: {event_file} (kept={kept}, dropped={dropped}, max_seen={max_seen})"
                )
        if touched > 0:
            accelerator.print(
                "Removed TensorBoard events beyond resume checkpoint step "
                f"{global_step}: files={touched}, events={total_dropped}"
            )

    def _get_audio_codec(self, device: torch.device, sample_model=None):
        if self.audio_codec is None:
            sample_cfg = self.sample_cfg
            model_codec = getattr(sample_model, "audio_codec", None)
            self.audio_codec = MelAudioCodec(
                target_sample_rate=int(sample_cfg.get("target_sample_rate", getattr(model_codec, "target_sample_rate", 24000))),
                hop_length=int(sample_cfg.get("hop_length", getattr(model_codec, "hop_length", 256))),
                n_mel_channels=int(sample_cfg.get("n_mel_channels", getattr(model_codec, "n_mel_channels", 100))),
                n_fft=int(sample_cfg.get("n_fft", getattr(model_codec, "n_fft", 1024))),
                win_length=int(sample_cfg.get("win_length", getattr(model_codec, "win_length", 1024))),
                mel_spec_type=sample_cfg.get("mel_spec_type", sample_cfg.get("vocoder_name", "vocos")),
                decoder_name=sample_cfg.get("vocoder_name", "vocos"),
                is_local_decoder=sample_cfg.get("is_local_vocoder", False),
                local_decoder_path=sample_cfg.get("local_vocoder_path"),
                mean_scale=sample_cfg.get("mean_scale", getattr(model_codec, "mean_scale", 0.0)),
                std_scale=sample_cfg.get("std_scale", getattr(model_codec, "std_scale", 1.0)),
            )
        return self.audio_codec

    def _decode_audio(self, audio_features: torch.Tensor) -> torch.Tensor:
        codec = self._get_audio_codec(audio_features.device)
        return codec.decode(audio_features, device=audio_features.device)

    def _decode_audio_cpu(self, audio_features: torch.Tensor) -> torch.Tensor:
        device = audio_features.device
        audio = _ensure_audio_2d(self._decode_audio(audio_features)).detach().cpu()
        _clear_cuda_cache(device)
        return audio

    def _sample_dtype(self, accelerator: Accelerator) -> torch.dtype | None:
        if accelerator.mixed_precision == "fp16":
            return torch.float16
        if accelerator.mixed_precision == "bf16":
            return torch.bfloat16
        return None

    @torch.no_grad()
    def _prepare_text_batch(
        self,
        model,
        text: Any,
        text_lengths: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[Any, torch.Tensor | None]:
        stats_model = getattr(model, "module", model)
        if hasattr(stats_model, "_prepare_text"):
            return stats_model._prepare_text(text, device, text_lens=text_lengths)
        if torch.is_tensor(text):
            text = text.to(device)
        if torch.is_tensor(text_lengths):
            text_lengths = text_lengths.to(device=device, dtype=torch.long)
        return text, text_lengths

    @torch.no_grad()
    def _prepare_audio_batch(
        self,
        audio: torch.Tensor,
        audio_lengths: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        audio = audio.to(device=device, dtype=torch.float32)
        audio_lengths = audio_lengths.to(device=device, dtype=torch.long)
        if audio.ndim == 3:
            return audio, audio_lengths
        if audio.ndim != 2:
            raise ValueError(f"Expected audio batch [B,N] or [B,T,C], got {tuple(audio.shape)}")
        codec = self._get_audio_codec(device)
        encoded = codec.encode(audio, lengths=audio_lengths, device=device)
        encoded_audio = encoded.features.to(device=device, dtype=torch.float32)
        encoded_lengths = encoded.lengths
        if encoded_lengths is None:
            encoded_lengths = torch.full(
                (encoded_audio.shape[0],),
                encoded_audio.shape[1],
                device=device,
                dtype=torch.long,
            )
        else:
            encoded_lengths = encoded_lengths.to(device=device, dtype=torch.long)
            encoded_lengths = encoded_lengths.clamp(min=0, max=encoded_audio.shape[1])
        return encoded_audio, encoded_lengths

    @torch.no_grad()
    def _save_samples(self, accelerator: Accelerator, model, batch: dict[str, Any], global_step: int) -> None:
        if not self.log_samples or not accelerator.is_main_process:
            return
        sample_every = int(self.sample_cfg.get("sample_every", self.checkpoint_every_n_train_steps))
        if global_step <= 0 or global_step % sample_every != 0:
            return

        sample_dir = Path(self.sample_cfg.get("sample_dir", self.output_dir / "samples"))
        sample_dir.mkdir(parents=True, exist_ok=True)
        sample_num = int(self.sample_cfg.get("sample_num", 1))

        unwrapped_model = accelerator.unwrap_model(model)
        sample_model = self.ema.ema_model if self.ema is not None else unwrapped_model
        was_training = sample_model.training
        sample_model.eval()
        sample_device = accelerator.device
        _clear_cuda_cache(sample_device)
        try:
            audio, audio_lengths = self._prepare_audio_batch(
                batch["audio"][:sample_num],
                batch["audio_lengths"][:sample_num],
                accelerator.device,
            )
            texts = batch["text"][:sample_num]
            text_lengths = batch.get("text_lengths")
            if torch.is_tensor(texts):
                texts = texts.to(accelerator.device)
                text_lengths = text_lengths[:sample_num].to(accelerator.device) if text_lengths is not None else None
                text_labels = batch.get("prompt", ["<precomputed_text>"] * int(audio.shape[0]))[:sample_num]
            else:
                text_lengths = text_lengths[:sample_num].to(accelerator.device) if torch.is_tensor(text_lengths) else None
                text_labels = texts

            prompt_fraction = float(self.sample_cfg.get("continuation_prompt_fraction", 0.3))
            prompt_fraction = min(max(prompt_fraction, 0.0), 1.0)
            prompt_lengths = (audio_lengths.float() * prompt_fraction).long()
            prompt_lengths = prompt_lengths.clamp(min=1)
            prompt_lengths = torch.minimum(prompt_lengths, (audio_lengths - 1).clamp(min=1))
            max_prompt_len = int(prompt_lengths.amax().item())
            prompt_audio = audio[:, :max_prompt_len, :]

            duration = audio_lengths
            sample_dtype = self._sample_dtype(accelerator)
            with accelerator.autocast():
                generated, _ = sample_model.sample(
                    cond=prompt_audio,
                    text=texts,
                    duration=duration,
                    lens=prompt_lengths,
                    text_lens=text_lengths,
                    steps=int(self.sample_cfg.get("steps", 32)),
                    cfg_strength=float(self.sample_cfg.get("cfg_strength", 1.0)),
                    sway_sampling_coef=self.sample_cfg.get("sway_sampling_coef"),
                    return_trajectory=False,
                    sample_dtype=sample_dtype,
                )
            _clear_cuda_cache(sample_device)
            with accelerator.autocast():
                tts_generated, _ = sample_model.sample(
                    cond=audio,
                    text=texts,
                    duration=audio_lengths,
                    lens=torch.zeros_like(audio_lengths),
                    text_lens=text_lengths,
                    steps=int(self.sample_cfg.get("steps", 32)),
                    cfg_strength=float(self.sample_cfg.get("cfg_strength", 1.0)),
                    sway_sampling_coef=self.sample_cfg.get("sway_sampling_coef"),
                    no_ref_audio=True,
                    return_trajectory=False,
                    sample_dtype=sample_dtype,
                )
            _clear_cuda_cache(sample_device)
            generated = generated.to(torch.float32)
            tts_generated = tts_generated.to(torch.float32)
            audio_codec = self._get_audio_codec(accelerator.device, sample_model=sample_model)
            target_sample_rate = int(getattr(audio_codec, "sample_rate", 24000))
            silence_seconds = float(self.sample_cfg.get("silence_seconds", 0.35))
            tts_sentence_silence_seconds = float(
                self.sample_cfg.get("tts_sentence_silence_seconds", silence_seconds)
            )
            tts_split_on_punctuation = bool(self.sample_cfg.get("tts_split_on_punctuation", False))
            text_table_cfg = self.sample_cfg.get("text_table")
            if text_table_cfg is None:
                text_table = sample_dir / "sample_texts.csv"
            else:
                text_table = Path(text_table_cfg)
                if not text_table.is_absolute():
                    text_table = sample_dir / text_table
            text_table.parent.mkdir(parents=True, exist_ok=True)
            text_fieldnames = [
                "global_step",
                "sample_idx",
                "compare_wav",
                "tts_wav",
                "ref_text",
                "infer_text",
                "audio_length",
                "prompt_audio_length",
                "duration",
                "tts_duration",
                "sample_rate",
            ]
            write_text_header = not text_table.exists() or text_table.stat().st_size == 0
            if not write_text_header:
                with text_table.open("r", newline="", encoding="utf-8") as f:
                    first_row = next(csv.reader(f), [])
                write_text_header = first_row != text_fieldnames
            sample_text_rows = []

            import torchaudio

            for sample_idx in range(audio.shape[0]):
                ref_audio_len = int(audio_lengths[sample_idx].item())
                prompt_audio_len = int(prompt_lengths[sample_idx].item())
                ref_audio_features = audio[sample_idx : sample_idx + 1, :ref_audio_len, :].to(
                    accelerator.device, dtype=torch.float32
                )
                prompt_audio_features = audio[sample_idx : sample_idx + 1, :prompt_audio_len, :].to(
                    accelerator.device, dtype=torch.float32
                )
                gen_suffix_features = generated[sample_idx : sample_idx + 1, prompt_audio_len:ref_audio_len, :]
                gen_audio_features = torch.cat([prompt_audio_features, gen_suffix_features], dim=1)
                tts_audio_features = tts_generated[sample_idx : sample_idx + 1, :ref_audio_len, :]
                gen_suffix_audio = self._decode_audio_cpu(gen_suffix_features)
                gen_audio = self._decode_audio_cpu(gen_audio_features)
                ref_audio = self._decode_audio_cpu(ref_audio_features)
                tts_audio = self._decode_audio_cpu(tts_audio_features)
                compare_audio = _concat_with_silence(
                    [ref_audio, gen_suffix_audio, gen_audio],
                    sample_rate=target_sample_rate,
                    silence_seconds=silence_seconds,
                )
                if tts_split_on_punctuation:
                    tts_audio = _insert_silence_by_text_segments(
                        tts_audio,
                        text_labels[sample_idx],
                        sample_rate=target_sample_rate,
                        silence_seconds=tts_sentence_silence_seconds,
                    )
                file_stem = f"update_{global_step}" if audio.shape[0] == 1 else f"update_{global_step}_sample_{sample_idx}"
                compare_wav = sample_dir / f"{file_stem}_compare.wav"
                tts_wav = sample_dir / f"{file_stem}_tts.wav"
                torchaudio.save(compare_wav, compare_audio, target_sample_rate)
                torchaudio.save(tts_wav, tts_audio, target_sample_rate)
                sample_text_rows.append(
                    {
                        "global_step": global_step,
                        "sample_idx": sample_idx,
                        "compare_wav": compare_wav.name,
                        "tts_wav": tts_wav.name,
                        "ref_text": _serialize_sample_text(text_labels[sample_idx]),
                        "infer_text": _serialize_sample_text(text_labels[sample_idx]),
                        "audio_length": ref_audio_len,
                        "prompt_audio_length": prompt_audio_len,
                        "duration": int(duration[sample_idx].item()),
                        "tts_duration": int(audio_lengths[sample_idx].item()),
                        "sample_rate": target_sample_rate,
                    }
                )
                del (
                    ref_audio_features,
                    prompt_audio_features,
                    gen_suffix_features,
                    gen_audio_features,
                    tts_audio_features,
                    gen_suffix_audio,
                    gen_audio,
                    ref_audio,
                    tts_audio,
                    compare_audio,
                )
                _clear_cuda_cache(sample_device)

            with text_table.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=text_fieldnames)
                if write_text_header:
                    writer.writeheader()
                writer.writerows(sample_text_rows)
        finally:
            _clear_cuda_cache(sample_device)
            if was_training:
                sample_model.train()

    def _train_step(self, model, batch: dict[str, Any]) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        train_step_start = time.perf_counter()
        param = next(model.parameters())
        device = param.device
        _sync_if_cuda(device)
        audio_start = time.perf_counter()
        audio, audio_lengths = self._prepare_audio_batch(batch["audio"], batch["audio_lengths"], param.device)
        audio_encoding_sec = _elapsed_since(audio_start, device)

        text_start = time.perf_counter()
        text, text_lengths = self._prepare_text_batch(
            model,
            batch["text"],
            batch.get("text_lengths"),
            device,
        )
        text_encoding_sec = _elapsed_since(text_start, device)

        audio_cast_start = time.perf_counter()
        audio = audio.to(param.dtype)
        audio_cast_sec = _elapsed_since(audio_cast_start, device)

        forward_start = time.perf_counter()
        loss, _, _ = model(
            audio,
            text=text,
            lens=audio_lengths,
            text_lens=text_lengths,
            noise_scheduler=self.noise_scheduler,
        )
        model_forward_sec = _elapsed_since(forward_start, device)

        stats_start = time.perf_counter()
        text_embedding_stats = _pop_text_embedding_stats(model)
        stats_model = getattr(model, "module", model)
        codec = self._get_audio_codec(param.device, sample_model=stats_model)
        raw_audio = codec.denormalize_audio(audio.float()) if hasattr(codec, "denormalize_audio") else audio.float()
        metrics = _masked_audio_stats(raw_audio, audio_lengths, prefix="raw", include_length=True)
        metrics.update(_masked_audio_stats(audio.float(), audio_lengths, prefix="norm"))
        metrics.update(text_embedding_stats)
        stats_sec = _elapsed_since(stats_start, device)
        train_step_sec = _elapsed_since(train_step_start, device)
        metrics.update(
            {
                "time/audio_encoding_sec": torch.tensor(audio_encoding_sec, device=device),
                "time/text_encoding_sec": torch.tensor(text_encoding_sec, device=device),
                "time/audio_cast_sec": torch.tensor(audio_cast_sec, device=device),
                "time/model_forward_sec": torch.tensor(model_forward_sec, device=device),
                "time/train_stats_sec": torch.tensor(stats_sec, device=device),
                "time/train_step_sec": torch.tensor(train_step_sec, device=device),
            }
        )
        return loss, metrics

    def train(self, datamodule, cfg: DictConfig | None = None) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        accelerator = self._accelerator()
        self._log_model_info(accelerator, self.model)

        train_dataloader = datamodule.train_dataloader()
        dataloader_handles_sharding = bool(getattr(datamodule, "handles_distributed_sharding", False))
        if getattr(datamodule, "batch_size_type", None) == "frame":
            accelerator.even_batches = False
        optimizer = self._configure_optimizer(accelerator)

        self.model, optimizer = accelerator.prepare(self.model, optimizer)
        self._log_distributed_info(accelerator)
        scheduler = self._configure_scheduler(accelerator, optimizer, train_dataloader)
        if dataloader_handles_sharding:
            if scheduler is not None:
                scheduler = accelerator.prepare(scheduler)
        elif scheduler is None:
            train_dataloader = accelerator.prepare(train_dataloader)
        else:
            train_dataloader, scheduler = accelerator.prepare(train_dataloader, scheduler)
        self.ema = self._make_ema(accelerator.unwrap_model(self.model))
        start_epoch, global_step = self._load_checkpoint(accelerator, self.model, optimizer, scheduler)
        self._truncate_tensorboard_logs_after_step(accelerator, global_step)
        accelerator.wait_for_everyone()
        self._init_trackers(accelerator, cfg)

        max_epochs = int(self.trainer_cfg.get("max_epochs", 1))
        max_steps = int(self.trainer_cfg.get("max_steps", -1) or -1)
        log_every_n_steps = int(self.trainer_cfg.get("log_every_n_steps", 10))
        gradient_clip_val = self.trainer_cfg.get("gradient_clip_val")
        empty_cache_every_n_steps = int(self.trainer_cfg.get("empty_cache_every_n_steps", 0) or 0)

        accelerator.print(_distributed_startup_message(accelerator))
        accelerator.print(f"Starting Accelerate training with {accelerator.num_processes} process(es).")
        for epoch in range(start_epoch, max_epochs):
            batch_sampler = getattr(train_dataloader, "batch_sampler", None)
            if hasattr(batch_sampler, "set_epoch"):
                batch_sampler.set_epoch(epoch)
            train_dataset = getattr(train_dataloader, "dataset", None)
            if hasattr(train_dataset, "set_epoch"):
                train_dataset.set_epoch(epoch)

            progress = tqdm(
                train_dataloader,
                disable=not accelerator.is_local_main_process,
                desc=f"Epoch {epoch + 1}/{max_epochs}",
            )
            self.model.train()
            dataloader_wait_start = time.perf_counter()
            for batch in progress:
                batch_ready = time.perf_counter()
                iter_device = next(self.model.parameters()).device
                _sync_if_cuda(iter_device)
                dataloader_wait_sec = batch_ready - dataloader_wait_start
                iter_start = time.perf_counter()
                with accelerator.accumulate(self.model):
                    loss, stats = self._train_step(self.model, batch)

                    backward_start = time.perf_counter()
                    accelerator.backward(loss)
                    backward_sec = _elapsed_since(backward_start, iter_device)

                    grad_norm = None
                    grad_norm_clipped = None
                    grad_norm_start = time.perf_counter()
                    if accelerator.sync_gradients and gradient_clip_val is not None and gradient_clip_val > 0:
                        grad_norm = accelerator.clip_grad_norm_(self.model.parameters(), float(gradient_clip_val))
                        grad_norm_clipped = _grad_norm(self.model.parameters(), device=accelerator.device)
                    elif accelerator.sync_gradients:
                        accelerator.unscale_gradients(optimizer)
                        grad_norm = _grad_norm(self.model.parameters(), device=accelerator.device)
                        grad_norm_clipped = grad_norm
                    grad_norm_sec = _elapsed_since(grad_norm_start, iter_device)

                    optimizer_start = time.perf_counter()
                    optimizer.step()
                    optimizer_step_sec = _elapsed_since(optimizer_start, iter_device)

                    scheduler_start = time.perf_counter()
                    if scheduler is not None:
                        scheduler.step()
                    scheduler_step_sec = _elapsed_since(scheduler_start, iter_device)

                    zero_grad_start = time.perf_counter()
                    optimizer.zero_grad()
                    zero_grad_sec = _elapsed_since(zero_grad_start, iter_device)
                iter_sec = _elapsed_since(iter_start, iter_device)
                stats["time/dataloader_wait_sec"] = torch.tensor(dataloader_wait_sec, device=iter_device)
                stats["time/iter_sec"] = torch.tensor(iter_sec, device=iter_device)
                stats["time/iter_minus_model_forward_sec"] = torch.clamp(
                    torch.tensor(iter_sec, device=iter_device) - stats["time/model_forward_sec"],
                    min=0.0,
                )
                stats["time/backward_sec"] = torch.tensor(backward_sec, device=iter_device)
                stats["time/grad_norm_sec"] = torch.tensor(grad_norm_sec, device=iter_device)
                stats["time/optimizer_step_sec"] = torch.tensor(optimizer_step_sec, device=iter_device)
                stats["time/scheduler_step_sec"] = torch.tensor(scheduler_step_sec, device=iter_device)
                stats["time/zero_grad_sec"] = torch.tensor(zero_grad_sec, device=iter_device)

                if accelerator.sync_gradients:
                    global_step += 1
                    ema_start = time.perf_counter()
                    if self.ema is not None:
                        self.ema.update()
                    stats["time/ema_update_sec"] = torch.tensor(_elapsed_since(ema_start, iter_device), device=iter_device)

                    lr = optimizer.param_groups[0]["lr"]
                    batch_stats_start = time.perf_counter()
                    batch_stats = _batch_size_stats(accelerator, batch)
                    stats["time/batch_stats_sec"] = torch.tensor(_elapsed_since(batch_stats_start, iter_device), device=iter_device)
                    metrics_start = time.perf_counter()
                    metrics = {
                        "loss": loss.detach().float().item(),
                        "lr": lr,
                        "gradnorm/before_clip": grad_norm.detach().float().item(),
                        "gradnorm/after_clip": grad_norm_clipped.detach().float().item(),
                        **{key: value.detach().float().item() for key, value in batch_stats.items()},
                        **{key: value.detach().float().item() for key, value in stats.items()},
                    }
                    metrics["time/metrics_prepare_sec"] = time.perf_counter() - metrics_start
                    if global_step % log_every_n_steps == 0:
                        log_start = time.perf_counter()
                        accelerator.log(metrics, step=global_step)
                        accelerator.log({"time/log_sec": time.perf_counter() - log_start}, step=global_step)
                    progress.set_postfix(
                        loss=f"{metrics['loss']:.4f}",
                        bs=f"{metrics['batch/avg_size']:.1f}",
                        step=global_step,
                    )

                    if self.checkpoint_every_n_train_steps > 0 and global_step % self.checkpoint_every_n_train_steps == 0:
                        self._save_checkpoint(accelerator, self.model, optimizer, scheduler, epoch, global_step)
                        self._save_samples(accelerator, self.model, batch, global_step)
                        _clear_cuda_cache(iter_device)

                    if empty_cache_every_n_steps > 0 and global_step % empty_cache_every_n_steps == 0:
                        _clear_cuda_cache(iter_device)

                    if max_steps > 0 and global_step >= max_steps:
                        self._save_checkpoint(accelerator, self.model, optimizer, scheduler, epoch, global_step, last=True)
                        accelerator.end_training()
                        return

                dataloader_wait_start = time.perf_counter()

            self._save_checkpoint(accelerator, self.model, optimizer, scheduler, epoch + 1, global_step, last=True)

        accelerator.end_training()


class F5TTSFSDPAccelerateTrainer(F5TTSAccelerateTrainer):
    def __init__(
        self,
        *args: Any,
        fsdp: dict[str, Any] | DictConfig | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.fsdp_cfg = _to_dict(fsdp)
        self.fsdp_sample_with_ema = bool(self.fsdp_cfg.get("sample_with_ema", True))
        self._active_accelerator: Accelerator | None = None

    @staticmethod
    def _is_fsdp_accelerator(accelerator: Accelerator) -> bool:
        return accelerator.distributed_type == DistributedType.FSDP

    def _fsdp_kwargs(self, mixed_precision: str) -> dict[str, Any]:
        cfg = dict(self.fsdp_cfg)
        cfg.pop("sample_with_ema", None)
        cfg.setdefault("fsdp_version", 1)
        cfg.setdefault("reshard_after_forward", "FULL_SHARD")
        cfg.setdefault("auto_wrap_policy", "TRANSFORMER_BASED_WRAP")
        cfg.setdefault("transformer_cls_names_to_wrap", ["LongCatAudioDiTBlock"])
        cfg.setdefault("state_dict_type", "FULL_STATE_DICT")
        cfg.setdefault("cpu_offload", False)
        cfg.setdefault("use_orig_params", True)
        cfg.setdefault("sync_module_states", True)
        cfg.setdefault("limit_all_gathers", True)
        cfg.setdefault("forward_prefetch", False)
        cfg.setdefault("activation_checkpointing", False)
        if cfg.get("mixed_precision_policy") is None and mixed_precision in {"fp16", "bf16"}:
            cfg["mixed_precision_policy"] = mixed_precision

        allowed = {
            "fsdp_version",
            "sharding_strategy",
            "reshard_after_forward",
            "backward_prefetch",
            "mixed_precision_policy",
            "auto_wrap_policy",
            "cpu_offload",
            "ignored_modules",
            "state_dict_type",
            "limit_all_gathers",
            "use_orig_params",
            "sync_module_states",
            "forward_prefetch",
            "activation_checkpointing",
            "cpu_ram_efficient_loading",
            "transformer_cls_names_to_wrap",
            "min_num_params",
        }
        return {key: value for key, value in cfg.items() if key in allowed and value is not None}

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

        fsdp_plugin = FullyShardedDataParallelPlugin(**self._fsdp_kwargs(mixed_precision))
        accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=int(self.trainer_cfg.get("accumulate_grad_batches", 1)),
            log_with=log_with or None,
            project_dir=str(self.output_dir),
            fsdp_plugin=fsdp_plugin,
        )
        self._active_accelerator = accelerator
        return accelerator

    def _make_ema(self, model) -> _FSDPStateDictEMA | EMA | None:
        accelerator = self._active_accelerator
        if accelerator is None or not self._is_fsdp_accelerator(accelerator):
            return super()._make_ema(model)
        if not self.use_ema:
            return None
        return _FSDPStateDictEMA(
            accelerator=accelerator,
            model=self.model,
            beta=float(self.ema_kwargs["beta"]),
            update_after_step=int(self.ema_kwargs["update_after_step"]),
            update_every=int(self.ema_kwargs["update_every"]),
        )

    def _checkpoint_payload(self, accelerator: Accelerator, model, optimizer, scheduler, epoch: int, global_step: int):
        if not self._is_fsdp_accelerator(accelerator):
            return super()._checkpoint_payload(accelerator, model, optimizer, scheduler, epoch, global_step)

        from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig, StateDictType
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        full_state_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        full_optim_config = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=True)
        raw_optimizer = _raw_optimizer(optimizer)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_state_config, full_optim_config):
            model_state_dict = model.state_dict()
            optimizer_state_dict = FSDP.optim_state_dict(model, raw_optimizer)

        unwrapped_model = accelerator.unwrap_model(model)
        payload = {
            "epoch": epoch,
            "global_step": global_step,
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": optimizer_state_dict,
            "model_name": getattr(unwrapped_model, "name", "f5_tts"),
        }
        if scheduler is not None:
            payload["scheduler_state_dict"] = scheduler.state_dict()
        if isinstance(self.ema, _FSDPStateDictEMA) and self.ema.has_state:
            payload["ema_model_state_dict"] = self.ema.state_dict()
            payload["ema_step"] = self.ema.step
        return payload

    def _save_checkpoint(
        self,
        accelerator: Accelerator,
        model,
        optimizer,
        scheduler,
        epoch: int,
        global_step: int,
        last: bool = False,
    ) -> None:
        if not self._is_fsdp_accelerator(accelerator):
            return super()._save_checkpoint(accelerator, model, optimizer, scheduler, epoch, global_step, last=last)

        filename = "last.pt" if last else f"update_{global_step}.pt"
        payload = self._checkpoint_payload(accelerator, model, optimizer, scheduler, epoch, global_step)
        if accelerator.is_main_process:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            accelerator.save(payload, self.checkpoint_dir / filename)
        accelerator.wait_for_everyone()

    def _load_checkpoint(self, accelerator: Accelerator, model, optimizer, scheduler) -> tuple[int, int]:
        if not self.resume_from_ckpt or not self._is_fsdp_accelerator(accelerator):
            return super()._load_checkpoint(accelerator, model, optimizer, scheduler)

        from torch.distributed.fsdp import FullOptimStateDictConfig, FullStateDictConfig, StateDictType
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        checkpoint = torch.load(self.resume_from_ckpt, map_location="cpu", weights_only=False)
        state_dict = checkpoint.get("model_state_dict") or checkpoint.get("state_dict") or checkpoint.get("module")
        if state_dict is None:
            raise KeyError(f"No model state dict found in checkpoint: {self.resume_from_ckpt}")

        full_state_config = FullStateDictConfig(offload_to_cpu=True, rank0_only=False)
        full_optim_config = FullOptimStateDictConfig(offload_to_cpu=True, rank0_only=False)
        raw_optimizer = _raw_optimizer(optimizer)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, full_state_config, full_optim_config):
            model.load_state_dict(state_dict, strict=False)
            if "optimizer_state_dict" in checkpoint:
                optim_state = FSDP.optim_state_dict_to_load(model, raw_optimizer, checkpoint["optimizer_state_dict"])
                raw_optimizer.load_state_dict(optim_state)

        if scheduler is not None and "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if isinstance(self.ema, _FSDPStateDictEMA) and "ema_model_state_dict" in checkpoint:
            self.ema.load_state_dict(
                checkpoint["ema_model_state_dict"],
                step=int(checkpoint.get("ema_step", checkpoint.get("global_step", 0))),
            )
        return int(checkpoint.get("epoch", 0)), int(checkpoint.get("global_step", 0))

    @torch.no_grad()
    def _save_samples(self, accelerator: Accelerator, model, batch: dict[str, Any], global_step: int) -> None:
        if not self._is_fsdp_accelerator(accelerator):
            return super()._save_samples(accelerator, model, batch, global_step)
        if not self.log_samples:
            return
        sample_every = int(self.sample_cfg.get("sample_every", self.checkpoint_every_n_train_steps))
        if sample_every <= 0 or global_step <= 0 or global_step % sample_every != 0:
            return

        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        sample_num = int(self.sample_cfg.get("sample_num", 1))
        sample_device = accelerator.device
        with FSDP.summon_full_params(model, recurse=True, writeback=False, rank0_only=False):
            sample_model = accelerator.unwrap_model(model)
            if self.fsdp_sample_with_ema and accelerator.is_main_process:
                accelerator.print(
                    "FSDP online sample uses the current model state. "
                    "Set wrapper.fsdp.sample_with_ema=false to silence this message; "
                    "EMA checkpoints are still saved for offline evaluation."
                )

            was_training = sample_model.training
            sample_model.eval()
            _clear_cuda_cache(sample_device)
            try:
                audio, audio_lengths = self._prepare_audio_batch(
                    batch["audio"][:sample_num],
                    batch["audio_lengths"][:sample_num],
                    sample_device,
                )
                texts = batch["text"][:sample_num]
                text_lengths = batch.get("text_lengths")
                if torch.is_tensor(texts):
                    texts = texts.to(sample_device)
                    text_lengths = text_lengths[:sample_num].to(sample_device) if text_lengths is not None else None
                    text_labels = batch.get("prompt", ["<precomputed_text>"] * int(audio.shape[0]))[:sample_num]
                else:
                    text_lengths = text_lengths[:sample_num].to(sample_device) if torch.is_tensor(text_lengths) else None
                    text_labels = texts

                prompt_fraction = float(self.sample_cfg.get("continuation_prompt_fraction", 0.3))
                prompt_fraction = min(max(prompt_fraction, 0.0), 1.0)
                prompt_lengths = (audio_lengths.float() * prompt_fraction).long()
                prompt_lengths = prompt_lengths.clamp(min=1)
                prompt_lengths = torch.minimum(prompt_lengths, (audio_lengths - 1).clamp(min=1))
                max_prompt_len = int(prompt_lengths.amax().item())
                prompt_audio = audio[:, :max_prompt_len, :]

                duration = audio_lengths
                sample_dtype = self._sample_dtype(accelerator)
                with accelerator.autocast():
                    generated, _ = sample_model.sample(
                        cond=prompt_audio,
                        text=texts,
                        duration=duration,
                        lens=prompt_lengths,
                        text_lens=text_lengths,
                        steps=int(self.sample_cfg.get("steps", 32)),
                        cfg_strength=float(self.sample_cfg.get("cfg_strength", 1.0)),
                        sway_sampling_coef=self.sample_cfg.get("sway_sampling_coef"),
                        return_trajectory=False,
                        sample_dtype=sample_dtype,
                    )
                _clear_cuda_cache(sample_device)
                with accelerator.autocast():
                    tts_generated, _ = sample_model.sample(
                        cond=audio,
                        text=texts,
                        duration=audio_lengths,
                        lens=torch.zeros_like(audio_lengths),
                        text_lens=text_lengths,
                        steps=int(self.sample_cfg.get("steps", 32)),
                        cfg_strength=float(self.sample_cfg.get("cfg_strength", 1.0)),
                        sway_sampling_coef=self.sample_cfg.get("sway_sampling_coef"),
                        no_ref_audio=True,
                        return_trajectory=False,
                        sample_dtype=sample_dtype,
                    )
                _clear_cuda_cache(sample_device)

                if not accelerator.is_main_process:
                    return

                generated = generated.to(torch.float32)
                tts_generated = tts_generated.to(torch.float32)
                sample_dir = Path(self.sample_cfg.get("sample_dir", self.output_dir / "samples"))
                sample_dir.mkdir(parents=True, exist_ok=True)
                audio_codec = self._get_audio_codec(sample_device, sample_model=sample_model)
                target_sample_rate = int(getattr(audio_codec, "sample_rate", 24000))
                silence_seconds = float(self.sample_cfg.get("silence_seconds", 0.35))
                tts_sentence_silence_seconds = float(
                    self.sample_cfg.get("tts_sentence_silence_seconds", silence_seconds)
                )
                tts_split_on_punctuation = bool(self.sample_cfg.get("tts_split_on_punctuation", False))
                text_table_cfg = self.sample_cfg.get("text_table")
                if text_table_cfg is None:
                    text_table = sample_dir / "sample_texts.csv"
                else:
                    text_table = Path(text_table_cfg)
                    if not text_table.is_absolute():
                        text_table = sample_dir / text_table
                text_table.parent.mkdir(parents=True, exist_ok=True)
                text_fieldnames = [
                    "global_step",
                    "sample_idx",
                    "compare_wav",
                    "tts_wav",
                    "ref_text",
                    "infer_text",
                    "audio_length",
                    "prompt_audio_length",
                    "duration",
                    "tts_duration",
                    "sample_rate",
                ]
                write_text_header = not text_table.exists() or text_table.stat().st_size == 0
                if not write_text_header:
                    with text_table.open("r", newline="", encoding="utf-8") as f:
                        first_row = next(csv.reader(f), [])
                    write_text_header = first_row != text_fieldnames
                sample_text_rows = []

                import torchaudio

                for sample_idx in range(audio.shape[0]):
                    ref_audio_len = int(audio_lengths[sample_idx].item())
                    prompt_audio_len = int(prompt_lengths[sample_idx].item())
                    ref_audio_features = audio[sample_idx : sample_idx + 1, :ref_audio_len, :].to(
                        sample_device, dtype=torch.float32
                    )
                    prompt_audio_features = audio[sample_idx : sample_idx + 1, :prompt_audio_len, :].to(
                        sample_device, dtype=torch.float32
                    )
                    gen_suffix_features = generated[sample_idx : sample_idx + 1, prompt_audio_len:ref_audio_len, :]
                    gen_audio_features = torch.cat([prompt_audio_features, gen_suffix_features], dim=1)
                    tts_audio_features = tts_generated[sample_idx : sample_idx + 1, :ref_audio_len, :]
                    gen_suffix_audio = self._decode_audio_cpu(gen_suffix_features)
                    gen_audio = self._decode_audio_cpu(gen_audio_features)
                    ref_audio = self._decode_audio_cpu(ref_audio_features)
                    tts_audio = self._decode_audio_cpu(tts_audio_features)
                    compare_audio = _concat_with_silence(
                        [ref_audio, gen_suffix_audio, gen_audio],
                        sample_rate=target_sample_rate,
                        silence_seconds=silence_seconds,
                    )
                    if tts_split_on_punctuation:
                        tts_audio = _insert_silence_by_text_segments(
                            tts_audio,
                            text_labels[sample_idx],
                            sample_rate=target_sample_rate,
                            silence_seconds=tts_sentence_silence_seconds,
                        )
                    file_stem = f"update_{global_step}" if audio.shape[0] == 1 else f"update_{global_step}_sample_{sample_idx}"
                    compare_wav = sample_dir / f"{file_stem}_compare.wav"
                    tts_wav = sample_dir / f"{file_stem}_tts.wav"
                    torchaudio.save(compare_wav, compare_audio, target_sample_rate)
                    torchaudio.save(tts_wav, tts_audio, target_sample_rate)
                    sample_text_rows.append(
                        {
                            "global_step": global_step,
                            "sample_idx": sample_idx,
                            "compare_wav": compare_wav.name,
                            "tts_wav": tts_wav.name,
                            "ref_text": _serialize_sample_text(text_labels[sample_idx]),
                            "infer_text": _serialize_sample_text(text_labels[sample_idx]),
                            "audio_length": ref_audio_len,
                            "prompt_audio_length": prompt_audio_len,
                            "duration": int(duration[sample_idx].item()),
                            "tts_duration": int(audio_lengths[sample_idx].item()),
                            "sample_rate": target_sample_rate,
                        }
                    )
                    del (
                        ref_audio_features,
                        prompt_audio_features,
                        gen_suffix_features,
                        gen_audio_features,
                        tts_audio_features,
                        gen_suffix_audio,
                        gen_audio,
                        ref_audio,
                        tts_audio,
                        compare_audio,
                    )
                    _clear_cuda_cache(sample_device)

                with text_table.open("a", newline="", encoding="utf-8") as f:
                    writer = csv.DictWriter(f, fieldnames=text_fieldnames)
                    if write_text_header:
                        writer.writeheader()
                    writer.writerows(sample_text_rows)
            finally:
                _clear_cuda_cache(sample_device)
                if was_training:
                    sample_model.train()
                accelerator.wait_for_everyone()
