from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from scripts.f5_tts.model.backbones.dit import DiT
from scripts.f5_tts.model.backbones.longcat_audiodit import LongCatAudioDiT
from scripts.f5_tts.model.backbones.mmdit import MMDiT
from scripts.f5_tts.model.backbones.unett import UNetT
from scripts.f5_tts.model.cfm import CFM


BACKBONES = {
    "DiT": DiT,
    "LongCatAudioDiT": LongCatAudioDiT,
    "MMDiT": MMDiT,
    "UNetT": UNetT,
}


def _to_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, DictConfig):
        return OmegaConf.to_container(value, resolve=True)
    return dict(value)


def _maybe_instantiate(value: Any) -> Any:
    if isinstance(value, DictConfig) and "_target_" in value:
        return instantiate(value)
    if isinstance(value, dict) and "_target_" in value:
        return instantiate(value)
    return value


def _load_vocab(vocab_path: str | Path) -> tuple[dict[str, int], int]:
    path = Path(vocab_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"F5-TTS vocab file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        vocab_char_map = {char.rstrip("\n"): i for i, char in enumerate(f)}
    if vocab_char_map.get(" ") != 0:
        raise ValueError(f"F5-TTS vocab must contain space as index 0: {path}")
    return vocab_char_map, len(vocab_char_map)


def _clean_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    cleaned = {}
    drop_keys = {
        "initted",
        "update",
        "step",
    }
    for key, value in state_dict.items():
        if key in drop_keys:
            continue
        for prefix in ("ema_model.", "online_model.", "module.", "model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
        if key in drop_keys:
            continue
        cleaned[key] = value
    return cleaned


def _extract_state_dict(checkpoint: Any, load_ema: bool = True) -> dict[str, torch.Tensor]:
    if not isinstance(checkpoint, dict):
        raise TypeError("Unsupported F5-TTS checkpoint format.")

    if load_ema and "ema_model_state_dict" in checkpoint:
        return _clean_state_dict(checkpoint["ema_model_state_dict"])
    if "model_state_dict" in checkpoint:
        return _clean_state_dict(checkpoint["model_state_dict"])
    if "state_dict" in checkpoint:
        return _clean_state_dict(checkpoint["state_dict"])
    if all(torch.is_tensor(value) for value in checkpoint.values()):
        return _clean_state_dict(checkpoint)

    raise KeyError("Could not find a usable state dict in the F5-TTS checkpoint.")


def load_f5_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: str | Path,
    *,
    load_ema: bool = True,
    strict: bool = False,
) -> tuple[list[str], list[str], list[str]]:
    checkpoint_path = str(checkpoint_path)
    if checkpoint_path.startswith("hf://"):
        from cached_path import cached_path

        checkpoint_path = cached_path(checkpoint_path)

    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"F5-TTS checkpoint not found: {path}")

    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        checkpoint = load_file(str(path), device="cpu")
    else:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)

    state_dict = _extract_state_dict(checkpoint, load_ema=load_ema)
    model_state = model.state_dict()
    filtered = {}
    skipped = []
    for key, value in state_dict.items():
        if key not in model_state:
            skipped.append(key)
            continue
        if tuple(model_state[key].shape) != tuple(value.shape):
            skipped.append(key)
            continue
        filtered[key] = value

    missing, unexpected = model.load_state_dict(filtered, strict=False)
    if strict and (missing or unexpected or skipped):
        raise RuntimeError(
            "Strict F5-TTS checkpoint load failed: "
            f"missing={len(missing)}, unexpected={len(unexpected)}, skipped={len(skipped)}"
        )
    print(
        "Loaded F5-TTS checkpoint "
        f"{path} (loaded={len(filtered)}, missing={len(missing)}, "
        f"unexpected={len(unexpected)}, skipped={len(skipped)})"
    )
    return list(missing), list(unexpected), skipped


def build_f5_tts_model(
    name: str = "F5TTS_v1_Base",
    tokenizer: str = "pinyin",
    vocab_path: str | None = None,
    tokenizer_path: str | None = None,
    backbone: str = "DiT",
    arch: dict[str, Any] | DictConfig | None = None,
    audio_codec: Any | DictConfig | None = None,
    text_encoder: Any | DictConfig | None = None,
    cfm_kwargs: dict[str, Any] | DictConfig | None = None,
    pretrain_ckpt_path: str | None = None,
    load_ema: bool = True,
    strict_load: bool = False,
    **_: Any,
) -> CFM:
    audio_codec = _maybe_instantiate(audio_codec)
    text_encoder = _maybe_instantiate(text_encoder)

    if text_encoder is not None and hasattr(text_encoder, "num_embeddings"):
        vocab_char_map = getattr(text_encoder, "vocab_char_map", None)
        vocab_size = int(getattr(text_encoder, "num_embeddings"))
    elif tokenizer == "byte":
        vocab_char_map = None
        vocab_size = 256
    else:
        vocab_file = tokenizer_path if tokenizer == "custom" and tokenizer_path else vocab_path
        if vocab_file is None:
            raise ValueError("Set model.vocab_path, or set model.tokenizer_path when model.tokenizer='custom'.")
        vocab_char_map, vocab_size = _load_vocab(vocab_file)

    if backbone not in BACKBONES:
        raise ValueError(f"Unknown F5-TTS backbone {backbone!r}. Available: {sorted(BACKBONES)}")

    arch_kwargs = _to_dict(arch)
    cfm_kwargs = _to_dict(cfm_kwargs)
    mean_scale = cfm_kwargs.pop("mean_scale", None)
    std_scale = cfm_kwargs.pop("std_scale", None)
    if audio_codec is not None:
        if mean_scale is not None:
            audio_codec.mean_scale = mean_scale
        if std_scale is not None:
            audio_codec.std_scale = std_scale
    audio_dim = int(getattr(audio_codec, "feature_dim", cfm_kwargs.get("num_channels", 100)))
    if text_encoder is not None and getattr(text_encoder, "is_embedding", False):
        output_dim = getattr(text_encoder, "output_dim", None)
        if output_dim is None:
            raise ValueError("Embedding text encoders must expose output_dim.")
        arch_kwargs.setdefault("precomputed_text_dim", int(output_dim))
    model_cls = BACKBONES[backbone]
    model = CFM(
        transformer=model_cls(
            **arch_kwargs,
            text_num_embeds=vocab_size,
            mel_dim=audio_dim,
        ),
        num_channels=audio_dim,
        vocab_char_map=vocab_char_map,
        text_encoder=text_encoder,
        audio_codec=audio_codec,
        **cfm_kwargs,
    )
    model.name = name

    if pretrain_ckpt_path:
        load_f5_checkpoint(model, pretrain_ckpt_path, load_ema=load_ema, strict=strict_load)

    return model
