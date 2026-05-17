from __future__ import annotations

try:
    from scripts.f5_tts.model.backbones.dit import DiT
    from scripts.f5_tts.model.backbones.mmdit import MMDiT
    from scripts.f5_tts.model.backbones.unett import UNetT
    from scripts.f5_tts.model.builder import build_f5_tts_model, load_f5_checkpoint
except ModuleNotFoundError as exc:
    if exc.name not in {"x_transformers", "torchdiffeq"}:
        raise
    DiT = None
    MMDiT = None
    UNetT = None
    build_f5_tts_model = None
    load_f5_checkpoint = None

try:
    from scripts.f5_tts.model.cfm import CFM
except ModuleNotFoundError as exc:
    if exc.name != "torchdiffeq":
        raise
    CFM = None

__all__ = ["CFM", "DiT", "MMDiT", "UNetT", "build_f5_tts_model", "load_f5_checkpoint"]
