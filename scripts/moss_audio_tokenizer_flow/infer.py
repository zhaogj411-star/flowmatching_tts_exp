from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from scripts.moss_audio_tokenizer_flow.audio import load_audio, save_audio
from scripts.moss_audio_tokenizer_flow.dataset import AUDIO_EXTS
from scripts.moss_audio_tokenizer_flow.models import MossAudioTokenizerFlow


def _audio_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return [p for p in sorted(path.rglob("*")) if p.is_file() and p.suffix.lower() in AUDIO_EXTS]


def _state_dict_from_checkpoint(path: str) -> dict[str, torch.Tensor]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    state = (
        ckpt.get("ema_model_state_dict")
        or ckpt.get("model_state_dict")
        or ckpt.get("state_dict")
        or ckpt.get("module")
        or ckpt
    )
    cleaned = {}
    for key, value in state.items():
        changed = True
        while changed:
            changed = False
            for prefix in ("module.", "model.", "_orig_mod.", "ema.ema_model."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    changed = True
        cleaned[key] = value
    return cleaned


def load_model(config: str, checkpoint: str, device: str) -> MossAudioTokenizerFlow:
    cfg = OmegaConf.load(config)
    model_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    model_cfg.pop("_target_", None)
    # 旧版 yaml 曾把分块参数写在 model 下；构造时已不支持，避免 TypeError。
    model_cfg.pop("decode_chunk_size", None)
    model_cfg.pop("decode_overlap", None)
    model = MossAudioTokenizerFlow(**model_cfg)
    missing, unexpected = model.load_state_dict(_state_dict_from_checkpoint(checkpoint), strict=False)
    if missing:
        print(f"Missing keys: {len(missing)}")
    if unexpected:
        print(f"Unexpected keys: {len(unexpected)}")
    return model.to(device).eval()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Enhance MOSS-Audio-Tokenizer reconstructed audio with a flow model.")
    parser.add_argument("--config", required=True, help="Experiment yaml, e.g. scripts/configs/experiment/moss_audio_tokenizer_flow.yaml")
    parser.add_argument("--checkpoint", required=True, help="Accelerate checkpoint or exported model state dict")
    parser.add_argument("--input", required=True, help="A coarse audio file or directory")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument(
        "--segment_batch_size",
        type=int,
        default=1,
        help="Batch this many fixed-length segments from one long audio during enhance().",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--ext", default=".wav")
    args = parser.parse_args()

    model = load_model(args.config, args.checkpoint, args.device)
    in_root = Path(args.input).resolve()
    out_root = Path(args.output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    for path in tqdm(_audio_files(in_root)):
        rel = path.relative_to(in_root) if in_root.is_dir() else Path(path.name)
        out_path = out_root / rel.parent / f"{path.stem}_flow{args.ext}"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wav = load_audio(str(path), model.sample_rate, model.channels).unsqueeze(0).to(args.device)
        enhanced = model.enhance(
            wav,
            steps=args.steps,
            progress=True,
            segment_batch_size=args.segment_batch_size,
        ).squeeze(0)
        save_audio(str(out_path), enhanced, model.sample_rate)


if __name__ == "__main__":
    main()
