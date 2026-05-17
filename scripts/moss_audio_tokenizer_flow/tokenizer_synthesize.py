"""Minimal MOSS-Audio-Tokenizer inference scripts.

Edit the constants below, then run from the Mossland repo root:

    PYTHONPATH=. python scripts/moss_audio_tokenizer_flow/tokenizer_synthesize.py
"""

from __future__ import annotations

from pathlib import Path

import torch
import torchaudio
from transformers import AutoConfig, AutoModel


# -----------------------------------------------------------------------------
# Hard-coded config. Edit these values directly.
# -----------------------------------------------------------------------------

CHECKPOINT: Path = Path("ckpt/MOSS-Audio-Tokenizer-V2")
INPUT_PATH: Path = Path("/inspire/qb-ilm2/project/embodied-multimodality/public/zhaoguojie/data/codec_recon_tokenizer_flow_v2/43/98/115.梁静茹-勇气.4398a82315ae1af13eac1d94db15c9c091431928_recon.mp3")
OUTPUT_PATH: Path = Path("./output/moss_tokenizer/output_recon.mp3")

DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
MAX_INPUT_DURATION_SECONDS: float | None = 300.0
CODEC_CHUNK_DURATION: float | None = None
DECODE_FIRST_N_QUANTIZER_LAYERS: int | None = None


def load_waveform(path: Path, target_sr: int, num_channels: int) -> torch.Tensor:
    """Load audio as [channels, samples], then match tokenizer sample rate/channels."""
    wav, sr = torchaudio.load(str(path))

    if sr != target_sr:
        wav = torchaudio.functional.resample(wav, sr, target_sr)

    if num_channels == 1:
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
    else:
        if wav.shape[0] == 1:
            wav = wav.repeat(num_channels, 1)
        elif wav.shape[0] > num_channels:
            wav = wav[:num_channels]

    if MAX_INPUT_DURATION_SECONDS is not None and MAX_INPUT_DURATION_SECONDS > 0:
        max_samples = int(MAX_INPUT_DURATION_SECONDS * target_sr)
        wav = wav[..., :max_samples]

    return wav.clamp(-1.0, 1.0).float().contiguous()


def trim_to_downsample_multiple(wav: torch.Tensor, downsample_rate: int) -> torch.Tensor:
    usable_samples = (wav.shape[-1] // downsample_rate) * downsample_rate
    if usable_samples <= 0:
        raise ValueError(
            f"Input is too short: {wav.shape[-1]} samples, downsample_rate={downsample_rate}"
        )
    return wav[..., :usable_samples].contiguous()


def save_waveform(path: Path, wav: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = wav.detach().cpu().float().clamp(-1.0, 1.0)
    if wav.dim() == 1:
        wav = wav.unsqueeze(0)
    torchaudio.save(str(path), wav, sample_rate, format=path.suffix.lower().lstrip(".") or "wav")


@torch.no_grad()
def main() -> None:
    if DEVICE.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested DEVICE={DEVICE}, but CUDA is not available.")

    checkpoint = CHECKPOINT.expanduser()
    input_path = INPUT_PATH.expanduser()
    output_path = OUTPUT_PATH.expanduser()

    print(f"[tokenizer] checkpoint={checkpoint}")
    print(f"[tokenizer] input={input_path}")
    print(f"[tokenizer] output={output_path}")
    print(f"[tokenizer] device={DEVICE}", flush=True)

    config = AutoConfig.from_pretrained(str(checkpoint), trust_remote_code=True)
    config.attention_implementation = "flash_attention_2"
    if hasattr(config, "compute_dtype"):
        config.compute_dtype = "bf16"
    model = AutoModel.from_pretrained(str(checkpoint), trust_remote_code=True, config=config).eval()
    if hasattr(model, "set_attention_implementation"):
        model.set_attention_implementation("flash_attention_2")
    if hasattr(model, "set_compute_dtype"):
        model.set_compute_dtype("bf16")
    model = model.to(DEVICE)
    print(
        "[tokenizer] attention_implementation="
        f"{getattr(model.config, 'attention_implementation', 'unknown')}",
        flush=True,
    )

    sample_rate = int(model.sampling_rate)
    num_channels = int(model.config.number_channels)
    downsample_rate = int(model.config.downsample_rate)

    wav = load_waveform(input_path, sample_rate, num_channels)
    wav = trim_to_downsample_multiple(wav, downsample_rate)
    wav_batch = wav.unsqueeze(0).to(DEVICE)

    codec_extra: dict[str, float] = {}
    if CODEC_CHUNK_DURATION is not None:
        codec_extra["chunk_duration"] = float(CODEC_CHUNK_DURATION)

    print(f"[tokenizer] waveform={tuple(wav_batch.shape)}, sr={sample_rate}", flush=True)
    enc = model.encode(wav_batch, return_dict=True, **codec_extra)
    codes = enc.audio_codes
    if codes is None:
        raise RuntimeError("model.encode returned no audio_codes.")
    print(f"[tokenizer] audio_codes={tuple(codes.shape)}", flush=True)

    if DECODE_FIRST_N_QUANTIZER_LAYERS is not None:
        codes = codes[: int(DECODE_FIRST_N_QUANTIZER_LAYERS)]
        print(f"[tokenizer] decode first {codes.shape[0]} quantizer layer(s)", flush=True)

    dec = model.decode(codes, return_dict=True, **codec_extra)
    recon = dec.audio.squeeze(0)
    print(f"[tokenizer] recon={tuple(recon.shape)}", flush=True)

    save_waveform(output_path, recon, sample_rate)
    print(f"[tokenizer] saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()
