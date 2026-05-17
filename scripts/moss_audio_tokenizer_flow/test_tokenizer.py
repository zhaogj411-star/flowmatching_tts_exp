"""Quick shape test for MOSS-Audio-Tokenizer.

Run from Mossland repo root, for example:

    PYTHONPATH=. python scripts/moss_audio_tokenizer_flow/test_tokenizer.py

This uses the same tokenizer loading and encode/decode calls as ``prepare.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModel


def _default_checkpoint() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "ckpt" / "MOSS-Audio-Tokenizer-V2"


def _shape(x: torch.Tensor | None) -> str:
    if x is None:
        return "None"
    return f"{tuple(x.shape)}, dtype={x.dtype}, device={x.device}"


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description="Test MOSS-Audio-Tokenizer latent/recon tensor shapes.")
    parser.add_argument(
        "--checkpoint",
        default=str(_default_checkpoint()),
        help="MOSS-Audio-Tokenizer HF folder or hub id. Default: repo ckpt/MOSS-Audio-Tokenizer-V2",
    )
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--duration_seconds",
        type=float,
        default=1.0,
        help="Random waveform duration. Ignored when --num_samples is set.",
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=None,
        help="Random waveform length in samples. Defaults to duration_seconds * model.sampling_rate.",
    )
    parser.add_argument(
        "--codec_chunk_duration",
        type=float,
        default=None,
        help="Optional chunk_duration passed to model.encode/model.decode, same as prepare.py.",
    )
    parser.add_argument(
        "--decode_first_n_quantizer_layers",
        type=int,
        default=None,
        help="If set, decode only the first N RVQ layers, same as prepare.py.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested device={args.device}, but CUDA is not available.")

    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    ckpt = Path(args.checkpoint).expanduser()
    print(f"[test-tokenizer] checkpoint={ckpt}")
    print(f"[test-tokenizer] device={args.device}")

    config = AutoConfig.from_pretrained(str(ckpt), trust_remote_code=True)
    config.attention_implementation = "flash_attention_2"
    if hasattr(config, "compute_dtype"):
        config.compute_dtype = "bf16"
    model = AutoModel.from_pretrained(str(ckpt), trust_remote_code=True, config=config).eval()
    if hasattr(model, "set_attention_implementation"):
        model.set_attention_implementation("flash_attention_2")
    if hasattr(model, "set_compute_dtype"):
        model.set_compute_dtype("bf16")
    model = model.to(args.device)
    print(
        "[test-tokenizer] attention_implementation="
        f"{getattr(model.config, 'attention_implementation', 'unknown')}",
        flush=True,
    )

    sample_rate = int(model.sampling_rate)
    channels = int(model.config.number_channels)
    num_samples = args.num_samples
    if num_samples is None:
        num_samples = int(round(float(args.duration_seconds) * sample_rate))
    if num_samples <= 0:
        raise ValueError(f"num_samples must be > 0, got {num_samples}")

    wav = torch.randn(args.batch_size, channels, num_samples, device=args.device) * 0.1

    codec_extra: dict[str, float] = {}
    if args.codec_chunk_duration is not None:
        codec_extra["chunk_duration"] = float(args.codec_chunk_duration)

    enc = model.encode(wav, return_dict=True, **codec_extra)
    codes = enc.audio_codes
    if codes is None:
        raise RuntimeError("model.encode returned no audio_codes.")
    decode_codes = codes
    if args.decode_first_n_quantizer_layers is not None:
        decode_codes = decode_codes[: int(args.decode_first_n_quantizer_layers)]

    dec = model.decode(decode_codes, return_dict=True, **codec_extra)
    recon = dec.audio

    print(f"input wav: {_shape(wav)}")
    print(f"audio_codes / discrete latent: {_shape(codes)}")
    print(f"audio_codes_lengths: {_shape(enc.audio_codes_lengths)}")
    print(f"encoder_hidden_states / continuous latent: {_shape(enc.encoder_hidden_states)}")
    print(f"decode input codes: {_shape(decode_codes)}")
    print(f"recon audio: {_shape(recon)}")
    print(f"recon audio_lengths: {_shape(dec.audio_lengths)}")


if __name__ == "__main__":
    main()
