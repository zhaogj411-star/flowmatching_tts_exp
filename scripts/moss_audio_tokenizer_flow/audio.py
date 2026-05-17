from __future__ import annotations

import numpy as np
import torch
import torchaudio
from torch import nn


def onesided_stft_freq_bins(n_fft: int) -> int:
    return n_fft // 2 + 1


def onesided_stft_num_frames(num_samples: int, n_fft: int, hop_length: int, center: bool = True) -> int:
    """Match ``torch.stft(..., onesided=True)`` time bins for the given length.

    Uses a zero waveform probe so behavior stays aligned with PyTorch versions.
    """
    if hop_length <= 0 or n_fft <= 0:
        raise ValueError("hop_length and n_fft must be positive")
    dev = torch.device("cpu")
    wav = torch.zeros(1, int(num_samples), device=dev)
    window = torch.hann_window(int(n_fft), device=dev)
    spec = torch.stft(
        wav.reshape(-1).float(),
        n_fft=int(n_fft),
        hop_length=int(hop_length),
        window=window,
        center=center,
        onesided=True,
        return_complex=True,
    )
    return int(spec.shape[-1])


def validate_stft_patch_grid(
    num_samples: int,
    n_fft: int,
    hop_length: int,
    patch_size_freq: int,
    patch_size_time: int,
    *,
    center: bool = True,
) -> tuple[int, int]:
    """Ensure STFT(F,T) needs no extra zero-pad before patch Conv (F,T multiples of patch sizes).

    Returns ``(F, T)``. Raises ``ValueError`` if misaligned.
    """
    f = onesided_stft_freq_bins(n_fft)
    t = onesided_stft_num_frames(num_samples, n_fft, hop_length, center=center)
    if f % patch_size_freq:
        raise ValueError(
            f"STFT freq bins F={f} (n_fft={n_fft}) is not divisible by patch_size_freq={patch_size_freq}. "
            "Choose n_fft such that (n_fft//2+1) % patch_size_freq == 0 (e.g. n_fft=1022 → F=512 when patch_size_freq=8)."
        )
    if t % patch_size_time:
        raise ValueError(
            f"STFT time frames T={t} for num_samples={num_samples} is not divisible by patch_size_time={patch_size_time}. "
            "Use num_samples % hop_length == 0 and pick length so T matches your patch (see onesided_stft_num_frames)."
        )
    return f, t


def load_audio(path: str, sample_rate: int, channels: int) -> torch.Tensor:
    """Load audio as float tensor [C, T], resampled and channel-normalized."""
    try:
        wav, sr = torchaudio.load(path)
    except Exception:
        import soundfile as sf

        data, sr = sf.read(path, dtype="float32", always_2d=True)
        wav = torch.from_numpy(np.transpose(data, [1, 0]))

    wav = wav.float()
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    if channels == 1:
        wav = wav.mean(dim=0, keepdim=True)
    elif wav.shape[0] == 1:
        wav = wav.repeat(channels, 1)
    elif wav.shape[0] > channels:
        wav = wav[:channels]
    return wav.clamp(-1.0, 1.0).contiguous()


def save_audio(path: str, wav: torch.Tensor, sample_rate: int) -> None:
    wav = wav.detach().cpu().float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.ndim == 3:
        wav = wav.squeeze(0)
    wav = wav.clamp(-1.0, 1.0)
    fmt = path.rsplit(".", 1)[-1].lower()
    torchaudio.save(path, wav, sample_rate, format=fmt)


class FlowDecFeatureExtractor(nn.Module):
    """FlowDec-style complex STFT with amplitude compression.

    Tensors are exposed to the network as real-valued channels:
    [B, C, F, T] complex <-> [B, 2*C, F, T] real.
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        n_fft: int = 1024,
        hop_length: int = 256,
        alpha: float = 0.5,
        beta: float = 0.15,
        center: bool = True,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.alpha = alpha
        self.beta = beta
        self.center = center
        self.register_buffer("window", torch.hann_window(n_fft), persistent=False)

    def waveform_to_feature(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.ndim == 2:
            wav = wav.unsqueeze(0)
        b, c, t = wav.shape
        spec = torch.stft(
            wav.reshape(b * c, t).float(),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=self.center,
            onesided=True,
            return_complex=True,
        ).reshape(b, c, self.n_fft // 2 + 1, -1)
        if self.alpha != 1.0:
            spec = spec.abs().pow(self.alpha) * torch.exp(1j * spec.angle())
        spec = spec * self.beta
        return torch.view_as_real(spec).permute(0, 1, 4, 2, 3).reshape(b, c * 2, spec.shape[-2], spec.shape[-1])

    def feature_to_waveform(self, feat: torch.Tensor, length: int) -> torch.Tensor:
        b, two_c, f, frames = feat.shape
        if two_c % 2 != 0:
            raise ValueError(f"Expected even channel count for real/imag pairs, got {two_c}")
        c = two_c // 2
        spec = feat.reshape(b, c, 2, f, frames).permute(0, 1, 3, 4, 2).contiguous()
        spec = torch.view_as_complex(spec.float())
        spec = spec / self.beta
        if self.alpha != 1.0:
            spec = spec.abs().pow(1.0 / self.alpha) * torch.exp(1j * spec.angle())
        wav = torch.istft(
            spec.reshape(b * c, f, frames),
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            window=self.window,
            center=self.center,
            onesided=True,
            length=length,
        ).reshape(b, c, length)
        return wav.clamp(-1.0, 1.0)

