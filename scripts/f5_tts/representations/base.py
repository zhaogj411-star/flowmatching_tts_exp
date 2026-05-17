from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import torch


@dataclass
class CodecOutput:
    """Time-major audio representation used by the trainer.

    features is always [B, T, C], where T is the audio-token/frame axis and C is
    the representation dimension (mel bins, DAC latent channels, etc.).
    """

    features: torch.Tensor
    lengths: torch.Tensor | None = None
    metadata: dict[str, Any] | None = None


@dataclass
class TextEncoderOutput:
    """Text representation used by CFM/backbones.

    tokens is either integer ids [B, T] or continuous embeddings [B, T, D].
    """

    tokens: torch.Tensor
    lengths: torch.Tensor | None = None
    is_embedding: bool = False
    metadata: dict[str, Any] | None = None


class AudioCodec(Protocol):
    name: str
    sample_rate: int
    hop_length: int
    feature_dim: int

    def encode(self, wav: torch.Tensor, lengths: torch.Tensor | None = None, *, device: torch.device | str | None = None) -> CodecOutput:
        ...

    def decode(self, features: torch.Tensor, lengths: torch.Tensor | None = None, *, device: torch.device | str | None = None) -> torch.Tensor:
        ...

    def normalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        ...

    def denormalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        ...

    def lengths_from_samples(self, sample_lengths: torch.Tensor | int) -> torch.Tensor | int:
        ...


class TextEncoder(Protocol):
    name: str
    is_embedding: bool

    def encode(self, texts: list[str], *, device: torch.device | str | None = None) -> TextEncoderOutput:
        ...
