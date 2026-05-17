from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

import torch

from scripts.f5_tts.external.audiodit.dac_vae import DAC
from scripts.f5_tts.model.modules import MelSpec
from scripts.f5_tts.representations.base import CodecOutput


def _as_device(device: torch.device | str | None) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _to_batched_waveform(
    wav: torch.Tensor,
    *,
    audio_channels: int | None = None,
    mixdown: bool = False,
    strict_channels: bool = False,
) -> torch.Tensor:
    if wav.ndim == 1:
        wav = wav.unsqueeze(0).unsqueeze(0)
    elif wav.ndim == 2:
        # Public codec API treats 2-D input as [B, samples]. Dataset loaders
        # should batch stereo as [B, channels, samples] before calling.
        wav = wav.unsqueeze(1)
    elif wav.ndim != 3:
        raise ValueError(f"Expected wav with shape [N], [B,N], or [B,C,N], got {tuple(wav.shape)}")

    if mixdown and wav.shape[1] > 1:
        wav = wav.mean(dim=1, keepdim=True)

    if audio_channels is not None:
        expected_channels = int(audio_channels)
        if expected_channels < 1:
            raise ValueError("audio_channels must be >= 1.")
        if wav.shape[1] != expected_channels:
            if strict_channels:
                raise ValueError(
                    f"Expected waveform with {expected_channels} channel(s), got {wav.shape[1]}. "
                    "Use a codec/checkpoint trained for this channel count, or downmix before encoding."
                )
            if expected_channels == 1:
                wav = wav.mean(dim=1, keepdim=True)
            elif wav.shape[1] == 1:
                wav = wav.expand(-1, expected_channels, -1)
            elif wav.shape[1] > expected_channels:
                wav = wav[:, :expected_channels, :]
            else:
                repeat = (expected_channels + wav.shape[1] - 1) // wav.shape[1]
                wav = wav.repeat(1, repeat, 1)[:, :expected_channels, :]
    return wav.contiguous()


def _time_major(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected audio features [B,C,T] or [B,T,C], got {tuple(features.shape)}")
    # Most codecs in this repo emit [B, C, T]. Keep [B, T, C] as-is when the
    # middle axis is clearly the temporal one.
    if features.shape[1] <= features.shape[2]:
        return features.transpose(1, 2).contiguous()
    return features.contiguous()


def _channel_major(features: torch.Tensor, feature_dim: int | None = None) -> torch.Tensor:
    if features.ndim == 2:
        features = features.unsqueeze(0)
    if features.ndim != 3:
        raise ValueError(f"Expected audio features [B,T,C] or [B,C,T], got {tuple(features.shape)}")
    if feature_dim is not None:
        if features.shape[-1] == feature_dim:
            return features.transpose(1, 2).contiguous()
        if features.shape[1] == feature_dim:
            return features.contiguous()
    # Default trainer representation is [B, T, C].
    return features.transpose(1, 2).contiguous()


def _validate_std_scale(std_scale: Any) -> torch.Tensor:
    std = torch.as_tensor(std_scale, dtype=torch.float32)
    if torch.any(std <= 0):
        raise ValueError("std_scale must be > 0.")
    return std


def _feature_stat(stat: Any, features: torch.Tensor) -> torch.Tensor:
    stat = torch.as_tensor(stat, device=features.device, dtype=features.dtype)
    if stat.numel() == 1:
        return stat
    if stat.ndim == 1 and features.ndim >= 2:
        if stat.numel() == features.shape[-1]:
            return stat.view(*([1] * (features.ndim - 1)), -1)
        if features.ndim == 3 and stat.numel() == features.shape[1]:
            return stat.view(1, -1, 1)
    return stat


def _last_conv1d_out_channels(module: torch.nn.Module) -> int | None:
    for child in reversed(list(module.modules())):
        if isinstance(child, torch.nn.Conv1d):
            return int(child.out_channels)
    return None


def _load_vocoder(
    vocoder_name: str,
    is_local: bool,
    local_path: str | os.PathLike[str] | None,
    device: torch.device,
):
    if vocoder_name == "vocos":
        from huggingface_hub import hf_hub_download
        from vocos import Vocos
        from vocos.feature_extractors import EncodecFeatures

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
            repo_src = Path(__file__).resolve().parents[3] / "F5-TTS-main" / "src"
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


class MelAudioCodec:
    """Mel spectrogram encoder plus optional vocoder decoder.

    The public representation is always [B, T, C]. The underlying F5 modules and
    vocoders still use [B, C, T], so conversion is contained here.
    """

    name = "mel"

    def __init__(
        self,
        target_sample_rate: int = 24_000,
        hop_length: int = 256,
        n_mel_channels: int = 100,
        n_fft: int = 1024,
        win_length: int = 1024,
        mel_spec_type: str = "vocos",
        audio_channels: int = 1,
        decoder_name: str | None = None,
        is_local_decoder: bool = False,
        local_decoder_path: str | os.PathLike[str] | None = None,
        load_decoder: bool = False,
        mean_scale: float | list[float] | torch.Tensor = 0.0,
        std_scale: float | list[float] | torch.Tensor = 1.0,
        **_: Any,
    ) -> None:
        self.sample_rate = int(target_sample_rate)
        self.target_sample_rate = int(target_sample_rate)
        self.hop_length = int(hop_length)
        self.audio_channels = int(audio_channels)
        if self.audio_channels < 1:
            raise ValueError("audio_channels must be >= 1.")
        self.n_mel_channels = int(n_mel_channels)
        self.feature_dim = self.n_mel_channels * self.audio_channels
        self.n_fft = int(n_fft)
        self.win_length = int(win_length)
        self.mel_spec_type = mel_spec_type
        self.decoder_name = decoder_name or mel_spec_type
        self.is_local_decoder = bool(is_local_decoder)
        self.local_decoder_path = local_decoder_path
        self.mean_scale = torch.as_tensor(mean_scale, dtype=torch.float32)
        self.std_scale = _validate_std_scale(std_scale)
        self._mel_spec = MelSpec(
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            n_mel_channels=self.n_mel_channels,
            target_sample_rate=self.target_sample_rate,
            mel_spec_type=self.mel_spec_type,
        )
        self._decoder = None
        self._decoder_device: torch.device | None = None
        if load_decoder:
            self._ensure_decoder(_as_device(None))

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / self.hop_length

    def lengths_from_samples(self, sample_lengths: torch.Tensor | int) -> torch.Tensor | int:
        if torch.is_tensor(sample_lengths):
            return torch.div(sample_lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor")
        return (int(sample_lengths) + self.hop_length - 1) // self.hop_length

    def normalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        mean = _feature_stat(self.mean_scale, features)
        std = _feature_stat(self.std_scale, features)
        return (features - mean) / std

    def denormalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        mean = _feature_stat(self.mean_scale, features)
        std = _feature_stat(self.std_scale, features)
        return features * std + mean

    normalize_features = normalize_audio
    denormalize_features = denormalize_audio

    def encode(
        self,
        wav: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> CodecOutput:
        device = _as_device(device) if device is not None else wav.device
        wav = _to_batched_waveform(wav, audio_channels=self.audio_channels).to(device=device, dtype=torch.float32)
        batch_size, channels, samples = wav.shape
        self._mel_spec = self._mel_spec.to(device)
        mel = self._mel_spec(wav.reshape(batch_size * channels, samples)).float()  # [B*C, mel, T]
        mel = mel.reshape(batch_size, channels, self.n_mel_channels, mel.shape[-1])
        mel = mel.permute(0, 3, 1, 2).reshape(batch_size, mel.shape[-1], self.feature_dim)
        frame_lengths = self.lengths_from_samples(lengths.to(device)) if lengths is not None else None
        return CodecOutput(features=self.normalize_audio(mel.contiguous()), lengths=frame_lengths)

    def _ensure_decoder(self, device: torch.device):
        if self._decoder is None:
            self._decoder = _load_vocoder(
                self.decoder_name,
                is_local=self.is_local_decoder,
                local_path=self.local_decoder_path,
                device=device,
            )
        elif self._decoder_device != device:
            self._decoder = self._decoder.to(device)
        self._decoder_device = device
        return self._decoder

    @torch.no_grad()
    def decode(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        device = _as_device(device) if device is not None else features.device
        mel = self.denormalize_audio(features.to(device=device, dtype=torch.float32))
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        if mel.ndim != 3:
            raise ValueError(f"Expected mel features [B,T,C] or [B,C,T], got {tuple(mel.shape)}")
        if mel.shape[-1] == self.feature_dim:
            mel = mel.reshape(mel.shape[0], mel.shape[1], self.audio_channels, self.n_mel_channels)
            mel = mel.permute(0, 2, 3, 1).contiguous()
        elif mel.shape[1] == self.feature_dim:
            mel = mel.reshape(mel.shape[0], self.audio_channels, self.n_mel_channels, mel.shape[-1])
        else:
            raise ValueError(
                "Expected mel feature dim "
                f"{self.feature_dim} (= {self.audio_channels} channels * {self.n_mel_channels} mel bins), "
                f"got {tuple(mel.shape)}"
            )
        batch_size, channels, _, frames = mel.shape
        mel = mel.reshape(batch_size * channels, self.n_mel_channels, frames)
        vocoder = self._ensure_decoder(device)
        if self.decoder_name == "vocos":
            audio = vocoder.decode(mel)
        elif self.decoder_name == "bigvgan":
            audio = vocoder(mel)
        else:
            raise ValueError(f"Unsupported mel decoder: {self.decoder_name}")
        if audio.ndim == 3 and audio.shape[1] == 1:
            audio = audio.squeeze(1)
        audio = audio.reshape(batch_size, channels, -1)
        if channels == 1:
            audio = audio.squeeze(1)
        return audio.float()


class DACVaeWrapper(torch.nn.Module):
    """Thin wrapper around the local DAC VAE with a uniform encode/decode interface."""

    def __init__(self, dac_path: str) -> None:
        super().__init__()
        dac = DAC.load(dac_path)
        dac.eval()
        self.dac = dac
        self.sample_rate = int(dac.sample_rate)
        self.hop_length = int(dac.hop_length)

    def _param_dtype(self) -> torch.dtype:
        try:
            return next(self.dac.parameters()).dtype
        except StopIteration:
            return torch.float32

    def encode(self, audio: torch.Tensor) -> torch.Tensor:
        x = audio
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = x.to(self._param_dtype())
        with torch.no_grad():
            x = self.dac.preprocess(x, self.sample_rate)
            result = self.dac.encode(x)
        z = result[0] if isinstance(result, (tuple, list)) else result
        if hasattr(z, "sample"):
            z = z.sample()
        return z.float()

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        self.dac.to(dtype=torch.float32)
        audio = self.dac.decode(latents.float())
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        return audio.float()


class DACAudioCodec:
    """DAC VAE codec adapter.

    The loaded DAC wrapper emits [B, C, T]; this adapter exposes [B, T, C]. Set
    load_model=false when this object is only used as a model-dimension spec.
    Stereo requires a VAE checkpoint whose first encoder conv and final decoder
    conv are both trained with two audio channels.
    """

    name = "dac"

    def __init__(
        self,
        dac_path: str,
        sample_rate: int = 48_000,
        hop_length: int = 960,
        feature_dim: int = 128,
        audio_channels: int = 1,
        max_frames: int | None = None,
        load_model: bool = True,
        mean_scale: float | list[float] | torch.Tensor = 0.0,
        std_scale: float | list[float] | torch.Tensor = 1.0,
        **_: Any,
    ) -> None:
        self.dac_path = str(dac_path)
        self.sample_rate = int(sample_rate)
        self.target_sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.audio_channels = int(audio_channels)
        if self.audio_channels < 1:
            raise ValueError("audio_channels must be >= 1.")
        self.feature_dim = int(feature_dim)
        self.mean_scale = torch.as_tensor(mean_scale, dtype=torch.float32)
        self.std_scale = _validate_std_scale(std_scale)
        self.vae_input_channels: int | None = None
        self.vae_output_channels: int | None = None
        self.max_frames = None if max_frames is None else int(max_frames)
        self._model = None
        self._model_device: torch.device | None = None
        if load_model:
            self._ensure_model(_as_device(None))

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / self.hop_length

    def lengths_from_samples(self, sample_lengths: torch.Tensor | int) -> torch.Tensor | int:
        if torch.is_tensor(sample_lengths):
            frames = torch.div(sample_lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor")
            if self.max_frames is not None:
                frames = frames.clamp(max=self.max_frames)
            return frames
        frames = (int(sample_lengths) + self.hop_length - 1) // self.hop_length
        return min(frames, self.max_frames) if self.max_frames is not None else frames

    def normalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        mean = _feature_stat(self.mean_scale, features)
        std = _feature_stat(self.std_scale, features)
        return (features - mean) / std

    def denormalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        mean = _feature_stat(self.mean_scale, features)
        std = _feature_stat(self.std_scale, features)
        return features * std + mean

    normalize_features = normalize_audio
    denormalize_features = denormalize_audio

    def _ensure_model(self, device: torch.device):
        if self._model is None:
            self._model = DACVaeWrapper(self.dac_path).eval().to(device)
            self.sample_rate = int(getattr(self._model, "sample_rate", self.sample_rate))
            self.target_sample_rate = self.sample_rate
            self.hop_length = int(getattr(self._model, "hop_length", self.hop_length))
            self.feature_dim = int(getattr(self._model.dac, "latent_dim", self.feature_dim))
            encoder_first = self._model.dac.encoder.block[0]
            self.vae_input_channels = int(getattr(encoder_first, "in_channels", 1))
            self.vae_output_channels = _last_conv1d_out_channels(self._model.dac.decoder)
            if self.vae_input_channels != self.audio_channels or self.vae_output_channels != self.audio_channels:
                raise ValueError(
                    "DAC VAE checkpoint channel mismatch: "
                    f"requested audio_channels={self.audio_channels}, "
                    f"but checkpoint encodes {self.vae_input_channels} channel(s) "
                    f"and decodes {self.vae_output_channels} channel(s). "
                    "Current vae_128d_48k.pth is mono-only; use a stereo-trained VAE for true stereo DAC."
                )
        elif self._model_device != device:
            self._model = self._model.to(device)
        self._model_device = device
        return self._model

    def _maybe_trim(self, features: torch.Tensor, lengths: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.max_frames is None or features.shape[1] <= self.max_frames:
            return features, lengths
        features = features[:, : self.max_frames, :].contiguous()
        if lengths is not None:
            lengths = lengths.clamp(max=self.max_frames)
        return features, lengths

    @torch.no_grad()
    def encode(
        self,
        wav: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> CodecOutput:
        device = _as_device(device) if device is not None else wav.device
        wav = _to_batched_waveform(
            wav,
            audio_channels=self.audio_channels,
            strict_channels=True,
        ).to(device=device, dtype=torch.float32)
        model = self._ensure_model(device)
        latents = model.encode(wav).float()  # [B, D, T]
        features = latents.transpose(1, 2).contiguous()
        frame_lengths = self.lengths_from_samples(lengths.to(device)) if lengths is not None else None
        features, frame_lengths = self._maybe_trim(features, frame_lengths)
        return CodecOutput(features=self.normalize_audio(features), lengths=frame_lengths)

    @torch.no_grad()
    def decode(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        device = _as_device(device) if device is not None else features.device
        model = self._ensure_model(device)
        features = self.denormalize_audio(features.to(device=device, dtype=torch.float32))
        latents = _channel_major(features, feature_dim=self.feature_dim)
        audio = model.decode(latents)
        if audio.ndim == 3 and audio.shape[1] == 1:
            audio = audio.squeeze(1)
        return audio.float()


class StableAudioOpenAudioCodec:
    """stable-audio-open-1.0 Oobleck VAE codec adapter.

    Diffusers emits Oobleck latents as [B, C, T]. This adapter exposes the same
    [B, T, C] feature layout used by the F5-TTS trainer.
    """

    name = "stable_audio_open"

    def __init__(
        self,
        pretrained_model_name_or_path: str = "stabilityai/stable-audio-open-1.0",
        subfolder: str | None = "vae",
        sample_rate: int = 44_100,
        hop_length: int = 2048,
        feature_dim: int = 64,
        audio_channels: int = 2,
        strict_channels: bool = False,
        max_frames: int | None = None,
        load_model: bool = True,
        local_files_only: bool = False,
        torch_dtype: str | torch.dtype | None = None,
        mean_scale: float | list[float] | torch.Tensor = 0.0,
        std_scale: float | list[float] | torch.Tensor = 1.0,
        **_: Any,
    ) -> None:
        self.pretrained_model_name_or_path = str(pretrained_model_name_or_path)
        self.subfolder = subfolder
        self.sample_rate = int(sample_rate)
        self.target_sample_rate = int(sample_rate)
        self.hop_length = int(hop_length)
        self.feature_dim = int(feature_dim)
        self.audio_channels = int(audio_channels)
        if self.audio_channels < 1:
            raise ValueError("audio_channels must be >= 1.")
        self.strict_channels = bool(strict_channels)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.local_files_only = bool(local_files_only)
        self.torch_dtype = self._resolve_torch_dtype(torch_dtype)
        self.mean_scale = torch.as_tensor(mean_scale, dtype=torch.float32)
        self.std_scale = _validate_std_scale(std_scale)
        self._model = None
        self._model_device: torch.device | None = None
        if load_model:
            self._ensure_model(_as_device(None))

    @staticmethod
    def _resolve_torch_dtype(torch_dtype: str | torch.dtype | None) -> torch.dtype | None:
        if torch_dtype is None or isinstance(torch_dtype, torch.dtype):
            return torch_dtype
        dtype_name = str(torch_dtype)
        if dtype_name.startswith("torch."):
            dtype_name = dtype_name.split(".", 1)[1]
        dtype = getattr(torch, dtype_name, None)
        if not isinstance(dtype, torch.dtype):
            raise ValueError(f"Unsupported torch_dtype: {torch_dtype}")
        return dtype

    @property
    def frames_per_second(self) -> float:
        return self.sample_rate / self.hop_length

    def lengths_from_samples(self, sample_lengths: torch.Tensor | int) -> torch.Tensor | int:
        if torch.is_tensor(sample_lengths):
            frames = torch.div(sample_lengths + self.hop_length - 1, self.hop_length, rounding_mode="floor")
            if self.max_frames is not None:
                frames = frames.clamp(max=self.max_frames)
            return frames
        frames = (int(sample_lengths) + self.hop_length - 1) // self.hop_length
        return min(frames, self.max_frames) if self.max_frames is not None else frames

    def normalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        mean = _feature_stat(self.mean_scale, features)
        std = _feature_stat(self.std_scale, features)
        return (features - mean) / std

    def denormalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        mean = _feature_stat(self.mean_scale, features)
        std = _feature_stat(self.std_scale, features)
        return features * std + mean

    normalize_features = normalize_audio
    denormalize_features = denormalize_audio

    def _ensure_model(self, device: torch.device):
        if self._model is None:
            try:
                from diffusers import AutoencoderOobleck
            except ImportError as exc:
                raise ImportError(
                    "StableAudioOpenAudioCodec requires diffusers. Install it with "
                    "`python -m pip install diffusers`."
                ) from exc

            kwargs: dict[str, Any] = {"local_files_only": self.local_files_only}
            if self.subfolder:
                kwargs["subfolder"] = self.subfolder
            if self.torch_dtype is not None:
                kwargs["torch_dtype"] = self.torch_dtype
            self._model = AutoencoderOobleck.from_pretrained(
                self.pretrained_model_name_or_path,
                **kwargs,
            ).eval().to(device)
            downsampling_ratios = tuple(
                int(ratio) for ratio in getattr(self._model, "downsampling_ratios", (self.hop_length,))
            )
            self.hop_length = int(math.prod(downsampling_ratios))
        elif self._model_device != device:
            self._model = self._model.to(device)
        self._model_device = device
        return self._model

    @staticmethod
    def _model_dtype(model: torch.nn.Module) -> torch.dtype:
        try:
            return next(model.parameters()).dtype
        except StopIteration:
            return torch.float32

    @staticmethod
    def _latent_mode(encoded: Any) -> torch.Tensor:
        if hasattr(encoded, "latent_dist"):
            latent_dist = encoded.latent_dist
        elif isinstance(encoded, (tuple, list)):
            latent_dist = encoded[0]
        else:
            latent_dist = encoded
        if hasattr(latent_dist, "mode"):
            return latent_dist.mode()
        if hasattr(latent_dist, "sample"):
            return latent_dist.sample()
        return latent_dist

    @staticmethod
    def _decoded_audio(decoded: Any) -> torch.Tensor:
        if hasattr(decoded, "sample"):
            audio = decoded.sample
        elif isinstance(decoded, (tuple, list)):
            audio = decoded[0]
        else:
            audio = decoded
        if audio.dim() == 2:
            audio = audio.unsqueeze(1)
        return audio

    def _maybe_trim(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.max_frames is None or features.shape[1] <= self.max_frames:
            return features, lengths
        features = features[:, : self.max_frames, :].contiguous()
        if lengths is not None:
            lengths = lengths.clamp(max=self.max_frames)
        return features, lengths

    @torch.no_grad()
    def encode(
        self,
        wav: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> CodecOutput:
        device = _as_device(device) if device is not None else wav.device
        wav = _to_batched_waveform(
            wav,
            audio_channels=self.audio_channels,
            strict_channels=self.strict_channels,
        ).to(device=device, dtype=torch.float32)
        model = self._ensure_model(device)
        encoded = model.encode(wav.to(dtype=self._model_dtype(model)))
        latents = self._latent_mode(encoded).float()  # [B, 64, T]
        self.feature_dim = int(latents.shape[1])
        features = latents.transpose(1, 2).contiguous()
        frame_lengths = self.lengths_from_samples(lengths.to(device)) if lengths is not None else None
        features, frame_lengths = self._maybe_trim(features, frame_lengths)
        return CodecOutput(features=self.normalize_audio(features), lengths=frame_lengths)

    @torch.no_grad()
    def decode(
        self,
        features: torch.Tensor,
        lengths: torch.Tensor | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        device = _as_device(device) if device is not None else features.device
        model = self._ensure_model(device)
        features = self.denormalize_audio(features.to(device=device, dtype=torch.float32))
        latents = _channel_major(features, feature_dim=self.feature_dim)
        decoded = model.decode(latents.to(dtype=self._model_dtype(model)))
        audio = self._decoded_audio(decoded).float()
        if audio.ndim == 3 and audio.shape[1] == 1:
            audio = audio.squeeze(1)
        return audio.float()
