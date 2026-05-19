"""
ein notation:
b - batch
n - sequence
nt - text sequence
nw - raw wave length
d - dimension
"""
# ruff: noqa: F722 F821

from __future__ import annotations

from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torchdiffeq import odeint

from scripts.f5_tts.model.utils import (
    exists,
    get_epss_timesteps,
    lens_to_mask,
    list_str_to_idx,
    list_str_to_tensor,
    mask_from_frac_lengths,
)
from scripts.f5_tts.representations.base import TextEncoderOutput


class CFM(nn.Module):
    def __init__(
        self,
        transformer: nn.Module,
        sigma=0.0,
        odeint_kwargs: dict = dict(
            # atol = 1e-5,
            # rtol = 1e-5,
            method="euler"  # 'midpoint'
        ),
        audio_drop_prob=0.3,
        text_drop_prob=0.2,
        num_channels=None,
        frac_lengths_mask: tuple[float, float] = (0.7, 1.0),
        vocab_char_map: dict[str:int] | None = None,
        text_encoder: Any | None = None,
        audio_codec: Any | None = None,
    ):
        super().__init__()

        self.frac_lengths_mask = frac_lengths_mask
        self.audio_codec = audio_codec
        num_channels = num_channels or getattr(audio_codec, "feature_dim", None)
        if num_channels is None:
            raise ValueError("num_channels is required when audio_codec is not provided.")
        self.num_channels = int(num_channels)

        # classifier-free guidance
        self.audio_drop_prob = float(audio_drop_prob)
        self.text_drop_prob = float(text_drop_prob)

        # transformer
        self.transformer = transformer
        dim = transformer.dim
        self.dim = dim

        # conditional flow related
        self.sigma = sigma

        # sampling related
        self.odeint_kwargs = odeint_kwargs

        # vocab map for tokenization
        self.vocab_char_map = vocab_char_map
        self.text_encoder = text_encoder

    @property
    def device(self):
        return next(self.parameters()).device

    def _encode_raw_audio(
        self,
        wav: torch.Tensor,
        lengths: torch.Tensor | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if self.audio_codec is None or not hasattr(self.audio_codec, "encode"):
            raise RuntimeError("Raw waveform input requires an audio_codec with encode().")

        encoded = self.audio_codec.encode(wav, lengths=lengths, device=device)
        features = encoded.features.to(device=device)
        encoded_lengths = encoded.lengths.to(device=device, dtype=torch.long) if encoded.lengths is not None else None
        return features, encoded_lengths

    def _denormalize_audio(self, features: torch.Tensor) -> torch.Tensor:
        if self.audio_codec is not None and hasattr(self.audio_codec, "denormalize_audio"):
            return self.audio_codec.denormalize_audio(features)
        return features

    def _legacy_encode_text(self, text: list[str], device: torch.device) -> TextEncoderOutput:
        if exists(self.vocab_char_map):
            tokens = list_str_to_idx(text, self.vocab_char_map).to(device)
        else:
            tokens = list_str_to_tensor(text).to(device)
        lengths = (tokens != -1).sum(dim=1).long()
        return TextEncoderOutput(tokens=tokens, lengths=lengths, is_embedding=False)

    def _prepare_text(
        self,
        text: int["b nt"] | float["b nt d"] | list[str],
        device: torch.device,
        text_lens: int["b"] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if isinstance(text, list):
            encoded = self.text_encoder.encode(text, device=device) if self.text_encoder is not None else self._legacy_encode_text(text, device)
            tokens = encoded.tokens.to(device)
            lengths = encoded.lengths.to(device) if encoded.lengths is not None else None
            return tokens, lengths

        text = text.to(device)
        if text_lens is not None:
            text_lens = text_lens.to(device=device, dtype=torch.long)
        elif text.ndim == 2:
            text_lens = (text != -1).sum(dim=-1).long()
        elif text.ndim == 3:
            text_lens = torch.full((text.shape[0],), text.shape[1], device=device, dtype=torch.long)
        return text, text_lens

    def _text_lengths_for_duration(self, text: torch.Tensor, text_lens: torch.Tensor | None) -> torch.Tensor:
        if text_lens is not None:
            return text_lens.to(device=text.device, dtype=torch.long)
        if text.ndim == 2:
            return (text != -1).sum(dim=-1).long()
        if text.ndim == 3:
            return torch.full((text.shape[0],), text.shape[1], device=text.device, dtype=torch.long)
        raise ValueError(f"Unsupported text tensor shape: {tuple(text.shape)}")

    @torch.no_grad()
    def sample(
        self,
        cond: float["b n d"] | float["b nw"],
        text: int["b nt"] | list[str],
        duration: int | int["b"],
        *,
        lens: int["b"] | None = None,
        steps=32,
        cfg_strength=1.0,
        sway_sampling_coef=None,
        seed: int | None = None,
        max_duration=65536,
        vocoder: Callable[[float["b d n"]], float["b nw"]] | None = None,
        use_epss=True,
        no_ref_audio=False,
        duplicate_test=False,
        t_inter=0.1,
        edit_mask=None,
        text_lens: int["b"] | None = None,
        return_trajectory=True,
        sample_dtype: torch.dtype | None = None,
    ):
        self.eval()
        # raw wave

        if lens is not None:
            lens = lens.to(device=cond.device, dtype=torch.long)
        if cond.ndim == 2:
            cond, lens = self._encode_raw_audio(cond, lens, self.device)

        model_dtype = next(self.parameters()).dtype
        sample_dtype = sample_dtype or model_dtype
        cond = cond.to(device=self.device, dtype=sample_dtype)
        if lens is not None:
            lens = lens.to(device=cond.device, dtype=torch.long)

        batch, cond_seq_len, device = *cond.shape[:2], cond.device
        if not exists(lens):
            lens = torch.full((batch,), cond_seq_len, device=device, dtype=torch.long)

        # text

        text, text_lens = self._prepare_text(text, device, text_lens=text_lens)
        if torch.is_tensor(text) and torch.is_floating_point(text):
            text = text.to(dtype=sample_dtype)
        assert text.shape[0] == batch

        # duration

        cond_mask = lens_to_mask(lens)
        if edit_mask is not None:
            cond_mask = cond_mask & edit_mask

        if isinstance(duration, int):
            duration = torch.full((batch,), duration, device=device, dtype=torch.long)

        duration = torch.maximum(
            torch.maximum(self._text_lengths_for_duration(text, text_lens), lens) + 1, duration
        )  # duration at least text/audio prompt length plus one token, so something is generated
        duration = duration.clamp(max=max_duration)
        max_duration = duration.amax()

        # duplicate test corner for inner time step oberservation
        if duplicate_test:
            test_cond = F.pad(cond, (0, 0, cond_seq_len, max_duration - 2 * cond_seq_len), value=0.0)

        cond = F.pad(cond, (0, 0, 0, max_duration - cond_seq_len), value=0.0)
        if no_ref_audio:
            cond = torch.zeros_like(cond)

        cond_mask = F.pad(cond_mask, (0, max_duration - cond_mask.shape[-1]), value=False)
        cond_mask = cond_mask.unsqueeze(-1)
        step_cond = torch.where(
            cond_mask, cond, torch.zeros_like(cond)
        )  # allow direct control (cut cond audio) with lens passed in

        if batch > 1:
            mask = lens_to_mask(duration)
        else:  # save memory and speed up, as single inference need no mask currently
            mask = None

        # neural ode

        def fn(t, x):
            # at each step, conditioning is fixed
            # step_cond = torch.where(cond_mask, cond, torch.zeros_like(cond))

            # predict flow (cond)
            if cfg_strength < 1e-5:
                pred = self.transformer(
                    x=x,
                    cond=step_cond,
                    text=text,
                    text_lens=text_lens,
                    time=t.to(dtype=sample_dtype),
                    mask=mask,
                    drop_audio_cond=False,
                    drop_text=False,
                    cache=True,
                )
                return pred

            # predict flow (cond and uncond), for classifier-free guidance
            pred_cfg = self.transformer(
                x=x,
                cond=step_cond,
                text=text,
                text_lens=text_lens,
                time=t.to(dtype=sample_dtype),
                mask=mask,
                cfg_infer=True,
                cache=True,
            )
            pred, null_pred = torch.chunk(pred_cfg, 2, dim=0)
            return pred + (pred - null_pred) * cfg_strength

        # noise input
        # to make sure batch inference result is same with different batch size, and for sure single inference
        # still some difference maybe due to convolutional layers
        y0 = []
        for dur in duration:
            if exists(seed):
                torch.manual_seed(seed)
            y0.append(torch.randn(dur, self.num_channels, device=self.device, dtype=step_cond.dtype))
        y0 = pad_sequence(y0, padding_value=0, batch_first=True)

        t_start = 0

        # duplicate test corner for inner time step oberservation
        if duplicate_test:
            t_start = t_inter
            y0 = (1 - t_start) * y0 + t_start * test_cond
            steps = int(steps * (1 - t_start))

        if t_start == 0 and use_epss:  # use Empirically Pruned Step Sampling for low NFE
            t = get_epss_timesteps(steps, device=self.device, dtype=step_cond.dtype)
        else:
            t = torch.linspace(t_start, 1, steps + 1, device=self.device, dtype=step_cond.dtype)
        if sway_sampling_coef is not None:
            t = t + sway_sampling_coef * (torch.cos(torch.pi / 2 * t) - 1 + t)

        trajectory = odeint(fn, y0, t, **self.odeint_kwargs)
        self.transformer.clear_cache()

        sampled = trajectory[-1] if return_trajectory else trajectory[-1].clone()
        out = sampled
        out = torch.where(cond_mask, cond, out)
        if exists(vocoder):
            out = self._denormalize_audio(out).permute(0, 2, 1)
            out = vocoder(out)
            if return_trajectory:
                trajectory = self._denormalize_audio(trajectory)

        if return_trajectory:
            return out, trajectory
        del trajectory
        return out, None

    def forward(
        self,
        inp: float["b n d"] | float["b nw"],  # mel or raw wave
        text: int["b nt"] | list[str],
        *,
        lens: int["b"] | None = None,
        text_lens: int["b"] | None = None,
        noise_scheduler: str | None = None,
    ):
        # handle raw wave
        if lens is not None:
            lens = lens.to(device=inp.device, dtype=torch.long)
        if inp.ndim == 2:
            inp, lens = self._encode_raw_audio(inp, lens, self.device)
        inp = inp.to(device=self.device)
        if lens is not None:
            lens = lens.to(device=self.device, dtype=torch.long)

        batch, seq_len, dtype, device, _σ1 = *inp.shape[:2], inp.dtype, self.device, self.sigma

        # handle text as strings, token ids, or precomputed embeddings
        text, text_lens = self._prepare_text(text, device, text_lens=text_lens)
        assert text.shape[0] == batch

        # lens and mask
        if not exists(lens):  # if lens not acquired by trainer from collate_fn
            lens = torch.full((batch,), seq_len, device=device, dtype=torch.long)
        else:
            lens = lens.to(device=device, dtype=torch.long).clamp(min=0, max=seq_len)
        mask = lens_to_mask(lens, length=seq_len)

        # get a random span to mask out for training conditionally
        frac_lengths = torch.zeros((batch,), device=self.device).float().uniform_(*self.frac_lengths_mask)
        rand_span_mask = mask_from_frac_lengths(lens, frac_lengths, length=seq_len)

        if exists(mask):
            rand_span_mask &= mask

        # mel is x1
        x1 = inp

        # x0 is gaussian noise
        x0 = torch.randn_like(x1)

        # time step
        time = torch.rand((batch,), dtype=dtype, device=self.device)
        # TODO. noise_scheduler

        # sample xt (φ_t(x) in the paper)
        t = time.unsqueeze(-1).unsqueeze(-1)
        φ = (1 - t) * x0 + t * x1
        flow = x1 - x0

        # only predict what is within the random mask span for infilling
        cond = torch.where(rand_span_mask[..., None], torch.zeros_like(x1), x1)

        # Classifier-free dropout is sampled per item, not per optimizer step.
        # Audio and text conditions are controlled independently; their
        # intersection naturally produces fully-unconditional items.
        drop_audio_cond = torch.rand((batch,), device=device) < self.audio_drop_prob
        drop_text = torch.rand((batch,), device=device) < self.text_drop_prob

        # apply mask will use more memory; might adjust batchsize or batchsampler long sequence threshold
        pred = self.transformer(
            x=φ,
            cond=cond,
            text=text,
            text_lens=text_lens,
            time=time,
            drop_audio_cond=drop_audio_cond,
            drop_text=drop_text,
            mask=mask,
        )

        # flow matching loss
        loss = F.mse_loss(pred, flow, reduction="none")
        loss = loss[rand_span_mask]

        return loss.mean(), cond, pred
