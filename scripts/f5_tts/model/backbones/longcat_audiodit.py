"""LongCat AudioDiT backbone adapted for the local F5-TTS CFM wrapper.

The transformer blocks are based on the MIT-licensed
meituan-longcat/LongCat-AudioDiT implementation. This module keeps the local
F5-TTS interface: ``forward(x, cond, text, time, mask, ...) -> flow``.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from scripts.f5_tts.model.utils import is_package_available, lens_to_mask

if is_package_available("flash_attn"):
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import pad_input, unpad_input


def _drop_mask(drop, like: torch.Tensor, ndim: int) -> torch.Tensor | None:
    if not torch.is_tensor(drop):
        return None
    shape = (drop.shape[0],) + (1,) * (ndim - 1)
    return drop.to(device=like.device, dtype=torch.bool).view(shape)


def _validate_attn_backend(attn_backend: str) -> None:
    if attn_backend not in {"torch", "flash_attn"}:
        raise ValueError("LongCatAudioDiT attn_backend must be 'torch' or 'flash_attn'.")
    if attn_backend == "flash_attn":
        assert is_package_available("flash_attn"), "Please install flash-attn first."


def _cuda_autocast_enabled() -> bool:
    try:
        return torch.is_autocast_enabled("cuda")
    except TypeError:
        return torch.is_autocast_enabled()


def _cuda_autocast_dtype() -> torch.dtype:
    try:
        return torch.get_autocast_dtype("cuda")
    except TypeError:
        return torch.get_autocast_gpu_dtype()


def _flash_attention_bhnd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    query_mask: torch.BoolTensor | None = None,
    key_mask: torch.BoolTensor | None = None,
) -> torch.Tensor:
    batch_size, heads, query_len, head_dim = query.shape
    key_len = key.shape[2]
    if query.dtype not in {torch.float16, torch.bfloat16}:
        if not (query.is_cuda and _cuda_autocast_enabled() and _cuda_autocast_dtype() in {torch.float16, torch.bfloat16}):
            raise RuntimeError(
                "LongCatAudioDiT flash_attn requires fp16/bf16 QKV. "
                "Enable mixed precision, or set model.arch.attn_backend=torch."
            )
        flash_dtype = _cuda_autocast_dtype()
        query = query.to(flash_dtype)
        key = key.to(flash_dtype)
        value = value.to(flash_dtype)
    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)

    if query_mask is not None or key_mask is not None:
        if query_mask is None:
            query_mask = torch.ones((batch_size, query_len), device=query.device, dtype=torch.bool)
        if key_mask is None:
            key_mask = torch.ones((batch_size, key_len), device=key.device, dtype=torch.bool)
        query, indices, q_cu_seqlens, q_max_seqlen, _ = unpad_input(query, query_mask)
        key, _, k_cu_seqlens, k_max_seqlen, _ = unpad_input(key, key_mask)
        value, _, _, _, _ = unpad_input(value, key_mask)
        x = flash_attn_varlen_func(
            query,
            key,
            value,
            q_cu_seqlens,
            k_cu_seqlens,
            q_max_seqlen,
            k_max_seqlen,
        )
        x = pad_input(x, indices, batch_size, query_len)
    else:
        x = flash_attn_func(query, key, value, dropout_p=0.0, causal=False)
    return x.reshape(batch_size, query_len, heads * head_dim)


class LongCatRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        return (self._norm(x.float()).to(dtype=dtype) * self.weight.to(dtype=dtype)).to(dtype=dtype)

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)


class LongCatSinusPositionEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor, scale: float = 1000.0) -> torch.Tensor:
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device).float() * -emb)
        emb = scale * x.unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class LongCatTimestepEmbedding(nn.Module):
    def __init__(self, dim: int, freq_embed_dim: int = 256):
        super().__init__()
        self.time_embed = LongCatSinusPositionEmbedding(freq_embed_dim)
        self.time_mlp = nn.Sequential(nn.Linear(freq_embed_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        time_hidden = self.time_embed(timestep)
        time_hidden = time_hidden.to(timestep.dtype)
        return self.time_mlp(time_hidden)


class LongCatRotaryEmbedding(nn.Module):
    """Qwen2-style rotary embedding used by LongCat-AudioDiT."""

    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 100000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self._cos: torch.Tensor | None = None
        self._sin: torch.Tensor | None = None
        self._cached_len = 0
        self._cached_device: torch.device | None = None

    def _build(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> None:
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        t = torch.arange(seq_len, dtype=torch.int64).type_as(inv_freq)
        freqs = torch.outer(t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos = emb.cos().to(dtype=dtype, device=device)
        self._sin = emb.sin().to(dtype=dtype, device=device)
        self._cached_len = seq_len
        self._cached_device = device

    def forward(self, x: torch.Tensor, seq_len: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len is None:
            seq_len = x.shape[1]
        if self._cos is None or seq_len > self._cached_len or self._cached_device != x.device:
            self._build(max(seq_len, self.max_position_embeddings), x.device, x.dtype)
        return self._cos[:seq_len].to(dtype=x.dtype), self._sin[:seq_len].to(dtype=x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def _apply_rotary_emb(x: torch.Tensor, freqs_cis: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    cos, sin = freqs_cis
    cos = cos[None, None].to(x.device)
    sin = sin[None, None].to(x.device)
    return (x.float() * cos + _rotate_half(x).float() * sin).to(x.dtype)


class LongCatGRN(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gx = torch.norm(x, p=2, dim=1, keepdim=True)
        nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
        return self.gamma * (x * nx) + self.beta + x


class LongCatConvNeXtV2Block(nn.Module):
    def __init__(
        self,
        dim: int,
        intermediate_dim: int,
        dilation: int = 1,
        kernel_size: int = 7,
        bias: bool = True,
        eps: float = 1e-6,
    ):
        super().__init__()
        padding = (dilation * (kernel_size - 1)) // 2
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim, dilation=dilation, bias=bias)
        self.norm = nn.LayerNorm(dim, eps=eps)
        self.pwconv1 = nn.Linear(dim, intermediate_dim, bias=bias)
        self.act = nn.SiLU()
        self.grn = LongCatGRN(intermediate_dim)
        self.pwconv2 = nn.Linear(intermediate_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = x.transpose(1, 2)
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.grn(x)
        x = self.pwconv2(x)
        return residual + x


class LongCatEmbedder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, out_dim), nn.SiLU(), nn.Linear(out_dim, out_dim))

    def forward(self, x: torch.Tensor, mask: torch.BoolTensor | None = None) -> torch.Tensor:
        if mask is not None:
            x = x.masked_fill(mask.logical_not().unsqueeze(-1), 0.0)
        x = self.proj(x)
        if mask is not None:
            x = x.masked_fill(mask.logical_not().unsqueeze(-1), 0.0)
        return x


class LongCatAdaLNMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, bias: bool = True):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(in_dim, out_dim, bias=bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)


class LongCatAdaLayerNormZeroFinal(nn.Module):
    def __init__(self, dim: int, bias: bool = True, eps: float = 1e-6):
        super().__init__()
        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2, bias=bias)
        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=eps)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        emb = self.linear(self.silu(emb))
        scale, shift = torch.chunk(emb, 2, dim=-1)
        x = self.norm(x.float()).type_as(x)
        if scale.ndim == 2:
            x = x * (1 + scale)[:, None, :] + shift[:, None, :]
        else:
            x = x * (1 + scale) + shift
        return x


def _modulate(x: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = F.layer_norm(x.float(), (x.shape[-1],), eps=eps).type_as(x)
    if scale.ndim == 2:
        return x * (1 + scale[:, None]) + shift[:, None]
    return x * (1 + scale) + shift


class LongCatSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int,
        dim_head: int,
        dropout: float = 0.0,
        bias: bool = True,
        qk_norm: bool = False,
        eps: float = 1e-6,
        attn_backend: str = "torch",
        attn_mask_enabled: bool = True,
    ):
        super().__init__()
        _validate_attn_backend(attn_backend)
        self.heads = heads
        self.inner_dim = dim_head * heads
        self.attn_backend = attn_backend
        self.attn_mask_enabled = bool(attn_mask_enabled)
        self.to_q = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(dim, self.inner_dim, bias=bias)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = LongCatRMSNorm(self.inner_dim, eps=eps)
            self.k_norm = LongCatRMSNorm(self.inner_dim, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, dim, bias=bias), nn.Dropout(dropout)])

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.BoolTensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        query = self.to_q(x)
        key = self.to_k(x)
        value = self.to_v(x)
        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)
        head_dim = self.inner_dim // self.heads
        query = query.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        if rope is not None:
            query = _apply_rotary_emb(query, rope)
            key = _apply_rotary_emb(key, rope)
        if self.attn_backend == "torch":
            attn_mask = None
            if self.attn_mask_enabled and mask is not None:
                attn_mask = mask.unsqueeze(1).unsqueeze(1).expand(batch_size, self.heads, query.shape[-2], key.shape[-2])
            x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            x = x.transpose(1, 2).reshape(batch_size, -1, self.inner_dim)
        else:
            query_mask = mask if self.attn_mask_enabled else None
            x = _flash_attention_bhnd(query, key, value, query_mask=query_mask, key_mask=query_mask)
        x = x.to(query.dtype)
        x = self.to_out[0](x)
        x = self.to_out[1](x)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x


class LongCatCrossAttention(nn.Module):
    def __init__(
        self,
        q_dim: int,
        kv_dim: int,
        heads: int,
        dim_head: int,
        dropout: float = 0.0,
        bias: bool = True,
        qk_norm: bool = False,
        eps: float = 1e-6,
        attn_backend: str = "torch",
        attn_mask_enabled: bool = True,
    ):
        super().__init__()
        _validate_attn_backend(attn_backend)
        self.heads = heads
        self.inner_dim = dim_head * heads
        self.attn_backend = attn_backend
        self.attn_mask_enabled = bool(attn_mask_enabled)
        self.to_q = nn.Linear(q_dim, self.inner_dim, bias=bias)
        self.to_k = nn.Linear(kv_dim, self.inner_dim, bias=bias)
        self.to_v = nn.Linear(kv_dim, self.inner_dim, bias=bias)
        self.qk_norm = qk_norm
        if qk_norm:
            self.q_norm = LongCatRMSNorm(self.inner_dim, eps=eps)
            self.k_norm = LongCatRMSNorm(self.inner_dim, eps=eps)
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, q_dim, bias=bias), nn.Dropout(dropout)])

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.BoolTensor | None = None,
        cond_mask: torch.BoolTensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        cond_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        query = self.to_q(x)
        key = self.to_k(cond)
        value = self.to_v(cond)
        if self.qk_norm:
            query = self.q_norm(query)
            key = self.k_norm(key)
        head_dim = self.inner_dim // self.heads
        query = query.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        if rope is not None:
            query = _apply_rotary_emb(query, rope)
        if cond_rope is not None:
            key = _apply_rotary_emb(key, cond_rope)
        if self.attn_backend == "torch":
            attn_mask = None
            if self.attn_mask_enabled and cond_mask is not None:
                attn_mask = cond_mask.unsqueeze(1).expand(-1, query.shape[-2], -1).unsqueeze(1)
                attn_mask = attn_mask.expand(batch_size, self.heads, query.shape[-2], key.shape[-2])
            x = F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask, dropout_p=0.0, is_causal=False)
            x = x.transpose(1, 2).reshape(batch_size, -1, self.inner_dim)
        else:
            query_mask = mask if self.attn_mask_enabled else None
            key_mask = cond_mask if self.attn_mask_enabled else None
            x = _flash_attention_bhnd(query, key, value, query_mask=query_mask, key_mask=key_mask)
        x = x.to(query.dtype)
        x = self.to_out[0](x)
        x = self.to_out[1](x)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0.0)
        return x


class LongCatFeedForward(nn.Module):
    def __init__(self, dim: int, mult: float = 4.0, dropout: float = 0.0, bias: bool = True):
        super().__init__()
        inner_dim = int(dim * mult)
        self.ff = nn.Sequential(
            nn.Linear(dim, inner_dim, bias=bias),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim, bias=bias),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ff(x)


class LongCatAudioDiTBlock(nn.Module):
    def __init__(
        self,
        *,
        dim: int,
        heads: int,
        ff_mult: float,
        dropout: float,
        bias: bool,
        cross_attn: bool,
        adaln_type: str,
        adaln_use_text_cond: bool,
        qk_norm: bool,
        cross_attn_norm: bool,
        eps: float,
        attn_backend: str,
        attn_mask_enabled: bool,
    ):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"LongCatAudioDiT requires dim divisible by heads, got dim={dim}, heads={heads}.")
        dim_head = dim // heads
        self.adaln_type = adaln_type
        self.adaln_use_text_cond = adaln_use_text_cond
        if adaln_type == "local":
            self.adaln_mlp = LongCatAdaLNMLP(dim, dim * 6, bias=True)
        elif adaln_type == "global":
            self.adaln_scale_shift = nn.Parameter(torch.randn(dim * 6) / dim**0.5)
        else:
            raise ValueError("LongCatAudioDiT adaln_type must be 'global' or 'local'.")

        self.self_attn = LongCatSelfAttention(
            dim=dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            bias=bias,
            qk_norm=qk_norm,
            eps=eps,
            attn_backend=attn_backend,
            attn_mask_enabled=attn_mask_enabled,
        )
        self.use_cross_attn = cross_attn
        if cross_attn:
            self.cross_attn = LongCatCrossAttention(
                q_dim=dim,
                kv_dim=dim,
                heads=heads,
                dim_head=dim_head,
                dropout=dropout,
                bias=bias,
                qk_norm=qk_norm,
                eps=eps,
                attn_backend=attn_backend,
                attn_mask_enabled=attn_mask_enabled,
            )
            self.cross_attn_norm = nn.LayerNorm(dim, elementwise_affine=True, eps=eps) if cross_attn_norm else nn.Identity()
            self.cross_attn_norm_c = nn.LayerNorm(dim, elementwise_affine=True, eps=eps) if cross_attn_norm else nn.Identity()

        self.ffn = LongCatFeedForward(dim=dim, mult=ff_mult, dropout=dropout, bias=bias)
        self.eps = eps

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.BoolTensor | None = None,
        cond_mask: torch.BoolTensor | None = None,
        rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        cond_rope: tuple[torch.Tensor, torch.Tensor] | None = None,
        adaln_global_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.adaln_type == "local" and adaln_global_out is None:
            if self.adaln_use_text_cond:
                denom = cond_mask.sum(1, keepdim=True).clamp(min=1).to(cond.dtype) if cond_mask is not None else cond.new_full((cond.shape[0], 1), cond.shape[1])
                cond_mean = cond.sum(1) / denom
                norm_cond = t + cond_mean
            else:
                norm_cond = t
            adaln_out = self.adaln_mlp(norm_cond)
            gate_sa, scale_sa, shift_sa, gate_ffn, scale_ffn, shift_ffn = torch.chunk(adaln_out, 6, dim=-1)
        else:
            adaln_out = adaln_global_out + self.adaln_scale_shift.view(1, -1)
            gate_sa, scale_sa, shift_sa, gate_ffn, scale_ffn, shift_ffn = torch.chunk(adaln_out, 6, dim=-1)

        norm = _modulate(x, scale_sa, shift_sa, eps=self.eps)
        attn_output = self.self_attn(norm, mask=mask, rope=rope)
        if gate_sa.ndim == 2:
            gate_sa = gate_sa.unsqueeze(1)
        x = x + gate_sa * attn_output

        if self.use_cross_attn:
            cross_out = self.cross_attn(
                x=self.cross_attn_norm(x),
                cond=self.cross_attn_norm_c(cond),
                mask=mask,
                cond_mask=cond_mask,
                rope=rope,
                cond_rope=cond_rope,
            )
            x = x + cross_out

        norm = _modulate(x, scale_ffn, shift_ffn, eps=self.eps)
        ff_output = self.ffn(norm)
        if gate_ffn.ndim == 2:
            gate_ffn = gate_ffn.unsqueeze(1)
        x = x + gate_ffn * ff_output
        return x


class LongCatAudioDiT(nn.Module):
    """LongCat AudioDiT transformer with the F5-TTS backbone call signature."""

    def __init__(
        self,
        *,
        dim: int = 1536,
        depth: int = 24,
        heads: int = 24,
        ff_mult: float = 4.0,
        dropout: float = 0.0,
        mel_dim: int = 100,
        text_num_embeds: int = 256,
        text_dim: int | None = None,
        text_mask_padding: bool = True,
        precomputed_text_dim: int | None = None,
        bias: bool = True,
        cross_attn: bool = True,
        adaln_type: str = "global",
        adaln_use_text_cond: bool = True,
        long_skip: bool = True,
        text_conv: bool = True,
        qk_norm: bool = True,
        cross_attn_norm: bool = False,
        eps: float = 1e-6,
        use_latent_condition: bool = True,
        repa_dit_layer: int | None = 8,
        attn_backend: str = "torch",
        attn_mask_enabled: bool = True,
        checkpoint_activations: bool = False,
        **_: object,
    ):
        super().__init__()
        _validate_attn_backend(attn_backend)
        if dim % heads != 0:
            raise ValueError(f"LongCatAudioDiT requires dim divisible by heads, got dim={dim}, heads={heads}.")

        input_text_dim = int(precomputed_text_dim or text_dim or 768)
        dim_head = dim // heads

        self.dim = int(dim)
        self.depth = int(depth)
        self.mel_dim = int(mel_dim)
        self.text_mask_padding = bool(text_mask_padding)
        self.long_skip = bool(long_skip)
        self.adaln_type = str(adaln_type)
        self.adaln_use_text_cond = bool(adaln_use_text_cond)
        self.text_conv = bool(text_conv)
        self.use_latent_condition = bool(use_latent_condition)
        self.repa_dit_layer = repa_dit_layer
        self.attn_backend = str(attn_backend)
        self.attn_mask_enabled = bool(attn_mask_enabled)
        self.checkpoint_activations = bool(checkpoint_activations)
        self.eps = float(eps)

        self.time_embed = LongCatTimestepEmbedding(dim)
        self.input_embed = LongCatEmbedder(self.mel_dim, dim)
        self.text_embed = LongCatEmbedder(input_text_dim, dim)
        self.token_text_embed = nn.Embedding(text_num_embeds + 1, input_text_dim)
        if precomputed_text_dim is not None:
            self.token_text_embed.weight.requires_grad_(False)
        self.rotary_embed = LongCatRotaryEmbedding(dim_head, 2048, base=100000.0)

        self.blocks = nn.ModuleList(
            [
                LongCatAudioDiTBlock(
                    dim=dim,
                    heads=heads,
                    ff_mult=ff_mult,
                    dropout=dropout,
                    bias=bias,
                    cross_attn=cross_attn,
                    adaln_type=self.adaln_type,
                    adaln_use_text_cond=self.adaln_use_text_cond,
                    qk_norm=qk_norm,
                    cross_attn_norm=cross_attn_norm,
                    eps=self.eps,
                    attn_backend=self.attn_backend,
                    attn_mask_enabled=self.attn_mask_enabled,
                )
                for _ in range(depth)
            ]
        )

        self.norm_out = LongCatAdaLayerNormZeroFinal(dim, bias=bias, eps=self.eps)
        self.proj_out = nn.Linear(dim, self.mel_dim, bias=bias)

        if self.adaln_type == "global":
            self.adaln_global_mlp = LongCatAdaLNMLP(dim, dim * 6, bias=True)

        if self.text_conv:
            self.text_conv_layer = nn.Sequential(
                *[LongCatConvNeXtV2Block(dim, dim * 2, bias=bias, eps=self.eps) for _ in range(4)]
            )

        if self.use_latent_condition:
            self.latent_embed = LongCatEmbedder(self.mel_dim, dim)
            self.latent_cond_embedder = LongCatEmbedder(dim * 2, dim)

        self._latest_text_embedding_stats: dict[str, torch.Tensor] = {}
        self.initialize_weights(bias=bias)

    def initialize_weights(self, *, bias: bool) -> None:
        if self.adaln_type == "local":
            for block in self.blocks:
                nn.init.constant_(block.adaln_mlp.mlp[-1].weight, 0)
                if bias:
                    nn.init.constant_(block.adaln_mlp.mlp[-1].bias, 0)
        elif self.adaln_type == "global":
            nn.init.constant_(self.adaln_global_mlp.mlp[-1].weight, 0)
            if bias:
                nn.init.constant_(self.adaln_global_mlp.mlp[-1].bias, 0)

        nn.init.constant_(self.norm_out.linear.weight, 0)
        nn.init.constant_(self.proj_out.weight, 0)
        if bias:
            nn.init.constant_(self.norm_out.linear.bias, 0)
            nn.init.constant_(self.proj_out.bias, 0)

        for module in (self.time_embed, self.text_embed):
            for layer in module.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.normal_(layer.weight, std=0.02)
                    if layer.bias is not None:
                        nn.init.constant_(layer.bias, 0)
        nn.init.normal_(self.token_text_embed.weight, std=0.02)

    @staticmethod
    def _masked_embedding_stats(
        text_embed: torch.Tensor,
        text_mask: torch.BoolTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        values = text_embed.detach().float()
        if text_mask is not None and text_mask.shape == values.shape[:2]:
            values = values[text_mask]
        if values.numel() == 0:
            zero = torch.zeros((), device=text_embed.device)
            return zero, zero
        return values.mean(), values.std(unbiased=False)

    def _record_text_embedding_stats(
        self,
        text_embed: torch.Tensor,
        text_mask: torch.BoolTensor | None,
        drop_text: bool | torch.Tensor,
    ) -> None:
        mean, std = self._masked_embedding_stats(text_embed, text_mask=text_mask)
        if torch.is_tensor(drop_text):
            drop_text_value = drop_text.detach().float().mean()
        else:
            drop_text_value = torch.tensor(float(drop_text), device=text_embed.device)
        self._latest_text_embedding_stats = {
            "text_embedding/mean": mean,
            "text_embedding/std": std,
            "text_embedding/drop_text": drop_text_value.to(device=text_embed.device),
        }

    def pop_text_embedding_stats(self) -> dict[str, torch.Tensor]:
        stats = self._latest_text_embedding_stats
        self._latest_text_embedding_stats = {}
        return stats

    def _prepare_text_condition(
        self,
        text: torch.Tensor,
        seq_len: int,
        *,
        text_lens: torch.Tensor | None,
        drop_text: bool | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.BoolTensor]:
        device = text.device
        if text.ndim == 3:
            text_condition = text
            if text_lens is None:
                text_lens = torch.full((text.shape[0],), text.shape[1], device=device, dtype=torch.long)
        elif text.ndim == 2:
            token_ids = text.to(device=device, dtype=torch.long)
            if text_lens is None:
                text_lens = (token_ids != -1).sum(dim=-1).long()
            token_ids = token_ids + 1
            token_ids = token_ids.masked_fill(token_ids < 0, 0)
            text_condition = self.token_text_embed(token_ids)
        else:
            raise ValueError(f"LongCatAudioDiT expects text rank 2 or 3, got shape {tuple(text.shape)}.")

        text_lens = text_lens.to(device=device, dtype=torch.long).clamp(min=0, max=text_condition.shape[1])
        if text_condition.shape[1] == 0:
            text_lens = torch.ones_like(text_lens)
            text_condition = text_condition.new_zeros((text_condition.shape[0], 1, text_condition.shape[-1]))

        text_mask = lens_to_mask(text_lens, length=text_condition.shape[1])
        if self.text_mask_padding:
            text_condition = text_condition.masked_fill(text_mask.logical_not().unsqueeze(-1), 0.0)

        drop_text_mask = _drop_mask(drop_text, text_condition, text_condition.ndim)
        if drop_text_mask is not None:
            text_condition = text_condition.masked_fill(drop_text_mask, 0.0)
        elif drop_text:
            text_condition = torch.zeros_like(text_condition)

        self._record_text_embedding_stats(text_condition, text_mask=text_mask, drop_text=drop_text)
        return text_condition, text_lens.clamp(min=1), text_mask

    @staticmethod
    def _prepare_latent_condition(cond: torch.Tensor, drop_audio_cond: bool | torch.Tensor) -> torch.Tensor:
        drop_audio_mask = _drop_mask(drop_audio_cond, cond, cond.ndim)
        if drop_audio_mask is not None:
            return cond.masked_fill(drop_audio_mask, 0.0)
        if drop_audio_cond:
            return torch.zeros_like(cond)
        return cond

    @staticmethod
    def _pack_time(time: torch.Tensor, batch: int) -> torch.Tensor:
        if time.ndim == 0:
            return time
        if time.shape[0] == batch:
            return torch.cat((time, time), dim=0)
        return time

    def clear_cache(self) -> None:
        return None

    def _run_transformer(
        self,
        *,
        x: torch.Tensor,
        text: torch.Tensor,
        text_len: torch.Tensor,
        time: torch.Tensor,
        mask: torch.BoolTensor,
        text_mask: torch.BoolTensor,
        latent_cond: torch.Tensor,
    ) -> torch.Tensor:
        dtype = next(self.parameters()).dtype
        x = x.to(dtype)
        text = text.to(dtype)
        latent_cond = latent_cond.to(dtype)
        time = time.to(dtype)

        batch = x.shape[0]
        text_seq_len = text.shape[1]
        if time.ndim == 0:
            time = time.repeat(batch)

        t = self.time_embed(time)
        text = self.text_embed(text, text_mask)
        if self.text_conv:
            text = self.text_conv_layer(text)
            text = text.masked_fill(text_mask.logical_not().unsqueeze(-1), 0.0)

        x = self.input_embed(x, mask)
        if self.use_latent_condition:
            latent_cond = self.latent_embed(latent_cond, mask)
            x = self.latent_cond_embedder(torch.cat((x, latent_cond), dim=-1))

        if self.long_skip:
            x_clone = x.clone()

        seq_len = x.shape[1]
        rope = self.rotary_embed(x, seq_len)
        cond_rope = self.rotary_embed(text, text_seq_len)

        if self.adaln_type == "global":
            if self.adaln_use_text_cond:
                text_mean = text.sum(1) / text_len.unsqueeze(1).to(text.dtype).clamp(min=1)
                norm_cond = t + text_mean
            else:
                norm_cond = t
            adaln_mlp_out = self.adaln_global_mlp(norm_cond)
        else:
            norm_cond = None
            adaln_mlp_out = None

        for block in self.blocks:
            if self.checkpoint_activations:
                x = torch.utils.checkpoint.checkpoint(
                    lambda x_, t_, text_, mask_, text_mask_: block(
                        x=x_,
                        t=t_,
                        cond=text_,
                        mask=mask_,
                        cond_mask=text_mask_,
                        rope=rope,
                        cond_rope=cond_rope,
                        adaln_global_out=adaln_mlp_out,
                    ),
                    x,
                    t,
                    text,
                    mask,
                    text_mask,
                    use_reentrant=False,
                )
            else:
                x = block(
                    x=x,
                    t=t,
                    cond=text,
                    mask=mask,
                    cond_mask=text_mask,
                    rope=rope,
                    cond_rope=cond_rope,
                    adaln_global_out=adaln_mlp_out,
                )

        if self.long_skip:
            x = x + x_clone

        x = self.norm_out(x, norm_cond if norm_cond is not None else t)
        return self.proj_out(x)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        text: torch.Tensor,
        time: torch.Tensor,
        mask: torch.BoolTensor | None = None,
        drop_audio_cond: bool | torch.Tensor = False,
        drop_text: bool | torch.Tensor = False,
        cfg_infer: bool = False,
        cache: bool = False,
        text_lens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del cache
        batch, seq_len = x.shape[:2]
        if mask is None:
            mask = torch.ones((batch, seq_len), device=x.device, dtype=torch.bool)
        else:
            mask = mask.to(device=x.device, dtype=torch.bool)

        if cfg_infer:
            text_cond, text_len, text_mask = self._prepare_text_condition(
                text,
                seq_len,
                text_lens=text_lens,
                drop_text=False,
            )
            latent_cond = self._prepare_latent_condition(cond, False)
            return self._run_transformer(
                x=torch.cat((x, x), dim=0),
                text=torch.cat((text_cond, torch.zeros_like(text_cond)), dim=0),
                text_len=torch.cat((text_len, text_len), dim=0),
                time=self._pack_time(time, batch),
                mask=torch.cat((mask, mask), dim=0),
                text_mask=torch.cat((text_mask, text_mask), dim=0),
                latent_cond=torch.cat((latent_cond, torch.zeros_like(latent_cond)), dim=0),
            )

        text_cond, text_len, text_mask = self._prepare_text_condition(
            text,
            seq_len,
            text_lens=text_lens,
            drop_text=drop_text,
        )
        latent_cond = self._prepare_latent_condition(cond, drop_audio_cond)
        return self._run_transformer(
            x=x,
            text=text_cond,
            text_len=text_len,
            time=time,
            mask=mask,
            text_mask=text_mask,
            latent_cond=latent_cond,
        )
