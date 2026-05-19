from __future__ import annotations

"""
MOSS 音频 tokenizer 流匹配速度场模型。

将 FlowDec 风格的复数谱特征 patch 化后送入 UViT，预测 coarse 谱到 clean 谱的条件流速度。

设计约定
--------
``segment_length_samples`` 是唯一的尺寸锚点：
  - 它对应的 STFT 输出 F×T 严格被 patch 尺寸整除（无多余 padding）；
  - 训练数据按此长度裁剪；
  - 推理时 ``enhance`` 在**波形层面**按此长度分段，最后一段不足时右侧补零后再裁回。
  
因此模型内部不需要任何动态的谱图 padding 或谱帧级分块，位置编码也始终从索引 0 起算。
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

from scripts.backbone.uvit.uvit import UViT
from scripts.moss_audio_tokenizer_flow.audio import FlowDecFeatureExtractor, validate_stft_patch_grid
from tqdm import tqdm


def _spec_mean_std_metrics(prefix: str, spec: torch.Tensor) -> dict[str, torch.Tensor]:
    spec_f = spec.detach().float()
    return {
        f"spec/{prefix}_mean": spec_f.mean(),
        f"spec/{prefix}_std": spec_f.std(unbiased=False),
    }


def sinusoidal_timestep_embedding(scalar_inputs: torch.Tensor, embedding_dim: int) -> torch.Tensor:
    """将标量（流时刻、patch 索引等）映射为正弦位置式向量。

    参数:
        scalar_inputs: 形状任意；内部 reshape 为 ``(N, 1)`` 参与广播。
        embedding_dim: 输出向量的最后一维大小。

    返回:
        形状 ``(N, embedding_dim)`` 的 float32 张量。
    """
    half_dim = embedding_dim // 2
    frequency_bases = torch.exp(
        -math.log(10000)
        * torch.arange(half_dim, device=scalar_inputs.device, dtype=torch.float32)
        / max(half_dim - 1, 1)
    )
    angular_inputs = scalar_inputs.float().reshape(-1, 1) * frequency_bases.reshape(1, -1)
    embedding = torch.cat([angular_inputs.sin(), angular_inputs.cos()], dim=-1)
    if embedding_dim % 2 == 1:
        embedding = F.pad(embedding, (0, 1))
    return embedding


class MossAudioTokenizerFlow(nn.Module):
    """基于条件流匹配（Flow Matching）的音频谱增强模型。

    前端：FlowDec STFT 将波形转为 ``[B, 2*C, F, T]`` 实部谱特征。
    主干：将 ``[插值状态谱, 条件谱]`` 在通道维拼接后卷积 patch 嵌入，
    把**流时刻 token** 拼接到序列头部（U-ViT 风格），经 UViT 全局 attention 传播时刻信息
    （位置编码由 UViT 内部处理），剥离时刻 token 后反 patch 卷积得到速度场。

    ``segment_length_samples`` 是所有尺寸的唯一锚点，初始化时校验其 STFT 输出
    ``F×T`` 恰好整除 ``patch_size_freq×patch_size_time``，之后不再需要任何动态 padding。
    默认训练目标是直接的 restoration bridge:
    ``x_t = (1-t) * coarse + t * clean``，目标速度为 ``clean - coarse``。
    这比从随机噪声生成 clean 更贴近“给定 coarse audio 还原 clean audio”的任务。
    需要做旧版噪声起点对照时可把 ``flow_start`` 设为 ``"noise"``。
    """

    def __init__(
        self,
        sample_rate: int = 48000,
        channels: int = 2,
        n_fft: int = 1022,
        hop_length: int = 256,
        alpha: float = 0.5,
        beta: float = 0.15,
        patch_size_freq: int = 8,
        patch_size_time: int = 8,
        segment_length_samples: int = 65280,
        uvit_embed_dim: int = 512,
        uvit_depth: int = 12,
        uvit_num_heads: int = 8,
        uvit_max_token_nums: int = 8192,
        uvit_mlp_ratio: float = 4.0,
        uvit_qkv_bias: bool = False,
        uvit_use_checkpoint: bool = False,
        uvit_skip: bool = True,
        uvit_use_position_embedding: bool = True,
        uvit_position_encoding_type: str = "sinusoidal",
        output_mlp_ratio: float = 4.0,
        feature_scale: float = 0.05,
        flow_start: str = "coarse",
        flow_noise_scale: float = 1.0,
        condition_noise_scale: float = 0.0,
    ):
        super().__init__()
        self.sample_rate = sample_rate
        self.channels = channels
        if feature_scale <= 0.0:
            raise ValueError(f"feature_scale must be positive, got {feature_scale}")
        self.feature_scale = float(feature_scale)
        if flow_start not in {"coarse", "coarse_noise", "noise"}:
            raise ValueError("flow_start must be one of: 'coarse', 'coarse_noise', 'noise'.")
        self.flow_start = flow_start
        self.flow_noise_scale = float(flow_noise_scale)
        self.condition_noise_scale = float(condition_noise_scale)
        self.patch_size_freq = int(patch_size_freq)
        self.patch_size_time = int(patch_size_time)
        self.segment_length_samples = int(segment_length_samples)

        self.feature_extractor = FlowDecFeatureExtractor(sample_rate, n_fft, hop_length, alpha, beta)

        # 校验 STFT 输出的 F×T 严格被 patch 尺寸整除，否则提前报错。
        num_freq_bins, num_time_frames = validate_stft_patch_grid(
            self.segment_length_samples,
            int(n_fft),
            int(hop_length),
            self.patch_size_freq,
            self.patch_size_time,
            center=self.feature_extractor.center,
        )
        # 记录标准谱图尺寸，供断言和位置编码使用。
        self.num_freq_bins = num_freq_bins
        self.num_time_frames = num_time_frames
        self.num_patches_freq = num_freq_bins // self.patch_size_freq
        self.num_patches_time = num_time_frames // self.patch_size_time
        self.num_tokens_per_segment = self.num_patches_freq * self.num_patches_time

        num_feat_channels = channels * 2
        self.feat_channels = num_feat_channels
        patch_embedding_input_channels = num_feat_channels * 2

        self.patch_embed = nn.Conv2d(
            patch_embedding_input_channels,
            uvit_embed_dim,
            kernel_size=(self.patch_size_freq, self.patch_size_time),
            stride=(self.patch_size_freq, self.patch_size_time),
        )
        self.patch_output_dim = num_feat_channels * self.patch_size_freq * self.patch_size_time
        output_mlp_hidden_dim = max(int(uvit_embed_dim * output_mlp_ratio), uvit_embed_dim, self.patch_output_dim)
        self.mlp_proj = nn.Sequential(
            nn.Linear(uvit_embed_dim, output_mlp_hidden_dim),
            nn.GELU(),
            nn.Linear(output_mlp_hidden_dim, self.patch_output_dim),
        )

        # 流时刻正弦编码 → embed_dim，用于生成序列头部的时刻 token（U-ViT 风格）。
        timestep_sinusoid_dim = 256
        self.timestep_sinusoid_dim = timestep_sinusoid_dim
        self.flow_time_token_mlp = nn.Sequential(
            nn.Linear(timestep_sinusoid_dim, uvit_embed_dim),
            nn.SiLU(),
            nn.Linear(uvit_embed_dim, uvit_embed_dim),
        )

        self.backbone = UViT(
            embed_dim=uvit_embed_dim,
            depth=uvit_depth,
            num_heads=uvit_num_heads,
            max_token_nums=uvit_max_token_nums,
            mlp_ratio=uvit_mlp_ratio,
            qkv_bias=uvit_qkv_bias,
            use_checkpoint=uvit_use_checkpoint,
            skip=uvit_skip,
            use_position_embedding=uvit_use_position_embedding,
            position_encoding_type=uvit_position_encoding_type,
        )

    def waveform_to_feature(self, waveform: torch.Tensor) -> torch.Tensor:
        """波形 ``[B, C, T_samples]`` → FlowDec 谱特征 ``[B, 2*C, F, T_frames]``。"""
        return self.feature_extractor.waveform_to_feature(waveform)

    def feature_to_waveform(self, spectrogram_feature: torch.Tensor, waveform_length_samples: int) -> torch.Tensor:
        """谱特征 ``[B, 2*C, F, T_frames]`` → 波形 ``[B, C, waveform_length_samples]``。"""
        return self.feature_extractor.feature_to_waveform(spectrogram_feature, waveform_length_samples)

    def _normalize_feature(self, spectrogram_feature: torch.Tensor) -> torch.Tensor:
        return spectrogram_feature / self.feature_scale

    def _denormalize_feature(self, spectrogram_feature: torch.Tensor) -> torch.Tensor:
        return spectrogram_feature * self.feature_scale

    def _build_transformer_tokens(
        self,
        interp_state_spec: torch.Tensor,
        conditioning_spec: torch.Tensor,
        flow_time: torch.Tensor,
    ) -> torch.Tensor:
        """构造 UViT 输入序列：``[时刻 token, patch token × N]``。

        流时刻 token 位于序列第 0 位（U-ViT 风格），UViT 的全局 self-attention 负责把时刻信息
        传播到所有 patch token，调用方在 backbone 输出后取 ``[:, 1:, :]`` 剥离该 token。
        输入谱图尺寸须恰好为 ``(num_freq_bins, num_time_frames)``（由 ``segment_length_samples`` 决定）。
        """
        concatenated_spec = torch.cat([interp_state_spec, conditioning_spec], dim=1)

        patch_tokens = self.patch_embed(concatenated_spec).flatten(2).transpose(1, 2)

        # 流时刻 token：正弦编码 → MLP → (B, 1, D)，拼接在序列头部。
        flow_time_sinusoid = sinusoidal_timestep_embedding(flow_time, self.timestep_sinusoid_dim).to(patch_tokens.dtype)
        flow_time_token = self.flow_time_token_mlp(flow_time_sinusoid).unsqueeze(1)

        return torch.cat([flow_time_token, patch_tokens], dim=1)

    def _depatchify_patch_tokens(self, patch_tokens: torch.Tensor) -> torch.Tensor:
        """Patch tokens ``[B, N, C*pf*pt]`` → spec ``[B, C, F, T]``."""
        batch_size, num_tokens, patch_dim = patch_tokens.shape
        if num_tokens != self.num_tokens_per_segment:
            raise RuntimeError(f"Unexpected patch token count {num_tokens}, expected {self.num_tokens_per_segment}")
        if patch_dim != self.patch_output_dim:
            raise RuntimeError(f"Unexpected patch token dim {patch_dim}, expected {self.patch_output_dim}")

        patches = patch_tokens.reshape(
            batch_size,
            self.num_patches_freq,
            self.num_patches_time,
            self.feat_channels,
            self.patch_size_freq,
            self.patch_size_time,
        )
        return patches.permute(0, 3, 1, 4, 2, 5).reshape(
            batch_size,
            self.feat_channels,
            self.num_freq_bins,
            self.num_time_frames,
        ).contiguous()

    def predict_velocity(
        self,
        interp_state_spec: torch.Tensor,
        conditioning_spec: torch.Tensor,
        flow_time: torch.Tensor,
    ) -> torch.Tensor:
        """预测流匹配速度场 ``v``，与 ``interp_state_spec`` 形状一致。"""
        compute_dtype = self.patch_embed.weight.dtype
        interp_state_spec = interp_state_spec.to(compute_dtype)
        conditioning_spec = conditioning_spec.to(compute_dtype)
        flow_time = flow_time.to(compute_dtype)

        # tokens 形状：(B, 1 + num_tokens_per_segment, D)，index 0 为时刻 token。
        tokens_with_time = self._build_transformer_tokens(interp_state_spec, conditioning_spec, flow_time)

        backbone_output = self.backbone(tokens_with_time)
        # 剥离序列头部的时刻 token，只取 patch token 部分。
        patch_output = backbone_output[:, 1:, :]
        patch_output = self.mlp_proj(patch_output)
        velocity_field = self._depatchify_patch_tokens(patch_output)
        expected_shape = (self.num_freq_bins, self.num_time_frames)
        if velocity_field.shape[-2:] != expected_shape:
            raise RuntimeError(
                f"Unexpected depatchify output shape {velocity_field.shape[-2:]}, expected {expected_shape}"
            )
        return velocity_field

    def forward(
        self,
        interp_state_spec: torch.Tensor,
        conditioning_spec: torch.Tensor | None = None,
        flow_time: torch.Tensor | None = None,
        *,
        return_metrics: bool = False,
    ):
        """Velocity prediction or training loss.

        ``model(interp_spec, cond_spec, t)`` keeps the old velocity-prediction API.
        ``model(clean_waveform, coarse_waveform, return_metrics=True)`` is the
        training path used by DDP/Accelerate so gradient synchronization sees a
        normal module forward.
        """
        if flow_time is None:
            if conditioning_spec is None:
                raise ValueError("coarse_waveform/conditioning_spec is required.")
            if interp_state_spec.ndim != 3 or conditioning_spec.ndim != 3:
                raise ValueError(
                    "Training forward expects clean/coarse waveforms with shape [B,C,T]. "
                    f"Got {tuple(interp_state_spec.shape)} and {tuple(conditioning_spec.shape)}."
                )
            return self.flow_matching_loss(
                clean_waveform=interp_state_spec,
                coarse_waveform=conditioning_spec,
                return_metrics=return_metrics,
            )
        if conditioning_spec is None:
            raise ValueError("conditioning_spec is required for velocity prediction.")
        return self.predict_velocity(interp_state_spec, conditioning_spec, flow_time)

    def _flow_source_spec(self, clean_spec: torch.Tensor, coarse_spec: torch.Tensor) -> torch.Tensor:
        if self.flow_start == "coarse":
            return coarse_spec
        noise_spec = self.flow_noise_scale * torch.randn_like(clean_spec)
        if self.flow_start == "coarse_noise":
            return coarse_spec + noise_spec
        return noise_spec

    def flow_matching_loss(
        self,
        clean_waveform: torch.Tensor,
        coarse_waveform: torch.Tensor,
        *,
        return_metrics: bool = False,
    ):
        """条件流匹配损失：默认学习从 coarse 谱到 clean 谱的常量速度场。"""
        network_dtype = self.patch_embed.weight.dtype
        with torch.no_grad():
            clean_spec = self._normalize_feature(self.waveform_to_feature(clean_waveform)).to(network_dtype)
            coarse_spec = self._normalize_feature(self.waveform_to_feature(coarse_waveform)).to(network_dtype)
            conditioning_spec = coarse_spec
            if self.condition_noise_scale > 0.0 and self.training:
                conditioning_spec = conditioning_spec + self.condition_noise_scale * torch.randn_like(conditioning_spec)

        batch_size = clean_spec.shape[0]
        flow_time_uniform = torch.rand(batch_size, device=clean_spec.device, dtype=network_dtype)

        source_spec = self._flow_source_spec(clean_spec, coarse_spec)
        broadcast_shape = (batch_size,) + (1,) * (clean_spec.ndim - 1)
        interp_state_spec = (
            (1.0 - flow_time_uniform.view(broadcast_shape)) * source_spec
            + flow_time_uniform.view(broadcast_shape) * clean_spec
        )
        target_velocity = clean_spec - source_spec
        predicted_velocity = self.predict_velocity(interp_state_spec, conditioning_spec, flow_time_uniform)
        loss = F.mse_loss(predicted_velocity, target_velocity.to(predicted_velocity.dtype))
        if not return_metrics:
            return loss
        with torch.no_grad():
            metrics = {
                "flow/source_target_mse": F.mse_loss(source_spec.float(), clean_spec.float()),
                "flow/target_velocity_rms": target_velocity.float().pow(2).mean().sqrt(),
                "flow/pred_velocity_rms": predicted_velocity.float().pow(2).mean().sqrt(),
                "flow/velocity_error_rms": (predicted_velocity.float() - target_velocity.float()).pow(2).mean().sqrt(),
                "flow/time_mean": flow_time_uniform.float().mean(),
            }
            metrics.update(_spec_mean_std_metrics("source", source_spec))
            metrics.update(_spec_mean_std_metrics("clean", clean_spec))
            metrics.update(_spec_mean_std_metrics("coarse", coarse_spec))
        return loss, metrics

    @torch.no_grad()
    def enhance_feature(
        self,
        conditioning_spectrogram: torch.Tensor,
        integration_steps: int = 32,
        progress: bool = False,
    ) -> torch.Tensor:
        """对单段标准尺寸谱特征做欧拉积分流增强。

        参数:
            conditioning_spectrogram: 归一化后的条件谱 ``[B, 2*C, num_freq_bins, num_time_frames]``，
                尺寸须与 ``segment_length_samples`` 对应的标准谱图一致。
            integration_steps: ODE 欧拉积分步数。
        """
        conditioning_for_model = conditioning_spectrogram
        if self.condition_noise_scale > 0.0:
            conditioning_for_model = conditioning_for_model + self.condition_noise_scale * torch.randn_like(
                conditioning_for_model
            )
        if self.flow_start == "noise":
            interp_state_spec = self.flow_noise_scale * torch.randn_like(conditioning_spectrogram)
        elif self.flow_start == "coarse_noise":
            interp_state_spec = conditioning_spectrogram + self.flow_noise_scale * torch.randn_like(
                conditioning_spectrogram
            )
        else:
            interp_state_spec = conditioning_spectrogram.clone()
        delta_flow_time = 1.0 / float(integration_steps)

        iterator = range(integration_steps)
        if progress:
            iterator = tqdm(iterator, desc="Enhancing feature")
        for step_index in iterator:
            mid_flow_time = torch.full(
                (conditioning_for_model.shape[0],),
                (step_index + 0.5) / integration_steps,
                device=conditioning_for_model.device,
                dtype=conditioning_for_model.dtype,
            )
            velocity = self.predict_velocity(interp_state_spec, conditioning_for_model, mid_flow_time)
            interp_state_spec = interp_state_spec + delta_flow_time * velocity

        return interp_state_spec

    @torch.no_grad()
    def enhance(
        self,
        coarse_waveform: torch.Tensor,
        steps: int = 32,
        progress: bool = False,
        segment_batch_size: int = 1,
    ) -> torch.Tensor:
        """端到端增强：按 ``segment_length_samples`` 分段，可将多个分段组 batch 处理。

        最后一段不足 ``segment_length_samples`` 时右侧零补齐，处理完成后裁回原始长度。
        """
        input_batch_size = coarse_waveform.shape[0]
        total_samples = coarse_waveform.shape[-1]
        seg_len = self.segment_length_samples
        segment_batch_size = max(int(segment_batch_size), 1)

        waveform_chunks: list[torch.Tensor] = []
        for seg_start in range(0, total_samples, seg_len):
            seg_end = seg_start + seg_len
            waveform_chunk = coarse_waveform[..., seg_start:seg_end]

            # 最后一段不足时右侧补零，保证 STFT 输出恰好为标准 F×T。
            if waveform_chunk.shape[-1] < seg_len:
                waveform_chunk = F.pad(waveform_chunk, (0, seg_len - waveform_chunk.shape[-1]))
            waveform_chunks.append(waveform_chunk)

        enhanced_specs: list[torch.Tensor] = []
        iterator = range(0, len(waveform_chunks), segment_batch_size)
        if progress:
            iterator = tqdm(iterator, desc="Enhancing segment batches")
        for chunk_start in iterator:
            waveform_batch = torch.cat(waveform_chunks[chunk_start : chunk_start + segment_batch_size], dim=0)
            conditioning_spec = self._normalize_feature(self.waveform_to_feature(waveform_batch))
            enhanced_spec = self.enhance_feature(conditioning_spec, integration_steps=steps, progress=progress)
            enhanced_specs.append(self._denormalize_feature(enhanced_spec))

        n_segments = len(waveform_chunks)
        spec_segments = torch.cat(enhanced_specs, dim=0)
        spec_segments = spec_segments.reshape(
            n_segments,
            input_batch_size,
            spec_segments.shape[1],
            spec_segments.shape[2],
            spec_segments.shape[3],
        )
        concatenated_spec = spec_segments.permute(1, 2, 3, 0, 4).reshape(
            input_batch_size,
            spec_segments.shape[2],
            spec_segments.shape[3],
            n_segments * spec_segments.shape[4],
        )
        total_padded_samples = n_segments * seg_len
        enhanced_waveform = self.feature_to_waveform(concatenated_spec, total_padded_samples)
        return enhanced_waveform[..., :total_samples]
