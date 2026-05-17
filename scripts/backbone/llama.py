# Copyright (c) 2025 ASLP-LAB
#               2025 Ziqian Ning   (ningziqian@mail.nwpu.edu.cn)
#               2025 Huakang Chen  (huakang@mail.nwpu.edu.cn)
#               2025 Yuepeng Jiang (Jiangyp@mail.nwpu.edu.cn)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

""" This implementation is adapted from github repo:
    https://github.com/SWivid/F5-TTS.
"""

import torch
import torch.nn as nn
import math
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRotaryEmbedding,
)
from transformers.models.llama import LlamaConfig
from scripts.backbone.uvit.timm import trunc_normal_
import torch.utils.checkpoint


def _prepare_decoder_attention_mask(attention_mask, input_shape, inputs_embeds):
    """
    为解码器准备注意力掩码
    """
    batch_size, seq_length = input_shape
    device = inputs_embeds.device
    dtype = inputs_embeds.dtype

    if attention_mask is None:
        attention_mask = torch.ones(
            (batch_size, seq_length), dtype=torch.bool, device=device
        )

    # 创建因果掩码
    causal_mask = torch.triu(
        torch.ones((seq_length, seq_length), dtype=torch.bool, device=device),
        diagonal=1,
    )
    causal_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1)

    # 结合attention_mask和因果掩码
    if attention_mask.dim() == 2:
        attention_mask = attention_mask.unsqueeze(1).unsqueeze(1)
        attention_mask = attention_mask.expand(batch_size, 1, seq_length, seq_length)

    # 转换为适合scaled_dot_product_attention的格式
    attention_mask = attention_mask.to(dtype=dtype)
    attention_mask = attention_mask.masked_fill(attention_mask == 0, float("-inf"))
    attention_mask = attention_mask.masked_fill(attention_mask == 1, 0.0)

    return attention_mask


class LlamaBlock(nn.Module):
    """
    使用Llama的transformer block，但保持与UViT Block相同的接口
    """

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        skip=False,
        use_checkpoint=False,
        max_position_embeddings=2048,
    ):
        super().__init__()

        # 创建Llama配置
        llama_config = LlamaConfig(
            hidden_size=dim,
            intermediate_size=int(dim * mlp_ratio),
            num_attention_heads=num_heads,
            hidden_act="silu",
            max_position_embeddings=max_position_embeddings,
            rms_norm_eps=1e-6,
            attention_bias=qkv_bias,
            attention_dropout=0.1,
            mlp_bias=True,
        )
        llama_config._attn_implementation = "sdpa"

        self.llama_layer = LlamaDecoderLayer(llama_config, layer_idx=0)
        self.rotary_emb = LlamaRotaryEmbedding(config=llama_config)

        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.use_checkpoint = use_checkpoint

    def forward(self, x, skip=None, attention_mask=None):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, skip, attention_mask
            )
        else:
            return self._forward(x, skip, attention_mask)

    def _forward(self, x, skip=None, attention_mask=None):
        batch_size, seq_len, dim = x.shape

        if self.skip_linear is not None and skip is not None:
            x = self.skip_linear(torch.cat([x, skip], dim=-1))

        # 准备位置编码
        pos_ids = (
            torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        )
        position_embeddings = self.rotary_emb(x, pos_ids)

        # 准备注意力掩码
        if attention_mask is not None:
            # 如果传入了attention_mask，使用它
            prepared_mask = _prepare_decoder_attention_mask(
                attention_mask, (batch_size, seq_len), x
            )
        else:
            # 否则不使用掩码（允许所有位置相互注意）
            prepared_mask = None

        # 通过Llama层
        output = self.llama_layer(
            x, attention_mask=prepared_mask, position_embeddings=position_embeddings
        )

        return output


class LlamaTransformer(nn.Module):
    """
    使用Llama transformer实现，但保持与UViT完全相同的接口
    """

    def __init__(
        self,
        embed_dim=768,
        depth=12,
        num_heads=12,
        max_token_nums=1000,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        norm_layer=nn.LayerNorm,
        use_checkpoint=False,
        skip=True,
        use_position_embedding=True,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.max_token_nums = max_token_nums

        # 位置嵌入
        if use_position_embedding:
            self.pos_embed = nn.Parameter(torch.zeros(1, max_token_nums, embed_dim))
        else:
            self.pos_embed = None

        # 输入层（编码器部分）
        self.in_blocks = nn.ModuleList(
            [
                LlamaBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                    max_position_embeddings=max_token_nums,
                )
                for _ in range(depth // 2)
            ]
        )

        # 中间层
        self.mid_block = LlamaBlock(
            dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            norm_layer=norm_layer,
            use_checkpoint=use_checkpoint,
            max_position_embeddings=max_token_nums,
        )

        # 输出层（解码器部分）
        self.out_blocks = nn.ModuleList(
            [
                LlamaBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    skip=skip,
                    use_checkpoint=use_checkpoint,
                    max_position_embeddings=max_token_nums,
                )
                for _ in range(depth // 2)
            ]
        )

        # 初始化权重
        if self.pos_embed is not None:
            trunc_normal_(self.pos_embed, std=0.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed"}

    def forward(self, x, attention_mask=None, controls=None):
        """
        Args:
            x: 输入张量，形状为 [batch, token_nums, token_dim]
            attention_mask: 注意力掩码，可选
            controls: 控制信号列表，可选

        Returns:
            输出张量，形状为 [batch, token_nums, token_dim]
        """
        batch, token_nums, token_dim = x.shape
        # 随机 dropout 输入

        # 添加位置嵌入
        if self.pos_embed is not None:
            x = x + self.pos_embed[:, : x.shape[1], :]

        # 存储跳跃连接
        skips = []

        # 通过输入层
        for blk in self.in_blocks:
            x = blk(x, attention_mask=attention_mask)
            skips.append(x)

        # 通过中间层
        x = self.mid_block(x, attention_mask=attention_mask)

        # 通过输出层（带跳跃连接）
        for blk in self.out_blocks:
            if controls is not None:
                # 如果有控制信号，将其添加到跳跃连接中
                x = blk(x, skips.pop() + controls.pop(), attention_mask)
            else:
                x = blk(x, skips.pop(), attention_mask)

        # 返回与输入相同长度的序列
        return x[:, :token_nums, :]


if __name__ == "__main__":
    device = "cuda:2"
    model = LlamaTransformer(
        embed_dim=768,
        depth=12,
        num_heads=12,
        max_token_nums=1000,
        mlp_ratio=4.0,
    ).to(device)
    print(model)
    input = torch.randn(1, 1000, 768).to(device)
    output = model(input)
    print(output.shape)
