import math
import torch
import torch.nn as nn
from .timm import trunc_normal_, Mlp
import einops
import torch.utils.checkpoint

from timm.models.layers import DropPath

if hasattr(torch.nn.functional, "scaled_dot_product_attention"):
    ATTENTION_MODE = "flash"
else:
    try:
        import xformers
        import xformers.ops

        ATTENTION_MODE = "xformers"
    except:
        ATTENTION_MODE = "math"
# import xformers
# import xformers.ops

# ATTENTION_MODE = "xformers"
ATTENTION_MODE = "flash"

print(f"attention mode is {ATTENTION_MODE}")
# ATTENTION_MODE = "flash"


class Attention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim**-0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, attention_mask):
        B, L, C = x.shape
        dtype = x.dtype
        qkv = self.qkv(x)
        if ATTENTION_MODE == "flash":
            qkv = einops.rearrange(
                qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads
            )
            q, k, v = qkv[0], qkv[1], qkv[2]  # B H L D
            x = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attention_mask
            )
            x = einops.rearrange(x, "B H L D -> B L (H D)")
            # x = x.to(dtype)
        elif ATTENTION_MODE == "xformers":
            # 注意：xformers 模式不支持 attention_mask
            if attention_mask is not None:
                raise ValueError("xformers 注意力模式不支持 attention_mask 参数")
            qkv = einops.rearrange(
                qkv, "B L (K H D) -> K B L H D", K=3, H=self.num_heads
            )
            q, k, v = qkv[0], qkv[1], qkv[2]  # B L H D
            x = xformers.ops.memory_efficient_attention(q, k, v)
            x = einops.rearrange(x, "B L H D -> B L (H D)", H=self.num_heads)
        elif ATTENTION_MODE == "math":
            if attention_mask is not None:
                raise ValueError("math 注意力模式不支持 attention_mask 参数")
            qkv = einops.rearrange(
                qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads
            )
            q, k, v = qkv[0], qkv[1], qkv[2]  # B H L D
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, L, C)
        else:
            raise NotImplemented

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


# =============== RMSNorm 实现 ===============
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # x: (B, L, D)
        norm = x.norm(2, dim=-1, keepdim=True)  # L2 范数
        rms = norm / math.sqrt(x.shape[-1])  # 均方根
        return self.weight * x / (rms + self.eps)


# =============== Block 改进版 ===============
class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        act_layer=nn.GELU,
        norm_layer=RMSNorm,  # 默认用 RMSNorm
        skip=False,
        use_checkpoint=False,
        drop_path=0.1,  # DropPath 概率
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale
        )
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer
        )
        self.skip_linear = nn.Linear(2 * dim, dim) if skip else None
        self.use_checkpoint = use_checkpoint

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        # 可学习的残差缩放参数（初始化为 init_res_scale）

    def forward(self, x, skip=None, attention_mask=None):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, skip, attention_mask
            )
        else:
            return self._forward(x, skip, attention_mask)

    def _forward(self, x, skip=None, attention_mask=None):
        if self.skip_linear is not None:
            x = self.skip_linear(torch.cat([x, skip], dim=-1))

        # 每个残差分支都有可学习 res_scale
        x = x + self.drop_path(self.attn(self.norm1(x), attention_mask))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(self, patch_size, in_chans=3, embed_dim=768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        B, C, H, W = x.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x


def get_sinusoidal_position_encoding(max_len, embed_dim):
    """生成正余弦位置编码
    
    Args:
        max_len: 最大序列长度
        embed_dim: 嵌入维度
    
    Returns:
        位置编码张量，形状为 (1, max_len, embed_dim)
    """
    position = torch.arange(max_len).unsqueeze(1).float()
    div_term = torch.exp(torch.arange(0, embed_dim, 2).float() * 
                        -(math.log(10000.0) / embed_dim))
    
    pos_encoding = torch.zeros(max_len, embed_dim)
    pos_encoding[:, 0::2] = torch.sin(position * div_term)
    pos_encoding[:, 1::2] = torch.cos(position * div_term)
    
    return pos_encoding.unsqueeze(0)  # (1, max_len, embed_dim)


class UViT(nn.Module):
    def __init__(
        self,
        embed_dim=768,
        depth=12,
        num_heads=12,
        max_token_nums=1000,
        mlp_ratio=4.0,
        qkv_bias=False,
        qk_scale=None,
        norm_layer=RMSNorm,
        use_checkpoint=False,
        skip=True,
        use_position_embedding=True,
        position_encoding_type="learnable",  # "learnable" 或 "sinusoidal"
    ):
        super().__init__()
        self.num_features = self.embed_dim = (
            embed_dim  # num_features for consistency with other models
        )

        self.max_token_nums = max_token_nums
        self.position_encoding_type = position_encoding_type

        if use_position_embedding:
            if position_encoding_type == "learnable":
                # 可学习的位置编码
                self.pos_embed = nn.Parameter(torch.randn(1, max_token_nums, embed_dim))
            elif position_encoding_type == "sinusoidal":
                # 正余弦位置编码（固定，不可学习）
                pos_encoding = get_sinusoidal_position_encoding(max_token_nums, embed_dim)
                self.register_buffer('pos_embed', pos_encoding)
            else:
                raise ValueError(f"不支持的位置编码类型: {position_encoding_type}. 请选择 'learnable' 或 'sinusoidal'")
        else:
            self.pos_embed = None
        self.in_blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    use_checkpoint=use_checkpoint,
                )
                for _ in range(depth // 2)
            ]
        )

        self.mid_block = Block(
            dim=embed_dim,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            norm_layer=norm_layer,
            use_checkpoint=use_checkpoint,
        )

        self.out_blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    norm_layer=norm_layer,
                    skip=skip,
                    use_checkpoint=use_checkpoint,
                )
                for _ in range(depth // 2)
            ]
        )

        # 只有可学习的位置编码才需要初始化
        if use_position_embedding and position_encoding_type == "learnable":
            trunc_normal_(self.pos_embed, std=0.01)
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
        # 只有可学习的位置编码才需要排除权重衰减
        if hasattr(self, 'pos_embed') and self.position_encoding_type == "learnable":
            return {"pos_embed"}
        return set()

    def forward(self, x, attention_mask=None, controls=None):
        batch, token_nums, token_dim = x.shape
        if self.pos_embed is not None:
            x = x + self.pos_embed[:, : x.shape[1], :]
        else:
            x = x
        skips = []
        for blk in self.in_blocks:
            x = blk(x, attention_mask)
            skips.append(x)

        x = self.mid_block(x, attention_mask)

        for blk in self.out_blocks:
            if controls is not None:
                x = blk(x, skips.pop() + controls.pop(), attention_mask)
            else:
                x = blk(x, skips.pop(), attention_mask)
        return x[:, :token_nums, :]
