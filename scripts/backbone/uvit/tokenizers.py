import torch
import torch.nn as nn


class IntegerTokenizer(nn.Module):
    """将整数转换为embedding的简单tokenizer"""

    def __init__(self, embedding_dim=768, max_value=1000):
        """
        参数:
            embedding_dim: embedding向量的维度
            max_value: 支持的最大整数值
            mlp_ratio: MLP隐藏层维度相对于embedding_dim的倍数
        """
        super().__init__()
        self.embedding = nn.Embedding(max_value, embedding_dim)

    def forward(self, x):
        """
        参数:
            x: 形状为 (batch_size,) 的整数张量

        返回:
            形状为 (batch_size, embedding_dim) 的embedding张量
        """
        x = self.embedding(x)
        return x


class Tokenizer1D(nn.Module):
    """将1D信号转换为token序列的tokenizer"""

    def __init__(self, patch_size, in_channels=1, embedding_dim=768):
        """
        参数:
            patch_size: 每个patch包含的序列长度
            in_channels: 输入信号的通道数
            embedding_dim: embedding向量的维度
        """
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv1d(
            in_channels, embedding_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        """
        参数:
            x: 形状为 (B, C, L) 的1D信号张量，其中L是序列长度

        返回:
            形状为 (B, N, D) 的token序列，其中:
            N = L/patch_size
            D = embedding_dim
        """
        B, C, L = x.shape
        assert (
            L % self.patch_size == 0
        ), f"输入信号的长度必须能被patch_size={self.patch_size}整除"

        # 确保输入和权重使用相同的数据类型
        if hasattr(self.proj, "weight"):
            x = x.to(self.proj.weight.dtype)

        # 将信号划分为patches并投影到embedding空间
        x = self.proj(x)

        # 将序列维度展平并调整维度顺序
        x = x.transpose(1, 2)
        return x


class ImageTokenizer2D(nn.Module):
    """将2D图像转换为token序列的tokenizer"""

    def __init__(self, patch_size, in_channels=3, embedding_dim=768):
        """
        参数:
            patch_size: patch的大小
            in_channels: 输入图像的通道数
            embedding_dim: embedding向量的维度
        """
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embedding_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        """
        参数:
            x: 形状为 (B, C, H, W) 的图像张量

        返回:
            形状为 (B, N, D) 的token序列,其中:
            N = (H/patch_size) * (W/patch_size)
            D = embedding_dim
        """
        B, C, H, W = x.shape
        assert (
            H % self.patch_size == 0 and W % self.patch_size == 0
        ), f"输入图像的高度和宽度必须能被patch_size={self.patch_size}整除"

        # 确保输入和权重使用相同的数据类型
        if hasattr(self.proj, "weight"):
            x = x.to(self.proj.weight.dtype)

        # 将图像划分为patches并投影到embedding空间
        x = self.proj(x)

        # 将空间维度展平并调整维度顺序
        x = x.flatten(2).transpose(1, 2)

        return x
