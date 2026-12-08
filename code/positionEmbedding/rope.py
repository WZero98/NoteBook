"""
旋转位置编码 RoPE（Su et al., 2021/2024, "RoFormer: Enhanced Transformer with Rotary
Position Embedding"）。

把 q、k 的每两维看作一个复平面，按位置 m 旋转角度 m*w_i：

    q'_m[2i]   = q[2i] cos(m w_i) - q[2i+1] sin(m w_i)
    q'_m[2i+1] = q[2i] sin(m w_i) + q[2i+1] cos(m w_i)

于是 q'_m · k'_n = f(q, k, m - n)：绝对旋转，相对效果。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


def rope_freqs(d_model: int, base: float = 10000.0) -> np.ndarray:
    """返回每对维度的角频率 w_i = base^(-2i/d)，形状 (d/2,)。"""
    i = np.arange(0, d_model, 2, dtype=np.float64)
    return base ** (-i / d_model)


def rope_cache(
    seq_len: int,
    d_model: int,
    base: float = 10000.0,
    position_scale: float = 1.0,
    pos_offset: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (cos, sin)，形状均为 (seq_len, d_model/2)。

    position_scale = s 即位置插值（Position Interpolation, Chen et al., 2023）：
    把位置 p 换成 p/s，等价于把可用的最大位置放大 s 倍。
    """
    pos = (np.arange(seq_len, dtype=np.float64) + pos_offset) / position_scale
    angles = pos[:, None] * rope_freqs(d_model, base)[None, :]
    return np.cos(angles), np.sin(angles)


def apply_rope(
    x: np.ndarray,
    cos: np.ndarray,
    sin: np.ndarray,
    interleaved: bool = True,
) -> np.ndarray:
    """对最后一维做旋转。x: (..., L, d)，cos/sin: (L, d/2)。

    interleaved=True  -> 配对 (2i, 2i+1)，RoFormer 原味实现；
    interleaved=False -> 配对 (i, i + d/2)，GPT-NeoX / LLaMA 的 rotate_half 写法。
    两者只差一个固定的坐标置换。
    """
    if interleaved:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x, dtype=np.result_type(x, cos, sin))
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out

    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)


def ntk_aware_base(base: float, scale: float, d_model: int) -> float:
    """NTK-aware 插值（bloc97, 2023）：不改位置索引，而是放大 base 让低频更快。"""
    return base * scale ** (d_model / (d_model - 2))


def rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


class RotaryEmbedding(nn.Module):
    """LLaMA 风格的 RoPE 缓存（rotate_half 约定），dtype 可选 float32 以保证精度。"""

    def __init__(
        self,
        dim: int,
        base: float = 10000.0,
        max_seq_len: int = 4096,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("RoPE dim must be even")
        self.dim = dim
        self.base = base
        self.max_seq_len = max_seq_len
        self.dtype = dtype
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len: int, device: torch.device | None = None, pos_offset: int = 0) -> tuple[Tensor, Tensor]:
        t = torch.arange(seq_len, device=device, dtype=torch.float32) + pos_offset
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(self.dtype), emb.sin().to(self.dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, base={self.base}, max_seq_len={self.max_seq_len}"


def apply_rotary_pos_emb(
    q: Tensor,
    k: Tensor,
    cos: Tensor,
    sin: Tensor,
    unsqueeze_dim: int = 1,
) -> tuple[Tensor, Tensor]:
    """q/k: (B, H, L, D) 或 (B, L, H, D)；cos/sin: (L, D)。返回旋转后的 q、k（v 不旋转）。

    (B, L, H, D) 用 unsqueeze_dim=1；(B, H, L, D) 用 unsqueeze_dim=0。
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
