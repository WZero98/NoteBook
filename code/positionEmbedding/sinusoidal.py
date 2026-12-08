"""
正弦 / 余弦绝对位置编码（Vaswani et al., 2017, "Attention Is All You Need", §3.5）。

    PE[pos, 2i]   = sin(pos * w_i)
    PE[pos, 2i+1] = cos(pos * w_i)
    w_i = base ** (-2i / d_model),  base = 10000

同一 pos 的相邻两维构成一个 2D 平面，pos 增加 k 等价于在每个平面上旋转 k * w_i
（第 0 个平面转得最快，第 d/2-1 个最慢）。因此 PE(pos + k) 是 PE(pos) 的线性变换。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn


def sinusoidal_freqs(d_model: int, base: float = 10000.0) -> np.ndarray:
    """返回每个 2D 平面的角频率 w_i = base^(-2i/d)，形状 (d_model/2,)。"""
    i = np.arange(0, d_model, 2, dtype=np.float64)
    return np.exp(-math.log(base) * i / d_model)


def sinusoidal_table(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    """构造 (seq_len, d_model) 的位置编码表。"""
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    angles = pos * sinusoidal_freqs(d_model, base)[None, :]
    pe = np.empty((seq_len, d_model), dtype=np.float64)
    pe[:, 0::2] = np.sin(angles)
    pe[:, 1::2] = np.cos(angles)
    return pe


def sinusoidal_shift_matrix(d_model: int, k: float, base: float = 10000.0) -> np.ndarray:
    """返回 R_k，使 PE(pos + k) = R_k @ PE(pos)。

    PE 的一对维是 (sin(pos*w_i), cos(pos*w_i))，因此每个 2D 平面的变换矩阵是
    [[cos(k*w_i), sin(k*w_i)], [-sin(k*w_i), cos(k*w_i)]]。
    """
    angles = sinusoidal_freqs(d_model, base) * k
    cos, sin = np.cos(angles), np.sin(angles)
    shift = np.zeros((d_model, d_model), dtype=np.float64)
    for i in range(d_model // 2):
        shift[2 * i : 2 * i + 2, 2 * i : 2 * i + 2] = [[cos[i], sin[i]], [-sin[i], cos[i]]]
    return shift


class SinusoidalPositionalEncoding(nn.Module):
    """固定（不参与训练）的正弦位置编码，直接加到输入 embedding 上。"""

    def __init__(
        self,
        d_model: int,
        max_len: int = 512,
        base: float = 10000.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        pe = torch.tensor(sinusoidal_table(max_len, d_model, base), dtype=torch.float32)
        # persistent=False：不写进 state_dict，省显存且不会与旧权重冲突
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.max_len = max_len

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, L, d_model)，返回同形状张量。"""
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(f"sequence length {seq_len} exceeds max_len {self.max_len}")
        return self.dropout(x + self.pe[:, :seq_len].to(x.dtype))
