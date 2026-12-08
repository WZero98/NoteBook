"""
Shaw 相对位置表示（Shaw et al., 2018, "Self-Attention with Relative Position Representations"）。

核心：不再把位置向量加到输入上，而是把「相对距离」编码成向量，注入 K（以及 V）：

    e_ij = (x_i W_Q) (x_j W_K + a^K_{clip(j-i)})^T / sqrt(d_z)
    z_i  = sum_j alpha_ij (x_j W_V + a^V_{clip(j-i)})

a^K, a^V ∈ R^{(2k+1) x d_a} 是可学习表，clip(·) 把超长距离截断到 ±k，
保证参数不会随序列长度增长，也不存在“见过 / 没见过”的位置。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn


def clipped_relative_index(length: int, clip: int) -> np.ndarray:
    """返回 (L, L) 的查表下标，元素为 clip(j - i, -k, k) + k，取值范围 [0, 2k]。"""
    j = np.arange(length)[None, :]
    i = np.arange(length)[:, None]
    return np.clip(j - i, -clip, clip) + clip


class ShawRelativeSelfAttention(nn.Module):
    """带 K/V 相对位置向量的多头自注意力（论文式 (3)(4) 的实现）。"""

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_relative_position: int = 8,
        d_a: int | None = None,
        add_to_values: bool = True,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_a = d_a if d_a is not None else self.d_k
        self.max_relative_position = max_relative_position
        self.num_relative = 2 * max_relative_position + 1
        self.add_to_values = add_to_values

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.rel_key = nn.Embedding(self.num_relative, self.d_a)
        self.rel_key_proj = nn.Linear(self.d_a, self.d_k, bias=False)
        if add_to_values:
            self.rel_value = nn.Embedding(self.num_relative, self.d_a)
            self.rel_value_proj = nn.Linear(self.d_a, self.d_k, bias=False)

    def forward(self, x: Tensor, mask: Tensor | None = None) -> Tensor:
        """x: (B, L, d_model)；mask: (B, 1, 1, L) 的布尔掩码（True 表示保留）。"""
        b, l, _ = x.shape
        h, dk = self.num_heads, self.d_k
        q = self.q_proj(x).view(b, l, h, dk).transpose(1, 2)  # (B, H, L, dk)
        k = self.k_proj(x).view(b, l, h, dk).transpose(1, 2)
        v = self.v_proj(x).view(b, l, h, dk).transpose(1, 2)

        rel_idx = torch.as_tensor(clipped_relative_index(l, self.max_relative_position))
        k_rel = self.rel_key_proj(self.rel_key(rel_idx))  # (L, L, dk)

        # 位置项：(x_i W_Q) · (a^K_{j-i} W_K^rel)，对所有 head 共享同一张相对表
        logits = q @ k.transpose(-1, -2)
        logits = logits + torch.einsum("bhid,ijd->bhij", q, k_rel)
        logits = logits / math.sqrt(dk)
        if mask is not None:
            logits = logits.masked_fill(~mask, float("-inf"))
        attn = logits.softmax(dim=-1)

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        if self.add_to_values:
            v_rel = self.rel_value_proj(self.rel_value(rel_idx))  # (L, L, dk)
            out = out + torch.einsum("bhij,ijd->bhid", attn, v_rel)
        out = out.transpose(1, 2).reshape(b, l, h * dk)
        return self.out_proj(out)
