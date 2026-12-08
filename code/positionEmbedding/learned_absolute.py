"""
可学习绝对位置编码（Bert / GPT-2 做法，Devlin et al., 2019；Radford et al., 2019）。

    h_i = e(token_i) + P[i],   P ∈ R^{max_len x d_model} 为可训练参数

优点：完全由数据驱动，实现为零成本；缺点：参数随 max_len 线性增长，
且 max_len 之外的表项没有梯度，无法直接外推。
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor, nn


def learned_absolute_table(max_len: int, d_model: int, seed: int = 0) -> np.ndarray:
    """演示用的“初始化后”位置表（正态初始化，标准差 0.02，与 BERT 一致）。"""
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 0.02, size=(max_len, d_model))


class LearnedAbsolutePositionalEncoding(nn.Module):
    """按位置索引查表的可学习绝对位置编码。"""

    def __init__(self, max_len: int, d_model: int, init_std: float = 0.02) -> None:
        super().__init__()
        self.max_len = max_len
        self.weight = nn.Parameter(torch.randn(max_len, d_model) * init_std)

    def forward(self, length: int) -> Tensor:
        """返回前 length 个位置向量，形状 (length, d_model)，可直接与 embedding 相加。"""
        if length > self.max_len:
            raise ValueError(
                f"length {length} > max_len {self.max_len}: 绝对位置表没有更长的行，无法外推"
            )
        return self.weight[:length]

    def extra_repr(self) -> str:
        return f"max_len={self.max_len}, d_model={self.weight.size(1)}"
