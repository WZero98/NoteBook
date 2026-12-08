"""
T5 相对位置偏置（Raffel et al., 2020, "Exploring the Limits of Transfer Learning with a
Unified Text-to-Text Transformer", §2.1 / §3.5）。

T5 完全不加位置向量，只在 attention logits 上加一个标量偏置：

    logit_ij = q_i^T k_j / sqrt(d_k) + b_h( bucket(i - j) )

bucket 把相对距离映射到 num_buckets 个桶：近距离一桶一格（精确），远距离按对数分桶
（相对分辨率）。每个 head 一张 b_h，参数量仅 num_layers * num_heads * num_buckets。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn


def t5_relative_position_bucket(
    relative_position: Tensor,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> Tensor:
    """把相对距离（j - i）映射为桶编号，返回 long 张量。"""
    relative_buckets = torch.zeros_like(relative_position, dtype=torch.long)
    if bidirectional:
        num_buckets //= 2
        relative_buckets += (relative_position > 0).long() * num_buckets
        relative_position = relative_position.abs()
    else:
        relative_position = torch.clamp(-relative_position, min=0)

    max_exact = num_buckets // 2
    is_small = relative_position < max_exact

    rel_float = relative_position.float().clamp(min=max_exact)
    rel_large = max_exact + (
        torch.log(rel_float / max_exact)
        / math.log(max_distance / max_exact)
        * (num_buckets - max_exact)
    ).long()
    rel_large = rel_large.clamp(max=num_buckets - 1)
    return relative_buckets + torch.where(is_small, relative_position, rel_large)


class T5RelativePositionBias(nn.Module):
    """每个 (layer, head) 一组可学习的桶偏置，输出形状 (1, num_heads, L, L)。"""

    def __init__(
        self,
        num_buckets: int = 32,
        max_distance: int = 128,
        num_heads: int = 8,
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.max_distance = max_distance
        self.bidirectional = bidirectional
        self.embedding = nn.Embedding(num_buckets, num_heads)
        nn.init.zeros_(self.embedding.weight)

    def forward(self, seq_len: int, device: torch.device | None = None) -> Tensor:
        ctx = torch.arange(seq_len, device=device)
        rel = ctx[None, :] - ctx[:, None]  # j - i
        buckets = t5_relative_position_bucket(
            rel, self.bidirectional, self.num_buckets, self.max_distance
        )
        return self.embedding(buckets).permute(2, 0, 1).unsqueeze(0)


def t5_bucket_np(
    relative_positions: np.ndarray,
    bidirectional: bool = True,
    num_buckets: int = 32,
    max_distance: int = 128,
) -> np.ndarray:
    """numpy 包装，便于打印与手算核对。"""
    out = t5_relative_position_bucket(
        torch.as_tensor(np.asarray(relative_positions), dtype=torch.long),
        bidirectional,
        num_buckets,
        max_distance,
    )
    return out.numpy()
