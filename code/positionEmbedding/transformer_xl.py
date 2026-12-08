"""
Transformer-XL 相对位置编码（Dai et al., 2019, "Transformer-XL: Attentive Language Models
Beyond a Fixed-Length Context"）。

把 q_i^T k_j 拆成四项，用相对距离的正弦向量 R_{i-j} 取代绝对位置 U_j，并引入两个
全局可学习向量 u（content bias）、v（position bias）：

    A_ij = E_{x_i}^T W_q^T W_{k,E} E_{x_j}      # content -> content
         + E_{x_i}^T W_q^T W_{k,R} R_{i-j}      # content -> position
         + u^T          W_{k,E} E_{x_j}         # global  -> content
         + v^T          W_{k,R} R_{i-j}         # global  -> position

因为 R 只依赖 i-j，缓存上一段（segment）隐状态时不必知道它在原序列中的绝对位置，
这就是 Transformer-XL 能做跨段循环（recurrence）的前提。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from .sinusoidal import sinusoidal_freqs


def relative_sinusoid(offsets: np.ndarray, d_model: int, base: float = 10000.0) -> np.ndarray:
    """为任意（可正可负的）相对距离构造正弦向量，形状 (len(offsets), d_model)。

    负距离直接代入 sin/cos：sin(-x) = -sin(x)，cos(-x) = cos(x)，无需额外分支。
    """
    offsets = np.asarray(offsets, dtype=np.float64)
    angles = offsets[:, None] * sinusoidal_freqs(d_model, base)[None, :]
    r = np.empty((offsets.shape[0], d_model), dtype=np.float64)
    r[:, 0::2] = np.sin(angles)
    r[:, 1::2] = np.cos(angles)
    return r


def xl_attention_logits(
    x: np.ndarray,
    w_q: np.ndarray,
    w_k_e: np.ndarray,
    w_k_r: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    base: float = 10000.0,
) -> dict[str, np.ndarray]:
    """numpy 参考实现：返回四项分解结果与总和（未做 softmax）。"""
    length, d_model = x.shape
    q = x @ w_q.T  # (L, d)
    k_e = x @ w_k_e.T  # (L, d)
    offsets = np.arange(length)[None, :] - np.arange(length)[:, None]  # j - i
    r_rel = relative_sinusoid(offsets.reshape(-1), d_model, base).reshape(length, length, d_model)
    k_r = r_rel @ w_k_r.T  # (L, L, d)

    content_content = q @ k_e.T
    content_position = np.einsum("id,ijd->ij", q, k_r)
    position_content = np.broadcast_to(k_e @ u, (length, length))
    position_position = np.einsum("ijd,d->ij", k_r, v)
    total = content_content + content_position + position_content + position_position
    return {
        "content_content": content_content,
        "content_position": content_position,
        "position_content": position_content,
        "position_position": position_position,
        "total": total / math.sqrt(d_model),
        "r_rel": r_rel,
    }


class TransformerXLRelativeAttention(nn.Module):
    """单段（无记忆缓存）的 Transformer-XL 相对注意力，便于对照公式实现。"""

    def __init__(self, d_model: int, num_heads: int, base: float = 10000.0) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.base = base
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_e_proj = nn.Linear(d_model, d_model)
        self.k_r_proj = nn.Linear(d_model, self.d_k, bias=False)
        self.v_proj = nn.Linear(d_model, d_model)
        self.u = nn.Parameter(torch.zeros(self.d_k))
        self.v = nn.Parameter(torch.zeros(self.d_k))
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: Tensor, mem: Tensor | None = None) -> Tensor:
        """x: (B, L, d)；mem: (B, Lm, d) 上一段缓存（拼接在前）。"""
        if mem is not None:
            x_cat = torch.cat([mem, x], dim=1)
        else:
            x_cat = x
        b, l, _ = x.shape
        lm = x_cat.size(1)
        h, dk = self.num_heads, self.d_k

        q = self.q_proj(x).view(b, l, h, dk).transpose(1, 2)  # (B,H,L,dk)
        k_e = self.k_e_proj(x_cat).view(b, lm, h, dk).transpose(1, 2)
        v = self.v_proj(x_cat).view(b, lm, h, dk).transpose(1, 2)
        k_r_single = self.k_r_proj.weight  # (dk, d)

        # 相对距离：查询在 x 中的位置 (lm - l + i)，键在拼接序列中的位置 j
        rel = torch.arange(lm).unsqueeze(0) - (torch.arange(l) + (lm - l)).unsqueeze(1)
        r_np = relative_sinusoid(rel.reshape(-1).numpy(), k_r_single.size(1), self.base)
        r = torch.tensor(r_np, dtype=x.dtype, device=x.device).view(l, lm, -1)
        k_r = r @ k_r_single.T.to(x.dtype)  # (L, Lm, dk)

        content_content = q @ k_e.transpose(-1, -2)
        content_position = torch.einsum("bhid,ijd->bhij", q, k_r)
        position_content = torch.einsum("d,bhjd->bhj", self.u, k_e).unsqueeze(2)
        position_position = torch.einsum("ijd,d->ij", k_r, self.v).unsqueeze(0).unsqueeze(0)

        logits = (content_content + content_position + position_content + position_position) / math.sqrt(dk)
        attn = logits.softmax(dim=-1)
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        return self.out_proj(out.transpose(1, 2).reshape(b, l, h * dk))
