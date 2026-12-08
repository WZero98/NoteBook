"""
位置编码（Positional Encoding）参考实现。

覆盖 Attention 中六种主流位置编码：
    Sinusoidal / Learned Absolute / Shaw Relative / Transformer-XL / T5 Bias / RoPE

每个模块同时提供 numpy 参考实现（便于手算核对）与可直接用于模型的 nn.Module。
"""

from __future__ import annotations

from .learned_absolute import LearnedAbsolutePositionalEncoding, learned_absolute_table
from .rope import (
    RotaryEmbedding,
    apply_rope,
    apply_rotary_pos_emb,
    ntk_aware_base,
    rope_cache,
    rope_freqs,
)
from .shaw_relative import ShawRelativeSelfAttention, clipped_relative_index
from .sinusoidal import (
    SinusoidalPositionalEncoding,
    sinusoidal_freqs,
    sinusoidal_shift_matrix,
    sinusoidal_table,
)
from .t5_bias import T5RelativePositionBias, t5_bucket_np, t5_relative_position_bucket
from .transformer_xl import TransformerXLRelativeAttention, relative_sinusoid, xl_attention_logits

__all__ = [
    "SinusoidalPositionalEncoding",
    "sinusoidal_freqs",
    "sinusoidal_shift_matrix",
    "sinusoidal_table",
    "LearnedAbsolutePositionalEncoding",
    "learned_absolute_table",
    "ShawRelativeSelfAttention",
    "clipped_relative_index",
    "TransformerXLRelativeAttention",
    "relative_sinusoid",
    "xl_attention_logits",
    "T5RelativePositionBias",
    "t5_bucket_np",
    "t5_relative_position_bucket",
    "RotaryEmbedding",
    "apply_rope",
    "apply_rotary_pos_emb",
    "ntk_aware_base",
    "rope_cache",
    "rope_freqs",
]
