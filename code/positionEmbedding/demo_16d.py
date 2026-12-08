"""
16 维位置编码数值演示（对应笔记 MLNote/Attention位置编码.md 的各个示例）。

运行：
    cd code
    python positionEmbedding/demo_16d.py

打印的数值与笔记中的表格一一对应；文件末尾的断言同时充当正确性自检。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from positionEmbedding import (  # noqa: E402
    apply_rope,
    clipped_relative_index,
    learned_absolute_table,
    ntk_aware_base,
    relative_sinusoid,
    rope_cache,
    rope_freqs,
    sinusoidal_freqs,
    sinusoidal_shift_matrix,
    sinusoidal_table,
    t5_bucket_np,
    xl_attention_logits,
)
from positionEmbedding.learned_absolute import LearnedAbsolutePositionalEncoding  # noqa: E402
from positionEmbedding.t5_bias import T5RelativePositionBias  # noqa: E402

D = 16
np.set_printoptions(precision=4, suppress=True, linewidth=180)


def title(text: str) -> None:
    print("\n" + "=" * 78)
    print(text)
    print("=" * 78)


def show(name: str, arr: np.ndarray) -> None:
    print(f"{name}  shape={tuple(arr.shape)}")
    print(np.asarray(arr))


# ---------------------------------------------------------------- 0. 动机
def demo_permutation_equivariance() -> None:
    title("0. Self-Attention 是置换等变的（因此必须额外注入位置信息）")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, D))
    w = rng.normal(size=(D, D)) / np.sqrt(D)

    def attention(h: np.ndarray) -> np.ndarray:
        q, k, v = h @ w, h @ w, h @ w
        logits = q @ k.T / np.sqrt(D)
        a = np.exp(logits - logits.max(axis=-1, keepdims=True))
        a /= a.sum(axis=-1, keepdims=True)
        return a @ v

    perm = np.array([2, 0, 3, 1])
    diff = np.abs(attention(x[perm]) - attention(x)[perm]).max()
    print(f"attention(PX) 与 P·attention(X) 的最大差异 = {diff:.2e}")
    print("=> 打乱 token 顺序只会让输出跟着打乱，模型本身对顺序一无所知。")
    assert diff < 1e-12


# ------------------------------------------------------- 1. Sinusoidal
def demo_sinusoidal() -> np.ndarray:
    title("1. Sinusoidal 绝对位置编码（d=16, base=10000）")
    freqs = sinusoidal_freqs(D)
    show("每个 2D 平面的角频率 w_i", freqs)
    print("波长 2*pi/w_i =", np.array2string(2 * np.pi / freqs, precision=2))

    pe = sinusoidal_table(6, D)
    show("PE[pos, 0:8]（偶数维，sin；奇数维为对应 cos）", pe[:4, :8])

    shift = sinusoidal_shift_matrix(D, 3.0)
    err = np.abs(shift @ pe[0] - pe[3]).max()
    print(f"PE(0+3) == R_3 @ PE(0) 的最大误差 = {err:.2e}")
    assert err < 1e-12

    gram = pe @ pe.T
    show("Gram 矩阵 PE @ PE.T（只依赖 |i-j|）", gram[:5, :5])
    toeplitz_err = np.abs(np.array([[gram[i, j] - gram[0, abs(i - j)] for j in range(6)] for i in range(6)])).max()
    print(f"Toeplitz 性质（位置差相同则内积相同）最大偏差 = {toeplitz_err:.2e}")
    assert toeplitz_err < 1e-12
    return pe


# --------------------------------------------------- 2. Learned absolute
def demo_learned_absolute() -> None:
    title("2. 可学习绝对位置编码（初始化后，d=16, max_len=4）")
    table = learned_absolute_table(4, D, seed=0)
    show("可学习位置表 P（示意值，训练后会变化）", table)
    print("参数量 = max_len * d_model =", 4 * D)

    rng = np.random.default_rng(1)
    tokens = rng.normal(size=(4, D))
    ctx = tokens + table
    print("加位置前后第 0 行的差异范数 =", np.linalg.norm(ctx[0] - tokens[0]))

    module = LearnedAbsolutePositionalEncoding(max_len=4, d_model=D)
    try:
        module(8)
    except ValueError as exc:
        print("尝试长度 8：", exc)


# -------------------------------------------------------- 3. Shaw relative
def demo_shaw() -> np.ndarray:
    title("3. Shaw 相对位置表示（d=16, L=4, clip k=2, 1 个 head）")
    rel_idx = clipped_relative_index(4, clip=2)
    show("查表下标 clip(j-i)+k", rel_idx)
    print("对应相对距离 clip(j-i) =")
    print(rel_idx - 2)

    u = 0.5 ** np.arange(D)  # 构造一个能量递减的基向量，便于手算
    a_key = {k: (k / 4.0) * u for k in range(-2, 3)}
    show("a^K_{-2} 的前 4 维", a_key[-2][:4])
    show("a^K_{-1} 的前 4 维", a_key[-1][:4])
    show("a^K_{+1} 的前 4 维", a_key[1][:4])

    length = 4
    x = np.eye(length, D)  # x_i = e_i，W_Q = W_K = W_V = I
    q = k = v = x
    base = q @ k.T
    correction = np.zeros((length, length))
    for i in range(length):
        for j in range(length):
            kk = rel_idx[i, j] - 2
            correction[i, j] = q[i] @ a_key[kk] / np.sqrt(D)
    logits = base + correction
    show("content logits = q_i·k_j", base)
    show("相对位置修正项 q_i·a^K_{clip(j-i)} / sqrt(d)", correction)
    show("总 logits", logits)

    def softmax(z: np.ndarray) -> np.ndarray:
        e = np.exp(z - z.max(axis=-1, keepdims=True))
        return e / e.sum(axis=-1, keepdims=True)

    alpha = softmax(logits)
    show("softmax(logits)", alpha)

    a_val = {kk: (kk / 2.0) * u for kk in range(-2, 3)}
    z3 = np.zeros(D)
    for j in range(length):
        z3 += alpha[3, j] * (v[j] + a_val[rel_idx[3, j] - 2])
    show("第 3 个位置的输出 z_3（前 8 维）", z3[:8])
    print("注意：j=0 与 j=1 的距离 -3、-2 都被 clip 成 -2，因此两列 logit 相同。")
    return logits


# ------------------------------------------------------ 4. Transformer-XL
def demo_transformer_xl() -> None:
    title("4. Transformer-XL 相对位置（d=16, L=8, 固定随机初始化）")
    rng = np.random.default_rng(7)
    x = rng.normal(size=(8, D)) * 0.5
    x[4:] = x[:4]  # 后 4 个 token 与开头完全相同，便于比较“同一内容、不同绝对位置”
    w = np.eye(D)
    u = np.full(D, 0.1)
    v = np.full(D, -0.05)

    out = xl_attention_logits(x, w, w, w, u, v)
    i = 4
    show(f"第 {i} 行四项分解（j=0..5）", np.stack([
        out["content_content"][i],
        out["content_position"][i],
        out["position_content"][i],
        out["position_position"][i],
        out["total"][i],
    ])[:, :6])
    print("行顺序：content->content | content->position | global->content | global->position | 合计")

    offsets = np.array([0, 1, 2])
    show("R_{i-j} 在 i-j=0,1,2 时的前 4 维", relative_sinusoid(offsets, D)[:, :4])

    # 关键性质：x[5]=x[1]、x[4]=x[0]，内容对相同、距离都是 1，但绝对位置不同
    pe = sinusoidal_table(8, D)
    y = x + pe
    abs_54 = y[5] @ y[4] / np.sqrt(D)
    abs_10 = y[1] @ y[0] / np.sqrt(D)
    print(f"\n绝对位置编码：score(5,4)={abs_54:.4f}，score(1,0)={abs_10:.4f}，"
          f"差 {abs(abs_54 - abs_10):.4f}")
    print(f"Transformer-XL：score(5,4)={out['total'][5, 4]:.6f}，"
          f"score(1,0)={out['total'][1, 0]:.6f}")
    print("=> 相对编码的分数只由 (内容, 距离) 决定，与绝对位置无关，故可跨段复用缓存。")
    assert abs(out["total"][5, 4] - out["total"][1, 0]) < 1e-12


# -------------------------------------------------------------- 5. T5 bias
def demo_t5() -> None:
    title("5. T5 相对位置偏置（num_buckets=8, max_distance=16, 2 个 head）")
    rels = np.arange(-15, 16)
    buckets = t5_bucket_np(rels, bidirectional=True, num_buckets=8, max_distance=16)
    show("相对距离 -> 桶编号（双向）", np.stack([rels, buckets]))
    print("桶数减半后 0..3 表示负向，4..7 表示正向；近距离（|d|<2）一桶一格，远距离对数分桶。")

    torch.manual_seed(0)
    bias_layer = T5RelativePositionBias(num_buckets=8, max_distance=16, num_heads=2)
    with torch.no_grad():
        bias_layer.embedding.weight.copy_(
            torch.tensor([[0.30, -0.20], [0.10, 0.05], [-0.05, 0.15], [-0.20, 0.25],
                          [0.25, 0.10], [0.15, -0.10], [0.05, 0.20], [-0.10, -0.05]])
        )
    bias = bias_layer(6).detach().squeeze(0).numpy()
    show("head0 的 6x6 偏置矩阵", bias[0])
    print("每个 (layer, head) 只学 8 个标量；T5 真实配置是 32 个桶 / 最大距离 128。")

    rng = np.random.default_rng(2)
    q = rng.normal(size=(6, D))
    k = rng.normal(size=(6, D))
    logits = q @ k.T / np.sqrt(D) + bias[0]
    show("head0 的最终 logits = q·k/sqrt(16) + bias", logits)


# ----------------------------------------------------------------- 6. RoPE
def demo_rope() -> None:
    title("6. RoPE（d=16, base=10000）")
    freqs = rope_freqs(D)
    show("角频率 w_i = base^(-2i/d)", freqs)
    print("波长 2*pi/w_i =", np.array2string(2 * np.pi / freqs, precision=2))

    show("每维的旋转角度 m*w_i（m=0..3）", np.arange(4)[:, None] * freqs[None, :])

    q = np.tile([1.0, 0.0], D // 2)
    k = np.tile([1.0, 0.0], D // 2)
    m, n = 1, 3

    def rotate(vec: np.ndarray, pos: int) -> np.ndarray:
        c, s = rope_cache(pos + 1, D)
        return apply_rope(vec[None, :], c[pos][None, :], s[pos][None, :])[0]

    qm, kn = rotate(q, m), rotate(k, n)
    show(f"q 在 m={m} 旋转后", qm)
    show(f"k 在 n={n} 旋转后", kn)
    print(f"q'_m·k'_n = {qm @ kn:.4f}；理论值 sum_k cos((n-m)w_k) = "
          f"{np.cos((n - m) * freqs).sum():.4f}")
    assert abs(qm @ kn - np.cos((n - m) * freqs).sum()) < 1e-10

    rng = np.random.default_rng(3)
    qr, kr = rng.normal(size=D), rng.normal(size=D)
    diffs = []
    for a in range(6):
        for b in range(6):
            base_score = rotate(qr, a) @ rotate(kr, b)
            shifted = rotate(qr, a + 5) @ rotate(kr, b + 5)
            diffs.append(abs(base_score - shifted))
    print(f"相对性检验：所有 (m,n) 上同时平移 5 位，分数最大偏差 = {max(diffs):.2e}")
    assert max(diffs) < 1e-10

    print("\n夹角固定为 (n-m)*w（q=k=[1,0,...] 时分数 = sum cos(Δ*w)）：")
    for delta in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        print(f"  Δ={delta:4d}  score={np.cos(delta * freqs).sum():+.4f}")

    cos_i, sin_i = rope_cache(4, D)
    vec = np.arange(1, D + 1, dtype=np.float64) / D
    # 两种写法等价于对“维度顺序”做同一个固定置换：[0,2,4,...,14,1,3,...,15]
    perm = np.concatenate([np.arange(0, D, 2), np.arange(1, D, 2)])
    inter = apply_rope(vec[None, :], cos_i[2][None, :], sin_i[2][None, :], interleaved=True)[0]
    half = apply_rope(vec[perm][None, :], cos_i[2][None, :], sin_i[2][None, :], interleaved=False)[0]
    print(f"\nrotate_half 与 interleaved 两种写法的等价性（同一维度置换下）最大偏差 = "
          f"{np.abs(half - inter[perm]).max():.2e}")
    assert np.allclose(half, inter[perm])

    print("\n长度外推：")
    print(f"  NTK-aware base（scale=4, d=16）= {ntk_aware_base(10000.0, 4.0, D):.1f}")
    c8, _ = rope_cache(9, D, position_scale=2.0)
    c4 = rope_cache(5, D)[0][4]
    print(f"  PI（s=2）：位置 8 的 cos 与位置 4 的 cos 最大偏差 = {np.abs(c8[8] - c4).max():.2e}")


# --------------------------------------------------------------- 7. summary
def demo_summary() -> None:
    title("7. 各方案一览")
    rows = [
        ("Sinusoidal", "绝对", "0", "中（可平移外推，未见训练分布外位置）"),
        ("Learned", "绝对", "L*d", "无（受 max_len 限制）"),
        ("Shaw", "相对", "2*(2k+1)*d_a", "较好（clip 后距离可复用）"),
        ("Transformer-XL", "相对", "2*d_head + 2*d", "好（相对 + 循环缓存）"),
        ("T5 bias", "相对偏置", "layers*heads*buckets", "好（对数分桶）"),
        ("RoPE", "相对（旋转）", "0", "好（配合 PI/NTK/YaRN 可扩到 10^5+）"),
    ]
    for name, kind, params, extrap in rows:
        print(f"{name:<16}{kind:<12}{params:<24}{extrap}")


if __name__ == "__main__":
    demo_permutation_equivariance()
    demo_sinusoidal()
    demo_learned_absolute()
    demo_shaw()
    demo_transformer_xl()
    demo_t5()
    demo_rope()
    demo_summary()
    print("\n全部自检通过。")
