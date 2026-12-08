# Attention 位置编码：作用、演进与主流实现

> 个人学习笔记：从 Self-Attention 的置换等变性出发，梳理 2017–2026 年六种主流位置编码的动机、公式、16 维数值示例与代码实现，最后给出选型建议。
>
> 配套代码：[`../code/positionEmbedding/`](../code/positionEmbedding/)（numpy 参考实现 + 可直接使用的 `nn.Module`）
>
> 数值复现：`cd code && python positionEmbedding/demo_16d.py`

---

## 0. 速查表

| 方案 | 年份 | 类型 | 位置信息进入哪里 | 额外参数量 | 一句话总结 |
|------|------|------|------------------|-----------|-----------|
| Sinusoidal | 2017 | 绝对 | 输入 embedding（+） | 0 | 固定三角函数，靠“旋转”表达相对位移 |
| Learned Absolute | 2018 | 绝对 | 输入 embedding（+） | $L_{\max}\cdot d$ | 每个位置一个可学习向量，简单但不可外推 |
| Shaw Relative | 2018 | 相对 | K、V（+ 向量） | $2(2k{+}1)d_a$ | 把“距离 $j-i$ ”变成可学习向量加到 K/V 上 |
| Transformer-XL | 2019 | 相对 | attention logits（四项分解） | $\approx d^2$ （含 $W_{k,R}$ ） | 用相对距离的正弦向量替代绝对位置，支持跨段缓存 |
| T5 Bias | 2020 | 相对偏置 | attention logits（+ 标量） | $N_\ell\cdot H\cdot B$ | 距离分桶后查一个标量偏置，位置不进 value |
| RoPE | 2021 | 旋转（相对） | q、k（旋转） | 0 | 按位置旋转 q/k，内积只依赖 $m-n$ |

> $N_\ell$ ：层数； $H$ ：head 数； $B$ ：桶数； $d_a$ ：相对向量维度； $L_{\max}$ ：训练时最大长度。更完整的横向对比见 §9。

---

## 1. 背景：Attention 为什么必须额外注入位置

### 1.1 Self-Attention 本身是置换等变的

设输入 $X\in\mathbb{R}^{L\times d}$ ， $P$ 为任意置换矩阵（置换矩阵（Permutation Matrix）是一种特殊的方阵，它的每一行和每一列都恰好只有一个元素为 1，其余元素全为 0，具有正交性，即 $P^\top P=I$ ， $I$ 为单位矩阵），单头 self-attention 为

```math
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
```

```math
\mathrm{Attn}(X)=\mathrm{softmax}\left(\frac{XW_QW_K^\top X^\top}{\sqrt{d_k}}\right)XW_V
=\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
```

把 token 顺序打乱（ $X'=PX$ ）：

```math
\mathrm{Attn}(PX)=\mathrm{softmax}\left(\frac{P QK^\top P^\top}{\sqrt{d_k}}\right)P V
= P\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)P^\top P V
= P\mathrm{Attn}(X).
```

也就是说 **输出只是跟着一起置换**： $\mathrm{Attn}(PX)=P\mathrm{Attn}(X)$ 。推论：

- 模型对“第 1 个词和第 3 个词交换”与“原本顺序”给出同一组加权结果，只是排列不同；
- 任何对序列做池化的下游操作（mean pooling、CLS 前的平均）**完全不变**；
- 于是 “猫 追 狗” 与 “狗 追 猫” 在纯 attention 眼里是同一个 bag-of-tokens。

`demo_16d.py` 第 0 节用 4×16 的随机输入验证了这一点：`attention(PX)` 与 `P·attention(X)` 的最大差异是 $2.2\times10^{-16}$ （浮点误差）。

### 1.2 位置编码要满足什么

| 性质 | 含义 | 为什么重要 |
|------|------|-----------|
| **唯一性** | $f(i)\neq f(j)$ ，不同位置可区分 | 否则“第 3 个词”和“第 4 个词”无法区分 |
| **相对性 / 平移不变** | 打分只依赖 $i-j$ ： $g(x_i,x_j,i,j)=g(x_i,x_j,i-j)$ | 语言中“相隔 2 个词”比“绝对第 7 位”更有意义；同一模式可平移到任意位置 |
| **外推性** | 训练长度之外仍可定义、且分布不崩 | 长文档、长上下文推理 |
| **局部性先验** | 距离越远、注意力越弱 | 与语言的局部依赖一致，可作为归纳偏置 |
| **效率** | 不显著增加参数/显存，兼容 KV cache 与 FlashAttention | 工程可行性，往往比“理论上更优雅”更重要 |

> 注意“相对性”与“绝对性”并非互斥：正弦编码本身有 Toeplitz 结构（相对可解释），但它作用在**输入**上，因此模型同时能拿到绝对位置；RoPE 则把相对性写进了内积结构，但旋转角依赖绝对位置 $m$ 。真正“纯相对”的是 Shaw / T5 / ALiBi 这类直接改 logits 的方案。

### 1.3 三大范式（外加一个“什么都不加”）

```
                       ┌── 绝对（加到输入 embedding）
                       │     Sinusoidal / Learned Absolute
位置信息注入方式 ──────┼── 相对偏置（改 attention logits）
                       │     Shaw / Transformer-XL / T5 Bias / ALiBi
                       └── 旋转（改 q、k）
                             RoPE

        （另类）不加：NoPE；用上下文动态定义位置：CoPE
```

三者的关键差别在**信息流向**：

| 范式 | 位置是否进入 value | 位置与内容是否纠缠 | 典型实现成本 |
|------|------------------|------------------|-------------|
| 绝对相加 | **是**（ $x_i+p_i$ 一起投影成 $V$ ） | 纠缠（同一条向量既表语义又表位置） | 极低 |
| 相对偏置 | 否 | 不纠缠（只在 logits 上加标量/向量） | 低（T5）～中（Shaw） |
| 旋转 | 否（ $V$ 不旋转） | 不纠缠（只改 $q,k$ 的相位） | 极低 |

### 1.4 发展脉络

| 年份 | 工作 | 编码 | 关键贡献 |
|------|------|------|---------|
| 2017 | Transformer（Vaswani et al.） | Sinusoidal | 首次给出无循环、无卷积的序列模型；对比学习式编码，结论“效果几乎相同” |
| 2018 | BERT（Devlin et al.） | Learned Absolute | 可学习位置表 + `[CLS]/[SEP]`，成为 encoder 侧默认 |
| 2018 | Shaw et al. | Relative（K/V 向量） | 首次系统证明相对位置在翻译上更优（WMT14 En-De +1.3 BLEU） |
| 2019 | Transformer-XL（Dai et al.） | Relative（四项分解） | 相对位置 + 段级循环，突破固定长度上下文 |
| 2020 | T5（Raffel et al.） | Relative bias（分桶） | 位置只作为 logits 标量偏置；参数与长度解耦 |
| 2021 | RoFormer（Su et al.） | RoPE | 用旋转实现“绝对形式、相对效果”，零参数、兼容线性注意力 |
| 2021 | TUPE（Ke et al.） | 解耦绝对 | 指出绝对编码与语义纠缠的问题 |
| 2022 | ALiBi（Press et al.） | 线性偏置 | 无位置向量、零样本长度外推 |
| 2022 | GPT-NeoX | RoPE（rotate_half） | 把 RoPE 工程化进大规模自回归训练，形成 LLaMA 系约定 |
| 2023 | NoPE 分析（Haviv / Kazemnejad） | 无 | 因果 LM 可不加位置编码仍学到位置；长度泛化上 NoPE 常最优 |
| 2023 | PI / NTK-aware / YaRN | RoPE 重参数化 | 把 RoPE 的上下文窗口从 2k 推到 32k–128k+ |
| 2024 | LongRoPE / CoPE / MLA-RoPE | RoPE 变体 / 上下文位置 | 2M 上下文；逐维缩放；DeepSeek 解耦 RoPE |
| 2025–2026 | M-RoPE、iRoPE | 多维 RoPE / 混合 NoPE | 多模态（时间-高-宽）与长上下文混合层设计 |

一句话概括这条脉络：**“把位置加到输入上” → “把相对距离加到打分上” → “把位置写进内积的几何结构里” → “对几何结构做重参数化以换取长度”**。

### 1.5 关键对比文献的结论

- **Vaswani et al. 2017**：正弦与可学习位置编码在 WMT 任务上“几乎相同的结果”，选择正弦是为了理论上可外推。说明短序列上“具体形式”不是瓶颈，**有没有位置信息**才是。
- **Shaw et al. 2018**：把相对位移显式建模后，WMT14 En-De 提升约 1.3 BLEU；并指出相对表示可以共享到未见过的长距离（截断后复用）。
- **Dai et al. 2019**：绝对位置编码与“缓存上一段隐状态”天然冲突（缓存里的 token 不知道自己的绝对位置），这是必须相对化的直接工程动因。
- **Ke et al. 2021（TUPE）**：绝对位置与词向量直接相加导致位置/语义纠缠，解耦（分别投影后再相加）能涨点；同时提醒“正弦编码的相对性”只在**未过投影**的原始向量上成立。
- **Press et al. 2022（ALiBi）**：用线性衰减偏置 $-m_h(i-j)$ ，训练 1024 推理 2048 仍不掉点，且比正弦/绝对编码外推更好。
- **Haviv et al. 2022 / Kazemnejad et al. 2023**：decoder-only 因果 LM 即使不加任何位置编码，也能通过 causal mask 隐式学到位置；在长度泛化基准上 NoPE 优于 ALiBi 与绝对编码。这是对“必须显式编码位置”的重要反例。
- **Su et al. 2024（RoPE）**：旋转使得内积严格只依赖相对距离，并给出“远程衰减”上界；可无缝用于线性注意力。
- **Barbero et al. 2024**：解剖训练好的 Gemma-7B 后发现，模型主要用**最高频**的几维构造位置注意力模式，而**最低频**维更多承载语义——这对“RoPE 之所以有效是因为远程衰减”这一流行解释提出了质疑。
- **Sun et al. 2023（xPos）**：给旋转加上随距离的指数衰减，改善长度外推。

---

## 2. 正弦 / 余弦位置编码（Sinusoidal）

### 2.1 研发思路

RNN 靠时间步天然有序，CNN 靠局部窗口天然有序，而 self-attention 是全连接的。作者需要一种**不引入额外参数、又能表达相对位移**的信号：

1. 每个位置要有唯一编码，且数值有界（避免大幅值干扰 embedding）；
2. 希望模型能通过线性变换得到“偏移 $k$ 位”的表示 —— 于是选择三角函数：**平移到另一个位置 = 在固定平面上旋转一个固定角度**；
3. 不同维度用不同频率，形成从“很细”（周期 2π）到“很粗”（周期 ~2π·10000）的标尺，兼顾局部与全局。

### 2.2 计算公式

对位置 $pos$ 与维度下标 $i\in[0,d/2)$ ：

```math
\begin{aligned}
PE(pos,2i) &= \sin\left(pos\cdot \omega_i\right),\\
PE(pos,2i+1) &= \cos\left(pos\cdot \omega_i\right),\\
\omega_i &= 10000^{-2i/d} = \exp\left(-\frac{2i\ln 10000}{d}\right).
\end{aligned}
```

把相邻两维看成一个平面，记 $\theta_i=pos\cdot\omega_i$ ，则

```math
\begin{bmatrix}\sin(\theta_i+k\omega_i)\\ \cos(\theta_i+k\omega_i)\end{bmatrix}
=\underbrace{\begin{bmatrix}\cos k\omega_i & \sin k\omega_i\\ -\sin k\omega_i & \cos k\omega_i\end{bmatrix}}_{R_{k,i}}
\begin{bmatrix}\sin\theta_i\\ \cos\theta_i\end{bmatrix}.
```

因此 $PE(pos+k)=R_k PE(pos)$ ， $R_k$ 是与 $pos$ 无关的分块对角正交矩阵。（注意配对顺序是 $(\sin,\cos)$ ，与 RoPE 的 $(x_{2i},x_{2i+1})$ 相反，所以旋转矩阵的符号位置也不同。）

### 2.3 16 维数值示例（ $d=16$ ，base $=10000$ ）

频率与波长（ $d/2=8$ 个平面）：

| $i$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| $\omega_i$ | 1.0000 | 0.3162 | 0.1000 | 0.0316 | 0.0100 | 0.0032 | 0.0010 | 0.0003 |
| 波长 $2\pi/\omega_i$ | 6.28 | 19.87 | 62.83 | 198.69 | 628.32 | 1986.92 | 6283.19 | 19869.18 |

完整编码表（行 = 维度，列 = 位置）：

| dim | pos=0 | pos=1 | pos=2 | pos=3 |
|---|---|---|---|---|
| d0 | 0.0000 | 0.8415 | 0.9093 | 0.1411 |
| d1 | 1.0000 | 0.5403 | -0.4161 | -0.9900 |
| d2 | 0.0000 | 0.3110 | 0.5911 | 0.8126 |
| d3 | 1.0000 | 0.9504 | 0.8066 | 0.5828 |
| d4 | 0.0000 | 0.0998 | 0.1987 | 0.2955 |
| d5 | 1.0000 | 0.9950 | 0.9801 | 0.9553 |
| d6 | 0.0000 | 0.0316 | 0.0632 | 0.0947 |
| d7 | 1.0000 | 0.9995 | 0.9980 | 0.9955 |
| d8 | 0.0000 | 0.0100 | 0.0200 | 0.0300 |
| d9 | 1.0000 | 1.0000 | 0.9998 | 0.9996 |
| d10 | 0.0000 | 0.0032 | 0.0063 | 0.0095 |
| d11 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| d12 | 0.0000 | 0.0010 | 0.0020 | 0.0030 |
| d13 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| d14 | 0.0000 | 0.0003 | 0.0006 | 0.0009 |
| d15 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

手算两格： $pos=1,i=0$ 给 $\sin(1)=0.8415,\ \cos(1)=0.5403$ ； $pos=2,i=1$ 给 $\sin(0.6325)=0.5911,\ \cos(0.6325)=0.8066$ 。

**平移验证**： $R_3 PE(0)$ 与 $PE(3)$ 的最大误差为 $0$ （代码里是精确相等），即“位置加 3”表现为 8 个平面各转 $3\omega_i$ 。

**相对性（Toeplitz）**：

$$
PE(p)\cdot PE(q)=\sum_{i=0}^{d/2-1}\Big[\sin(p\omega_i)\sin(q\omega_i)+\cos(p\omega_i)\cos(q\omega_i)\Big]
=\sum_{i=0}^{d/2-1}\cos\big((p-q)\omega_i\big).
$$

$d=16$ 时 $\Delta=\lvert p-q\rvert=0,1,2,3,4$ 的内积依次为

| $\Delta$ | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| $PE(p)\cdot PE(q)$ | 8.0000 | 7.4852 | 6.3683 | 5.5431 | 5.5597 |

注意 $\Delta=4$ 比 $\Delta=3$ **略大**：最低频那一维的周期接近 2 万，在短距离上几乎不变化，加上有限项求和会产生振荡，所以“随距离单调衰减”是**趋势**而不是严格性质。

### 2.4 性质与评述

- **优点**：零参数；可解析地表达“偏移 $k$ ”；数值有界；实现只需一次广播；天然支持任意长位置（形式上有定义）。
- **缺点**：
  1. 位置 0 的编码是常量 $[0,1,0,1,\dots]$ ，与其他位置的信息量不对等；
  2. 位置信息被加到输入端，会随内容一起进入 $V$ ，位置与语义纠缠（TUPE 的批评）；
  3. 经过 $W_Q,W_K$ 投影后，**严格 Toeplitz 不再成立**（除非 $W_Q^\top W_K$ 与旋转矩阵交换），所以它是“绝对编码 + 相对可解释性”，不是真正的相对编码；
  4. 外推在实践上有限：超出训练长度后高频相位迅速振荡，模型没见过这些相位组合（需配合位置插值等技巧）。
- **现状**：原始 Transformer 的默认；今天主要用于教学、DETR 一类的 2D 正弦编码、以及需要“无参数 + 可解析”的场合。

### 2.5 代码

- [`../code/positionEmbedding/sinusoidal.py`](../code/positionEmbedding/sinusoidal.py)：`sinusoidal_freqs` / `sinusoidal_table` / `sinusoidal_shift_matrix` / `SinusoidalPositionalEncoding`
- 演示：`demo_16d.py` 第 1 节

```python
def sinusoidal_table(seq_len: int, d_model: int, base: float = 10000.0) -> np.ndarray:
    pos = np.arange(seq_len, dtype=np.float64)[:, None]
    angles = pos * sinusoidal_freqs(d_model, base)[None, :]
    pe = np.empty((seq_len, d_model))
    pe[:, 0::2] = np.sin(angles)   # 偶数维
    pe[:, 1::2] = np.cos(angles)   # 奇数维
    return pe
```

---

## 3. 可学习绝对位置编码（Learned Absolute）

### 3.1 研发思路

既然位置只有有限种（ $pos\in[0,L_{\max})$ ），不如让模型自己学：**把位置当成词表里的另一个 token**，为每个位置维护一个可训练向量，直接加到词向量上。BERT 的做法是

$$
h_i = E_{\text{tok}}(w_i) + P_i,\qquad P\in\mathbb{R}^{L_{\max}\times d}.
$$

动机很朴素：数据驱动的位置表示可能比人工设计的三角函数更贴合任务（例如“句首”“第二个词”有特殊作用）。

### 3.2 计算

- 参数： $P$ 形状 $(L_{\max}, d)$ ，随机初始化 $\mathcal{N}(0,0.02^2)$ （与 BERT 一致）；
- 前向：按位置索引取行，与 token embedding 相加；
- 反向：只有被用到的行有梯度，未出现的位置保持初始化值。

### 3.3 16 维数值示例（ $L_{\max}=4$ ，初始化后）

| dim | pos=0 | pos=1 | pos=2 | pos=3 |
|---|---|---|---|---|
| d0 | 0.0025 | -0.0109 | -0.0032 | 0.0360 |
| d1 | -0.0026 | -0.0063 | 0.0108 | 0.0263 |
| d2 | 0.0128 | 0.0082 | 0.0043 | 0.0071 |
| d3 | 0.0021 | 0.0209 | 0.0071 | -0.0242 |
| d4 | -0.0107 | -0.0026 | -0.0131 | -0.0001 |
| d5 | 0.0072 | 0.0273 | -0.0026 | 0.0131 |
| d6 | 0.0261 | -0.0133 | 0.0157 | -0.0258 |
| d7 | 0.0189 | 0.0070 | 0.0299 | 0.0079 |
| d8 | -0.0141 | 0.0181 | -0.0252 | 0.0086 |
| d9 | -0.0253 | 0.0019 | 0.0303 | 0.0139 |
| d10 | -0.0125 | -0.0149 | 0.0269 | -0.0237 |
| d11 | 0.0008 | -0.0184 | 0.0156 | -0.0132 |
| d12 | -0.0465 | -0.0092 | 0.0053 | -0.0087 |
| d13 | -0.0044 | 0.0044 | -0.0063 | -0.0234 |
| d14 | -0.0249 | -0.0202 | 0.0292 | 0.0348 |
| d15 | -0.0146 | -0.0042 | 0.0392 | -0.0099 |

此时查表得到的 4 个位置向量彼此独立、无结构（这正是问题所在：**它不带任何“相邻位置相似”的先验**，全靠数据学）。加位置后第 0 行向量的模长变化为 $0.0735$ ，相对于典型 embedding 量级（ $\sim1$ ）是温和的扰动。

长度 8 的输入会直接抛错：

```
length 8 > max_len 4: 绝对位置表没有更长的行，无法外推
```

### 3.4 性质与评述

- **优点**：实现成本近乎为零；表达自由（可学到“首 token”特殊、“位置 1 和 2 更相近”等）；在小模型、短文本上与正弦编码几乎无差。
- **缺点**：
  1. **完全不能外推**： $pos\ge L_{\max}$ 没有定义；
  2. 参数 $L_{\max}\cdot d$ （BERT-base： $512\times768\approx0.39$ M，占比小但非零）；
  3. 每个位置只有一条向量、**所有层共享**，深层需要自己去变换出“本层需要的位置信息”；
  4. 位置与内容相加，纠缠问题同上；
  5. 位置表是“离散 ID”，不含距离度量，模型无法从“位置 5”推出“位置 6”的任何信息。
- **现状**：BERT/GPT-2 时代的主流；如今在 LLM 里基本消失，但在 **ViT 类视觉骨干**（固定 patch 数）中仍是常见默认。

### 3.5 代码

- [`../code/positionEmbedding/learned_absolute.py`](../code/positionEmbedding/learned_absolute.py)：`LearnedAbsolutePositionalEncoding`（超出 `max_len` 时显式报错，避免静默越界）
- 演示：`demo_16d.py` 第 2 节

---

## 4. Shaw 相对位置表示

> Shaw, Uszkoreit, Vaswani. *Self-Attention with Relative Position Representations.* NAACL 2018.

### 4.1 研发思路

语言中真正重要的往往不是“第几个词”，而是“相隔几个词”：

- 绝对编码在**换一个位置**后，同一个短语的表示会完全改变，模型必须为每个绝对位置重新学一遍同样的模式；
- 相对编码则让“相邻”“隔一个”“隔两个”成为可复用的模式，天然支持更长的序列。

做法：把相对距离 $j-i$ 映射成一个**可学习向量**，注入到 key（以及 value）：

```math
e_{ij}=\frac{(x_iW_Q)(x_jW_K+a^K_{ij})^\top}{\sqrt{d_z}},\qquad
z_i=\sum_j \alpha_{ij}(x_jW_V+a^V_{ij}),
```

$$
a^K_{ij}=w^K_{\mathrm{clip}(j-i,-k,k)},\qquad a^V_{ij}=w^V_{\mathrm{clip}(j-i,-k,k)},
$$

其中 $w^K,w^V\in\mathbb{R}^{(2k+1)\times d_a}$ 为可学习表， $k$ 为截断距离（论文取较小的 $k$ ，实现里常见 2~16）。**截断**是关键设计：超长距离共享同一个向量，参数不随序列长度增长。

### 4.2 计算（含一个等价形式）

展开第一式：

$$
e_{ij}=\underbrace{\frac{q_i^\top k_j}{\sqrt{d_z}}}_{\text{内容项}}+\underbrace{\frac{q_i^\top a^K_{ij}}{\sqrt{d_z}}}_{\text{相对位置项}} .
$$

即：**原 logits 加一个“query 与相对向量”的内积**。这是理解后面 T5/ALiBi（只加标量）与 RoPE（改 q/k 本身）的桥梁。

作者在同一层内让**所有 head 共享**同一张相对表以省参数； $a^V$ 是否启用是消融项（只用 $a^K$ 也能涨点，两者都用更好）。

### 4.3 16 维数值示例（ $d=16$ ， $L=4$ ， $k=2$ ，单头）

为便于手算，令 $x_i=e_i$ （one-hot， $i=0..3$ ）、 $W_Q=W_K=W_V=I$ ，并令相对向量沿维度递减：

$$
u=[1,0.5,0.25,\dots,2^{-15}],\qquad a^K_{k}=\frac{k}{4}u,\qquad a^V_{k}=\frac{k}{2}u .
$$

查表下标与相对距离（ $L=4$ ， $k=2$ ）：

```
clip(j-i):           查表下标 clip(j-i)+k:
[ 0  1  2  2]        [2 3 4 4]
[-1  0  1  2]        [1 2 3 4]
[-2 -1  0  1]        [0 1 2 3]
[-2 -2 -1  0]        [0 0 1 2]
```

可以看到 $i=3,j=0$ 的距离 $-3$ 被截断成 $-2$ ，与 $i=3,j=1$ 共用同一个向量。

相对向量前四维（ $d_a=16$ ，这里只列 4 维）：

| dim | k=-2 | k=-1 | k=0 | k=+1 | k=+2 |
|---|---|---|---|---|---|
| d0 | -0.5000 | -0.2500 | 0.0000 | 0.2500 | 0.5000 |
| d1 | -0.2500 | -0.1250 | 0.0000 | 0.1250 | 0.2500 |
| d2 | -0.1250 | -0.0625 | 0.0000 | 0.0625 | 0.1250 |
| d3 | -0.0625 | -0.0312 | 0.0000 | 0.0312 | 0.0625 |

手算一格（ $i=3,j=0$ ）： $q_3=e_3$ ， $k=\mathrm{clip}(-3)=-2$ ，于是

$$
q_3^\top a^K_{-2}=a^K_{-2}[3]=-\tfrac{2}{4}\cdot 2^{-3}=-0.0625,\qquad
\text{修正项}=\frac{-0.0625}{\sqrt{16}}=-0.0156 .
$$

完整矩阵（内容项为 $I$ ）：

```
相对位置修正项 q_i·a^K / sqrt(d):        总 logits:
[ 0.0000  0.0625  0.1250  0.1250]        [ 1.0000  0.0625  0.1250  0.1250]
[-0.0312  0.0000  0.0312  0.0625]        [-0.0312  1.0000  0.0312  0.0625]
[-0.0312 -0.0156  0.0000  0.0156]        [-0.0312 -0.0156  1.0000  0.0156]
[-0.0156 -0.0156 -0.0078  0.0000]        [-0.0156 -0.0156 -0.0078  1.0000]

softmax(logits):
[0.4494 0.1760 0.1873 0.1873]
[0.1676 0.4700 0.1784 0.1840]
[0.1704 0.1731 0.4779 0.1786]
[0.1733 0.1733 0.1747 0.4786]
```

第 3 行的输出（前 8 维， $z_3=\sum_j\alpha_{3j}(v_j+a^V_{k})$ ）：

```
[-0.2607 -0.0437  0.0662  0.4244 -0.0271 -0.0136 -0.0068 -0.0034]
```

对比“无位置”时的均匀分布 $[0.25,0.25,0.25,0.25]$ ：这里第 0、1 列被截断成同一个偏置，所以 $[0.1733,0.1733]$ 完全相同——**截断的副作用是可见的**，也是后续 T5 用对数分桶、RoPE 用连续角度想避免的问题。

### 4.4 性质与评述

- **优点**：位置信息不进入 value 的“主干”（ $v_j$ 与 $a^V$ 可分离）；距离模式跨位置复用；参数 $2(2k+1)d_a$ 与长度无关。
- **缺点**：
  1. 每个 $(i,j)$ 都要额外投影，显存/计算从 $O(Ld)$ 变成 $O(L^2d)$ —— 在 FlashAttention 里很难“免费”实现；
  2. 截断使远处距离不可区分（ $\lvert j-i\rvert>k$ 全等），损失了远处顺序；
  3. 相对表按层共享、跨 head 共享，表达能力受限；
  4. 与 KV cache 结合时，需要为缓存中的每个 key 重新计算相对向量（不能像 RoPE 那样“存起来就不动”）。
- **现状**：思想被 T5 / Swin 继承（T5 把向量退化成标量、Swin 用 MLP 生成 bias），本身已很少直接使用。

### 4.5 代码

- [`../code/positionEmbedding/shaw_relative.py`](../code/positionEmbedding/shaw_relative.py)：`clipped_relative_index`（查表下标）+ `ShawRelativeSelfAttention`（多头、可选用 $a^V$ ）
- 演示：`demo_16d.py` 第 3 节

---

## 5. Transformer-XL 相对位置

> Dai et al. *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.* ACL 2019.

### 5.1 研发思路

Transformer-XL 要解决的是**上下文分段**：把长文档切成段，缓存上一段的隐状态供下一段使用。若沿用绝对位置编码，会立刻出问题：

- 缓存里 token 的绝对位置是“上一段的位置”，但下一段在计算时并不知道自己在全局中的偏移；
- 即使知道，同一段内容在不同绝对位置会得到不同表示，缓存无法复用。

因此必须让 **attention 只依赖相对距离**。作者没有直接学相对表（Shaw 的做法需要 $O(L^2)$ 的投影），而是把打分拆成四项，每一项都只依赖“内容”或“相对距离的正弦向量”。

### 5.2 计算公式

```math
\begin{aligned}
A_{ij}&= \underbrace{E_{x_i}^\top W_q^\top W_{k,E}E_{x_j}}_{\text{(a) content}\to\text{content}}
+\underbrace{E_{x_i}^\top W_q^\top W_{k,R}R_{i-j}}_{\text{(b) content}\to\text{position}}\\
&\quad+\underbrace{u^\top W_{k,E}E_{x_j}}_{\text{(c) global}\to\text{content}}
+\underbrace{v^\top W_{k,R}R_{i-j}}_{\text{(d) global}\to\text{position}},
\end{aligned}
```

- $R_{i-j}$ ：**固定的正弦向量**，用相对距离（可正可负）代入， $\sin(-\theta)=-\sin\theta,\cos(-\theta)=\cos\theta$ ；
- $u,v$ ：每个 head 两个可学习向量，分别表示“全局的查询位置偏好”和“全局的距离偏好”；
- 与原始 attention 相比： $U_j\to R_{i-j}$ ， $W_K$ 拆成 $W_{k,E}$ （内容）与 $W_{k,R}$ （位置）。

四项的语义分别是：内容匹配、查询内容找相对位置、整体位置偏好对内容、整体位置偏好对距离。这样位置信息**只通过相对距离进入**，缓存复用成立。

### 5.3 16 维数值示例（ $d=16$ ， $L=8$ ，单头，固定随机初始化）

为简化，投影取 $W_q=W_{k,E}=W_{k,R}=I$ ， $u=0.1\cdot\mathbf{1}$ ， $v=-0.05\cdot\mathbf{1}$ ，token 向量取固定随机种子（ $x_{4:8}=x_{0:4}$ ，用于后面的不变性检验）。

相对位置向量（ $R$ 是正弦编码，只列前 4 维）：

| $i-j$ | d0 | d1 | d2 | d3 |
|---|---|---|---|---|
| 0 | 0.0000 | 1.0000 | 0.0000 | 1.0000 |
| 1 | 0.8415 | 0.5403 | 0.3110 | 0.9504 |
| 2 | 0.9093 | -0.4161 | 0.5911 | 0.8066 |

第 $i=4$ 行对 $j=0..5$ 的四项分解：

| 项 | j=0 | j=1 | j=2 | j=3 | j=4 | j=5 |
|---|---|---|---|---|---|---|
| (a) content→content | 1.5758 | 0.2762 | 0.0281 | 0.3649 | 1.5758 | 0.2762 |
| (b) content→position | -0.0503 | -0.2827 | -0.3608 | -0.3500 | -0.3710 | -0.4809 |
| (c) global→content | -0.0668 | -0.6547 | -0.0781 | 0.1055 | -0.0668 | -0.6547 |
| (d) global→position | -0.2395 | -0.2078 | -0.2289 | -0.3093 | -0.4000 | -0.4392 |
| 合计 / $\sqrt{16}$ | 0.3048 | -0.2172 | -0.1599 | -0.0472 | 0.1845 | -0.3247 |

注意 (a)(c) 在第 0 列与第 4 列相同（因为 $x_4=x_0$ ），而 (b)(d) 不同——它们只由距离决定（第 4 列距离为 0，第 0 列距离为 $-4$ ）。

**段不变性检验**（同一内容、距离都是 1，绝对位置不同）：

```
绝对位置编码：score(5,4)=1.5306，score(1,0)=1.4700（差 0.0606）
Transformer-XL：score(5,4)=-0.096531，score(1,0)=-0.096531（完全相同）
```

这正是“缓存可复用”的数学依据。

### 5.4 性质与评述

- **优点**：严格相对（打分 = 内容 + 距离的函数）； $R$ 用正弦而非学习表，可外推到未见的距离；与段级循环/记忆机制天然兼容； $u,v$ 参数量很小。
- **缺点**：
  1. 实现复杂：要把 attention 拆成四项、分别投影（ $W_{k,R}$ 与 $W_{k,E}$ 不能合并成一个矩阵）；
  2. 仍有 $O(L^2)$ 的位置项计算，且难以利用 FlashAttention 的融合核；
  3. 正弦 $R$ 的频率是超参，长度外推同样不是无条件的；
  4. 只编码距离，丢失了绝对位置（对“第几个”类任务不友好）。
- **现状**：作为“相对位置 + 缓存复用”的范式被广泛继承（RoPE 是它思想的“更优雅版本”），模型本身已不再是主流。

### 5.5 代码

- [`../code/positionEmbedding/transformer_xl.py`](../code/positionEmbedding/transformer_xl.py)：`relative_sinusoid`（支持负偏移）、`xl_attention_logits`（numpy 四项分解）、`TransformerXLRelativeAttention`（含 `mem` 参数的 nn.Module）
- 演示：`demo_16d.py` 第 4 节

---

## 6. T5 相对位置偏置（T5 Bias）

> Raffel et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* JMLR 2020.

### 6.1 研发思路

T5 的出发点非常“工程”：

1. 位置信息**只对 attention 的打分有用**，没必要加进 value 去污染内容表示；
2. 距离的精度需求随距离衰减：相邻几个 token 需要精确区分（1 vs 2），而“相距 50 还是 51”几乎无所谓；
3. 参数应当与序列长度无关，才能外推。

于是：**完全不加位置向量**，只在 logits 上加一个“距离 → 桶 → 标量”的偏置，而且每个 (layer, head) 各有一张表。

$$
\text{logit}_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}+b_h\big(\text{bucket}(j-i)\big).
$$

### 6.2 计算：对数分桶

T5 默认 `num_buckets=32`、`max_distance=128`。双向情形把桶数对半分（各 16 个给左右两侧）：

```math
\mathrm{bucket}(d)=
\begin{cases}
\min(\lvert d\rvert, \mathrm{max\_exact}-1), & \lvert d\rvert < \mathrm{max\_exact}\\
\mathrm{max\_exact}+\left\lfloor \dfrac{\ln(\lvert d\rvert/\mathrm{max\_exact})}{\ln(\mathrm{max\_distance}/\mathrm{max\_exact})}\cdot(\mathrm{num\_buckets}-\mathrm{max\_exact})\right\rfloor, & \text{otherwise}
\end{cases}
```

其中 `max_exact = num_buckets // 2`（双向时 `num_buckets` 先折半为单侧桶数，正向距离的桶号再整体加 `num_buckets`）。直觉：**近距离一桶一格（精确），远距离按对数压缩（分辨率变粗）**，桶数固定 → 参数不随长度增长，超出 `max_distance` 的距离全部落进最后一个桶。

### 6.3 16 维数值示例（为了可读性缩到 `num_buckets=8, max_distance=16`，2 个 head）

此时 `num_buckets→4`（每侧），`max_exact=2`：

| rel $j-i$ | -8 | -7 | -6 | -5 | -4 | -3 | -2 | -1 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bucket | 3 | 3 | 3 | 2 | 2 | 2 | 2 | 1 | 0 | 5 | 6 | 6 | 6 | 6 | 7 | 7 | 7 |

手算 $rel=+6$ ： $2+\lfloor \ln(6/2)/\ln(16/2)\times 2\rfloor=2+\lfloor1.057\rfloor=3$ ，加上正向偏移 4 得 **7**，与表中一致。可见 $rel=2..5$ 共用桶 6， $rel\ge6$ 共用桶 7。

假设 head0 学到的 8 个桶偏置为

| bucket | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| $b_0$ | 0.30 | 0.10 | -0.05 | -0.20 | 0.25 | 0.15 | 0.05 | -0.10 |

则 $L=6$ 的偏置矩阵（每行是同一个“距离模板”的平移）：

```
[ 0.30  0.15  0.05  0.05  0.05  0.05]
[ 0.10  0.30  0.15  0.05  0.05  0.05]
[-0.05  0.10  0.30  0.15  0.05  0.05]
[-0.05 -0.05  0.10  0.30  0.15  0.05]
[-0.05 -0.05 -0.05  0.10  0.30  0.15]
[-0.05 -0.05 -0.05 -0.05  0.10  0.30]
```

加上内容项（ $q,k$ 为固定随机 16 维向量， $\sqrt{d_k}=4$ ）后 head0 的 logits 第一行：

```
[ 0.3099  0.2936  0.2057 -0.7460  1.8801 -0.1391]
```

注意它只是给内容相似度做**加性平移**：位置既不会改变 $v_j$ ，也不会改变 $q_i,k_j$ 的方向。

### 6.4 性质与评述

- **优点**：
  1. 参数极少： $N_\ell\cdot H\cdot B$ （T5-base：12 层 × 12 head × 32 桶 ≈ 4.6k），相比绝对编码的 $512\times768$ 少两个数量级；
  2. 与长度解耦，可外推（超出 `max_distance` 后用最后一个桶）；
  3. 位置不进入 value，内容表示更“干净”；
  4. 实现简单，只需在 logits 上加一个 $L\times L$ 的查表结果。
- **缺点**：
  1. 只有**距离**，没有绝对位置；对“第 5 个句子”“从开头数第 3 个”这类任务不友好（CoPE 正是针对这一点）；
  2. 桶的边界是超参，远近的“分辨率”是人为设定的；
  3. 需要显式构造 $L\times L$ 的偏置矩阵，长上下文下显存不友好（ $L{=}128$ k 时不可行，实际靠分块）；
  4. 与 KV cache 结合时要按 query 位置重算距离，不能像 RoPE 那样“一次旋转、永久缓存”。
- **现状**：encoder-decoder（T5/Flan-T5、mT5）与部分语音、生物序列模型仍在使用；Swin Transformer 的 relative position bias 是同一思路的 2D 版（用 MLP 代替查表）。

### 6.5 代码

- [`../code/positionEmbedding/t5_bias.py`](../code/positionEmbedding/t5_bias.py)：`t5_relative_position_bucket`（torch 实现，含双向/单向）、`T5RelativePositionBias`、`t5_bucket_np`
- 演示：`demo_16d.py` 第 5 节

---

## 7. 旋转位置编码（RoPE）

> Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* arXiv:2104.09864（Neurocomputing 2024）.

### 7.1 研发思路：从“加”到“转”

前几种方案各有痛点：

- 绝对编码：加在输入上 → 位置污染 value、与语义纠缠、不能严格相对；
- 相对偏置：要改 logits → 需要 $O(L^2)$ 的位置项，且缓存里的 key 每次都要重算。

RoPE 的想法是：**不要“加”位置，而是“转” q 和 k**，让位置信息以“相位”的形式藏在向量里。只要旋转角与位置成正比，两个向量的内积就只取决于它们的**角度差**，也就是相对距离：

$$
\langle R_m q,\ R_n k\rangle=\langle q,\ R_{n-m}k\rangle .
$$

这样同时拿到三个好处：**绝对位置的形式**（每个 token 用自己的 $m$ 旋转）、**相对位置的效果**（内积只看 $n-m$ ）、**零额外参数**（旋转矩阵由公式给定）。

### 7.2 计算公式

把 $d$ 维向量按两维一组切成 $d/2$ 个平面，第 $i$ 组的角频率

$$
\theta_i=10000^{-\frac{2i}{d}},\qquad i=0,1,\dots,\tfrac{d}{2}-1 .
$$

对位置 $m$ 的向量 $x$ ，逐平面旋转：

```math
\begin{aligned}
x'_{2i}   &= x_{2i}\cos(m\theta_i)-x_{2i+1}\sin(m\theta_i),\\
x'_{2i+1} &= x_{2i}\sin(m\theta_i)+x_{2i+1}\cos(m\theta_i).
\end{aligned}
```

矩阵形式 $q_m=R^d_{\Theta,m}q,\ k_n=R^d_{\Theta,n}k$ ，其中

```math
R^d_{\Theta,m}=\mathrm{blockdiag}\left(
\begin{bmatrix}\cos m\theta_0 & -\sin m\theta_0\\ \sin m\theta_0 & \cos m\theta_0\end{bmatrix}, \ldots,
\begin{bmatrix}\cos m\theta_{d/2-1} & -\sin m\theta_{d/2-1}\\ \sin m\theta_{d/2-1} & \cos m\theta_{d/2-1}\end{bmatrix}\right).
```

复数写法更简洁：令 $z_i=x_{2i}+\mathrm{i}x_{2i+1}$ ，则 $z_i'=z_i e^{\mathrm{i}m\theta_i}$ （乘一个单位复数 = 旋转）。

### 7.3 为什么内积只依赖相对位置

```math
\begin{aligned}
\langle q_m,k_n\rangle
&=\left(R_{\Theta,m}q\right)^\top\left(R_{\Theta,n}k\right)\\
&=q^\top R_{\Theta,m}^\top R_{\Theta,n} k\\
&=q^\top R_{\Theta,n-m} k.
\end{aligned}
```

关键在 $R_{\Theta,m}^\top R_{\Theta,n}=R_{\Theta,n-m}$ ：每个平面上的二维旋转可交换且角度相加。于是 $\langle q_m,k_n\rangle=f(q,k,n-m)$ ，**绝对位置 $m,n$ 不再单独出现**。

这一点与正弦编码的区别要讲清楚：

- 正弦编码的 $PE(p)\cdot PE(q)=\sum\cos((p-q)\omega_i)$ 也有 Toeplitz 结构，但它作用在**输入 embedding** 上，且经过 $W_Q,W_K$ 后结构被破坏；
- RoPE 直接把旋转施加在**投影后的 q、k** 上，相对性由内积恒等式保证，与 $W_Q,W_K$ 无关（投影在旋转之前，二者可交换： $R(Wx)=(RW)x$ ）。

### 7.4 16 维数值示例（ $d=16$ ）

频率与每对维度的旋转角度：

| 平面 | $\theta_i$ | 波长 $2\pi/\theta_i$ | $m{=}1$ | $m{=}2$ | $m{=}4$ |
|---|---|---|---|---|---|
| 0 | 1.0000 | 6.28 | 1.0000 | 2.0000 | 4.0000 |
| 1 | 0.3162 | 19.87 | 0.3162 | 0.6325 | 1.2649 |
| 2 | 0.1000 | 62.83 | 0.1000 | 0.2000 | 0.4000 |
| 3 | 0.0316 | 198.69 | 0.0316 | 0.0632 | 0.1265 |
| 4 | 0.0100 | 628.32 | 0.0100 | 0.0200 | 0.0400 |
| 5 | 0.0032 | 1986.92 | 0.0032 | 0.0063 | 0.0126 |
| 6 | 0.0010 | 6283.19 | 0.0010 | 0.0020 | 0.0040 |
| 7 | 0.0003 | 19869.18 | 0.0003 | 0.0006 | 0.0013 |

取最简输入 $q=k=[1,0,1,0,\dots]$ （每个平面都是单位向量 $(1,0)$ ）：

- $m=1$ 旋转后： $[\cos\theta_0,\sin\theta_0,\cos\theta_1,\sin\theta_1,\dots]$
  ```
  [0.5403 0.8415 | 0.9504 0.3110 | 0.9950 0.0998 | 0.9995 0.0316 |
   1.0000 0.0100 | 1.0000 0.0032 | 1.0000 0.0010 | 1.0000 0.0003]
  ```
- $n=3$ 旋转后： $[\cos3\theta_0,\sin3\theta_0,\dots]$
  ```
  [-0.9900 0.1411 | 0.5828 0.8126 | 0.9553 0.2955 | 0.9955 0.0947 |
    0.9996 0.0300 | 1.0000 0.0095 | 1.0000 0.0030 | 1.0000 0.0009]
  ```

内积：

$$
\langle q_1',k_3'\rangle=\sum_{i=0}^{7}\cos\big((3-1)\theta_i\big)=6.3683,
$$

与直接代入公式 $\sum_i\cos(2\theta_i)$ 完全一致（代码验证误差 $<10^{-10}$ ）。

**相对性暴力验证**：随机 16 维 $q,k$ ，对所有 $m,n\in[0,6)$ 同时平移 5 位，分数最大偏差 $1.3\times10^{-15}$ 。

**长程衰减**（取 $q=k$ 为单位向量时，分数 $=\sum_i\cos(\Delta\theta_i)$ ）：

| $\Delta$ | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|---|---|---|---|
| score | 7.4852 | 6.3683 | 5.5597 | 4.6972 | 4.2140 | 3.5413 | 4.9075 | 1.9254 | 3.1794 | 1.0349 |

趋势上随距离衰减，但**不单调**（ $\Delta=64$ 反弹到 4.91）：最低频那一维周期接近 2 万，在 $\Delta\le512$ 内几乎不转，仍然贡献 $\approx1$ ；振荡来自几个中频维度的相位差。这也呼应 Barbero et al. 的观察——远程衰减更像“副产品”，而不是 RoPE 起作用的唯一原因。

### 7.5 频率分工：不同维度管不同的事

$d=16$ 时有 8 个平面，波长从 $6.28$ 到 $19869$ ：

- **高频维**（ $\lambda\approx6\sim60$ ）：转得快，相邻位置就有明显相位差 → 擅长表达**局部顺序**（“紧邻的前一个词”）；
- **低频维**（ $\lambda\gtrsim600$ ）：转得慢，长距离上才积累出可区分的相位 → 擅长表达**全局位置**；
- 波长超过训练长度的维，在训练中几乎“转不满一圈”，模型主要把它们当作近似常数使用（这也是长上下文外推失效的根源之一）。

> 以上是“结构上能表达什么”。训练后的模型实际怎么分配这些维度是另一回事：Barbero et al. 2024 在 Gemma-7B 上观察到，**最高频**维被用来构造位置注意力模式，**最低频**维反而更多承载语义（见 §1.5）。

### 7.6 工程细节

| 细节 | 说明 |
|------|------|
| **两种配对约定** | 原论文用 $(x_{2i},x_{2i+1})$ （interleaved）；GPT-NeoX/LLaMA 用 $(x_i,x_{i+d/2})$ （`rotate_half`）。二者只差一个固定的**维度置换**（本笔记代码验证：置换后误差 $0$ ），表达能力相同 |
| **只转 q、k** | value 不旋转（位置不应改变“取什么内容”）；对 GQA/MQA，只需对每个 KV head 旋转一次 |
| **部分维度旋转** | DeepSeek-V2/V3 的 MLA 只对 64 维做 RoPE（解耦 RoPE），其余维度承载内容压缩信息 |
| **精度** | 长上下文时角度可达 $10^5$ ， $\cos/\sin$ 需用 float32 缓存；不要用 fp16 直接算角度 |
| **与 KV cache 的关系** | key 在**写入缓存前**就旋转好，之后永不修改；新 query 用自己的 $m$ 旋转即可 → 这是 RoPE 在工程上胜出的关键 |
| **与线性注意力** | 因为 $\langle R_mq,R_nk\rangle=q^\top R_{n-m}k$ ， $R_{n-m}$ 可分解为逐 token 的因子，可融入核函数 |

### 7.7 长度外推：对 RoPE 做“重参数化”

RoPE 本身可算任意 $m$ ，但训练长度之外的角度分布是“没见过的”。主流做法不是换编码，而是改**角度到位置的映射**：

| 方法 | 做法 | 直觉 | 代价 |
|------|------|------|------|
| **PI**（Position Interpolation, 2023） | $p\to p/s$ | 把 $sL$ 长度的位置“压缩”进原长度 $L$ 的角度范围，等价于把波长拉长 $s$ 倍 | 高频信息被压缩，需少量微调 |
| **NTK-aware**（2023） | 改 base： $\text{base}'=\text{base}\cdot s^{\frac{d}{d-2}}$ | 低频缩放多、高频几乎不动，避免 PI 的“糊” | 无需训练，但分布仍非完美对齐 |
| **YaRN**（2024） | 逐维 ramp：高频不缩、低频大缩，另加 attention 温度补偿 | 让每个维度按自己的“安全缩放范围”缩放 | 实现复杂，通常需少量微调 |
| **LongRoPE**（2024） | 逐维缩放因子 + 渐进式扩展（128k→2M）+ 演化搜索 | 用搜索代替手工公式 | 训练/调参成本高 |

本例数值：`d=16, scale=4` 时 NTK-aware base $=10000\cdot4^{16/14}=48760.5$ ；PI（ $s=2$ ）下位置 8 的旋转角与原本位置 4 完全相同（误差 $0$ ）。

注意这些方法**都在改变 $\theta_i$ 或位置索引**，属于同一族“RoPE 变体”，本质是把高频/低频维度的“分辨率”重新分配给长度。

### 7.8 代码

- [`../code/positionEmbedding/rope.py`](../code/positionEmbedding/rope.py)：
  - `rope_freqs` / `rope_cache`（支持 `position_scale` 做 PI）
  - `apply_rope`（numpy，interleaved 与 rotate_half 两种）
  - `ntk_aware_base`
  - `RotaryEmbedding` + `apply_rotary_pos_emb` + `rotate_half`（LLaMA 风格，可直接用于模型）
- 演示：`demo_16d.py` 第 6 节

```python
class RotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000.0, max_seq_len=4096):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, seq_len, device=None, pos_offset=0):
        t = torch.arange(seq_len, device=device, dtype=torch.float32) + pos_offset
        freqs = torch.outer(t, self.inv_freq.to(device))
        emb = torch.cat([freqs, freqs], dim=-1)   # rotate_half 需要复制一份
        return emb.cos(), emb.sin()
```

---

## 8. 补充：ALiBi、NoPE、CoPE 与多维 RoPE

这几种不在题目要求的六种之内，但理解 2026 年的现状必须知道。

### 8.1 ALiBi（Attention with Linear Biases, 2022）

不给任何位置向量，只在 logits 上加线性惩罚：

```math
\mathrm{logit}_{ij}=\frac{q_i^\top k_j}{\sqrt{d_k}}-m_h(i-j),\qquad j\le i,
```

第 $h$ 个 head 的斜率取几何序列 $m_h=2^{-8h/H}$ （ $H=8$ 时为 $1/2,1/4,\dots,1/256$ ）。不同 head 的衰减速度不同，相当于让每个 head 关注不同尺度。优点是**零参数、零位置向量、外推简单**（训练 1k 推理 2k 不掉点）；缺点是只有“距离惩罚”，没有位置本身的可用表示，对需要精确位置的任务偏弱。BLOOM、MPT 等模型用过。

### 8.2 NoPE（No Positional Encoding, 2022–2023）

完全不加位置编码。因果 mask 让第 $i$ 个位置只能看到前 $i$ 个 token，**顺序信息通过“可见集合的大小”隐式泄漏**。Haviv et al. 2022 与 Kazemnejad et al. 2023 发现：

- decoder-only 因果 LM 在无位置编码时仍能学到位置（训练分布内性能接近）；
- 在长度泛化基准上，NoPE 优于 ALiBi 与绝对编码。

这提醒我们：**位置信息不是只能靠位置编码提供**，网络结构本身（mask、卷积、递归）也能携带顺序。

### 8.3 CoPE（Contextual Position Encoding, 2024）

位置不再按“token 个数”计，而是按“**重要的东西**”计：用一个门控判断当前 token 是否“算数”（例如是否为句子边界、是否为数字），位置 $p_{ij}=\sum_{k\le i} g_{ik}$ 由门控累加得到。于是模型可以学“看第 3 个句子”“倒数第 2 个数字”。代价是实现复杂、需要额外门控参数，目前主要出现在研究与特定任务中。

### 8.4 多维 RoPE（M-RoPE / 3D RoPE）

把 $d$ 维再切成几段，分别用时间/高度/宽度三个位置索引旋转（Qwen2-VL 的 M-RoPE）。文本退化为三个索引相同，图像/视频则获得二维/三维空间结构。这是 RoPE “旋转可加、可分解”特性的直接延伸，也是 2024–2026 多模态模型的常见做法。

### 8.5 iRoPE（Llama 4, 2025）

Llama 4 采用**交错注意力层**：大多数层不加位置编码（NoPE 风格，负责长程语义聚合），少数层使用 RoPE 并在推理时对 attention 温度做缩放（负责精确的局部顺序）。本质是把“要不要位置”变成一个**按层分配的架构选择**，用混合换取长上下文的稳定性。

---

## 9. 总结

### 9.1 横向对比

| 方案 | 类型 | 注入点 | 参数量 | 严格相对 | 长度外推 | KV cache 友好 | FlashAttention 友好 | 代表模型 |
|------|------|--------|--------|----------|----------|---------------|---------------------|----------|
| Sinusoidal | 绝对 | embedding `+` | 0 | 否（仅原始内积） | 中 | 是 | 是 | 原始 Transformer、DETR |
| Learned Abs | 绝对 | embedding `+` | $L_{\max}d$ | 否 | **无** | 是 | 是 | BERT、GPT-2、ViT |
| Shaw | 相对 | K、V `+` | $2(2k{+}1)d_a$ | 是 | 较好 | 一般 | 差（ $O(L^2)$ 投影） | 早期 NMT |
| Transformer-XL | 相对 | logits（四项） | 小 | 是 | 好 | 好 | 差 | XLNet、Transformer-XL |
| T5 Bias | 相对 | logits `+` 标量 | $N_\ell HB$ | 是 | 好 | 一般 | 一般 | T5、mT5、Swin |
| ALiBi | 相对 | logits `+` 线性 | 0 | 是 | **很好** | 好 | 好 | BLOOM、MPT |
| RoPE | 旋转 | q、k | 0 | **是** | 好（需配 PI/YaRN） | **最好** | **好** | LLaMA 系、Qwen、DeepSeek、Mistral、Gemma |
| NoPE | 无 | — | 0 | — | 很好（因果 LM） | 最好 | 最好 | 研究基线、Llama 4 部分层 |
| CoPE | 上下文 | logits | 中 | 是（上下文位置） | 好 | 一般 | 一般 | 研究 |

### 9.2 各方案优劣评述

- **Sinusoidal**：教科书级优雅，零参数、可解析、可平移。但“绝对形式”导致位置进 value、与语义纠缠，且严格相对性经投影后丢失。适合教学、需要固定 2D 先验的检测/分割模型。
- **Learned Absolute**：最省事、表达最自由，但**不可外推**是硬伤；位置表是离散 ID，没有距离度量。适合序列长度固定且不追求泛化的场景（ViT、分类）。
- **Shaw**：第一个把“相对距离”做成可学向量的方案，证明了相对性的价值；但 $O(L^2)$ 的位置投影在现代 GPU 上不划算，被“更便宜的相对偏置”取代。
- **Transformer-XL**：工程动机最清晰（缓存复用），四项分解把“内容”和“位置”彻底分离，思想影响深远；缺点是实现繁琐、难以融合进高效 attention 核。
- **T5 Bias**：性价比最高的相对方案之一，参数极少、天然可外推；但只有距离没有绝对位置，且 $L\times L$ 偏置在超长上下文下不可行。
- **RoPE**：目前最平衡的方案——零参数、严格相对、兼容 KV cache 与线性注意力、天然支持多维扩展。缺点是“远程衰减”并非严格单调、长上下文需要重参数化（PI/NTK/YaRN/LongRoPE）并伴随分布漂移；此外它对“绝对位置计数”类任务不如显式位置编码直观。
- **ALiBi / NoPE**：极简主义的代表，外推性好，但表达位置的能力弱于 RoPE（尤其在需要精确局部顺序时），因此更多作为“长上下文/混合架构”的组件而非唯一方案。

### 9.3 2026 年的实际选择

**结论：RoPE 及其变体是绝对主流。**

- 主流开源 LLM（LLaMA 2/3/4、Qwen2/2.5/3、DeepSeek-V2/V3、Mistral/Mixtral、Gemma 等）都用 RoPE；差别主要在
  1. `base`（如 LLaMA-2 用 $10^4$ ，LLaMA-3 提到 $5\times10^5$ ，Qwen2 用 $10^6$ ）；
  2. 外推策略（YaRN / LongRoPE / NTK-aware / 动态 NTK）；
  3. 是否部分维度旋转（DeepSeek MLA 的解耦 RoPE）；
  4. 多模态下的多维 RoPE（Qwen2-VL 的 M-RoPE）。
- **T5 bias** 仍存在于 encoder-decoder（T5/Flan-T5）与视觉（Swin 的 relative position bias）；
- **ALiBi** 主要作为历史方案与长文本检索类模型的备选；
- **学习式绝对编码**基本只剩视觉骨干（ViT 类）与小型模型；
- **NoPE / iRoPE** 成为长上下文与混合架构的新方向（Llama 4），但尚未取代 RoPE 的主体地位；
- 新模型若从零开始训练，默认选择几乎一定是 **RoPE + 长度外推配置**；若序列长度固定（如固定分辨率视觉任务），学习式绝对编码或 2D 正弦仍完全够用。

### 9.4 视觉模型里的位置编码（结合本仓库）

本仓库的分割/检测笔记里也能看到这条脉络：

- **ViT**：固定 patch 数 → 1D 可学习绝对位置编码（最简单）；
- **DETR**：2D 正弦编码（ $x,y$ 两个方向各一半维度），因为输入尺寸可变；
- **Swin**：窗口内相对位置偏置（T5 bias 的 2D 连续版，用 MLP 生成每个 head 的 bias）；
- **SegFormer**：干脆**不用位置编码**，而在 FFN 里插入 3×3 深度可分离卷积（Mix-FFN），用卷积的局部性提供隐式位置信息，论文明确指出这对语义分割足够；
- **近两年 ViT 变体**：2D RoPE（把 $d$ 维分成两组分别按 $x,y$ 旋转）开始流行，尤其在需要多分辨率/长宽比外推的场景。

---

## 10. 参考文献

1. Vaswani, A., et al. *Attention Is All You Need.* NeurIPS 2017. [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)
2. Devlin, J., et al. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* NAACL 2019. [arXiv:1810.04805](https://arxiv.org/abs/1810.04805)
3. Shaw, P., Uszkoreit, J., Vaswani, A. *Self-Attention with Relative Position Representations.* NAACL 2018. [arXiv:1803.02155](https://arxiv.org/abs/1803.02155)
4. Dai, Z., et al. *Transformer-XL: Attentive Language Models Beyond a Fixed-Length Context.* ACL 2019. [arXiv:1901.02860](https://arxiv.org/abs/1901.02860)
5. Raffel, C., et al. *Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer.* JMLR 2020. [arXiv:1910.10683](https://arxiv.org/abs/1910.10683)
6. Su, J., et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.* Neurocomputing 2024. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
7. Press, O., Smith, N. A., Lewis, M. *Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation.* ICLR 2022. [arXiv:2108.12409](https://arxiv.org/abs/2108.12409)
8. Ke, G., He, D., Liu, T.-Y. *Rethinking Positional Encoding in Language Pre-training.* ICLR 2021. [arXiv:2006.15595](https://arxiv.org/abs/2006.15595)
9. Haviv, A., et al. *Transformer Language Models without Positional Encodings Still Learn Positional Information.* 2022. [arXiv:2203.16634](https://arxiv.org/abs/2203.16634)
10. Kazemnejad, A., et al. *The Impact of Positional Encoding on Length Generalization in Transformers.* NeurIPS 2023. [arXiv:2305.19466](https://arxiv.org/abs/2305.19466)
11. Chen, S., et al. *Extending Context Window of Large Language Models via Positional Interpolation.* 2023. [arXiv:2306.15595](https://arxiv.org/abs/2306.15595)
12. bloc97. *NTK-Aware Scaled RoPE allows LLaMA models to have extended context length without any fine-tuning.* 2023.（社区方案，无 arXiv）
13. Peng, B., et al. *YaRN: Efficient Context Window Extension of Large Language Models.* ICLR 2024. [arXiv:2309.00071](https://arxiv.org/abs/2309.00071)
14. Ding, Y., et al. *LongRoPE: Extending LLM Context Window Beyond 2 Million Tokens.* ICML 2024. [arXiv:2402.13753](https://arxiv.org/abs/2402.13753)
15. Sun, Y., et al. *A Length-Extrapolatable Transformer.* ACL 2023. [arXiv:2212.10554](https://arxiv.org/abs/2212.10554)
16. Golovneva, O., et al. *Contextual Position Encoding: Learning to Count What's Important.* 2024. [arXiv:2405.18719](https://arxiv.org/abs/2405.18719)
17. Barbero, F., et al. *Round and Round We Go! What makes Rotary Positional Encodings useful?* 2024. [arXiv:2410.06205](https://arxiv.org/abs/2410.06205)
18. Black, S., et al. *GPT-NeoX-20B: An Open-Source Autoregressive Language Model.* 2022. [arXiv:2204.06745](https://arxiv.org/abs/2204.06745)
19. Touvron, H., et al. *LLaMA: Open and Efficient Foundation Language Models.* 2023. [arXiv:2302.13971](https://arxiv.org/abs/2302.13971)
20. DeepSeek-AI. *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model.* 2024. [arXiv:2405.04434](https://arxiv.org/abs/2405.04434)
21. DeepSeek-AI. *DeepSeek-V3 Technical Report.* 2024. [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
22. Wang, P., et al. *Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution.* 2024. [arXiv:2409.12191](https://arxiv.org/abs/2409.12191)
23. Meta AI. *The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation.* 2025.（iRoPE 见模型卡/技术博客）
24. Dosovitskiy, A., et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR 2021. [arXiv:2010.11929](https://arxiv.org/abs/2010.11929)
25. Liu, Z., et al. *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows.* ICCV 2021. [arXiv:2103.14030](https://arxiv.org/abs/2103.14030)
26. Xie, E., et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS 2021. [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
27. Carion, N., et al. *End-to-End Object Detection with Transformers.* ECCV 2020. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872)

---

## 附：代码索引

| 文件 | 内容 |
|------|------|
| [`../code/positionEmbedding/sinusoidal.py`](../code/positionEmbedding/sinusoidal.py) | 正弦编码表、平移矩阵、`SinusoidalPositionalEncoding` |
| [`../code/positionEmbedding/learned_absolute.py`](../code/positionEmbedding/learned_absolute.py) | 可学习绝对位置表 |
| [`../code/positionEmbedding/shaw_relative.py`](../code/positionEmbedding/shaw_relative.py) | Shaw 相对注意力（K/V 双注入） |
| [`../code/positionEmbedding/transformer_xl.py`](../code/positionEmbedding/transformer_xl.py) | 四项分解、负偏移正弦、带 `mem` 的注意力 |
| [`../code/positionEmbedding/t5_bias.py`](../code/positionEmbedding/t5_bias.py) | 对数分桶与每 head 偏置 |
| [`../code/positionEmbedding/rope.py`](../code/positionEmbedding/rope.py) | RoPE 缓存、两种配对约定、NTK/PI 辅助、LLaMA 风格模块 |
| [`../code/positionEmbedding/demo_16d.py`](../code/positionEmbedding/demo_16d.py) | 本文所有数值示例 + 断言自检 |

运行方式：

```bash
cd code
python positionEmbedding/demo_16d.py
```

脚本末尾会打印“全部自检通过”，其中包含：置换等变性、正弦平移恒等式、Toeplitz 性、Shaw 截断、Transformer-XL 段不变性、RoPE 相对性与两种配对约定的等价性、PI 位置对齐。
