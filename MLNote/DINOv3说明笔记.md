# DINOv3 说明笔记

> 个人学习笔记：梳理 DINO 系列（DINO → DINOv2 → DINOv3）的背景，结合本地 `assets/Dinov3` 资料与官方仓库 `facebookresearch/dinov3` 说明 **DINOv3 预训练后可推理的模型架构**、**无监督训练框架（尤其 Gram anchoring）**、**下游任务支撑**，并给出选型与使用建议。
>
> 主要依据：
> - 论文 [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)
> - 官方仓库 [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)（`dinov3/models/vision_transformer.py`、`dinov3/layers/*`、`dinov3/hub/*`、`dinov3/configs/train/*`、`MODEL_CARD.md`）

---

## 1. 背景简介

### 1.1 一句话定位

DINOv3 是 Meta AI（FAIR）2025 年 8 月发布的**自监督视觉基础模型家族**：一个冻结（frozen）的骨干网络，不微调、只接线性层或极轻量的适配头，就能在分类、分割、深度、检索、3D 对应、目标发现、视频跟踪等任务上达到或超过专门训练的 SOTA。旗舰模型为 **ViT-7B/16**，并蒸馏出 S/B/L/H+ 与 ConvNeXt 系列，另有面向遥感卫星影像的 SAT-493M 版本。

### 1.2 DINO 系列演进

| 代际 | 时间 | 代表作 | 骨干/规模 | 数据 | 核心变化 | 关键结论 |
|------|------|--------|-----------|------|----------|----------|
| **DINO** | 2021 | Caron et al., *Emerging Properties in Self-Supervised Vision Transformers*（[arXiv:2104.14294](https://arxiv.org/abs/2104.14294)） | ViT-S/16（21M）、ResNet-50 | ImageNet-1k（无标签） | **自蒸馏 + 多裁剪 + 动量教师 + centering/sharpening** | 自监督 ViT 的注意力图能"自带"语义分割；k-NN 分类就很强 |
| **DINOv2** | 2023/2024 | Oquab et al.（[arXiv:2304.07193](https://arxiv.org/abs/2304.07193)） | ViT-S/B/L/**g**（1.1B，patch 14） | 12 亿候选 → **LVD-142M** 自动策展 | 数据流水线 + **iBOT 掩码损失** + **KoLeo 正则** + **Sinkhorn-Knopp**；"all-purpose features" | 冻结特征首次追平弱监督（CLIP）类模型 |
| ↳ 补充 | 2024 | Darcet et al., *Vision Transformers Need Registers*（[arXiv:2309.16588](https://arxiv.org/abs/2309.16588)） | 同上 | — | 输入序列加 **4 个 register token** | 消除高范数离群 patch，dense 特征显著变干净 |
| **DINOv3** | 2025 | Siméoni, Vo, Seitzer et al.（[arXiv:2508.10104](https://arxiv.org/abs/2508.10104)） | ViT-S/S+/B/L/H+/**7B**（6.7B，patch 16）；ConvNeXt T/S/B/L | **LVD-1689M**（16.89 亿，取自 170 亿池）+ 公开数据集；**SAT-493M**（4.93 亿遥感） | **Gram anchoring** + **axial RoPE** + 常数调度 + 分辨率适配 + 多学生蒸馏 | 7B 冻结特征在 dense 任务上大幅超越 DINOv2；且小模型继承其能力 |

```text
DINO (2021)  自蒸馏/无标签：证明 SSL ViT 的注意力=语义分割
  └─ DINOv2 (2023)  数据策展 + iBOT + KoLeo + SK 中心化 → 通用冻结特征
       ├─ + Registers (2024)  4 个寄存器 token，修 dense 伪影
       └─ DINOv3 (2025)  RoPE + 7B 规模 + Gram anchoring → dense 特征不退化
             ├─ 蒸馏家族：ViT-S/S+/B/L/H+、ConvNeXt T/S/B/L
             ├─ 领域版：SAT-493M 卫星（ViT-L、ViT-7B）→ CHMv2 树高图
             └─ 文本对齐：dino.txt（开放词表分割/零样本）
```

### 1.3 "DINO" 缩写的含义

**DINO = self-<u>di</u>stillation with <u>no</u> labels**（"无标签自蒸馏"），由 DINO v1 论文命名。拆开看：

| 词 | 含义 | 在实现中的体现 |
|----|------|----------------|
| **di**stillation（自蒸馏） | 同一网络的两个副本：**学生**（有梯度）和**教师**（学生权重的 EMA，无梯度）；学生去拟合教师给出的"软标签"分布 | `student` / `teacher`（`model_ema`），教师由 `update_ema` 逐参数滑动平均得到 |
| **no** labels（无标签） | 监督信号完全来自数据增强后的**不同视图之间的一致性**，不用任何人工标注 | 多裁剪（multi-crop）+ 交叉熵 + 中心化/锐化 |
| 合起来 | 用"自己教自己"的方式，在纯图像上学习可迁移表征 | 损失 `L_DINO`（图像级）+ 后续版本增加的 `L_iBOT`（patch 级） |

> 要点：DINO 的"标签"是**教师网络对同一图像另一视图的输出分布**，属于 *self-distillation*；它不是对比学习（不用负样本），也不需要 memory bank，靠 **centering + sharpening** 避免"所有样本输出同一向量"的坍缩。

DINOv3 沿用该缩写与整体范式，但把其中的若干"零件"替换/增强了（见 §3）。

### 1.4 DINOv3 要解决的三个规模化难题

论文明确指出，把 DINOv2 直接放大到 7B / 更长训练会遇到三件事：

1. **数据怎么选**：无标注池子里既有冗余也有长尾，naive 扩数据不等于涨点 → 需要策展（curation）与配比（见 §3.2）。
2. **训练长度不可预知**：DINOv2 用 cosine 学习率/权重衰减/教师动量调度，隐含"必须事先知道总步数"；在超大语料上无法确定 → DINOv3 改为**常数调度**（只保留 warmup），可以"想训多久训多久"。
3. **dense 特征随训练退化**（核心发现）：模型越大、训练越久，**patch 特征与 CLS 的余弦相似度逐渐升高、局部性变差**，语义分割/深度这类任务在 ~200k 迭代后开始掉点，甚至低于早期 checkpoint。→ 提出 **Gram anchoring**（见 §3.6）。

### 1.5 效果速览（冻结骨干，不微调）

旗舰 ViT-7B/16 的代表性结果：

| 任务 | 设定 | DINOv3 ViT-7B/16 | 对照（DINOv2 ViT-g/14 或前 SOTA） |
|------|------|------------------|-----------------------------------|
| ImageNet-1k 线性分类 | 冻结 + linear（1024 token 设定） | 88.4% | 87.3%（DINOv2 g/14） |
| ObjectNet（OOD 难题） | 冻结 + linear | 79.0% | 66.4%（DINOv2 g/14） |
| 实例检索 Oxford-H / Paris-H | 非参数检索（CLS 余弦，224） | 60.7 / 87.1 mAP | 58.2 / 84.6（DINOv2 g/14） |
| ADE20k 语义分割 | 冻结 + **线性层** | **55.9 mIoU** | 49.5（DINOv2） |
| ADE20k 语义分割 | 冻结 + Mask2Former/ViT-Adapter 解码器 | **63.0 mIoU**（SOTA，追平 ONE-PEACE） | 62.0–62.5 |
| Cityscapes 分割 | 冻结 + linear | 81.1 mIoU | 75.6（DINOv2） |
| NYUv2 单目深度 | 冻结 + linear（RMSE↓） | **0.309** | 0.372（DINOv2） |
| COCO 目标检测 | **冻结骨干** + Plain-DETR 头 | **66.1 mAP** | 65.3–65.6（EVA-02/InternImage/PEspatial） |
| DAVIS 视频分割跟踪 | 非参数标签传播（J&F） | 83.3（L 分辨率） | 76.6（DINOv2） |
| 3D 对应（NAVI / SPair） | 冻结特征匹配 | 64.4 / 58.7 recall | 60.1 / 56.1（DINOv2） |
| 无监督目标发现（VOC07） | TokenCut | 66.1 CorLoc | 55.6（DINOv2） |

> 解读：**全局任务基本追平弱监督模型（SigLIP 2 / PE），dense 任务则明显领先**——这正是 Gram anchoring 的目标（见论文 Fig. 2/Fig. 5/Fig. 6）。

### 1.6 模型家族与获取方式

| 模型 | 参数量 | 预训练数据 | 说明 |
|------|--------|------------|------|
| ViT-S/16 | 21M | LVD-1689M | 蒸馏自 7B |
| ViT-S+/16 | 29M | LVD-1689M | 加宽 FFN（SwiGLU） |
| ViT-B/16 | 86M | LVD-1689M | 蒸馏自 7B |
| ViT-L/16 | 300M | LVD-1689M | 蒸馏自 7B；**性价比最高**，多项指标接近 7B |
| ViT-H+/16 | 840M | LVD-1689M | 蒸馏自 7B |
| **ViT-7B/16** | 6716M | LVD-1689M | 从零训练的"教师" |
| ConvNeXt T/S/B/L | 29/50/89/198M | LVD-1689M | 卷积版蒸馏（保留层次结构，工程友好） |
| ViT-L/16、ViT-7B/16 | 300M / 6716M | **SAT-493M** | 卫星影像版（RGB） |

- **权重是 gated 的**：需在 [Meta DINOv3 下载页](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/) 申请，通过后邮件给出全部 URL（骨干 + 各适配头），可下载到本地或直接传给 `torch.hub.load(..., weights=<URL>)`。
- **许可**：自定义 [DINOv3 License](https://ai.meta.com/resources/models-and-libraries/dinov3-license/)（不是 Apache/MIT），商用前务必阅读条款。
- **Hugging Face**：Transformers ≥ 4.56.0 可用 `AutoModel` / `pipeline` 加载同批权重。
- **训练/评估脚本只支持 Linux**：README 原话是 *"the code has only been tested with the specified versions and also expects a Linux environment"*；代码层面也不是"建议"而是硬约束——`distributed.enable()` 写死 `dist.init_process_group(backend="nccl")`，`train.py` 用 `device="cuda"` + FSDP2（`torch.device("meta")` 建模型后 `_apply(..., device="cuda")`），fp8 走 `torch._scaled_mm`（CUTLASS/cuBLAS），启动器 `dinov3/run/submit.py` + `dinov3/utils/cluster.py` 是 SLURM/submitit 专用。官方 PyTorch 的 Windows 构建**不带 NCCL**，因此 Windows 原生无法启动训练；要训练请用 Linux 机器或 WSL2（需 CUDA + PyTorch ≥ 2.7.1 + Python ≥ 3.11）。
- **推理不受此限**：主干只用 Conv2d / SDPA / LayerNorm / SwiGLU 等标准算子，Windows 原生可跑（本地实测：Windows + torch 2.14，ViT-S 随机权重 `forward_features` 输出 `(1,384)` / `(1,4,384)` / `(1,196,384)`，`get_intermediate_layers(..., reshape=True)` → `(1,384,14,14)`）；深度/分割头也是纯 PyTorch 实现（M2F 为自研 torch 版），depther 里还有 `torch.cuda.is_available()` 的 CPU 分支。
- **但 `torch.hub.load` 有额外依赖**：`hubconf.py` 会 eager 导入全部入口（含 segmentor/detector/dinotxt），链路经过 `dinov3.eval.utils`，因此除 torch/numpy 外还需 **`torchmetrics`、`termcolor`**（实测缺则 `ModuleNotFoundError`，`pip install torchmetrics termcolor` 即可，不必装全量 `requirements.txt`）。若想保持"只用 torch"，直接 `from dinov3.hub.backbones import dinov3_vits16`（或 `dinov3.models.vision_transformer`）绕开 `hubconf.py`。

---

## 2. 推理模型架构详解

本节只讲**预训练权重加载后、前向推理时真正生效**的结构（训练期的 `mask_token`、`local_cls_norm`、drop-path、损失头等不参与推理）。

### 2.1 文献与代码位置

| 内容 | 位置 |
|------|------|
| 论文架构与超参 | 论文 §3.2 "Updated Model Architecture"、Table 2 |
| 主干实现 | `dinov3/models/vision_transformer.py` → `class DinoVisionTransformer` |
| 子模块 | `dinov3/layers/{patch_embed, rope_position_encoding, attention, block, ffn_layers, layer_scale, rms_norm}.py` |
| 权重/配置注册 | `dinov3/hub/backbones.py`（`dinov3_vits16` … `dinov3_vit7b16`、`dinov3_convnext_*`） |
| 适配头注册 | `dinov3/hub/{classifiers, depthers, detectors, segmentors, dinotxt}.py` |

### 2.2 总体数据流（对照本地配图）

![DINOv3 推理数据流（依据 vision_transformer.py 整理）](../assets/Dinov3/Core%20Components%20and%20Data%20Flow%20of%20Dinov3.png)

上图与 `DinoVisionTransformer.forward_features()` 一一对应：

| 图中节点 | 代码/实现 | 形状（B=batch, C=3, H×W, P=16） |
|----------|-----------|----------------------------------|
| Image | 输入张量，已做 resize + ImageNet 归一化 | `(B, 3, H, W)` |
| PatchEmbed | `nn.Conv2d(3, D, kernel=P, stride=P)` | `(B, D, H/P, W/P)` |
| Patch Tokens | `flatten(1,2)` 展平为序列 | `(B, N, D)`，`N = (H/P)·(W/P)` |
| `cls_token` | `nn.Parameter(1,1,D)`，expand 到 batch | `(B, 1, D)` |
| `storage_tokens`（Registers） | `nn.Parameter(1, 4, D)`，**4 个** | `(B, 4, D)` |
| Concatenate | `cat([cls, registers, patches], dim=1)` | `(B, 1+4+N, D)` |
| RopePositionEmbedding | 由 `(H/P, W/P)` 现场生成 sin/cos，**在注意力内部施加** | 无参数，作用于 q/k 的 patch 部分 |
| Transformer Blocks × L | `SelfAttentionBlock`（Pre-Norm + LayerScale） | `(B, 1+4+N, D)` |
| `norm` | `LayerNorm(eps=1e-5)`（`layernormbf16`） | `(B, 1+4+N, D)` |
| `cls_norm`（Optional） | 仅在 `untie_cls_and_patch_norms=True` 时存在；**开源权重未启用** | — |
| Patch Features | `x_norm_patchtokens` | `(B, N, D)` |
| CLS Features | `x_norm_clstoken`（+ `x_storage_tokens`） | `(B, D)` / `(B, 4, D)` |

前向代码骨架（与上图对应）：

```python
def forward_features(self, x):
    x = self.patch_embed(x)              # (B, H', W', D)
    B, H, W, _ = x.shape
    x = x.flatten(1, 2)                  # (B, N, D)
    x = torch.cat([cls.expand(B,-1,-1),
                   storage_tokens.expand(B,-1,-1),
                   x], dim=1)            # (B, 1+4+N, D)
    for blk in self.blocks:
        rope = self.rope_embed(H=H, W=W) # 每次前向按当前分辨率生成
        x = blk(x, rope)                 # RoPE 只旋转 patch 的 q/k
    x = self.norm(x)
    return {"x_norm_clstoken":       x[:, 0],
            "x_storage_tokens":      x[:, 1:5],
            "x_norm_patchtokens":    x[:, 5:],
            "x_prenorm":             x}
```

### 2.3 Patch Embedding：16×16 卷积，无重叠

- 用 `Conv2d(in_chans, embed_dim, kernel_size=16, stride=16)` 实现（等价于切块 + 线性投影），`flatten_embedding=False` 先保持 `(B, H', W', D)`，便于后面按 `(H', W')` 生成 RoPE。
- **序列长度**：$N=\frac{H}{16}\cdot\frac{W}{16}$。224×224 → 196 个 patch token；加上 1 个 CLS + 4 个寄存器，总长 **201**（DINOv2 是 1+4+256=261，因为 patch=14）。
- **任意分辨率**：代码里的整除断言已注释，卷积对非 16 倍数尺寸会**向下取整**（丢掉右侧/下侧不足一块的像素）。实际使用建议自行 resize 或 pad 到 16 的倍数，避免边界信息被静默丢弃。

### 2.4 RoPE：轴向旋转位置编码（无参数、可外推）

这是 DINOv3 相对 DINOv2（可学习绝对位置编码）最重要的结构改动。

**（1）构造**：把 patch 网格坐标归一化后再线性映射到 $[-1,1]$：

$$
c_h=\frac{i+0.5}{H'}\in[0,1],\quad c_w=\frac{j+0.5}{W'}\in[0,1]
\;\Longrightarrow\;
\tilde c = 2c-1\in[-1,1]
$$

（`normalize_coords="separate"`：高、宽各自归一化，因此**不依赖绝对分辨率与纵横比**。）

**（2）频率**：`base=100`，第 $k$ 个频率分量的周期为

$$
T_k=\text{base}^{\,2k/(D_{\text{head}}/2)},\qquad \theta_k = \frac{2\pi \tilde c}{T_k}
$$

**（3）施加方式**：**axial**（轴分离，不混合 h/w）——把每个 head 的维度按 h/w 两组频率编码（各 $D_{\text{head}}/4$ 个，旋转时成对使用，再复制一份填满 $D_{\text{head}}$），通过 `rotate_half` 的二维旋转作用在 **q 与 k** 上（v 不旋转）：

$$
\begin{bmatrix}q_{2i}\\q_{2i+1}\end{bmatrix}\leftarrow
\begin{bmatrix}\cos\theta_i&-\sin\theta_i\\ \sin\theta_i&\cos\theta_i\end{bmatrix}
\begin{bmatrix}q_{2i}\\q_{2i+1}\end{bmatrix}
$$

**（4）只作用于 patch token**：CLS 与 4 个寄存器 token 位于序列前缀，`apply_rope` 中 `prefix = N - HW`，前缀部分原样保留（不旋转）——位置语义只加在图像块上。

**（5）训练期的"盒子抖动"**：`pos_embed_rope_rescale_coords=2` 表示训练时把坐标整体乘一个 log-uniform 采样的因子 $s\in[1/2,2]$（即论文所说的把 $[-1,1]$ 盒随机缩放到 $[-s,s]$），使模型对分辨率/尺度/纵横比更鲁棒。**推理时 s=1**，行为确定。

> 工程收益：**没有任何位置参数**，4096×4096 输入也能直接前向（论文 Fig. 3/4 展示 4k 以上特征图仍稳定），并且序列长度与位置编码解耦，便于多尺度训练。

### 2.5 Transformer Block：Pre-Norm + LayerScale + SDPA

每个 `SelfAttentionBlock`（`dinov3/layers/block.py`）：

$$
x \leftarrow x + \mathrm{LS}_1\big(\mathrm{Attn}(\mathrm{Norm}_1(x))\big),\qquad
x \leftarrow x + \mathrm{LS}_2\big(\mathrm{FFN}(\mathrm{Norm}_2(x))\big)
$$

| 部件 | 实现细节 |
|------|----------|
| Norm | Pre-Norm，`LayerNorm(eps=1e-5)`（`layernormbf16`，为 bf16 训练放大 eps）；也支持 `RMSNorm` |
| Attention | 单个 `Linear(D, 3D)` 出 qkv → reshape 多头 → 对 q/k 施加 RoPE → `F.scaled_dot_product_attention`（SDPA，自动选 flash/mem-efficient kernel）→ `Linear(D, D)` |
| **`mask_k_bias`** | 所有发布权重都开启：把 qkv 线性层中属于 **K** 的那 1/3 偏置**置零**（`bias_mask`），Q/V 偏置保留。这是稳定大规模自监督训练的小技巧（K 的偏置容易与位置/温度耦合导致注意力坍缩） |
| LayerScale | 两个残差分支后各一个逐通道缩放，初始化 `1e-5`（`layerscale_init`），保证深网络训练初期接近恒等映射 |
| FFN | 小/中模型用 `Mlp`（GELU，ratio 4）；S+/H+/7B 用 `SwiGLU`：`w3(silu(w1 x) * w2 x)`，隐藏维按 2/3 缩放并对齐到 8/64 的倍数 |
| DropPath | 仅训练期（7B 预训练用 0.4），**推理为 0**，因此推理时是纯确定性前向 |
| 批内实现 | `forward_list` 把多裁剪的多个 batch 拼接后一次算 attention/FFN（减少 kernel 启动与逐元素开销），数学上等价 |

### 2.6 输出与归一化

`forward` 在 `is_training=False` 时返回 `self.head(ret["x_norm_clstoken"])`，而 `head = nn.Identity()`——**骨干本身不输出 logits**，只输出特征。分类/分割/深度等能力来自外挂头（§4.2）。

输出字典键（推理常用）：

| 键 | 形状 | 用途 |
|----|------|------|
| `x_norm_clstoken` | `(B, D)` | 图像级任务：k-NN / 线性分类 / 检索 |
| `x_storage_tokens` | `(B, 4, D)` | 寄存器特征（一般不用；可视化/诊断） |
| `x_norm_patchtokens` | `(B, N, D)` | 密集任务：分割、深度、匹配、跟踪、PCA 可视化 |
| `x_prenorm` | `(B, 1+4+N, D)` | 归一化前的全部 token |

补充两点容易踩的细节：

1. **`cls_norm` 在开源权重里是 `None`**。`hub/backbones.py` 全部用 `untie_cls_and_patch_norms=False`，因此 CLS 与 patch 共用同一个 `norm`（配图中标注为 Optional 即指此）。只有 7B / 卫星 ViT-L 打开了 `untie_global_and_local_cls_norm=True`，而它对应的 `local_cls_norm` **只在训练时对局部裁剪生效**，推理不参与。
2. **`get_intermediate_layers(x, n=..., reshape=True)`** 可取中间层特征，`reshape=True` 时自动还原为 `(B, D, H/16, W/16)` 特征图，便于接 DPT / 分割解码器。

### 2.7 各变体规格

![DINOv3 各变体技术规格（依据 hub/backbones.py 整理）](../assets/Dinov3/Technical%20Specifications%20by%20Variant.png)

上表与 `dinov3/hub/backbones.py` 完全对应，补充参数量与推理算力（论文 Fig. 16a，单张图）：

| 变体 | embed_dim | depth | heads | FFN | Registers | 参数量 | GFLOPs@256 | GFLOPs@512 |
|------|-----------|-------|-------|-----|-----------|--------|------------|------------|
| ViT-S/16 | 384 | 12 | 6 | MLP (r=4) | 4 | 21M | 12 | 63 |
| ViT-S+/16 | 384 | 12 | 6 | SwiGLU (r=6) | 4 | 29M | 16 | 79 |
| ViT-B/16 | 768 | 12 | 12 | MLP (r=4) | 4 | 86M | 47 | 216 |
| ViT-L/16 | 1024 | 24 | 16 | MLP (r=4) | 4 | 300M | 163 | 721 |
| ViT-H+/16 | 1280 | 32 | 20 | SwiGLU (r=6) | 4 | 840M | 450 | 1903 |
| ViT-7B/16 | 4096 | 40 | 32 | SwiGLU (r=3, align 64) | 4 | 6716M | 3550 | 14515 |
| ConvNeXt-T/S/B/L | — | 3/3/27/3 | — | — | — | 29/50/89/198M | 5/11/20/38 | 20/46/81/152 |

补充：7B 的 `qkv_bias=False`（其余变体为 True），但 `mask_k_bias=True` 对所有发布权重都成立（见 §2.5）；head dim 全部是 64（7B 为 128）。

### 2.8 加载与提取特征（可直接跑）

```python
import torch
from PIL import Image
from torchvision.transforms import v2

REPO_DIR = r"<PATH/TO/dinov3>"                      # git clone 的本地目录
CKPT     = r"<PATH/OR/URL/TO/dinov3_vitb16_pretrain_lvd1689m-*.pth>"

model = torch.hub.load(REPO_DIR, "dinov3_vitb16", source="local", weights=CKPT)
model.eval()

# Web(LVD-1689M) 权重用 ImageNet 统计量；SAT-493M 卫星权重用下方第二组
web_tf = v2.Compose([
    v2.ToImage(),
    v2.Resize((512, 512), antialias=True),          # 需为 16 的倍数
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
])
# 卫星权重: mean=(0.430, 0.411, 0.296), std=(0.213, 0.156, 0.143)

img = Image.open("demo.jpg").convert("RGB")
x = web_tf(img)[None]

with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    out = model.forward_features(x)
    cls   = out["x_norm_clstoken"]        # (B, D)
    reg   = out["x_storage_tokens"]       # (B, 4, D)
    patch = out["x_norm_patchtokens"]     # (B, N, D)

B, N, D = patch.shape
h = w = int(N ** 0.5)                     # 正方形输入时
feat_map = patch.transpose(1, 2).reshape(B, D, h, w)     # (B, D, H/16, W/16)

# 取 4 个中间层（索引 0-based；12 层模型按仓库惯例取 [2,5,8,11]），reshape 后直接得特征图
with torch.inference_mode():
    feats = model.get_intermediate_layers(x, n=[2, 5, 8, 11], reshape=True)   # 每项 (B, D, H/16, W/16)
```

---

## 3. 训练框架：无监督（自监督）是怎么训出来的

> 本节按"继承 → 改进 → 新增"的逻辑组织：DINOv3 的损失主体仍是 DINO + iBOT + KoLeo（来自 DINO/DINOv2），**新增的是 Gram anchoring 与配套的调度/分辨率策略**。

### 3.1 训练流水线总览

论文/仓库把 7B 的训练分成三段（README 的三条命令即对应此）：

```text
① 预训练 Pre-training        L_Pre = L_DINO + L_iBOT + 0.1·L_KoLeo
   1M iterations, 256×256 全局裁剪 + 112 局部裁剪, batch 4096 (256×H100)
        │
② Gram anchoring（refinement）  L_Ref = w_D·L_DINO + L_iBOT + w_D·λ·L_KoLeo + w_Gram·L_Gram
   从 1M 迭代后继续，Gram 教师取早期快照，每 10k 迭代更新（最多 3 次）
        │
③ 高分辨率适配 High-res adaptation
   再 10k 迭代：全局 {512, 768}、局部 {112,168,224,336}，仍带 Gram anchoring
        │
④ 蒸馏 Distillation（生成家族）        ⑤ 文本对齐 Text alignment（dino.txt）
   冻结 7B 当教师，多学生并行训练 S/S+/B/L/H+、ConvNeXt        冻结骨干 + 文本编码器对比学习
```

对应配置：`dinov3/configs/train/dinov3_vit7b16_pretrain.yaml`、`dinov3_vit7b16_gram_anchor.yaml`、`dinov3_vit7b16_high_res_adapt.yaml`、`multi_distillation_test.yaml`。
另有轻量复现入口 `vitl_im1k_lin834.yaml`：4 节点（32×H100）在 ImageNet-1k 上训 ViT-L 约 14 小时，达 82.0% k-NN / 83.5% linear。

### 3.2 数据：LVD-1689M 怎么来的

1. **原始池**：约 **170 亿**张 Instagram 公开帖子图片（平台侧已做内容审核）。
2. **自动策展（hierarchical k-means，Vo et al. 2024）**：用 **DINOv2** 提特征，5 层聚类，簇数从粗到细为 `200M → 8M → 800k → 100k → 25k`，再做**均衡采样**，得到 **16.89 亿**张、视觉概念覆盖均衡的 **LVD-1689M**。
3. **检索增补**：用 Oquab et al. 的 retrieval 流程，从池中检索与选定种子数据集相似的图像，补上任务相关的概念。
4. **公开数据**：ImageNet-1k、ImageNet-22k、Mapillary Street-level Sequences，用于"提精度"。
5. **配比采样**：每次迭代**随机挑一个数据分量**，构成"同质 batch"（Charton & Kempe 2024 的观察：小规模高质量数据用同质 batch 更有效），而不是在 batch 内混采。

> 卫星版：**SAT-493M**（4.93 亿张 512×512、Maxar 0.6m 正射影像），超参与 web 版几乎相同，仅改 RGB 归一化统计量与训练步数（100k 预训练 + 10k Gram + 8k 高分辨率）。

### 3.3 核心机制①：DINO 自蒸馏 + 多裁剪

**结构**：`student` 与 `teacher` 是**同一架构的两份权重**；教师由学生权重 EMA 得到（`update_ema`），**不接收梯度**。

**多裁剪（multi-crop）**：每张图生成 **2 个全局视图（256×256，覆盖 32%–100% 面积）+ 8 个局部视图（112×112，5%–32%）**。

- **教师只看 2 个全局视图**（"见森林"）→ 产生稳定的语义目标；
- **学生看全部 10 个视图**（"见森林也见树木"）→ 学会从局部推断全局。

**损失**：对学生每个视图的输出分布，去匹配教师在全局视图上的分布（交叉熵）：

$$
p_s(x)=\mathrm{softmax}\!\left(\frac{g_s(f_s(x))}{\tau_s}\right),\qquad
p_t(x)=\mathrm{softmax}\!\left(\frac{g_t(f_t(x))-\mathbf{c}}{\tau_t}\right)
$$

$$
\mathcal{L}_{\text{DINO}}
=-\sum_{x\in\{x_1^g,x_2^g\}}\ \sum_{\substack{y\in V\\ y\neq x}} p_t(x)^\top \log p_s(y)
$$

其中 $V$ 是全部视图，$g$ 是投影头（DINO head：`8192-8192-512` MLP + L2 归一化 + 256k 原型，`head_nlayers=3`；`head_norm_last_layer=false` 表示最后一层不再加 weight-norm）。**中心化 $\mathbf{c}$** 防止某一维主导，**低温 $\tau_t$ 锐化** 防止输出过平——两者配合是避免"坍缩"的关键。

> **DINOv3 的改动**：中心化从 DINO 的"移动平均减均值"换成 **Sinkhorn-Knopp**（SwAV 的做法，代码里 `train.centering="sinkhorn_knopp"` 且断言强制），等价于对 batch 内原型分配做最优传输式的均衡，训练更稳。
>
> **温度与动量**：教师温度 `0.04 → 0.07`（warmup 100 个 "epoch"，每个 epoch=1000 迭代）、学生温度固定 0.1；教师 EMA 动量**常数 0.994**（细化阶段 0.999）。DINOv1 用的是 0.996→1 的动量调度，DINOv3 全部改成常数（见 §3.5）。

### 3.4 核心机制②：iBOT 掩码 patch 预测 + KoLeo 正则

**iBOT（patch 级自蒸馏）**：对全局视图随机遮挡一部分 patch（`mask_sample_probability=0.5`，遮挡比例 10%–50%），学生要**在遮挡位置**预测教师（未遮挡视图）在该位置的输出分布：

$$
\mathcal{L}_{\text{iBOT}}
=-\sum_{i\in\mathcal{M}} p_t(x)_i^\top \log p_s(\tilde x)_i
$$

- 只对**被遮挡的 patch** 计损失，且用**独立的 iBOT head**（`separate_head=true`，`4096-4096-384` MLP + 98k 原型），与 DINO head 解耦。
- 作用：给 patch token 提供**局部、细粒度**的监督，这是 DINOv2 起 dense 特征变好的主要原因之一；DINOv3 中 iBOT 也是 Gram anchoring 最直接作用的损失（论文 Fig. 7：加入 Gram 后 iBOT loss 下降更快）。

**KoLeo（Kozachenko-Leonenko 微分熵正则）**：鼓励 batch 内 CLS 特征在球面上"铺开"（近似均匀分布），避免特征挤在一起：

$$
\mathcal{L}_{\text{KoLeo}}=-\frac{1}{n}\sum_{i=1}^{n}\log\big(d_{i,n(i)}\big),
\qquad d_{i,j}=\|z_i-z_j\|_2
$$

其中 $n(i)$ 是 $z_i$ 在 batch 内的最近邻。DINOv3 用**分布式实现**（把 loss 拆到 16 样本的小组、可跨 GPU），权重 0.1。

### 3.5 预训练总损失与关键超参

$$
\boxed{\ \mathcal{L}_{\text{Pre}}=\mathcal{L}_{\text{DINO}}+\mathcal{L}_{\text{iBOT}}+0.1\,\mathcal{L}_{\text{KoLeo}}\ }
$$

| 超参 | DINOv3 ViT-7B 取值 | 备注 |
|------|--------------------|------|
| 迭代数 | **1,000k**（"1M iterations"） | 常数调度，可续训 |
| batch size | 4096（256 GPU × 16/GPU） | 全局 2 + 局部 8 裁剪 |
| 裁剪尺寸 | 全局 256²，局部 112² | `global_crops_scale=[0.32,1.0]`，`local=[0.05,0.32]` |
| 优化器 | AdamW，β=(0.9, 0.99) | lr **5e-5 常数**（warmup 100k），wd 0.04 常数 |
| 分层学习率 | `layerwise_decay=0.98`，patch_embed ×0.2 | 深→浅递减，patch embed 更小 |
| 梯度裁剪 | 30.0 | — |
| 教师温度 | 0.04 → 0.07（warmup） | 之后常数 |
| 教师动量 | 0.994 常数（细化阶段 0.999） | **不再用 cosine 上升到 1** |
| LayerScale 初始化 | 1e-5 | 所有变体 |
| DropPath | 0.4（仅训练） | 推理为 0 |
| 精度/并行 | FSDP2，bf16 参数 + fp32 reduce，**fp8 矩阵乘** | `fp8_filter="blocks"` |
| 训练成本 | 61,440 H100-小时，约 18 tCO₂eq | 论文 Table 20 |

> **为什么去掉 cosine 调度**：在超大数据上无法预知"最优训练长度"，常数调度让"训到不再涨为止"成为可能，同时减少需要调的调度器超参；代价是收敛后期不再自动退火，所以**蒸馏阶段**额外做了 250k 次 cosine cooldown。

### 3.6 核心创新：Gram anchoring（稠密特征"锚定"）

**（1）现象**：训练越久，全局指标（IN-1k 线性、ObjectNet）单调上升，但分割（VOC/ADE20k）在 ~200k 迭代后开始下降（7B 甚至会跌回早期水平以下）。可视化 patch 余弦相似图可以看到：早期相似图**平滑且局部化**，后期变得**嘈杂、大片无关区域高相似**（论文 Fig. 5/6）。

**（2）诊断**：这不是 Darcet et al. 说的"高范数离群 patch"（寄存器已经解决了范数问题），而是 **CLS 与 patch 输出的余弦相似度持续升高**——即 patch 特征"越来越像全局摘要"，**局部性/块级一致性（patch-level consistency）丢失**。

**（3）做法**：不直接约束特征，而是约束**块间相似度结构**。设图像有 $P$ 个 patch、特征维度 $d$，$X_S,X_G\in\mathbb{R}^{P\times d}$ 分别是学生和 **Gram 教师**的 L2 归一化 patch 特征，则

$$
\boxed{\ \mathcal{L}_{\text{Gram}}
=\big\|X_S X_S^\top - X_G X_G^\top\big\|_F^2\ }
$$

- $X X^\top$ 是 $P\times P$ 的 **Gram 矩阵**（所有 patch 两两余弦相似度）；只要求"**像谁像谁**"的相对结构一致，**允许特征本身自由漂移**——因此不会像 MSE 那样把特征钉死。
- **Gram 教师**：取**早期迭代**（如 100k/200k）的教师快照。此时 dense 特征最好；实验显示用 1M 迭代的教师反而更差。
- **应用时机**：前 1M 迭代照常训练（可视为"允许退化"），之后进入 **refinement** 阶段再加 Gram 项，**依然能把已经坏掉的局部特征"修回来"**（论文 Fig. 8：10k 迭代内 mIoU 明显回升）。
- **教师更新**：每 10k 迭代把 Gram 教师替换为当前 EMA 教师（`update_frequency=10000`，`max_updates=3`，`it_first_update=1010000`），逐步"抬高锚点"。
- **损失构成**：

$$
\mathcal{L}_{\text{Ref}}=w_D\mathcal{L}_{\text{DINO}}+\mathcal{L}_{\text{iBOT}}
+w_D\lambda\mathcal{L}_{\text{KoLeo}}+w_{\text{Gram}}\mathcal{L}_{\text{Gram}}
$$

配置里 `gram.loss_weight=1.0`，并通过 `loss_weight_schedule` 从 0 线性/余弦升到 **2.0**；同时局部裁剪的 DINO 损失权重从 1 衰减到 0.5（`local_loss_weight_schedule`）。

**（4）高分辨率 Gram（$L_{\text{HRef}}$）**：Gram 教师的输入用**两倍分辨率**（512 而非 256），得到更细、更平滑的特征图，再 **bicubic 2× 下采样**到学生尺度后计算 Gram 矩阵。更高分辨率的特征经过下采样仍保留更好的块间一致性（论文 Fig. 9），叠加后 ADE20k 再 +2 mIoU。
实现对应 `crops.gram_teacher_crops_size=512` + `global_teacher_resize_method="bicubic"`，损失实现见 `dinov3/loss/gram_loss.py`（先 L2 归一化 → 乘转置 → 可选截断负值 → MSE）。

**（5）效果**：ADE20k 线性 50.3 → 55.7（+5.4），NYUv2 RMSE 0.307 → 0.281，IN-1k 基本不掉（88.2 → 88.0）。

### 3.7 高分辨率适配（Resolution scaling）

在 256 分辨率上训练虽然高效，但实际应用常需 512～4096 输入。做法是在主训练后**再训 10k 迭代**，每个 mini-batch 采样**混合分辨率**：

$$
\text{global}\in\{512,768\},\qquad \text{local}\in\{112,168,224,336\}
$$

**关键点：这一阶段必须继续带 Gram anchoring**（用 7B 教师作为 Gram 教师）。论文明确说：去掉它，dense 任务性能会显著下降。效果（论文 Fig. 11）：分类基本持平，但 ADE20k mIoU、DAVIS J&F 随分辨率**单调提升**，且能外推到训练最大分辨率 768 之外（4096 仍稳定）。

> 这也是 RoPE 的价值所在：位置编码由当前 $H' \times W'$ 现场生成，改分辨率**不需要插值/重训位置参数**。

### 3.8 蒸馏与文本对齐

**（1）多学生蒸馏（multi-student distillation）**

- 教师 = **冻结的 7B 模型**（不再用 EMA），学生 = S/S+/B/L/H+ / ConvNeXt；损失与预训练完全相同（DINO + iBOT + KoLeo），**不用 Gram**（教师固定，没有退化问题）。
- **工程要点**：先把 teacher 推理在**全局 GPU 组**上做一次，再 all-gather 输入与结果；随后各学生组用不同 GPU 数并行训练，调节组大小使每组迭代时间相近以减少同步等待。这样"多加一个学生只增加该学生的训练成本"，教师推理成本被摊薄。
- 学生训练 1M 迭代 + **250k 迭代 cosine cooldown**，然后做高分辨率适配（不带 Gram）。
- 结果：ViT-L（300M）在多项指标上接近 7B 教师，成为性价比首选；ConvNeXt 版本保留层次结构，便于检测/分割工程栈直接替换。

**（2）文本对齐（dino.txt）**

沿用 *DINOv2 Meets Text*（[arXiv:2412.16334](https://arxiv.org/abs/2412.16334)）的思路：冻结视觉骨干，训练文本编码器做图文对齐，从而支持**开放词表（zero-shot）分割/检索**。仓库提供 ViT-L 版权重 `dinov3_vitl16_dinotxt_tet1280d20h24l` 与示例配置（用 COCO Captions 演示）。

### 3.9 各组件来源一览

| 组件 | 来源 | 在 DINOv3 中的状态 |
|------|------|--------------------|
| 自蒸馏 + 动量教师 + 多裁剪 | DINO（2021） | 保留，改常数额度调度 |
| centering + sharpening | DINO | centering 被 **Sinkhorn-Knopp** 取代 |
| Sinkhorn-Knopp 均衡 | SwAV（2020） | 两个 head 都用 |
| iBOT 掩码 patch 损失 | iBOT（2021）/ DINOv2 | 保留，独立 head，mask 10%–50% |
| KoLeo 正则 | Sablayrolles et al.（2018）/ DINOv2 | 保留，分布式实现，权重 0.1 |
| Register tokens（×4） | Darcet et al.（2024） | 保留（代码里叫 `storage_tokens`） |
| 可学习绝对位置编码 | ViT/DINOv2 | **替换为 axial RoPE**（+ 盒子抖动） |
| 常数学习率/权重衰减/动量 | DINOv3 | **新增**（只保留 warmup） |
| **Gram anchoring** | DINOv3 | **新增核心贡献** |
| 高分辨率适配 | Touvron et al.（2019） | 保留，且必须配 Gram |
| 多学生并行蒸馏 | DINOv3 | **新增工程贡献** |

---

## 4. 支撑的下游任务

### 4.1 论文中评估的任务（全部"冻结骨干"）

| 类别 | 任务/数据集 | 评价方式 | 7B 结果 |
|------|-------------|----------|---------|
| **全局** | ImageNet-1k 及变体（V2/ReaL/R/Sketch/A/C/ObjectNet） | 线性探针（CLS） | Val 88.4；R 91.1；ObjNet 79.0；C↓19.6 |
| | 实例检索 Oxford-H / Paris-H / Met / AmsterTime | 非参数检索（CLS 余弦） | 60.7 / 87.1 / 55.4 / 56.5（mAP@224） |
| | 细粒度分类（Places205 / iNat18 / iNat21 / Fine-S） | 线性探针 | iNat21 89.8（超 PEcore 87.0） |
| **密集** | ADE20k / Cityscapes / VOC 语义分割 | **线性层**（patch 特征） | 55.9 / 81.1 / 86.6 mIoU |
| | NYUv2 / KITTI 单目深度 | 线性层（RMSE↓） | 0.309 / 2.346 |
| **几何/3D** | NAVI（几何对应）、SPair（语义对应） | 特征最近邻 recall | 64.4 / 58.7 |
| | VGGT 3D 重建（特征替换） | 相机/点图指标 | 35.2 / 56.1 |
| **非参数** | 无监督目标发现（VOC07/12、COCO-20k） | TokenCut，CorLoc | 66.1 / 69.5 / 55.1 |
| | 视频分割跟踪（DAVIS/YT-VOS/MOSE） | 非参数标签传播，J&F | 83.3 / 80.7 / 55.6（L 分辨率） |
| **视频** | 视频分类（UCF101/SSv2/K400） | 4 层 attentive probe | 与 PE/SigLIP2 同档，优于 DINOv2 |
| **系统级** | COCO 检测（Plain-DETR，骨干冻结） | mAP | **66.1** |
| | ADE20k 分割（ViT-Adapter + Mask2Former） | mIoU | **63.0** |
| | 单目深度（DPT，Depth-Anything-V2 流程） | ARel / δ1 | 见论文 Table 12 |
| **遥感** | 树高（SatLidar1M、Open-Canopy）、GEO-Bench、LoveDA、iSAID、DIOR | 线性/DPT/分割头 | 15 项中 12 项 SOTA |

> 值得注意的两条结论：① **线性探针就能拿到很强的 dense 结果**（说明特征"线性可分"且定位准确）；② **冻结骨干**即可在检测/分割上达到/超过微调的专用系统，这正是"基础模型"的意义。

### 4.2 官方仓库提供的推理入口

仓库把"骨干 + 适配头"拆成独立权重，统一用 `torch.hub.load` 加载（`weights` 给头，`backbone_weights` 给骨干）：

| Hub 名称 | 作用 | 头结构 | 训练数据 |
|----------|------|--------|----------|
| `dinov3_vits16` … `dinov3_vit7b16` | **纯骨干**（输出 CLS/register/patch 特征） | — | LVD-1689M |
| `dinov3_convnext_{tiny,small,base,large}` | 卷积骨干 | — | LVD-1689M |
| `dinov3_vit7b16_lc` | ImageNet 分类器 | **线性头**，输入为 `CLS ⊕ mean(patch)`（2D → 1000） | ImageNet |
| `dinov3_vit7b16_dd` | 单目深度 | DPT（取第 9/19/29/39 层，head channels 512） | SYNTHMIX（合成） |
| `dinov3_vit7b16_de` | 目标检测 | Plain-DETR（骨干完全冻结） | Objects365 → COCO |
| `dinov3_vit7b16_ms` | 语义分割 | **M2F**（ViT-Adapter 去掉 injector + Mask2Former，hidden 2048） | COCO-Stuff → Hypersim → ADE20k |
| `dinov3_vitl16_dinotxt_tet1280d20h24l` | 开放词表（zero-shot） | dino.txt 文本对齐（文本编码器 1280 维 / 24 层 / 20 头） | COCO Captions 示例配置 |
| `dinov3_vitl16_chmv2` | 树高图（CHMv2） | DPT（第 5/11/17/23 层，mix-log 深度分箱） | SatLidar1M 等 |
| 卫星版 | `dinov3_vitl16` / `dinov3_vit7b16` + `weights="SAT493M"` | 同结构 | SAT-493M |

```python
# 分割：冻结骨干 + M2F 解码器，滑窗推理
segmentor = torch.hub.load(REPO_DIR, "dinov3_vit7b16_ms", source="local",
                           weights=<HEAD_CKPT>, backbone_weights=<BACKBONE_CKPT>)
pred = segmentor(batch_img)                      # 原始 logits
seg  = make_inference(batch_img, segmentor,
                      inference_mode="slide",    # 大图滑窗
                      decoder_head_type="m2f",
                      rescale_to=(W, H),
                      n_output_channels=150,
                      crop_size=(896, 896), stride=(896, 896),
                      output_activation=partial(torch.nn.functional.softmax, dim=1))
```

### 4.3 Notebook 与最小可用示例

github仓库 `notebooks/` 提供 5 个可直接在 Colab 跑的样例，基本覆盖了"冻结特征能做什么"：

| Notebook | 演示的能力 |
|----------|-----------|
| `pca.ipynb` | patch 特征 PCA → RGB，观察前景/背景分离（论文里的"彩虹图"） |
| `foreground_segmentation.ipynb` | **线性层**做前景分割（无需训练骨干） |
| `dense_sparse_matching.ipynb` | 两图之间 patch 的稠密/稀疏匹配（对应/检索） |
| `segmentation_tracking.ipynb` | 视频分割跟踪（非参数标签传播，首帧 mask → 后续帧） |
| `dinotxt_segmentation_inference.ipynb` | dino.txt 开放词表分割 |

### 4.4 遥感与 CHMv2

- **同配方跨域**：卫星版用与 web 版**完全相同的超参**（只改归一化统计与步数），即验证了"DINOv3 训练流程是领域无关的"。
- **CHMv2（Canopy Height Maps v2）**：与 World Resources Institute 合作的全球树高图模型，基于 DINOv3 **卫星 ViT-L 骨干** + DPT 头（`dinov3_vitl16_chmv2`），仓库提供独立权重与 Hub/HF 加载方式（论文 [arXiv:2603.06382](https://arxiv.org/abs/2603.06382)）。
- **多光谱适配技巧**：Open-Canopy 是 4 通道（含近红外），官方做法是把 patch embed 的 3 通道权重取平均后**复制为第 4 通道**——这是把 RGB 预训练骨干迁移到多光谱的实用套路。
- **FINO 分支**：仓库另有 `FINO` 分支，提供"用已有元数据（时间/位置/模态标签）引导"的训练配方（FMoW 卫星、HPA 荧光），适合元数据丰富但标注稀缺的领域。

### 4.5 下游适配的三种范式（按成本从低到高）

```python
# ① k-NN / 线性探针：最快，通常先跑这个建立基线
cls = model.forward_features(x)["x_norm_clstoken"]
logits = linear(cls)                                  # 只训一个 Linear(D, C)

# ② 分类时可以"CLS + patch 均值"拼接（官方 MODEL_CARD 推荐做法之一）
patch = model.forward_features(x)["x_norm_patchtokens"].mean(1)
feat  = torch.cat([cls, patch], dim=-1)               # (B, 2D)

# ③ 密集任务：取多中间层特征图接 DPT / M2F 等解码器（骨干冻结）
#    索引取自仓库 dinov3/eval/segmentation/models/__init__.py 的 FOUR_EVEN_INTERVALS：
#    12 层 [2,5,8,11] ｜ 24 层 [5,11,17,23]（classic）或 [4,11,17,23]（论文/M2F/DPT 用）｜ 40 层 [9,19,29,39]
feats = model.get_intermediate_layers(x, n=[4, 11, 17, 23], reshape=True)   # ViT-L
```

---

## 5. 小结与使用建议

### 5.1 三句话总结

1. **架构上**：DINOv3 = 标准 ViT（patch 16）+ **4 个寄存器 token** + **无参数 axial RoPE** + Pre-Norm/LayerScale 块；没有位置参数、没有绝对分辨率依赖，因此**任意分辨率、任意纵横比都能直接前向**，输出 CLS 特征（全局）与 patch 特征（密集）。
2. **训练上**：仍是 DINO 的"无标签自蒸馏"（DINO + iBOT + KoLeo，Sinkhorn-Knopp 均衡、常数调度、7B/1M 迭代），**Gram anchoring** 通过约束 patch 间相似度结构，解决了"训得越久 dense 特征越差"的规模化瓶颈；再经高分辨率适配与多学生蒸馏得到全家族。
3. **用法上**：**冻结骨干 + 轻量头**是官方推荐路径；线性探针就能拿到很强的分割/深度结果，微调只作为最后手段。

### 5.2 选型建议

| 场景 | 推荐 | 理由 |
|------|------|------|
| 边缘/端侧、实时 | **ViT-S/16**（或 ConvNeXt-T） | 12 GFLOPs@256，21M 参数 |
| 通用服务器、性价比 | **ViT-B/16** 或 **ViT-L/16** | L 在多数指标接近 7B，721 GFLOPs@512 可控 |
| 追求 SOTA、算力充足 | **ViT-7B/16** | dense 任务领先明显；bf16 权重约 13GB，高分辨率推理建议 80GB 级显存 |
| 已有 CNN 工程栈（TensorRT/量化） | **ConvNeXt T/S/B/L** | 层次结构与卷积算子更易部署 |
| 遥感/卫星、树高估计 | **SAT-493M 版 ViT-L/7B** | 域内预训练收益显著（MAE 2.4→2.2） |
| 零样本/开放词表 | ViT-L + **dino.txt** 头 | 冻结视觉 + 文本对齐 |
| 需要检测/分割成品 | `dinov3_vit7b16_de` / `_ms` | 官方头，骨干冻结，可直接推理 |

### 5.3 实践要点（踩坑清单）

1. **输入尺寸必须是 16 的倍数**；否则卷积会静默下取整丢掉边缘像素。大图建议滑窗（`crop_size`/`stride`）而非一次性放大。
2. **归一化统计量别用错**：web 权重用 ImageNet `mean=(0.485,0.456,0.406)`，SAT 权重用 `mean=(0.430,0.411,0.296)`。用错会让精度明显下降。
3. **推理开 `torch.autocast(bfloat16)` + `inference_mode`**：官方示例即如此；7B 建议 bf16，不要在 fp16 下跑（易溢出）。
4. **`forward()` 默认只返回 CLS**（`head=Identity`）。要 patch 特征必须用 `forward_features()` 或 `get_intermediate_layers()`。
5. **别指望骨干输出 logits**：分类/深度/检测/分割都需要另加载对应头权重（gated 下载）。
6. **dense 任务优先用中间层**：最后一层更适合全局语义；DPT/M2F 类解码器通常取 4 个等间距层（官方 DPT 头对 7B 取 `[9,19,29,39]`，对 ViT-L 取 `[4,11,17,23]`）。
7. **分类可以先试 "CLS + patch 均值"**：官方 model card 明确列为推荐用法，通常比纯 CLS 稳。
8. **微调要谨慎**：论文/模型卡都建议把微调作为最后手段——冻结特征已很强，且微调会**放大数据里的偏差**。
9. **训练复现成本高**：7B 需要 32 节点 × 8×H100（≈61k GPU·h）。想复现流程可用 `vitl_im1k_lin834.yaml`（32×H100，约 14 小时）；想改领域用卫星版配方或 `FINO` 分支的轻量方案。
10. **许可**：DINOv3 License + gated 权重，商用/再分发前确认条款。
11. **Windows 上只做推理**：训练/评估脚本硬绑 NCCL + CUDA + FSDP2，Windows 原生跑不起来（`RuntimeError: Distributed package doesn't have NCCL built in`）；推理则没问题，但 `torch.hub.load` 需要额外装 `torchmetrics`、`termcolor`，或直接 import `dinov3.hub.backbones`。

### 5.4 与同类骨干的取舍

| 需求 | 更合适的模型 |
|------|--------------|
| **密集预测**（分割/深度/匹配/跟踪） | **DINOv3**（同规模下 dense 指标领先 DINOv2 一个档，领先 SigLIP 2 / PE 更多） |
| 纯**零样本分类**、图文检索 | SigLIP 2 等 CLIP 系（DINOv3 需额外做 dino.txt 对齐才有文本能力） |
| 需要**文本接口的多模态** | CLIP/SigLIP 原生支持；或 DINOv3 + dino.txt |
| 已有 DINOv2 管线 | 直接替换骨干即可（接口相近），dense 任务收益最大 |
| 极小算力 | ViT-S / ConvNeXt-T（但 dense 能力相对弱，注意任务匹配） |

---

### 参考文献

1. Siméoni, Vo, Seitzer, Baldassarre, Oquab et al., 2025. *DINOv3*. [arXiv:2508.10104](https://arxiv.org/abs/2508.10104)（本地：`../assets/Dinov3/DinoV3.pdf`）
2. Caron et al., 2021. *Emerging Properties in Self-Supervised Vision Transformers*（DINO）. [arXiv:2104.14294](https://arxiv.org/abs/2104.14294)
3. Oquab et al., 2023/2024. *DINOv2: Learning Robust Visual Features without Supervision*. [arXiv:2304.07193](https://arxiv.org/abs/2304.07193)
4. Darcet et al., 2024. *Vision Transformers Need Registers*. [arXiv:2309.16588](https://arxiv.org/abs/2309.16588)
5. Zhou et al., 2021. *iBOT: Image BERT Pre-Training with Online Tokenizer*. [arXiv:2111.07832](https://arxiv.org/abs/2111.07832)
6. Caron et al., 2020. *Unsupervised Learning of Visual Features by Contrasting Cluster Assignments*（SwAV / Sinkhorn-Knopp）. [arXiv:2006.09882](https://arxiv.org/abs/2006.09882)
7. Sablayrolles et al., 2018. *Spreading Vectors for Geometry Estimation of Gaussian Mixtures*（KoLeo）
8. Su et al., 2024. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
9. Ranftl et al., 2021. *Vision Transformers for Dense Prediction*（DPT）. [arXiv:2103.13413](https://arxiv.org/abs/2103.13413)
10. Cheng et al., 2022. *Masked-attention Mask Transformer for Universal Image Segmentation*（Mask2Former）. [arXiv:2112.01527](https://arxiv.org/abs/2112.01527)
11. Chen et al., 2022. *Vision Transformer Adapter for Dense Predictions*（ViT-Adapter）. [arXiv:2205.08534](https://arxiv.org/abs/2205.08534)
12. Lin et al., 2023. *Plain-DETR*. [arXiv:2306.09683](https://arxiv.org/abs/2306.09683)

### 延伸阅读

- 官方博客：<https://ai.meta.com/blog/dinov3-self-supervised-vision-model/> ；项目主页：<https://ai.meta.com/dinov3/>
- 权重申请（gated）：<https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/>
- Hugging Face 合集：<https://huggingface.co/collections/facebook/dinov3-68924841bd6b561778e31009>
- 关注 `notebooks/pca.ipynb` 的"彩虹图"——这是判断一个骨干 dense 特征质量最快的手段
