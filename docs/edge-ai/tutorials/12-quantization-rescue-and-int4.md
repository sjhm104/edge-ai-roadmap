---
title: 第 10 章：量化掉点诊断、混合精度与 INT4 分组量化
description: 工业级 INT8 量化掉点 5 步排错 SOP、逐层余弦/SQNR 探针诊断、FP16+INT8 混合精度与 QAT 流程，以及端侧 LLM W4A16/GGUF/AWQ 深度剖析
---

# 第 12 章：量化掉点诊断、混合精度与 INT4 分组量化

> **本章工程定位**：在实际工业交付中，“能转成 INT8 跑起来”只是 60 分；**当客户拿着测试集告诉你“FP32 检出率 96%，INT8 上板只剩 78%”时，能在半天内定位根因并把精度拉回 95.5%+**，才是端侧部署工程师真正拉开薪资差距的护城河。此外，随着端侧大模型（SLM）全面普及，本章后半段将系统讲透 `W4A16` 分组量化、`GGUF Q4_K_M` 内存布局与 `AWQ` 核心原理。
>
> **旗舰项目衔接**：本章混合精度与 INT4 量化基础直接支撑 [EdgeLLM-Runtime Pro · Step 1 Qwen4 量化与内存精算](/edge-ai/project/step1-qwen4-arch-and-memory) 及 [Step 2 手写 `Q4_0`/`Q4_K` 微内核](/edge-ai/project/step2-simd-int4-microkernel)。

---

## 10.1 生产级 INT8 量化掉点 5 步抢救 SOP

遇到量化后精度暴跌（mAP 跌 > 2%、分类 Top-1 跌 > 1.5%、检测框满屏乱飞），**切忌盲目直接上 QAT 重新训练**！请严格遵循以下由低成本到高成本的 5 步排错 SOP：

```text
[Step 1] 预处理与通道对齐核验（排除 50% 的假性掉点！）
   │  查：RGB vs BGR、Mean/Std 顺序、Letterbox 填灰值(114 vs 0)、量化配置是否重复除 255
   ▼ 确认预处理 Bit-Exact 无误
[Step 2] 校准集代表性与校准算法切换（10 分钟见效）
   │  查：校准图数量(100~300 张)、是否覆盖夜间/逆光/小目标；切换 MinMax -> KL / Percentile(99.9%)
   ▼ 仍有 > 1% 掉点
[Step 3] 图结构与粒度核查（检查 Per-Channel 与融合）
   │  查：是否开启 Weight Per-Channel？是否剪掉了 Detect 尾部混合值域 Concat？Conv+BN 是否融合？
   ▼ 仍有明显掉点
[Step 4] 逐层探针定位“雪崩源头层” → 施加 FP16 + INT8 混合精度（解决 90% 的硬骨头！）
   │  查：注入中间层探针计算 Cosine/SQNR，将仅有的 2~5 个敏感层回退 FP16，速度几乎不降！
   ▼ 极少数超紧凑模型 / 极低比特（INT4/全量化）仍不达标
[Step 5] 量化感知训练 QAT（FakeQuantize + STE 微调 5~15 Epoch）
```

::: warning 血泪教训：先查 Step 1 再怀疑量化！
在工程一线，超过一半的“量化掉点悬案”根本不是量化算法的问题，而是**校准阶段喂给 RKNN/TRT 的图片通道顺序是 OpenCV 默认的 BGR，而板端推理喂的是 RGB**，或者**预处理把 `[0, 255]` 除以了两次 `255.0`**！务必在量化前先用完全同一份预处理代码跑通 FP32 推理验证 mAP。
:::

---

## 10.2 逐层精度探针：余弦相似度与 SQNR (dB) 诊断原理与代码

面对一个拥有 200 层算子的深度神经网络，量化误差具有**级联雪崩效应**：可能前 190 层精度都完美，唯独第 25 层的某个 `SiLU` 或第 192 层的回归卷积头产生了巨大截断，导致后续所有层输出全部漂移。

### 10.2.1 两大黄金诊断指标

给定某一层 FP32 参考输出张量 $x$ 与对应 INT8 反量化输出张量 $\hat{x}$：

1. **余弦相似度（Cosine Similarity）**：衡量特征向量的**方向一致性**（对整体尺度缩放不敏感，对特征结构畸变极敏感）：

$$\text{CosSim}(x, \hat{x}) = \frac{\langle x, \hat{x} \rangle}{\|x\|_2 \cdot \|\hat{x}\|_2 + \epsilon}$$

2. **信噪比（SQNR, Signal-to-Quantization-Noise Ratio，单位 dB）**：衡量**幅值与能量保真度**（如果某层只发生幅度缩水而方向不变，余弦可能高达 `0.999`，但 SQNR 会立刻报警！）：

$$\text{SQNR}_{\text{dB}}(x, \hat{x}) = 10 \log_{10} \left( \frac{\sum_i x_i^2}{\sum_i (x_i - \hat{x}_i)^2 + \epsilon} \right)$$

| 指标区间 | 健康度诊断 | 工程处置建议 |
| :--- | :--- | :--- |
| `Cos >= 0.995` 且 `SQNR >= 25 dB` | **优秀** | 保持 INT8 加速 |
| `0.98 <= Cos < 0.995` 或 `18 <= SQNR < 25 dB` | **轻度劣化** | 观察下游是否恢复（残差连接常有自愈能力） |
| `Cos < 0.98` 或单层突降 `> 0.015`，或 `SQNR < 15 dB` | **雪崩源头高危层！** | **立即锁定为混合精度 FP16 回退候选层** |

### 10.2.2 完整可运行的 ONNX 逐层探针注入与雪崩定位脚本

核心技巧：**将 ONNX 计算图中所有关键算子的输出张量临时注册到 `graph.output` 中**，用同一张测试图同时驱动 FP32 模型与 QDQ/INT8 模型前向推理，按拓扑序打印逐层 `CosSim`、`SQNR` 及相对上一层的断崖跌幅！

```python
import copy
import numpy as np
import onnx
from onnx import helper
import onnxruntime as ort


def inject_layer_probes(model_path: str, probe_ops=("Conv", "Add", "SiLU", "Sigmoid", "Gemm")) -> onnx.ModelProto:
    """将指定算子类型的所有中间输出注册为模型输出，便于单次推理拉取全图激活"""
    model = onnx.load(model_path)
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph

    existing_outs = {o.name for o in graph.output}
    vi_map = {vi.name: vi for vi in graph.value_info}

    probed_names = []
    for node in graph.node:
        if node.op_type in probe_ops:
            out_name = node.output[0]
            if out_name not in existing_outs:
                if out_name in vi_map:
                    graph.output.append(copy.deepcopy(vi_map[out_name]))
                else:
                    graph.output.append(helper.make_tensor_value_info(out_name, onnx.TensorProto.FLOAT, None))
                existing_outs.add(out_name)
                probed_names.append((node.name or out_name, node.op_type, out_name))
    return model, probed_names


def compute_metrics(fp32_arr: np.ndarray, quant_arr: np.ndarray):
    a = fp32_arr.astype(np.float64).ravel()
    b = quant_arr.astype(np.float64).ravel()
    cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    sig = float(np.sum(a * a))
    err = float(np.sum((a - b) ** 2)) + 1e-12
    sqnr = 10.0 * np.log10(sig / err) if sig > 1e-12 else 99.0
    max_abs = float(np.max(np.abs(a - b)))
    return cos, sqnr, max_abs


def diagnose_quant_drop(fp32_onnx: str, int8_qdq_onnx: str, sample_input: np.ndarray):
    fp32_probed, fp32_meta = inject_layer_probes(fp32_onnx)
    int8_probed, _         = inject_layer_probes(int8_qdq_onnx)

    sess_fp32 = ort.InferenceSession(fp32_probed.SerializeToString(), providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(int8_probed.SerializeToString(), providers=["CPUExecutionProvider"])

    in_name = sess_fp32.get_inputs()[0].name
    fp32_out_names = [o.name for o in sess_fp32.get_outputs()]
    int8_out_names = [o.name for o in sess_int8.get_outputs()]

    # 取两张图共有的可比对张量名（按 FP32 拓扑序排列）
    int8_set = set(int8_out_names)
    common_names = [n for n in fp32_out_names if n in int8_set]

    fp32_vals = dict(zip(common_names, sess_fp32.run(common_names, {in_name: sample_input})))
    int8_vals = dict(zip(common_names, sess_int8.run(common_names, {in_name: sample_input})))

    print(f"{'Layer / Tensor Name':<42s} | {'CosSim':>8s} | {'DeltaCos':>9s} | {'SQNR(dB)':>8s} | {'Alert'}")
    print("-" * 92)

    prev_cos = 1.0
    suspect_layers = []
    for name in common_names:
        cos, sqnr, _ = compute_metrics(fp32_vals[name], int8_vals[name])
        delta_cos = cos - prev_cos
        alert = ""
        if delta_cos < -0.015 or sqnr < 15.0:
            alert = "<-- AVALANCHE ROOT!"
            suspect_layers.append((name, cos, sqnr))
        print(f"{name[-42:]:<42s} | {cos:8.5f} | {delta_cos:+9.5f} | {sqnr:8.2f} | {alert}")
        prev_cos = cos

    print(f"\n[诊断建议] 检测到 {len(suspect_layers)} 个高敏雪崩候选层，优先尝试将其设为 FP16 混合精度：")
    for name, cos, sqnr in suspect_layers[:5]:
        print(f"  - {name} (Cos={cos:.5f}, SQNR={sqnr:.2f} dB)")
```

---

## 10.3 FP16 + INT8 混合精度：花 3% 的耗时换回 99% 的精度

找到雪崩源头层后，最优雅的工业解法是**混合精度量化（Mixed Precision）**：让 95% 的算子继续跑高速 INT8，仅将探针揪出的 2–6 个高敏层指定为 FP16。

### 端侧视觉模型最常需要回退 FP16 的 4 类经典层

1. **第一层输入卷积（Stem Conv）**：直接接触原始 RGB 像素，通道数少（仅 3 通道），信息极度稠密且计算量占比极小，回退 FP16 几乎不增加总耗时。
2. **检测头末层回归/分类卷积（YOLOv8 `cv2.x.2` / `cv3.x.2`）**：直接输出边界框 DFL 分布与 logits，对微小扰动极度敏感（±1 量化误差就会导致框偏移好几个像素）。
3. **非单调 / 无界激活与归一化算子**：`SiLU`（Swish）、`GELU`、`LayerNormalization`、`Softmax` 的非线性陡峭区间极易放大 INT8 阶梯噪声。
4. **极低通道数的 Depthwise Conv 或残差加和（`Add`）汇合点**：两个幅值相差 10 倍的分支直接 INT8 相加时，小分支会被完全淹没。

::: tip RKNN / TensorRT 混合精度配置思路
- **RKNN-Toolkit2**：通过 `rknn.hybrid_quantization_step1()` 生成 `.quantization.cfg` 文本文件，在 `custom_quantize_layers` 中把探针查出的层名设为 `float16`，再执行 `step2()` 构建混合精度 `.rknn` 模型。
- **TensorRT**：通过 `INetworkDefinition` 的 `layer.precision = DataType.HALF` 与 `layer.set_output_type(0, DataType.HALF)` 精准锁定敏感层，同时开启 `BuilderFlag.PREFER_PRECISION_CONSTRAINTS`。
:::

---

## 10.4 量化感知训练（QAT）：FakeQuantize 与 STE 原理

当模型极度紧凑（如 MobileNetV3-Small、极轻量工业缺陷检测网）或要求全 INT8 无混合精度时，PTQ 可能会触及天花板，此时需要祭出终极手段——**量化感知训练（Quantization-Aware Training, QAT）**。

QAT 的核心思想是在训练计算图的权重和激活路径上插入**伪量化节点（`FakeQuantize` = `Quantize -> Dequantize`，即 QDQ 节点）**：
- **前向传播（Forward）**：真实模拟量化舍入与截断噪声：

$$\hat{x} = S \cdot \left( \text{clip}\left( \text{round}\left(\frac{x}{S}\right) + Z,\; q_{\min},\; q_{\max} \right) - Z \right)$$

- **反向传播（Backward）——直通估计器（STE, Straight-Through Estimator）**：
  由于 $\text{round}(\cdot)$ 函数几乎处处导数为 `0`（在整数点不可导），如果直接求导，梯度会彻底消失导致网络无法训练！QAT 引入 **STE 近似**：在截断区间内直接把梯度原封不动地透传过去，超出截断边界的梯度置零：

$$\frac{\partial \hat{x}}{\partial x} \approx \begin{cases} 1, & r_{\min} \le x \le r_{\max} \\ 0, & \text{otherwise} \end{cases}$$

### PyTorch QAT 微调核心工作流（伪代码骨架）

```python
import torch
import torch.ao.quantization as tq

# 1. 从收敛良好的 FP32 预训练权重出发（QAT 绝不从随机初始化训起！）
model.eval()
# 2. 融合 Conv+BN+ReLU 结构
tq.fuse_modules_qat(model, [["conv1", "bn1", "relu1"]], inplace=True)
# 3. 挂载量化后端配置（如 fbgemm/qnnpack 或自定义对称权重 Per-Channel 配置）
model.qconfig = tq.get_default_qat_qconfig("qnnpack")
model.train()
tq.prepare_qat(model, inplace=True)

# 4. 使用极小学习率（原学习率的 1/10 ~ 1/100）微调 5~15 个 Epoch
# 并在最后几个 Epoch 冻结 Observer 统计与 BN running stats
for epoch in range(10):
    if epoch >= 7:
        model.apply(tq.disable_observer)
        model.apply(torch.nn.intrinsic.qat.freeze_bn_stats)
    train_one_epoch(model, train_loader, optimizer)

# 5. 导出标准 QDQ 格式 ONNX，直接交由 TensorRT / ORT 编译
model.eval()
torch.onnx.export(model, dummy_input, "model_qat_qdq.onnx", opset_version=13)
```

---

## 10.5 端侧大模型量化革命：W4A16 分组量化、GGUF Q4_K_M 与 AWQ

进入端侧大模型（SLM，如 Qwen2.5-3B / Llama-3.2-3B 在手机或 RK3588 上本地运行）时代后，你会发现量化范式从 CNN 的 **`W8A8`（权重和激活双 INT8）** 转向了 **`W4A16`（权重 4-bit、激活保持 FP16）**！

### 10.5.1 为什么端侧 LLM 首选 `W4A16` 而非 `W8A8`？

回到我们在 [第 02 章](/edge-ai/tutorials/02-hardware-and-roofline) 与 [第 07 章](/edge-ai/tutorials/07-transformer-and-slm-math) 建立的 **Roofline 洞察**：
1. **Decode 阶段是极致的 Memory-Bound（访存受限）**：每生成 1 个 token（Batch=1），都要把整个 3B/7B 模型的数十亿权重从 LPDDR 完整搬进片上算一遍矩阵-向量乘（GEMV），算术强度低至 ~1–2 FLOPs/Byte！压缩权重体积（FP16 → INT4 压缩 **4×**）几乎直接等价于 **生成速度提升 3×–3.8×**！
2. **LLM 激活存在致命“系统性离群通道”**：研究表明，大模型特定隐藏维度上会出现比其他通道大 100 倍的激活极值（Emergent Outliers），强行对激活做 INT8 量化极易导致模型胡言乱语；而把激活保留在 FP16，**仅在计算寄存器内把 INT4 权重实时反量化为 FP16 再做 FMA**，既享受了 4× 内存带宽红利，又规避了激活量化崩塌！

### 10.5.2 分组量化（Group-Wise Quantization）与 `GGUF Q4_K_M` 内存布局

即便只量化权重，4-bit 整数也只有 `16` 个离散刻度（`0..15` 或 `-8..7`）。如果在整个权重通道（长度 4096）上共享一个 Scale，精度依然太粗糙。

**分组量化**将每个通道权重按连续 `group_size`（常用 `32`、`64` 或 `128`）切分成小块，**每个小块独享自己的 `scale` 与 `min/zero_point`**！

以 `llama.cpp` 最具代表性的 **`GGUF Q4_K_M`（K-Quants 4-bit Medium）** 超块结构为例，它采用巧妙的 **二级嵌套量化（Double Quantization）** 来进一步压低 Scale 元数据本身的存储开销：

```cpp
// 简化自 llama.cpp ggml-common.h：GGUF Q4_K 超块（Super-Block）物理布局
// 每个超块覆盖 QK_K = 256 个权重（分为 8 个子组，每组 32 个权重）
// 总大小 = 2 + 2 + 12 + 128 = 144 Bytes  -->  平均仅 4.50 bits / weight！
#include <cstdint>

constexpr int QK_K = 256;
constexpr int K_SCALE_SIZE = 12;

struct block_q4_K {
    uint16_t d;                    // 超块主缩放因子 (FP16)
    uint16_t dmin;                 // 超块主最小值偏移缩放因子 (FP16)
    uint8_t  scales[K_SCALE_SIZE]; // 8 个子组的 6-bit 量化 scale 与 6-bit min（紧凑打包进 12 字节）
    uint8_t  qs[QK_K / 2];         // 256 个 4-bit 权重，每字节低 4 位和高 4 位各存 1 个权重！
};
static_assert(sizeof(block_q4_K) == 144, "Q4_K block must be 144 bytes");
```

解码任意子组 $j \in [0, 7]$ 内第 $k$ 个 4-bit 权重 $q \in [0, 15]$ 时，还原公式为：

$$w = (d \cdot s_j) \cdot q - (d_{\min} \cdot m_j)$$

为什么 `Q4_K_M` 成为端侧 LLM 事实标准？因为每个超块仅付出 `0.5 bit/weight` 的极微小元数据代价，就获得了粒度高达 `group_size=32` 的超精细局部表达力，困惑度（Perplexity）几乎逼近 FP16！

### 10.5.3 AWQ（Activation-Aware Weight Quantization）精髓

MIT 提出的 **AWQ** 揭示了一个反直觉却极其优美的洞察：**大模型权重并不是生而平等的——决定输出精度的那 1%“显著权重（Salient Weights）”，并非权重绝对值最大的通道，而是对应输入激活幅值最大的通道！**

但直接对 1% 显著通道单独保留 FP16 会破坏硬件矩阵乘规整性。AWQ 利用线性层的数学恒等变换，给每个输入通道 $j$ 引入一个正向缩放因子 $s_j > 1$（专门放大显著通道的权重，缩小其对应的激活）：

$$Y = X W = \left( X \cdot \text{diag}(s)^{-1} \right) \cdot \left( \text{diag}(s) \cdot W \right)$$

对变换后的权重 $W' = \text{diag}(s) \cdot W$ 进行 INT4 分组量化时：
- 显著通道权重整体放大了 $s_j$ 倍，在组内占据了更大的动态范围，**其相对量化误差瞬间缩小 $s_j$ 倍**！
- 而逆缩放 $\text{diag}(s)^{-1}$ 可以**免费吸收到上一层 `RMSNorm` / `LayerNorm` 的权重参数中**，推理期**零额外算子开销**，且完全兼容标准 `W4A16` 矩阵乘内核！

---

## 本章小结与工程自检清单

- [ ] 牢记并能在实际项目中严格按 5 步 SOP 排查量化掉点（先查预处理对齐，再调校准，再做逐层探针混合精度，最后考虑 QAT）。
- [ ] 能向面试官清晰解释为什么单看余弦相似度不够，必须搭配 SQNR (dB) 联合定位量化雪崩源头层。
- [ ] 能手写伪量化节点 `FakeQuantize` 的前向公式，并解释 QAT 中 STE 直通估计器如何解决 `round` 不可导问题。
- [ ] 能结合 Roofline 模型讲透端侧 LLM 为什么选择 `W4A16`、解释 `GGUF Q4_K` 144 字节超块结构，以及 AWQ 激活感知通道缩放的数学恒等变换。

👉 **进入模块四 · 底层算子与内核加速**：从 [第 11 章：矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM](/edge-ai/tutorials/14-im2col-and-gemm-opt) 开始，我们脱下框架外衣，用纯 C++ 榨干 CPU 每一级缓存与寄存器算力！
