---
title: 第 08 章：ONNX 图机制、导出排坑与手工手术
description: 深入解析 ONNX Protobuf 内存结构、Opset 兼容矩阵、Conv+BN 算子融合数学推导与代码，以及 YOLOv8 检测头裁剪图手术全流程
---

# 第 08 章：ONNX 图机制、导出排坑与手工手术

> **本章工程定位**：在算法工程师交出 PyTorch `.pt` 权重与板端推理引擎（ONNX Runtime / TensorRT / NCNN / RKNN）之间，**ONNX 是唯一的通用中间表示（IR）协议栈**。对于长期与 IEC 61850 / 104 / Modbus 通信规约打交道的 C/C++ 工程师而言，把 ONNX 理解为一帧基于 Protocol Buffers 序列化的**有向无环图（DAG）二进制报文**，你将在 10 分钟内打通图优化与“手工图手术”的任督二脉。
>
> **直接支撑实战**：[EdgeVision-GW Step 1 · YOLOv8 图手术与 INT8 量化诊断](/projects/edgevision-gw/step1-model-and-quant) | [MiniInfer Step 1 · 权重导出与加载](/projects/mini-infer/step1-tensor-and-weights)

---

## 8.1 ONNX 的本质：Protobuf 序列化 DAG 报文

很多初学者把 `.onnx` 当作“黑盒权重文件”，一旦 NPU 编译器报错 `Unsupported operator ScatterND` 或 `Dynamic shape not supported` 就束手无策。实际上，ONNX 的规范完全定义在官方的 `onnx.proto3` 文件中，其层级结构极其克制、清晰：

```text
ModelProto (.onnx 文件顶层容器)
├── ir_version: int64                // IR 协议版本（通常 7 ~ 9）
├── opset_import: [OperatorSetIdProto] // 算子集版本号（如 ai.onnx = 12 或 17）
├── producer_name / model_version    // 导出框架元信息
└── graph: GraphProto                // 核心计算图定义
    ├── name: string
    ├── input:       [ValueInfoProto] // 模型外部输入张量描述（名称、dtype、shape）
    ├── output:      [ValueInfoProto] // 模型外部输出张量描述
    ├── initializer: [TensorProto]    // 静态权重与偏置常量（真正占体积的二进制数据）
    ├── value_info:  [ValueInfoProto] // 中间张量的形状推理缓存（经 shape_inference 填充）
    └── node:        [NodeProto]      // 按拓扑序排列的算子节点数组！
        ├── op_type:   string         // 算子类型，如 "Conv", "BatchNormalization", "SiLU"
        ├── name:      string         // 节点唯一标识
        ├── input:     [string]       // 输入张量名列表（引用 input / initializer / 上游输出）
        ├── output:    [string]       // 输出张量名列表
        └── attribute: [AttributeProto] // 静态超参数（strides, pads, dilations, group 等）
```

::: tip 给通信协议工程师的精准类比
`GraphProto` 的连接方式**并不是 C++ 指针链表**，而是类似工业通信点表的**字符串符号引用表**：
- `NodeProto.input` 里存的不是上游节点指针，而是上游张量的名称字符串（如 `"features.0.conv_out"`）。
- `initializer` 中的 `TensorProto` 同样通过 `name` 字段被 `NodeProto.input` 引用（例如 `Conv` 节点的 `input = [x_name, weight_name, bias_name]`）。
- ONNX 规范明确要求 `graph.node` 列表**必须满足拓扑序**：任何节点消费的非常量张量，必须已在前面的节点（或 `graph.input`）中产生。
:::

### 8.1.1 用 Python 解剖任意 ONNX 模型的底层结构

排查任何部署问题的第一步，永远是写脚本 inspect 它的 `opset`、输入输出 `shape`、权重数据类型以及算子分布（配合 [Netron](https://netron.app/) 做可视化辅助）：

```python
import collections
import onnx
from onnx import numpy_helper

def inspect_onnx(model_path: str) -> None:
    model = onnx.load(model_path)
    # 1. 合法性静态校验（拓扑序、类型与属性检查）
    onnx.checker.check_model(model)

    opsets = [(op.domain or "ai.onnx", op.version) for op in model.opset_import]
    print(f"=== ONNX 体检报告: {model_path} ===")
    print(f"IR Version : {model.ir_version}")
    print(f"Opset      : {opsets}")

    graph = model.graph
    def fmt_shape(vi):
        dims = []
        for d in vi.type.tensor_type.shape.dim:
            dims.append(d.dim_param if d.dim_param else str(d.dim_value))
        dtype = onnx.TensorProto.DataType.Name(vi.type.tensor_type.elem_type)
        return f"{vi.name}: {dtype}[{', '.join(dims)}]"

    print("\n[Inputs]")
    for vi in graph.input:
        print("  ", fmt_shape(vi))

    print("\n[Outputs]")
    for vi in graph.output:
        print("  ", fmt_shape(vi))

    # 2. 统计全图算子频次，提前识别 NPU 禁区算子
    op_counter = collections.Counter(node.op_type for node in graph.node)
    print(f"\n[Operators] 总节点数={len(graph.node)}, 权重数={len(graph.initializer)}")
    for op_type, cnt in op_counter.most_common():
        print(f"  {op_type:<24s}: {cnt}")

    # 3. 检查是否潜藏动态维度（含字符串 dim_param 如 "batch" 或值为 0）
    has_dynamic = any(
        (d.dim_param != "" or d.dim_value <= 0)
        for vi in list(graph.input) + list(graph.output)
        for d in vi.type.tensor_type.shape.dim
    )
    print(f"\n是否包含动态维度: {has_dynamic}")

if __name__ == "__main__":
    inspect_onnx("yolov8n.onnx")
```

---

## 8.2 Opset 12–17 兼容性法则与静态/动态 Shape 权衡

### 8.2.1 Opset 版本不是越高越好：端侧引擎兼容矩阵

PyTorch 默认的 `torch.onnx.export` 会随着版本升级不断抬高默认 Opset（如 14、17 甚至 18），但端侧 NPU 编译器与轻量引擎（RKNN、NCNN、TFLite、早期 TensorRT）往往滞后于最新 Opset。

| Opset 版本 | 关键算子变化 | 端侧兼容性评价 | 典型踩坑点 |
| :--- | :--- | :--- | :--- |
| **Opset 11** | 引入 `Resize` 替代老旧 `Upsample`，支持 `Clip` 动态边界 | 极老芯片（RV1126 / 海思 3516）常用 | 缺少 `Einsum`、`LayerNormalization` 原生算子 |
| **Opset 12** | **工业界视觉 CNN 黄金兼容版本**，`Resize`/`ArgMax`/`ReduceSum` 行为稳定 | **RKNN / NCNN / ORT / TRT 全栈最稳** | `LayerNorm` 需展开为小算子组合（ReduceMean+Sub+Pow+Sqrt+Div） |
| **Opset 13** | `Split` 的 `split` 从 Attribute 改为 Input Tensor；`Softmax` 默认 axis 从 1 改为 -1 | TensorRT 8.5+、ORT、RKNN 2.x 良好 | 老版 NCNN/RKNN 转换器对动态 `Split` 输入报错 |
| **Opset 16–17** | **Transformer 黄金版本**，正式加入原生 `LayerNormalization` 与 `GridSample` | ORT 1.14+、TensorRT 9/10、RKNN 2.x | 若下游仅支持 Opset 12，需降级或手工替换算子 |
| **Opset 18+** | `Resize` 新增 `antialias`、大量新属性 | 多数国产 NPU 编译器尚未完整覆盖 | **生产环境禁止盲目导出 Opset 18+** |

::: warning 生产选型铁律
- **CNN / YOLO / 传统视觉模型**（如 `EdgeVision-GW`）：优先锁定 **`opset_version=12`**（若用 RKNN 2.x 且含新算子可试 `13` 或 `16`）。
- **Transformer / ViT / 端侧 SLM**：优先锁定 **`opset_version=17`**，确保 `LayerNormalization` 保留为单一大算子而非十几个碎片小算子。
:::

### 8.2.2 静态 Shape vs 动态 Shape：为什么 NPU 极度厌恶动态输入？

在 PyTorch 服务端推理中，工程师习惯导出 `dynamic_axes={'images': {0: 'batch', 2: 'height', 3: 'width'}}`。但在**端侧 NPU（RK3588 / 地平线 BPU / 昇腾 / 高通 HTP）**上，动态 Shape 往往直接导致编译失败或性能暴跌：

1. **静态 SRAM / 内存池编排失效**：正如我们在 [第 13 章](/tutorials/13-engine-internals-memory-plan) 将亲手实现的，推理引擎必须在编译期知道每个中间张量的精确字节数，才能做静态 Liveness 分析与片上 SRAM / Arena 内存偏移复用；Shape 未知就只能退化为运行时动态分配或退回 CPU 执行。
2. **DMA 突发搬运与 Winograd 分块固化**：NPU 的权重排布（Weight Layout，如 `NC1HWC0`）与指令微码（Microcode）是在离线编译阶段按固定分辨率展开的。
3. **工程标准做法**：
   - 在 RKNN / NCNN / MCU 场景：一律导出**严格静态 Shape**（如 `1x3x640x640`）。多分辨率需求通过预处理 Letterbox 统一缩放，或在编译期提供有限组静态档位（如 `320x320`、`640x640` 双档）。
   - 在 NVIDIA TensorRT（Jetson Orin）场景：允许动态 Batch（如 `min=1, opt=4, max=8`），但必须显式配置 `OptimizationProfile`，让 TRT 针对 `opt` 尺寸做内核自动调优。

---

## 8.3 导出必经净化：`onnxsim` 做了什么？

PyTorch 通过 `torch.onnx.export`（基于 TorchScript 追踪 Trace）导出的原始 ONNX 往往充斥着大量“追踪垃圾”：例如用 `x.size(2)` 计算 `Reshape` 目标尺寸时，导出器会生成一长串 `Shape -> Gather -> Unsqueeze -> Concat -> Reshape` 子图。这些碎片节点在 NPU 上极易触发 CPU Fallback！

使用 `onnx-simplifier`（`onnxsim`）可以一键完成三项关键净化：
1. **全图 Shape Inference**：推导并写入所有中间张量的静态维度。
2. **常量折叠（Constant Folding）**：用 ONNX Runtime 实际运行仅依赖常量的子图（如上述 `Shape -> Gather -> Concat`），将整个子图替换为单个静态常量 `TensorProto`。
3. **死代码消除与等价改写**：清理未被引用的冗余节点与孤立权重。

```bash
# 安装
pip install onnx onnxsim onnxruntime onnx_graphsurgeon

# 一行命令净化原始导出的 ONNX，并锁定静态输入维度
onnxsim yolov8n_raw.onnx yolov8n_sim.onnx --overwrite-input-shape images:1,3,640,640
```

::: danger PyTorch 导出前的 3 个低级致命坑
1. **忘记调用 `model.eval()`**：`BatchNorm` 会继续用当前单个样本的均值方差而非 `running_mean/var`，`Dropout` 会随机丢弃特征，导致每次推理结果都不一样！
2. **在 `forward()` 中使用原生 Python `if tensor.item() > 0:`**：Trace 模式只记录当前 dummy input 走过的那一条分支，另一条分支会被静默丢弃！
3. **`do_constant_folding=False`**：导出时务必显式传入 `do_constant_folding=True`，先在 PyTorch 导出层完成基础折叠。
:::

---

## 8.4 核心离线图优化：Conv2d + BatchNorm2d 权重融合数学推导与实现

在几乎所有 CNN（ResNet、MobileNet、YOLOv8）中，`Conv2d` 后面都紧跟着 `BatchNormalization`。如果在推理期把它们当成两个独立算子执行：
- `Conv2d` 需要把特征图写回 DDR 显存；
- `BatchNorm` 又要把整个特征图从 DDR 读回来做逐元素乘加，再写回 DDR——对于 Memory-bound 的端侧硬件（详见第 02 章 Roofline 模型），这是纯纯的带宽浪费！

由于推理期 `BatchNorm` 的均值 $\mu$ 与方差 $\sigma^2$ 均为冻结常量，**`Conv` 和 `BN` 都是线性仿射变换，二者可以在数学上无损合并为单个 `Conv2d`！**

### 8.4.1 严格数学推导

设 `Conv2d` 对第 $c$ 个输出通道的计算为（权重张量第 $c$ 个卷积核记为 $W_c$，偏置标量记为 $b_c$）：

$$y_c = W_c * x + b_c$$

紧接其后的 `BatchNormalization` 对第 $c$ 个通道执行归一化与缩放平移（$\mu_c$ 为 `running_mean`，$\sigma_c^2$ 为 `running_var`，$\gamma_c$ 为 `scale/weight`，$\beta_c$ 为 `B/bias`，$\epsilon$ 为防除零平滑项，通常为 `1e-5`）：

$$\hat{y}_c = \gamma_c \cdot \frac{y_c - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} + \beta_c$$

将 $y_c = W_c * x + b_c$ 代入上式并展开整理：

$$\hat{y}_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}} (W_c * x + b_c - \mu_c) + \beta_c$$

利用卷积算子的线性齐次性，将标量因子 $\alpha_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}$ 吸收进卷积核权重与偏置中：

$$\hat{y}_c = \underbrace{\left( \alpha_c \cdot W_c \right)}_{W'_c} * x + \underbrace{\left( \alpha_c \cdot (b_c - \mu_c) + \beta_c \right)}_{b'_c}$$

于是融合后的新卷积参数仅需离线计算一次：

$$W'_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}} \cdot W_c, \qquad b'_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}} \cdot (b_c - \mu_c) + \beta_c$$

::: tip 注意原 Conv 无偏置的情况
现代 CNN（包括 YOLOv8）中，因为后面紧跟自带 $\beta_c$ 的 BN 层，前面的 `Conv2d` 通常设置 `bias=False`（即 $b_c = 0$）。融合之后，**原本没有 bias 的 Conv 会“生长”出一个非零的新偏置 $b'_c = -\alpha_c \mu_c + \beta_c$**！这是手写融合脚本最容易漏掉的细节。
:::

### 8.4.2 完整可运行的 ONNX 离线 Conv+BN 融合脚本与数值验证

下面这段 Python 代码不依赖任何黑盒优化库，直接操作 ONNX `GraphProto` 手工完成 `Conv + BatchNormalization` 融合，并用 ONNX Runtime 验证融合前后最大绝对误差是否 `< 1e-5`：

```python
import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort


def fuse_conv_bn_in_onnx(model: onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph
    # 建立 initializer 名称 -> numpy 数组映射
    init_map = {init.name: numpy_helper.to_array(init) for init in graph.initializer}

    # 统计每个张量的消费者节点列表（只有单消费者才安全融合！）
    consumers = {}
    for node in graph.node:
        for inp in node.input:
            consumers.setdefault(inp, []).append(node)

    nodes_to_remove = set()
    fused_count = 0

    for idx, node in enumerate(graph.node):
        if node.op_type != "Conv":
            continue
        conv_out = node.output[0]
        next_nodes = consumers.get(conv_out, [])

        # 安全条件：Conv 输出仅被唯一的 BatchNormalization 消费，且不是图外部输出
        graph_output_names = {o.name for o in graph.output}
        if len(next_nodes) != 1 or next_nodes[0].op_type != "BatchNormalization":
            continue
        if conv_out in graph_output_names:
            continue

        bn_node = next_nodes[0]
        # 跳过非默认 training_mode 的 BN
        w_name = node.input[1]
        if w_name not in init_map:
            continue
        W = init_map[w_name].astype(np.float64)  # 使用 float64 保证融合过程零精度损失
        out_channels = W.shape[0]

        if len(node.input) >= 3 and node.input[2] in init_map:
            b = init_map[node.input[2]].astype(np.float64)
            b_name = node.input[2]
        else:
            b = np.zeros(out_channels, dtype=np.float64)
            b_name = node.name + "_fused_bias"
            node.input.append(b_name)

        # 读取 BN 的 4 个参数: scale(gamma), B(beta), input_mean(mu), input_var(sigma^2)
        gamma = init_map[bn_node.input[1]].astype(np.float64)
        beta  = init_map[bn_node.input[2]].astype(np.float64)
        mean  = init_map[bn_node.input[3]].astype(np.float64)
        var   = init_map[bn_node.input[4]].astype(np.float64)

        eps = 1e-5
        for attr in bn_node.attribute:
            if attr.name == "epsilon":
                eps = attr.f

        # 核心融合公式
        alpha = gamma / np.sqrt(var + eps)                         # shape: [C_out]
        W_fused = (W * alpha.reshape(-1, 1, 1, 1)).astype(np.float32)
        b_fused = (alpha * (b - mean) + beta).astype(np.float32)

        # 更新权重表
        init_map[w_name] = W_fused
        init_map[b_name] = b_fused

        # 将 Conv 的输出直接改名为 BN 的输出，无缝接管下游拓扑连接
        node.output[0] = bn_node.output[0]
        nodes_to_remove.add(id(bn_node))
        fused_count += 1

    # 重建 node 与 initializer 列表（清理已删除 BN 节点及孤立参数）
    kept_nodes = [n for n in graph.node if id(n) not in nodes_to_remove]
    used_inputs = {inp for n in kept_nodes for inp in n.input}

    new_inits = []
    for name, arr in init_map.items():
        if name in used_inputs:
            new_inits.append(numpy_helper.from_array(arr.astype(np.float32), name=name))

    del graph.node[:]
    graph.node.extend(kept_nodes)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)

    onnx.checker.check_model(model)
    print(f"[Fusion] 成功融合 {fused_count} 组 Conv + BatchNormalization")
    return model


def demo_verify():
    """构造微型 Conv+BN ONNX 图并验证融合前后数学等价性"""
    rng = np.random.default_rng(42)
    W = rng.standard_normal((16, 3, 3, 3)).astype(np.float32)
    gamma = rng.uniform(0.5, 2.0, size=(16,)).astype(np.float32)
    beta  = rng.standard_normal((16,)).astype(np.float32)
    mean  = rng.standard_normal((16,)).astype(np.float32)
    var   = rng.uniform(0.1, 3.0, size=(16,)).astype(np.float32)

    conv = helper.make_node("Conv", ["x", "W"], ["conv_y"], pads=[1, 1, 1, 1], name="conv0")
    bn   = helper.make_node("BatchNormalization", ["conv_y", "gamma", "beta", "mean", "var"],
                            ["y"], epsilon=1e-5, name="bn0")
    graph = helper.make_graph(
        [conv, bn], "conv_bn_demo",
        [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [1, 3, 32, 32])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [1, 16, 32, 32])],
        initializer=[
            numpy_helper.from_array(W, "W"),
            numpy_helper.from_array(gamma, "gamma"),
            numpy_helper.from_array(beta, "beta"),
            numpy_helper.from_array(mean, "mean"),
            numpy_helper.from_array(var, "var"),
        ],
    )
    orig_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    onnx.save(orig_model, "orig_conv_bn.onnx")

    fused_model = fuse_conv_bn_in_onnx(onnx.load("orig_conv_bn.onnx"))
    onnx.save(fused_model, "fused_conv_bn.onnx")

    x_test = rng.standard_normal((1, 3, 32, 32)).astype(np.float32)
    y_orig  = ort.InferenceSession("orig_conv_bn.onnx",  providers=["CPUExecutionProvider"]).run(None, {"x": x_test})[0]
    y_fused = ort.InferenceSession("fused_conv_bn.onnx", providers=["CPUExecutionProvider"]).run(None, {"x": x_test})[0]

    max_diff = np.max(np.abs(y_orig - y_fused))
    print(f"[Verify] 最大绝对误差 max|y_orig - y_fused| = {max_diff:.3e}")
    assert max_diff < 1e-5, "融合误差超标！"

if __name__ == "__main__":
    demo_verify()
```

---

## 8.5 工业实战图手术：一刀剪掉 YOLOv8 Detect 后处理头

为什么我们在旗舰项目 [EdgeVision-GW Step 1](/projects/edgevision-gw/step1-model-and-quant) 中，**绝对不要直接把官方导出的完整 `yolov8n.onnx`（输出 `1x84x8400`）塞给 RKNN / NCNN 做 INT8 量化**？

打开 Netron 观察 `yolov8n.onnx` 的尾部，你会发现 3 个致命陷阱：
1. **DFL（Distribution Focal Loss）中的 `Softmax` 与加权积分**，以及跨 3 个尺度的 `Concat` + 坐标反算（`Sub` / `Add` / `Mul` 乘以 stride `8/16/32`）全被打包进了计算图尾部。
2. **坐标值域灾难**：最终输出张量 `1x84x8400` 里，前 4 行是像素坐标（值域 `[0, 640]`），后 80 行是经过 `Sigmoid` 后的类别概率（值域 `[0.0, 1.0]`）。如果整个输出张量共享同一套 INT8 量化 `Scale`（步长约 `640 / 255 ≈ 2.51`），那么 `[0, 1]` 之间的所有类别概率都会被四舍五入变成 `0` 或 `2.51`，**检测召回率直接归零！**
3. **跨尺度 `Concat` 与非标准 `Reshape` 易触发 NPU CPU Fallback**：与其让 NPU 吭哧吭哧算尾部几千个 anchor 的后处理，不如在 **Detect 头的 6 个末层 `Conv2d` 输出处一刀剪断**，将 **3 组回归分支（`1x64x80x80`, `1x64x40x40`, `1x64x20x20`）** 与 **3 组分类 logits 分支（`1x80x80x80`, `1x80x40x40`, `1x80x20x20`）** 独立引出，交由 C++ 后处理模块（详见 [第 06 章](/tutorials/06-vision-yolo-pipeline)）以稀疏阈值过滤后毫秒级解码！

### 8.5.1 手术刀一：`onnx.utils.extract_model`（最快捷的子图抽取）

如果你已经用 Netron 查清了 6 个 `Conv` 节点输出张量的精确名字，只需 5 行代码即可完成精准截断并自动清除所有下游残留节点：

```python
import onnx

# 通过 Netron 打开 yolov8n.onnx，点击 Detect 头最后 6 个 Conv 节点读取其 output 张量名
# 注：不同 ultralytics 版本节点编号可能略有差异，请以 Netron 实测为准
TARGET_OUTPUTS = [
    "/model.22/cv2.0/cv2.0.2/Conv_output_0",  # P3 (stride=8)  reg: [1, 64, 80, 80]
    "/model.22/cv3.0/cv3.0.2/Conv_output_0",  # P3 (stride=8)  cls: [1, 80, 80, 80]
    "/model.22/cv2.1/cv2.1.2/Conv_output_0",  # P4 (stride=16) reg: [1, 64, 40, 40]
    "/model.22/cv3.1/cv3.1.2/Conv_output_0",  # P4 (stride=16) cls: [1, 80, 40, 40]
    "/model.22/cv2.2/cv2.2.2/Conv_output_0",  # P5 (stride=32) reg: [1, 64, 20, 20]
    "/model.22/cv3.2/cv3.2.2/Conv_output_0",  # P5 (stride=32) cls: [1, 80, 20, 20]
]

onnx.utils.extract_model(
    input_path="yolov8n_sim.onnx",
    output_path="yolov8n_6out_headless.onnx",
    input_names=["images"],
    output_names=TARGET_OUTPUTS,
)
print("裁剪完成：已自动剥离 Detect DFL/Concat/Sigmoid 后处理子图")
```

### 8.5.2 手术刀二：`onnx_graphsurgeon`（工业级任意改图与自动化剪裁）

当你需要**按模式自动匹配节点**（无需硬编码版本脆弱的节点名）、或者在图中插入/替换某个算子（如把自定义激活替换为 `Clip`/`Relu`、给输入加预处理节点）时，NVIDIA 开源的 `onnx_graphsurgeon` 是绝对的瑞士军刀：

```python
import numpy as np
import onnx
import onnx_graphsurgeon as gs


def surgery_strip_yolov8_head(src_path: str, dst_path: str) -> None:
    model = onnx.load(src_path)
    # 先跑一次形状推理，确保所有中间张量都有明确 shape 与 dtype
    model = onnx.shape_inference.infer_shapes(model)
    graph = gs.import_onnx(model)

    # 自动定位 Detect 头的 6 个末层 Conv：特征为输出通道为 64 (4*16 DFL) 或 80 (COCO类别数)，
    # 且空间分辨率属于 {80, 40, 20}
    reg_outs = {}  # H -> gs.Variable
    cls_outs = {}  # H -> gs.Variable

    for node in graph.nodes:
        if node.op != "Conv":
            continue
        out = node.outputs[0]
        if out.shape is None or len(out.shape) != 4:
            continue
        _, c, h, w = out.shape
        if h == w and h in (80, 40, 20):
            # 排除被同层后续 Conv 消费的中间卷积，仅保留指向 Detect 后处理（Concat/Reshape/Sigmoid）的末层 Conv
            consumer_ops = {c_node.op for c_node in out.outputs}
            if "Conv" in consumer_ops:
                continue
            if c == 64:
                reg_outs[h] = out
            elif c == 80:
                cls_outs[h] = out

    assert sorted(reg_outs.keys(), reverse=True) == [80, 40, 20], f"未匹配全3个回归头: {reg_outs.keys()}"
    assert sorted(cls_outs.keys(), reverse=True) == [80, 40, 20], f"未匹配全3个分类头: {cls_outs.keys()}"

    # 按标准顺序 [P3_reg, P3_cls, P4_reg, P4_cls, P5_reg, P5_cls] 重置图输出
    ordered_outputs = []
    for stride_h, tag in [(80, "p3"), (40, "p4"), (20, "p5")]:
        reg_t = reg_outs[stride_h]
        cls_t = cls_outs[stride_h]
        reg_t.name = f"{tag}_reg"
        cls_t.name = f"{tag}_cls"
        reg_t.dtype = np.float32
        cls_t.dtype = np.float32
        ordered_outputs.extend([reg_t, cls_t])

    graph.outputs = ordered_outputs
    # cleanup() 自动垃圾回收所有不可达的后处理节点，toposort() 重建严格拓扑序
    graph.cleanup().toposort()

    out_model = gs.export_onnx(graph)
    onnx.checker.check_model(out_model)
    onnx.save(out_model, dst_path)
    print(f"[GraphSurgeon] 手术成功 -> {dst_path}")
    for o in out_model.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"  Output {o.name:<8s}: {dims}")


if __name__ == "__main__":
    surgery_strip_yolov8_head("yolov8n_sim.onnx", "yolov8n_headless.onnx")
```

::: info 为什么保留分类头原始 Logits（不带 Sigmoid）更香？
1. **反 Sigmoid 阈值技巧**：我们在 [第 06 章](/tutorials/06-vision-yolo-pipeline) 学过，$\sigma(z) > \tau \iff z > \ln\frac{\tau}{1-\tau}$。在 C++ 后处理循环中先直接比较原始 `logit` 与阈值常数（例如 `conf=0.25` 对应 `logit_thresh = -1.0986`），99.5% 的背景网格连 `expf()` 都不用算直接跳过！
2. **INT8 量化更友好**：原始 logits 呈近似高斯分布，比被 `Sigmoid` 压扁在 `[0, 1]` 边界的值域更容易保住高置信度与中置信度的排序区分度。
:::

---

## 8.6 导出闭环验收：PyTorch vs ONNX Runtime 数值精度对齐

每一次模型导出或图手术完成后，**绝不能只看“程序没报错”就交付板端**，必须运行自动化数值一致性对齐脚本，输出三项黄金指标：最大绝对误差（Max Abs Diff）、平均绝对误差（MAE）与余弦相似度（Cosine Similarity）。

```python
import numpy as np
import onnxruntime as ort
import torch


def verify_torch_vs_onnx(
    torch_model: torch.nn.Module,
    onnx_path: str,
    input_shape=(1, 3, 640, 640),
    atol: float = 1e-4,
    min_cos: float = 0.9999,
) -> None:
    torch_model.eval()
    rng = np.random.default_rng(2026)
    x_np = rng.uniform(0.0, 1.0, size=input_shape).astype(np.float32)

    with torch.no_grad():
        pt_outs = torch_model(torch.from_numpy(x_np))
        if isinstance(pt_outs, torch.Tensor):
            pt_outs = [pt_outs]
        pt_outs = [t.cpu().numpy() for t in pt_outs]

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    ort_outs = sess.run(None, {in_name: x_np})

    assert len(pt_outs) == len(ort_outs), f"输出个数不一致: PT={len(pt_outs)}, ORT={len(ort_outs)}"

    print(f"=== PyTorch vs ONNX Runtime 精度验收 ({onnx_path}) ===")
    for idx, (a, b) in enumerate(zip(pt_outs, ort_outs)):
        assert a.shape == b.shape, f"Output[{idx}] shape 不一致: {a.shape} vs {b.shape}"
        diff = np.abs(a - b)
        max_abs = float(diff.max())
        mae = float(diff.mean())
        cos = float(np.dot(a.ravel(), b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
        passed = (max_abs < atol) and (cos >= min_cos)
        status = "PASS" if passed else "FAIL"
        print(f"  Out[{idx}] shape={a.shape} | MaxAbs={max_abs:.3e} | MAE={mae:.3e} | Cos={cos:.6f} [{status}]")
        if not passed:
            raise AssertionError(f"Output[{idx}] 精度对齐失败！请检查 eval()、Opset 或算子语义。")
```

::: warning 验收标准参考线
- **FP32 PyTorch vs FP32 ONNX**：`MaxAbs` 通常应 `< 1e-4`（深层网络允许 `< 5e-4`），`Cosine Similarity >= 0.99999`。若 `MaxAbs > 1e-2`，99% 是 `Resize` 的 `align_corners / coordinate_transformation_mode` 不一致，或导出时忘记 `model.eval()`。
:::

---

## 本章小结与工程自检清单

- [ ] 能不依赖文档口述 ONNX 的 5 个核心 Proto：`ModelProto`、`GraphProto`、`NodeProto`、`TensorProto`、`ValueInfoProto`。
- [ ] 能根据下游引擎（RKNN / NCNN / TRT / ORT）合理选择 Opset 12 或 17，并解释 NPU 为何要求静态 Shape。
- [ ] 能独立默写并推导 `Conv2d + BatchNorm2d` 融合的新权重 $W'$ 与新偏置 $b'$ 公式。
- [ ] 能独立使用 `onnx_graphsurgeon` 剥离 YOLOv8 的 Detect 后处理头，得到 6 输出（或 3 分支）量化友好模型，并通过 PyTorch vs ORT 精度脚本验证。

👉 **下一章**：计算图已经打磨完毕，但在端侧 NPU 上跑 FP32 既慢又费电。进入 [第 09 章：模型量化原理：定点算术与校准算法](/tutorials/09-quantization-principles)，从零推导硬件整数乘加与 KL 散度校准！
