# 第 03 章：ONNX 中间表示与计算图静态优化

> **本章核心目标**：掌握算法训练框架（PyTorch）通往万千端侧硬件引擎（TensorRT / NCNN / RKNN / QNN）的唯一世界语 —— **ONNX（Open Neural Network Exchange）**，并具备手工改图、剪枝冗余分支与算子融合的硬核排障能力。

---

## 一、 为什么 ONNX 是端侧部署工程师的“协议分析仪”？

如果把端侧推理比作跨厂商电力设备互联，PyTorch `.pt` 权重就像是私有内部内存快照（夹杂大量 Python 动态控制流），而 **ONNX 就是标准化的工业规约报文（基于 Protobuf 定义的静态有向无环图 DAG）**。

一个 `.onnx` 文件在底层由四大 Protobuf 结构组成：
1. **`ModelProto`**：记录 `opset_import` 版本号（端侧部署推荐固定使用 **`opset 12 ~ 17`**，过高版本的新算子容易导致国产 NPU 工具链不兼容！）。
2. **`GraphProto`**：计算图主体，包含拓扑有序的节点列表。
3. **`NodeProto`**：单个算子（如 `op_type = "Conv"`，记录输入张量名列表 `input`、输出张量名列表 `output` 及卷积步长 `attributes`）。
4. **`TensorProto`（`initializer`）**：所有冻结的静态权重张量（卷积核 Weight、偏置 Bias）都存放在这里。

---

## 二、 PyTorch 导出端侧友好型 ONNX 的三大铁律

许多初学者导出的 ONNX 在 PC 上用 `onnxruntime` 能跑，一丢进 `rknn-toolkit2` 或 `TensorRT` 就疯狂报错，根源往往违反了以下三条铁律：

1. **端侧板卡优先固定静态 Shape（Static Shape）**：除非业务强需求动态 Batch，否则在边缘 NPU 上一律固定 `[1, 3, 640, 640]`，让离线编译器彻底放开手脚做 SRAM 分块和静态内存规划。
2. **必须切换 `model.eval()` 并用 `onnxsim` 折叠常量**：训练态的 `Dropout` 和动态获取图像尺寸的 `Shape -> Gather -> Unsqueeze -> Concat` 胶水算子链会把 NPU 计算图切得支离破碎。
3. **避开高维张量切片与奇异算子**：部分模型后处理里的五维 `Reshape [1, 3, 85, 80, 80]` 在某些老款 NPU（仅支持最高 4D 张量）上会直接编译失败，应保持在 4D 内操作。

### 标准导出、化简与精度对齐脚本

```python
import torch
import torch.nn as nn
import onnx
import onnxsim
import onnxruntime as ort
import numpy as np

class EdgeConvBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(32)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))

def export_and_verify():
    # 1. 铁律：务必开启 eval() 冻结 BN 统计量！
    model = EdgeConvBlock().eval()
    dummy_input = torch.randn(1, 3, 320, 320)

    raw_onnx = "edge_block_raw.onnx"
    sim_onnx = "edge_block_sim.onnx"

    # 2. 导出固定 Opset=13 的静态 Shape ONNX
    torch.onnx.export(
        model,
        dummy_input,
        raw_onnx,
        opset_version=13,
        input_names=["images"],
        output_names=["feat_out"],
        do_constant_folding=True,
    )

    # 3. 使用 onnx-simplifier 自动折叠胶水节点
    onnx_model = onnx.load(raw_onnx)
    model_simp, check = onnxsim.simplify(onnx_model)
    assert check, "Simplified ONNX model could not be validated!"
    onnx.save(model_simp, sim_onnx)

    # 4. 铁律：每次导出后立刻用 ONNX Runtime 与 PyTorch 原输出做数值误差校验
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    sess = ort.InferenceSession(sim_onnx, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"images": dummy_input.numpy()})[0]

    max_diff = np.max(np.abs(torch_out - ort_out))
    print(f"[Verify OK] Max absolute error: {max_diff:.2e}")
    assert max_diff < 1e-5, "Precision mismatch detected!"

if __name__ == "__main__":
    export_and_verify()
```

---

## 三、 动手手术刀：用 `onnx.helper` / `onnx_graphsurgeon` 手工改图与截断

在实际工作中，算法同事丢给你的 ONNX 模型尾部常常挂着一大串 NPU 不支持的后处理（例如 YOLOv8 的 `DFL Softmax` + 边框解码，或者自定义 Python 算子）。**不会改图的部署工程师只能干等算法同事改代码重导；会改图的工程师两分钟直接把图截断重连！**

下面演示如何不依赖原 PyTorch 训练源码，直接对任意 `.onnx` 执行**“外科截断手术”**（使用官方内置 `onnx.utils.extract_model`）：

```python
import onnx
from onnx import utils

def surgery_cut_postprocess(src_onnx_path: str, dst_onnx_path: str):
    """
    场景：在 Netron (https://netron.app) 中观察到模型尾部的解码子图导致 NPU 回退 CPU，
    我们在三个检测尺度的卷积输出张量处直接截断，将后处理移交给高性能 C++ 处理！
    """
    input_names = ["images"]
    # 在 Netron 中点击目标卷积节点查看到的三个干净 4D 输出张量名称
    new_output_names = [
        "/model.22/cv2.0/cv2.0.2/Conv_output_0",
        "/model.22/cv3.0/cv3.0.2/Conv_output_0",
        "/model.22/cv2.1/cv2.1.2/Conv_output_0",
    ]
    utils.extract_model(src_onnx_path, dst_onnx_path, input_names, new_output_names)

    cut_model = onnx.load(dst_onnx_path)
    onnx.checker.check_model(cut_model)
    print(f"成功截断子图并生成纯净 NPU 友好模型: {dst_onnx_path}")
```

### 手写 `Conv2d + BatchNorm2d` 离线算子融合验证

为了彻底吃透推理引擎图优化器（Graph Optimizer）在后台干了什么，我们自己写一段权重融合函数：

```python
import torch
import torch.nn as nn

def fuse_conv_and_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """将 Conv2d 与紧随其后的 BatchNorm2d 融合为单个带 Bias 的等效 Conv2d"""
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        groups=conv.groups,
        bias=True,
    ).requires_grad_(False)

    # 1. 计算通道缩放系数 alpha = gamma / sqrt(var + eps)
    w_conv = conv.weight.clone().view(conv.out_channels, -1)
    alpha = bn.weight / torch.sqrt(bn.eps + bn.running_var)
    w_bn = torch.diag(alpha)

    # 2. 更新融合权重 W' = diag(alpha) * W
    fused.weight.copy_(torch.mm(w_bn, w_conv).view(fused.weight.size()))

    # 3. 更新融合偏置 b' = alpha * (b_conv - mean) + beta
    b_conv = torch.zeros(conv.out_channels) if conv.bias is None else conv.bias
    b_fused = alpha * (b_conv - bn.running_mean) + bn.bias
    fused.bias.copy_(b_fused)
    return fused
```

---

## 四、 本章动手实验清单

1. 运行 `export_and_verify()` 脚本生成 `edge_block_raw.onnx` 与 `edge_block_sim.onnx`，把两个文件拖进浏览器打开的 **[Netron (https://netron.app)](https://netron.app)**，对比 `BatchNormalization` 节点是如何被自动吸收到 `Conv` 权重里的！
2. 下载官方 `yolov8n.onnx`，在 Netron 里观察尾部 `Detect` 头的复杂拓扑，尝试定位三个尺度输出层并用 `onnx.utils.extract_model` 完成一次无损截断。
