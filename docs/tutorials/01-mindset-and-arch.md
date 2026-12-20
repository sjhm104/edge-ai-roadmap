# 第 01 章：端侧硬件体系结构与 Roofline 性能模型

> **本章核心目标**：跳出“只看芯片宣传册上多少 TOPS 算力”的初级误区，从异构计算分工、片上存储层级与 **Roofline 第一性原理** 出发，学会一眼看穿任意 AI 模型在端侧芯片上的真实性能瓶颈。

---

## 一、 端侧 SoC 里的“四大兵团”是如何协同的？

打开一颗典型的端侧 AI 芯片（无论是手机上的 Apple A18 / 骁龙 8 Elite、车规级的 NVIDIA Orin / 地平线征程 6，还是边缘网关常用的 **瑞芯微 RK3588**），它都不是单一处理器，而是一座高度异构的 SoC（System on Chip）：

| 计算单元 | 微架构特征 | 擅长任务 | 不擅长任务 | 典型编程接口 |
| :--- | :--- | :--- | :--- | :--- |
| **CPU**（如 ARM Cortex-A76/A55） | 复杂分支预测、乱序执行、大容量多级 Cache + **NEON SIMD** | 逻辑控制、复杂协议栈、NMS 后处理、非规则算子兜底 | 大规模稠密矩阵乘加（功耗高、吞吐低） | C/C++、`arm_neon.h`、OpenMP |
| **GPU**（如 Mali-G610 / Jetson Ampere） | 数百至数千个 SIMT 流处理器，高并发线程束（Warp） | 通用并行算子、FP16 矩阵运算、图像前后处理着色器 | 极低功耗长时驻留、强分支跳转逻辑 | CUDA、OpenCL、Vulkan Compute |
| **NPU / DLA**（神经网络加速核） | **脉动阵列（Systolic Array）** 或大尺寸矩阵乘单元（Cube）+ 紧耦合片上 SRAM | 定点 `INT8 / INT4 / FP16` 卷积、GEMM 矩阵乘（能效比极高） | 动态 Shape、冷门自定义激活函数或复杂索引控制 | RKNN、QNN、CANN、TensorRT DLA |
| **专用硬件引擎（RGA / ISP / VPU）** | 硬化电路（ASIC） | H.264/H.265 硬解码、图像缩放裁剪、色彩空间转换（NV12→RGB） | 任何通用逻辑 | V4L2、Rockchip RGA、NVIDIA VIC |

::: tip 通信研发工程师的直觉映射
把端侧 SoC 想象成一台你熟悉的**多核工业通信网关**：
- **VPU/RGA** 就像网卡的硬件 MAC/DMA 卸载引擎；
- **NPU** 就像专职做固定长度报文加密/CRC 校验的硬件协处理器——吞吐极猛，但只认标准格式；
- 一旦模型里混入了 NPU 不认识的“畸形算子”，数据就不得不中断搬回 **CPU** 处理，再拷回 NPU——这种跨核折返搬运（Fallback）正是端侧帧率崩盘的头号元凶！
:::

---

## 二、 真正的敌人不是算力，而是“访存墙（Memory Wall）”

为什么一块标称 **6 TOPS（每秒 6 万亿次运算）** 的开发板，跑一个只有 **8 GFLOPs** 的视觉模型，理论计算时间只需 $8 \times 10^9 / (6 \times 10^{12}) \approx 1.33 \text{ ms}$，实测却要 **18 ms**？

答案藏在存储层级的功耗与带宽鸿沟里（以典型 7nm/8nm 工艺端侧芯片为例）：

- **一次 `INT8` 乘加运算**：能耗仅约 **0.2 pJ**；
- **从片上 SRAM（L1/NPU Internal Buffer，通常仅几百 KB ~ 几 MB）读 32 bit**：约 **1 ~ 5 pJ**；
- **从片外 DRAM（LPDDR4x / LPDDR5）读 32 bit**：高达 **150 ~ 640 pJ**（相差 **上千倍**！），且整颗芯片 CPU + GPU + NPU + 视频编解码器**共享同一条仅 20 ~ 50 GB/s 的内存总线**！

结论振聋发聩：**端侧 AI 优化的本质，80% 的时间不是在省乘法次数，而是在省片外 DRAM 的读写字节数！**

---

## 三、 Roofline 模型：三分钟手算任何算子的性能天花板

为了定量刻画“算力”与“带宽”谁先卡脖子，体系结构界提出了经典的 **Roofline 模型**。我们只需记住一个核心指标——**算术强度（Arithmetic Intensity, $I$）**：

$$I = \frac{\text{总计算量 (OPs)}}{\text{总片外访存量 (Bytes)}}$$

芯片本身存在一个硬件拐点（Ridge Point）：

$$I_{\text{ridge}} = \frac{\pi \text{（芯片峰值算力 OPs/s）}}{\beta \text{（内存实际有效带宽 Bytes/s）}}$$

一个算子在硬件上能达到的理论最高性能 $P$ 受限于“屋顶”的两条线：

$$P = \min(\pi, \; \beta \times I)$$

1. **当 $I < I_{\text{ridge}}$（处于斜坡区 —— 访存受限 Memory-Bound）**：计算单元大部分时间在“饿肚子”等内存数据。此时哪怕把 NPU 频率超频一倍，耗时也几乎不变！唯一出路是：**算子融合减少读写、量化压缩权重体积（FP16→INT8/INT4）、利用片上 SRAM 分块（Tiling）复用数据**。
2. **当 $I \ge I_{\text{ridge}}$（处于平顶区 —— 算力受限 Compute-Bound）**：内存带宽喂得饱计算核。此时通过 **INT8 定点化启用更高吞吐指令、剪枝或结构轻量化** 才能立竿见影地提速。

### 实战演算：普通卷积 vs Depthwise 卷积 vs 大模型逐词解码

假设芯片有效算力 $\pi = 4000 \text{ GOPs/s}$，有效内存带宽 $\beta = 25 \text{ GB/s}$，则硬件拐点 $I_{\text{ridge}} = 4000 / 25 = 160 \text{ OPs/Byte}$。

```cpp
// 让我们用一段极简 C++ 代码直观计算三种典型算子的算术强度（假设 INT8，1 Byte/元素）
#include <iostream>
#include <iomanip>

struct OpProfile {
    const char* name;
    double ops;    // 总乘加运算次数 (1 MAC = 2 OPs)
    double bytes;  // 读输入 + 读权重 + 写输出的总字节数
};

int main() {
    const double ridge = 160.0; // 芯片拐点: 160 OPs/Byte

    // 1. 常规 3x3 卷积: 输入 [1, 128, 80, 80] -> 输出 [1, 128, 80, 80]
    double h = 80, w = 80, cin = 128, cout = 128, k = 3;
    OpProfile conv3x3 {
        "常规 3x3 Conv (C=128)",
        2.0 * h * w * cin * cout * k * k,
        (h * w * cin) + (cout * cin * k * k) + (h * w * cout)
    };

    // 2. Depthwise 3x3 逐通道卷积: 输入 [1, 128, 80, 80] -> 输出 [1, 128, 80, 80]
    OpProfile dwconv3x3 {
        "Depthwise 3x3 Conv",
        2.0 * h * w * cin * k * k,
        (h * w * cin) + (cin * k * k) + (h * w * cin)
    };

    // 3. 端侧大模型 Decode 单步矩阵向量乘 (Batch=1): [1, 2048] x [2048, 2048]
    double d = 2048;
    OpProfile llm_decode {
        "LLM Decode GEMV (B=1)",
        2.0 * 1 * d * d,
        (1 * d) + (d * d) + (1 * d)
    };

    for (const auto& op : {conv3x3, dwconv3x3, llm_decode}) {
        double intensity = op.ops / op.bytes;
        std::cout << std::left << std::setw(24) << op.name
                  << " | 算术强度 I = " << std::fixed << std::setprecision(1) << std::setw(6) << intensity
                  << " OPs/B | 瓶颈判定: "
                  << (intensity < ridge ? "Memory-Bound (卡带宽!)" : "Compute-Bound (吃算力!)")
                  << "\n";
    }
    return 0;
}
```

运行这段代码你会看到震撼的真相：
- **常规 `3x3` 卷积**：$I \approx 1236 \text{ OPs/Byte} \gg 160$，妥妥的算力受限，丢给 NPU 脉动阵列效率极高；
- **Depthwise 卷积**：$I \approx 9.0 \text{ OPs/Byte} \ll 160$！这也是为什么 MobileNet 在论文里 FLOPs 极低，但在很多硬件上跑得反而不如 ResNet 快——它全卡在内存读写上了！
- **大模型 Decode 单步生成**：$I \approx 2.0 \text{ OPs/Byte}$！每从内存搬 1 字节权重只做 2 次运算，因此端侧大模型每秒能吐多少个字（Tokens/s），几乎完全取决于 **`内存带宽 ÷ 模型量化后体积`**！比如 25 GB/s 带宽跑一个 1.5 GB 的 INT4 模型，理论极限就是约 $25 / 1.5 \approx 16.6 \text{ tokens/s}$。

---

## 四、 本章动手实验清单

1. 将上方 C++ 算术强度计算器编译运行（`g++ -std=c++17 roofline_calc.cpp -o roofline && ./roofline`），再加入一个 `Element-wise Add` 算子（两个 `[1, 128, 80, 80]` 张量相加），观察它的算术强度有多低。
2. 查阅你手头笔记本 CPU 或目标开发板（如 RK3588 / Jetson Orin Nano）的内存位宽与频率，算出它的理论内存带宽 $\beta$ 与硬件拐点 $I_{\text{ridge}}$。
