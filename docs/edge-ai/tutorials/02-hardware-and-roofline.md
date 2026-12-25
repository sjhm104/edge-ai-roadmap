---
title: 第 02 章：端侧异构硬件架构与 Roofline 性能模型
description: 深入剖析端侧 SoC 异构计算单元（CPU big.LITTLE/NEON、GPU SIMT、NPU 脉动阵列、RGA/VPU）、存储墙与 64B Cache Line，推导 Roofline 数学模型并编写 C++17 算子瓶颈分析器。
---

# 第 02 章：端侧异构硬件架构与 Roofline 性能模型

> **本章核心问题**：为什么一块标称 **6 TOPS** 的端侧 NPU，跑某些模型实际速度还不如 4 核 CPU？为什么一个模型的计算量（FLOPs）减少了一半，实测推理耗时却几乎没变？

如果你曾做过嵌入式单片机或电力采集终端，你一定习惯先看芯片手册（Datasheet）里的主频、SRAM 大小和 DMA 通道。端侧 AI 部署完全同理——**脱离硬件微架构谈模型加速，就是闭着眼睛调参**。本章将建立你的硬件性能第一性原理：**异构 SoC 架构观** + **Roofline 性能分析模型**。

---

## 2.1 端侧 SoC 异构计算全景

一颗现代边缘 AI 芯片（如瑞芯微 **RK3588**、NVIDIA **Jetson Orin Nano**、高通 **QCS8550** 或地平线 **RDK X5**）绝不是单一处理器，而是一座高度分工的**异构计算城市**。所有计算单元通常共享同一片板载 **LPDDR4X / LPDDR5 统一内存**：

```text
┌────────────────────────────────────────────────────────────────────────────┐
│                       典型端侧 AI SoC（以 RK3588 为例）                      │
│                                                                            │
│  ┌──────────────────────┐  ┌──────────────────┐  ┌──────────────────────┐  │
│  │  CPU (big.LITTLE)    │  │   GPU (Mali /    │  │   NPU (3x 脉动阵列)   │  │
│  │  4x Cortex-A76 大核   │  │   Ampere SIMT)   │  │   MAC Cube +         │  │
│  │  4x Cortex-A55 小核   │  │   海量轻量 ALU    │  │   片上高速 SRAM       │  │
│  │  128-bit NEON / sdot │  │   高并发像素/浮点  │  │   INT8/FP16 峰值6TOPS │  │
│  └──────────┬───────────┘  └────────┬─────────┘  └──────────┬───────────┘  │
│             │                       │                       │              │
│  ┌──────────┴───────────────────────┴───────────────────────┴───────────┐  │
│  │               片上高速互联总线（AXI / Coherent NoC）                   │  │
│  └──────────┬───────────────────────┬───────────────────────┬───────────┘  │
│             │                       │                       │              │
│  ┌──────────┴───────────┐  ┌────────┴─────────┐  ┌──────────┴───────────┐  │
│  │   ISP (图像信号处理)  │  │  VPU (硬编解码)   │  │  RGA (2D 图形加速)    │  │
│  │   RAW -> YUV 降噪     │  │  H.264/H.265 硬解 │  │  NV12->RGB / Resize  │  │
│  └──────────────────────┘  └──────────────────┘  └──────────────────────┘  │
│                                     │                                      │
│  ═══════════════════════ LPDDR4X / LPDDR5 统一主存 ══════════════════════  │
│                      (典型带宽：25 ~ 68 GB/s，延迟 ~100ns)                   │
└────────────────────────────────────────────────────────────────────────────┘
```

### 2.1.1 CPU：控制大脑与灵活通用计算（big.LITTLE + NEON）

- **大小核异构（big.LITTLE）**：以 RK3588 为例，包含 4 颗 **Cortex-A76 大核**（乱序执行、宽发射、64KB L1 + 512KB 私有 L2）和 4 颗 **Cortex-A55 小核**（顺序执行、极低功耗、小缓存）。
  - **部署铁律**：AI 推理线程、视觉后处理（DFL + NMS）必须通过 Linux `sched_setaffinity` / `pthread_setaffinity_np` **绑定到大核**；一旦操作系统调度器把推理线程漂移到 A55 小核，单帧延迟会瞬间飙升 3~5 倍且抖动剧烈（第 03 章亲手实现绑核）。
- **SIMD 向量引擎（ARM NEON / x86 AVX2）**：单条指令同时处理多个数据。例如 ARM64 NEON 拥有 32 个 128-bit 向量寄存器（`v0`~`v31`），一条 `fmla` 指令可同时完成 4 组 FP32 乘加（8 FLOPs）；支持 `dotprod` 扩展的核上，一条 `sdot` 可同时完成 16 组 INT8 乘加（32 OPs）。
- **擅长任务**：复杂分支控制流、网络通信协议栈（IEC 104 / Modbus / MQTT）、动态图后处理（NMS 排序）、小尺寸张量运算。

### 2.1.2 GPU：大规模吞吐引擎（SIMT / Warp）

- **架构本质**：把芯片面积的大头留给成百上千个轻量级 ALU，而不是复杂的分支预测器和大容量的 L1 Cache。
- **SIMT（单指令多线程）与 Warp**：以 NVIDIA GPU 为例，32 个线程组成一个 **Warp** 锁步执行同一条指令。通过成千上万个活跃线程快速切换来**隐藏百纳秒级的 DRAM 访存延迟**。
- **致命弱点**：**分支发散（Warp Divergence）**。如果同一个 Warp 内一半线程走 `if`，另一半走 `else`，硬件被迫串行执行两遍分支，性能瞬间腰斩。
- **擅长任务**：大尺寸稠密矩阵乘（GEMM）、大 Batch 推理、CUDA 自定义视觉核（双线性插值 + 归一化融合）。

### 2.1.3 NPU：矩阵乘专用怪兽（脉动阵列 + 片上 SRAM）

- **架构本质**：神经网络 90% 以上的算力消耗在 `Conv2d` 和 `MatMul` 上，本质都是乘累加（MAC, Multiply-Accumulate）。NPU 直接在硅片上铺设二维 **脉动阵列（Systolic Array）** 或 **Matrix Cube**（例如 32×32 或 64×64 个 INT8 MAC 单元），数据像心脏泵血一样在相邻处理单元（PE）间逐拍流动，**每读一次片上 SRAM 就复用几十次乘加**，能效比（TOPS/W）比 CPU 高出 1~2 个数量级。
- **致命弱点**：
  1. **只认规整算子**：NPU 硬件指令集极其有限，遇到 `NonMaxSuppression`、动态切片、非 4 字节对齐的 `Transpose`、`ScatterND` 等算子时，无法在 NPU 上执行，被迫**切图回退（Fallback）到 CPU**，引发“NPU → 刷 Cache → DRAM → CPU 算完 → 刷 Cache → DRAM → NPU”的灾难性乒乓搬运！
  2. **极度依赖数据排布与静态 Shape**：输入通道往往需要补齐到 16 或 32 的倍数（Alignment Padding），否则大量 MAC 阵列处于空转状态。

### 2.1.4 专用 ASIC：ISP / VPU / RGA

在做边缘视觉网关（如 `EdgeVision-GW`）时，真正拉开工业方案与玩具 Demo 差距的，往往是对专用 ASIC 的利用：
- **VPU**：硬解 1080P/4K RTSP H.264/H.265 视频流，CPU 占用率从 80% 降至 `< 5%`。
- **RGA (2D Raster Graphic Acceleration)**：直接通过 DMA 读取 VPU 解出的 NV12 帧，单步完成 **色彩空间转换（NV12→RGB）+ 缩放 + Letterbox 补灰边**，耗时 `< 1 ms`，零 CPU 参与。

| 计算单元 | 核心架构 | 强项任务 | 典型软肋 | 在 `EdgeVision-GW` 中的分工 |
| :--- | :--- | :--- | :--- | :--- |
| **CPU (大核 + NEON)** | 乱序标量 + 128b SIMD | 分支逻辑、协议栈、NMS | 稠密卷积算力有限 | 流水线调度、DFL/NMS、IEC 104 服务 |
| **GPU** | SIMT / Warp / Tensor Core | 大矩阵、多路高并发 | 功耗高、怕分支发散 | 边缘服务器（Jetson/PC）端推理 |
| **NPU** | 脉动阵列 + 片上 SRAM | 静态图 INT8 Conv/MatMul | 怕动态 Shape、冷门算子 | 嵌入式板卡（RK3588）主干推理 |
| **VPU + RGA** | 固定功能硬件流水线 | 视频硬解、NV12→RGB/Resize | 不可编程、对齐限制多 | 视频接入与零拷贝图像预处理 |

---

## 2.2 存储墙、Cache Line 与能耗真相

现代芯片设计有一个残酷的物理现实：**计算单元的增长速度（摩尔定律）远远快于主存带宽的增长速度**，这就是著名的**存储墙（Memory Wall）**。

### 2.2.1 存储层级与延迟鸿沟

| 存储层级 | 典型容量（端侧 ARM 大核） | 访问延迟 | 相对周期（@2.4GHz） | 典型带宽 |
| :--- | :--- | :--- | :--- | :--- |
| **寄存器（Register）** | 32 × 128-bit (~512 B) | ~0.4 ns | 1 cycle | TB/s 级 |
| **L1 Data Cache** | 64 KB / 核 | ~1.2 ns | 3~4 cycles | ~150+ GB/s |
| **L2 Cache** | 512 KB / 核 | ~4.5 ns | ~12 cycles | ~80 GB/s |
| **L3 / SLC 共享缓存** | 3 ~ 8 MB | ~15 ns | ~35 cycles | ~50 GB/s |
| **LPDDR4X / LPDDR5** | 4 ~ 16 GB | **80 ~ 120 ns** | **200 ~ 300 cycles** | **25 ~ 68 GB/s** |

> 换算成人类时间尺度：如果读寄存器需要 **1 秒**，读 L1 Cache 需要 **3 秒**，而去主存（DRAM）读一次数据需要足足 **5 分钟**！在这 5 分钟里，CPU 的算术单元完全在干等（Stall）。

### 2.2.2 64 字节 Cache Line 机制

CPU 永远**不会**只从主存读取 1 个字节或 1 个 `float`（4 字节）。数据在主存与各级 Cache 之间搬运的最小单位叫做 **Cache Line（缓存行）**，在绝大多数现代 x86_64 和 ARM64 处理器上，Cache Line 大小固定为 **64 Bytes**（正好装下 16 个 `float` 或 64 个 `int8_t`）。

- **连续访问（Sequential Access）**：你读 `arr[0]`，硬件顺手把 `arr[0..15]` 一次性拉进 L1 Cache，接下来的 15 次读取全部 **Cache Hit（命中）**，只需 3 个周期！
- **跨步跳跃访问（Strided Access）**：如果你的循环每次跳过 16 个以上 `float` 去读内存（比如按列遍历行主序矩阵），每次读取只用掉 64B 中的 4B，其余 60B 全被浪费——**有效带宽直接暴跌 16 倍**！

### 2.2.3 能耗墙：搬数据比做乘法贵 170 倍

斯坦福大学 Mark Horowitz 教授给出的 45nm 工艺经典能耗数据（先进制程下比值甚至更悬殊）：

- 一次 32-bit 浮点乘加（FP32 MAC）：约 **4.6 pJ**
- 一次 8-bit 整数加法（INT8 Add）：约 **0.03 pJ**
- 从 8KB 片上 SRAM 读取 64-bit：约 **10 pJ**
- 从片外 DRAM 读取 64-bit：约 **640 pJ**

**结论一目了然**：在端侧 AI 中，**减少一次 DRAM 读写所省下的时间和电量，抵得上减少上百次算术运算**。这就是为什么第 04 章要死磕内存布局、第 08 章要做算子融合、第 09 章要做 INT8/INT4 量化、第 11 章要做 Cache 分块（Tiling）。

---

## 2.3 Roofline 性能模型深度推导

2009 年，UC Berkeley 的 Samuel Williams 等人提出了计算机体系结构史上最直观的性能诊断工具——**Roofline 模型**。它只用三个参数，就能精准判断任何一个 AI 算子到底是被“算力卡死了”还是被“内存带宽卡死了”。

### 2.3.1 核心物理量定义

1. **硬件算力峰值 $\pi$（Peak Performance）**：处理器每秒最多能执行的浮点或整数运算次数，单位为 $\text{GFLOP/s}$ 或 $\text{GOPS/s}$。
   - 例如某单核 A76 主频 $2.4\text{ GHz}$，双发射 128-bit NEON FMA 单元（每周期每单元完成 $4\text{ lanes} \times 2\text{ (乘+加)} = 8\text{ FLOPs}$），则单核 FP32 理论峰值：
     $$\pi_{\text{A76, FP32}} = 2.4 \times 2 \times 8 = 38.4\text{ GFLOP/s}$$
2. **硬件访存带宽峰值 $\beta$（Peak Memory Bandwidth）**：处理器从主存 DRAM 读写数据的最大吞吐速率，单位为 $\text{GB/s}$。
   - 例如 RK3588 的 64-bit LPDDR4X-4224 理论峰值带宽约为 $33.8\text{ GB/s}$（实测有效带宽约 $20\sim25\text{ GB/s}$）。
3. **算子的算术强度 $I$（Arithmetic Intensity, AI）**：算子每从主存搬运 1 字节数据，平均能完成多少次运算：
   $$I = \frac{W\text{ (总计算量, FLOPs 或 OPs)}}{Q\text{ (总主存访存量, Bytes)}} \quad \left[\text{单位：FLOPs/Byte}\right]$$
4. **硬件脊点 / 拐点 $I_{\text{ridge}}$（Ridge Point）**：算力天花板与带宽斜坡的交点：
   $$I_{\text{ridge}} = \frac{\pi}{\beta}$$

### 2.3.2 Roofline 性能上界方程

任何算子在给定硬件上所能达到的理论最高性能 $P_{\text{attainable}}$，同时受限于硬件的算力天花板和访存带宽斜坡：

$$P_{\text{attainable}}(I) = \min\left(\pi,\; \beta \times I\right)$$

在对数坐标系下，它呈现出经典的“屋顶”形状：

```text
 性能 P (GFLOP/s)  [对数坐标]
   ▲
   │                         π (算力天花板: Compute-Bound)
 π ├───────────────────────●═══════════════════════════════════════
   │                      ╱│
   │                    ╱  │  ← 哪怕把带宽翻倍，这里也不会变快！
   │   斜率 = β       ╱    │    优化方向：SIMD、分块 GEMM、INT8、换 NPU
   │  (Memory-Bound)╱      │
   │              ╱        │
   │            ╱          │  ← 在拐点左侧，算力核心大量空转等数据！
   │          ╱            │    优化方向：算子融合、权重量化(INT4)、减少拷贝
   └────────╱──────────────┼───────────────────────────────────────►
           0            I_ridge = π / β                 算术强度 I (FLOPs/Byte)
         [Add] [LLM Decode] [DWConv]    [Std 3x3 Conv] [LLM Prefill]
```

- **当 $I < I_{\text{ridge}}$ 时（Memory-Bound，访存受限）**：性能由 $\beta \times I$ 决定。此时不管你的 CPU 主频多高、NPU 标称多少 TOPS，**硬件都在干等内存**。
- **当 $I > I_{\text{ridge}}$ 时（Compute-Bound，算力受限）**：性能逼近 $\pi$。此时内存带宽不再是瓶颈，需要靠向量化指令、寄存器分块和低比特乘加阵列来压榨算力。

---

## 2.4 四大典型 AI 算子的 Roofline 数学解剖

下面我们精确推导端侧视觉与大模型中最常见的 4 类算子的计算量 $W$、最小理论访存量 $Q$（假设理想缓存下每个输入、权重和输出只需读写主存一次）以及算术强度 $I$。统一按 FP32（每元素 4 Bytes）分析，并在 LLM 场景对比 FP16 与 INT4。

### 算子 1：标准 3×3 卷积（Standard Conv2d）

取 ResNet-18 经典中间层：`Batch=1`, $C_{\text{in}} = C_{\text{out}} = 256$, 特征图尺寸 $H = W_{\text{feat}} = 28$, 卷积核 $K = 3$, `stride=1, padding=1`。

- **计算量 $W$**（一次乘加计 2 FLOPs）：
  $$W = 2 \times C_{\text{out}} \times H \times W_{\text{feat}} \times C_{\text{in}} \times K^2 = 2 \times 256 \times 28 \times 28 \times 256 \times 9 \approx 924.8\text{ MFLOPs}$$
- **最小访存量 $Q$**（读输入 + 读权重 + 写输出，FP32 占 4 Bytes）：
  $$Q = 4 \times \left(C_{\text{in}} H W_{\text{feat}} + C_{\text{out}} C_{\text{in}} K^2 + C_{\text{out}} H W_{\text{feat}}\right)$$
  $$Q = 4 \times (200{,}704 + 589{,}824 + 200{,}704) \approx 3.96\text{ MB}$$
- **算术强度 $I$**：
  $$I = \frac{924.8 \times 10^6}{3.96 \times 10^6} \approx \mathbf{233.2\text{ FLOPs/Byte}}$$

**诊断**：极高的算术强度！因为在每个空间位置，所有 $C_{\text{in}}$ 个输入通道和 $C_{\text{out}}$ 个输出通道发生了密集的跨通道复用。在绝大多数 CPU / GPU 上属于典型的 **Compute-Bound**。

### 算子 2：深度可分离卷积中的 Depthwise 3×3 Conv2d

保持同样维度：$C_{\text{in}} = C_{\text{out}} = 256$, $H = W_{\text{feat}} = 28$, $K = 3$, `groups = 256`（每个通道只和自己对应的 1 个 $3\times 3$ 卷积核卷积，无跨通道求和）。

- **计算量 $W$**：
  $$W = 2 \times C \times H \times W_{\text{feat}} \times K^2 = 2 \times 256 \times 28 \times 28 \times 9 \approx 3.61\text{ MFLOPs}$$
- **最小访存量 $Q$**：
  $$Q = 4 \times \left(C H W_{\text{feat}} + C K^2 + C H W_{\text{feat}}\right) = 4 \times (200{,}704 + 2{,}304 + 200{,}704) \approx 1.61\text{ MB}$$
- **算术强度 $I$**：
  $$I = \frac{3.61 \times 10^6}{1.61 \times 10^6} \approx \mathbf{2.24\text{ FLOPs/Byte}}$$

**诊断**：这就是为什么 MobileNet 在论文里看起来 FLOPs 极低，但在高算力 GPU/NPU 上推理速度却往往**跑不出比例加速**的根本原因！它的算术强度暴跌了 100 倍，牢牢锁死在 **Memory-Bound** 区。

### 算子 3：逐元素残差相加（Element-wise Add）

对两个同尺寸张量 $Y = A + B$（元素总数 $N$，FP32）：

- **计算量 $W$**：$N$ 次加法 $= N\text{ FLOPs}$。
- **访存量 $Q$**：读 $A$ ($4N$) + 读 $B$ ($4N$) + 写 $Y$ ($4N$) $= 12N\text{ Bytes}$。
- **算术强度 $I$**：
  $$I = \frac{N}{12N} = \mathbf{0.083\text{ FLOPs/Byte}}$$

**诊断**：**极度 Memory-Bound**！如果 `Conv2d` → `BatchNorm` → `ReLU` → `Add` 拆成 4 个独立算子执行，中间张量要往返主存 4 趟；而把它们融合成一个 Kernel（在寄存器里顺手做完 BN、ReLU 和 Add 再写回 DRAM），就能白白省掉 75% 的主存流量！

### 算子 4：端侧大模型 LLM Decode（GEMV） vs Prefill（GEMM）

以 Qwen2.5-1.5B 中一个线性层为例：权重矩阵 $W_{\text{mat}} \in \mathbb{R}^{K \times N}$，取 $K = 1536, N = 8960$（FFN 升维层），输入矩阵 $X \in \mathbb{R}^{M \times K}$。

- **Prefill 阶段（处理提示词，假设 Prompt 长度 $M = 512$，FP16 占 2 Bytes）**：
  - $W = 2 M K N = 2 \times 512 \times 1536 \times 8960 \approx 14.09\text{ GFLOPs}$
  - $Q = 2 \times (M K + K N + M N) \approx 38.27\text{ MB}$
  - $I_{\text{prefill, FP16}} \approx \mathbf{368.2\text{ FLOPs/Byte}}$ → **典型 Compute-Bound**！
- **Decode 阶段（自回归逐 Token 生成，$M = 1$，FP16 占 2 Bytes）**：
  - $W = 2 \times 1 \times K \times N \approx 27.53\text{ MFLOPs}$
  - $Q = 2 \times (K + K N + N) \approx 27.55\text{ MB}$（权重矩阵占了 99.9%！）
  - $I_{\text{decode, FP16}} = \frac{2KN}{2KN} \approx \mathbf{1.0\text{ FLOPs/Byte}}$ → **绝对 Memory-Bound**！
- **Decode 阶段启用 INT4 权重量化（每权重仅 0.5 Bytes）**：
  - 访存量暴降 4 倍：$Q \approx 6.90\text{ MB}$，算术强度提升至 $I_{\text{decode, INT4}} \approx \mathbf{4.0\text{ OPs/Byte}}$，**吐字速度（Tokens/s）直接翻近 4 倍**！

::: tip 一句话总结大模型端侧优化的底层物理规律
端侧 LLM **Prefill（首字延迟 TTFT）拼的是算力 $\pi$**，而 **Decode（吐字速度 Tokens/s）拼的是内存带宽 $\beta$ 与权重压缩比**。
:::

---

## 2.5 实战代码：编写 C++17 Roofline 性能诊断器

下面我们编写一个完整可编译、零外部依赖的 C++17 程序 `roofline_analyzer.cpp`，用来对上述四大算子在三款典型端侧硬件平台上的极限延迟与算力利用率进行量化评估。

在 `~/workspace/edge-ai/ch02_roofline/` 下创建 `roofline_analyzer.cpp`：

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

struct HardwareSpec {
    std::string name;
    double peak_gflops;     // 峰值算力 (GFLOP/s 或 GOPS/s)
    double bandwidth_gbps;  // 有效主存带宽 (GB/s)

    double ridge_point() const { return peak_gflops / bandwidth_gbps; }
};

struct OperatorWorkload {
    std::string name;
    double flops;       // 总计算量 (FLOPs / OPs)
    double bytes;       // 总访存量 (Bytes)

    double arithmetic_intensity() const { return flops / bytes; }
};

// 构造标准 Conv2d 工作负载 (NHWC/NCHW 最小理论访存)
OperatorWorkload make_conv2d(const std::string& name, int cin, int cout,
                             int h, int w, int k, int groups, double elem_bytes) {
    double flops = 2.0 * cout * h * w * (cin / static_cast<double>(groups)) * k * k;
    double in_bytes  = static_cast<double>(cin) * h * w * elem_bytes;
    double wt_bytes  = static_cast<double>(cout) * (cin / groups) * k * k * elem_bytes;
    double out_bytes = static_cast<double>(cout) * h * w * elem_bytes;
    return {name, flops, in_bytes + wt_bytes + out_bytes};
}

// 构造 Element-wise 二元算子工作负载 (Y = A + B)
OperatorWorkload make_elemwise_add(const std::string& name, int64_t num_elems,
                                   double elem_bytes) {
    double flops = static_cast<double>(num_elems);
    double bytes = 3.0 * static_cast<double>(num_elems) * elem_bytes;  // 2 read + 1 write
    return {name, flops, bytes};
}

// 构造矩阵乘 GEMM / GEMV 工作负载: [M, K] x [K, N] -> [M, N]
OperatorWorkload make_gemm(const std::string& name, int m, int k, int n,
                           double act_bytes, double weight_bytes) {
    double flops = 2.0 * m * k * n;
    double bytes = static_cast<double>(m) * k * act_bytes +
                   static_cast<double>(k) * n * weight_bytes +
                   static_cast<double>(m) * n * act_bytes;
    return {name, flops, bytes};
}

void analyze_platform(const HardwareSpec& hw,
                      const std::vector<OperatorWorkload>& ops) {
    std::cout << "\n=========================================================================================\n";
    std::cout << "硬件平台: " << hw.name
              << " | 峰值算力 π = " << hw.peak_gflops << " GOPS/s"
              << " | 有效带宽 β = " << hw.bandwidth_gbps << " GB/s"
              << " | 脊点 I_ridge = " << std::fixed << std::setprecision(2)
              << hw.ridge_point() << " OPs/B\n";
    std::cout << "=========================================================================================\n";

    std::cout << std::left
              << std::setw(28) << "算子名称"
              << std::right
              << std::setw(10) << "MFLOPs"
              << std::setw(10) << "MB"
              << std::setw(10) << "AI(OP/B)"
              << std::setw(12) << "可达GOPS/s"
              << std::setw(10) << "利用率%"
              << std::setw(10) << "极限ms"
              << "  瓶颈判定\n";
    std::cout << "-----------------------------------------------------------------------------------------\n";

    for (const auto& op : ops) {
        double ai = op.arithmetic_intensity();
        double mem_roof = hw.bandwidth_gbps * ai;
        double attainable = std::min(hw.peak_gflops, mem_roof);
        double utilization = (attainable / hw.peak_gflops) * 100.0;
        double min_latency_ms = (op.flops / (attainable * 1e9)) * 1e3;
        std::string bound = (ai < hw.ridge_point()) ? "Memory-Bound" : "Compute-Bound";

        std::cout << std::left << std::setw(28) << op.name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(10) << (op.flops / 1e6)
                  << std::setw(10) << (op.bytes / (1024.0 * 1024.0))
                  << std::setw(10) << ai
                  << std::setw(12) << attainable
                  << std::setw(9) << utilization << "%"
                  << std::setw(10) << min_latency_ms
                  << "  " << bound << "\n";
    }
}

int main() {
    // 1. 定义三款代表性端侧硬件的有效性能参数
    std::vector<HardwareSpec> platforms = {
        {"RK3588 CPU (4xA76 FP32)",   153.6, 22.0},
        {"RK3588 NPU (INT8 3-Core)", 6000.0, 22.0},
        {"Jetson Orin Nano (FP16)",  5000.0, 60.0}
    };

    // 2. 定义 5 个典型工作负载
    std::vector<OperatorWorkload> workloads = {
        make_conv2d("Std Conv3x3 (256,28x28,FP32)",  256, 256, 28, 28, 3, 1, 4.0),
        make_conv2d("DW  Conv3x3 (256,28x28,FP32)",  256, 256, 28, 28, 3, 256, 4.0),
        make_elemwise_add("Residual Add (256,28x28,FP32)", 256 * 28 * 28, 4.0),
        make_gemm("LLM Prefill (M=512,FP16)",   512, 1536, 8960, 2.0, 2.0),
        make_gemm("LLM Decode  (M=1,  FP16)",     1, 1536, 8960, 2.0, 2.0),
        make_gemm("LLM Decode  (M=1,  INT4W)",    1, 1536, 8960, 2.0, 0.5)
    };

    for (const auto& hw : platforms) {
        analyze_platform(hw, workloads);
    }

    return 0;
}
```

### 编译与运行

```bash
mkdir -p ~/workspace/edge-ai/ch02_roofline && cd ~/workspace/edge-ai/ch02_roofline
g++ -std=c++17 -O2 roofline_analyzer.cpp -o roofline_analyzer
./roofline_analyzer
```

### 典型输出与深度解读

```text
=========================================================================================
硬件平台: RK3588 CPU (4xA76 FP32) | 峰值算力 π = 153.6 GOPS/s | 有效带宽 β = 22.0 GB/s | 脊点 I_ridge = 6.98 OPs/B
=========================================================================================
算子名称                        MFLOPs        MB   AI(OP/B)   可达GOPS/s    利用率%      极限ms  瓶颈判定
-----------------------------------------------------------------------------------------
Std Conv3x3 (256,28x28,FP32)    924.84      3.78     233.24      153.60    100.00%      6.02  Compute-Bound
DW  Conv3x3 (256,28x28,FP32)      3.61      1.54       2.24       49.25     32.06%      0.07  Memory-Bound
Residual Add (256,28x28,FP32)     0.20      2.30       0.08        1.83      1.19%      0.11  Memory-Bound
LLM Prefill (M=512,FP16)      14092.86     36.50     368.18      153.60    100.00%     91.75  Compute-Bound
LLM Decode  (M=1,  FP16)         27.53     26.27       1.00       21.98     14.31%      1.25  Memory-Bound
LLM Decode  (M=1,  INT4W)        27.53      6.58       3.99       87.73     57.12%      0.31  Memory-Bound
```

仔细看上面这张报表里藏着的三个反直觉工程真相：

1. **`Residual Add` 居然比 `DW Conv3x3` 还慢！**
   `DW Conv3x3` 有 3.61 MFLOPs，`Residual Add` 只有 0.20 MFLOPs（计算量少 18 倍），但因为 `Residual Add` 需要读两份输入 + 写一份输出（2.30 MB > 1.54 MB），它的理论极限耗时（0.11 ms）反而比 `DW Conv3x3`（0.07 ms）更长！
2. **RK3588 NPU（脊点 $I_{\text{ridge}} = 272.7$）上的惊人反差**：
   你可以观察程序输出的第二张表：即便 NPU 算力高达 6000 GOPS/s，面对 `LLM Decode (FP16)`，它的有效算力利用率只有 **0.37%**——剩下 99.63% 的脉动阵列都在发呆！
3. **INT4 权重量化的威力**：
   把权重从 FP16 压到 INT4，在 `LLM Decode` 场景下极限延迟直接从 `1.25 ms` 降到了 `0.31 ms`——这就是为什么 `llama.cpp`、`MLC-LLM` 和 `MiniInfer` 都把低比特量化视为端侧大模型的生命线。

---

## 2.6 课后实战练习

1. **算术强度推导题**：在 `roofline_analyzer.cpp` 中新增一个 **Pointwise 1×1 Conv2d**（`cin=256, cout=256, h=28, w=28, k=1, groups=1`），对比它与 `Std Conv3x3` 和 `DW Conv3x3` 在 RK3588 NPU 上的瓶颈类型。
2. **带宽实测题（预告第 04 章）**：在你的 Linux（VMware / 原生 / WSL2）上写一个 `float` 数组拷贝循环（数组大小分别设为 32 KB、512 KB 和 64 MB），用 `std::chrono::steady_clock` 测量这三种尺寸下的实际拷贝吞吐（GB/s），亲自观测数据突破 L1 Cache、L2 Cache 跌落到 DRAM 时的带宽悬崖。
3. **项目映射思考**：查阅 `EdgeVision-GW` 架构，思考如果摄像头送来的是 1080P NV12 数据，为什么我们宁愿用 RGA / SIMD 一次性把 `NV12 -> RGB + Letterbox + Normalize` 融合成一步，而不要调用 4 次独立的 OpenCV API？

---

## 本章小结

本章用硬件微架构和 Roofline 模型建立了你的性能直觉：
- 记住异构分工：**CPU 管控制与后处理、NPU/GPU 管稠密矩阵、VPU/RGA 管视音频与 2D 变换**；
- 记住核心公式：$I = W/Q$，$I_{\text{ridge}} = \pi/\beta$，$P \le \min(\pi, \beta I)$；
- 记住优化总纲：**Memory-Bound 砍访存（融合、压缩、零拷贝），Compute-Bound 提算力（SIMD、分块、量化）**。

下一章，我们将进入 C++17 语言内功修炼——如何把传统 C / 嵌入式规约代码升级为**零内存泄漏、零多余拷贝、缓存友好、支持大核绑定的现代 C++17 AI 系统代码**。
