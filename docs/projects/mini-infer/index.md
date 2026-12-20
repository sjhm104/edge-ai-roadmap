---
title: 旗舰项目二 · MiniInfer 推理引擎总览
---

# 旗舰项目二：`MiniInfer` — 从零手写现代 C++17 推理框架蓝图

> 调包跑通 ONNX Runtime 只能证明你会“使用引擎”；用**零第三方 AI 框架依赖**的纯 C++17 从零手写一套能够精确对齐 PyTorch 真实 ResNet-18（误差 `< 1e-5`）、内置四代进化 GEMM / INT8 定点算子、静态 Arena 内存复用规划器与 Transformer KV-Cache 的微型推理引擎，才是 C/C++ 工程师转行端侧 AI 部署最具杀伤力的简历核武器。

---

## 1. 为什么手写推理引擎是本科生/转型者的最强护城河？

在端侧 AI 部署、推理框架（TensorRT / MNN / NCNN / llama.cpp）与芯片工具链面试中，面试官最常问的底层深水区问题几乎全部指向同一件事：**“如果把黑盒引擎拆开，里面到底是怎么跑起来的？”**

- **面试官问权重加载**：你是否能手写 64 字节对齐的自定义二进制模型格式，并用 POSIX `mmap` 实现零拷贝映射？
- **面试官问算子加速**：你是否亲手写过从 `IJK` 到 `IKJ`、Cache Tiling、AVX2/NEON FMA 向量化与 OpenMP 并行的四代 GEMM，以及真实的 `int8 × int8 -> int32 -> M0 * 2^-n` 定点量化矩阵乘？
- **面试官问显存/内存优化**：你是否真正实现过基于 DAG 活跃区间分析（Liveness Analysis）的静态 Arena 内存规划器，让推理全程做到 **0 次 `malloc`/`new`**？
- **面试官问大模型部署**：你是否理解并手写过 Llama/Qwen 架构的 `RMSNorm + RoPE + Causal GQA + KV-Cache + SwiGLU` 解码单步？

`MiniInfer` 将以上所有硬核考点浓缩为约 **2,000 行工业级现代 C++17 源码**。本系列 4 篇工程手册提供**100% 完整、无任何 `TODO` 或省略**的逐文件源码：你只需按目录复制并执行两条命令，即可在任意 Windows / Linux / macOS / ARM 机器上编译运行并复现全部实验数据。

---

## 2. 系统架构全景

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 01 · 离线导出</div>
    <div class="step-title">Conv+BN 算子融合</div>
    <div class="step-desc">PyTorch ResNet-18 离线折算全部 20 组 Conv+BN，导出 64B 对齐的 <code>.minibin</code> 与黄金基准 Logits。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 02 · 张量底座</div>
    <div class="step-title">64B Tensor &amp; mmap</div>
    <div class="step-desc">支持自有对齐堆内存与外部零拷贝视图，权重文件直接通过 <code>mmap</code> 零拷贝映射至只读视图。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 03 · 算子内核</div>
    <div class="step-title">4 代 SGEMM &amp; INT8</div>
    <div class="step-desc">Im2Col 展开 + AVX2/NEON FMA 分块内核 + INT8 对称量化定点重缩放 + Transformer KV-Cache。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 04 · 图编译调度</div>
    <div class="step-title">DAG 拓扑 &amp; Arena 规划</div>
    <div class="step-desc">Kahn 拓扑排序 + 活跃期冲突检测，单块 Arena 复用中间激活张量，推理阶段零堆分配。</div>
  </div>
</div>

---

## 3. 完整工程目录结构

全项目严格遵循 **零第三方 AI 依赖**（仅依赖 C++17 标准库与可选的 OpenMP；Python 导出脚本仅用于离线生成权重与基准数据）：

```text
mini-infer/
├── CMakeLists.txt                  # 现代 CMake：自动探测 x86 AVX2 / ARM NEON 与 OpenMP
├── tools/
│   └── export_resnet18.py          # 离线融合 ResNet-18 (Conv+BN) 并导出 .minibin 与 PyTorch 基准
├── include/
│   ├── tensor.hpp                  # 64B 对齐 Tensor（支持自有内存 & Arena/mmap 非拥有视图）
│   ├── weight_loader.hpp           # .minibin 二进制解析器（POSIX mmap + Windows 对齐加载）
│   ├── gemm_kernels.hpp            # Im2Col、四代 SGEMM 与 INT8 对称定点 GEMM 接口
│   ├── operator.hpp                # Operator 基类、CNN 基础算子与 Transformer 解码算子声明
│   ├── memory_planner.hpp          # Liveness 活跃期分析 + Greedy-by-Size First-Fit 内存规划器
│   └── graph.hpp                   # ComputeGraph DAG 拓扑执行器与 ResNet-18 构图接口
├── src/
│   ├── gemm_kernels.cpp            # Im2Col、V0~V3 SGEMM (AVX2/NEON+OMP) 与 INT8 定点实现
│   ├── ops_basic.cpp               # Conv2d、MaxPool2d、AdaptiveAvgPool2d、Add、Linear、ReLU、Softmax
│   ├── ops_transformer.cpp         # RMSNorm、RoPE、KVCache、Causal GQA、SwiGLU 与完整 Decoder 层
│   ├── graph.cpp                   # Kahn 拓扑排序、静态 Arena 编译与零分配 forward 执行
│   ├── resnet18_builder.cpp        # 完整 18 层（31 节点）ResNet-18 计算图构建器
│   └── run_resnet18.cpp            # 端到端 ResNet-18 推理、精度对齐校验与 Top-5 分类展示
└── tests/
    ├── bench_gemm.cpp              # 四代 SGEMM + INT8 定点 GEMM 吞吐量与加速比基准测试
    └── test_transformer.cpp        # RMSNorm / RoPE 旋转不变性 / KV-Cache 增量等价性单元测试
```

---

## 4. `.minibin` 自定义模型二进制协议规范

为了让 C++ 端彻底摆脱 Protobuf / ONNX 解析库的重度依赖，同时满足现代 CPU 对 **64 字节 Cache Line / SIMD 对齐** 的硬件要求，我们设计了紧凑、可 `mmap` 零拷贝的 `.minibin` 二进制格式（小端序 Little-Endian）：

```text
+-----------------------------------------------------------------------+
|  FileHeader (16 Bytes, Offset 0)                                      |
|  - magic[4]       : "MINI" (ASCII)                                    |
|  - version        : uint32_t = 1                                      |
|  - num_tensors    : uint32_t (ResNet-18 融合后共 42 个张量)            |
|  - reserved       : uint32_t = 0                                      |
+-----------------------------------------------------------------------+
|  TensorEntry Table (num_tensors * 104 Bytes, Offset 16)               |
|  每条记录严格 104 字节（8 字节自然对齐，零隐式结构体填充）：             |
|  - name[64]       : char[64], '\0' 结尾的张量全名 (如 "conv1.weight")  |
|  - ndim           : uint32_t (1 ~ 4)                                  |
|  - dtype          : uint32_t (0 = FP32)                               |
|  - shape[4]       : int32_t[4] (未用维度填 0)                          |
|  - data_offset    : uint64_t (相对文件头的字节偏移，严格 64 字节对齐!)  |
|  - data_bytes     : uint64_t (numel * sizeof(float))                  |
+-----------------------------------------------------------------------+
|  Zero Padding to 64-Byte Boundary                                     |
+-----------------------------------------------------------------------+
|  Raw FP32 Payload Section (每个张量起始地址均为 64 的整数倍)            |
|  [Tensor 0 bytes] [pad->64B] [Tensor 1 bytes] [pad->64B] ...          |
+-----------------------------------------------------------------------+
```

::: tip 为什么坚持 64 字节对齐？
操作系统 `mmap` 返回的页首地址天然按 `4096` 字节对齐。只要每个张量的 `data_offset` 是 `64` 的整数倍，映射后的指针 `base_ptr + data_offset` 就必然满足 x86 AVX2（32B）、AVX-512（64B）与 ARM64 Cache Line（64B）对齐，杜绝跨缓存行裂变访问（Cache Line Split）。
:::

---

## 5. 前置教程依赖与四步实战路线

在动手编写代码前，建议结合本站点核心教程中的原理章节对照阅读：

| 实战步骤 | 核心交付件 | 对应前置教程 | 关键验收指标 |
| :--- | :--- | :--- | :--- |
| **[Step 1 · 张量与权重加载](/projects/mini-infer/step1-tensor-and-weights)** | `export_resnet18.py`、`tensor.hpp`、`weight_loader.hpp` | [03 现代 C++](/tutorials/03-modern-cpp-for-ai)、[04 Tensor 布局](/tutorials/04-tensor-and-memory-layout)、[08 图融合](/tutorials/10-onnx-and-graph-surgery) | 融合后 PyTorch 误差 `< 1e-5`；`.minibin` 42 个张量 64B 对齐 |
| **[Step 2 · 算子与四代 GEMM](/projects/mini-infer/step2-ops-and-gemm)** | `gemm_kernels.{hpp,cpp}`、`operator.hpp`、`ops_basic.cpp` | [05 CNN 算子](/tutorials/05-cnn-operators-math)、[09 量化定点](/tutorials/11-quantization-principles)、[11 GEMM 分块](/tutorials/14-im2col-and-gemm-opt)、[12 SIMD](/tutorials/15-simd-neon-and-avx2) | V3 较 V0 提速 `15x~25x`；INT8 定点量化余弦相似度 `> 0.999` |
| **[Step 3 · DAG 图与 Arena 规划](/projects/mini-infer/step3-graph-and-memory-pool)** | `memory_planner.hpp`、`graph.{hpp,cpp}`、`resnet18_builder.cpp` | [13 推理引擎内核与内存规划](/tutorials/16-engine-internals-memory-plan) | ResNet-18 激活峰值内存从 `13.12 MB` 压缩至 `3.83 MB`（省 `70.8%`，推理 0 次 `malloc`） |
| **[Step 4 · Transformer、验精与压测](/projects/mini-infer/step4-transformer-test-bench)** | `ops_transformer.cpp`、`run_resnet18.cpp`、`bench_gemm.cpp`、`test_transformer.cpp`、`CMakeLists.txt` | [07 Transformer 与 SLM](/tutorials/07-transformer-and-slm-math)、[18 现代 CMake](/tutorials/24-cmake-cross-compile-delivery) | ResNet-18 全链路对齐 PyTorch（`max_abs_err < 1e-5`）；KV-Cache 增量解码误差 `< 1e-5` |

准备好了吗？让我们从第一步开始，亲手打造 `MiniInfer` 的张量底座与离线权重融合管线。

👉 **[进入 Step 1：64 字节对齐 Tensor、ResNet-18 离线融合导出器与 mmap 权重加载器 →](/projects/mini-infer/step1-tensor-and-weights)**
