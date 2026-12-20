---
title: 两大旗舰实战项目总览与百元硬件实验室
description: 面向 C/C++ 与工业通信工程师的端侧 AI 双旗舰工程项目：EdgeVision-GW 工业边缘视觉网关与 MiniInfer 从零手写 C++17 推理引擎，附零成本 PC 到百元 NPU 硬件实验室选型指南。
---

# 两大旗舰实战项目总览与百元硬件实验室

> 简历上写 5 个 `pip install` 调包 Demo，面试官 30 秒就会划走；把 **2 个完整、可编译、有硬核压测数据的 C++17 旗舰项目** 打穿，你就能在端侧 AI 部署赛道建立碾压级护城河。

---

## 为什么「2 个深水区旗舰项目」远胜「5 个浅层 Demo」

端侧 AI 部署岗（视觉推理优化、NPU 模型部署、推理引擎研发）的面试官，每天都会看到大量同质化简历——“基于 YOLOv8 实现目标检测”、“使用 TensorRT 加速分类模型”。这类项目通常止步于跑通官方 Python 示例，一旦被追问以下问题就会立刻露馅：

- 模型 INT8 量化后 mAP 掉点超过 3%，你如何定位是哪一层激活值动态范围异常，并执行混合精度回退？
- 多核 NPU（如 RK3588 的 3 核 NPU）并发推理时，帧顺序乱序如何解决？预处理与后处理占满 CPU 瓶颈怎么压？
- 推理引擎内部到底怎么把 `Conv2d` 转成 `GEMM`？静态内存池（Arena）如何用图着色/贪心生命周期复用把峰值内存砍掉 60%？
- 工业现场断网重连、告警丢包、内存泄漏（7×24 小时跑崩）怎么用工程手段兜底？

本实战体系彻底抛弃“碎片代码片段 + 概念简述”的写法，只打磨**两大互补的完整 C++17 工业级项目**。每一行代码（头文件、源文件、Python 工具链、CMake 构建脚本、模拟主站）均 100% 完整交付、零省略，你可以直接按步骤建立目录、复制文件、在普通 PC 上零硬件编译运行，并在有开发板时一键交叉编译上板。

---

## 双旗舰项目定位对比

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">FLAGSHIP 01 · 应用与系统部署侧</div>
    <div class="step-title">EdgeVision-GW 边缘视觉推理与通信网关</div>
    <div class="step-desc">打通「模型图手术 → INT8 量化诊断 → SIMD 前后处理 → 多后端保序流水线 → 紧凑二进制告警规约」完整工业闭环。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">FLAGSHIP 02 · 推理引擎内核侧</div>
    <div class="step-title">MiniInfer 从零手写 C++17 推理引擎</div>
    <div class="step-desc">不依赖任何第三方 AI 框架，手写对齐 Tensor、mmap 权重加载、四代优化 GEMM/INT8 核、DAG 静态内存池与 Transformer 算子。</div>
  </div>
</div>

| 对比维度 | 旗舰项目一：`EdgeVision-GW` | 旗舰项目二：`MiniInfer` |
| :--- | :--- | :--- |
| **核心定位** | **端侧 AI 系统级部署与工业网关交付**（偏应用落地、NPU/CPU 吞吐压榨、协议融合） | **深度学习推理引擎底层造轮子**（偏算子内核、Cache/SIMD 优化、图调度与内存规划） |
| **解决的面试痛点** | 证明你具备**端到端工程落地能力**，且能把原有 C/C++ 与工业通信协议经验转化为复合壁垒 | 证明你**懂推理引擎黑盒内部原理**，不是只会调 API 的“调包侠”，直通中高级研发岗 |
| **覆盖技术栈** | YOLOv8 ONNX 图手术、QDQ INT8 量化诊断、AVX2/NEON SIMD、ONNX Runtime C++ / RK3588 RKNN 零拷贝、3 级保序并发流水线、CRC16 二进制 TCP 告警栈 | 64B 对齐 `Tensor`、零拷贝 `mmap` 权重格式、`Im2Col` + 4 代分块 `SGEMM` / `INT8 GEMM`、DAG 拓扑执行器、生命周期 Arena 内存复用、`RMSNorm`/`RoPE`/`KV-Cache` |
| **零硬件可运行？** | **是**（PC 上通过 ONNX Runtime CPU + 本地 Python 主站端到端闭环运行；加 `-DUSE_RKNN=ON` 直接交叉编译到 RK3588） | **是**（纯 C++17 标准库，零外部 AI 依赖，在任意 x86/ARM 机器上直接编译运行与 Benchmark） |
| **目标岗位匹配** | AI 部署工程师、嵌入式 AI 工程师、智能电力/工业视觉边缘网关研发 | 端侧推理引擎工程师、算子优化工程师、异构计算与模型压缩研发 |
| **直达实战手册** | [进入 EdgeVision-GW 完整工程手册 →](/projects/edgevision-gw/) | [进入 MiniInfer 推理引擎手册 →](/projects/mini-infer/) |

---

## 前置教程章节与实战步骤映射表

两个项目均与 [18 章核心教程](/tutorials/01-env-and-toolchain) 严格一一对应。建议按“读完对应章节 → 立刻动手敲通项目对应 Step”的节奏推进，遇到数学细节或 API 机制可随时跳回对应章节查阅：

| 实战项目与阶段 | 强依赖前置教程章节 | 你将落地的核心工程能力 |
| :--- | :--- | :--- |
| **`EdgeVision-GW` Step 1**<br>YOLOv8 图手术与 INT8 量化诊断 | [06 · 目标检测全链路](/tutorials/06-vision-yolo-pipeline)<br>[08 · ONNX 图手术](/tutorials/08-onnx-and-graph-surgery)<br>[09 · 量化原理](/tutorials/09-quantization-principles)<br>[10 · 量化掉点修复](/tutorials/10-quantization-rescue-and-int4) | 切除 Detect 尾部拼接与 DFL 算子，导出 6 路规整 4D 张量；实现逐层 Cosine / SQNR 诊断脚本，自动识别敏感节点并生成混合精度 INT8 模型 |
| **`EdgeVision-GW` Step 2**<br>双平台 SIMD 预处理与 DFL/NMS | [03 · 现代 C++17 内功](/tutorials/03-modern-cpp-for-ai)<br>[06 · YOLOv8/DFL/NMS](/tutorials/06-vision-yolo-pipeline)<br>[12 · NEON 与 AVX2](/tutorials/12-simd-neon-and-avx2) | 零 OpenCV 依赖实现双线性 Letterbox、AVX2 / ARM NEON 向量化归一化；实现支持 FP32 与 INT8 整数域阈值剪枝的极速 DFL 解码与类别感知 NMS |
| **`EdgeVision-GW` Step 3**<br>多后端引擎与三级保序流水线 | [02 · 异构硬件与 Roofline](/tutorials/02-hardware-and-roofline)<br>[15 · ORT/NCNN/TRT](/tutorials/15-ort-ncnn-tensorrt)<br>[16 · RK3588 RKNN 零拷贝](/tutorials/16-npu-rknn-zero-copy)<br>[17 · 并发流水线](/tutorials/17-pipeline-protocol-profiling) | 抽象可插拔 `IInferBackend`，同时封装 ONNX Runtime C++ 与 RKNN DMA-BUF 零拷贝；实现固定槽位 `FramePool`、多核绑核并发与严格单调帧序重排 |
| **`EdgeVision-GW` Step 4**<br>工业规约、CMake 与压测交付 | [01 · 环境与工具链](/tutorials/01-env-and-toolchain)<br>[17 · 工业规约与 Profiling](/tutorials/17-pipeline-protocol-profiling)<br>[18 · CMake/交叉编译/ASan](/tutorials/18-cmake-cross-compile-delivery) | 实现类 IEC 104 风格的 `0x68` 紧凑二进制告警协议、CRC16-Modbus 校验、非阻塞 TCP 自动重连与断网环形缓存；完成 Modern CMake、ASan 体检与 P99 延迟压测 |
| **`MiniInfer` Step 1–4**<br>从零手写 C++17 推理引擎 | [04 · Tensor 内存布局](/tutorials/04-tensor-and-memory-layout)<br>[05 · CNN 算子拆解](/tutorials/05-cnn-operators-math)<br>[07 · Transformer 与端侧大模型](/tutorials/07-transformer-and-slm-math)<br>[11 · Im2Col 与 GEMM 优化](/tutorials/11-im2col-and-gemm-opt)<br>[13 · DAG 调度与内存规划](/tutorials/13-engine-internals-memory-plan) | 从零构建完整推理内核：对齐张量、mmap 权重加载、分块微内核 GEMM、静态图内存池与端侧 SLM 解码算子 |

---

## 零成本到百元级硬件实验室选型指南

很多转型工程师容易陷入“先花几千块买高端显卡/开发板，结果吃灰”的误区。**正确的硬件投入策略是阶梯式升级**：先用现有电脑零成本跑通全部代码与算法验证，需要真机 NPU 压测时再花几百元入手一块主流国产 ARM SoC 开发板。

| 阶段与档位 | 推荐配置 | 参考预算 | 适用场景与局限 | 对应实战收益 |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 0 · 零成本起步**<br>（强烈推荐首选） | 现有 Windows 电脑 + **WSL2 (Ubuntu 22.04)** 或原生 Linux PC（支持 AVX2） | **0 元** | 完整运行 `EdgeVision-GW`（ONNX Runtime CPU 后端 + AVX2 SIMD + Mock 主站）与 `MiniInfer` 全量算子与压测；可体验交叉编译工具链，唯独无法真机跑 RKNN NPU 硬件推理 | 完成 **90% 的代码开发、精度对齐、ASan 检漏与流水线验证** |
| **Tier 1 · 百元国产 NPU 入门** | **RK3576 开发板**（4×A72 + 4×A53，6 TOPS NPU，8GB LPDDR4X） | **约 350 元** | 新一代高性价比瑞芯微平台，完整支持 `rknn-toolkit2` 生态、RGA 硬件预处理与零拷贝 API，功耗低、接口现代 | 真机验证 ARM64 交叉编译、ARM NEON SIMD 与 INT8 NPU 加速 |
| **Tier 2 · 工业黄金主力**<br>（最推荐板端交付） | **RK3588 / RK3588S 开发板**（如 Orange Pi 5 / Radxa Rock 5B，8GB RAM，**3 核 6 TOPS NPU**） | **约 500–650 元** | 工业视觉、电力巡检、边缘盒子目前市占率最高的国产 SoC；**3 核独立 NPU** 完美匹配 `EdgeVision-GW` 的 3 Worker 并发流水线，简历含金量最高 | 跑出 **120+ FPS** 多核 NPU 零拷贝压测数据、大核绑核优化与真实 `perf` 火焰图 |
| **Tier 3 · CUDA/TensorRT 进阶**<br>（按需选配） | **Jetson Orin Nano Super**（67 TOPS INT8，8GB 统一内存）或云端按小时租用 T4/L4 GPU | **约 1800–2000 元**<br>（云端约 1.5 元/时） | 面向自动驾驶、具身智能、机器人与 TensorRT / CUDA Kernel 优化岗位；若仅验证 TensorRT，优先按小时租云卡，成本不到 20 元 | 补充 CUDA 核函数与 TensorRT INT8 校准实战经验 |

::: tip 采购避坑建议
1. **内存宁选 8GB 不选 4GB**：后续在板端既要跑多路视觉推理，又可能顺手测试 1.5B–3B 端侧小模型（`llama.cpp` / `RKLLM`），8GB RAM 的余量会让你省去大量 OOM 烦恼。
2. **必配散热片与足功率电源**：RK3588 在 3 核 NPU + 4 颗 A76 大核满载压测时瞬时功耗可达 10W–12W，供电不足（5V/2A 手机头）会导致板子瞬间重启或 CPU 降频，压测数据失真；务必使用 **5V/4A 或 PD 稳定供电 + 主动散热风扇**。
3. **先把 Tier 0 跑通再买板子**：不要等快递到了才开工。立刻进入 [EdgeVision-GW 总览](/projects/edgevision-gw/)，今天就能在你的电脑上把完整的工业视觉推理网关跑起来。
:::
