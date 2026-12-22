---
title: 三大旗舰实战项目总览与百元硬件实验室
description: 面向 C/C++ 与工业通信工程师的双主线端侧 AI 三大完整项目：EdgeVision-GW 视觉网关、MiniInfer 手写推理内核、EdgeLLM-Runtime 层级 B 端侧大模型 C++ 引擎。
---

# 三大旗舰实战项目总览与硬件实验室选型

> **宁缺毋滥，零 TODO 全源码交付。**  
> 本站摒弃“只贴几段代码片段”的浅层 Demo，集中打磨 **3 个互补的工业级 C++17 旗舰项目**——每个项目均由 **5 篇完整分步工程手册** 组成，所有头文件、源文件、Python 工具、CMake 构建脚本与压测命令 100% 给出。

---

## 一、 三大旗舰项目定位与互补矩阵

| 项目 | 所属赛道 | 核心技术亮点 | 硬件要求 | 简历作用 |
| :--- | :--- | :--- | :--- | :--- |
| **[项目一 · EdgeVision-GW](/projects/edgevision-gw/)** | 端侧视觉 / NPU（稳健跳板） | YOLOv8 截断改图 · INT8 混合精度诊断 · AVX2/NEON 预处理 · ORT/RKNN 零拷贝 · 三级保序流水线 · `0x68`/CRC16 规约上报 | **0 元起步**（PC ORT）<br>可选 RK3588 上板 | **完美衔接通信协议履历**，稳拿 CV/机器人/工业视觉/芯片 SDK 面试 |
| **[项目二 · MiniInfer](/projects/mini-infer/)** | 底层推理内核（通用硬通货） | 零第三方 AI 依赖 · 64B 对齐 Tensor · `mmap` 权重加载 · 四代进化 SGEMM + INT8 定点核 · Kahn 拓扑 + Arena 内存复用 · ResNet-18 精度 `< 1e-5` | **0 元**（任意 PC 均可） | **粉碎本科学历偏见**，证明你真正吃透推理引擎内部黑盒 |
| **[项目三 · EdgeLLM-Runtime](/projects/edgellm-runtime/)** | 层级 B 端侧 LLM/VLM/MoE（前沿卡位） | `llama.cpp` 原生 C API · **Qwen3.5/Qwen4-35B-A3B/Mistral-5-Nano 内存与 TPS 精算器** · 混合状态 Prefix Cache · Thinking 动态流式分离 · GBNF 工具调用 · TTFT/TPS 压测 | **0 元**（PC 跑 `Qwen3.5-0.8B/2B/4B`）<br>大内存/多卡练 MoE 卸载 | **精准对口 2026 端侧大模型岗位**，拒绝只会调 Ollama/API 的低壁垒套壳 |

---

## 二、 对应前置教程支撑关系

- 做 **[EdgeVision-GW](/projects/edgevision-gw/)** 前，请配套精读：[CH01–03](/tutorials/01-env-and-toolchain)、[CH06](/tutorials/06-vision-yolo-pipeline)、[CH10–12](/tutorials/10-onnx-and-graph-surgery)、[CH15](/tutorials/15-simd-neon-and-avx2)、[CH18–19](/tutorials/18-ort-ncnn-tensorrt)、[CH23–24](/tutorials/23-pipeline-protocol-profiling)。
- 做 **[MiniInfer](/projects/mini-infer/)** 前，请配套精读：[CH03–05](/tutorials/03-modern-cpp-for-ai)、[CH07](/tutorials/07-transformer-and-slm-math)、[CH11](/tutorials/11-quantization-principles)、[CH14–16](/tutorials/14-im2col-and-gemm-opt)、[CH24](/tutorials/24-cmake-cross-compile-delivery)。
- 做 **[EdgeLLM-Runtime](/projects/edgellm-runtime/)** 前，请配套精读：[CH01–03](/tutorials/01-env-and-toolchain)、[CH07–09](/tutorials/07-transformer-and-slm-math)、[CH13](/tutorials/13-llm-quant-gguf-awq-kvcache)、[CH20–22](/tutorials/20-llamacpp-cpp-api-and-offload)、[CH24](/tutorials/24-cmake-cross-compile-delivery)。

---

## 三、 硬件实验室阶梯选型（兼顾视觉 NPU 与现代小模型）

| 预算档位 | 推荐配置 | 能完整跑通哪些项目 / 模型 |
| :--- | :--- | :--- |
| **Tier 0 · 0 元起步** | 现有 PC（**VMware Ubuntu 22.04** / WSL2，建议分 12–16GB RAM） | **100% 跑通全部三大项目 CPU 链路**！视觉走 ONNX Runtime，大模型跑 `Qwen3.5-0.8B / 2B / 4B`（Q4 约 0.6–3 GB）；需跑 CUDA 时切 Windows 宿主机或云 GPU |
| **Tier 1 · 350–650 元板端主力** | **RK3576 / RK3588（建议 8GB 内存版）** | `EdgeVision-GW` 三核 NPU 零拷贝压测 + `Qwen3.5-0.8B/2B/4B` ARM NEON/`RKLLM` 真机推理 |
| **Tier 2 · 1800+ 元 CUDA 进阶** | **Jetson Orin Nano Super (8GB)** 或按小时租云端 RTX 4090/L4 | 练 `TensorRT`、CUDA 核函数与 `Qwen3.5-9B` GPU 全量加速 |
| **Tier 3 · 大内存工作站（按需体验 MoE）** | 36GB–64GB+ 统一内存 Mac / 多卡工作站 / 租用高显存云机 | 实机部署 **`Qwen4-35B-A3B`**（`Q4_K_M` ~33–36 GB）与 **`Mistral-5-Nano`**（~55 GB）混合卸载与 MTP 压测 |

::: tip 采购避坑铁律
先在 **Tier 0（你现在的电脑）** 把 `MiniInfer` 和 `EdgeLLM-Runtime` + `EdgeVision-GW (ORT)` 跑出真实数据，再根据你最想投的岗位决定买 RK3588 还是租几小时云 GPU——完全不必提前花冤枉钱。
:::
