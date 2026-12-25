# 24 周端侧 AI 部署路线图与课程依赖表

> **分站策略：精简项目数量，拉满单个项目深度。**  
> 本分站专注 **端侧 AI 部署（Qwen4 混合架构 / 稀疏 MoE + 量化压缩 + 手写 SIMD 微内核 + 工业设备规约网关）**，用 **24 章严密核心教程** 集中打造 **1 个简历王牌旗舰项目：[EdgeLLM-Runtime Pro](/edge-ai/project/)**。

---

## 一、 2026 Qwen4 开源现状与架构跃迁（实事求是版）

2026 年 12 月，Qwen 团队发布 **Qwen4** 开源旗舰 **`Qwen4-35B-A3B`**（Apache 2.0）。这一代架构直接重塑了端侧部署工程师的必修知识栈：

| Qwen4 核心技术变化 | 参数与实现细节 | 对端侧 C++ 部署工程的影响 | 本分站对应章节 |
| :--- | :--- | :--- | :--- |
| **混合线性注意力**（`3:1 Gated DeltaNet + QSA`） | 40 层 = `10 × (3×DeltaNet + 1×QSA)` + `Gated Residuals` | **状态不再只有 KV Cache**！做 Prefix Caching 必须保存「固定循环状态 + 稀疏 KV」双轨快照 | [CH08 · Gated DeltaNet 与 QSA](/edge-ai/tutorials/08-hybrid-linear-attention-deltanet) |
| **细粒度稀疏 MoE** | 35B 主干，256 路由专家 Top-8 + 1 共享，**~3.0–3.8B 激活** | **总参决定容量，激活参决定 Decode 速度**，分层卸载与路由权重排布成核心考点 | [CH09 · 稀疏 MoE 与 PLE](/edge-ai/tutorials/09-moe-engram-multimodal-mtp) |
| **20.5B PLE / Engram 静态查表** | 大尺度 N-Gram 哈希查表 + 膨胀深度卷积 | `llama.cpp` 支持 **`--lazy-mode auto`** 停放于 SSD 页面缓存，显著节省活动 RAM/VRAM | [CH09](/edge-ai/tutorials/09-moe-engram-multimodal-mtp) · [CH20](/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload) |
| **原生多模态 + MTP 投机头** | 0.45–2B 视觉塔与 MTP 草稿头，原生 **1M** 上下文 | 支持 `--mmproj` 视觉输入与 **`--spec-type draft-mtp`** 多 Token 并行验证突破带宽墙 | [CH22 · MTP 与工具调用](/edge-ai/tutorials/22-llm-runtime-opt-and-tooling) |

::: info 关于 Qwen4 小尺寸紧凑版与 VMware 8 GB 虚拟机
截至 2026 年 12 月，Qwen4 首批开源主力为 **`Qwen4-35B-A3B`**，更小参数量的 Qwen4 紧凑版后续按官方节奏推出。因此在你的 **VMware Ubuntu 24.04.5 LTS（8 GB RAM）** 上，`EdgeLLM-Runtime Pro` 采用**双层零门槛验收**：
1. **无模型本地闭环**：100% 跑通 **自研 C++17 `Q4_0/Q4_K` AVX2/NEON 微内核 + Arena 基准**、**`0x68`/CRC16 模拟主站网关回环** 与 **`mem_estimator.py` 精算**；
2. **全量模型运行**：支持通过 `-DENABLE_LLAMA=ON` 挂载 `libllama` 跑本地轻量 GGUF 冒烟测试，或在 24 GB 显存/大统一内存机器上无改代码直跑 `Qwen4-35B-A3B`（`--lazy-mode auto`）。
:::

---

## 二、 24 章教程与 `EdgeLLM-Runtime Pro` 1-to-1 依赖地图

| 教学模块 | 涵盖章节 | 直接支撑的旗舰项目步骤 |
| :--- | :--- | :--- |
| **模块一 · 工程底座与硬件体系** | [CH01](/edge-ai/tutorials/01-env-and-toolchain) · [CH02](/edge-ai/tutorials/02-hardware-and-roofline) · [CH03](/edge-ai/tutorials/03-modern-cpp-for-ai) | 全项目通用环境、Roofline 模型与 C++17 RAII/对齐内功 |
| **模块二 · 视觉算子与检测链路** | [CH04](/edge-ai/tutorials/04-tensor-and-memory-layout) · [CH05](/edge-ai/tutorials/05-cnn-operators-math) · [CH06](/edge-ai/tutorials/06-vision-yolo-pipeline) | 张量排布直觉 + 多模态/具身视觉前端基础 |
| **模块三 · Qwen4 与现代小模型架构** | [CH07](/edge-ai/tutorials/07-transformer-and-slm-math) · [CH08](/edge-ai/tutorials/08-hybrid-linear-attention-deltanet) · [CH09](/edge-ai/tutorials/09-moe-engram-multimodal-mtp) | **[Step 1 · Qwen4 账本与内存精算器](/edge-ai/project/step1-qwen4-arch-and-memory)** |
| **模块四 · 计算图与全栈量化** | [CH10](/edge-ai/tutorials/10-onnx-and-graph-surgery) · [CH11](/edge-ai/tutorials/11-quantization-principles) · [CH12](/edge-ai/tutorials/12-quantization-rescue-and-int4) · [CH13](/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache) | **[Step 1](/edge-ai/project/step1-qwen4-arch-and-memory)** + **[Step 2 · Q4 微内核](/edge-ai/project/step2-simd-int4-microkernel)** |
| **模块五 · 底层算子与内核加速** | [CH14](/edge-ai/tutorials/14-im2col-and-gemm-opt) · [CH15](/edge-ai/tutorials/15-simd-neon-and-avx2) · [CH16](/edge-ai/tutorials/16-engine-internals-memory-plan) · [CH17](/edge-ai/tutorials/17-cuda-fundamentals) | **[Step 2 · AVX2/NEON Q4 微内核与 Arena](/edge-ai/project/step2-simd-int4-microkernel)** |
| **模块六 · 工业引擎与系统交付** | [CH18](/edge-ai/tutorials/18-ort-ncnn-tensorrt) · [CH19](/edge-ai/tutorials/19-npu-rknn-zero-copy) · [CH20](/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload) · [CH21](/edge-ai/tutorials/21-cross-platform-llm-engines) · [CH22](/edge-ai/tutorials/22-llm-runtime-opt-and-tooling) · [CH23](/edge-ai/tutorials/23-pipeline-protocol-profiling) · [CH24](/edge-ai/tutorials/24-cmake-cross-compile-delivery) | **[Step 3](/edge-ai/project/step3-libllama-engine-and-state)** + **[Step 4](/edge-ai/project/step4-thinking-gbnf-and-protocol)** + **[Step 5](/edge-ai/project/step5-cli-bench-cmake-and-resume)** |

---

## 三、 交互式 24 周打卡清单（独立保存）

<ProgressChecklist track="edge-ai" />

---

## 四、 进一步延伸：进入机器人与具身智能分站

完成本分站的 C++17、ONNX 图优化与量化章节后，即可零阻力切入独立的 **[机器人与具身智能分站 →](/embodied/)**，把 AI 推理能力接入 `ROS 2 Jazzy`、`SocketCAN` 与 `MuJoCo` 实时控制闭环！
