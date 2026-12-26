---
title: 旗舰项目总览：EdgeLLM-Runtime Pro（Qwen4-First 端侧大模型 C++ 全栈引擎）
description: 端侧 AI 部署子站唯一旗舰项目：围绕 Qwen4-35B-A3B 架构、纯手写 C++17 Q4_0/Q4_K + Q4_0×Q8_0 (AVX2 maddubs/NEON sdot) 微内核与 Arena 内存池、现代 libllama RAII 引擎、Thinking 流式分离、GBNF 工具调用与 0x68/CRC16-Modbus 工业规约网关。
---

# 旗舰项目：`EdgeLLM-Runtime Pro`（Qwen4-First 端侧大模型 C++ 全栈引擎）

> **项目一句话定位**：本子站的**唯一旗舰实战项目**。它把「**Qwen4 架构内存精算** + **零依赖手写 C++17 `Q4_0`/`Q4_K`（含 `Q4_0×Q8_0` AVX2 `maddubs`/NEON `sdot` 整数点积与多线程行切片）微内核与 64B 对齐 Arena 内存池** + **现代 `libllama` Move-Only RAII 引擎（`lazy_mode_auto` 强制 `mmap`、双轨状态缓存，以及 `spec_type_mtp`/`mmproj_path` 校验编排字段）** + **跨边界安全 `<think>` 流式分离 + GBNF 强约束工具调用** + **`0x68`/CRC16-Modbus 工业规约网关**」融为一套 **22 个文件、零 TODO、零省略、可在 8 GB VMware Ubuntu 24.04.5 LTS 零模型快速验收** 的工业级代码仓库。

---

## 1. 为什么只做一个“全栈打穿”的旗舰项目？

相比把时间分散在“视觉小 Demo + 玩具算子 Demo + 大模型壳工程”三个割裂的小仓库里，真实企业面试官（尤其是端侧推理引擎、车载座舱、工业边缘网关岗位）更看重**一条从底层字节对齐微内核直达上层工业规约闭环的完整工程证据链**：

1. **底层算子不空谈**：不仅会调 `libllama`，更能**从零手写 `Q4_0`/`Q4_K` FP32 激活直算与 `Q4_0×Q8_0` 整数点积（x86 AVX2 `_mm256_maddubs_epi16` / ARM64 NEON `vdotq_s32`）Decode GEMV 微内核（支持多线程行切片）**及 **64B 对齐零堆分配 Arena 内存池**，亲手验证数值误差 `< 1e-4` 与四档基准的真实加速比。
2. **前沿架构不掉队**：全面以 2026 年 12 月发布的 **Qwen4** 架构为核心主线，精确建模 **Hybrid 3:1 Gated DeltaNet + QSA 稀疏注意力 + Gated Residuals (GR) + 256E-Top8 稀疏 MoE + ~20.5B PLE/Engram 静态查表（`--lazy-mode auto` SSD `mmap`）+ MTP 投机头（`--spec-type draft-mtp`）**。
3. **系统工程零暗坑**：基于现代 `ggml-org/llama.cpp` 原生 C API 封装 Move-Only RAII `EdgeLlmEngine`，实现 Linux `cpufreq` 最高频大核绑核、`llama_state_seq_get/set_data` 双轨混合状态前缀快照、协作取消与严格隔离的防 double-accept 采样链。
4. **工业落地真闭环**：用跨 Token 边界安全的 `<think>`/`</think>` 有限状态机切分推理流，用动态 GBNF 语法锁死强类型 JSON 控制指令，再通过 **`0x68` 起始字节 + 长度 + 指令码 + Payload + CRC16-Modbus 校验帧** 经 TCP 下发到模拟变电站主站，完成 ACK/NACK 校验与超时重传。

---

## 2. 2026 年 12 月 Qwen4 开源现状（诚实说明）与 8 GB VMware 验收策略

::: warning 实事求是：Qwen4 开源波次与 8 GB 虚拟机运行边界
截至 **2026 年 12 月**，阿里开源的首波 Qwen4 权重（Apache 2.0）由旗舰稀疏 MoE 模型 **`Qwen4-35B-A3B`** 领衔：
- **主干**：约 `35B` 参数 MoE 解码器（256 路由专家 Top-8 + 1 共享专家，单 Token 激活约 **3.0B–3.8B** 参数）；
- **条件记忆表**：约 **`20.5B` Per-Layer N-gram Embedding（PLE / Engram）** 静态查表（bigram/trigram 哈希查找 + 扩张深度可分离卷积）；在 `llama.cpp` 中可通过 **`--lazy-mode auto`** 停放在 SSD/磁盘页缓存（按需 `mmap`），大幅节省常驻 RAM/VRAM；
- **多模态与投机头**：约 `0.45B–2B` Vision Tower（`--mmproj`）与 **Multi-Token Prediction (MTP)** 投机头（`--spec-type draft-mtp`）；
- **层结构**：40 层 = `10 × (3 × Gated DeltaNet 线性注意力 + 1 × QSA 块级索引稀疏注意力)` + **Gated Residuals (GR)**，原生 **`1,048,576`（1M）上下文**（Transformers 类名：`Qwen4ForCausalLM` / `Qwen4ForConditionalGeneration`）；
- **轻量小尺寸 Qwen4 现状**：首波开源**尚未同步发布**官方 Dense 版本的 `0.8B / 2B / 4B / 9B`（官方已预告后续跟进紧凑型 Qwen4 稀疏 MoE 变体）。社区衍生权重（如 `AGofficial/Qwen4-9b`，见 Step 1 诚实说明）非阿里官方第一方发布，仅作可选实验与 `--model-draft` 对照。

因此，针对你本地的 **VMware Workstation + Ubuntu 24.04.5 LTS（8 GB RAM，GCC 13，CMake 3.28，Miniconda Python 3.10）**，我们设计了清晰诚实的三级验收路线：
1. **Tier A（100% 本地零模型闭环，立即可跑）**：编译时指定 `-DENABLE_LLAMA=OFF`，**不需要下载任何 GB 级权重**，直接在 8 GB VMware 内完成：
   - `mem_estimator.py` 精算 `qwen4-35b-a3b`（含 `--lazy-ple`）与 `qwen4-compact-est` 前瞻模型；
   - `bench_microkernel` 验证手写 64B Arena + `Q4_0`/`Q4_K`（含 `Q4_0×Q8_0` `maddubs`/`sdot` 整数点积）微内核数值误差与四档加速比；
   - `edgellm_cli --mode kernel-bench` 与 `edgellm_cli --mode gateway` 对接 `mock_scada_station.py` 完成 `0x68`/CRC16-Modbus TCP 协议收发、校验与超时重传验收。
2. **Tier B（可选本地 `libllama` 冒烟）**：编译 `-DENABLE_LLAMA=ON` 链接现代 `third_party/llama.cpp`，使用任意轻量本地 GGUF 测试夹具或后续发布的紧凑型 Qwen4 变体实测 `PrefixStateCache`、`ThinkingSplitter` 与 GBNF 工具调用。
3. **Tier C（满血 `Qwen4-35B-A3B` 生产验证）**：在 **24 GB VRAM 独显工作站 / 32–64 GB 统一内存 Mac / 租用云 GPU** 上，使用 `tools/prepare_qwen4_gguf.sh` 拉取 `Q4_K_M` / `UD-IQ4_XS`，开启 **`--lazy-mode auto` + `--spec-type draft-mtp` + `--mmproj`** 跑通满血 1M 上下文多模态推理与 `edgellm_cli --mode bench`。
:::

---

## 3. 四层工业架构图

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  Layer 4 · 交付与工业协议层 (Step 4 & Step 5)                                  │
│  ┌─────────────────────┐  ┌──────────────────────┐  ┌─────────────────────┐  │
│  │ edgellm_cli (5 模式) │  │ ThinkingSplitter FSM │  │ 0x68 / CRC16 网关   │  │
│  │ chat|tool|bench|    │  │ 跨边界 <think> 分离   │  │ TCP 组帧/解帧/ACK   │  │
│  │ kernel-bench|gateway│  │ & GBNF 工具白名单校验 │  │ 超时重传 <-> SCADA  │  │
│  └──────────┬──────────┘  └──────────┬───────────┘  └──────────┬──────────┘  │
├─────────────┼────────────────────────┼─────────────────────────┼─────────────┤
│  Layer 3 · 运行时控制与状态层 (Step 3 · -DENABLE_LLAMA=ON)                     │
│  ┌───────────────────────────────────┴────────────────────────────────────┐  │
│  │ EdgeLlmEngine (Move-Only RAII · libllama C API)                        │  │
│  • lazy_mode_auto: load() 内强制 use_mmap=true / use_mlock=false          │
│  • spec_type_mtp / mmproj_path: 校验级配置编排字段（原生 MTP 与多模态     │
│    目前在 Step 1 prepare_qwen4_gguf.sh 的 llama-server 路径完整执行）     │
│  • Linux cpufreq 最高频大核绑核 (pthread_setaffinity_np) + 协作取消       │
│  • PrefixStateCache (llama_state_seq_* 双轨快照 KV + DeltaNet + LRU)      │
│  • 防 double-accept 隔离采样链 (GBNF 语法链 vs 聊天惩罚链)                │
└───────────────────────────────────┬───────────────────────────────────────┘
├──────────────────────────────────────┼───────────────────────────────────────┤
│  Layer 2 · 零依赖手写算子与内存池层 (Step 2 · 8 GB VMware 零模型必过)          │
│  ┌───────────────────────────────────┴────────────────────────────────────┐  │
│  │ AlignedArena (64B 对齐线性内存池 · 热路径零 malloc)                     │  │
│  │ Q4_0 / Q4_K / Q4_0×Q8_0 微内核 (标量 <-> AVX2 maddubs <-> NEON sdot)   │  │
│  │ bench_microkernel (4 档基准 · 精度校验 < 1e-4 · 支持 --threads N)       │  │
│  └───────────────────────────────────┬───────────────────────────────────────┘
├──────────────────────────────────────┼───────────────────────────────────────┤
│  Layer 1 · 离线建模与工具链层 (Step 1 & Step 5 · Python 3.10 / Shell)          │
│  tools/mem_estimator.py (--lazy-ple) | tools/prepare_qwen4_gguf.sh           │
│  tools/mock_scada_station.py         | tools/bench_compare.py                │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## 4. 完整工程目录树（共 22 个文件，100% 零省略）

接下来 5 个 Step 将逐一交付以下 **22 个文件**。所有头文件、结构体、枚举与函数均位于命名空间 `edgellm`，跨文件 100% 严格对齐：

```text
edgellm-runtime-pro/
├── CMakeLists.txt                   # Step 5 · Modern CMake (-DENABLE_LLAMA=ON/OFF, AVX2/NEON, ASan)
├── tools/
│   ├── mem_estimator.py             # Step 1 · Qwen4-First 内存与 Active TPS 精算器 (支持 --lazy-ple)
│   ├── prepare_qwen4_gguf.sh        # Step 1 · Qwen4-35B-A3B 下载/量化 + lazy-mode/MTP/mmproj 启动脚本
│   ├── mock_scada_station.py        # Step 4 · 模拟变电站 TCP 主站（解析 0x68/CRC16 并回复 ACK/NACK）
│   └── bench_compare.py             # Step 5 · 多线程/量化档位自动压测与 Markdown 表格汇总
├── include/
│   ├── aligned_arena.hpp            # Step 2 · 64B 对齐零堆分配线性 Arena 内存池
│   ├── q4_kernel.hpp                # Step 2 · Q4_0/Q4_K/Q8_0 块结构、反量化与 SIMD/多线程 GEMV 接口
│   ├── llm_config.hpp               # Step 3 · EngineConfig（lazy_mode_auto 强制 mmap + MTP/mmproj 编排字段）
│   ├── metrics.hpp                  # Step 3 · TurnMetrics、BenchSummary 与跨平台 RSS/HWM 采样
│   ├── state_cache.hpp              # Step 3 · PrefixStateCache（KV + Gated DeltaNet 双轨快照）
│   ├── llm_engine.hpp               # Step 3 · Move-Only RAII EdgeLlmEngine 接口声明
│   ├── thinking_splitter.hpp        # Step 4 · 跨 Token 边界安全 <think>/<\/think> 流式状态机
│   ├── tool_grammar.hpp             # Step 4 · ToolRegistry、动态 GBNF、Qwen4 ChatML 与 JSON 解析
│   └── proto_0x68.hpp               # Step 4 · 0x68 规约帧、CRC16-Modbus、TCP 收发与重传接口
└── src/
    ├── q4_kernel.cpp                # Step 2 · Q4×F32 与 Q4_0×Q8_0 (AVX2 maddubs / NEON sdot) + 多线程切片
    ├── bench_microkernel.cpp        # Step 2 · 4 档微内核精度校验 (< 1e-4)、Q8 误差与加速比基准程序
    ├── state_cache.cpp              # Step 3 · llama_state_seq_get/set_data 与 FNV-1a Token 校验
    ├── llm_engine.cpp               # Step 3 · libllama 驱动、大核绑核、分块 Prefill 与协作取消
    ├── thinking_splitter.cpp        # Step 4 · 零遗漏前缀回溯缓冲与闭合后空白折叠
    ├── tool_grammar.cpp             # Step 4 · 4 个变电站工具、GBNF 生成、RFC 8259 解析与安全校验
    ├── proto_0x68.cpp               # Step 4 · 0x68 帧编解码、CRC16-Modbus 与 POSIX TCP/超时重传
    └── main.cpp                     # Step 5 · chat|tool|bench|kernel-bench|gateway 5 模式 CLI
```

---

## 5. 与站内 24 章教程的 1-to-1 依赖映射

| `EdgeLLM-Runtime Pro` 阶段 | 强依赖教程章节 | 直接复用的核心技能 |
| :--- | :--- | :--- |
| **环境与工具链底座** | [01 · 开发环境与工具链](/edge-ai/tutorials/01-env-and-toolchain)<br>[02 · 异构硬件与 Roofline 模型](/edge-ai/tutorials/02-hardware-and-roofline)<br>[03 · 面向 AI 推理的现代 C++17](/edge-ai/tutorials/03-modern-cpp-for-ai)<br>[04 · 张量内存布局与对齐](/edge-ai/tutorials/04-tensor-and-memory-layout) | Ubuntu 24.04.5 + GCC 13 + CMake 3.28、Memory-Bound 带宽估算、Move-Only RAII、64B 缓存行对齐 |
| **Step 1 · Qwen4 架构账本与精算** | [05 · CNN 算子数学](/edge-ai/tutorials/05-cnn-operators-math)<br>[06 · 视觉 YOLO 流水线](/edge-ai/tutorials/06-vision-yolo-pipeline)<br>[07 · Transformer 与端侧大模型算子](/edge-ai/tutorials/07-transformer-and-slm-math)<br>[08 · Hybrid 线性注意力与 DeltaNet](/edge-ai/tutorials/08-hybrid-linear-attention-deltanet)<br>[09 · MoE、PLE/Engram、多模态与 MTP](/edge-ai/tutorials/09-moe-engram-multimodal-mtp)<br>[10 · ONNX 与图外科手术](/edge-ai/tutorials/10-onnx-and-graph-surgery)<br>[11 · 量化原理与定点算术](/edge-ai/tutorials/11-quantization-principles)<br>[12 · 量化掉点诊断与 INT4](/edge-ai/tutorials/12-quantization-rescue-and-int4)<br>[13 · GGUF / imatrix / AWQ 与 KV 量化](/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache) | Qwen4 3:1 DeltaNet/QSA、Gated Residuals、20.5B PLE `--lazy-mode auto` 内存拆分、`Q4_K_M`/`UD-IQ4_XS` 与 KV 压缩 |
| **Step 2 · 手写 SIMD INT4 微内核** | [14 · Im2Col 与 GEMM 优化](/edge-ai/tutorials/14-im2col-and-gemm-opt)<br>[15 · SIMD（NEON 与 AVX2）](/edge-ai/tutorials/15-simd-neon-and-avx2)<br>[16 · 推理引擎内核与内存规划](/edge-ai/tutorials/16-engine-internals-memory-plan) | `Q4_0`/`Q4_K` 超块位打包解码、AVX2+FMA / NEON 水平归约、Arena 零堆分配内存池 |
| **Step 3 · `libllama` 引擎与状态缓存** | [17 · CUDA GPU 异构编程入门](/edge-ai/tutorials/17-cuda-fundamentals)<br>[18 · ORT / ncnn / TensorRT 引擎全景](/edge-ai/tutorials/18-ort-ncnn-tensorrt)<br>[19 · NPU RKNN 零拷贝](/edge-ai/tutorials/19-npu-rknn-zero-copy)<br>[20 · llama.cpp 原生 C API 与卸载](/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload)<br>[21 · 跨平台 LLM 推理引擎对比](/edge-ai/tutorials/21-cross-platform-llm-engines) | `llama_vocab` / `llama_init_from_model` / `llama_state_seq_*` 双轨快照、异构后端选型与大核绑核 |
| **Step 4 · Thinking / GBNF / `0x68` 网关** | [22 · Prefix Cache / Thinking / GBNF](/edge-ai/tutorials/22-llm-runtime-opt-and-tooling)<br>[23 · 并发流水线、工业规约与 Profiling](/edge-ai/tutorials/23-pipeline-protocol-profiling) | 跨 Token 边界状态机、GBNF 白名单语法、`0x68` 二进制帧封装、CRC16-Modbus 校验与超时重传 |
| **Step 5 · 5 模式 CLI 与 CMake 交付** | [24 · 现代 CMake、交叉编译与 ASan](/edge-ai/tutorials/24-cmake-cross-compile-delivery) | `-DENABLE_LLAMA=ON/OFF` 双模式构建、AVX2/NEON/ASan 检漏、P50/P95 压测报表与简历 STAR |

---

## 6. 初始化工程骨架（VMware Ubuntu 24.04.5 LTS）

```bash
# 1. 创建完整项目目录树
mkdir -p edgellm-runtime-pro/{tools,include,src,models,third_party,build}
cd edgellm-runtime-pro

# 2. 校验 Ubuntu 24.04.5 LTS、GCC 13 与 CMake 3.28
lsb_release -a
g++ --version
cmake --version

# 3. 可选：仅在需要 -DENABLE_LLAMA=ON 时拉取现代 ggml-org/llama.cpp
# git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
```

准备好之后，立刻进入 **[Step 1：Qwen4 架构账本、GGUF 准备与 Hybrid/MoE/PLE 内存精算器 →](/edge-ai/project/step1-qwen4-arch-and-memory)**。
