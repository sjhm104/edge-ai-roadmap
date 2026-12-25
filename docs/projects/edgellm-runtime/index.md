---
title: 旗舰项目三总览：EdgeLLM-Runtime 层级 B 端侧大模型 C++ 推理引擎蓝图
description: 基于现代 llama.cpp 原生 C API 的纯 C++17 端侧大模型推理引擎完整工程蓝图，覆盖 Qwen3.5 0.8B/2B/4B/9B 端侧直跑、Qwen4-35B-A3B 与 Mistral-5-Nano MoE 混合卸载、Hybrid DeltaNet 状态缓存、Thinking 流式分离与 GBNF 工具调用。
---

# 旗舰项目三：`EdgeLLM-Runtime` 端侧大模型 C++ 推理引擎蓝图

> **项目一句话定位**：一个面向 **Tier-B 端侧 LLM / VLM / MoE C++ 工程化** 的 **纯 C++17 零 Python 封装推理引擎**——直接基于现代 `llama.cpp` 原生 C API（`libllama`），把「Hybrid/MoE/PLE 内存带宽精算器 + RAII 引擎与大核绑核 + KV 与 Gated DeltaNet 混合状态前缀缓存 + 跨边界安全 `<think>` 流式分离器 + GBNF 强约束电力/工业设备 Tool Calling + 自动化 TTFT/TPS 压测套件」做成一套 **零 TODO、零省略、可直接编译交付** 的工业级代码仓库。

---

## 1. 为什么在 2026 年底必须掌握纯 C++ 原生 `libllama` 集成

很多工程师跑端侧大模型时，习惯停留在 `ollama run` 或起一个 Python `transformers` / FastAPI 脚本。这类方案做个人玩具可以，但一旦进入**工业边缘网关、变电站巡检终端、车载座舱、本地隐私 AI 助手**等真实场景，就会暴露 4 个致命短板：

1. **Python 封装与 IPC 损耗**：跨进程 HTTP/JSON 序列化加上 Python GIL，会让首字延迟（TTFT）平白多出 15–80 ms，常驻 RSS 内存虚高 300–600 MB，完全无法塞进 4–8 GB 的工业边缘盒子。
2. **新架构内存估算失真**：2026 年主流端侧模型已从纯 Dense + Full Attention 全面迈向 **Hybrid 线性注意力（Gated DeltaNet / DeltaProduct）+ 稀疏注意力（QSA / DSA）+ 稀疏 MoE + 可选 PLE/Engram 静态查表**。沿用老公式“参数量 × 0.5 GB”和“纯 Full KV Cache 估算”，算出来的内存占用和 Decode TPS 上限会偏差 2–5 倍。
3. **固定长 System Prompt 重复 Prefill**：工业网关 Agent 往往携带 600–2000 Token 的系统规约、安全边界与 Tool Schema；如果每轮查询都重新做 Prefill，且不快照保存 **Gated DeltaNet 固定大小递归状态**，首字延迟会随提示词长度线性劣化。
4. **不可控的思考流与非结构化输出**：推理模型输出的 `<think>...</think>` 思考链经常被 BPE 分词器切碎在两个 Token 边界上（如 `"<th"` + `"ink>"`），而调用工业设备控制接口（如继电器分合闸、风扇调速）时，**绝不允许大模型输出哪怕一个非法 JSON 字符或幻觉参数**。

`EdgeLLM-Runtime` 专为解决上述 4 条真实工程红线而设计：它**不重复造 GGUF 算子量化轮子**（底层张量与 Kernel 交给工业界事实标准 `libllama`），而是把全部精力聚焦在**端侧部署研发岗位最稀缺的系统层与协议层工程能力**上，同时提供 `Qwen4-35B-A3B` 与 `Mistral-5-Nano` 在高内存工作站上的 `llama-server` 混合卸载实战方案。

---

## 2. 系统全局架构蓝图

整个工程分为 **离线选型与压测工具链（Python / Shell）** 与 **在线零依赖 C++17 核心引擎（`edgellm_cli`）** 两大部分：

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">OFFLINE · STEP 1</div>
    <div class="step-title">量化准备与内存精算</div>
    <div class="step-desc">通过 <code>mem_estimator.py</code> 精确核算 Core 权重、PLE/Engram 查表、Full/Sparse KV 与 DeltaNet 递归状态；使用 <code>download_and_quant.sh</code> 拉取/量化 GGUF。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">CORE · STEP 2</div>
    <div class="step-title">RAII 引擎与大核绑核</div>
    <div class="step-desc"><code>EdgeLlmEngine</code> 封装现代 <code>libllama</code> C API，Move-Only 托管模型/上下文/采样器资源；Linux 自动识别最高频大核执行 <code>pthread_setaffinity_np</code> 绑核与协作取消。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">CACHE · STEP 2</div>
    <div class="step-title">混合状态前缀快照缓存</div>
    <div class="step-desc"><code>PrefixStateCache</code> 基于 <code>llama_state_seq_*</code> 同步快照 KV Cache 与 DeltaNet 递归状态，带 LRU 容量上限与 Token 全序列校验，命中即跳过冗余 Prefill。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">CONTROL · STEP 3</div>
    <div class="step-title">流式思考分离与 GBNF 工具链</div>
    <div class="step-desc"><code>ThinkingSplitter</code> 有限状态机零失误切分跨 Token <code>&lt;think&gt;</code> 标签；<code>ToolRegistry</code> 自动生成 GBNF 语法与零依赖 JSON 解析，锁死工业设备控制指令。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">DELIVERY · STEP 4</div>
    <div class="step-title">CLI 终端、压测与 CMake 交付</div>
    <div class="step-desc"><code>edgellm_cli</code> 提供 <code>chat / tool / bench</code> 三模式与 CSV 导出；<code>bench_compare.py</code> 生成多线程/量化对比 Markdown 表格；Modern CMake 支持 AVX2/ARM64/ASan。</div>
  </div>
</div>

### 单次请求推理与状态流转图

```text
  [PromptBuilder: ChatML + enable_thinking 开关]
       ├── prefix_prompt (System Prompt + SOP + Tool Schema，固定长前缀)
       └── suffix_prompt (历史干净对话 + 本轮 User Query + <think> 控制尾缀)
                 │
                 ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │                       EdgeLlmEngine::generate                       │
  │  1. Tokenize prefix (add_special=true) & suffix (add_special=false) │
  │  2. 检查 PrefixStateCache (FNV-1a Key + Token 全等校验)              │
  │     ├── HIT  -> llama_memory_clear(true) + llama_state_seq_set_data │
  │     │           (同时恢复 KV Cache + Gated DeltaNet 递归矩阵状态)    │
  │     └── MISS -> Chunked Prefill prefix -> llama_state_seq_get_data  │
  │  3. 从 pos = prefix_tokens.size() 开始 Chunked Prefill suffix       │
  │  4. 构建 SamplerChain：                                             │
  │     ├── Tool 模式: grammar -> [top_k/top_p/temp/dist | greedy]      │
  │     └── Chat 模式: [penalties(喂入prompt)] -> top_k -> top_p -> dist│
  │  5. Decode 循环: llama_sampler_sample() -> detokenize -> callback() │
  └─────────────────────────────────────────────────────────────────────┘
                 │
        ┌────────┴────────────────────────────┐
        ▼                                     ▼
  [chat / bench 模式]                    [tool 模式]
  ThinkingSplitter 跨边界状态机          GBNF 语法约束 100% 合法 JSON
   ├── on_thinking() 暗青色实时流式打印   ├── parse_tool_call_json()
   └── on_answer()   正文实时流式打印     └── ToolRegistry::dispatch()
        │                                     └── 模拟变电站/边缘网关执行
        ▼
  [TurnMetrics: TTFT / Prefill TPS / Decode TPS / RSS / HWM / HIT]
```

---

## 3. 2026 年底主流端侧与工作站模型选型矩阵

本引擎围绕 **“笔记本/边缘板直跑 Tier-B Dense Hybrid + 高内存工作站混合卸载 MoE”** 双层布局设计。下表汇总了 2026 年底工程实践中最具代表性的 7 个开源模型架构与实操部署定位：

| 模型名称 | 架构特征 | 总参数 / 激活参数 | 层数与注意力配比 | 词表 / 原生上下文 | `Q4_K_M` 预估权重内存 | 典型硬件与本引擎运行方式 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen3.5-0.8B`** | Dense Hybrid（3:1 DeltaNet） | 0.8B / 0.8B | 24L（18 Linear + 6 Full） | 248K / 262K | ~0.5 GB | **RK3588 / 树莓派 / 4GB 边缘盒**：`edgellm_cli` 纯 CPU 实时直跑 |
| **`Qwen3.5-2B`** | Dense Hybrid（3:1 DeltaNet） | 2.0B / 2.0B | 24L（18 Linear + 6 Full） | 248K / 262K | ~1.2 GB | **8GB 边缘板 / 轻量笔记本**：`edgellm_cli` 主力验证与 Tool Calling 模型 |
| **`Qwen3.5-4B`** | Dense Hybrid（3:1 DeltaNet） | 4.0B / 4.0B | 32L（24 Linear + 8 Full） | 248K / 262K | ~2.4 GB | **16GB 笔记本 / 6GB 独显**：本地编码与复杂多轮工业问答主力 |
| **`Qwen3.5-9B`** | Dense Hybrid（3:1 DeltaNet） | 9.0B / 9.0B | 32L（24 Linear + 8 Full） | 248K / 262K | ~5.5 GB | **8–12GB 独显 / 16–32GB Mac M 系列**：高质量本地 Reasoning 旗舰 |
| **`Ministral`（3B/8B 级）** | Dense / 滑动或标准 GQA | 3B–8B 全激活 | 纯注意力经典紧凑结构 | 128K–256K | ~1.9–5.0 GB | **传统 GQA 对照组**：适合与 `Qwen3.5` 对比 KV Cache 膨胀差异 |
| **`Qwen4-35B-A3B`** | Sparse MoE + 3:1 DeltaNet/QSA + 独立 ~20B n-gram/Engram 表 | 核心 35B（+ ~20B 查表 + ~2B MTP）/ **激活 ~3B** | 40L（30 DeltaNet + 10 QSA）；256 专家选 Top-8 + 1 共享 | 248K / 1M | 核心 ~21 GB（+ 查表另计） | **24GB VRAM + 64GB RAM 工作站**：`llama-server` + `-ot "ffn_.*_exps=CPU"` 专家卸载 |
| **`Mistral-5-Nano`**<br>（代号 *NemoChonk*） | Shortcut Latent MoE + DeltaProduct + Sparse MQA（**无 PLE/Engram 表**） | **95.2B / 激活 6.7B**（~7.0%） | 72L（32 DeltaProduct + 8 Sparse MQA + 28 MoE + 4 Dense）；512 专家选 Top-10 | 262K / 1M | ~58 GB（`Q4_K_M`） | **96–128GB 统一内存 Mac / 双通道 DDR5 工作站**：`llama-server` 混合卸载高速服务 |

::: tip 架构真相提醒：不要混淆 `Qwen4` 的 n-gram 查表与 `Mistral-5-Nano`
2026 年底业界常把 **PLE（Per-Layer Embeddings）** 与 **Engram（基于 Hash 的静态 n-gram 条件记忆查表）** 混为一谈。工程实测中必须区分清楚：
- **`Qwen4-35B-A3B`** 确实在主干之外携带了一张约 **20B 参数的 n-gram 静态查表**（第 2 层接入），部署时可单独量化或驻留在主机内存/高速 NVMe 页缓存中，避免挤占宝贵显存；
- **`Mistral-5-Nano`**（95.2B 总参 / 6.7B 激活）**不包含任何 n-gram/Engram/PLE 查表张量**，它完全依靠 **Shortcut Latent MoE（768 潜空间维度）** 与 **Gated DeltaProduct** 递归层压缩活跃带宽。Step 1 的 `mem_estimator.py` 会把这两类模型精确分开建模！
:::

---

## 4. 完整工程目录结构

接下来的 4 个 Step 会逐一交付以下**全部 15 个文件**。所有 `#include`、结构体字段、枚举类型与函数签名在全仓库内 100% 严丝合缝对齐：

```text
edgellm-runtime/
├── CMakeLists.txt                   # Step 4 · Modern CMake (-DLLAMA_CPP_DIR、AVX2/ARM64 DotProd、ASan)
├── tools/
│   ├── mem_estimator.py             # Step 1 · Hybrid/MoE/PLE/DeltaNet 内存与 Active TPS 带宽精算器
│   ├── download_and_quant.sh        # Step 1 · Qwen3.5 拉取/量化脚本 + Qwen4/Mistral-5-Nano 卸载模板
│   └── bench_compare.py             # Step 4 · 多线程/量化档位自动化压测与 README Markdown 表格生成
├── include/
│   ├── llm_config.hpp               # Step 2 · EngineConfig、SamplingParams、GenerateOptions 与枚举
│   ├── metrics.hpp                  # Step 2 · TurnMetrics、BenchSummary、跨平台 RSS 峰值采集与分位数
│   ├── state_cache.hpp              # Step 2 · PrefixStateCache（KV + DeltaNet 状态快照与 LRU 淘汰）
│   ├── thinking_splitter.hpp        # Step 3 · 跨 Token 边界安全的 <think>...</think> 流式状态机
│   ├── tool_grammar.hpp             # Step 3 · 工业网关 ToolRegistry、GBNF 生成器、ChatML 模板与解析
│   └── llm_engine.hpp               # Step 2 · Move-Only RAII EdgeLlmEngine 完整接口声明
└── src/
    ├── state_cache.cpp              # Step 2 · llama_state_seq_get/set_data 与 FNV-1a Token 校验实现
    ├── llm_engine.cpp               # Step 2 · libllama 完整驱动、大核绑核、分块 Prefill 与协作取消
    ├── thinking_splitter.cpp        # Step 3 · 零遗漏标签前缀回溯缓冲与空白折叠实现
    ├── tool_grammar.cpp             # Step 3 · 4 个电力网关工具、GBNF 生成、零依赖 JSON 解析与执行
    └── main.cpp                     # Step 4 · chat / tool / bench 三模式 CLI 与 CSV 导出
```

---

## 5. 与核心教程的依赖映射表

开始编码前，如遇到算子数学、量化块格式、带宽瓶颈或 CMake 交叉编译细节，可按需回查站内对应章节：

| `EdgeLLM-Runtime` 阶段 | 强依赖前置教程 | 复用的关键知识点 |
| :--- | :--- | :--- |
| **Step 1 · 模型量化与内存带宽精算** | [02 · 异构硬件与 Roofline 模型](/tutorials/02-hardware-and-roofline)<br>[07 · Transformer 与端侧大模型算子](/tutorials/07-transformer-and-slm-math)<br>[11 · 量化原理与定点算术](/tutorials/11-quantization-principles)<br>[12 · 量化掉点诊断与混合精度](/tutorials/12-quantization-rescue-and-int4)<br>[13 · GGUF / imatrix / AWQ 与 KV 量化](/tutorials/13-llm-quant-gguf-awq-kvcache) | Memory-Bound Roofline 带宽上限推导、`Q4_K_M` 超块位宽开销、KV Cache 字节公式与 GQA/量化 KV 压缩 |
| **Step 2 · C++17 `libllama` 引擎与状态缓存** | [03 · 面向 AI 推理的现代 C++17](/tutorials/03-modern-cpp-for-ai)<br>[04 · 张量内存布局](/tutorials/04-tensor-and-memory-layout)<br>[16 · 推理引擎内核与内存规划](/tutorials/16-engine-internals-memory-plan)<br>[18 · 主流视觉引擎全景](/tutorials/18-ort-ncnn-tensorrt)<br>[20 · llama.cpp 原生 C API 与卸载](/tutorials/20-llamacpp-cpp-api-and-offload) | Move-Only RAII、自定义 Deleter 托管 C 句柄、无锁取消标志 `std::atomic` 与缓存亲和绑核 |
| **Step 3 · Thinking 分离、GBNF 与工具调用** | [03 · 面向 AI 推理的现代 C++17](/tutorials/03-modern-cpp-for-ai)<br>[22 · Prefix Cache / Thinking / GBNF](/tutorials/22-llm-runtime-opt-and-tooling)<br>[23 · 并发流水线、工业规约与 Profiling](/tutorials/23-pipeline-protocol-profiling) | 有限状态机解析（类比电力规约帧同步防半包/粘包）、强类型参数范围校验与确定性执行 |
| **Step 4 · CLI、自动化压测与 CMake 交付** | [01 · 开发环境与工具链](/tutorials/01-env-and-toolchain)<br>[17 · CUDA GPU 异构编程入门](/tutorials/17-cuda-fundamentals)<br>[24 · 现代 CMake、交叉编译与 ASan](/tutorials/24-cmake-cross-compile-delivery) | Modern CMake 目标依赖、ARM64 `dotprod/fp16` 编译开关、ASan 内存检漏与 P50/P95 延迟统计 |

---

## 6. 工作目录初始化与前置检查

在本地（VMware Ubuntu 24.04.5 LTS、原生 Linux、WSL2 或 macOS）执行以下命令创建工程骨架并检查工具链：

```bash
# 1. 创建完整项目目录结构
mkdir -p edgellm-runtime/{tools,include,src,models,third_party,build}
cd edgellm-runtime

# 2. 检查 C++17 编译器、CMake 与 Python 3
g++ --version
cmake --version
python3 --version

# 3. 克隆现代 llama.cpp（供 Step 1 量化工具与 Step 4 CMake 源码集成使用）
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
```

::: info `llama.cpp` C API 版本对齐说明
本手册全部 C++ 代码严格遵循现代 `ggml-org/llama.cpp`（`llama_vocab` 独立句柄、`llama_init_from_model`、`llama_memory_clear`、`llama_flash_attn_type`、`llama_sampler_chain_*`、`llama_state_seq_get_data/set_data`）C API 规范。若你使用极旧版本快照，Step 4 的“API 对齐排查清单”给出了精确的 1-to-1 符号替换对照表。
:::

环境就绪后，立刻进入 **[Step 1：模型选型、GGUF 量化准备与 Hybrid/MoE 内存带宽精算器 →](/projects/edgellm-runtime/step1-model-quant-and-memory)**。
