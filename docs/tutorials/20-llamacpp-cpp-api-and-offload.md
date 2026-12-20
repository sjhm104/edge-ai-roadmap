---
title: 第 20 章：llama.cpp 原生 C/C++ API、混合架构与 MoE CPU/GPU 卸载调优
description: 深入解析 Tier-B C++ 工程直连 libllama 的核心价值、ggml 全平台 CMake 编译矩阵（CUDA/Vulkan/Metal/KleidiAI）、现代 C API 生命周期、Qwen3.5/Qwen4-35B-A3B/Mistral-5-Nano 混合架构与 MoE 精细化 tensor_buft_overrides 卸载、P-core 线程绑核铁律、CLI 与 llama-bench 调优矩阵，以及完整可编译 C++17 RAII 流式推理器。
---

# 第 20 章：`llama.cpp` 原生 C/C++ API、混合架构与 MoE CPU/GPU 卸载调优

> **本章工程定位**：对于 C/C++ 与工业/电力通信协议工程师而言，真正能写进简历、扛住 7×24 小时无人值守现场验收的端侧大模型能力，不是在终端敲一行 `ollama run`，而是把 `libllama` 静态或动态链接进你的 C++17/20 宿主进程，精确掌控每一兆显存与内存、每一个 CPU 物理大核、以及每一个 Token 的采样与中断边界。
>
> **前置知识衔接**：[第 02 章：硬件拓扑与 Roofline 模型](/tutorials/02-hardware-and-roofline) · [第 03 章：AI 工程师的现代 C++](/tutorials/03-modern-cpp-for-ai) · [第 07 章：Transformer 与端侧大模型算子全景](/tutorials/07-transformer-and-slm-math)

---

## 20.1 为什么 Tier-B 工程师必须直连 `libllama`，而不是套壳 Ollama 或 Python？

在原型验证阶段，`ollama`、`llama-server`（HTTP）或 Python `llama-cpp-python` 非常方便；但一旦进入**工业边缘网关、电力智能终端、车载座舱、嵌入式上位机或桌面离线客户端**等生产交付场景，套壳方案会立刻暴露出五大致命短板：

| 工程维度 | 套壳 Ollama / Python 子进程 | 原生 C/C++ 直连 `libllama` |
| :--- | :--- | :--- |
| **时延与抖动** | HTTP/JSON 序列化 + 进程间回环拷贝 + GC 停顿，小模型首字抖动增加 `3–15 ms` | 同进程直接传 Token ID 指针与零拷贝回调，延迟完全确定 |
| **内存与显存可控性** | 后台常驻守护进程自动缓存/驱逐模型，`RSS` 与 `VRAM` 峰值难与主控进程统一规划 | 显式控制 `use_mmap`、`use_mlock`、`n_ctx`、`n_ubatch`、`type_k/v` 与 `tensor_buft_overrides` |
| **交付体量与交叉编译** | 需捆绑 Go/Python 运行时与额外服务，受限于 systemd/防火墙端口策略 | 单一静态/动态链接库（数 MB），可直接接入 `CMake` 交叉编译进 Yocto / Buildroot / ARM64 镜像 |
| **故障隔离与实时抢占** | 子进程挂死或端口冲突时，状态恢复链路长、难做逐 Token 硬超时中断 | 每次 `llama_decode` 返回后可立刻检查 `std::atomic<bool>` 取消标志与看门狗，安全抢占 |
| **底层能力开放度** | 很难精细控制 Hybrid Recurrent State 快照、自定义 Sampler 链、逐层张量设备映射 | 直接调用 `llama_state_seq_*`、`llama_sampler_init_grammar`、`tensor_buft_overrides` 全部原生能力 |

> **工业通信场景类比**：在电力规约主机（如 `IEC 61850` / `IEC 104` / `Modbus TCP` 网关）中，你绝不会把保护告警解析任务通过本机 HTTP 发给一个带 GC 的脚本服务；端侧 SLM 作为告警摘要、检修问答或指令翻译引擎，同样应当以受控的 C++ 模块形态嵌入状态机与看门狗体系之内。

---

## 20.2 `llama.cpp` / `ggml` 编译矩阵与 CMake 关键开关

现代 `llama.cpp` 已将张量计算引擎彻底解耦为独立的 **`ggml` 后端调度层**。编译时通过 `-DGGML_*` 选项按目标硬件裁剪后端，切忌把所有不需要的工具链和示例全编进去。

### 20.2.1 核心 CMake 开关速查表

| CMake 选项 | 作用与工程取舍 | 典型适用场景 |
| :--- | :--- | :--- |
| `-DGGML_CUDA=ON` | 启用 NVIDIA CUDA + Tensor Core kernel（可配 `-DCMAKE_CUDA_ARCHITECTURES="87;89;120"` 加速编译并覆盖 Orin/RTX40/50） | 独立 N 卡工作站、Jetson Orin |
| `-DGGML_VULKAN=ON` | 启用跨厂商 Vulkan GPU 加速（支持 Intel Arc、AMD RDNA/核显、部分移动端 GPU，无需庞大 ROCm/oneAPI） | Windows/Linux AI PC、混插显卡 |
| `-DGGML_METAL=ON` | 启用 Apple Metal 统一内存后端（macOS 默认开启，可配合 `-DGGML_METAL_EMBED_LIBRARY=ON` 打包着色器） | Mac M 系列笔记本 / Mac Studio |
| `-DGGML_NATIVE=ON` | 按**编译宿主机** CPU 指令集自动开启 `-march=native`（如 `AVX2` / `AVX-512` / `BF16`） | **仅限本机编译本机运行！** 严禁用于异机分发或交叉编译 |
| `-DGGML_CPU_KLEIDIAI=ON` | 集成 Arm **KleidiAI** 高性能微内核（针对 `I8MM` / `DotProd` / `SME2` 加速 `Q4_0` / `Q8_0` 矩阵乘） | 现代 ARM64 服务器、旗舰手机、新世代边缘 SoC |
| `-DGGML_OPENMP=ON` | 启用 OpenMP 线程并行（默认通常开启；在无 `libgomp` 的极简嵌入式工具链或需自管线程时可设 `OFF`） | Linux/Windows 通用构建 |
| `-DBUILD_SHARED_LIBS=OFF` | 静态链接 `libllama.a` / `libggml.a`，消除目标板 `.so` 路径漂移 | 工业单二进制固件交付 |
| `-DLLAMA_CURL=OFF` | 禁用 `libcurl` 在线拉模型依赖（离线部署必关，显著减少交叉编译外部库体积） | 离线工控机 / 嵌入式板卡 |
| `-DLLAMA_BUILD_TESTS=OFF` | 跳过单元测试编译；可按需配 `-DLLAMA_BUILD_EXAMPLES=OFF` 加速 CI | 集成进业务主工程 |

### 20.2.2 四大目标平台标准构建命令

#### 1. Linux x86_64 + NVIDIA CUDA（工作站 / Jetson）

```bash
cmake -B build-cuda -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_ARCHITECTURES="89;120" \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-cuda -j"$(nproc)" --target llama-cli llama-bench llama-server
```

> 提示：若部署到 **Jetson Orin**（Ampere SM 87），将 `CMAKE_CUDA_ARCHITECTURES` 设为 `"87"`；若跨机器分发 x86 二进制，请关闭 `GGML_NATIVE=OFF` 并显式控制 `-DGGML_AVX2=ON` 等基线指令集（避免在旧工控机上触发 `SIGILL` 非法指令崩溃）。

#### 2. Windows / Linux AI PC（跨厂商 Vulkan）

```bash
cmake -B build-vulkan -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_VULKAN=ON \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-vulkan --config Release -j 8
```

#### 3. macOS Apple Silicon（Metal 统一内存）

```bash
cmake -B build-metal -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON \
  -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_CPU_KLEIDIAI=ON \
  -DLLAMA_CURL=OFF
cmake --build build-metal -j"$(sysctl -n hw.ncpu)"
```

#### 4. ARM64 嵌入式 Linux（RK3588 Cortex-A76/A55 与 KleidiAI）

```bash
cmake -B build-arm64 -S . \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux \
  -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=aarch64-linux-gnu-gcc \
  -DCMAKE_CXX_COMPILER=aarch64-linux-gnu-g++ \
  -DGGML_NATIVE=OFF \
  -DGGML_CPU_KLEIDIAI=ON \
  -DCMAKE_C_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16" \
  -DCMAKE_CXX_FLAGS="-O3 -march=armv8.2-a+dotprod+fp16" \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF
cmake --build build-arm64 -j"$(nproc)"
```

::: tip 编译踩坑提醒：`+dotprod` 与目标核对齐
`armv8.2-a+dotprod+fp16` 在 RK3588（Cortex-A76 + A55）等常见 ARM64 工业 SoC 上原生支持，对 `Q4_0` / `Q8_0` 整数点积解码吞吐提升显著；但若你的芯片仅支持基础 `armv8-a`（如更老的 Cortex-A53），强加 `+dotprod` 会在运行时立刻报 `Illegal instruction`。发布前务必在目标板执行 `lscpu` 或 `cat /proc/cpuinfo | grep Features` 核对 `asimddp`（dotprod）、`fphp`（fp16）、`i8mm` 字段。
:::

---

## 20.3 核心生命周期与现代 C API 签名全景

`llama.cpp` 在 2024–2026 期间完成了大规模 C API 现代化重构。**网上大量旧博客仍在教已废弃的接口**，新工程请务必使用下表右侧的现代签名：

| 职责 | 已废弃旧 API（切勿再用） | 现代 `include/llama.h` 标准 API |
| :--- | :--- | :--- |
| 加载模型 | `llama_load_model_from_file` | `llama_model_load_from_file` |
| 创建上下文 | `llama_new_context_with_model` | `llama_init_from_model` |
| 词表操作与 EOG | `llama_token_is_eog(model, tok)` | 先 `llama_model_get_vocab(model)`，再 `llama_vocab_is_eog(vocab, tok)` |
| 采样逻辑 | `llama_sample_softmax` / `llama_sample_top_p` | `llama_sampler_chain_init` + `llama_sampler_chain_add` + `llama_sampler_sample` |
| 缓存截断清理 | `llama_kv_cache_seq_rm(ctx, ...)` | `llama_memory_seq_rm(llama_get_memory(ctx), ...)`（兼容 Hybrid 循环状态抽象） |
| Flash Attention | `bool flash_attn` | `enum llama_flash_attn_type flash_attn_type`（`AUTO=-1` / `DISABLED=0` / `ENABLED=1`） |

### 20.3.1 完整推理生命周期数据流

```text
llama_backend_init()
        │
        ▼
llama_model_default_params() ──▶ llama_model_load_from_file(path, mparams) ──▶ llama_model*
        │                                                                            │
        │                                                         llama_model_get_vocab(model)
        ▼                                                                            │
llama_context_default_params() ─▶ llama_init_from_model(model, cparams) ──▶ llama_context*
        │
        ▼
llama_sampler_chain_init() ──▶ llama_sampler_chain_add(...) ──▶ llama_sampler*
        │
        ▼
llama_tokenize(vocab, prompt, ...) ──▶ tokens[]
        │
        ▼
┌──▶ llama_batch_get_one(ptr, n) ──▶ llama_decode(ctx, batch)
│       │
│       ▼
│    tok = llama_sampler_sample(smpl, ctx, -1)
│       │
│       ├─ 若 llama_vocab_is_eog(vocab, tok) ──▶ 结束循环
│       │
│       └─ llama_token_to_piece(vocab, tok, buf, ...) ──▶ 回调输出 UTF-8 字节流
└───────(单 token 送入下一步 Decode)
        │
        ▼
释放顺序（严格逆序！）：sampler_free -> llama_free(ctx) -> llama_model_free(model) -> llama_backend_free()
```

### 20.3.2 关键 C API 签名与核心字段解析

#### 1. 后端初始化与模型加载

```c
void llama_backend_init(void);
void llama_backend_free(void);

struct llama_model_params llama_model_default_params(void);
struct llama_model * llama_model_load_from_file(
    const char * path_model,
    struct llama_model_params params);
void llama_model_free(struct llama_model * model);
const struct llama_vocab * llama_model_get_vocab(const struct llama_model * model);
```

核心字段取舍：
- **`n_gpu_layers`**：卸载到 GPU 的层数。设 `999`（或 `INT32_MAX`）表示尽量全上显存；对混合 MoE 模型配合 `tensor_buft_overrides` 使用时，通常是**先全部尝试上 GPU，再用覆盖表把冷门 MoE 专家打回 CPU RAM**（详见 20.4 节）。
- **`use_mmap`**（默认 `true`）：通过操作系统内存映射按需加载权重，启动极快且可被多进程共享只读物理页；但在无 swap、磁盘 IO 抖动大的工控机上，冷启动首次 Decode 会伴随缺页中断（Page Fault）。
- **`use_mlock`**（默认 `false`）：强制把模型权重锁在物理内存中，防止操作系统把久未访问的权重页交换出去导致推理毛刺；**前提是物理 RAM 远大于模型体量且进程具备 `RLIMIT_MEMLOCK` 权限**，否则会直接失败或挤爆 Page Cache。
- **`tensor_buft_overrides`**：指向以 `{NULL, NULL}` 结尾的 `struct llama_model_tensor_buft_override` 数组，按正则表达式精准指定某些张量落在哪个后端缓冲区（如 CPU Host RAM 或某张 GPU）。

#### 2. 推理上下文与内存/并行配置

```c
struct llama_context_params llama_context_default_params(void);
struct llama_context * llama_init_from_model(
    struct llama_model * model,
    struct llama_context_params params);
void llama_free(struct llama_context * ctx);

enum llama_flash_attn_type {
    LLAMA_FLASH_ATTN_TYPE_AUTO     = -1,
    LLAMA_FLASH_ATTN_TYPE_DISABLED =  0,
    LLAMA_FLASH_ATTN_TYPE_ENABLED  =  1,
};
```

核心字段取舍：
- **`n_ctx`**：逻辑上下文上限（如 `4096`、`32768`）。设得越大，KV Cache 预分配越大；**记住混合架构（Gated DeltaNet）只有 1/4 的全/稀疏注意力层随 `n_ctx` 线性增长，其余线性注意力层保持固定大小循环状态**。
- **`n_batch` vs `n_ubatch`**：`n_batch` 是单次 `llama_decode` 允许提交的逻辑最大 token 数（如 `2048`）；`n_ubatch` 是实际送入底层计算图一次前向的**物理微批大小**（如 `512`）。调小 `n_ubatch` 可显著压低 Prefill 阶段的临时激活显存峰值，代价是略微降低 GPU 计算利用率。
- **`n_threads` vs `n_threads_batch`**：前者用于 **单 Token Decode**（强烈建议设为物理性能核 P-core 数！），后者用于 **多 Token Prefill / Batch**（算力受限，可适当调高）。
- **`type_k` / `type_v`**：KV Cache 存储数据类型（如 `GGML_TYPE_F16`、`GGML_TYPE_Q8_0`、`GGML_TYPE_Q4_0`）。**注意：启用量化 V Cache（如 `Q8_0`/`Q4_0`）通常需要开启 `flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED` 或 `AUTO`！**

#### 3. 分词、执行与采样链

```c
int32_t llama_tokenize(
    const struct llama_vocab * vocab,
    const char * text, int32_t text_len,
    llama_token * tokens, int32_t n_tokens_max,
    bool add_special, bool parse_special);

struct llama_batch llama_batch_get_one(llama_token * tokens, int32_t n_tokens);
int32_t llama_decode(struct llama_context * ctx, struct llama_batch batch);

struct llama_sampler * llama_sampler_chain_init(struct llama_sampler_chain_params params);
void llama_sampler_chain_add(struct llama_sampler * chain, struct llama_sampler * smpl);
llama_token llama_sampler_sample(struct llama_sampler * smpl, struct llama_context * ctx, int32_t idx);
void llama_sampler_accept(struct llama_sampler * smpl, llama_token token);
void llama_sampler_free(struct llama_sampler * smpl);

bool llama_vocab_is_eog(const struct llama_vocab * vocab, llama_token token);
int32_t llama_token_to_piece(
    const struct llama_vocab * vocab, llama_token token,
    char * buf, int32_t length, int32_t lstrip, bool special);
```

> **关于 `llama_batch_get_one` 的重要提示**：它是单序列流式推理的便捷包装，内部会把 `pos` 留空交由 `llama_decode` 按当前序列游标自动递增，并默认只为批内最后一个 Token 计算 Logits。若你需要多并发序列（`seq_id`）、共享前缀分支或投机解码多位置 Logits，请改用 `llama_batch_init()` 显式管理 `token`、`pos`、`n_seq_id`、`seq_id` 和 `logits` 数组。
>
> **关于 `llama_sampler_accept`**：`llama_sampler_sample()` 内部会在选中目标 Token 后**自动对采样链调用一次 `accept`**；但对于你**手工喂入的 Prompt Token 或强制前缀 Token**，若采样链中包含有状态采样器（如 Grammar GBNF、DRY、Repeat Penalty），必须显式逐个调用 `llama_sampler_accept()` 同步内部状态！

---

## 20.4 混合架构与 MoE 的 CPU/GPU 精细卸载

进入 2026 年，本地部署的主流开源权重已不再是单纯的 Dense Transformer，而是全面演进为**混合线性注意力 + 稀疏 MoE + 超大辅助查表**架构：

- **`Qwen3.5` 系列（0.8B / 2B / 4B / 9B）**：采用 **Gated DeltaNet** 线性注意力层与全注意力层按 `3:1` 交替堆叠，兼顾极小 KV Cache 与高语言理解力。
- **`Qwen4-35B-A3B`**：总参约 `35B`、单步激活仅约 `3B` 的稀疏 MoE，融合 **Gated DeltaNet + QSA（Qwen Sparse Attention）+ PLE（Piece-Level Embedding / n-gram 查表）+ 原生 MTP 头**，`Q4_K_M` 全套部署约 `33–36 GB`。
- **`Mistral-5-Nano`**：面向消费级节点的大体量低激活稀疏 MoE（约 `95B` 总参 / `~7B` 激活），量化包约 `55 GB`，并配备外置 **Engram / n-gram 辅助模块**。

### 20.4.1 为什么朴素 `-ngl 20` 会把性能拖垮？

如果你用传统方式 `-ngl 20` 粗暴把“前 20 层全放 GPU、后 20 层全放 CPU”，会发生灾难性的**跨 PCIe 乒乓抖动**：后 20 层中**每一个 Token 都 100% 必算的 Attention / Gated DeltaNet、Router 与 Shared Expert** 也被贬到了低带宽的 Host RAM 上，GPU 反而空等 CPU 算核心路径！

正确的分层放置原则是**按“访问密度 × 带宽敏感度”做垂直切片（Vertical Tiering）**：

```text
┌─────────────────────────────────────────────────────────────────────────┐
│ 层级 1：GPU VRAM / HBM（最高带宽 500–1800 GB/s，容量稀缺 8–24 GB）        │
│   ✓ 所有层的 Attention / Gated DeltaNet / QSA 投影权重（100% 必算）        │
│   ✓ 所有层的 Norms、MoE Router Gate、Shared Expert（100% 必算）            │
│   ✓ KV Cache + Gated DeltaNet 循环状态张量（极小且高频读写）                │
│   ✓ 若显存仍有富余：尽可能多放前/浅层或热点 MoE 专家分片                     │
├─────────────────────────────────────────────────────────────────────────┤
│ 层级 2：Host DDR5 / LPDDR5X RAM（带宽 50–120 GB/s，容量充裕 64–256 GB）   │
│   ✓ 被稀疏路由按 Top-K 挑中的冷门 Routed Experts (ffn_*_exps.weight)       │
│     → 单 Token 仅读取 3B~7B 激活参数对应的小切片，CPU 带宽完全扛得住！       │
│   ✓ PLE / Engram 大型 n-gram 查表权重（纯 Gather 查行，几乎零 FLOPs）      │
├─────────────────────────────────────────────────────────────────────────┤
│ 层级 3：NVMe SSD (mmap 兜底，仅在 Host RAM 不足时用于冷分片映射)          │
│   ✗ 严禁让高频路由专家频繁触发 SSD 缺页，否则 TPS 会瞬间跌至 < 1 tok/s      │
└─────────────────────────────────────────────────────────────────────────┘
```

### 20.4.2 命令行 `--n-cpu-moe` / `-ot` 与 C API `tensor_buft_overrides`

CLI 层面，`llama.cpp` 提供了两种等价利器：

1. **快捷参数 `--n-cpu-moe N`（或 `--cpu-moe`）**：自动将前 `N` 层（或全部层）的稀疏 MoE 专家张量定向到 CPU 缓冲区，把 Attention / DeltaNet / Router / Shared Expert 稳稳锁在 GPU。
2. **精确正则 `-ot` / `--override-tensor`**：例如强制所有 `exps` 专家权重驻留 CPU，其他一切留在 GPU：

```bash
# 正则将各层路由专家 ffn_gate/up/down_exps 放回 CPU，其余层（DeltaNet/QSA/Router/Shared）全留 GPU
-ngl 999 -ot "\.ffn_.*_exps\.=CPU"
```

> 实际工程提示：不同模型导出的 GGUF 张量命名可能略有差异（如 `blk.12.ffn_down_exps.weight`、`token_embd` 或 PLE 分片）。上线前务必先执行 `llama-cli -m model.gguf -lv 4` 或用 Python `gguf` 脚本打印前 40 个张量名核对正则，避免拼错导致 `-ot` 静默未命中！

在原生 C API 中，其底层对应的正是 `llama_model_tensor_buft_override` 数组（**切记数组生命周期必须覆盖 `llama_model_load_from_file` 调用，且末尾必须用 `{nullptr, nullptr}` 封口**）：

```cpp
#include "llama.h"
#include "ggml-backend.h"

// 注意：需链接 ggml-backend 符号以获取 CPU 缓冲区类型
static const struct llama_model_tensor_buft_override kMoECpuOverrides[] = {
    // 把所有层的路由专家权重定向至 Host CPU RAM
    { "blk\\.[0-9]+\\.ffn_(gate|up|down)_exps\\.weight", ggml_backend_cpu_buffer_type() },
    // 可选：若 PLE / n-gram 查表在 GGUF 内，也一并保留在 Host RAM
    { ".*(ple|engram).*\\.weight", ggml_backend_cpu_buffer_type() },
    { nullptr, nullptr } // 哨兵终止符，漏写会越界崩溃！
};

llama_model_params mparams = llama_model_default_params();
mparams.n_gpu_layers = 999;
mparams.tensor_buft_overrides = kMoECpuOverrides;
```

### 20.4.3 铁律：为什么 Decode 的 `n_threads` 必须等于物理大核数（P-cores）？

几乎所有刚接触 `llama.cpp` 的工程师都会犯同一个错误：在 16 核 24 线程（如 8P+8E Intel Ultra 或 8P/16T AMD Ryzen）或 RK3588（4×A76 + 4×A55）上，直接把 `n_threads` 设成 `std::thread::hardware_concurrency()`。结果 Decode TPS 不升反降 **20%–50%**！

从体系结构角度看，**单 Token Decode 是典型的内存带宽受限 + 强屏障同步（Barrier）负载**：

1. **物理性能核（P-core） vs 超线程（HT/SMT）**：两个逻辑超线程共享同一个物理核心的 Load/Store Queue 与 L1/L2 缓存；内存带宽在 `N_Pcore` 个线程时通常已打满，多出来的 HT 线程只会引发伪共享、缓存行驱逐与自旋锁争用。
2. **big.LITTLE 大小核的“木桶短板效应”**：每次矩阵乘归约末尾都有线程同步屏障（Barrier）。如果 `ggml` 把相同切分块派给了 A55 小核（或 Intel E-core），所有飞快算完的 A76 大核都必须**原地自旋空等慢核**，单步延迟瞬间被最慢的核拉平，还白白烧掉多倍功耗！
3. **`n_threads` 与 `n_threads_batch` 必须拆开设置**：
   - **`n_threads`（Decode）**：严格等于**物理 P-core 数量**（例如 RK3588 设为 `4`，并配合 `taskset -c 4-7` 绑死到 4 颗 Cortex-A76 大核；8P+8E x86 CPU 设为 `8`）。
   - **`n_threads_batch`（Prefill）**：Prefill 是计算密集型 GEMM，可适当放宽到全部物理核（不含 HT，除非实测 `llama-bench` 有正收益）。

---

## 20.5 三档典型模型 CLI 启动模板与 `llama-bench` 调优矩阵

以下模板为 2026 末典型本地部署基线（文件名与具体量化后缀请按实际下载的 GGUF 分片调整）：

### 20.5.1 `Qwen3.5-0.8B / 2B / 4B / 9B`（边缘板卡 / 笔记本）

```bash
# 场景 A：RK3588 纯 CPU 跑 Qwen3.5-2B（4 颗 A76 大核绑定 + 关思考快速问答）
taskset -c 4-7 ./llama-cli \
  -m Qwen3.5-2B-Q4_K_M.gguf \
  -c 4096 -b 512 -ub 256 \
  -t 4 -tb 4 \
  -ngl 0 -fa off \
  --temp 0.2 \
  -p "请简要说明过流保护 I段 与 II段 的动作时限差异。"

# 场景 B：8GB/12GB 笔记本独显或核显 Vulkan 跑 Qwen3.5-4B / 9B
./llama-cli \
  -m Qwen3.5-9B-Q4_K_M.gguf \
  -c 16384 -b 2048 -ub 512 \
  -ngl 999 -fa on \
  -ctk q8_0 -ctv q8_0 \
  --temp 0.6 --top-p 0.95 --top-k 20
```

> 注：对于 `0.8B / 2B` 轻量模型，开启 KV 量化通常省不了多少内存，反而增加反量化微开销；`9B` 及以上长上下文场景推荐配合 `-fa on -ctk q8_0 -ctv q8_0` 显著压缩 KV 显存占用。

### 20.5.2 `Qwen4-35B-A3B`（`Q4_K_M` 约 `33–36 GB`，工作站 / Mac 统一内存）

```bash
# 场景 A：16–24GB VRAM 工作站 + 64GB DDR5（核心层上 GPU，冷专家放 CPU，外挂 PLE 分片）
./llama-server \
  -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --ple Qwen4-35B-A3B-PLE.gguf \
  -c 32768 -b 2048 -ub 512 \
  -t 8 -tb 16 \
  -ngl 999 \
  -ot "\.ffn_.*_exps\.=CPU" \
  -fa on -ctk q8_0 -ctv q8_0 \
  --host 127.0.0.1 --port 8080

# 场景 B：64GB / 96GB Apple Silicon Mac（统一内存，Metal 全载）
./llama-server \
  -m Qwen4-35B-A3B-Q4_K_M.gguf \
  --ple Qwen4-35B-A3B-PLE.gguf \
  -c 65536 -b 2048 -ub 512 \
  -ngl 999 -fa on -ctk q8_0 -ctv q8_0
```

### 20.5.3 `Mistral-5-Nano`（约 `55 GB` 量化包，高内存 / 多 GPU 节点）

```bash
# 场景 A：双卡 24GB (48GB VRAM) + 64GB RAM（部分专家上 GPU，其余退回 Host RAM）
./llama-server \
  -m Mistral-5-Nano-Q4_K_M.gguf \
  -c 32768 -b 2048 -ub 512 \
  -t 8 -tb 16 \
  -ngl 999 \
  --split-mode layer --tensor-split 1,1 \
  --n-cpu-moe 16 \
  -fa on -ctk q8_0 -ctv q8_0

# 场景 B：单卡 16GB/24GB + 96GB+ DDR5（所有稀疏路由专家卸载至 Host RAM）
./llama-cli \
  -m Mistral-5-Nano-Q4_K_M.gguf \
  -c 16384 -b 1024 -ub 512 \
  -t 8 -tb 16 \
  -ngl 999 --cpu-moe \
  -fa on -ctk q8_0 -ctv q8_0
```

> 说明：如使用 `--n-cpu-moe N`，`N` 的最佳值取决于剩余显存与单卡带宽，请从较大的 `N`（不 OOM）开始每次减 2–4 层实测 `tg128` 吞吐。如模型含独立 Engram / n-gram 辅助分片，请参照对应发布仓的参数将其挂载到 Host RAM。

### 20.5.4 `llama-bench` 系统调优矩阵

调优严禁靠体感！用 `llama-bench` 固定随机输入，分别测量 **`pp512`（Prefill 计算吞吐）** 与 **`tg128`（Decode 内存带宽吞吐）**：

```bash
# 一键扫描线程数、微批大小与 Flash Attention 组合（输出 Markdown 表格方便归档对比）
./llama-bench \
  -m Qwen4-35B-A3B-Q4_K_M.gguf \
  -p 512,2048 -n 128 \
  -t 4,8,12,16 \
  -b 1024,2048 -ub 256,512 \
  -fa 0,1 \
  -ctk f16,q8_0 -ctv f16,q8_0 \
  -ngl 999 \
  -r 3 -o md
```

判读指南：

| 调优旋钮 | 主要影响指标 | Roofline 判据与经验规律 |
| :--- | :--- | :--- |
| `-t`（Decode 线程） | `tg128` | 找到 `tg128` 达到平台期的**最小物理核数**；继续加到 HT 核数后常见回落 |
| `-b` / `-ub` | `pp512` / `pp2048` / VRAM | `ub` 从 `128→512` 可让 Prefill 翻倍，超过 `1024` 后显存暴涨而收益趋平 |
| `-fa 1` | 长上下文 `pp` & `tg` & VRAM | 短提示提升有限；当上下文超过 `4K–8K` 或启用 `q8_0`/`q4_0` KV 时收益显著 |
| `-ctk/-ctv` | 显存容量 / 长文 `tg` | `q8_0` 几乎无精度损失且 KV 内存减半；`q4_0` 仅在显存极其吃紧且完成任务回归评测后再用 |
| `-ot` / `--n-cpu-moe` | 显存是否 OOM & `tg128` | 优先保障 Attention/DeltaNet/Router 全在显存，再把尽可能多的**热点层 MoE 专家**填满剩余 VRAM |

---

## 20.6 完整可编译 C++17 最小 RAII 流式推理器（`libllama_minimal.cpp`）

以下程序展示如何用纯 C++17 + 现代 `llama.h` C API 构建零泄漏、支持 UTF-8 安全拼接与取消中断的最小流式推理器：

```cpp
// libllama_minimal.cpp
// C++17 minimal RAII streaming runner using modern llama.cpp C API (2025/2026)

#include "llama.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct ModelDeleter {
    void operator()(llama_model* m) const noexcept {
        if (m) llama_model_free(m);
    }
};

struct ContextDeleter {
    void operator()(llama_context* c) const noexcept {
        if (c) llama_free(c);
    }
};

struct SamplerDeleter {
    void operator()(llama_sampler* s) const noexcept {
        if (s) llama_sampler_free(s);
    }
};

struct BackendGuard {
    BackendGuard() { llama_backend_init(); }
    ~BackendGuard() { llama_backend_free(); }
    BackendGuard(const BackendGuard&) = delete;
    BackendGuard& operator=(const BackendGuard&) = delete;
};

using ModelPtr   = std::unique_ptr<llama_model, ModelDeleter>;
using ContextPtr = std::unique_ptr<llama_context, ContextDeleter>;
using SamplerPtr = std::unique_ptr<llama_sampler, SamplerDeleter>;

std::vector<llama_token> tokenize_prompt(
    const llama_vocab* vocab,
    const std::string& text,
    bool add_special = true,
    bool parse_special = true) {
    // 第一次调用传入 nullptr/0，按负返回值获取精确 token 数量
    int32_t n = -llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        nullptr, 0, add_special, parse_special);
    if (n <= 0) {
        throw std::runtime_error("llama_tokenize failed to estimate token count");
    }
    std::vector<llama_token> tokens(static_cast<size_t>(n));
    int32_t rc = llama_tokenize(
        vocab, text.c_str(), static_cast<int32_t>(text.size()),
        tokens.data(), n, add_special, parse_special);
    if (rc < 0) {
        throw std::runtime_error("llama_tokenize failed");
    }
    tokens.resize(static_cast<size_t>(rc));
    return tokens;
}

std::string token_to_piece(const llama_vocab* vocab, llama_token tok) {
    char stack_buf[64];
    int32_t n = llama_token_to_piece(vocab, tok, stack_buf, sizeof(stack_buf), 0, true);
    if (n >= 0) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }
    // 当 piece 超过 64 字节时，返回值的绝对值即所需缓冲区大小
    std::string dyn_buf(static_cast<size_t>(-n), '\0');
    int32_t n2 = llama_token_to_piece(
        vocab, tok, dyn_buf.data(), static_cast<int32_t>(dyn_buf.size()), 0, true);
    if (n2 < 0) {
        throw std::runtime_error("llama_token_to_piece failed");
    }
    dyn_buf.resize(static_cast<size_t>(n2));
    return dyn_buf;
}

} // namespace

class LlamaRunner {
public:
    struct Config {
        std::string model_path;
        int32_t n_gpu_layers    = 999;
        uint32_t n_ctx          = 4096;
        uint32_t n_batch        = 512;
        uint32_t n_ubatch       = 256;
        int32_t n_threads       = 4;   // 设为物理 P-core 数！
        int32_t n_threads_batch = 8;   // Prefill 计算并行度
        bool use_mmap           = true;
        bool use_mlock          = false;
        float temperature       = 0.2f;
        int32_t top_k           = 40;
        float top_p             = 0.9f;
        uint32_t seed           = 42;
    };

    explicit LlamaRunner(const Config& cfg) {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = cfg.n_gpu_layers;
        mparams.use_mmap     = cfg.use_mmap;
        mparams.use_mlock    = cfg.use_mlock;

        model_.reset(llama_model_load_from_file(cfg.model_path.c_str(), mparams));
        if (!model_) {
            throw std::runtime_error("Failed to load GGUF model: " + cfg.model_path);
        }
        vocab_ = llama_model_get_vocab(model_.get());

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = cfg.n_ctx;
        cparams.n_batch         = cfg.n_batch;
        cparams.n_ubatch        = cfg.n_ubatch;
        cparams.n_threads       = cfg.n_threads;
        cparams.n_threads_batch = cfg.n_threads_batch;
        cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;

        ctx_.reset(llama_init_from_model(model_.get(), cparams));
        if (!ctx_) {
            throw std::runtime_error("Failed to initialize llama_context");
        }

        // 构造模块化采样链：先滤波再温度缩放，最后随机采样（若 temp==0 则贪心）
        llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
        sampler_.reset(llama_sampler_chain_init(sparams));
        if (cfg.temperature <= 0.0f) {
            llama_sampler_chain_add(sampler_.get(), llama_sampler_init_greedy());
        } else {
            llama_sampler_chain_add(sampler_.get(), llama_sampler_init_top_k(cfg.top_k));
            llama_sampler_chain_add(sampler_.get(), llama_sampler_init_top_p(cfg.top_p, 1));
            llama_sampler_chain_add(sampler_.get(), llama_sampler_init_temp(cfg.temperature));
            llama_sampler_chain_add(sampler_.get(), llama_sampler_init_dist(cfg.seed));
        }
        n_batch_ = cfg.n_batch;
    }

    // 每次新会话前清空 KV / Hybrid 状态与采样器历史
    void reset() {
        if (auto* mem = llama_get_memory(ctx_.get())) {
            llama_memory_seq_rm(mem, -1, -1, -1);
        }
        llama_sampler_reset(sampler_.get());
    }

    template <typename OnChunk>
    std::string generate(
        const std::string& prompt,
        int32_t max_new_tokens,
        const std::atomic<bool>& cancel_flag,
        OnChunk&& on_chunk) {
        reset();
        auto prompt_tokens = tokenize_prompt(vocab_, prompt, /*add_special=*/true, /*parse_special=*/true);

        const uint32_t n_ctx = llama_n_ctx(ctx_.get());
        if (prompt_tokens.size() + 1 >= n_ctx) {
            throw std::runtime_error("Prompt exceeds n_ctx capacity");
        }

        // 1) Prefill：按 n_batch 分块送入，防止超长提示越过批上限
        for (size_t offset = 0; offset < prompt_tokens.size(); offset += n_batch_) {
            if (cancel_flag.load(std::memory_order_relaxed)) return {};
            const int32_t chunk = static_cast<int32_t>(
                std::min<size_t>(n_batch_, prompt_tokens.size() - offset));
            llama_batch batch = llama_batch_get_one(prompt_tokens.data() + offset, chunk);
            if (llama_decode(ctx_.get(), batch) != 0) {
                throw std::runtime_error("llama_decode failed during prefill");
            }
            // 若采样链含 Grammar/重复惩罚等有状态算子，同步接受提示 token
            for (int32_t i = 0; i < chunk; ++i) {
                llama_sampler_accept(sampler_.get(), prompt_tokens[offset + i]);
            }
        }

        // 2) Decode：自回归逐 token 采样并流式回调
        std::string full_output;
        size_t pos_used = prompt_tokens.size();
        for (int32_t step = 0; step < max_new_tokens; ++step) {
            if (cancel_flag.load(std::memory_order_relaxed) || pos_used >= n_ctx) {
                break;
            }
            // llama_sampler_sample 内部已自动对采样链执行一次 accept(next_tok)
            llama_token next_tok = llama_sampler_sample(sampler_.get(), ctx_.get(), -1);
            if (llama_vocab_is_eog(vocab_, next_tok)) {
                break;
            }

            std::string piece = token_to_piece(vocab_, next_tok);
            full_output += piece;
            on_chunk(piece);

            llama_batch next_batch = llama_batch_get_one(&next_tok, 1);
            if (llama_decode(ctx_.get(), next_batch) != 0) {
                throw std::runtime_error("llama_decode failed during decode");
            }
            ++pos_used;
        }
        return full_output;
    }

private:
    ModelPtr model_;
    const llama_vocab* vocab_ = nullptr;
    ContextPtr ctx_;
    SamplerPtr sampler_;
    uint32_t n_batch_ = 512;
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.gguf> [prompt]\n";
        return 1;
    }
    try {
        BackendGuard backend;
        LlamaRunner::Config cfg;
        cfg.model_path = argv[1];
        LlamaRunner runner(cfg);

        const std::string prompt = (argc >= 3)
            ? argv[2]
            : "Explain what Gated DeltaNet improves over standard KV cache in 3 bullet points.";
        std::atomic<bool> cancel{false};

        runner.generate(prompt, 256, cancel, [](const std::string& chunk) {
            std::cout << chunk << std::flush;
        });
        std::cout << '\n';
    } catch (const std::exception& e) {
        std::cerr << "[Error] " << e.what() << '\n';
        return 2;
    }
    return 0;
}
```

### 配套最小 `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.20)
project(libllama_minimal LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 假设 llama.cpp 位于 third_party/llama.cpp 或通过 add_subdirectory 接入
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/llama.cpp ${CMAKE_BINARY_DIR}/llama_build)

add_executable(libllama_minimal libllama_minimal.cpp)
target_link_libraries(libllama_minimal PRIVATE llama)
```

> **释放顺序生死线**：C++ 成员声明顺序决定了析构顺序（**逆序析构**）。上面的 `LlamaRunner` 按 `model_` → `ctx_` → `sampler_` 顺序声明，因此析构时严格遵循 `sampler_` → `ctx_` → `model_`；且 `BackendGuard` 声明在 `main()` 最顶部、先于 `LlamaRunner`，保证 `llama_backend_free()` 永远最后执行。任何把 `model_` 提前销毁的做法都会触发悬垂指针段错误！

---

## 20.7 本章工程验收清单

- [ ] 能向团队说清直连 `libllama` 相比套壳 Ollama 的 5 项确定性工程收益。
- [ ] 已掌握针对 CUDA / Vulkan / Metal / ARM64 (`KleidiAI` + `dotprod+fp16`) 的 CMake 裁剪编译命令。
- [ ] 新代码全部迁移至现代 `llama.h` API（无 `llama_load_model_from_file` / `llama_kv_cache_seq_rm` 等废弃符号）。
- [ ] 针对 MoE + 混合架构，能用 `-ot` 或 `tensor_buft_overrides` 把 Attention/DeltaNet/Router/Shared Expert 留在 GPU，而将冷专家与 PLE/Engram 留在 Host RAM。
- [ ] 已理解为何 Decode `n_threads` 必须匹配物理大核数（P-cores），并能用 `llama-bench` 输出 `pp512` / `tg128` 对比矩阵。
