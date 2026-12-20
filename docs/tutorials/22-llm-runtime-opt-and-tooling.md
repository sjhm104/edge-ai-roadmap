---
title: 第 22 章：端侧大模型工程化优化：Prefix Cache、Thinking 开关、MTP 与 GBNF 工具调用
description: 深入剖析 TTFT、ITL/TPOT、Decode TPS 与内存峰值指标；详解 Prefix Caching 与 Hybrid（Gated DeltaNet）循环状态快照陷阱；Qwen3.5/Qwen4-35B-A3B/Mistral-5-Nano 动态 Thinking 开关；MTP/投机解码加速公式；GBNF 文法约束 Tool Calling；以及完整可编译 C++17 ThinkingStreamSplitter + PerfTimer 实战代码。
---

# 第 22 章：端侧大模型工程化优化：Prefix Cache、Thinking 开关、MTP 与 GBNF 工具调用

> **本章工程定位**：跑通“Hello World”流式吐字只完成了端侧大模型工程的 20%；剩下的 80%，决定了系统在真实工业现场是否**反应够快（低 TTFT）、够省电（可控 Thinking 预算）、输出够稳（100% 合法结构化指令）、不爆内存（正确处理 Hybrid 状态快照）**。本章交付四项可直接落地的核心优化武器与一份完整 C++17 测试代码。
>
> **前置知识衔接**：[第 20 章：llama.cpp 原生 C/C++ API](/tutorials/20-llamacpp-cpp-api-and-offload) · [第 21 章：跨端 LLM 推理引擎横评](/tutorials/21-cross-platform-llm-engines) · [第 23 章：端到端时延剖析与监控](/tutorials/23-pipeline-protocol-profiling)

---

## 22.1 端侧 LLM 性能指标解剖学

优化之前，必须先把笼统的“慢”拆解成四个正交可测的物理指标：

| 指标 | 全称与测量区间 | 硬件瓶颈属性 | 核心影响因素 |
| :--- | :--- | :--- | :--- |
| **`TTFT`** | Time To First Token（提交 Prompt 到产出**首个用户可见 Token**） | **Prefill 算力受限（Compute-bound）** | 提示词长度 $L_p$、`n_batch`/`n_ubatch`、Flash Attention、Prefix Cache 命中率、**是否误开了隐藏 `<think>`** |
| **`ITL` / `TPOT`** | Inter-Token Latency / Time Per Output Token（相邻两个输出 Token 的间隔；通常报告均值与 **P95**） | **Decode 内存带宽受限（Memory-bandwidth-bound）** | 激活参数字节数 $B_{\text{active}}$、有效带宽 $BW_{\text{eff}}$、P-core 线程数、MoE 专家是否跨 PCIe |
| **`Decode TPS`** | Tokens Per Second（纯生成吞吐） | 带宽受限（与 TPOT 互为倒数） | $\text{TPS} = \frac{1000}{\text{TPOT}_{\text{ms}}}$；受 MTP 投机解码接受率显著拉升 |
| **`RSS / VRAM Peak`** | 运行期真实物理内存峰值与显存峰值 | **容量与页表受限** | 权重 + KV Cache + 循环状态 + `ubatch` 临时工作区（**切忌把 `mmap` 虚拟地址大小误当成 `RSS`**，Linux 上重点监控 `/proc/self/status` 的 `VmHWM`！） |

### 带宽下界直觉公式

在 `batch_size = 1` 的端侧单路解码下，每生成 1 个 Token 都至少要把全部**激活权重**从显存/主存完整读入计算单元一次，因此存在不可逾越的物理下界：

$$\text{TPOT}_{\min} \approx \frac{B_{\text{active}}}{BW_{\text{eff}}}$$

举个例子：某设备 LPDDR5 实测有效带宽 `BW_eff = 40 GB/s`，跑一个激活参数 `2B`（`Q4_K_M` 约 `1.2 GB`）的端侧小模型，即便算力再强，物理极限也约为 `1.2 / 40 = 30 ms/tok`（`~33 tok/s`）。**这就是为什么在端侧强行换用超大 Dense 模型时，优化多线程或编译选项永远突破不了带宽墙，唯有量化、稀疏 MoE 或 MTP（一次读权重验证多个 Token）能改变分子分母！**

### 典型工业指令场景端到端预算示例

假设网关每次收到告警事件都要拼接：`800 token 固定系统提示与工具 Schema` + `64 token 实时告警载荷` → 生成 `80 token JSON 处置指令`：

- 未优化（每次重算前缀 + 误开 600 token `<think>`）：`TTFT ≈ 2.2 s + 18 s 思考等待 ≈ 20.2 s`（现场不可用！）
- 启用 **Prefix Cache + `thinking=off` + GBNF 强约束**：静态 800 token 零重算、直接首字出 `{`，`TTFT ≈ 0.18 s`，总耗时 `< 2.6 s`，能耗降低超过 **80%**！

---

## 22.2 Prefix Caching 与混合架构状态快照陷阱

在边缘网关、车载助手和工具调用 Agent 中，每一次请求的开头往往都有一段 **500–4000 Token 完全不变的静态前缀**（角色设定、安全联锁红线、设备点表说明、Tool JSON Schema）。每次重新 Prefill 这段前缀纯属浪费电量和算力。

### 22.2.1 `llama.cpp` 序列级状态快照 C API

```c
// 返回 seq_id 当前完整状态（含 KV Cache 与 Hybrid 循环状态）序列化所需的字节数
size_t llama_state_seq_get_size(struct llama_context * ctx, llama_seq_id seq_id);

// 导出指定序列状态至 dst 缓冲区
size_t llama_state_seq_get_data(
    struct llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id);

// 从 src 缓冲区恢复状态至 dest_seq_id（返回 0 表示失败或状态不兼容！）
size_t llama_state_seq_set_data(
    struct llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id dest_seq_id);
```

标准初始化流程：
1. 模型启动时，先用静态前缀 `tokens_prefix`（长度 $P$）执行一次 `llama_decode`。
2. 调用 `llama_state_seq_get_size(ctx, 0)` 分配 `std::vector<uint8_t> prefix_snapshot`，再用 `llama_state_seq_get_data` 将完整快照保存在 Host RAM（或带校验头的磁盘文件）。
3. **落盘持久化校验头必须包含**：`模型 SHA256/文件大小 + llama.cpp ABI/构建版本 + n_ctx/type_k/type_v + prefix_tokens 哈希`。任何一个字段变化都必须自动失效重建，避免静默恢复出垃圾隐状态！
4. 每次新请求到来时：先 `llama_state_seq_set_data(ctx, prefix_snapshot.data(), prefix_snapshot.size(), 0)`，再只对新增的用户/告警后缀 `tokens_suffix` 执行 `llama_decode`！

### 22.2.2 致命陷阱：2026 混合架构（Hybrid Model）不能随便截断回滚！

::: danger 血泪警告：Gated DeltaNet 等循环状态层不支持任意位置 KV 截断！
在纯 Transformer（如 Llama-3、Qwen2.5）中，每个位置的 Key/Value 是独立槽位，调用 `llama_memory_seq_rm(mem, 0, p, -1)` 即可无痛把缓存回滚到任意 Token 位置 `p`（例如回退多轮对话的最后一轮）。

但在 **`Qwen3.5`、`Qwen4-35B-A3B` 等含 `Gated DeltaNet` 线性注意力 / 循环状态（Recurrent State）的混合模型**中，历史信息被**压缩叠加**进了固定维度的状态矩阵 $S_t$ 与短卷积窗口中：

$$S_t = \alpha_t S_{t-1} + \beta_t \left(v_t - S_{t-1} k_t\right) k_t^T$$

这个递推更新是**有损不可逆的**——从位置 $t$ 的状态矩阵 $S_t$ **数学上无法还原出过去任意位置 $p < t$ 的 $S_p$**！
:::

```text
纯 Transformer KV Cache（可任意截断）：
  [ K0/V0 | K1/V1 | ... | Kp-1/Vp-1 | Kp/Vp | ... | Kt/Vt ]
                                     ▲ 直接丢弃 [p, end) 即可精确回到位置 p！

Hybrid 混合模型（3:1 Gated DeltaNet + Full/Sparse Attention）：
  Attention 层:  [ K0/V0 | K1/V1 | ... | Kp-1/Vp-1 | Kp/Vp | ... | Kt/Vt ]  ← 可切片
  DeltaNet 层:   [        仅存单一融合矩阵 S_t + Conv 状态窗                ]  ← 不可逆！
                 ✗ 若无提前保存的 Checkpoint(p)，强行调用 seq_rm(p, -1) 将失败或污染状态！

正确工程模式（显式边界 Checkpoint）：
  预热阶段：Prefill(Static Prefix [0..P)) ──▶ llama_state_seq_get_data() 保存快照 S_prefix
  请求 #1：恢复 S_prefix ──▶ Prefill(Suffix_1 [P..)) ──▶ Decode
  请求 #2：恢复 S_prefix ──▶ Prefill(Suffix_2 [P..)) ──▶ Decode
```

工程落地建议：
- 对需要多处分支（如 System 前缀、多轮工具快照）的混合模型，使用一个**小型 LRU 快照池**，在每个可预期回滚点显式存一份 `llama_state_seq_get_data`；
- 每次调用 `llama_memory_seq_rm` 时**务必检查 `bool` 返回值**，若对部分截断返回 `false`，立即降级为“恢复最近快照或清空重算”！

---

## 22.3 动态推理 / Thinking 模式开关与流式状态机剥离

2026 主流推理模型普遍融合了“可调思考深度”能力：简单指令秒答，复杂排障再开启长链思考（`<think>...</think>`）。但在端侧如果不加控制，模型可能为一句“把 2 号风机告警复位”偷偷吐出 800 个思考 Token，直接导致**感知首字延迟（Visible TTFT）暴涨 10 倍、设备发烫降频**！

### 22.3.1 `Qwen3.5` / `Qwen4-35B-A3B` / `Mistral-5-Nano` 控制策略对照

| 模型家族 | 常用模板 / 控制方式 | 档位语义与端侧建议 |
| :--- | :--- | :--- |
| **`Qwen3.5` 系列** | Chat Template kwargs：`enable_thinking: false / true`；或通过 `<think>\n\n</think>\n` 空块预填充强制跳过思考 | 网关指令/工具调用/短摘要：**关闭（`off`）**；复杂故障归因：**开启** |
| **`Qwen4-35B-A3B`** | Chat Template / API 参数 `reasoning_effort`（常见 `off` / `low` / `high` / `xhigh` 等档位） | 实时交互：`off` 或 `low`；多步协议分析：`high`；离线深度代码/报告审查：`xhigh` |
| **`Mistral-5-Nano`** | 对齐发布版本的 `reasoning_effort` 或系统提示词思考预算指令 | 简单结构化抽取：`off` / `low`；复杂长文档多跳推理：`high` |

> **工程双保险技巧**：
> 1. **始终以模型自带的 Jinja `chat_template` 为准**！不同版本的特殊结束符与 reasoning 字段名可能微调，升级 GGUF 后务必先打印展开后的实际 Prompt 字符串确认。
> 2. **硬件端业务分流策略（Router Policy）**：在 C++ 宿主侧按消息类型做零成本前置分流——确定性状态查询/Modbus 读值命令固定走 `off` 档 + GBNF 强约束；只有用户点击“深度诊断”或告警置信度不足时，才放宽至 `low`/`high` 并设置 `max_thinking_tokens` 硬预算！

### 22.3.2 流式 `<think>...</think>` 剥离的边界陷阱

切忌在流式回调里写天真的 `if (chunk == "<think>")`！分词器完全可能把标签拆成跨 Token 片段，例如：
- 第 1 个 Token：`"结果是</"`
- 第 2 个 Token：`"thi"`
- 第 3 个 Token：`"nk>\nOK"`

正确做法是使用带**最长前缀回退缓存（Longest-Prefix-Match Holdback Buffer）**的有限状态机（见 22.6 节完整 C++17 实现）：
- 只要当前缓冲末尾还可能是目标标签（`<think>` 或 `</think>`）的真前缀，就**暂存等待下一个 Token**；
- 一旦确认不是标签前缀（如收到 `<ta`），立刻把安全部分刷出给 UI 或业务通道；
- 当收到 EOG 结束信号时调用 `flush()`，确保不会吞掉末尾字符。

---

## 22.4 MTP（Multi-Token Prediction）与投机解码数学原理

为什么单路端侧 Decode 卡在内存带宽墙上？因为正常解码时，**每读一次几十 GB 的权重矩阵，只吐出 1 个 Token**。

**投机解码（Speculative Decoding）** 与 **`Qwen4` 等新一代 MoE 内置的 MTP（Multi-Token Prediction）原生预测头** 的核心思想是：先花极小代价快速“草拟” $\gamma$ 个候选 Token，再把这 $\gamma+1$ 个 Token 打包成一次微批（Prefill 风格）送入主模型**并行验证**！由于权重从显存/主存只需读 **1 次**，却能一次性验证多个 Token，计算强度（Arithmetic Intensity）被成倍推高！

### 22.4.1 数学公式：期望接受步长与理论加速比

设主模型与草稿头在单步上的一致接受率为 $\alpha \in (0, 1)$，草稿深度为 $\gamma$。由于目标分布严格通过拒绝采样（Rejection Sampling）校准，**输出分布与纯主模型完全无损等价**。

在一个验证周期内，期望有效产出的 Token 数（包含修正或额外奖励的最后 1 个 Token）为：

$$E[N] = \sum_{k=0}^{\gamma} \alpha^k = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha}$$

若单步主模型解码耗时为 $T_{\text{target}}$，草拟 $\gamma$ 个 Token 耗时为 $\gamma \cdot T_{\text{draft}}$，一次并行验证耗时为 $T_{\text{verify}}(\gamma)$，则净加速比 $S$ 为：

$$S(\gamma) = \frac{E[N] \cdot T_{\text{target}}}{\gamma \cdot T_{\text{draft}} + T_{\text{verify}}(\gamma)} = \frac{1 - \alpha^{\gamma+1}}{(1 - \alpha) \cdot \left(\gamma \cdot c + \tau(\gamma)\right)}$$

其中相对代价系数 $c = \frac{T_{\text{draft}}}{T_{\text{target}}}$，$\tau(\gamma) = \frac{T_{\text{verify}}(\gamma)}{T_{\text{target}}}$。

代入两组直觉数字感受一下威力：
- **普通小模型独立 Draft**（如 `Q4` 35B 主模型配独立 0.5B Draft）：假设 $c = 0.08$、$\tau(4) = 1.15$、$\alpha = 0.80$：
  - $E[N] = \frac{1 - 0.8^5}{1 - 0.8} \approx 3.36$
  - 加速比 $S \approx \frac{3.36}{4 \times 0.08 + 1.15} \approx \mathbf{2.29\times}$！
- **原生 MTP 头（Shared Backbone，如 `Qwen4-35B-A3B` 风格）**：无需额外常驻一套独立词表与独立 Transformer 底座，隐藏状态直接复用，草拟开销 $c$ 可低至 `0.02–0.05`，且领域贴合度更高（$\alpha$ 往往优于异构草稿模型），在**单用户 `batch=1` 带宽受限场景**收益尤为惊人！

### 22.4.2 什么时候 MTP / 投机解码反而会变慢？

1. **高并发 Batch 服务**：GPU 已被其他并发用户打满算力，并行验证不再“免费”。
2. **极低接受率任务**：如高熵随机 hex 报文、压缩日志或与训练分布严重偏离的冷门私有规约（$\alpha < 0.4$ 时 $E[N]$ 接近 1.5，算上 Draft 开销反而负优化）。
3. **显存/RAM 极度吃紧**：独立 Draft 模型（`-md draft.gguf`）若挤占了原本能放更多主模型热点 MoE 专家的 VRAM，总速度可能净下降！

---

## 22.5 GBNF 上下文无关文法约束解码与确定性 Tool Calling

在工业/电力控制场景中，小模型（`0.8B / 2B`）如果只靠 Prompt 喊话“请严格输出 JSON，不要说废话”，出错率往往在 `5%–20%`（多一个逗号、夹一句“好的，以下是 JSON：”、编造不存在的寄存器地址）。

**GBNF（GGML Backus-Naur Form）文法约束解码**在每次采样前，实时维护一个下推自动机/语法解析栈，将当前状态下**任何会导致语法非法的 Token 的 Logit 直接置为 $-\infty$**：
- **收益**：哪怕是 `0.8B` 参数的小模型，也能实现 **100% 语法合法的 JSON / 协议指令输出**！
- **安全红线**：**语法合法 $\neq$ 语义安全！** GBNF 只能保证结构与取值范围符合正则；涉及到分合闸、定值修改、控制指令下发时，C++ 执行层**依然必须做白名单校验、权限鉴权、极值检查与双人/硬件联锁确认**！

### 22.5.1 电力网关 Tool Calling 实战 GBNF 示例

限制模型只能从 `read_register`、`query_alarm`、`set_breaker_interlock` 三个白名单动作中选一，且寄存器地址严格限制为 `40001`–`49999` 范围风格的 5 位数字格式：

```gbnf
root   ::= call
call   ::= read-reg | query-alarm | set-interlock

read-reg      ::= "{\"tool\":\"read_register\",\"device_id\":" dev-id ",\"addr\":" modbus-addr "}"
query-alarm   ::= "{\"tool\":\"query_alarm\",\"device_id\":" dev-id ",\"level\":\"" alarm-lvl "\"}"
set-interlock ::= "{\"tool\":\"set_breaker_interlock\",\"device_id\":" dev-id ",\"enabled\":" bool "}"

dev-id      ::= [1-9] [0-9]? [0-9]?
modbus-addr ::= "4" [0-9] [0-9] [0-9] [0-9]
alarm-lvl   ::= "INFO" | "WARN" | "CRITICAL"
bool        ::= "true" | "false"
```

### 22.5.2 接入 `llama.cpp` 采样链的关键顺序铁律

```cpp
// 1. 构建 GBNF 语法采样器（vocab 来自 llama_model_get_vocab(model)）
llama_sampler* grammar = llama_sampler_init_grammar(vocab, kToolGrammar, "root");
if (!grammar) {
    throw std::runtime_error("Invalid GBNF grammar");
}

// 2. 采样链顺序铁律：Grammar 必须放在 Top-K / Top-P / Temp / Greedy 之前！
//    原因：先将非法 token 掩码置为 -INF，再在合法候选集合上执行缩放与截断，
//    防止 Top-K 被非法 token 占满导致合法概率全归零！
llama_sampler_chain_add(chain, grammar);
llama_sampler_chain_add(chain, llama_sampler_init_top_k(20));
llama_sampler_chain_add(chain, llama_sampler_init_temp(0.0f));
llama_sampler_chain_add(chain, llama_sampler_init_greedy());
```

> **进阶选型**：对于包含数十个复杂字段与深层嵌套 JSON Schema 的工具调用，传统纯 C 递归 GBNF 在 `150K+` 词表上偶有掩码 CPU 耗时偏高的问题；若工程允许引入 Rust FFI 组件，可重点考察 **`LLGuidance`**（`LiteRT-LM`、`vLLM` 及部分 `llama.cpp` 集成方案的默认加速后端），它利用词表前缀树与位掩码可将单步语法掩码开销压低至微秒级！

---

## 22.6 完整可编译 C++17 实战类：`ThinkingStreamSplitter` + `PerfTimer`

下面这份单文件 C++17 代码可直接合入你的 `libllama` 流式回调层，自带完备的跨 Token 边界单元测试与 Linux `VmHWM` 物理内存峰值采集：

```cpp
// thinking_splitter_and_bench.cpp (内含独立自测 main，可直接 g++ -std=c++17 -O2 编译运行)

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <functional>
#include <iostream>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

// 1) 流式 <think>...</think> 剥离状态机（支持任意跨 token 切分边界！）
class ThinkingStreamSplitter {
public:
    using Callback = std::function<void(std::string_view)>;

    struct Options {
        std::string open_tag         = "<think>";
        std::string close_tag        = "</think>";
        bool start_in_thinking       = false; // 若 Chat Template 末尾已预填 "<think>\n" 则设为 true
        bool trim_leading_ws_after   = true;  // 剔除 "</think>" 紧跟的 "\n\n" 空行
    };

    ThinkingStreamSplitter(Options opt, Callback on_thinking, Callback on_answer)
        : opt_(std::move(opt)),
          on_thinking_(std::move(on_thinking)),
          on_answer_(std::move(on_answer)),
          state_(opt_.start_in_thinking ? State::InThinking : State::CheckOpen) {}

    void push(std::string_view chunk) {
        buf_.append(chunk.data(), chunk.size());
        process(false);
    }

    // 务必在收到 EOG 或取消中断时调用，避免暂存缓冲吞字
    void flush() {
        process(true);
    }

    void reset(bool start_in_thinking) {
        buf_.clear();
        trim_pending_ = false;
        state_ = start_in_thinking ? State::InThinking : State::CheckOpen;
    }

private:
    enum class State { CheckOpen, InThinking, InAnswer };

    // 返回 buf_ 末尾与 tag 重合的最大“真前缀”长度（范围 [0, min(buf_.size(), tag.size()-1)]）
    static size_t longest_partial_prefix(std::string_view buf, std::string_view tag) {
        const size_t max_len = std::min(buf.size(), tag.size() - 1);
        for (size_t len = max_len; len > 0; --len) {
            if (buf.compare(buf.size() - len, len, tag.data(), len) == 0) {
                return len;
            }
        }
        return 0;
    }

    static bool is_ws(char c) {
        return c == '\n' || c == '\r' || c == ' ' || c == '\t';
    }

    void emit_thinking(std::string_view sv) {
        if (!sv.empty() && on_thinking_) on_thinking_(sv);
    }

    void emit_answer(std::string_view sv) {
        if (sv.empty()) return;
        if (trim_pending_) {
            size_t pos = 0;
            while (pos < sv.size() && is_ws(sv[pos])) ++pos;
            if (pos == sv.size()) return; // 整块全是前导空白，继续等待
            trim_pending_ = false;
            sv.remove_prefix(pos);
        }
        if (on_answer_) on_answer_(sv);
    }

    void process(bool eof) {
        while (!buf_.empty()) {
            if (state_ == State::InAnswer) {
                emit_answer(buf_);
                buf_.clear();
                return;
            }

            if (state_ == State::CheckOpen) {
                // 先忽略进入 <think> 之前的纯空白（避免前导换行提前锁定到 InAnswer）
                size_t first_non_ws = 0;
                while (first_non_ws < buf_.size() && is_ws(buf_[first_non_ws])) {
                    ++first_non_ws;
                }
                if (first_non_ws == buf_.size()) {
                    if (eof) {
                        emit_answer(buf_);
                        buf_.clear();
                    }
                    return;
                }
                if (buf_.size() - first_non_ws < opt_.open_tag.size()) {
                    std::string_view tail(buf_.data() + first_non_ws, buf_.size() - first_non_ws);
                    if (!eof && opt_.open_tag.compare(0, tail.size(), tail.data(), tail.size()) == 0) {
                        return; // 可能是 <think> 前缀，继续等待下一 token
                    }
                    state_ = State::InAnswer;
                    continue;
                }
                if (buf_.compare(first_non_ws, opt_.open_tag.size(), opt_.open_tag) == 0) {
                    buf_.erase(0, first_non_ws + opt_.open_tag.size());
                    state_ = State::InThinking;
                    continue;
                }
                state_ = State::InAnswer;
                continue;
            }

            // State::InThinking：扫描完整 close_tag
            const size_t found = buf_.find(opt_.close_tag);
            if (found != std::string::npos) {
                emit_thinking(std::string_view(buf_.data(), found));
                buf_.erase(0, found + opt_.close_tag.size());
                state_ = State::InAnswer;
                trim_pending_ = opt_.trim_leading_ws_after;
                continue;
            }
            if (eof) {
                // 模型在输出 </think> 前就耗尽 max_tokens 或被取消：归入 thinking 流防污染答案
                emit_thinking(buf_);
                buf_.clear();
                return;
            }
            const size_t hold = longest_partial_prefix(buf_, opt_.close_tag);
            const size_t safe = buf_.size() - hold;
            if (safe > 0) {
                emit_thinking(std::string_view(buf_.data(), safe));
                buf_.erase(0, safe);
            }
            return;
        }
    }

    Options opt_;
    Callback on_thinking_;
    Callback on_answer_;
    State state_;
    bool trim_pending_ = false;
    std::string buf_;
};

// 2) 高精度端侧 LLM 基准计时器（TTFT / ITL 均值 & P95 / TPS / Linux VmHWM 物理内存峰值）
class PerfTimer {
public:
    using Clock = std::chrono::steady_clock;

    void start_request(size_t prompt_tokens) {
        prompt_tokens_   = prompt_tokens;
        thinking_tokens_ = 0;
        answer_tokens_   = 0;
        first_token_seen_ = false;
        itl_ms_.clear();
        t_start_ = Clock::now();
    }

    void on_token(bool is_thinking) {
        const auto now = Clock::now();
        if (!first_token_seen_) {
            ttft_ms_ = elapsed_ms(t_start_, now);
            first_token_seen_ = true;
        } else {
            itl_ms_.push_back(elapsed_ms(t_last_, now));
        }
        t_last_ = now;
        if (is_thinking) ++thinking_tokens_;
        else ++answer_tokens_;
    }

    struct Summary {
        double ttft_ms          = 0.0;
        double itl_mean_ms      = 0.0;
        double itl_p95_ms       = 0.0;
        double decode_tps       = 0.0;
        size_t prompt_tokens    = 0;
        size_t thinking_tokens  = 0;
        size_t answer_tokens    = 0;
        double rss_peak_mb      = -1.0; // Linux 上读取 VmHWM；其他平台返回 -1 表示未采集
    };

    Summary finish() const {
        Summary s;
        s.ttft_ms         = ttft_ms_;
        s.prompt_tokens   = prompt_tokens_;
        s.thinking_tokens = thinking_tokens_;
        s.answer_tokens   = answer_tokens_;
        s.rss_peak_mb     = read_linux_vmhwm_mb();

        if (!itl_ms_.empty()) {
            const double sum = std::accumulate(itl_ms_.begin(), itl_ms_.end(), 0.0);
            s.itl_mean_ms = sum / static_cast<double>(itl_ms_.size());
            s.decode_tps  = (s.itl_mean_ms > 0.0) ? (1000.0 / s.itl_mean_ms) : 0.0;

            std::vector<double> sorted = itl_ms_;
            std::sort(sorted.begin(), sorted.end());
            const size_t idx = std::min(
                sorted.size() - 1,
                static_cast<size_t>(0.95 * static_cast<double>(sorted.size())));
            s.itl_p95_ms = sorted[idx];
        }
        return s;
    }

private:
    static double elapsed_ms(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }

    static double read_linux_vmhwm_mb() {
#ifdef __linux__
        std::ifstream f("/proc/self/status");
        std::string key;
        while (f >> key) {
            if (key == "VmHWM:") {
                double kb = 0.0;
                f >> kb;
                return kb / 1024.0;
            }
            std::string rest;
            std::getline(f, rest);
        }
#endif
        return -1.0;
    }

    Clock::time_point t_start_{};
    Clock::time_point t_last_{};
    double ttft_ms_         = 0.0;
    size_t prompt_tokens_   = 0;
    size_t thinking_tokens_ = 0;
    size_t answer_tokens_   = 0;
    bool first_token_seen_  = false;
    std::vector<double> itl_ms_;
};

// 3) 自测用例：验证跨 token 标签切分、误报前缀、预填 start_in_thinking 与未闭合 flush
int main() {
    {
        std::string think, ans;
        ThinkingStreamSplitter::Options opt;
        ThinkingStreamSplitter sp(opt,
            [&](std::string_view s) { think.append(s); },
            [&](std::string_view s) { ans.append(s); });
        for (const char* chunk : {"\n", "<th", "ink>", "分析 3 号主变", "</thi", "nk>\n\n", "{\"ok\":true}"}) {
            sp.push(chunk);
        }
        sp.flush();
        assert(think == "分析 3 号主变");
        assert(ans == "{\"ok\":true}");
    }
    {
        std::string think, ans;
        ThinkingStreamSplitter sp({},
            [&](std::string_view s) { think.append(s); },
            [&](std::string_view s) { ans.append(s); });
        for (const char* chunk : {"<t", "able>data</table>"}) {
            sp.push(chunk);
        }
        sp.flush();
        assert(think.empty());
        assert(ans == "<table>data</table>");
    }
    {
        std::string think, ans;
        ThinkingStreamSplitter::Options opt;
        opt.start_in_thinking = true;
        ThinkingStreamSplitter sp(opt,
            [&](std::string_view s) { think.append(s); },
            [&](std::string_view s) { ans.append(s); });
        sp.push("未闭合的思考流");
        sp.flush();
        assert(think == "未闭合的思考流");
        assert(ans.empty());
    }
    {
        PerfTimer timer;
        timer.start_request(800);
        timer.on_token(false);
        timer.on_token(false);
        const auto s = timer.finish();
        assert(s.prompt_tokens == 800 && s.answer_tokens == 2);
    }
    std::cout << "[OK] All ThinkingStreamSplitter & PerfTimer tests passed!\n";
    return 0;
}
```

编译验证命令（无任何第三方依赖）：

```bash
g++ -std=c++17 -O2 -Wall -Wextra thinking_splitter_and_bench.cpp -o test_splitter && ./test_splitter
```

---

## 22.7 本章工程验收清单

- [ ] 汇报性能时严格区分 **`TTFT`（Prefill）、`ITL/TPOT` 均值与 P95、`Decode TPS`** 以及真实 **`VmHWM` 物理内存峰值**。
- [ ] 已为固定 System Prompt / 工具 Schema 接入 `llama_state_seq_get_data` / `set_data` 缓存，且正确校验模型与参数指纹。
- [ ] 已理解 **Hybrid（Gated DeltaNet）模型不能任意截断回滚** 的数学原因，并能设计显式边界 Checkpoint 池。
- [ ] 为简单边缘指令默认关闭或降档 `thinking` / `reasoning_effort`，并使用跨 Token 边界安全的流式状态机剥离思考轨迹。
- [ ] 能用期望接受步长公式评估 MTP / 投机解码在目标硬件与领域分布上是否带来正加速。
- [ ] 为硬件/协议 Tool Calling 编写了严格 GBNF 文法并放在采样链最前端，同时在 C++ 执行端保留了独立的白名单与安全联锁校验。
