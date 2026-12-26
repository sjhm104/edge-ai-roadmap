---
title: Step 5 · 5 模式 edgellm_cli、自动化压测、Modern CMake 与 STAR 简历模板
description: 完整可编译 main.cpp（chat|tool|bench|kernel-bench|gateway 5 模式）、bench_compare.py、支持 -DENABLE_LLAMA=ON/OFF 的 Modern CMakeLists.txt、8 GB VMware Ubuntu 24.04.5 验收流程与 STAR 简历模板。
---

# Step 5：5 模式 `edgellm_cli`、自动化压测、Modern CMake 与 STAR 简历模板

最后一步把前面 4 步的所有模块装配成双模式构建、5 模式运行的 **`edgellm_cli`**，并交付独立 `bench_microkernel` 目标、自动化压测汇总脚本 `bench_compare.py` 与 Modern `CMakeLists.txt`。

本 Step 交付最后 **3 个零省略文件**：`src/main.cpp`、`tools/bench_compare.py`、`CMakeLists.txt`，至此全部 **22 个文件 100% 到齐**。

---

## 1. 完整源码：`src/main.cpp`（5 模式 CLI）

新建 `edgellm-runtime-pro/src/main.cpp`：
- **`chat`**：流式终端 + `<think>` 暗青色分离 + 前缀缓存（需 `-DENABLE_LLAMA=ON`）；
- **`tool`**：GBNF 强约束 JSON + 安全边界校验（需 `-DENABLE_LLAMA=ON`）；
- **`bench`**：4 组合 `PrefixCache OFF/ON × Thinking OFF/ON` P50/P95 基准压测 + CSV 导出（需 `-DENABLE_LLAMA=ON`）；
- **`kernel-bench`**：**零模型直跑！** 64B 对齐 Arena + 手写 `Q4_0`/`Q4_K` + **`Q4_0×Q8_0` (`maddubs`/`sdot`) 多线程**微内核 4 档精度与加速比基准；
- **`gateway`**：**支持零模型 `--json` 直测与 `--model` LLM 驱动双模式！** `JSON -> ToolRegistry 安全校验 -> 0x68/CRC16-Modbus 组帧 -> TCP 发送 -> ACK/NACK 与超时重传`。

```cpp
#include "aligned_arena.hpp"
#include "llm_config.hpp"
#include "metrics.hpp"
#include "proto_0x68.hpp"
#include "q4_kernel.hpp"
#include "thinking_splitter.hpp"
#include "tool_grammar.hpp"

#ifdef EDGELLM_ENABLE_LLAMA
#include "llm_engine.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

volatile std::sig_atomic_t g_sigint_received = 0;

void handle_sigint(int) { g_sigint_received = 1; }

struct CliOptions {
    edgellm::EngineConfig engine;
    std::string mode = "kernel-bench";  // chat | tool | bench | kernel-bench | gateway
    int32_t max_tokens = 512;
    std::string prompt;
    std::string json_cmd;               // gateway 零模型直测 JSON
    std::string host = "127.0.0.1";
    uint16_t port = 19068;
    int timeout_ms = 1200;
    int retries = 3;
    int runs = 5;
    int warmup = 1;
    std::string csv_path;
};

void print_usage(const char* prog) {
    std::cout
        << "用法: " << prog << " --mode <chat|tool|bench|kernel-bench|gateway> [选项]\n\n"
        << "运行模式:\n"
        << "  kernel-bench               零模型直跑：64B Arena + Q4_0/Q4_K + Q4_0xQ8_0 SIMD/MT 4 档基准\n"
        << "  gateway                    工具指令校验 -> 0x68/CRC16-Modbus 组帧 -> TCP 发送与重传\n"
        << "  chat                       交互式流式对话（需 -DENABLE_LLAMA=ON + --model）\n"
        << "  tool                       GBNF 强约束工具调用（需 -DENABLE_LLAMA=ON + --model）\n"
        << "  bench                      4 组合 TTFT/TPS 基准压测（需 -DENABLE_LLAMA=ON + --model）\n\n"
        << "常用选项:\n"
        << "  --model <path>             GGUF 模型路径\n"
        << "  --mmproj <path>            校验级编排字段：多模态路径（原生运行走 llama-server）\n"
        << "  --lazy-mode <auto|off>     load() 强制 mmap=true/mlock=false 懒加载策略（默认: auto）\n"
        << "  --spec-type <draft-mtp|none> 校验级编排字段：MTP 配置（原生运行走 llama-server）\n"
        << "  --ctx <int>                上下文长度（默认: 4096）\n"
        << "  --threads <int>            CPU 线程数（默认: 4）\n"
        << "  --ngl <int>                卸载到 GPU/Metal 的层数（默认: 0）\n"
        << "  --kv-type <f16|q8_0|q4_0>  KV Cache 量化类型（默认: f16）\n"
        << "  --flash-attn <auto|on|off> Flash Attention 策略（默认: auto）\n"
        << "  --pin-big-cores            Linux 按最高主频自动绑大核\n"
        << "  --thinking <on|off>        是否启用 <think> 推理链（默认: on）\n"
        << "  --prefix-cache <on|off>    是否启用混合状态前缀缓存（默认: on）\n"
        << "  --max-tokens <int>         单轮最大生成 Token 数（默认: 512）\n"
        << "  --prompt <text>            tool/gateway 用户自然语言指令\n"
        << "  --json <text>              gateway 零模型直测 JSON（跳过 LLM 推理）\n"
        << "  --host <ip>                gateway 目标 SCADA IP（默认: 127.0.0.1）\n"
        << "  --port <int>               gateway 目标 SCADA 端口（默认: 19068）\n"
        << "  --retries <int>            gateway 超时重传次数（默认: 3）\n"
        << "  --runs <int>               bench 测量轮数（默认: 5）\n"
        << "  --warmup <int>             bench 预热轮数（默认: 1）\n"
        << "  --csv <path>               bench CSV 输出路径\n"
        << "  --help                     显示帮助\n";
}

bool parse_on_off(const std::string& val, bool& out) {
    if (val == "on" || val == "true" || val == "1") { out = true; return true; }
    if (val == "off" || val == "false" || val == "0") { out = false; return true; }
    return false;
}

bool parse_args(int argc, char** argv, CliOptions& opts, bool& show_help) {
    show_help = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "错误: 参数 " << flag << " 缺少取值\n";
                std::exit(2);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") { show_help = true; return true; }
        else if (arg == "--mode") opts.mode = need_val("--mode");
        else if (arg == "--model") opts.engine.model_path = need_val("--model");
        else if (arg == "--mmproj") opts.engine.mmproj_path = need_val("--mmproj");
        else if (arg == "--lazy-mode") {
            const std::string v = need_val("--lazy-mode");
            if (v == "auto") opts.engine.lazy_mode_auto = true;
            else if (v == "off") opts.engine.lazy_mode_auto = false;
            else { std::cerr << "错误: --lazy-mode 仅支持 auto/off\n"; return false; }
        } else if (arg == "--spec-type") {
            const std::string v = need_val("--spec-type");
            if (v == "draft-mtp") opts.engine.spec_type_mtp = true;
            else if (v == "none") opts.engine.spec_type_mtp = false;
            else { std::cerr << "错误: --spec-type 仅支持 draft-mtp/none\n"; return false; }
        } else if (arg == "--ctx") opts.engine.n_ctx = std::stoi(need_val("--ctx"));
        else if (arg == "--threads") {
            const int32_t t = std::stoi(need_val("--threads"));
            opts.engine.n_threads = t;
            opts.engine.n_threads_batch = t;
        } else if (arg == "--ngl") opts.engine.n_gpu_layers = std::stoi(need_val("--ngl"));
        else if (arg == "--kv-type") {
            const std::string v = need_val("--kv-type");
            if (v == "f16") opts.engine.type_k = opts.engine.type_v = edgellm::KvCacheType::F16;
            else if (v == "q8_0") opts.engine.type_k = opts.engine.type_v = edgellm::KvCacheType::Q8_0;
            else if (v == "q4_0") opts.engine.type_k = opts.engine.type_v = edgellm::KvCacheType::Q4_0;
            else { std::cerr << "错误: 不支持的 --kv-type: " << v << "\n"; return false; }
        } else if (arg == "--flash-attn") {
            const std::string v = need_val("--flash-attn");
            if (v == "auto") opts.engine.flash_attn = edgellm::FlashAttnMode::Auto;
            else if (v == "on") opts.engine.flash_attn = edgellm::FlashAttnMode::Enabled;
            else if (v == "off") opts.engine.flash_attn = edgellm::FlashAttnMode::Disabled;
            else { std::cerr << "错误: 不支持的 --flash-attn: " << v << "\n"; return false; }
        } else if (arg == "--pin-big-cores") opts.engine.pin_big_cores = true;
        else if (arg == "--thinking") {
            if (!parse_on_off(need_val("--thinking"), opts.engine.enable_thinking)) {
                std::cerr << "错误: --thinking 仅支持 on/off\n";
                return false;
            }
        } else if (arg == "--prefix-cache") {
            if (!parse_on_off(need_val("--prefix-cache"), opts.engine.enable_prefix_cache)) {
                std::cerr << "错误: --prefix-cache 仅支持 on/off\n";
                return false;
            }
        } else if (arg == "--max-tokens") opts.max_tokens = std::stoi(need_val("--max-tokens"));
        else if (arg == "--prompt") opts.prompt = need_val("--prompt");
        else if (arg == "--json") opts.json_cmd = need_val("--json");
        else if (arg == "--host") opts.host = need_val("--host");
        else if (arg == "--port") opts.port = static_cast<uint16_t>(std::stoi(need_val("--port")));
        else if (arg == "--timeout-ms") opts.timeout_ms = std::stoi(need_val("--timeout-ms"));
        else if (arg == "--retries") opts.retries = std::stoi(need_val("--retries"));
        else if (arg == "--runs") opts.runs = std::stoi(need_val("--runs"));
        else if (arg == "--warmup") opts.warmup = std::stoi(need_val("--warmup"));
        else if (arg == "--csv") opts.csv_path = need_val("--csv");
        else {
            std::cerr << "错误: 未知参数 " << arg << "\n";
            return false;
        }
    }
    return true;
}

template <typename BlockT, typename QuantFn, typename GemvFn>
bool run_single_kernel_bench(edgellm::AlignedArena& arena,
                             const char* label,
                             int64_t rows,
                             int64_t cols,
                             int64_t block_size,
                             QuantFn quant_fn,
                             GemvFn gemv_fn) {
    edgellm::ArenaScope scope(arena);
    const int64_t bpr = cols / block_size;
    float* w_f32 = arena.alloc_array<float>(static_cast<size_t>(rows * cols));
    float* x_f32 = arena.alloc_array<float>(static_cast<size_t>(cols));
    BlockT* w_q4 = arena.alloc_array<BlockT>(static_cast<size_t>(rows * bpr));
    float* y_ref = arena.alloc_array<float>(static_cast<size_t>(rows));
    float* y_opt = arena.alloc_array<float>(static_cast<size_t>(rows));
    if (!w_f32 || !x_f32 || !w_q4 || !y_ref || !y_opt) return false;

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < rows * cols; ++i) w_f32[i] = dist(rng);
    for (int64_t i = 0; i < cols; ++i) x_f32[i] = dist(rng);
    for (int64_t r = 0; r < rows; ++r) quant_fn(w_f32 + r * cols, w_q4 + r * bpr, cols);

    gemv_fn(w_q4, x_f32, y_ref, rows, cols, edgellm::KernelBackend::Scalar);
    gemv_fn(w_q4, x_f32, y_opt, rows, cols, edgellm::KernelBackend::Simd);

    double max_rel = 0.0;
    for (int64_t r = 0; r < rows; ++r) {
        const double ae = std::fabs(static_cast<double>(y_opt[r]) - static_cast<double>(y_ref[r]));
        const double re = ae / std::max(1e-6, std::fabs(static_cast<double>(y_ref[r])));
        if (re > max_rel) max_rel = re;
    }

    constexpr int kIters = 12;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) gemv_fn(w_q4, x_f32, y_ref, rows, cols, edgellm::KernelBackend::Scalar);
    const auto t1 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) gemv_fn(w_q4, x_f32, y_opt, rows, cols, edgellm::KernelBackend::Simd);
    const auto t2 = std::chrono::steady_clock::now();

    const double scalar_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    const double simd_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / kIters;
    const double speedup = (simd_ms > 0.0) ? (scalar_ms / simd_ms) : 0.0;

    std::cout << "[kernel-bench] " << label << " " << rows << "x" << cols
              << " | Scalar=" << std::fixed << std::setprecision(3) << scalar_ms << "ms"
              << " | " << edgellm::active_simd_backend_name() << "=" << simd_ms << "ms"
              << " | Speedup=" << std::setprecision(2) << speedup << "x"
              << " | max_rel_err=" << std::scientific << std::setprecision(2) << max_rel
              << " | " << (max_rel < 1e-4 ? "PASS" : "FAIL") << "\n";
    return max_rel < 1e-4;
}

int run_kernel_bench_mode(int threads) {
    edgellm::AlignedArena arena(32ULL * 1024ULL * 1024ULL);
    if (!arena.valid()) {
        std::cerr << "[kernel-bench] Arena 分配失败\n";
        return 1;
    }
    constexpr int64_t kRows = 2048;
    constexpr int64_t kCols = 2048;
    constexpr int kIters = 12;
    const bool ok0 = run_single_kernel_bench<edgellm::BlockQ4_0>(
        arena, "Q4_0xF32", kRows, kCols, edgellm::kQ4_0BlockSize,
        edgellm::quantize_row_q4_0, edgellm::gemv_q4_0_f32);
    const bool okk = run_single_kernel_bench<edgellm::BlockQ4_K>(
        arena, "Q4_KxF32", kRows, kCols, edgellm::kQ4_KBlockSize,
        edgellm::quantize_row_q4_k, edgellm::gemv_q4_k_f32);

    // 追加 Q4_0 x Q8_0 整数点积对拍与计时（与 Step 2 bench_microkernel 完全一致）
    bool okq8 = false;
    {
        edgellm::ArenaScope scope(arena);
        const int64_t bpr4 = kCols / edgellm::kQ4_0BlockSize;
        const int64_t bpr8 = kCols / edgellm::kQ8_0BlockSize;
        float* w_f32 = arena.alloc_array<float>(static_cast<size_t>(kRows * kCols));
        float* x_f32 = arena.alloc_array<float>(static_cast<size_t>(kCols));
        auto* w_q4 = arena.alloc_array<edgellm::BlockQ4_0>(static_cast<size_t>(kRows * bpr4));
        auto* x_q8 = arena.alloc_array<edgellm::BlockQ8_0>(static_cast<size_t>(bpr8));
        float* y_sc = arena.alloc_array<float>(static_cast<size_t>(kRows));
        float* y_simd = arena.alloc_array<float>(static_cast<size_t>(kRows));
        if (w_f32 && x_f32 && w_q4 && x_q8 && y_sc && y_simd) {
            std::mt19937 rng(20261225u);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            for (int64_t i = 0; i < kRows * kCols; ++i) w_f32[i] = dist(rng);
            for (int64_t i = 0; i < kCols; ++i) x_f32[i] = dist(rng);
            for (int64_t r = 0; r < kRows; ++r) {
                edgellm::quantize_row_q4_0(w_f32 + r * kCols, w_q4 + r * bpr4, kCols);
            }
            edgellm::quantize_row_q8_0(x_f32, x_q8, kCols);

            edgellm::gemv_q4_0_q8_0_mt(w_q4, x_q8, y_sc, kRows, kCols, 1, edgellm::KernelBackend::Scalar);
            edgellm::gemv_q4_0_q8_0_mt(w_q4, x_q8, y_simd, kRows, kCols, threads, edgellm::KernelBackend::Simd);
            double max_rel = 0.0;
            for (int64_t r = 0; r < kRows; ++r) {
                const double ae = std::fabs(static_cast<double>(y_simd[r]) - static_cast<double>(y_sc[r]));
                const double re = ae / std::max(1e-6, std::fabs(static_cast<double>(y_sc[r])));
                if (re > max_rel) max_rel = re;
            }
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                edgellm::gemv_q4_0_q8_0_mt(w_q4, x_q8, y_sc, kRows, kCols, 1, edgellm::KernelBackend::Scalar);
            }
            const auto t1 = std::chrono::steady_clock::now();
            for (int i = 0; i < kIters; ++i) {
                edgellm::gemv_q4_0_q8_0_mt(w_q4, x_q8, y_simd, kRows, kCols, threads, edgellm::KernelBackend::Simd);
            }
            const auto t2 = std::chrono::steady_clock::now();
            const double sc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
            const double simd_ms = std::chrono::duration<double, std::milli>(t2 - t1).count() / kIters;
            std::cout << "[kernel-bench] Q4_0xQ8_0 " << kRows << "x" << kCols
                      << " (T=" << threads << ") | Scalar=" << std::fixed << std::setprecision(3) << sc_ms << "ms"
                      << " | " << edgellm::active_q4q8_backend_name() << "=" << simd_ms << "ms"
                      << " | Speedup=" << std::setprecision(2) << (simd_ms > 0.0 ? sc_ms / simd_ms : 0.0) << "x"
                      << " | max_rel_err=" << std::scientific << std::setprecision(2) << max_rel
                      << " | " << (max_rel < 1e-4 ? "PASS" : "FAIL") << "\n";
            okq8 = (max_rel < 1e-4);
        }
    }

    std::cout << "[kernel-bench] Arena peak_used=" << std::fixed << std::setprecision(2)
              << static_cast<double>(arena.peak_used()) / (1024.0 * 1024.0)
              << " MiB | RSS=" << edgellm::query_rss_mb(false) << " MB\n";
    return (ok0 && okk && okq8) ? 0 : 1;
}

int run_gateway_mode(const CliOptions& opts) {
    const edgellm::ToolRegistry reg = edgellm::make_industrial_gateway_registry();
    std::string raw_json = opts.json_cmd;

    if (raw_json.empty()) {
#ifdef EDGELLM_ENABLE_LLAMA
        if (!opts.engine.model_path.empty()) {
            edgellm::EdgeLlmEngine engine;
            std::string err;
            if (!engine.load(opts.engine, &err)) {
                std::cerr << "[gateway] 模型加载失败: " << err << "\n";
                return 1;
            }
            const std::string q = opts.prompt.empty()
                ? "把 2 号屏柜 cab-a2 的风扇占空比调整到 85%"
                : opts.prompt;
            const auto parts = edgellm::build_qwen_chat_prompt(reg.build_tools_system_prompt(), {}, q, false);
            edgellm::GenerateOptions gopts;
            gopts.max_new_tokens = 192;
            gopts.gbnf_grammar = reg.build_gbnf_grammar();
            gopts.override_sampling = true;
            gopts.sampling.temperature = 0.0f;
            gopts.sampling.penalty_last_n = 0;
            const auto res = engine.generate(parts.prefix, parts.suffix, gopts, nullptr, nullptr, &err);
            if (!err.empty()) {
                std::cerr << "[gateway] 推理失败: " << err << "\n";
                return 1;
            }
            raw_json = res.text;
        }
#endif
    }
    if (raw_json.empty()) {
        // 默认零模型演示指令（8 GB VMware 可直接验证完整协议闭环）
        raw_json = R"({"tool":"set_fan_speed","arguments":{"cabinet_id":"cab-a2","duty_pct":85}})";
        std::cout << "[gateway] 使用默认演示指令 (零模型模式): " << raw_json << "\n";
    }

    edgellm::ToolCall call;
    std::string parse_err;
    if (!edgellm::ToolRegistry::parse_tool_call_json(raw_json, call, &parse_err)) {
        std::cerr << "[gateway] JSON 解析失败: " << parse_err << "\n";
        return 1;
    }

    const auto exec_res = reg.dispatch(call);
    if (!exec_res.ok) {
        std::cerr << "[gateway] 安全校验拒绝下发: " << exec_res.message << "\n";
        return 1;
    }
    std::cout << "[gateway] 校验通过: " << exec_res.message << "\n";

    const edgellm::ProtoCmd cmd = edgellm::tool_name_to_cmd(call.name);
    const std::vector<uint8_t> tx = edgellm::encode_frame_0x68(cmd, exec_res.json_payload);
    std::cout << "[gateway] TX Frame (" << tx.size() << "B): " << edgellm::frame_to_hex(tx) << "\n";

    edgellm::ProtoClientConfig pcfg;
    pcfg.host = opts.host;
    pcfg.port = opts.port;
    pcfg.timeout_ms = opts.timeout_ms;
    pcfg.max_retries = opts.retries;

    const auto sres = edgellm::send_frame_with_retry(pcfg, cmd, exec_res.json_payload);
    if (!sres.ok) {
        std::cerr << "[gateway] 发送失败 (attempts=" << sres.attempts << "): " << sres.error << "\n";
        return 1;
    }

    const std::string rx_text(sres.response.payload.begin(), sres.response.payload.end());
    std::cout << "[gateway] RX " << (sres.got_ack ? "ACK" : "NACK")
              << " (attempts=" << sres.attempts << "): " << rx_text << "\n";
    return sres.got_ack ? 0 : 1;
}

#ifdef EDGELLM_ENABLE_LLAMA
void print_turn_metrics(const edgellm::TurnMetrics& m) {
    std::cout << std::fixed << std::setprecision(1)
              << "\n[metrics] prompt=" << m.prompt_tokens
              << " (cached=" << m.cached_prefix_tokens
              << ", eval=" << m.evaluated_prompt_tokens << ")"
              << " gen=" << m.gen_tokens
              << " | TTFT=" << m.ttft_ms << "ms"
              << " Prefill=" << m.prefill_tps << " t/s"
              << " Decode=" << m.decode_tps << " t/s"
              << " | RSS=" << m.rss_mb << "MB (HWM=" << m.rss_hwm_mb << "MB)"
              << " | cache=" << (m.prefix_cache_hit ? "HIT" : "MISS") << "\n";
}

std::string default_system_prompt() {
    return "你是部署在 220kV 智能变电站边缘终端上的 Qwen4 电力通信诊断助手。请回答简洁严谨。";
}

std::string long_sop_prefix() {
    std::ostringstream oss;
    oss << default_system_prompt() << "\n=== 站端设备安全联锁规程（固定前缀） ===\n";
    for (int i = 1; i <= 14; ++i) {
        oss << "条款 " << i << ": 间隔 bay-" << std::setw(2) << std::setfill('0') << i
            << " 主变油温超 65C 且电流超 220A 时，须先核验 IEC 104 品质位 GOOD 并优先强迫风冷。\n";
    }
    return oss.str();
}

int run_chat_mode(edgellm::EdgeLlmEngine& engine, const CliOptions& opts) {
    const std::string sys_prompt = default_system_prompt();
    bool thinking = opts.engine.enable_thinking;
    std::vector<edgellm::ChatMessage> history;

    if (opts.engine.enable_prefix_cache) {
        const auto warm = edgellm::build_qwen_chat_prompt(sys_prompt, {}, "", false);
        std::string key, err;
        if (engine.warm_prefix_cache(warm.prefix, &key, &err)) {
            std::cout << "[cache] 预热完成 key=" << key << "\n";
        }
    }

    std::cout << "EdgeLLM-Runtime Pro Chat 已就绪（/think on|off, /cache clear, exit）\n";
    std::string line;
    while (true) {
        std::cout << "\nYou> " << std::flush;
        if (!std::getline(std::cin, line) || line == "exit" || line == "quit") break;
        if (line == "/think on")  { thinking = true;  continue; }
        if (line == "/think off") { thinking = false; continue; }
        if (line == "/cache clear") { engine.clear_prefix_cache(); continue; }
        if (line.empty()) continue;

        const auto parts = edgellm::build_qwen_chat_prompt(sys_prompt, history, line, thinking);
        edgellm::ThinkingSplitter splitter("<think>", "</think>", parts.starts_in_thinking, true);

        g_sigint_received = 0;
        std::atomic<bool> cancel_flag{false};
        bool in_dim = false, hdr = false;
        auto on_think = [&](std::string_view d) {
            if (!in_dim) { std::cout << "\033[2;36m[思考] "; in_dim = true; }
            std::cout.write(d.data(), static_cast<std::streamsize>(d.size())).flush();
        };
        auto on_ans = [&](std::string_view d) {
            if (in_dim) { std::cout << "\033[0m\n"; in_dim = false; }
            if (!hdr) { std::cout << "Assistant> "; hdr = true; }
            std::cout.write(d.data(), static_cast<std::streamsize>(d.size())).flush();
        };

        edgellm::GenerateOptions gopts;
        gopts.max_new_tokens = opts.max_tokens;
        gopts.use_prefix_cache = opts.engine.enable_prefix_cache;
        std::string err;
        const auto res = engine.generate(
            parts.prefix, parts.suffix, gopts,
            [&](const std::string& p) {
                if (g_sigint_received != 0) { cancel_flag.store(true); return false; }
                splitter.feed(p, on_think, on_ans);
                return true;
            },
            &cancel_flag, &err);
        splitter.finish(on_think, on_ans);
        if (in_dim) std::cout << "\033[0m";
        std::cout << "\n";
        if (!err.empty()) std::cerr << "[error] " << err << "\n";
        print_turn_metrics(res.metrics);
        if (!splitter.answer_text().empty()) {
            history.push_back({"user", line});
            history.push_back({"assistant", splitter.answer_text()});
        }
    }
    return 0;
}

int run_tool_mode(edgellm::EdgeLlmEngine& engine, const CliOptions& opts) {
    const auto reg = edgellm::make_industrial_gateway_registry();
    const std::string q = opts.prompt.empty() ? "查询 xfmr-1 的温度 temperature_c" : opts.prompt;
    const auto parts = edgellm::build_qwen_chat_prompt(reg.build_tools_system_prompt(), {}, q, false);
    edgellm::GenerateOptions gopts;
    gopts.max_new_tokens = std::min<int32_t>(opts.max_tokens, 256);
    gopts.gbnf_grammar = reg.build_gbnf_grammar();
    gopts.override_sampling = true;
    gopts.sampling.temperature = 0.0f;
    gopts.sampling.penalty_last_n = 0;

    std::string err;
    const auto res = engine.generate(parts.prefix, parts.suffix, gopts, nullptr, nullptr, &err);
    if (!err.empty()) { std::cerr << "[tool] 错误: " << err << "\n"; return 1; }
    std::cout << "[tool] JSON: " << res.text << "\n";
    print_turn_metrics(res.metrics);

    edgellm::ToolCall call;
    if (!edgellm::ToolRegistry::parse_tool_call_json(res.text, call, &err)) {
        std::cerr << "[tool] 解析失败: " << err << "\n";
        return 1;
    }
    const auto exec = reg.dispatch(call);
    std::cout << "[exec] ok=" << (exec.ok ? "true" : "false") << " | " << exec.message << "\n";
    return exec.ok ? 0 : 1;
}

int run_bench_mode(edgellm::EdgeLlmEngine& engine, const CliOptions& opts) {
    struct BenchCase { std::string name; bool cache; bool think; };
    const std::vector<BenchCase> cases = {
        {"cache_off_think_off", false, false},
        {"cache_on_think_off",  true,  false},
        {"cache_off_think_on",  false, true},
        {"cache_on_think_on",   true,  true},
    };
    const std::string sop = long_sop_prefix();
    const std::string q = opts.prompt.empty() ? "主变油温 68C 给出 3 条处置步骤。" : opts.prompt;

    std::ofstream csv;
    if (!opts.csv_path.empty()) {
        csv.open(opts.csv_path, std::ios::out | std::ios::trunc);
        csv << "case,run,prompt_tokens,cached_tokens,eval_tokens,gen_tokens,"
               "ttft_ms,prefill_tps,decode_tps,total_ms,rss_mb,rss_hwm_mb,cache_hit\n";
    }

    std::vector<edgellm::BenchSummary> summaries;
    for (const auto& bc : cases) {
        engine.clear_prefix_cache();
        const auto parts = edgellm::build_qwen_chat_prompt(sop, {}, q, bc.think);
        edgellm::GenerateOptions gopts;
        gopts.max_new_tokens = std::min<int32_t>(opts.max_tokens, 256);
        gopts.use_prefix_cache = bc.cache;

        for (int w = 0; w < opts.warmup; ++w) {
            std::string err;
            (void)engine.generate(parts.prefix, parts.suffix, gopts, nullptr, nullptr, &err);
        }
        std::vector<edgellm::TurnMetrics> recs;
        for (int r = 0; r < opts.runs; ++r) {
            std::string err;
            const auto res = engine.generate(parts.prefix, parts.suffix, gopts, nullptr, nullptr, &err);
            if (!err.empty()) { std::cerr << "[bench] " << err << "\n"; return 1; }
            recs.push_back(res.metrics);
            if (csv.is_open()) {
                const auto& m = res.metrics;
                csv << bc.name << "," << r << "," << m.prompt_tokens << ","
                    << m.cached_prefix_tokens << "," << m.evaluated_prompt_tokens << ","
                    << m.gen_tokens << "," << m.ttft_ms << "," << m.prefill_tps << ","
                    << m.decode_tps << "," << m.total_ms << "," << m.rss_mb << ","
                    << m.rss_hwm_mb << "," << (m.prefix_cache_hit ? 1 : 0) << "\n";
            }
        }
        summaries.push_back(edgellm::summarize_metrics(bc.name, recs));
    }

    std::cout << std::left << std::setw(22) << "Case"
              << std::right << std::setw(11) << "TTFT_P50"
              << std::setw(11) << "TTFT_P95"
              << std::setw(12) << "Prefill_t/s"
              << std::setw(12) << "Dec_P50"
              << std::setw(10) << "HWM_MB"
              << std::setw(8) << "Hits" << "\n";
    for (const auto& s : summaries) {
        std::cout << std::left << std::setw(22) << s.case_name
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(9) << s.ttft_p50_ms << "ms"
                  << std::setw(9) << s.ttft_p95_ms << "ms"
                  << std::setw(12) << s.prefill_tps_p50
                  << std::setw(12) << s.decode_tps_p50
                  << std::setw(10) << s.rss_hwm_mb
                  << std::setw(6) << s.cache_hits << "/" << s.runs << "\n";
    }
    return 0;
}
#endif

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_sigint);
    CliOptions opts;
    bool show_help = false;
    if (!parse_args(argc, argv, opts, show_help)) {
        print_usage(argv[0]);
        return 2;
    }
    if (show_help) {
        print_usage(argv[0]);
        return 0;
    }

    if (opts.mode == "kernel-bench") return run_kernel_bench_mode(std::max(1, opts.engine.n_threads));
    if (opts.mode == "gateway")      return run_gateway_mode(opts);

    if (opts.mode != "chat" && opts.mode != "tool" && opts.mode != "bench") {
        std::cerr << "错误: 不支持的 --mode: " << opts.mode << "\n";
        return 2;
    }

#ifndef EDGELLM_ENABLE_LLAMA
    std::cerr << "错误: 当前构建为 -DENABLE_LLAMA=OFF，仅支持 kernel-bench 与 gateway 模式。\n"
              << "如需运行 " << opts.mode << " 模式，请重新配置 -DENABLE_LLAMA=ON 并指定 llama.cpp 源码目录。\n";
    return 2;
#else
    if (opts.engine.model_path.empty()) {
        std::cerr << "错误: " << opts.mode << " 模式必须提供 --model <path.gguf>\n";
        return 2;
    }
    edgellm::EdgeLlmEngine engine;
    std::string err;
    if (!engine.load(opts.engine, &err)) {
        std::cerr << "[init] 加载失败: " << err << "\n";
        return 1;
    }
    std::cout << "[init] " << engine.model_desc()
              << " | " << engine.qwen4_runtime_flags_summary()
              << " | pin=" << engine.pinned_cores_info() << "\n";
    if (opts.mode == "chat")  return run_chat_mode(engine, opts);
    if (opts.mode == "tool")  return run_tool_mode(engine, opts);
    return run_bench_mode(engine, opts);
#endif
}
```

---

## 2. 完整脚本：`tools/bench_compare.py`

新建 `edgellm-runtime-pro/tools/bench_compare.py`：

```python
#!/usr/bin/env python3
"""
EdgeLLM-Runtime Pro · 多线程 / 多量化档位自动化压测与 Markdown 汇总器
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    rank = (p / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return s[lo]
    return s[lo] * (1.0 - (rank - lo)) + s[hi] * (rank - lo)


def load_csv_summary(csv_path: Path) -> Dict[str, Dict[str, float]]:
    grouped: Dict[str, List[Dict[str, float]]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            grouped.setdefault(row["case"], []).append({
                "ttft_ms": float(row["ttft_ms"]),
                "prefill_tps": float(row["prefill_tps"]),
                "decode_tps": float(row["decode_tps"]),
                "rss_hwm_mb": float(row["rss_hwm_mb"]),
                "cache_hit": float(row["cache_hit"]),
            })
    out: Dict[str, Dict[str, float]] = {}
    for k, items in grouped.items():
        out[k] = {
            "ttft_p50": percentile([x["ttft_ms"] for x in items], 50.0),
            "ttft_p95": percentile([x["ttft_ms"] for x in items], 95.0),
            "prefill_p50": percentile([x["prefill_tps"] for x in items], 50.0),
            "decode_p50": percentile([x["decode_tps"] for x in items], 50.0),
            "rss_hwm": max(x["rss_hwm_mb"] for x in items),
            "hit_rate": statistics.mean(x["cache_hit"] for x in items) * 100.0,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="EdgeLLM-Runtime Pro 自动化压测汇总")
    parser.add_argument("--bin", default="build/edgellm_cli")
    parser.add_argument("--models", required=True, help="逗号分隔的 GGUF 路径")
    parser.add_argument("--threads", default="4", help="逗号分隔的线程数，如 2,4,8")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--kv-type", choices=["f16", "q8_0", "q4_0"], default="q8_0")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--pin-big-cores", action="store_true")
    parser.add_argument("--out-md", default="")
    args = parser.parse_args()

    bin_path = Path(args.bin)
    if not bin_path.exists():
        print(f"错误: 未找到 {bin_path}", file=sys.stderr)
        return 1

    models = [Path(m.strip()) for m in args.models.split(",") if m.strip()]
    threads = [int(t.strip()) for t in args.threads.split(",") if t.strip()]

    lines = [
        "| 模型 | 线程 | 场景 | TTFT P50 (ms) | TTFT P95 (ms) | Prefill (t/s) | Decode P50 (t/s) | HWM RSS (MB) | Cache 命中 |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for model in models:
            for th in threads:
                csv_file = tmp / f"bench_{model.stem}_t{th}.csv"
                cmd = [
                    str(bin_path), "--mode", "bench",
                    "--model", str(model),
                    "--ctx", str(args.ctx),
                    "--threads", str(th),
                    "--ngl", str(args.ngl),
                    "--kv-type", args.kv_type,
                    "--runs", str(args.runs),
                    "--warmup", str(args.warmup),
                    "--max-tokens", str(args.max_tokens),
                    "--csv", str(csv_file),
                ]
                if args.pin_big_cores:
                    cmd.append("--pin-big-cores")
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0 or not csv_file.exists():
                    continue
                summary = load_csv_summary(csv_file)
                for case_name in ["cache_off_think_off", "cache_on_think_off",
                                  "cache_off_think_on", "cache_on_think_on"]:
                    if case_name not in summary:
                        continue
                    s = summary[case_name]
                    lines.append(
                        f"| `{model.name}` | {th} | `{case_name}` | "
                        f"{s['ttft_p50']:.1f} | {s['ttft_p95']:.1f} | "
                        f"{s['prefill_p50']:.1f} | {s['decode_p50']:.1f} | "
                        f"{s['rss_hwm']:.1f} | {s['hit_rate']:.0f}% |"
                    )

    md = "\n".join(lines)
    print("\n" + md + "\n")
    if args.out_md:
        Path(args.out_md).write_text(md + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 3. 完整构建脚本：`CMakeLists.txt`（支持 `-DENABLE_LLAMA=OFF` 零依赖快速验收）

新建 `edgellm-runtime-pro/CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.20)
project(edgellm_runtime_pro LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ENABLE_LLAMA "Link ggml-org/llama.cpp for chat/tool/bench modes" OFF)
option(ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(EDGELLM_ARCH_OPT "Enable CPU SIMD optimization flags (AVX2+FMA / ARMv8.2 DotProd)" ON)
option(EDGELLM_ARM_DOTPROD "Enable -march=armv8.2-a+dotprod+fp16 on AArch64" ON)

set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp"
    CACHE PATH "Path to ggml-org/llama.cpp source directory")

find_package(Threads REQUIRED)

# 公共编译选项函数
function(edgellm_apply_opts target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /utf-8)
        if(EDGELLM_ARCH_OPT AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
            target_compile_options(${target_name} PRIVATE /arch:AVX2)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
        if(EDGELLM_ARCH_OPT)
            if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
                target_compile_options(${target_name} PRIVATE -O3 -mavx2 -mfma -mf16c)
            elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
                if(APPLE)
                    target_compile_options(${target_name} PRIVATE -O3)
                elseif(EDGELLM_ARM_DOTPROD)
                    target_compile_options(${target_name} PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
                else()
                    target_compile_options(${target_name} PRIVATE -O3)
                endif()
            endif()
        endif()
        if(ENABLE_ASAN)
            target_compile_options(${target_name} PRIVATE -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

# 1. 零依赖独立微内核基准程序（始终构建！链接 Threads 以支持 gemv_q4_0_q8_0_mt）
add_executable(bench_microkernel
    src/q4_kernel.cpp
    src/bench_microkernel.cpp
)
target_include_directories(bench_microkernel PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(bench_microkernel PRIVATE Threads::Threads)
edgellm_apply_opts(bench_microkernel)

# 2. 主程序 edgellm_cli
set(CLI_SOURCES
    src/q4_kernel.cpp
    src/thinking_splitter.cpp
    src/tool_grammar.cpp
    src/proto_0x68.cpp
    src/main.cpp
)

if(ENABLE_LLAMA)
    if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
        message(FATAL_ERROR
            "ENABLE_LLAMA=ON 但未找到 ${LLAMA_CPP_DIR}/CMakeLists.txt！\n"
            "请执行: git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp")
    endif()
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
    add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama_build" EXCLUDE_FROM_ALL)
    list(APPEND CLI_SOURCES src/state_cache.cpp src/llm_engine.cpp)
endif()

add_executable(edgellm_cli ${CLI_SOURCES})
target_include_directories(edgellm_cli PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(edgellm_cli PRIVATE Threads::Threads)

if(ENABLE_LLAMA)
    target_compile_definitions(edgellm_cli PRIVATE EDGELLM_ENABLE_LLAMA=1)
    target_link_libraries(edgellm_cli PRIVATE llama)
endif()

if(WIN32)
    target_link_libraries(edgellm_cli PRIVATE psapi)
endif()

edgellm_apply_opts(edgellm_cli)
```

---

## 4. VMware Ubuntu 24.04.5 LTS 一键验收命令

### ① 零模型全链路快速验收（8 GB VMware 必过，约 10 秒编译完成！）

```bash
# 1. CMake 零依赖编译（含 ASan 检漏可附加 -DENABLE_ASAN=ON）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_LLAMA=OFF
cmake --build build -j

# 2. Qwen4 架构内存精算（含 --lazy-ple 模拟 SSD mmap）
python3 tools/mem_estimator.py --compare-all --ctx 32768 --quant Q4_K_M --lazy-ple

# 3. 独立微内核 4 档精度 (< 1e-4)、Q8 误差与 AVX2 maddubs / NEON sdot 加速比验证
./build/bench_microkernel --threads 4
./build/edgellm_cli --mode kernel-bench --threads 4

# 4. 工业 0x68/CRC16-Modbus 网关 + 重传闭环验证（开两个终端，或后台起 mock 主站）
python3 tools/mock_scada_station.py --port 19068 --drop-first 1 --once &
sleep 0.5
./build/edgellm_cli --mode gateway --host 127.0.0.1 --port 19068 --retries 3 \
  --json '{"tool":"set_fan_speed","arguments":{"cabinet_id":"cab-a2","duty_pct":85}}'
```

### ② 完整 `libllama` 编译与 `Qwen4-35B-A3B` 生产压测（大内存机 / 24GB VRAM / 云 GPU）

```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
cmake -S . -B build-llama -DCMAKE_BUILD_TYPE=Release -DENABLE_LLAMA=ON -DGGML_CUDA=ON
cmake --build build-llama -j

# 配合 Step 1 的 prepare_qwen4_gguf.sh 拉取并跑通 --lazy-mode auto + --spec-type draft-mtp
./tools/prepare_qwen4_gguf.sh serve-qwen4 models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS.gguf
```

---

## 5. 端侧 AI 简历 STAR 模板（用真实本机数据回填方括号）

- **项目名称**：`EdgeLLM-Runtime Pro` — 面向 Qwen4 混合架构的端侧 C++17 推理引擎、手写 SIMD INT4 微内核与工业规约网关
- **S / T（背景与目标）**：围绕 2026 年 12 月开源的 `Qwen4-35B-A3B`（3:1 Gated DeltaNet/QSA + 20.5B PLE/Engram 查表 + MTP 投机头），解决端侧大模型部署中内存估算失真、长系统规约重复 Prefill、思考流标签被分词切碎以及工具调用缺少工业协议闭环的 4 类核心工程痛点。
- **A（核心行动）**：
  1. 构建 Qwen4-First 内存与带宽精算器 `mem_estimator.py`，拆解 MoE 主干、`--lazy-mode auto` 懒加载 PLE/Engram（SSD `mmap`）、QSA 稀疏 KV 与 DeltaNet 固定递归状态，精准预测显存/RAM/SSD 三级卸载边界；
  2. **零依赖手写 64B 对齐 `AlignedArena` 线性内存池与 GGML 兼容 `Q4_0`/`Q4_K`/`Q8_0` 微内核**：完整实现 `Q4×F32` 与 **`Q4_0×Q8_0` 整数点积**（x86 AVX2 `_mm256_maddubs_epi16` + 零点抵消 + `_mm256_madd_epi16`；ARM64 NEON `vdotq_s32` + 非 DotProd `vmull_s8`/`vpadalq_s16` 回退）及 **`std::thread` 轻量行切片 GEMV**，通过 4 档独立基准完成 SIMD/Scalar 严格对拍（`< 1e-4`）与 `Q8` 量化误差评估；
  3. 基于现代 `libllama` C API 封装 Move-Only RAII `EdgeLlmEngine`（`lazy_mode_auto` 强制 `use_mmap=true / use_mlock=false`，`spec_type_mtp`/`mmproj_path` 作为校验级配置编排字段，原生 MTP/多模态执行走 `llama-server`），落地 Linux `cpufreq` 大核绑核、`llama_state_seq_get/set_data` KV + DeltaNet 双轨快照缓存与防 double-accept 隔离采样链；
  4. 自研跨 Token 边界安全 `<think>`/`</think>` 流式有限状态机、`ToolRegistry` 动态 GBNF 语法生成与 RFC 8259 严格解析，并通过 **`0x68` 起始 + 长度 + 指令码 + Payload + CRC16-Modbus** 二进制帧经 TCP 下发，支持 ACK/NACK 与超时重传。
- **R（量化结果，请替换为实测数据，切勿编造）**：在 `[硬件环境]` 上通过 AddressSanitizer 验收 `[ASan 结果：0 泄漏 / 0 UB]`；手写 `Q4_0×F32` / **`Q4_0×Q8_0`（`maddubs`/`sdot`）** / `Q4_K×F32` 微内核较标量基准分别提速 **`[X1]x` / `[X2]x` / `[Y]x`**，SIMD vs Scalar 最大相对误差 `< 1e-4`（`Q8_0` 量化误差 RMSE=`[E]`）；`0x68` 网关通过丢包注入验证自动重传与 ACK 闭环；在 `[目标算力平台]` 实测 `PrefixStateCache` 将长规约 TTFT P50 降低 **`[Z]x`**，GBNF 工具调用 JSON 结构合法率达 `[R]%`。

---

🎉 **恭喜完成 `EdgeLLM-Runtime Pro` 全套 22 个文件的工业级端侧 AI 部署蓝图！** 返回 [项目总览](/edge-ai/project/) 或前往 [学习路线图](/edge-ai/roadmap/) 规划下一阶段实测打卡。
