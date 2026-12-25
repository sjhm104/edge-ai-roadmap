---
title: Step 4 · CLI 流式终端、TTFT/TPS 自动化压测、CMake 构建与 STAR 简历模板
description: 完整可编译 main.cpp（chat/tool/bench 三模式）、多线程/量化自动对比脚本 bench_compare.py、Modern CMakeLists.txt（支持 x86 AVX2 / CUDA / Vulkan / Apple Metal / ARM64 RK3588 / ASan）、API 对齐排坑与 STAR 简历模板。
---

# Step 4：CLI 流式终端、TTFT/TPS 自动化压测、CMake 构建与 STAR 简历模板

最后一步把前 3 步全部模块装配成可直接运行的工业级可执行文件 `edgellm_cli`，配齐自动化对比压测脚本与跨平台 Modern CMake 构建配置，并给出可以直接写进简历的高含金量 STAR 模板。

---

## 1. 完整源码：`src/main.cpp`

新建 `edgellm-runtime/src/main.cpp`，支持 3 种运行模式与 Ctrl+C 协作取消：
- **`--mode chat`**：交互式流式终端，暗青色实时打印 `<think>` 思考过程、正文亮色输出，并支持 `/think on|off`、`/cache clear` 与每轮 `TTFT / TPS / RSS` 遥测；
- **`--mode tool`**：自动生成工业设备控制 GBNF 语法 + `temperature=0` 贪婪解码 + JSON 严格解析 + 参数边界校验执行；
- **`--mode bench`**：固定约 700 Token 变电站 SOP 前缀，自动对比 **Prefix Cache OFF vs ON**、**Thinking OFF vs ON** 四组组合的 P50/P95 `TTFT / Prefill TPS / Decode TPS / HWM RSS`，并支持导出 CSV。

```cpp
#include "llm_config.hpp"
#include "llm_engine.hpp"
#include "metrics.hpp"
#include "thinking_splitter.hpp"
#include "tool_grammar.hpp"

#include <atomic>
#include <csignal>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

volatile std::sig_atomic_t g_sigint_received = 0;

void handle_sigint(int) {
    g_sigint_received = 1;
}

struct CliOptions {
    edgellm::EngineConfig engine;
    std::string mode = "chat";      // chat | tool | bench
    int32_t max_tokens = 512;
    std::string prompt;
    int runs = 5;
    int warmup = 1;
    std::string csv_path;
};

void print_usage(const char* prog) {
    std::cout
        << "用法: " << prog << " --model <path.gguf> [选项]\n\n"
        << "核心参数:\n"
        << "  --model <path>             GGUF 模型文件路径（必填）\n"
        << "  --mode <chat|tool|bench>   运行模式（默认: chat）\n"
        << "  --ctx <int>                上下文窗口大小（默认: 4096）\n"
        << "  --batch <int>              Prefill 批大小（默认: 512）\n"
        << "  --threads <int>            CPU 推理线程数（默认: 4）\n"
        << "  --ngl <int>                卸载到 GPU/Metal 的层数（默认: 0）\n"
        << "  --kv-type <f16|q8_0|q4_0>  KV Cache 量化类型（默认: f16）\n"
        << "  --flash-attn <auto|on|off> Flash Attention 策略（默认: auto）\n"
        << "  --pin-big-cores            Linux 下按最高主频自动绑大核\n"
        << "  --pin-count <int>          绑定的大核数量（默认: 4）\n"
        << "  --thinking <on|off>        是否启用 <think> 推理链（默认: on）\n"
        << "  --prefix-cache <on|off>    是否启用混合状态前缀缓存（默认: on）\n"
        << "  --max-tokens <int>         单轮最大生成 Token 数（默认: 512）\n"
        << "  --temp <float>             采样温度，0 表示贪婪（默认: 0.6）\n"
        << "  --top-p <float>            Nucleus Top-P（默认: 0.95）\n"
        << "  --top-k <int>              Top-K（默认: 40）\n"
        << "  --prompt <text>            tool 模式单次指令或自定义查询\n"
        << "  --runs <int>               bench 每组测量次数（默认: 5）\n"
        << "  --warmup <int>             bench 每组预热次数（默认: 1）\n"
        << "  --csv <path>               bench 原始明细 CSV 输出路径\n"
        << "  --verbose-llama            打开 libllama 底层详细日志\n"
        << "  --help                     显示帮助\n";
}

bool parse_on_off(const std::string& val, bool& out) {
    if (val == "on" || val == "true" || val == "1") {
        out = true;
        return true;
    }
    if (val == "off" || val == "false" || val == "0") {
        out = false;
        return true;
    }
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

        if (arg == "--help" || arg == "-h") {
            show_help = true;
            return true;
        } else if (arg == "--model") {
            opts.engine.model_path = need_val("--model");
        } else if (arg == "--mode") {
            opts.mode = need_val("--mode");
        } else if (arg == "--ctx") {
            opts.engine.n_ctx = std::stoi(need_val("--ctx"));
        } else if (arg == "--batch") {
            const int32_t b = std::stoi(need_val("--batch"));
            opts.engine.n_batch = b;
            opts.engine.n_ubatch = b;
        } else if (arg == "--threads") {
            const int32_t t = std::stoi(need_val("--threads"));
            opts.engine.n_threads = t;
            opts.engine.n_threads_batch = t;
        } else if (arg == "--ngl") {
            opts.engine.n_gpu_layers = std::stoi(need_val("--ngl"));
        } else if (arg == "--kv-type") {
            const std::string v = need_val("--kv-type");
            if (v == "f16") opts.engine.type_k = opts.engine.type_v = edgellm::KvCacheType::F16;
            else if (v == "q8_0") opts.engine.type_k = opts.engine.type_v = edgellm::KvCacheType::Q8_0;
            else if (v == "q4_0") opts.engine.type_k = opts.engine.type_v = edgellm::KvCacheType::Q4_0;
            else {
                std::cerr << "错误: 不支持的 --kv-type: " << v << "\n";
                return false;
            }
        } else if (arg == "--flash-attn") {
            const std::string v = need_val("--flash-attn");
            if (v == "auto") opts.engine.flash_attn = edgellm::FlashAttnMode::Auto;
            else if (v == "on") opts.engine.flash_attn = edgellm::FlashAttnMode::Enabled;
            else if (v == "off") opts.engine.flash_attn = edgellm::FlashAttnMode::Disabled;
            else {
                std::cerr << "错误: 不支持的 --flash-attn: " << v << "\n";
                return false;
            }
        } else if (arg == "--pin-big-cores") {
            opts.engine.pin_big_cores = true;
        } else if (arg == "--pin-count") {
            opts.engine.pin_core_count = std::stoi(need_val("--pin-count"));
        } else if (arg == "--thinking") {
            if (!parse_on_off(need_val("--thinking"), opts.engine.enable_thinking)) {
                std::cerr << "错误: --thinking 仅支持 on/off\n";
                return false;
            }
        } else if (arg == "--prefix-cache") {
            if (!parse_on_off(need_val("--prefix-cache"), opts.engine.enable_prefix_cache)) {
                std::cerr << "错误: --prefix-cache 仅支持 on/off\n";
                return false;
            }
        } else if (arg == "--max-tokens") {
            opts.max_tokens = std::stoi(need_val("--max-tokens"));
        } else if (arg == "--temp") {
            opts.engine.sampling.temperature = std::stof(need_val("--temp"));
        } else if (arg == "--top-p") {
            opts.engine.sampling.top_p = std::stof(need_val("--top-p"));
        } else if (arg == "--top-k") {
            opts.engine.sampling.top_k = std::stoi(need_val("--top-k"));
        } else if (arg == "--prompt") {
            opts.prompt = need_val("--prompt");
        } else if (arg == "--runs") {
            opts.runs = std::stoi(need_val("--runs"));
        } else if (arg == "--warmup") {
            opts.warmup = std::stoi(need_val("--warmup"));
        } else if (arg == "--csv") {
            opts.csv_path = need_val("--csv");
        } else if (arg == "--verbose-llama") {
            opts.engine.quiet_llama_logs = false;
        } else {
            std::cerr << "错误: 未知参数 " << arg << "\n";
            return false;
        }
    }
    if (opts.engine.model_path.empty()) {
        std::cerr << "错误: 必须通过 --model 指定 GGUF 模型路径\n";
        return false;
    }
    if (opts.mode != "chat" && opts.mode != "tool" && opts.mode != "bench") {
        std::cerr << "错误: --mode 仅支持 chat / tool / bench\n";
        return false;
    }
    return true;
}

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
              << " | cache=" << (m.prefix_cache_hit ? "HIT" : "MISS")
              << (m.cancelled ? " [CANCELLED]" : "")
              << "\n";
}

std::string default_industrial_system_prompt() {
    return
        "你是一名部署在 220kV 智能变电站边缘计算终端上的资深电力通信与 AI 诊断助手。\n"
        "请用简洁、严谨、可执行的工程中文回答问题，优先给出排查步骤与风险边界。\n"
        "规约基线：IEC 60870-5-104、DL/T 645、Modbus TCP；严禁编造实测数值。";
}

std::string long_substation_sop_prefix() {
    // 约 600~800 Token 的固定站端 SOP 前缀，用于凸显 PrefixStateCache 对 TTFT 的真实收益
    std::ostringstream oss;
    oss << default_industrial_system_prompt() << "\n"
        << "=== 站端设备运维与安全联锁规程（固定前缀） ===\n";
    for (int i = 1; i <= 14; ++i) {
        oss << "条款 " << i << ": 针对间隔 bay-" << std::setw(2) << std::setfill('0') << i
            << "，若主变顶层油温持续 3 分钟超过 65C 且负载电流大于 220A，"
            << "必须先核验 IEC 104 遥测品质位 GOOD 与通信心跳正常，再按优先级启动强迫风冷、"
            << "核查冷却屏柜风扇 PWM 占空比是否低于 75%，禁止在保护闭锁信号置位时执行远方分合闸。\n";
    }
    oss << "=== 规程结束 ===\n";
    return oss.str();
}

int run_chat_mode(edgellm::EdgeLlmEngine& engine, CliOptions& opts) {
    const std::string sys_prompt = default_industrial_system_prompt();
    bool thinking = opts.engine.enable_thinking;
    std::vector<edgellm::ChatMessage> history;

    if (opts.engine.enable_prefix_cache) {
        const auto warm_parts = edgellm::build_qwen_chat_prompt(sys_prompt, {}, "", false);
        std::string key;
        std::string err;
        if (engine.warm_prefix_cache(warm_parts.prefix, &key, &err)) {
            std::cout << "[cache] 固定系统前缀已预热 key=" << key
                      << " size=" << std::fixed << std::setprecision(2)
                      << static_cast<double>(engine.prefix_cache_bytes()) / (1024.0 * 1024.0)
                      << " MiB\n";
        }
    }

    std::cout << "\nEdgeLLM-Runtime Chat 已就绪（输入 /think on|off 切换思考模式，/cache clear 清缓存，exit 退出）\n";

    std::string line;
    while (true) {
        std::cout << "\nYou> " << std::flush;
        if (!std::getline(std::cin, line)) {
            break;
        }
        if (line == "exit" || line == "quit") {
            break;
        }
        if (line == "/think on") {
            thinking = true;
            std::cout << "[mode] Thinking 模式已开启\n";
            continue;
        }
        if (line == "/think off") {
            thinking = false;
            std::cout << "[mode] Thinking 模式已关闭（空 <think> 块快速直答）\n";
            continue;
        }
        if (line == "/cache clear") {
            engine.clear_prefix_cache();
            std::cout << "[cache] 前缀缓存已清空\n";
            continue;
        }
        if (line.empty()) {
            continue;
        }

        const auto parts = edgellm::build_qwen_chat_prompt(sys_prompt, history, line, thinking);
        edgellm::ThinkingSplitter splitter("<think>", "</think>", parts.starts_in_thinking, true);

        g_sigint_received = 0;
        std::atomic<bool> cancel_flag{false};
        bool in_dim_color = false;
        bool printed_answer_header = false;

        auto on_think = [&](std::string_view delta) {
            if (!in_dim_color) {
                std::cout << "\033[2;36m[思考] ";
                in_dim_color = true;
            }
            std::cout.write(delta.data(), static_cast<std::streamsize>(delta.size()));
            std::cout.flush();
        };
        auto on_answer = [&](std::string_view delta) {
            if (in_dim_color) {
                std::cout << "\033[0m\n";
                in_dim_color = false;
            }
            if (!printed_answer_header) {
                std::cout << "Assistant> ";
                printed_answer_header = true;
            }
            std::cout.write(delta.data(), static_cast<std::streamsize>(delta.size()));
            std::cout.flush();
        };

        edgellm::GenerateOptions gen_opts;
        gen_opts.max_new_tokens = opts.max_tokens;
        gen_opts.use_prefix_cache = opts.engine.enable_prefix_cache;

        std::string err;
        const auto res = engine.generate(
            parts.prefix, parts.suffix, gen_opts,
            [&](const std::string& piece) -> bool {
                if (g_sigint_received != 0) {
                    cancel_flag.store(true, std::memory_order_relaxed);
                    return false;
                }
                splitter.feed(piece, on_think, on_answer);
                return true;
            },
            &cancel_flag,
            &err);

        splitter.finish(on_think, on_answer);
        if (in_dim_color) {
            std::cout << "\033[0m";
        }
        std::cout << "\n";

        if (!err.empty()) {
            std::cerr << "[error] " << err << "\n";
        }
        print_turn_metrics(res.metrics);

        if (!splitter.answer_text().empty()) {
            // 仅将干净正文写入多轮历史，避免 Thinking 长链挤爆上下文窗口
            history.push_back({"user", line});
            history.push_back({"assistant", splitter.answer_text()});
        }
    }
    return 0;
}

int run_tool_mode(edgellm::EdgeLlmEngine& engine, CliOptions& opts) {
    const edgellm::ToolRegistry reg = edgellm::make_industrial_gateway_registry();
    const std::string sys_prompt = reg.build_tools_system_prompt();
    const std::string grammar = reg.build_gbnf_grammar();
    const std::string user_query = opts.prompt.empty()
        ? "帮我把 2 号屏柜 cab-a2 的散热风扇占空比调整到 85%"
        : opts.prompt;

    std::cout << "[tool] 用户指令: " << user_query << "\n";
    std::cout << "[tool] 已挂载 GBNF 约束语法 (" << grammar.size() << " bytes)\n";

    // 工具调用固定关闭 Thinking 并使用 temperature=0 贪婪解码以保证绝对确定性
    const auto parts = edgellm::build_qwen_chat_prompt(sys_prompt, {}, user_query, false);

    edgellm::GenerateOptions gen_opts;
    gen_opts.max_new_tokens = std::min<int32_t>(opts.max_tokens, 256);
    gen_opts.use_prefix_cache = opts.engine.enable_prefix_cache;
    gen_opts.gbnf_grammar = grammar;
    gen_opts.gbnf_root = "root";
    gen_opts.override_sampling = true;
    gen_opts.sampling.temperature = 0.0f;
    gen_opts.sampling.penalty_last_n = 0;

    g_sigint_received = 0;
    std::atomic<bool> cancel_flag{false};
    std::string err;
    const auto res = engine.generate(
        parts.prefix, parts.suffix, gen_opts,
        [&](const std::string&) -> bool {
            if (g_sigint_received != 0) {
                cancel_flag.store(true, std::memory_order_relaxed);
                return false;
            }
            return true;
        },
        &cancel_flag,
        &err);

    if (!err.empty()) {
        std::cerr << "[error] " << err << "\n";
        return 1;
    }

    std::cout << "[tool] 模型生成 JSON: " << res.text << "\n";
    print_turn_metrics(res.metrics);

    edgellm::ToolCall call;
    std::string parse_err;
    if (!edgellm::ToolRegistry::parse_tool_call_json(res.text, call, &parse_err)) {
        std::cerr << "[tool] JSON 解析失败: " << parse_err << "\n";
        return 1;
    }

    std::cout << "[tool] 解析成功 -> tool=" << call.name << " args={";
    bool first = true;
    for (const auto& kv : call.args) {
        if (!first) std::cout << ", ";
        std::cout << kv.first << "=" << kv.second;
        first = false;
    }
    std::cout << "}\n";

    const auto exec_res = reg.dispatch(call);
    std::cout << "[exec] ok=" << (exec_res.ok ? "true" : "false")
              << " | message=" << exec_res.message
              << " | payload=" << exec_res.json_payload << "\n";
    return exec_res.ok ? 0 : 1;
}

int run_bench_mode(edgellm::EdgeLlmEngine& engine, CliOptions& opts) {
    struct BenchCase {
        std::string name;
        bool use_cache;
        bool enable_thinking;
    };
    const std::vector<BenchCase> cases = {
        {"cache_off_think_off", false, false},
        {"cache_on_think_off",  true,  false},
        {"cache_off_think_on",  false, true},
        {"cache_on_think_on",   true,  true},
    };

    const std::string sop_prefix = long_substation_sop_prefix();
    const std::string query = opts.prompt.empty()
        ? "间隔 bay-03 主变油温升至 68C 且负荷 240A，请给出 3 条简洁处置步骤。"
        : opts.prompt;

    std::ofstream csv;
    if (!opts.csv_path.empty()) {
        csv.open(opts.csv_path, std::ios::out | std::ios::trunc);
        if (!csv.is_open()) {
            std::cerr << "[bench] 无法打开 CSV 输出文件: " << opts.csv_path << "\n";
            return 1;
        }
        csv << "case,run,prompt_tokens,cached_tokens,eval_tokens,gen_tokens,"
               "ttft_ms,prefill_tps,decode_tps,total_ms,rss_mb,rss_hwm_mb,cache_hit\n";
    }

    std::vector<edgellm::BenchSummary> summaries;
    const int gen_limit = std::min<int32_t>(opts.max_tokens, 256);

    std::cout << "\n[bench] 开始自动化基准测试 | warmup=" << opts.warmup
              << " runs=" << opts.runs << " max_tokens=" << gen_limit
              << " threads=" << opts.engine.n_threads
              << " ngl=" << opts.engine.n_gpu_layers
              << " pinned=" << engine.pinned_cores_info() << "\n\n";

    for (const auto& bc : cases) {
        engine.clear_prefix_cache();
        const auto parts = edgellm::build_qwen_chat_prompt(sop_prefix, {}, query, bc.enable_thinking);

        edgellm::GenerateOptions gen_opts;
        gen_opts.max_new_tokens = gen_limit;
        gen_opts.use_prefix_cache = bc.use_cache;

        // 预热（若开启缓存，首轮预热会顺带填充混合状态快照）
        for (int w = 0; w < opts.warmup; ++w) {
            std::string err;
            (void)engine.generate(parts.prefix, parts.suffix, gen_opts, nullptr, nullptr, &err);
            if (!err.empty()) {
                std::cerr << "[bench] 预热失败 (" << bc.name << "): " << err << "\n";
                return 1;
            }
        }
        // 若用户设置 warmup=0 且开启缓存，显式预热一次以测量真实稳态命中表现
        if (opts.warmup == 0 && bc.use_cache) {
            std::string err;
            (void)engine.warm_prefix_cache(parts.prefix, nullptr, &err);
        }

        std::vector<edgellm::TurnMetrics> records;
        records.reserve(static_cast<size_t>(opts.runs));
        for (int r = 0; r < opts.runs; ++r) {
            std::string err;
            const auto res = engine.generate(parts.prefix, parts.suffix, gen_opts, nullptr, nullptr, &err);
            if (!err.empty()) {
                std::cerr << "[bench] 压测失败 (" << bc.name << " run " << r << "): " << err << "\n";
                return 1;
            }
            records.push_back(res.metrics);
            if (csv.is_open()) {
                const auto& m = res.metrics;
                csv << bc.name << "," << r << ","
                    << m.prompt_tokens << "," << m.cached_prefix_tokens << ","
                    << m.evaluated_prompt_tokens << "," << m.gen_tokens << ","
                    << std::fixed << std::setprecision(2)
                    << m.ttft_ms << "," << m.prefill_tps << "," << m.decode_tps << ","
                    << m.total_ms << "," << m.rss_mb << "," << m.rss_hwm_mb << ","
                    << (m.prefix_cache_hit ? 1 : 0) << "\n";
            }
        }
        summaries.push_back(edgellm::summarize_metrics(bc.name, records));
    }

    std::cout << std::left << std::setw(22) << "Case"
              << std::right << std::setw(11) << "TTFT_P50"
              << std::setw(11) << "TTFT_P95"
              << std::setw(12) << "Prefill_t/s"
              << std::setw(12) << "Dec_P50"
              << std::setw(12) << "Dec_P95"
              << std::setw(10) << "HWM_MB"
              << std::setw(8) << "Hits"
              << std::setw(9) << "AvgGen" << "\n";
    std::cout << std::string(107, '-') << "\n";
    for (const auto& s : summaries) {
        std::cout << std::left << std::setw(22) << s.case_name
                  << std::right << std::fixed << std::setprecision(1)
                  << std::setw(9) << s.ttft_p50_ms << "ms"
                  << std::setw(9) << s.ttft_p95_ms << "ms"
                  << std::setw(12) << s.prefill_tps_p50
                  << std::setw(12) << s.decode_tps_p50
                  << std::setw(12) << s.decode_tps_p95
                  << std::setw(10) << s.rss_hwm_mb
                  << std::setw(6) << s.cache_hits << "/" << s.runs
                  << std::setw(9) << s.avg_gen_tokens << "\n";
    }
    if (csv.is_open()) {
        std::cout << "\n[bench] 原始 CSV 已导出: " << opts.csv_path << "\n";
    }
    return 0;
}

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

    edgellm::EdgeLlmEngine engine;
    std::string err;
    if (!engine.load(opts.engine, &err)) {
        std::cerr << "[init] 引擎加载失败: " << err << "\n";
        return 1;
    }
    std::cout << "[init] 模型已加载: " << engine.model_desc()
              << " | n_ctx=" << engine.n_ctx()
              << " n_vocab=" << engine.n_vocab()
              << " threads=" << opts.engine.n_threads
              << " ngl=" << opts.engine.n_gpu_layers
              << " pin=" << engine.pinned_cores_info() << "\n";

    if (opts.mode == "chat")  return run_chat_mode(engine, opts);
    if (opts.mode == "tool")  return run_tool_mode(engine, opts);
    return run_bench_mode(engine, opts);
}
```

---

## 2. 完整脚本：`tools/bench_compare.py`

新建 `edgellm-runtime/tools/bench_compare.py`，一键遍历多线程（如 `2,4,6,8`）或多量化档位（如 `Q4_K_M`, `Q8_0`），汇总输出可直接贴进 GitHub README 的 Markdown 压测表：

```python
#!/usr/bin/env python3
"""
EdgeLLM-Runtime · 多线程 / 多量化档位自动化压测汇总脚本

用法示例：
  # 1. 扫描线程数 2,4,6,8
  python3 tools/bench_compare.py \
    --bin build/edgellm_cli \
    --models models/qwen3.5-2b/Qwen3.5-2B-Q4_K_M.gguf \
    --threads 2,4,6,8 --runs 5 --warmup 1 --pin-big-cores

  # 2. 横向对比 Q4_K_M 与 Q8_0 两个量化文件
  python3 tools/bench_compare.py \
    --bin build/edgellm_cli \
    --models models/qwen3.5-2b-Q4_K_M.gguf,models/qwen3.5-2b-Q8_0.gguf \
    --threads 4 --runs 5 --warmup 1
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
        reader = csv.DictReader(f)
        for row in reader:
            name = row["case"]
            grouped.setdefault(name, []).append({
                "ttft_ms": float(row["ttft_ms"]),
                "prefill_tps": float(row["prefill_tps"]),
                "decode_tps": float(row["decode_tps"]),
                "rss_hwm_mb": float(row["rss_hwm_mb"]),
                "gen_tokens": float(row["gen_tokens"]),
                "cache_hit": float(row["cache_hit"]),
            })
    summary: Dict[str, Dict[str, float]] = {}
    for case_name, items in grouped.items():
        summary[case_name] = {
            "ttft_p50": percentile([x["ttft_ms"] for x in items], 50.0),
            "ttft_p95": percentile([x["ttft_ms"] for x in items], 95.0),
            "prefill_p50": percentile([x["prefill_tps"] for x in items], 50.0),
            "decode_p50": percentile([x["decode_tps"] for x in items], 50.0),
            "rss_hwm": max(x["rss_hwm_mb"] for x in items),
            "avg_gen": statistics.mean(x["gen_tokens"] for x in items),
            "hit_rate": statistics.mean(x["cache_hit"] for x in items) * 100.0,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="EdgeLLM-Runtime 自动压测对比器")
    parser.add_argument("--bin", default="build/edgellm_cli", help="edgellm_cli 可执行文件路径")
    parser.add_argument("--models", required=True, help="逗号分隔的 GGUF 文件路径列表")
    parser.add_argument("--threads", default="4", help="逗号分隔的线程数列表，如 2,4,6,8")
    parser.add_argument("--ctx", type=int, default=4096)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--kv-type", choices=["f16", "q8_0", "q4_0"], default="f16")
    parser.add_argument("--pin-big-cores", action="store_true")
    parser.add_argument("--out-md", default="", help="可选：把 Markdown 表格写入指定文件")
    args = parser.parse_args()

    bin_path = Path(args.bin)
    if not bin_path.exists():
        print(f"错误: 未找到可执行文件 {bin_path}", file=sys.stderr)
        return 1

    model_list = [Path(m.strip()) for m in args.models.split(",") if m.strip()]
    thread_list = [int(t.strip()) for t in args.threads.split(",") if t.strip()]

    lines: List[str] = [
        "| 模型文件 | 线程 | 场景 | TTFT P50 (ms) | TTFT P95 (ms) | Prefill (t/s) | Decode P50 (t/s) | HWM RSS (MB) | Cache 命中 |",
        "| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for model in model_list:
            for th in thread_list:
                csv_file = tmp / f"bench_{model.stem}_t{th}.csv"
                cmd = [
                    str(bin_path),
                    "--model", str(model),
                    "--mode", "bench",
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

                print(f"[run] {' '.join(cmd)}", file=sys.stderr)
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0 or not csv_file.exists():
                    print(f"[warn] 压测失败: model={model.name} threads={th}", file=sys.stderr)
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

    table_md = "\n".join(lines)
    print("\n" + table_md + "\n")
    if args.out_md:
        Path(args.out_md).write_text(table_md + "\n", encoding="utf-8")
        print(f"[done] Markdown 表格已写入: {args.out_md}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 3. 完整构建脚本：`CMakeLists.txt`

新建 `edgellm-runtime/CMakeLists.txt`：

```cmake
cmake_minimum_required(VERSION 3.16)
project(edgellm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# 指向本地 llama.cpp 源码目录（默认 third_party/llama.cpp）
set(LLAMA_CPP_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp"
    CACHE PATH "Path to ggml-org/llama.cpp source directory")

option(ENABLE_ASAN "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(EDGELLM_ARCH_OPT "Enable CPU SIMD optimization flags (AVX2 / ARMv8.2 DotProd)" ON)
option(EDGELLM_ARM_DOTPROD "Enable -march=armv8.2-a+dotprod+fp16 on AArch64" ON)

if(NOT EXISTS "${LLAMA_CPP_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "未在 ${LLAMA_CPP_DIR} 找到 llama.cpp/CMakeLists.txt！\n"
        "请先执行:\n"
        "  git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp\n"
        "或配置 -DLLAMA_CPP_DIR=/你的路径/llama.cpp")
endif()

# 关闭 llama.cpp 无关目标，加速纯引擎构建
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

add_subdirectory("${LLAMA_CPP_DIR}" "${CMAKE_BINARY_DIR}/llama_build" EXCLUDE_FROM_ALL)

find_package(Threads REQUIRED)

add_executable(edgellm_cli
    src/state_cache.cpp
    src/llm_engine.cpp
    src/thinking_splitter.cpp
    src/tool_grammar.cpp
    src/main.cpp
)

target_include_directories(edgellm_cli PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)

target_link_libraries(edgellm_cli PRIVATE
    llama
    Threads::Threads
)

if(WIN32)
    target_link_libraries(edgellm_cli PRIVATE psapi)
endif()

# 编译告警与架构指令集优化仅作用于自身目标
if(MSVC)
    target_compile_options(edgellm_cli PRIVATE /W4 /utf-8)
    if(EDGELLM_ARCH_OPT AND CMAKE_SYSTEM_PROCESSOR MATCHES "AMD64|x86_64")
        target_compile_options(edgellm_cli PRIVATE /arch:AVX2)
    endif()
    if(ENABLE_ASAN)
        target_compile_options(edgellm_cli PRIVATE /fsanitize=address)
    endif()
else()
    target_compile_options(edgellm_cli PRIVATE -Wall -Wextra -Wpedantic)
    if(EDGELLM_ARCH_OPT)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
            target_compile_options(edgellm_cli PRIVATE -O3 -mavx2 -mfma -mf16c)
        elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
            if(APPLE)
                # Apple Silicon 默认启用 ARMv8.5+ / NEON / FP16
                target_compile_options(edgellm_cli PRIVATE -O3)
            elseif(EDGELLM_ARM_DOTPROD)
                target_compile_options(edgellm_cli PRIVATE -O3 -march=armv8.2-a+dotprod+fp16)
            else()
                target_compile_options(edgellm_cli PRIVATE -O3)
            endif()
        endif()
    endif()
    if(ENABLE_ASAN)
        target_compile_options(edgellm_cli PRIVATE -g -O1 -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(edgellm_cli PRIVATE -fsanitize=address,undefined)
    endif()
endif()
```

---

## 4. 全平台一键构建与运行命令

### ① Linux（VMware Ubuntu / 原生 / WSL2）x86_64 纯 CPU（AVX2）

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=third_party/llama.cpp
cmake --build build --target edgellm_cli -j

# 1. 交互式流式聊天（带 Thinking 分离 + 前缀缓存）
./build/edgellm_cli --model models/qwen3.5-2b/Qwen3.5-2B-Q4_K_M.gguf \
  --mode chat --threads 6 --pin-big-cores --thinking on --prefix-cache on

# 2. GBNF 强约束工业设备控制 Tool Calling
./build/edgellm_cli --model models/qwen3.5-2b/Qwen3.5-2B-Q4_K_M.gguf \
  --mode tool --threads 6 \
  --prompt "请查询 1 号主变 xfmr-1 的当前油温 temperature_c"

# 3. 自动化 4 组合基准压测并导出 CSV
./build/edgellm_cli --model models/qwen3.5-2b/Qwen3.5-2B-Q4_K_M.gguf \
  --mode bench --threads 6 --pin-big-cores --runs 5 --warmup 1 --csv build/bench.csv
```

### ② NVIDIA CUDA 独显加速

```bash
cmake -S . -B build-cuda \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=third_party/llama.cpp \
  -DGGML_CUDA=ON
cmake --build build-cuda --target edgellm_cli -j

./build-cuda/edgellm_cli --model models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf \
  --mode bench --ngl 99 --kv-type q8_0 --flash-attn on --runs 5
```

### ③ Vulkan 跨厂商 GPU（AMD / Intel 核显与独显通用）

```bash
cmake -S . -B build-vk \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=third_party/llama.cpp \
  -DGGML_VULKAN=ON
cmake --build build-vk --target edgellm_cli -j

./build-vk/edgellm_cli --model models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M.gguf \
  --mode chat --ngl 99 --kv-type q8_0 --flash-attn on
```

### ④ Apple Silicon Metal（macOS M 系列）

```bash
cmake -S . -B build-metal \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=third_party/llama.cpp \
  -DGGML_METAL=ON
cmake --build build-metal --target edgellm_cli -j

./build-metal/edgellm_cli --model models/qwen3.5-9b/Qwen3.5-9B-Q4_K_M.gguf \
  --mode chat --ngl 99 --kv-type q8_0 --flash-attn on
```

### ⑤ ARM64 RK3588 开发板（原生编译或交叉编译）

```bash
# 板端 Ubuntu 22.04/24.04 直接编译（RK3588 支持 ARMv8.2-A DotProd + FP16）
cmake -S . -B build-arm64 \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=third_party/llama.cpp \
  -DEDGELLM_ARM_DOTPROD=ON
cmake --build build-arm64 --target edgellm_cli -j

# 绑 4 颗 Cortex-A76 大核跑 Qwen3.5-0.8B
./build-arm64/edgellm_cli --model models/qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf \
  --mode bench --threads 4 --pin-big-cores --pin-count 4 --runs 5
```

若采用 PC 交叉编译，直接附加 `-DCMAKE_TOOLCHAIN_FILE=...`，详见教程 **[第 24 章：现代 CMake、交叉编译与 ASan](/tutorials/24-cmake-cross-compile-delivery)**。

### ⑥ AddressSanitizer 内存泄漏与越界体检

```bash
cmake -S . -B build-asan \
  -DCMAKE_BUILD_TYPE=Debug \
  -DLLAMA_CPP_DIR=third_party/llama.cpp \
  -DENABLE_ASAN=ON
cmake --build build-asan --target edgellm_cli -j

ASAN_OPTIONS=detect_leaks=1 ./build-asan/edgellm_cli \
  --model models/qwen3.5-0.8b/Qwen3.5-0.8B-Q4_K_M.gguf \
  --mode tool --threads 4
```

---

## 5. `llama.cpp` API 版本对齐与常见排坑清单

由于 `ggml-org/llama.cpp` 迭代极快，拉取不同时间点的 Commit 时若遇到编译报错，可按此表 1 分钟精准对齐：

| 现象 / 编译错误 | 原因与版本差异 | 精确修复方案 |
| :--- | :--- | :--- |
| `flash_attn_type` 不是 `llama_context_params` 成员 | 使用了早于 2025 下半年的旧版 `llama.cpp` | 改为 `cparams.flash_attn = (cfg_.flash_attn == FlashAttnMode::Enabled);` 或更新 `third_party/llama.cpp` |
| `llama_memory_clear` / `llama_get_memory` 未定义 | 旧版使用 KV 专用接口 | 替换为 `llama_kv_self_clear(ctx_)`（但建议升级新版以完整支持 DeltaNet 混合记忆清空！） |
| `llama_model_get_vocab` / `llama_vocab_is_eog` 未定义 | 旧版词表接口挂在 `llama_model*` 上 | 升级到现代 `ggml-org/llama.cpp`（2025+ 全系列支持 `llama_vocab` 独立句柄） |
| `llama_sampler_init_penalties` 参数个数不匹配 | 个别新旧分支可能调整 `n_vocab` 参数 | 对照 `third_party/llama.cpp/include/llama.h` 中的 `llama_sampler_init_penalties` 声明增删首参 `n_vocab()` |
| Tool 模式报错 `Unexpected empty grammar stack` | 误在 `llama_sampler_sample()` 之后重复调用 `llama_sampler_accept()`，或把 prompt 喂给了 GBNF | 确认保留本工程的分离逻辑：GBNF 模式不喂 prompt、且生成循环绝不手动 double-accept |
| 老 ARM64 开发板（如树莓派 3 Cortex-A53）报 `SIGILL` | 芯片不支持 ARMv8.2 `dotprod` 指令集 | 构建时追加 `-DEDGELLM_ARM_DOTPROD=OFF` |

---

## 6. 压测报告填写模板（请用本机实测数据回填）

执行 `python3 tools/bench_compare.py ... --out-md build/report.md` 后，将**真实机器跑出的数据**填入下表，并连同硬件型号、操作系统与 `llama.cpp` Commit Hash 一并放进 GitHub README：

| 测试平台 / 模型 / 量化 | 线程 / `-ngl` | 场景 | TTFT P50 (ms) | TTFT P95 (ms) | Prefill (t/s) | Decode P50 (t/s) | HWM RSS (MB) | Cache 命中 |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `[填入 CPU/GPU] · Qwen3.5-2B Q4_K_M` | `6 / 0` | `cache_off_think_off` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `0%` |
| `[填入 CPU/GPU] · Qwen3.5-2B Q4_K_M` | `6 / 0` | `cache_on_think_off` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `100%` |
| `[填入 CPU/GPU] · Qwen3.5-2B Q4_K_M` | `6 / 0` | `cache_off_think_on` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `0%` |
| `[填入 CPU/GPU] · Qwen3.5-2B Q4_K_M` | `6 / 0` | `cache_on_think_on` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `[实测]` | `100%` |

::: tip 如何验证 `mem_estimator.py` 与实测闭环？
拿到实测 `HWM RSS` 与 `Decode P50 (t/s)` 后，用 `tools/mem_estimator.py` 输入你硬件的理论带宽再算一次，对比「实测值 / 理论带宽天花板」得出**有效带宽利用率 $\eta$**。面试时直接说出“本机实测 Decode TPS 为 X，达 DDR/显存理论带宽的 Y%”，说服力远胜空谈概念！
:::

---

## 7. STAR 法则简历写法模板

> 请将方括号 `[...]` 替换为你的真实硬件、模型版本与 `edgellm_cli --mode bench` 实测数值。

- **项目名称**：`EdgeLLM-Runtime` — 基于现代 `llama.cpp` C API 的纯 C++17 端侧大模型推理引擎
- **S / T（背景与目标）**：针对变电站/工业边缘终端运行 `Qwen3.5`（Hybrid Gated DeltaNet）等端侧大模型时 Python 封装内存虚高、长 System Prompt 重复 Prefill 导致首字延迟高、推理链流式标签断裂及 JSON 工具调用不稳定等痛点，从零构建零 Python 依赖的 C++17 原生推理引擎。
- **A（核心行动）**：
  1. 设计并实现 Hybrid/MoE 内存与带宽精算工具 `mem_estimator.py`，准确拆解 Core 权重、PLE/Engram 静态查表、Full/Sparse KV Cache 及 DeltaNet 固定递归状态，结合 MoE 激活参数评估 Decode Roofline 上限；
  2. 基于现代 `libllama` C API 完成 Move-Only RAII `EdgeLlmEngine` 封装，实现 Linux `cpufreq` 最高频大核自动绑核（`pthread_setaffinity_np`）、分块 Prefill、协作取消及隔离 GBNF 语法链的采样防双接受机制；
  3. 落地 `PrefixStateCache` 混合状态前缀快照（`llama_state_seq_get/set_data` + FNV-1a Token 全序列校验 + LRU 淘汰），同步复用 KV Cache 与 DeltaNet 递归状态；
  4. 自研跨 Token 边界安全的 `<think>...</think>` 流式有限状态机与工业设备控制 `ToolRegistry`，自动生成 GBNF 语法并配合零依赖 JSON 解析与安全范围校验调度 4 类电力网关指令。
- **R（量化结果）**：在 `[硬件平台]` 上完成 `Qwen3.5-[2B/4B] Q4_K_M` 实测：启用混合状态前缀缓存后，`[前缀 Token 数]` 长系统规约场景下 **TTFT P50 从 `[X]` ms 降至 `[Y]` ms（加速 `[Z]x`）**；关闭 Thinking 空块直答模式节省 `[N]`% 生成开销；GBNF 约束下工具调用 JSON 合法率达 **100%**；通过 AddressSanitizer 全链路验证 **0 内存泄漏、0 未定义行为**。

---

🎉 **恭喜通关 `EdgeLLM-Runtime` 全套 5 篇零省略工程手册！** 你可以把本项目与 [旗舰项目一 `EdgeVision-GW`](/projects/edgevision-gw/)（端侧视觉 + 二进制规约）及 [旗舰项目二 `MiniInfer`](/projects/mini-infer/)（从零手写底层推理内核）组成“**视觉网关 + 底层内核 + 端侧大模型**”三大硬核作品集，彻底打穿端侧 AI 部署全栈护城河。
