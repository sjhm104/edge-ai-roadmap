---
title: Step 2 · 现代 C++17 libllama RAII 封装、大核绑核与混合状态前缀缓存
description: 零省略完整 C++17 实现：llm_config.hpp、metrics.hpp、state_cache.hpp/.cpp 与 llm_engine.hpp/.cpp。涵盖现代 llama.cpp C API、Move-Only RAII、Linux 最高频大核绑核、KV 与 Gated DeltaNet 混合状态快照缓存、GBNF 挂载与协作取消。
---

# Step 2：现代 C++17 `libllama` RAII 封装、大核绑核与混合状态前缀缓存

这一步我们正式进入核心 C++17 引擎开发。相比直接复制官方示例里几百行裸指针 `main()`，工业级推理封装必须守住 4 条铁律：

1. **头文件零 C API 污染 & Move-Only RAII**：业务层（`main.cpp`、工具模块）只需包含轻量 `include/*.hpp`，不必感知 `llama.h`；`EdgeLlmEngine` 通过自定义释放顺序与 `std::unique_ptr` 管理模型、上下文、采样器与 `llama_batch`，杜绝任何异常路径泄漏。
2. **完整混合状态快照（KV + Gated DeltaNet）**：针对 `Qwen3.5` / `Qwen4` 的 3:1 线性注意力架构，单纯缓存 KV Cache 会导致恢复后乱码；`PrefixStateCache` 使用 `llama_state_seq_get_data` / `llama_state_seq_set_data` 保存全序列完整二进制状态，并在恢复前显式调用 `llama_memory_clear(mem, true)` 彻底清空残余状态。
3. **跨平台大核亲和与真实 RSS 监控**：在 Linux（含 RK3588 big.LITTLE、Intel 混合核）上动态扫描 `/sys/devices/system/cpu/cpu*/cpufreq/cpuinfo_max_freq`，将推理线程绑定至最高频大核；同时实时读取 `VmRSS` / `VmHWM`（macOS 与 Windows 原生兼容）。
4. **严格防 Double-Accept 采样链**：现代 `llama.cpp` 的 `llama_sampler_sample()` 内部会自动调用 `llama_sampler_accept()`；若再手动调用一次会导致 GBNF 语法栈断言崩溃。我们通过分离聊天惩罚链路与语法约束链路，彻底消除这一经典暗坑。

---

## 1. `include/llm_config.hpp`

新建 `edgellm-runtime/include/llm_config.hpp`：

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgellm {

enum class KvCacheType {
    F16,
    Q8_0,
    Q4_0,
};

enum class FlashAttnMode {
    Auto,
    Enabled,
    Disabled,
};

struct SamplingParams {
    float temperature = 0.6f;        // <= 0.0f 时自动切换为贪婪解码 (greedy)
    float top_p = 0.95f;
    int32_t top_k = 40;
    int32_t penalty_last_n = 64;     // 0 表示关闭重复惩罚
    float penalty_repeat = 1.05f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    uint32_t seed = 42;
};

struct EngineConfig {
    std::string model_path;
    int32_t n_ctx = 4096;
    int32_t n_batch = 512;
    int32_t n_ubatch = 512;
    int32_t n_threads = 4;
    int32_t n_threads_batch = 4;
    int32_t n_gpu_layers = 0;        // 0 = 纯 CPU；99 = 尽可能全载 GPU/Metal

    KvCacheType type_k = KvCacheType::F16;
    KvCacheType type_v = KvCacheType::F16;
    FlashAttnMode flash_attn = FlashAttnMode::Auto;

    bool use_mmap = true;
    bool use_mlock = false;

    bool pin_big_cores = false;      // Linux 下按 cpufreq 最高频自动绑核
    int32_t pin_core_count = 4;

    bool enable_prefix_cache = true;
    size_t max_prefix_cache_bytes = 512ULL * 1024ULL * 1024ULL;

    bool enable_thinking = true;
    bool quiet_llama_logs = true;

    SamplingParams sampling;
};

struct GenerateOptions {
    int32_t max_new_tokens = 512;
    bool use_prefix_cache = true;

    // 若非空，则挂载 GBNF 语法约束（会自动跳过重复惩罚并避免向语法链喂入 prompt）
    std::string gbnf_grammar;
    std::string gbnf_root = "root";

    bool override_sampling = false;
    SamplingParams sampling;

    // 可选自定义字符串停止序列（<|im_end|> / EOS 已由 llama_vocab_is_eog 自动识别）
    std::vector<std::string> stop_sequences;
};

}  // namespace edgellm
```

---

## 2. `include/metrics.hpp`

新建 `edgellm-runtime/include/metrics.hpp`，封装单轮遥测指标 `TurnMetrics`、跨平台进程 RSS/HWM 读取以及压测 P50/P95 分位数聚合：

```cpp
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace edgellm {

struct TurnMetrics {
    int32_t prompt_tokens = 0;
    int32_t cached_prefix_tokens = 0;
    int32_t evaluated_prompt_tokens = 0;
    int32_t gen_tokens = 0;

    double tokenize_ms = 0.0;
    double cache_restore_ms = 0.0;
    double prefill_ms = 0.0;
    double ttft_ms = 0.0;            // 从请求开始到首个 Token 采样完成
    double decode_ms = 0.0;          // 首个 Token 完成到最后一个 Token 完成
    double total_ms = 0.0;

    double prefill_tps = 0.0;        // evaluated_prompt_tokens / prefill_s
    double decode_tps = 0.0;         // (gen_tokens - 1) / decode_s

    double rss_mb = 0.0;
    double rss_hwm_mb = 0.0;

    bool prefix_cache_hit = false;
    bool cancelled = false;
    bool hit_eos = false;
    bool hit_stop_seq = false;
};

struct BenchSummary {
    std::string case_name;
    int runs = 0;
    double ttft_p50_ms = 0.0;
    double ttft_p95_ms = 0.0;
    double prefill_tps_p50 = 0.0;
    double decode_tps_p50 = 0.0;
    double decode_tps_p95 = 0.0;
    double rss_hwm_mb = 0.0;
    int cache_hits = 0;
    int avg_gen_tokens = 0;
};

inline double query_rss_mb(bool peak_hwm = false) {
#if defined(__linux__)
    const char* key = peak_hwm ? "VmHWM:" : "VmRSS:";
    std::ifstream ifs("/proc/self/status");
    if (!ifs.is_open()) {
        return 0.0;
    }
    std::string line;
    while (std::getline(ifs, line)) {
        if (line.rfind(key, 0) == 0) {
            std::istringstream iss(line.substr(std::string(key).size()));
            double kb = 0.0;
            if (iss >> kb) {
                return kb / 1024.0;
            }
            break;
        }
    }
    return 0.0;
#elif defined(__APPLE__)
    if (peak_hwm) {
        struct rusage ru {};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            // macOS 上 ru_maxrss 单位为字节
            return static_cast<double>(ru.ru_maxrss) / (1024.0 * 1024.0);
        }
        return 0.0;
    }
    mach_task_basic_info info {};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return static_cast<double>(info.resident_size) / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        const SIZE_T bytes = peak_hwm ? pmc.PeakWorkingSetSize : pmc.WorkingSetSize;
        return static_cast<double>(bytes) / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    (void)peak_hwm;
    return 0.0;
#endif
}

inline double compute_percentile(std::vector<double> values, double p) {
    if (values.empty()) {
        return 0.0;
    }
    std::sort(values.begin(), values.end());
    const double clamped = std::max(0.0, std::min(100.0, p));
    const double rank = (clamped / 100.0) * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(rank));
    const size_t hi = static_cast<size_t>(std::ceil(rank));
    if (lo == hi) {
        return values[lo];
    }
    const double frac = rank - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

inline BenchSummary summarize_metrics(const std::string& case_name,
                                      const std::vector<TurnMetrics>& items) {
    BenchSummary s;
    s.case_name = case_name;
    s.runs = static_cast<int>(items.size());
    if (items.empty()) {
        return s;
    }

    std::vector<double> ttfts;
    std::vector<double> prefill_tps;
    std::vector<double> decode_tps;
    ttfts.reserve(items.size());
    prefill_tps.reserve(items.size());
    decode_tps.reserve(items.size());

    int64_t total_gen = 0;
    for (const auto& m : items) {
        ttfts.push_back(m.ttft_ms);
        if (m.prefill_tps > 0.0) {
            prefill_tps.push_back(m.prefill_tps);
        }
        if (m.decode_tps > 0.0) {
            decode_tps.push_back(m.decode_tps);
        }
        if (m.rss_hwm_mb > s.rss_hwm_mb) {
            s.rss_hwm_mb = m.rss_hwm_mb;
        }
        if (m.prefix_cache_hit) {
            ++s.cache_hits;
        }
        total_gen += m.gen_tokens;
    }

    s.ttft_p50_ms = compute_percentile(ttfts, 50.0);
    s.ttft_p95_ms = compute_percentile(ttfts, 95.0);
    s.prefill_tps_p50 = compute_percentile(prefill_tps, 50.0);
    s.decode_tps_p50 = compute_percentile(decode_tps, 50.0);
    s.decode_tps_p95 = compute_percentile(decode_tps, 95.0);
    s.avg_gen_tokens = static_cast<int>(total_gen / static_cast<int64_t>(items.size()));
    return s;
}

}  // namespace edgellm
```

---

## 3. `include/state_cache.hpp` 与 `src/state_cache.cpp`

`PrefixStateCache` 管理基于 **Token 全序列校验 + FNV-1a 哈希键 + LRU 容量淘汰** 的混合状态快照。每次命中后，仅需几毫秒的 `memcpy` 级状态还原就能跳过几百甚至数千 Token 的前缀 Prefill，且**同时覆盖标准 Full KV Cache 与 Gated DeltaNet 固定大小递归矩阵**。

### `include/state_cache.hpp`

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

struct llama_context;

namespace edgellm {

struct PrefixSnapshot {
    std::string key;
    std::vector<int32_t> tokens;
    std::vector<uint8_t> state_bytes;  // KV Cache + Gated DeltaNet 递归状态完整字节流
    uint64_t last_access_tick = 0;

    size_t byte_size() const noexcept {
        return state_bytes.size() + tokens.size() * sizeof(int32_t);
    }
};

class PrefixStateCache {
public:
    explicit PrefixStateCache(size_t max_bytes = 512ULL * 1024ULL * 1024ULL);

    static std::string make_key(const std::vector<int32_t>& tokens);

    // 抓取当前序列 seq_id 的完整状态快照（要求前缀 Token 刚刚完成 llama_decode）
    bool capture(llama_context* ctx,
                 int32_t seq_id,
                 const std::string& key,
                 const std::vector<int32_t>& prefix_tokens,
                 std::string* err_out = nullptr);

    // 恢复指定 key 的快照至 seq_id；内部会做 expected_prefix 全等校验并先清空残余状态
    bool restore(llama_context* ctx,
                 int32_t seq_id,
                 const std::string& key,
                 const std::vector<int32_t>& expected_prefix,
                 std::string* err_out = nullptr);

    bool contains(const std::string& key) const;
    const PrefixSnapshot* find(const std::string& key) const;
    void erase(const std::string& key);
    void clear();

    size_t total_bytes() const noexcept { return total_bytes_; }
    size_t max_bytes() const noexcept { return max_bytes_; }
    size_t entry_count() const noexcept { return entries_.size(); }
    void set_max_bytes(size_t max_bytes);

private:
    void evict_until_fit(size_t needed_bytes);

    size_t max_bytes_ = 0;
    size_t total_bytes_ = 0;
    uint64_t access_tick_ = 0;
    std::unordered_map<std::string, PrefixSnapshot> entries_;
};

}  // namespace edgellm
```

### `src/state_cache.cpp`

```cpp
#include "state_cache.hpp"

#include <llama.h>

#include <algorithm>
#include <iomanip>
#include <limits>
#include <sstream>
#include <type_traits>

namespace edgellm {

static_assert(std::is_same_v<int32_t, llama_token>, "llama_token must be int32_t");
static_assert(std::is_same_v<int32_t, llama_seq_id>, "llama_seq_id must be int32_t");

PrefixStateCache::PrefixStateCache(size_t max_bytes) : max_bytes_(max_bytes) {}

std::string PrefixStateCache::make_key(const std::vector<int32_t>& tokens) {
    // 64-bit FNV-1a 哈希 + 长度后缀，降低哈希碰撞概率（restore 时还会做逐 Token 全等比对）
    uint64_t hash = 14695981039346656037ULL;
    constexpr uint64_t kPrime = 1099511628211ULL;
    for (int32_t tok : tokens) {
        const uint32_t u = static_cast<uint32_t>(tok);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= static_cast<uint64_t>((u >> shift) & 0xFFu);
            hash *= kPrime;
        }
    }
    std::ostringstream oss;
    oss << std::hex << std::setfill('0') << std::setw(16) << hash
        << "_" << std::dec << tokens.size();
    return oss.str();
}

void PrefixStateCache::set_max_bytes(size_t max_bytes) {
    max_bytes_ = max_bytes;
    evict_until_fit(0);
}

void PrefixStateCache::evict_until_fit(size_t needed_bytes) {
    while (!entries_.empty() && total_bytes_ + needed_bytes > max_bytes_) {
        auto victim = entries_.end();
        uint64_t oldest_tick = std::numeric_limits<uint64_t>::max();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->second.last_access_tick < oldest_tick) {
                oldest_tick = it->second.last_access_tick;
                victim = it;
            }
        }
        if (victim == entries_.end()) {
            break;
        }
        total_bytes_ -= victim->second.byte_size();
        entries_.erase(victim);
    }
}

bool PrefixStateCache::capture(llama_context* ctx,
                               int32_t seq_id,
                               const std::string& key,
                               const std::vector<int32_t>& prefix_tokens,
                               std::string* err_out) {
    if (ctx == nullptr) {
        if (err_out) *err_out = "PrefixStateCache::capture: ctx 为空";
        return false;
    }
    if (max_bytes_ == 0 || prefix_tokens.empty()) {
        return false;
    }

    const size_t state_size = llama_state_seq_get_size(ctx, seq_id);
    const size_t token_bytes = prefix_tokens.size() * sizeof(int32_t);
    if (state_size == 0) {
        if (err_out) *err_out = "llama_state_seq_get_size 返回 0（当前模型或状态不可序列化）";
        return false;
    }
    if (state_size + token_bytes > max_bytes_) {
        if (err_out) {
            std::ostringstream oss;
            oss << "前缀快照体积 (" << (state_size + token_bytes) / (1024 * 1024)
                << " MiB) 超出缓存上限 (" << max_bytes_ / (1024 * 1024) << " MiB)";
            *err_out = oss.str();
        }
        return false;
    }

    // 若覆盖已有同 key 记录，先释放旧条目体积
    auto existing = entries_.find(key);
    if (existing != entries_.end()) {
        total_bytes_ -= existing->second.byte_size();
        entries_.erase(existing);
    }

    evict_until_fit(state_size + token_bytes);

    PrefixSnapshot snap;
    snap.key = key;
    snap.tokens = prefix_tokens;
    snap.state_bytes.resize(state_size);

    const size_t written = llama_state_seq_get_data(
        ctx, snap.state_bytes.data(), state_size, seq_id);
    if (written == 0 || written > state_size) {
        if (err_out) *err_out = "llama_state_seq_get_data 写入异常";
        return false;
    }
    snap.state_bytes.resize(written);
    snap.state_bytes.shrink_to_fit();
    snap.last_access_tick = ++access_tick_;

    total_bytes_ += snap.byte_size();
    entries_.emplace(key, std::move(snap));
    return true;
}

bool PrefixStateCache::restore(llama_context* ctx,
                               int32_t seq_id,
                               const std::string& key,
                               const std::vector<int32_t>& expected_prefix,
                               std::string* err_out) {
    if (ctx == nullptr) {
        if (err_out) *err_out = "PrefixStateCache::restore: ctx 为空";
        return false;
    }
    auto it = entries_.find(key);
    if (it == entries_.end()) {
        return false;
    }
    if (it->second.tokens != expected_prefix) {
        if (err_out) *err_out = "PrefixStateCache key 冲突或 Token 序列不一致，已安全跳过命中";
        return false;
    }

    // 关键：混合架构（KV + DeltaNet）恢复前必须连同 data 一起清空旧记忆，防止线性状态串扰
    llama_memory_clear(llama_get_memory(ctx), true);

    const size_t expected_bytes = it->second.state_bytes.size();
    const size_t read_bytes = llama_state_seq_set_data(
        ctx, it->second.state_bytes.data(), expected_bytes, seq_id);
    if (read_bytes != expected_bytes) {
        llama_memory_clear(llama_get_memory(ctx), true);
        if (err_out) *err_out = "llama_state_seq_set_data 读取字节数不匹配，已清空上下文";
        return false;
    }

    it->second.last_access_tick = ++access_tick_;
    return true;
}

bool PrefixStateCache::contains(const std::string& key) const {
    return entries_.find(key) != entries_.end();
}

const PrefixSnapshot* PrefixStateCache::find(const std::string& key) const {
    auto it = entries_.find(key);
    return (it != entries_.end()) ? &it->second : nullptr;
}

void PrefixStateCache::erase(const std::string& key) {
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        total_bytes_ -= it->second.byte_size();
        entries_.erase(it);
    }
}

void PrefixStateCache::clear() {
    entries_.clear();
    total_bytes_ = 0;
}

}  // namespace edgellm
```

---

## 4. `include/llm_engine.hpp` 与 `src/llm_engine.cpp`

### `include/llm_engine.hpp`

```cpp
#pragma once

#include "llm_config.hpp"
#include "metrics.hpp"
#include "state_cache.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace edgellm {

struct GenerateResult {
    std::string text;
    TurnMetrics metrics;
};

// 流式回调：每生成一个 Token 片段触发一次；返回 false 可协作终止生成
using TokenStreamCallback = std::function<bool(const std::string& piece)>;

class EdgeLlmEngine {
public:
    EdgeLlmEngine() = default;
    ~EdgeLlmEngine();

    EdgeLlmEngine(const EdgeLlmEngine&) = delete;
    EdgeLlmEngine& operator=(const EdgeLlmEngine&) = delete;

    EdgeLlmEngine(EdgeLlmEngine&& other) noexcept;
    EdgeLlmEngine& operator=(EdgeLlmEngine&& other) noexcept;

    bool load(const EngineConfig& cfg, std::string* err_out = nullptr);
    void unload() noexcept;

    bool is_loaded() const noexcept { return model_ != nullptr && ctx_ != nullptr; }
    const EngineConfig& config() const noexcept { return cfg_; }

    int32_t n_ctx() const noexcept;
    int32_t n_vocab() const noexcept;
    std::string model_desc() const;
    std::string pinned_cores_info() const noexcept { return pinned_cores_info_; }

    std::vector<int32_t> tokenize(const std::string& text,
                                  bool add_special,
                                  bool parse_special) const;
    std::string detokenize_piece(int32_t token, bool special = false) const;

    // 预热固定前缀（如 System Prompt + Tool Schema），将快照写入 PrefixStateCache
    bool warm_prefix_cache(const std::string& prefix_text,
                           std::string* cache_key_out = nullptr,
                           std::string* err_out = nullptr);
    void clear_prefix_cache();
    size_t prefix_cache_bytes() const noexcept { return cache_.total_bytes(); }

    // 双段式生成：自动对 prefix_prompt 命中/填充混合状态缓存
    GenerateResult generate(const std::string& prefix_prompt,
                            const std::string& suffix_prompt,
                            const GenerateOptions& opts,
                            const TokenStreamCallback& on_piece = nullptr,
                            std::atomic<bool>* cancel_flag = nullptr,
                            std::string* err_out = nullptr);

    // 单段式便捷重载
    GenerateResult generate(const std::string& full_prompt,
                            const GenerateOptions& opts,
                            const TokenStreamCallback& on_piece = nullptr,
                            std::atomic<bool>* cancel_flag = nullptr,
                            std::string* err_out = nullptr);

private:
    bool decode_chunked(const std::vector<int32_t>& tokens,
                        int32_t start_pos,
                        bool emit_last_logit,
                        std::atomic<bool>* cancel_flag,
                        bool* cancelled_out,
                        std::string* err_out);

    void maybe_pin_big_cores();

    EngineConfig cfg_;
    PrefixStateCache cache_;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    bool backend_acquired_ = false;
    std::string pinned_cores_info_ = "none";
};

}  // namespace edgellm
```

### `src/llm_engine.cpp`

```cpp
#include "llm_engine.hpp"

#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <utility>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace edgellm {
namespace {

using SteadyClock = std::chrono::steady_clock;

std::mutex g_backend_mu;
int g_backend_refs = 0;

void acquire_llama_backend() {
    std::lock_guard<std::mutex> lock(g_backend_mu);
    if (g_backend_refs == 0) {
        llama_backend_init();
    }
    ++g_backend_refs;
}

void release_llama_backend() noexcept {
    std::lock_guard<std::mutex> lock(g_backend_mu);
    if (g_backend_refs > 0) {
        --g_backend_refs;
        if (g_backend_refs == 0) {
            llama_backend_free();
        }
    }
}

void quiet_log_callback(ggml_log_level level, const char* text, void* user_data) {
    (void)user_data;
    if (level >= GGML_LOG_LEVEL_ERROR && text != nullptr) {
        std::fwrite(text, 1, std::strlen(text), stderr);
    }
}

double elapsed_ms(SteadyClock::time_point start, SteadyClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

ggml_type to_ggml_kv_type(KvCacheType t) {
    switch (t) {
        case KvCacheType::F16:  return GGML_TYPE_F16;
        case KvCacheType::Q8_0: return GGML_TYPE_Q8_0;
        case KvCacheType::Q4_0: return GGML_TYPE_Q4_0;
    }
    return GGML_TYPE_F16;
}

llama_flash_attn_type to_llama_fa(FlashAttnMode m) {
    switch (m) {
        case FlashAttnMode::Auto:     return LLAMA_FLASH_ATTN_TYPE_AUTO;
        case FlashAttnMode::Enabled:  return LLAMA_FLASH_ATTN_TYPE_ENABLED;
        case FlashAttnMode::Disabled: return LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    return LLAMA_FLASH_ATTN_TYPE_AUTO;
}

struct SamplerDeleter {
    void operator()(llama_sampler* s) const noexcept {
        if (s != nullptr) {
            llama_sampler_free(s);
        }
    }
};
using UniqueSampler = std::unique_ptr<llama_sampler, SamplerDeleter>;

struct BatchGuard {
    llama_batch batch{};
    explicit BatchGuard(int32_t n_tokens)
        : batch(llama_batch_init(n_tokens, 0, 1)) {}
    ~BatchGuard() { llama_batch_free(batch); }
    BatchGuard(const BatchGuard&) = delete;
    BatchGuard& operator=(const BatchGuard&) = delete;
};

void reset_batch(llama_batch& b) {
    b.n_tokens = 0;
}

void push_batch_token(llama_batch& b,
                      llama_token token,
                      llama_pos pos,
                      llama_seq_id seq_id,
                      bool need_logits) {
    const int32_t idx = b.n_tokens;
    b.token[idx] = token;
    b.pos[idx] = pos;
    b.n_seq_id[idx] = 1;
    b.seq_id[idx][0] = seq_id;
    b.logits[idx] = need_logits ? 1 : 0;
    b.n_tokens = idx + 1;
}

bool match_stop_sequence(std::string& text,
                         const std::vector<std::string>& stop_seqs,
                         size_t prev_size) {
    if (stop_seqs.empty()) {
        return false;
    }
    size_t best_pos = std::string::npos;
    for (const auto& s : stop_seqs) {
        if (s.empty()) continue;
        // 仅扫描可能跨越新增片段的窗口，避免重复扫描整个历史输出
        const size_t search_from = (prev_size >= s.size()) ? (prev_size - s.size() + 1) : 0;
        const size_t pos = text.find(s, search_from);
        if (pos != std::string::npos && pos < best_pos) {
            best_pos = pos;
        }
    }
    if (best_pos != std::string::npos) {
        text.erase(best_pos);
        return true;
    }
    return false;
}

}  // namespace

EdgeLlmEngine::~EdgeLlmEngine() {
    unload();
}

EdgeLlmEngine::EdgeLlmEngine(EdgeLlmEngine&& other) noexcept
    : cfg_(std::move(other.cfg_)),
      cache_(std::move(other.cache_)),
      model_(std::exchange(other.model_, nullptr)),
      ctx_(std::exchange(other.ctx_, nullptr)),
      vocab_(std::exchange(other.vocab_, nullptr)),
      backend_acquired_(std::exchange(other.backend_acquired_, false)),
      pinned_cores_info_(std::move(other.pinned_cores_info_)) {}

EdgeLlmEngine& EdgeLlmEngine::operator=(EdgeLlmEngine&& other) noexcept {
    if (this != &other) {
        unload();
        cfg_ = std::move(other.cfg_);
        cache_ = std::move(other.cache_);
        model_ = std::exchange(other.model_, nullptr);
        ctx_ = std::exchange(other.ctx_, nullptr);
        vocab_ = std::exchange(other.vocab_, nullptr);
        backend_acquired_ = std::exchange(other.backend_acquired_, false);
        pinned_cores_info_ = std::move(other.pinned_cores_info_);
    }
    return *this;
}

void EdgeLlmEngine::unload() noexcept {
    cache_.clear();
    if (ctx_ != nullptr) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_ != nullptr) {
        llama_model_free(model_);
        model_ = nullptr;
    }
    vocab_ = nullptr;
    if (backend_acquired_) {
        release_llama_backend();
        backend_acquired_ = false;
    }
}

void EdgeLlmEngine::maybe_pin_big_cores() {
#if defined(__linux__)
    if (!cfg_.pin_big_cores || cfg_.pin_core_count <= 0) {
        pinned_cores_info_ = "disabled";
        return;
    }
    struct CoreFreq {
        int cpu_id = 0;
        long long max_freq_khz = 0;
    };
    std::vector<CoreFreq> cores;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path sys_cpu("/sys/devices/system/cpu");
    for (const auto& entry : fs::directory_iterator(sys_cpu, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (name.rfind("cpu", 0) != 0 || name.size() <= 3) continue;
        bool all_digit = std::all_of(name.begin() + 3, name.end(),
                                     [](unsigned char c) { return c >= '0' && c <= '9'; });
        if (!all_digit) continue;
        int id = std::stoi(name.substr(3));
        long long freq = 0;
        std::ifstream ifs(entry.path() / "cpufreq" / "cpuinfo_max_freq");
        if (ifs.is_open()) {
            ifs >> freq;
        }
        cores.push_back({id, freq});
    }
    if (cores.empty()) {
        pinned_cores_info_ = "unavailable";
        return;
    }
    // 按最高主频降序排列，同频按编号升序
    std::sort(cores.begin(), cores.end(), [](const CoreFreq& a, const CoreFreq& b) {
        if (a.max_freq_khz != b.max_freq_khz) {
            return a.max_freq_khz > b.max_freq_khz;
        }
        return a.cpu_id < b.cpu_id;
    });

    const int take = std::min(static_cast<int>(cores.size()), cfg_.pin_core_count);
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    std::ostringstream oss;
    for (int i = 0; i < take; ++i) {
        CPU_SET(cores[i].cpu_id, &cpuset);
        if (i > 0) oss << ",";
        oss << cores[i].cpu_id;
    }
    if (pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset) == 0) {
        pinned_cores_info_ = "cpu[" + oss.str() + "]";
    } else {
        pinned_cores_info_ = "affinity_failed";
    }
#else
    pinned_cores_info_ = cfg_.pin_big_cores ? "unsupported_os" : "disabled";
#endif
}

bool EdgeLlmEngine::load(const EngineConfig& cfg, std::string* err_out) {
    unload();
    cfg_ = cfg;
    cache_.set_max_bytes(cfg_.max_prefix_cache_bytes);

    if (cfg_.model_path.empty()) {
        if (err_out) *err_out = "EngineConfig::model_path 不能为空";
        return false;
    }
    if (cfg_.n_ctx <= 0 || cfg_.n_batch <= 0) {
        if (err_out) *err_out = "n_ctx 与 n_batch 必须为正整数";
        return false;
    }

    if (cfg_.quiet_llama_logs) {
        llama_log_set(quiet_log_callback, nullptr);
    }

    acquire_llama_backend();
    backend_acquired_ = true;

    maybe_pin_big_cores();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = cfg_.n_gpu_layers;
    mparams.use_mmap = cfg_.use_mmap;
    mparams.use_mlock = cfg_.use_mlock;

    model_ = llama_model_load_from_file(cfg_.model_path.c_str(), mparams);
    if (model_ == nullptr) {
        if (err_out) *err_out = "模型加载失败: " + cfg_.model_path;
        unload();
        return false;
    }
    vocab_ = llama_model_get_vocab(model_);
    if (vocab_ == nullptr) {
        if (err_out) *err_out = "llama_model_get_vocab 返回空指针";
        unload();
        return false;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(cfg_.n_ctx);
    cparams.n_batch = static_cast<uint32_t>(cfg_.n_batch);
    cparams.n_ubatch = static_cast<uint32_t>(std::min(cfg_.n_ubatch, cfg_.n_batch));
    cparams.n_threads = std::max(1, cfg_.n_threads);
    cparams.n_threads_batch = std::max(1, cfg_.n_threads_batch);
    cparams.type_k = to_ggml_kv_type(cfg_.type_k);
    cparams.type_v = to_ggml_kv_type(cfg_.type_v);
    cparams.flash_attn_type = to_llama_fa(cfg_.flash_attn);

    ctx_ = llama_init_from_model(model_, cparams);
    if (ctx_ == nullptr) {
        if (err_out) *err_out = "llama_init_from_model 创建上下文失败（检查 n_ctx 与内存余量）";
        unload();
        return false;
    }
    return true;
}

int32_t EdgeLlmEngine::n_ctx() const noexcept {
    return ctx_ ? static_cast<int32_t>(llama_n_ctx(ctx_)) : 0;
}

int32_t EdgeLlmEngine::n_vocab() const noexcept {
    return vocab_ ? llama_vocab_n_tokens(vocab_) : 0;
}

std::string EdgeLlmEngine::model_desc() const {
    if (!model_) return "(unloaded)";
    char buf[256] = {};
    const int32_t n = llama_model_desc(model_, buf, sizeof(buf));
    if (n <= 0) return "(unknown)";
    return std::string(buf);
}

std::vector<int32_t> EdgeLlmEngine::tokenize(const std::string& text,
                                             bool add_special,
                                             bool parse_special) const {
    if (!vocab_ || text.empty()) {
        return {};
    }
    // 第一次试探所需 Token 数（返回负数表示缓冲不足，取负即为所需长度）
    const int32_t probe = llama_tokenize(
        vocab_, text.c_str(), static_cast<int32_t>(text.size()),
        nullptr, 0, add_special, parse_special);
    const int32_t capacity = (probe < 0) ? (-probe) : (probe + 16);
    if (capacity <= 0) {
        return {};
    }
    std::vector<int32_t> tokens(static_cast<size_t>(capacity));
    const int32_t written = llama_tokenize(
        vocab_, text.c_str(), static_cast<int32_t>(text.size()),
        tokens.data(), capacity, add_special, parse_special);
    if (written < 0) {
        return {};
    }
    tokens.resize(static_cast<size_t>(written));
    return tokens;
}

std::string EdgeLlmEngine::detokenize_piece(int32_t token, bool special) const {
    if (!vocab_) {
        return {};
    }
    char stack_buf[128];
    const int32_t n = llama_token_to_piece(
        vocab_, token, stack_buf, sizeof(stack_buf), 0, special);
    if (n >= 0) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }
    const int32_t needed = -n;
    std::string out(static_cast<size_t>(needed), '\0');
    const int32_t n2 = llama_token_to_piece(
        vocab_, token, out.data(), needed, 0, special);
    if (n2 < 0) {
        return {};
    }
    out.resize(static_cast<size_t>(n2));
    return out;
}

bool EdgeLlmEngine::decode_chunked(const std::vector<int32_t>& tokens,
                                   int32_t start_pos,
                                   bool emit_last_logit,
                                   std::atomic<bool>* cancel_flag,
                                   bool* cancelled_out,
                                   std::string* err_out) {
    if (tokens.empty()) {
        return true;
    }
    const int32_t chunk_cap = std::max(1, cfg_.n_batch);
    BatchGuard guard(chunk_cap);

    const size_t total = tokens.size();
    size_t offset = 0;
    while (offset < total) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            if (cancelled_out) *cancelled_out = true;
            return false;
        }
        reset_batch(guard.batch);
        const size_t count = std::min(static_cast<size_t>(chunk_cap), total - offset);
        for (size_t i = 0; i < count; ++i) {
            const bool is_last = (offset + i + 1 == total);
            push_batch_token(
                guard.batch,
                tokens[offset + i],
                static_cast<llama_pos>(start_pos + static_cast<int32_t>(offset + i)),
                0,
                emit_last_logit && is_last);
        }
        const int rc = llama_decode(ctx_, guard.batch);
        if (rc != 0) {
            if (err_out) {
                *err_out = "llama_decode Prefill 失败，返回码=" + std::to_string(rc);
            }
            return false;
        }
        offset += count;
    }
    return true;
}

bool EdgeLlmEngine::warm_prefix_cache(const std::string& prefix_text,
                                      std::string* cache_key_out,
                                      std::string* err_out) {
    if (!is_loaded()) {
        if (err_out) *err_out = "引擎尚未加载模型";
        return false;
    }
    if (!cfg_.enable_prefix_cache || prefix_text.empty()) {
        return false;
    }
    const auto prefix_tokens = tokenize(prefix_text, true, true);
    if (prefix_tokens.empty()) {
        if (err_out) *err_out = "前缀 tokenize 为空";
        return false;
    }
    if (static_cast<int32_t>(prefix_tokens.size()) >= n_ctx()) {
        if (err_out) *err_out = "前缀长度超出 n_ctx 上限";
        return false;
    }
    const std::string key = PrefixStateCache::make_key(prefix_tokens);
    if (cache_.contains(key)) {
        if (cache_key_out) *cache_key_out = key;
        return true;
    }

    llama_memory_clear(llama_get_memory(ctx_), true);
    if (!decode_chunked(prefix_tokens, 0, false, nullptr, nullptr, err_out)) {
        return false;
    }
    if (!cache_.capture(ctx_, 0, key, prefix_tokens, err_out)) {
        return false;
    }
    if (cache_key_out) *cache_key_out = key;
    return true;
}

void EdgeLlmEngine::clear_prefix_cache() {
    cache_.clear();
}

GenerateResult EdgeLlmEngine::generate(const std::string& full_prompt,
                                       const GenerateOptions& opts,
                                       const TokenStreamCallback& on_piece,
                                       std::atomic<bool>* cancel_flag,
                                       std::string* err_out) {
    return generate("", full_prompt, opts, on_piece, cancel_flag, err_out);
}

GenerateResult EdgeLlmEngine::generate(const std::string& prefix_prompt,
                                       const std::string& suffix_prompt,
                                       const GenerateOptions& opts,
                                       const TokenStreamCallback& on_piece,
                                       std::atomic<bool>* cancel_flag,
                                       std::string* err_out) {
    GenerateResult result;
    TurnMetrics& m = result.metrics;
    const auto t_start = SteadyClock::now();

    if (!is_loaded()) {
        if (err_out) *err_out = "引擎尚未加载模型";
        return result;
    }

    // 1. 分段 Tokenize（存在 prefix 时仅首段 add_special=true）
    const auto t_tok0 = SteadyClock::now();
    std::vector<int32_t> prefix_tokens;
    std::vector<int32_t> suffix_tokens;
    if (!prefix_prompt.empty()) {
        prefix_tokens = tokenize(prefix_prompt, true, true);
        suffix_tokens = tokenize(suffix_prompt, false, true);
    } else {
        suffix_tokens = tokenize(suffix_prompt, true, true);
    }
    const auto t_tok1 = SteadyClock::now();
    m.tokenize_ms = elapsed_ms(t_tok0, t_tok1);

    const int32_t total_prompt = static_cast<int32_t>(prefix_tokens.size() + suffix_tokens.size());
    m.prompt_tokens = total_prompt;

    if (total_prompt == 0) {
        if (err_out) *err_out = "Prompt tokenize 结果为空";
        return result;
    }
    if (total_prompt + std::max(1, opts.max_new_tokens) > n_ctx()) {
        if (err_out) {
            std::ostringstream oss;
            oss << "上下文超限: prompt(" << total_prompt << ") + max_new_tokens("
                << opts.max_new_tokens << ") > n_ctx(" << n_ctx() << ")";
            *err_out = oss.str();
        }
        return result;
    }

    // 2. PrefixStateCache 命中恢复 / 抓取 + Prefill
    const bool use_cache = cfg_.enable_prefix_cache && opts.use_prefix_cache && !prefix_tokens.empty();
    const std::string cache_key = use_cache ? PrefixStateCache::make_key(prefix_tokens) : "";
    int32_t cur_pos = 0;

    if (use_cache && cache_.contains(cache_key)) {
        const auto t_res0 = SteadyClock::now();
        if (cache_.restore(ctx_, 0, cache_key, prefix_tokens)) {
            const auto t_res1 = SteadyClock::now();
            m.cache_restore_ms = elapsed_ms(t_res0, t_res1);
            m.prefix_cache_hit = true;
            m.cached_prefix_tokens = static_cast<int32_t>(prefix_tokens.size());
            cur_pos = static_cast<int32_t>(prefix_tokens.size());
        }
    }

    const auto t_prefill0 = SteadyClock::now();
    if (!m.prefix_cache_hit) {
        llama_memory_clear(llama_get_memory(ctx_), true);
        if (!prefix_tokens.empty()) {
            const bool emit_after_prefix = suffix_tokens.empty();
            if (!decode_chunked(prefix_tokens, 0, emit_after_prefix,
                                cancel_flag, &m.cancelled, err_out)) {
                m.total_ms = elapsed_ms(t_start, SteadyClock::now());
                return result;
            }
            m.evaluated_prompt_tokens += static_cast<int32_t>(prefix_tokens.size());
            cur_pos = static_cast<int32_t>(prefix_tokens.size());
            if (use_cache) {
                std::string cap_err;
                cache_.capture(ctx_, 0, cache_key, prefix_tokens, &cap_err);
                (void)cap_err;  // 缓存失败不阻塞主推理流程
            }
        }
    }

    if (!suffix_tokens.empty()) {
        if (!decode_chunked(suffix_tokens, cur_pos, true,
                            cancel_flag, &m.cancelled, err_out)) {
            m.total_ms = elapsed_ms(t_start, SteadyClock::now());
            return result;
        }
        m.evaluated_prompt_tokens += static_cast<int32_t>(suffix_tokens.size());
        cur_pos += static_cast<int32_t>(suffix_tokens.size());
    }
    const auto t_prefill1 = SteadyClock::now();
    m.prefill_ms = elapsed_ms(t_prefill0, t_prefill1);
    if (m.prefill_ms > 0.0) {
        m.prefill_tps = static_cast<double>(m.evaluated_prompt_tokens) / (m.prefill_ms / 1000.0);
    }

    // 3. 构建 SamplerChain（严格隔离 GBNF 语法链与重复惩罚链）
    const SamplingParams sp = opts.override_sampling ? opts.sampling : cfg_.sampling;
    UniqueSampler smpl(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    if (!smpl) {
        if (err_out) *err_out = "llama_sampler_chain_init 失败";
        return result;
    }

    const bool has_grammar = !opts.gbnf_grammar.empty();
    if (has_grammar) {
        llama_sampler* gram = llama_sampler_init_grammar(
            vocab_, opts.gbnf_grammar.c_str(), opts.gbnf_root.c_str());
        if (gram == nullptr) {
            if (err_out) *err_out = "llama_sampler_init_grammar 失败：请检查 GBNF 语法规则";
            return result;
        }
        llama_sampler_chain_add(smpl.get(), gram);
    } else if (sp.penalty_last_n > 0 &&
               (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f)) {
        llama_sampler_chain_add(
            smpl.get(),
            llama_sampler_init_penalties(n_vocab(), sp.penalty_last_n,
                                         sp.penalty_repeat, sp.penalty_freq, sp.penalty_present));
        // 无语法约束时，把完整 prompt Token 喂入惩罚采样器以感知历史重复词
        for (int32_t tok : prefix_tokens) {
            llama_sampler_accept(smpl.get(), tok);
        }
        for (int32_t tok : suffix_tokens) {
            llama_sampler_accept(smpl.get(), tok);
        }
    }

    if (sp.temperature <= 0.0f) {
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_greedy());
    } else {
        if (sp.top_k > 0) {
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_k(sp.top_k));
        }
        if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            llama_sampler_chain_add(smpl.get(), llama_sampler_init_top_p(sp.top_p, 1));
        }
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_temp(sp.temperature));
        llama_sampler_chain_add(smpl.get(), llama_sampler_init_dist(sp.seed));
    }

    // 4. 自回归 Decode 循环
    BatchGuard step_guard(1);
    SteadyClock::time_point t_first_tok{};
    bool got_first_tok = false;

    for (int32_t step = 0; step < opts.max_new_tokens; ++step) {
        if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
            m.cancelled = true;
            break;
        }

        // 重要：现代 llama.cpp 的 llama_sampler_sample 内部已自动调用 llama_sampler_accept，
        // 切勿在采样后重复手动调用 llama_sampler_accept(smpl, next_tok)，否则会击穿 GBNF 栈！
        const llama_token next_tok = llama_sampler_sample(smpl.get(), ctx_, -1);

        if (!got_first_tok) {
            t_first_tok = SteadyClock::now();
            m.ttft_ms = elapsed_ms(t_start, t_first_tok);
            got_first_tok = true;
        }

        if (llama_vocab_is_eog(vocab_, next_tok)) {
            m.hit_eos = true;
            break;
        }

        const std::string piece = detokenize_piece(next_tok, false);
        const size_t prev_len = result.text.size();
        result.text += piece;
        ++m.gen_tokens;

        if (match_stop_sequence(result.text, opts.stop_sequences, prev_len)) {
            m.hit_stop_seq = true;
            break;
        }

        if (on_piece && !piece.empty()) {
            if (!on_piece(piece)) {
                m.cancelled = true;
                break;
            }
        }

        // 若本步已是最后一个允许生成的 Token，无需再执行多余的前向 llama_decode
        if (step + 1 >= opts.max_new_tokens) {
            break;
        }

        reset_batch(step_guard.batch);
        push_batch_token(step_guard.batch, next_tok, static_cast<llama_pos>(cur_pos++), 0, true);
        const int rc = llama_decode(ctx_, step_guard.batch);
        if (rc != 0) {
            if (err_out) {
                *err_out = "llama_decode Decode 失败，返回码=" + std::to_string(rc);
            }
            break;
        }
    }

    const auto t_end = SteadyClock::now();
    m.total_ms = elapsed_ms(t_start, t_end);
    if (got_first_tok) {
        m.decode_ms = elapsed_ms(t_first_tok, t_end);
        if (m.gen_tokens >= 2 && m.decode_ms > 0.0) {
            m.decode_tps = static_cast<double>(m.gen_tokens - 1) / (m.decode_ms / 1000.0);
        }
    }
    m.rss_mb = query_rss_mb(false);
    m.rss_hwm_mb = query_rss_mb(true);
    return result;
}

}  // namespace edgellm
```

::: info `llama.cpp` 关键函数避坑提醒
1. **不要使用 `llama_batch_get_one()` 做缓存续写**：`PrefixStateCache::restore()` 之后 `pos` 必须从 `prefix_tokens.size()` 开始递增；显式 `llama_batch_init` + `push_batch_token` 精确控制 `pos[i]` 与 `logits[i]`，既能只计算最后一个 Token 的 logits（节省大量 CPU/GPU 算力），又能彻底规避位置编码错位。
2. **关于 `cache_.restore()` 时的 `llama_memory_clear(mem, true)`**：对纯 Transformer 只影响 KV Cache；而对 `Qwen3.5` 的 Gated DeltaNet 来说，传入 `data = true` 会确保底层状态张量彻底清零后再覆盖快照，避免残余递推值污染新会话。
:::

引擎底座已就位！下一步进入最具工业辨识度的控制层：**[Step 3：Thinking 模式流式分离器、GBNF 语法约束与强类型 Tool Calling 调度 →](/projects/edgellm-runtime/step3-thinking-grammar-and-tools)**。
