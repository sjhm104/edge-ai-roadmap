---
title: Step 2 · 零依赖 C++17 Q4_0/Q4_K/Q8_0 微内核（AVX2 maddubs / NEON sdot）与 Arena 内存池
description: 端侧 AI 底层硬核核心：纯手写 64B 对齐零堆分配 Arena 内存池、GGML 标准 Q4_0/Q4_K/Q8_0 块格式、Q4×FP32 与 Q4_0×Q8_0 整数点积（AVX2 _mm256_maddubs_epi16 / ARM64 NEON vdotq_s32 + vmull_s8 回退）、多线程行切片与 4 档精度/加速比基准。
---

# Step 2（硬核自研核心）：零依赖 C++17 `Q4_0`/`Q4_K`/`Q8_0` 微内核与 Arena 内存池

这一步**不依赖 `llama.cpp`、不依赖任何模型文件**，纯手写现代 C++17 底层推理原语，在你的 **8 GB VMware Ubuntu 24.04.5 LTS** 上秒级编译、秒级跑出真实数值校验与 **4 档微内核（含 `Q4_0×Q8_0` 整数点积与多线程行切片）** 加速比！

本 Step 一次交付 **4 个零省略源码文件**：
1. **`include/aligned_arena.hpp`**：64 字节缓存行对齐的线性 Arena 内存池，服务热路径零 `malloc`/`free`、零碎片；
2. **`include/q4_kernel.hpp`**：GGML 兼容 `BlockQ4_0`（18 B）、`BlockQ4_K`（144 B）、**`BlockQ8_0`（34 B）** 内存布局、FP16 位转换与 `Q4×F32` / **`Q4_0×Q8_0` 整数点积 + 多线程 GEMV** 接口；
3. **`src/q4_kernel.cpp`**：完整 **标量参考实现** + **x86 AVX2+FMA（含 `_mm256_maddubs_epi16` + `_mm256_madd_epi16`）** + **ARM64 NEON / DotProd（含 `vdotq_s32` 与 `vmull_s8 + vpadalq_s16` 回退）** + **`std::thread` 轻量行切片**；
4. **`src/bench_microkernel.cpp`**：4 档基准程序（`Q4_0×F32 Scalar`、`Q4_0×F32 SIMD`、`Q4_0×Q8_0 Scalar`、`Q4_0×Q8_0 SIMD` + `Q4_K×F32`），支持 `--threads N`，同时验证 SIMD 与 Scalar 严格对齐（`< 1e-4`）以及 `Q4×Q8` 相对 `FP32` 的量化误差（RMSE / Cosine）。

---

## 1. `include/aligned_arena.hpp`（64B 对齐零堆分配内存池）

新建 `edgellm-runtime-pro/include/aligned_arena.hpp`：

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>
#include <type_traits>

namespace edgellm {

// 64B 缓存行对齐线性 Arena 内存池（热路径零堆分配、Move-Only、O(1) 整体复用）
class AlignedArena {
public:
    static constexpr size_t kDefaultAlign = 64;

    explicit AlignedArena(size_t capacity_bytes = 0, size_t base_align = kDefaultAlign)
        : base_align_(normalize_align(base_align)) {
        if (capacity_bytes > 0) {
            reserve(capacity_bytes);
        }
    }

    ~AlignedArena() { release(); }

    AlignedArena(const AlignedArena&) = delete;
    AlignedArena& operator=(const AlignedArena&) = delete;

    AlignedArena(AlignedArena&& other) noexcept
        : base_(other.base_),
          capacity_(other.capacity_),
          offset_(other.offset_),
          peak_used_(other.peak_used_),
          base_align_(other.base_align_) {
        other.base_ = nullptr;
        other.capacity_ = 0;
        other.offset_ = 0;
        other.peak_used_ = 0;
    }

    AlignedArena& operator=(AlignedArena&& other) noexcept {
        if (this != &other) {
            release();
            base_ = other.base_;
            capacity_ = other.capacity_;
            offset_ = other.offset_;
            peak_used_ = other.peak_used_;
            base_align_ = other.base_align_;
            other.base_ = nullptr;
            other.capacity_ = 0;
            other.offset_ = 0;
            other.peak_used_ = 0;
        }
        return *this;
    }

    bool reserve(size_t capacity_bytes) {
        release();
        if (capacity_bytes == 0) {
            return true;
        }
        // posix_memalign / aligned_alloc 要求总大小按对齐边界向上取整
        const size_t rounded = align_up(capacity_bytes, base_align_);
#if defined(_WIN32)
        void* p = _aligned_malloc(rounded, base_align_);
#else
        void* p = nullptr;
        if (posix_memalign(&p, base_align_, rounded) != 0) {
            p = nullptr;
        }
#endif
        if (p == nullptr) {
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        capacity_ = rounded;
        offset_ = 0;
        peak_used_ = 0;
        return true;
    }

    void reset() noexcept { offset_ = 0; }

    void* alloc_bytes(size_t size, size_t align = kDefaultAlign) noexcept {
        if (base_ == nullptr || size == 0) {
            return nullptr;
        }
        const size_t eff_align = normalize_align(align);
        const uintptr_t cur_addr = reinterpret_cast<uintptr_t>(base_ + offset_);
        const uintptr_t aligned_addr = align_up_uintptr(cur_addr, eff_align);
        const size_t next_offset = static_cast<size_t>(aligned_addr - reinterpret_cast<uintptr_t>(base_)) + size;
        if (next_offset > capacity_) {
            return nullptr;
        }
        offset_ = next_offset;
        if (offset_ > peak_used_) {
            peak_used_ = offset_;
        }
        return reinterpret_cast<void*>(aligned_addr);
    }

    template <typename T>
    T* alloc_array(size_t count, size_t align = kDefaultAlign) noexcept {
        static_assert(std::is_trivially_destructible_v<T>,
                      "AlignedArena 仅适用于无需逐个析构的 POD/数值张量缓冲");
        if (count == 0) {
            return nullptr;
        }
        const size_t eff_align = (align > alignof(T)) ? align : alignof(T);
        void* raw = alloc_bytes(count * sizeof(T), eff_align);
        if (raw == nullptr) {
            return nullptr;
        }
        return static_cast<T*>(raw);
    }

    size_t save_mark() const noexcept { return offset_; }

    void restore_mark(size_t mark) noexcept {
        if (mark <= offset_) {
            offset_ = mark;
        }
    }

    size_t capacity() const noexcept { return capacity_; }
    size_t used() const noexcept { return offset_; }
    size_t peak_used() const noexcept { return peak_used_; }
    size_t remaining() const noexcept { return (capacity_ >= offset_) ? (capacity_ - offset_) : 0; }
    bool valid() const noexcept { return base_ != nullptr; }

private:
    static constexpr size_t normalize_align(size_t a) noexcept {
        size_t res = 8;
        while (res < a) {
            res <<= 1;
        }
        return res;
    }

    static constexpr size_t align_up(size_t v, size_t a) noexcept {
        return (v + a - 1) & ~(a - 1);
    }

    static constexpr uintptr_t align_up_uintptr(uintptr_t v, size_t a) noexcept {
        return (v + static_cast<uintptr_t>(a - 1)) & ~static_cast<uintptr_t>(a - 1);
    }

    void release() noexcept {
        if (base_ != nullptr) {
#if defined(_WIN32)
            _aligned_free(base_);
#else
            std::free(base_);
#endif
            base_ = nullptr;
        }
        capacity_ = 0;
        offset_ = 0;
        peak_used_ = 0;
    }

    uint8_t* base_ = nullptr;
    size_t capacity_ = 0;
    size_t offset_ = 0;
    size_t peak_used_ = 0;
    size_t base_align_ = kDefaultAlign;
};

// RAII 临时作用域分配守卫：析构时 O(1) 回退 Arena 游标
class ArenaScope {
public:
    explicit ArenaScope(AlignedArena& arena) noexcept
        : arena_(arena), mark_(arena.save_mark()) {}
    ~ArenaScope() { arena_.restore_mark(mark_); }

    ArenaScope(const ArenaScope&) = delete;
    ArenaScope& operator=(const ArenaScope&) = delete;

private:
    AlignedArena& arena_;
    size_t mark_;
};

}  // namespace edgellm
```

---

## 2. `include/q4_kernel.hpp`（`Q4_0`/`Q4_K` 块布局与微内核接口）

新建 `edgellm-runtime-pro/include/q4_kernel.hpp`：

```cpp
#pragma once

#include <cstddef>
#include <cstdint>

namespace edgellm {

// GGML 标准块常量
constexpr int kQ4_0BlockSize = 32;     // 每块 32 个权重，2B FP16 scale + 16B packed = 18B (4.5 bpw)
constexpr int kQ8_0BlockSize = 32;     // 每块 32 个激活，2B FP16 scale + 32B int8 = 34B (8.5 bpw)
constexpr int kQ4_KBlockSize = 256;    // 每超块 256 个权重，2+2+12+128 = 144B (4.5 bpw)
constexpr int kQ4_KScaleBytes = 12;

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;                         // IEEE 754 binary16 scale
    uint8_t qs[kQ4_0BlockSize / 2];     // 16 字节: 低 nibble = q[0..15], 高 nibble = q[16..31]
};

struct BlockQ8_0 {
    uint16_t d;                         // IEEE 754 binary16 scale
    int8_t qs[kQ8_0BlockSize];          // 32 个有符号 int8 量化激活 [-127, 127]
};

struct BlockQ4_K {
    uint16_t d;                         // 超块 scale (FP16)
    uint16_t dmin;                      // 超块 min (FP16)
    uint8_t scales[kQ4_KScaleBytes];    // 8 组 6-bit scale + 6-bit min 紧凑打包
    uint8_t qs[kQ4_KBlockSize / 2];     // 128 字节 4-bit 量化权重
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");

enum class KernelBackend {
    Auto,
    Scalar,
    Simd,
};

// 返回当前编译目标可用的最佳向量指令集名称（例如 "AVX2+FMA" / "NEON+DotProd" / "Scalar"）
const char* active_simd_backend_name() noexcept;
// 返回 Q4_0×Q8_0 整数点积路径名称（例如 "AVX2-maddubs" / "NEON-sdot" / "NEON-vmull_s8" / "Scalar"）
const char* active_q4q8_backend_name() noexcept;

// IEEE 754 FP16 <-> FP32 无硬件依赖精确位转换
float fp16_to_fp32(uint16_t h) noexcept;
uint16_t fp32_to_fp16(float f) noexcept;

// Q4_K 12 字节 packed scales 解码：取出第 j 组 (0..7) 的 6-bit scale 与 min
void decode_q4k_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) noexcept;

// 量化与反量化（用于精度验证、微内核压测及激活/权重预处理）
void quantize_row_q4_0(const float* src, BlockQ4_0* dst, int64_t n);
void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, int64_t n);

void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int64_t n);

void quantize_row_q4_k(const float* src, BlockQ4_K* dst, int64_t n);
void dequantize_row_q4_k(const BlockQ4_K* src, float* dst, int64_t n);

// 单行点积：y = dot(w_q4, x_fp32)
float dot_q4_0_f32_scalar(const BlockQ4_0* w, const float* x, int64_t k) noexcept;
float dot_q4_0_f32_simd(const BlockQ4_0* w, const float* x, int64_t k) noexcept;

// 单行整数点积：y = dot(w_q4_0, x_q8_0)
float dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int64_t k) noexcept;
float dot_q4_0_q8_0_simd(const BlockQ4_0* w, const BlockQ8_0* x, int64_t k) noexcept;

float dot_q4_k_f32_scalar(const BlockQ4_K* w, const float* x, int64_t k) noexcept;
float dot_q4_k_f32_simd(const BlockQ4_K* w, const float* x, int64_t k) noexcept;

// Decode 阶段核心 GEMV：y[m] = sum_{i=0..k-1} W[m, i] * x[i]
// 要求 k 分别为 32 (Q4_0/Q8_0) 或 256 (Q4_K) 的整数倍
void gemv_q4_0_f32(const BlockQ4_0* w,
                   const float* x,
                   float* y,
                   int64_t rows,
                   int64_t cols,
                   KernelBackend backend = KernelBackend::Auto) noexcept;

void gemv_q4_0_q8_0_mt(const BlockQ4_0* w,
                       const BlockQ8_0* x,
                       float* y,
                       int64_t rows,
                       int64_t cols,
                       int num_threads = 1,
                       KernelBackend backend = KernelBackend::Auto);

void gemv_q4_k_f32(const BlockQ4_K* w,
                   const float* x,
                   float* y,
                   int64_t rows,
                   int64_t cols,
                   KernelBackend backend = KernelBackend::Auto) noexcept;

}  // namespace edgellm
```

---

## 3. `src/q4_kernel.cpp`（标量 + AVX2+FMA + ARM64 NEON/DotProd 双向量核）

新建 `edgellm-runtime-pro/src/q4_kernel.cpp`：

```cpp
#include "q4_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define EDGELLM_HAS_AVX2 1
#else
#define EDGELLM_HAS_AVX2 0
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define EDGELLM_HAS_NEON 1
#else
#define EDGELLM_HAS_NEON 0
#endif

#if defined(__ARM_FEATURE_DOTPROD)
#define EDGELLM_HAS_ARM_DOTPROD 1
#else
#define EDGELLM_HAS_ARM_DOTPROD 0
#endif

namespace edgellm {
namespace {

inline float bit_cast_u32_to_f32(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint32_t bit_cast_f32_to_u32(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

#if EDGELLM_HAS_AVX2
inline float hsum_m256(__m256 v) noexcept {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

#if EDGELLM_HAS_NEON
inline float hsum_f32x4(float32x4_t v) noexcept {
#if defined(__aarch64__)
    return vaddvq_f32(v);
#else
    const float32x2_t sum2 = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    const float32x2_t res = vpadd_f32(sum2, sum2);
    return vget_lane_f32(res, 0);
#endif
}
#endif

}  // namespace

const char* active_simd_backend_name() noexcept {
#if EDGELLM_HAS_AVX2
    return "AVX2+FMA";
#elif EDGELLM_HAS_NEON && EDGELLM_HAS_ARM_DOTPROD
    return "NEON+DotProd";
#elif EDGELLM_HAS_NEON
    return "NEON";
#else
    return "Scalar";
#endif
}

const char* active_q4q8_backend_name() noexcept {
#if EDGELLM_HAS_AVX2
    return "AVX2-maddubs";
#elif EDGELLM_HAS_NEON && EDGELLM_HAS_ARM_DOTPROD
    return "NEON-sdot";
#elif EDGELLM_HAS_NEON
    return "NEON-vmull_s8";
#else
    return "Scalar";
#endif
}

float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // 次正规数规格化
            uint32_t e = 127 - 15 + 1;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    return bit_cast_u32_to_f32(out);
}

uint16_t fp32_to_fp16(float f) noexcept {
    const uint32_t u = bit_cast_f32_to_u32(f);
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;

    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    // 就近偶舍入简化版
    uint32_t rounded = (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13);
    if (rounded >= 0x7C00u) {
        rounded = 0x7C00u;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(rounded));
}

void decode_q4k_scale_min(int j, const uint8_t* scales, uint8_t& sc, uint8_t& m) noexcept {
    if (j < 4) {
        sc = scales[j] & 63u;
        m = scales[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((scales[j + 4] & 0x0Fu) | ((scales[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
    }
}

void quantize_row_q4_0(const float* src, BlockQ4_0* dst, int64_t n) {
    const int64_t nb = n / kQ4_0BlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * kQ4_0BlockSize;
        float max_val = 0.0f;
        float amax = 0.0f;
        for (int j = 0; j < kQ4_0BlockSize; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) {
                amax = av;
                max_val = x[j];
            }
        }
        const float d = max_val / -8.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = fp32_to_fp16(d);

        for (int j = 0; j < kQ4_0BlockSize / 2; ++j) {
            const int xi0 = std::clamp(static_cast<int>(std::lround(x[j] * id)) + 8, 0, 15);
            const int xi1 = std::clamp(static_cast<int>(std::lround(x[j + 16] * id)) + 8, 0, 15);
            dst[b].qs[j] = static_cast<uint8_t>(xi0 | (xi1 << 4));
        }
    }
}

void dequantize_row_q4_0(const BlockQ4_0* src, float* dst, int64_t n) {
    const int64_t nb = n / kQ4_0BlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d);
        float* y = dst + b * kQ4_0BlockSize;
        for (int j = 0; j < kQ4_0BlockSize / 2; ++j) {
            const uint8_t packed = src[b].qs[j];
            y[j] = (static_cast<int>(packed & 0x0Fu) - 8) * d;
            y[j + 16] = (static_cast<int>(packed >> 4) - 8) * d;
        }
    }
}

void quantize_row_q8_0(const float* src, BlockQ8_0* dst, int64_t n) {
    const int64_t nb = n / kQ8_0BlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * kQ8_0BlockSize;
        float amax = 0.0f;
        for (int j = 0; j < kQ8_0BlockSize; ++j) {
            const float av = std::fabs(x[j]);
            if (av > amax) amax = av;
        }
        const float d = amax / 127.0f;
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = fp32_to_fp16(d);
        for (int j = 0; j < kQ8_0BlockSize; ++j) {
            const int q = std::clamp(static_cast<int>(std::lround(x[j] * id)), -127, 127);
            dst[b].qs[j] = static_cast<int8_t>(q);
        }
    }
}

void quantize_row_q4_k(const float* src, BlockQ4_K* dst, int64_t n) {
    const int64_t nb = n / kQ4_KBlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const float* x = src + b * kQ4_KBlockSize;
        float sub_scales[8] = {};
        float sub_mins[8] = {};
        float max_scale = 0.0f;
        float max_min = 0.0f;

        for (int j = 0; j < 8; ++j) {
            const float* sub = x + j * 32;
            float vmin = 0.0f;
            float vmax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                if (sub[i] < vmin) vmin = sub[i];
                if (sub[i] > vmax) vmax = sub[i];
            }
            const float m = -vmin;
            const float sc = (vmax - vmin) / 15.0f;
            sub_scales[j] = sc;
            sub_mins[j] = m;
            if (sc > max_scale) max_scale = sc;
            if (m > max_min) max_min = m;
        }

        const float d = max_scale / 63.0f;
        const float dmin = max_min / 63.0f;
        dst[b].d = fp32_to_fp16(d);
        dst[b].dmin = fp32_to_fp16(dmin);
        std::memset(dst[b].scales, 0, kQ4_KScaleBytes);

        uint8_t qsc[8] = {};
        uint8_t qm[8] = {};
        const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const float idmin = (dmin > 0.0f) ? (1.0f / dmin) : 0.0f;

        for (int j = 0; j < 8; ++j) {
            qsc[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(sub_scales[j] * id)), 0, 63));
            qm[j] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(sub_mins[j] * idmin)), 0, 63));
            if (j < 4) {
                dst[b].scales[j] = qsc[j];
                dst[b].scales[j + 4] = qm[j];
            } else {
                dst[b].scales[j + 4] = static_cast<uint8_t>((qsc[j] & 0x0Fu) | ((qm[j] & 0x0Fu) << 4));
                dst[b].scales[j - 4] |= static_cast<uint8_t>((qsc[j] >> 4) << 6);
                dst[b].scales[j] |= static_cast<uint8_t>((qm[j] >> 4) << 6);
            }
        }

        const float fd = fp16_to_fp32(dst[b].d);
        const float fm = fp16_to_fp32(dst[b].dmin);
        // 4 组 × 64 元素：低 nibble 存前 32，高 nibble 存后 32（严格对齐 GGML Q4_K 布局）
        for (int g = 0; g < 4; ++g) {
            const float s0 = fd * static_cast<float>(qsc[2 * g]);
            const float m0 = fm * static_cast<float>(qm[2 * g]);
            const float s1 = fd * static_cast<float>(qsc[2 * g + 1]);
            const float m1 = fm * static_cast<float>(qm[2 * g + 1]);
            const float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
            const float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;

            const float* x0 = x + (2 * g) * 32;
            const float* x1 = x + (2 * g + 1) * 32;
            uint8_t* q = dst[b].qs + g * 32;
            for (int l = 0; l < 32; ++l) {
                const int v0 = std::clamp(static_cast<int>(std::lround((x0[l] + m0) * inv0)), 0, 15);
                const int v1 = std::clamp(static_cast<int>(std::lround((x1[l] + m1) * inv1)), 0, 15);
                q[l] = static_cast<uint8_t>(v0 | (v1 << 4));
            }
        }
    }
}

void dequantize_row_q4_k(const BlockQ4_K* src, float* dst, int64_t n) {
    const int64_t nb = n / kQ4_KBlockSize;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(src[b].d);
        const float dmin = fp16_to_fp32(src[b].dmin);
        const uint8_t* q = src[b].qs;
        float* y = dst + b * kQ4_KBlockSize;
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            decode_q4k_scale_min(2 * g, src[b].scales, sc0, m0);
            decode_q4k_scale_min(2 * g + 1, src[b].scales, sc1, m1);
            const float s0 = d * static_cast<float>(sc0);
            const float min0 = dmin * static_cast<float>(m0);
            const float s1 = d * static_cast<float>(sc1);
            const float min1 = dmin * static_cast<float>(m1);
            for (int l = 0; l < 32; ++l) {
                y[l] = s0 * static_cast<float>(q[l] & 0x0Fu) - min0;
                y[l + 32] = s1 * static_cast<float>(q[l] >> 4) - min1;
            }
            q += 32;
            y += 64;
        }
    }
}

// ============================================================================
// Q4_0 点积：标量参考 vs AVX2+FMA / NEON
// ============================================================================
float dot_q4_0_f32_scalar(const BlockQ4_0* w, const float* x, int64_t k) noexcept {
    const int64_t nb = k / kQ4_0BlockSize;
    float total = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const float* xb = x + b * kQ4_0BlockSize;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const uint8_t p = w[b].qs[j];
            const float w0 = static_cast<float>(static_cast<int>(p & 0x0Fu) - 8);
            const float w1 = static_cast<float>(static_cast<int>(p >> 4) - 8);
            block_sum += w0 * xb[j] + w1 * xb[j + 16];
        }
        total += d * block_sum;
    }
    return total;
}

float dot_q4_0_f32_simd(const BlockQ4_0* w, const float* x, int64_t k) noexcept {
#if EDGELLM_HAS_AVX2
    const int64_t nb = k / kQ4_0BlockSize;
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i bias = _mm256_set1_epi32(8);

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const __m128i q_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs));
        const __m128i q_lo = _mm_and_si128(q_raw, mask_lo);
        const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q_raw, 4), mask_lo);

        const float* xb = x + b * kQ4_0BlockSize;
        __m256 bsum = _mm256_setzero_ps();

        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q_lo), bias));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q_lo, 8)), bias));
        const __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(q_hi), bias));
        const __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(q_hi, 8)), bias));

        bsum = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xb + 0), bsum);
        bsum = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xb + 8), bsum);
        bsum = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xb + 16), bsum);
        bsum = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xb + 24), bsum);

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), bsum, acc);
    }
    return hsum_m256(acc);
#elif EDGELLM_HAS_NEON
    const int64_t nb = k / kQ4_0BlockSize;
    float32x4_t acc = vdupq_n_f32(0.0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int16x8_t bias16 = vdupq_n_s16(8);

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const uint8x16_t q_raw = vld1q_u8(w[b].qs);
        const uint8x16_t q_lo = vandq_u8(q_raw, mask_lo);
        const uint8x16_t q_hi = vshrq_n_u8(q_raw, 4);

        const int16x8_t lo0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q_lo))), bias16);
        const int16x8_t lo1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q_lo))), bias16);
        const int16x8_t hi0 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(q_hi))), bias16);
        const int16x8_t hi1 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(q_hi))), bias16);

        const float* xb = x + b * kQ4_0BlockSize;
        float32x4_t bsum = vdupq_n_f32(0.0f);
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))), vld1q_f32(xb + 0));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vld1q_f32(xb + 4));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))), vld1q_f32(xb + 8));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vld1q_f32(xb + 12));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))), vld1q_f32(xb + 16));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))), vld1q_f32(xb + 20));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))), vld1q_f32(xb + 24));
        bsum = vmlaq_f32(bsum, vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))), vld1q_f32(xb + 28));

        acc = vmlaq_n_f32(acc, bsum, d);
    }
    return hsum_f32x4(acc);
#else
    return dot_q4_0_f32_scalar(w, x, k);
#endif
}

// ============================================================================
// Q4_0 × Q8_0 整数点积：标量参考 vs AVX2 maddubs / ARM64 NEON sdot
// 代数恒等式: sum((q_u8 - 8) * x_i8) = sum(q_u8 * x_i8) - 8 * sum(x_i8)
// 注意 AVX2 _mm256_maddubs_epi16(a, b) 要求 a 为无符号 uint8、b 为有符号 int8！
// ============================================================================
float dot_q4_0_q8_0_scalar(const BlockQ4_0* w, const BlockQ8_0* x, int64_t k) noexcept {
    const int64_t nb = k / kQ4_0BlockSize;
    float total = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const float dw = fp16_to_fp32(w[b].d);
        const float dx = fp16_to_fp32(x[b].d);
        int32_t sum_i = 0;
        for (int j = 0; j < 16; ++j) {
            const uint8_t p = w[b].qs[j];
            const int32_t q0 = static_cast<int32_t>(p & 0x0Fu) - 8;
            const int32_t q1 = static_cast<int32_t>(p >> 4) - 8;
            sum_i += q0 * static_cast<int32_t>(x[b].qs[j]);
            sum_i += q1 * static_cast<int32_t>(x[b].qs[j + 16]);
        }
        total += (dw * dx) * static_cast<float>(sum_i);
    }
    return total;
}

float dot_q4_0_q8_0_simd(const BlockQ4_0* w, const BlockQ8_0* x, int64_t k) noexcept {
#if EDGELLM_HAS_AVX2
    const int64_t nb = k / kQ4_0BlockSize;
    __m256 acc = _mm256_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones_u8 = _mm256_set1_epi8(1);
    const __m256i ones_i16 = _mm256_set1_epi16(1);

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d);

        // q_lo = q[0..15], q_hi = q[16..31]，全部为无符号 uint8 [0..15]
        const __m128i q_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[b].qs));
        const __m128i q_lo = _mm_and_si128(q_raw, mask_lo);
        const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q_raw, 4), mask_lo);
        const __m256i q_u8 = _mm256_inserti128_si256(_mm256_castsi128_si256(q_lo), q_hi, 1);

        // x_i8 = x[0..31]，有符号 int8 [-127..127]（即使 -128 也不溢出！）
        const __m256i x_i8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));

        // 1) 成对乘加: u8[0..15] * i8[-128..127] -> 16 x i16 (最大幅值 3840 << 32767)
        const __m256i qx_i16 = _mm256_maddubs_epi16(q_u8, x_i8);
        // 2) 成对求和: 1 * x[2j] + 1 * x[2j+1] -> 16 x i16 (最大幅值 256)
        const __m256i sx_i16 = _mm256_maddubs_epi16(ones_u8, x_i8);
        // 3) 精确抵消零点偏移 8: qx - 8 * sx -> 16 x i16 (范围 [-2048, 2032]，零溢出)
        const __m256i diff_i16 = _mm256_sub_epi16(qx_i16, _mm256_slli_epi16(sx_i16, 3));
        // 4) 扩宽并成对累加到 8 x i32
        const __m256i sum_i32 = _mm256_madd_epi16(diff_i16, ones_i16);

        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sum_i32), acc);
    }
    return hsum_m256(acc);
#elif EDGELLM_HAS_NEON
    const int64_t nb = k / kQ4_0BlockSize;
    float total = 0.0f;
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);
    const int8x16_t bias8 = vdupq_n_s8(8);

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d) * fp16_to_fp32(x[b].d);
        const uint8x16_t q_raw = vld1q_u8(w[b].qs);
        const int8x16_t q_s8_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q_raw, mask_lo)), bias8);
        const int8x16_t q_s8_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q_raw, 4)), bias8);
        const int8x16_t x_s8_lo = vld1q_s8(x[b].qs + 0);
        const int8x16_t x_s8_hi = vld1q_s8(x[b].qs + 16);

#if EDGELLM_HAS_ARM_DOTPROD
        int32x4_t acc_i = vdupq_n_s32(0);
        acc_i = vdotq_s32(acc_i, q_s8_lo, x_s8_lo);
        acc_i = vdotq_s32(acc_i, q_s8_hi, x_s8_hi);
        const int32_t block_sum = vaddvq_s32(acc_i);
#else
        const int16x8_t p0 = vmull_s8(vget_low_s8(q_s8_lo), vget_low_s8(x_s8_lo));
        const int16x8_t p1 = vmull_s8(vget_high_s8(q_s8_lo), vget_high_s8(x_s8_lo));
        const int16x8_t p2 = vmull_s8(vget_low_s8(q_s8_hi), vget_low_s8(x_s8_hi));
        const int16x8_t p3 = vmull_s8(vget_high_s8(q_s8_hi), vget_high_s8(x_s8_hi));
        int32x4_t acc_i = vdupq_n_s32(0);
        acc_i = vpadalq_s16(acc_i, p0);
        acc_i = vpadalq_s16(acc_i, p1);
        acc_i = vpadalq_s16(acc_i, p2);
        acc_i = vpadalq_s16(acc_i, p3);
#if defined(__aarch64__)
        const int32_t block_sum = vaddvq_s32(acc_i);
#else
        const int32x2_t s2 = vadd_s32(vget_low_s32(acc_i), vget_high_s32(acc_i));
        const int32_t block_sum = vget_lane_s32(vpadd_s32(s2, s2), 0);
#endif
#endif
        total += d * static_cast<float>(block_sum);
    }
    return total;
#else
    return dot_q4_0_q8_0_scalar(w, x, k);
#endif
}

// ============================================================================
// Q4_K 点积：利用代数分配律 sum((s*q - m)*x) = s*sum(q*x) - m*sum(x) 减少 FMA
// ============================================================================
float dot_q4_k_f32_scalar(const BlockQ4_K* w, const float* x, int64_t k) noexcept {
    const int64_t nb = k / kQ4_KBlockSize;
    float total = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* q = w[b].qs;
        const float* xb = x + b * kQ4_KBlockSize;
        float block_acc = 0.0f;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            decode_q4k_scale_min(2 * g, w[b].scales, sc0, m0);
            decode_q4k_scale_min(2 * g + 1, w[b].scales, sc1, m1);

            float qx0 = 0.0f, xsum0 = 0.0f;
            float qx1 = 0.0f, xsum1 = 0.0f;
            for (int l = 0; l < 32; ++l) {
                const float vx0 = xb[l];
                const float vx1 = xb[l + 32];
                qx0 += static_cast<float>(q[l] & 0x0Fu) * vx0;
                xsum0 += vx0;
                qx1 += static_cast<float>(q[l] >> 4) * vx1;
                xsum1 += vx1;
            }
            block_acc += d * static_cast<float>(sc0) * qx0 - dmin * static_cast<float>(m0) * xsum0;
            block_acc += d * static_cast<float>(sc1) * qx1 - dmin * static_cast<float>(m1) * xsum1;
            q += 32;
            xb += 64;
        }
        total += block_acc;
    }
    return total;
}

float dot_q4_k_f32_simd(const BlockQ4_K* w, const float* x, int64_t k) noexcept {
#if EDGELLM_HAS_AVX2
    const int64_t nb = k / kQ4_KBlockSize;
    __m256 total_vec = _mm256_setzero_ps();
    const __m128i mask_lo = _mm_set1_epi8(0x0F);

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* q = w[b].qs;
        const float* xb = x + b * kQ4_KBlockSize;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            decode_q4k_scale_min(2 * g, w[b].scales, sc0, m0);
            decode_q4k_scale_min(2 * g + 1, w[b].scales, sc1, m1);

            __m256 qx0 = _mm256_setzero_ps();
            __m256 xsum0 = _mm256_setzero_ps();
            __m256 qx1 = _mm256_setzero_ps();
            __m256 xsum1 = _mm256_setzero_ps();

            // 每次处理 16 字节 q -> 16 个低 nibble + 16 个高 nibble
            for (int off = 0; off < 32; off += 16) {
                const __m128i q_raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + off));
                const __m128i q_lo = _mm_and_si128(q_raw, mask_lo);
                const __m128i q_hi = _mm_and_si128(_mm_srli_epi16(q_raw, 4), mask_lo);

                const __m256 x0a = _mm256_loadu_ps(xb + off);
                const __m256 x0b = _mm256_loadu_ps(xb + off + 8);
                const __m256 x1a = _mm256_loadu_ps(xb + 32 + off);
                const __m256 x1b = _mm256_loadu_ps(xb + 32 + off + 8);

                qx0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_lo)), x0a, qx0);
                qx0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_lo, 8))), x0b, qx0);
                xsum0 = _mm256_add_ps(xsum0, _mm256_add_ps(x0a, x0b));

                qx1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_hi)), x1a, qx1);
                qx1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q_hi, 8))), x1b, qx1);
                xsum1 = _mm256_add_ps(xsum1, _mm256_add_ps(x1a, x1b));
            }

            const __m256 s0v = _mm256_set1_ps(d * static_cast<float>(sc0));
            const __m256 m0v = _mm256_set1_ps(dmin * static_cast<float>(m0));
            const __m256 s1v = _mm256_set1_ps(d * static_cast<float>(sc1));
            const __m256 m1v = _mm256_set1_ps(dmin * static_cast<float>(m1));

            total_vec = _mm256_fmadd_ps(s0v, qx0, total_vec);
            total_vec = _mm256_fnmadd_ps(m0v, xsum0, total_vec);
            total_vec = _mm256_fmadd_ps(s1v, qx1, total_vec);
            total_vec = _mm256_fnmadd_ps(m1v, xsum1, total_vec);

            q += 32;
            xb += 64;
        }
    }
    return hsum_m256(total_vec);
#elif EDGELLM_HAS_NEON
    const int64_t nb = k / kQ4_KBlockSize;
    float32x4_t total_vec = vdupq_n_f32(0.0f);
    const uint8x16_t mask_lo = vdupq_n_u8(0x0F);

    for (int64_t b = 0; b < nb; ++b) {
        const float d = fp16_to_fp32(w[b].d);
        const float dmin = fp16_to_fp32(w[b].dmin);
        const uint8_t* q = w[b].qs;
        const float* xb = x + b * kQ4_KBlockSize;

        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            decode_q4k_scale_min(2 * g, w[b].scales, sc0, m0);
            decode_q4k_scale_min(2 * g + 1, w[b].scales, sc1, m1);

            float32x4_t qx0 = vdupq_n_f32(0.0f);
            float32x4_t xsum0 = vdupq_n_f32(0.0f);
            float32x4_t qx1 = vdupq_n_f32(0.0f);
            float32x4_t xsum1 = vdupq_n_f32(0.0f);

            for (int off = 0; off < 32; off += 16) {
                const uint8x16_t q_raw = vld1q_u8(q + off);
                const uint8x16_t ql = vandq_u8(q_raw, mask_lo);
                const uint8x16_t qh = vshrq_n_u8(q_raw, 4);

                const uint16x8_t ql0 = vmovl_u8(vget_low_u8(ql));
                const uint16x8_t ql1 = vmovl_u8(vget_high_u8(ql));
                const uint16x8_t qh0 = vmovl_u8(vget_low_u8(qh));
                const uint16x8_t qh1 = vmovl_u8(vget_high_u8(qh));

                const float32x4_t x0_0 = vld1q_f32(xb + off + 0);
                const float32x4_t x0_1 = vld1q_f32(xb + off + 4);
                const float32x4_t x0_2 = vld1q_f32(xb + off + 8);
                const float32x4_t x0_3 = vld1q_f32(xb + off + 12);

                qx0 = vmlaq_f32(qx0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(ql0))), x0_0);
                qx0 = vmlaq_f32(qx0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(ql0))), x0_1);
                qx0 = vmlaq_f32(qx0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(ql1))), x0_2);
                qx0 = vmlaq_f32(qx0, vcvtq_f32_u32(vmovl_u16(vget_high_u16(ql1))), x0_3);
                xsum0 = vaddq_f32(xsum0, vaddq_f32(vaddq_f32(x0_0, x0_1), vaddq_f32(x0_2, x0_3)));

                const float32x4_t x1_0 = vld1q_f32(xb + 32 + off + 0);
                const float32x4_t x1_1 = vld1q_f32(xb + 32 + off + 4);
                const float32x4_t x1_2 = vld1q_f32(xb + 32 + off + 8);
                const float32x4_t x1_3 = vld1q_f32(xb + 32 + off + 12);

                qx1 = vmlaq_f32(qx1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qh0))), x1_0);
                qx1 = vmlaq_f32(qx1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qh0))), x1_1);
                qx1 = vmlaq_f32(qx1, vcvtq_f32_u32(vmovl_u16(vget_low_u16(qh1))), x1_2);
                qx1 = vmlaq_f32(qx1, vcvtq_f32_u32(vmovl_u16(vget_high_u16(qh1))), x1_3);
                xsum1 = vaddq_f32(xsum1, vaddq_f32(vaddq_f32(x1_0, x1_1), vaddq_f32(x1_2, x1_3)));
            }

            total_vec = vmlaq_n_f32(total_vec, qx0, d * static_cast<float>(sc0));
            total_vec = vmlsq_n_f32(total_vec, xsum0, dmin * static_cast<float>(m0));
            total_vec = vmlaq_n_f32(total_vec, qx1, d * static_cast<float>(sc1));
            total_vec = vmlsq_n_f32(total_vec, xsum1, dmin * static_cast<float>(m1));

            q += 32;
            xb += 64;
        }
    }
    return hsum_f32x4(total_vec);
#else
    return dot_q4_k_f32_scalar(w, x, k);
#endif
}

void gemv_q4_0_f32(const BlockQ4_0* w,
                   const float* x,
                   float* y,
                   int64_t rows,
                   int64_t cols,
                   KernelBackend backend) noexcept {
    const int64_t blocks_per_row = cols / kQ4_0BlockSize;
    const bool use_simd = (backend != KernelBackend::Scalar);
    for (int64_t r = 0; r < rows; ++r) {
        const BlockQ4_0* row_ptr = w + r * blocks_per_row;
        y[r] = use_simd ? dot_q4_0_f32_simd(row_ptr, x, cols)
                        : dot_q4_0_f32_scalar(row_ptr, x, cols);
    }
}

void gemv_q4_0_q8_0_mt(const BlockQ4_0* w,
                       const BlockQ8_0* x,
                       float* y,
                       int64_t rows,
                       int64_t cols,
                       int num_threads,
                       KernelBackend backend) {
    if (rows <= 0 || cols <= 0) return;
    const int64_t blocks_per_row = cols / kQ4_0BlockSize;
    const bool use_simd = (backend != KernelBackend::Scalar);

    auto run_range = [&](int64_t r_begin, int64_t r_end) noexcept {
        for (int64_t r = r_begin; r < r_end; ++r) {
            const BlockQ4_0* row_ptr = w + r * blocks_per_row;
            y[r] = use_simd ? dot_q4_0_q8_0_simd(row_ptr, x, cols)
                            : dot_q4_0_q8_0_scalar(row_ptr, x, cols);
        }
    };

    const int max_workers = static_cast<int>(std::min<int64_t>(rows, 1024));
    const int eff_threads = std::max(1, std::min(num_threads, max_workers));
    if (eff_threads <= 1) {
        run_range(0, rows);
        return;
    }

    const int64_t chunk = (rows + eff_threads - 1) / eff_threads;
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(eff_threads - 1));
    for (int t = 0; t < eff_threads - 1; ++t) {
        const int64_t rb = static_cast<int64_t>(t) * chunk;
        const int64_t re = std::min(rows, rb + chunk);
        if (rb >= re) break;
        workers.emplace_back(run_range, rb, re);
    }
    const int64_t last_rb = static_cast<int64_t>(eff_threads - 1) * chunk;
    if (last_rb < rows) {
        run_range(last_rb, rows);
    }
    for (auto& th : workers) {
        if (th.joinable()) th.join();
    }
}

void gemv_q4_k_f32(const BlockQ4_K* w,
                   const float* x,
                   float* y,
                   int64_t rows,
                   int64_t cols,
                   KernelBackend backend) noexcept {
    const int64_t blocks_per_row = cols / kQ4_KBlockSize;
    const bool use_simd = (backend != KernelBackend::Scalar);
    for (int64_t r = 0; r < rows; ++r) {
        const BlockQ4_K* row_ptr = w + r * blocks_per_row;
        y[r] = use_simd ? dot_q4_k_f32_simd(row_ptr, x, cols)
                        : dot_q4_k_f32_scalar(row_ptr, x, cols);
    }
}

}  // namespace edgellm
```

::: tip 关于 `Q4_0×Q8_0` `_mm256_maddubs_epi16` 符号陷阱的工程提醒
AVX2 的 `_mm256_maddubs_epi16(a, b)` 是**非对称**指令：`a` 按 **unsigned `uint8`** 解释，`b` 按 **signed `int8`** 解释。上面的实现刻意把 `q_u8 ∈ [0, 15]` 放进 `a`、把 `x_i8 ∈ [-127, 127]` 放进 `b`，再用 `qx_i16 - (sx_i16 << 3)` 精确抵消 `Q4_0` 的零点偏移 `8`（即使 `x_i8 = -128` 也不会溢出），从而在保持纯整数吞吐的同时与标量参考精确对齐。
:::

---

## 4. `src/bench_microkernel.cpp`（4 档基准：精度校验、Q8 误差与多线程加速比）

新建 `edgellm-runtime-pro/src/bench_microkernel.cpp`：

```cpp
#include "aligned_arena.hpp"
#include "q4_kernel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>

namespace {

using Clock = std::chrono::steady_clock;

struct ErrorMetrics {
    double max_abs = 0.0;
    double max_rel = 0.0;
    double rmse = 0.0;
    double cosine = 1.0;
};

ErrorMetrics compare_vectors(const float* a, const float* b, int64_t n) {
    ErrorMetrics m;
    double sum_sq_err = 0.0;
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (int64_t i = 0; i < n; ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        const double ae = std::fabs(va - vb);
        const double re = ae / std::max(1e-6, std::fabs(vb));
        if (ae > m.max_abs) m.max_abs = ae;
        if (re > m.max_rel) m.max_rel = re;
        sum_sq_err += ae * ae;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    m.rmse = (n > 0) ? std::sqrt(sum_sq_err / static_cast<double>(n)) : 0.0;
    const double denom = std::sqrt(na) * std::sqrt(nb);
    m.cosine = (denom > 0.0) ? (dot / denom) : 1.0;
    return m;
}

template <typename Fn>
double measure_avg_ms(int warmup, int iters, Fn&& fn) {
    for (int w = 0; w < warmup; ++w) fn();
    const auto t0 = Clock::now();
    for (int it = 0; it < iters; ++it) fn();
    const auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

void print_row(const char* tier,
               int64_t rows,
               int64_t cols,
               double ms,
               double speedup_vs_ref,
               double bytes_read,
               const char* extra) {
    const double bw_gb_s = (ms > 0.0) ? ((bytes_read / 1e9) / (ms / 1000.0)) : 0.0;
    std::cout << std::left << std::setw(26) << tier
              << " | " << rows << "x" << cols
              << " | " << std::fixed << std::setprecision(3) << std::setw(7) << ms << "ms"
              << " | " << std::setprecision(2) << std::setw(6) << speedup_vs_ref << "x"
              << " | BW=" << std::setprecision(2) << std::setw(6) << bw_gb_s << "GB/s"
              << " | " << extra << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    int num_threads = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            num_threads = std::max(1, std::atoi(argv[++i]));
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "用法: " << argv[0] << " [--threads N]\n";
            return 0;
        }
    }

    // Qwen4 典型隐藏维: 2048 x 2048（约 20 MiB 64B 对齐 Arena，8 GB VMware 轻松运行）
    constexpr int64_t kRows = 2048;
    constexpr int64_t kCols = 2048;
    constexpr int kWarmup = 3;
    constexpr int kIters = 15;

    edgellm::AlignedArena arena(32ULL * 1024ULL * 1024ULL);
    if (!arena.valid()) {
        std::cerr << "[fatal] 无法分配 32 MiB 64B 对齐 Arena 内存池\n";
        return 1;
    }

    const int64_t bpr_q4_0 = kCols / edgellm::kQ4_0BlockSize;
    const int64_t bpr_q8_0 = kCols / edgellm::kQ8_0BlockSize;
    const int64_t bpr_q4_k = kCols / edgellm::kQ4_KBlockSize;

    float* w_f32 = arena.alloc_array<float>(static_cast<size_t>(kRows * kCols));
    float* x_f32 = arena.alloc_array<float>(static_cast<size_t>(kCols));
    edgellm::BlockQ4_0* w_q4_0 = arena.alloc_array<edgellm::BlockQ4_0>(static_cast<size_t>(kRows * bpr_q4_0));
    edgellm::BlockQ8_0* x_q8_0 = arena.alloc_array<edgellm::BlockQ8_0>(static_cast<size_t>(bpr_q8_0));
    edgellm::BlockQ4_K* w_q4_k = arena.alloc_array<edgellm::BlockQ4_K>(static_cast<size_t>(kRows * bpr_q4_k));
    float* y_f32_scalar = arena.alloc_array<float>(static_cast<size_t>(kRows));
    float* y_f32_simd = arena.alloc_array<float>(static_cast<size_t>(kRows));
    float* y_q8_scalar = arena.alloc_array<float>(static_cast<size_t>(kRows));
    float* y_q8_simd = arena.alloc_array<float>(static_cast<size_t>(kRows));
    float* y_q4k_scalar = arena.alloc_array<float>(static_cast<size_t>(kRows));
    float* y_q4k_simd = arena.alloc_array<float>(static_cast<size_t>(kRows));

    if (!w_f32 || !x_f32 || !w_q4_0 || !x_q8_0 || !w_q4_k ||
        !y_f32_scalar || !y_f32_simd || !y_q8_scalar || !y_q8_simd ||
        !y_q4k_scalar || !y_q4k_simd) {
        std::cerr << "[fatal] Arena 容量不足\n";
        return 1;
    }

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < kRows * kCols; ++i) w_f32[i] = dist(rng);
    for (int64_t i = 0; i < kCols; ++i) x_f32[i] = dist(rng);
    for (int64_t r = 0; r < kRows; ++r) {
        edgellm::quantize_row_q4_0(w_f32 + r * kCols, w_q4_0 + r * bpr_q4_0, kCols);
        edgellm::quantize_row_q4_k(w_f32 + r * kCols, w_q4_k + r * bpr_q4_k, kCols);
    }
    edgellm::quantize_row_q8_0(x_f32, x_q8_0, kCols);

    // 1. 精度对拍
    edgellm::gemv_q4_0_f32(w_q4_0, x_f32, y_f32_scalar, kRows, kCols, edgellm::KernelBackend::Scalar);
    edgellm::gemv_q4_0_f32(w_q4_0, x_f32, y_f32_simd, kRows, kCols, edgellm::KernelBackend::Simd);
    edgellm::gemv_q4_0_q8_0_mt(w_q4_0, x_q8_0, y_q8_scalar, kRows, kCols, 1, edgellm::KernelBackend::Scalar);
    edgellm::gemv_q4_0_q8_0_mt(w_q4_0, x_q8_0, y_q8_simd, kRows, kCols, num_threads, edgellm::KernelBackend::Simd);
    edgellm::gemv_q4_k_f32(w_q4_k, x_f32, y_q4k_scalar, kRows, kCols, edgellm::KernelBackend::Scalar);
    edgellm::gemv_q4_k_f32(w_q4_k, x_f32, y_q4k_simd, kRows, kCols, edgellm::KernelBackend::Simd);

    const ErrorMetrics err_f32 = compare_vectors(y_f32_simd, y_f32_scalar, kRows);
    const ErrorMetrics err_q8_parity = compare_vectors(y_q8_simd, y_q8_scalar, kRows);
    const ErrorMetrics err_q8_vs_f32 = compare_vectors(y_q8_simd, y_f32_scalar, kRows);
    const ErrorMetrics err_q4k = compare_vectors(y_q4k_simd, y_q4k_scalar, kRows);

    const double bytes_q4_0_f32 = static_cast<double>(kRows * bpr_q4_0 * sizeof(edgellm::BlockQ4_0) + kCols * sizeof(float));
    const double bytes_q4_0_q8 = static_cast<double>(kRows * bpr_q4_0 * sizeof(edgellm::BlockQ4_0) + bpr_q8_0 * sizeof(edgellm::BlockQ8_0));
    const double bytes_q4_k_f32 = static_cast<double>(kRows * bpr_q4_k * sizeof(edgellm::BlockQ4_K) + kCols * sizeof(float));

    // 2. 4 档计时（基准 = Q4_0×F32 Scalar）
    const double ms_f32_sc = measure_avg_ms(kWarmup, kIters, [&]() {
        edgellm::gemv_q4_0_f32(w_q4_0, x_f32, y_f32_scalar, kRows, kCols, edgellm::KernelBackend::Scalar);
    });
    const double ms_f32_simd = measure_avg_ms(kWarmup, kIters, [&]() {
        edgellm::gemv_q4_0_f32(w_q4_0, x_f32, y_f32_simd, kRows, kCols, edgellm::KernelBackend::Simd);
    });
    const double ms_q8_sc = measure_avg_ms(kWarmup, kIters, [&]() {
        edgellm::gemv_q4_0_q8_0_mt(w_q4_0, x_q8_0, y_q8_scalar, kRows, kCols, 1, edgellm::KernelBackend::Scalar);
    });
    const double ms_q8_simd_1t = measure_avg_ms(kWarmup, kIters, [&]() {
        edgellm::gemv_q4_0_q8_0_mt(w_q4_0, x_q8_0, y_q8_simd, kRows, kCols, 1, edgellm::KernelBackend::Simd);
    });
    double ms_q8_simd_mt = ms_q8_simd_1t;
    if (num_threads > 1) {
        ms_q8_simd_mt = measure_avg_ms(kWarmup, kIters, [&]() {
            edgellm::gemv_q4_0_q8_0_mt(w_q4_0, x_q8_0, y_q8_simd, kRows, kCols, num_threads, edgellm::KernelBackend::Simd);
        });
    }
    const double ms_q4k_sc = measure_avg_ms(kWarmup, kIters, [&]() {
        edgellm::gemv_q4_k_f32(w_q4_k, x_f32, y_q4k_scalar, kRows, kCols, edgellm::KernelBackend::Scalar);
    });
    const double ms_q4k_simd = measure_avg_ms(kWarmup, kIters, [&]() {
        edgellm::gemv_q4_k_f32(w_q4_k, x_f32, y_q4k_simd, kRows, kCols, edgellm::KernelBackend::Simd);
    });

    std::cout << "[EdgeLLM-Pro Microkernel Bench] f32_simd=" << edgellm::active_simd_backend_name()
              << " | q4q8_simd=" << edgellm::active_q4q8_backend_name()
              << " | threads=" << num_threads
              << " | Arena=" << arena.capacity() / (1024 * 1024) << " MiB (64B aligned)\n";

    print_row("1. Q4_0xF32 Scalar", kRows, kCols, ms_f32_sc, 1.00, bytes_q4_0_f32, "baseline");
    print_row("2. Q4_0xF32 SIMD", kRows, kCols, ms_f32_simd, ms_f32_sc / ms_f32_simd, bytes_q4_0_f32,
              err_f32.max_rel < 1e-4 ? "parity PASS (<1e-4)" : "parity FAIL");
    print_row("3. Q4_0xQ8_0 Scalar", kRows, kCols, ms_q8_sc, ms_f32_sc / ms_q8_sc, bytes_q4_0_q8, "int-dot ref");
    const std::string q8_label = std::string("4. Q4_0xQ8_0 ") + edgellm::active_q4q8_backend_name();
    print_row(q8_label.c_str(), kRows, kCols, ms_q8_simd_1t, ms_f32_sc / ms_q8_simd_1t, bytes_q4_0_q8,
              err_q8_parity.max_rel < 1e-4 ? "parity PASS (<1e-4)" : "parity FAIL");
    if (num_threads > 1) {
        const std::string mt_label = "4b. Q4_0xQ8_0 MT(" + std::to_string(num_threads) + "T)";
        print_row(mt_label.c_str(), kRows, kCols, ms_q8_simd_mt, ms_f32_sc / ms_q8_simd_mt, bytes_q4_0_q8, "row-sliced");
    }
    print_row("5. Q4_KxF32 SIMD", kRows, kCols, ms_q4k_simd, ms_q4k_sc / ms_q4k_simd, bytes_q4_k_f32,
              err_q4k.max_rel < 1e-4 ? "parity PASS (<1e-4)" : "parity FAIL");

    std::cout << std::scientific << std::setprecision(2)
              << "[Parity] Q4_0xF32 max_rel=" << err_f32.max_rel
              << " | Q4_0xQ8_0 max_rel=" << err_q8_parity.max_rel
              << " | Q4_KxF32 max_rel=" << err_q4k.max_rel << "\n";
    std::cout << std::fixed << std::setprecision(5)
              << "[Q8 Quant Err vs F32] RMSE=" << err_q8_vs_f32.rmse
              << " | max_abs=" << err_q8_vs_f32.max_abs
              << " | cosine=" << std::setprecision(6) << err_q8_vs_f32.cosine << "\n";
    std::cout << "[Arena] 热路径零堆分配完成 | peak_used="
              << std::fixed << std::setprecision(2)
              << static_cast<double>(arena.peak_used()) / (1024.0 * 1024.0) << " MiB\n";

    const bool ok = (err_f32.max_rel < 1e-4) &&
                    (err_q8_parity.max_rel < 1e-4) &&
                    (err_q4k.max_rel < 1e-4);
    return ok ? 0 : 1;
}
```

> **提示**：在 Step 5 的 `CMakeLists.txt` 中会同时生成独立二进制 `build/bench_microkernel`（支持 `./build/bench_microkernel --threads 4`）与集成进 `edgellm_cli --mode kernel-bench` 的入口。现在进入 **[Step 3：现代 C++17 `libllama` RAII 引擎、Qwen4 懒加载与混合状态缓存 →](/edge-ai/project/step3-libllama-engine-and-state)**。
