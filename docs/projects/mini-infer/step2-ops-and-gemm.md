---
title: Step 2 · 基础算子库与四代进化 SGEMM/INT8 核
---

# Step 2：核心算子库与四代进化 SGEMM + INT8 定点量化矩阵乘

在 ResNet-18 的全部浮点计算量（约 1.81 GFLOPs）中，超过 **98%** 消耗在卷积与全连接层对应的矩阵乘法（GEMM）上。这一步，我们实现 `MiniInfer` 的两大核心计算模块：

1. **`include/gemm_kernels.hpp` 与 `src/gemm_kernels.cpp`**：
   - 精确高效的 NCHW `im2col_nchw` 展开；
   - **四代进化 SGEMM**：`V0_NAIVE` (`IJK`) -> `V1_IKJ` (`IKJ` 连续行访存) -> `V2_BLOCKED` (`MC=NC=KC=64` Cache 分块) -> `V3_SIMD_OMP`（Cache 分块 + x86 AVX2 FMA / ARM NEON FMA 双平台向量化 + OpenMP 多核并行 + 融合 Bias & ReLU）；
   - **真实端到端 INT8 对称量化矩阵乘**：支持 Per-Channel / Per-Tensor 对称量化、`int8 × int8 -> int32` 整数累加、FP32 反量化输出，以及与 TFLite / gemmlowp 同源的 `M0 * 2^-shift` 64 位定点移位重缩放（无浮点除法直出 `int8`）。
2. **`include/operator.hpp` 与 `src/ops_basic.cpp`**：
   - 统一抽象基类 `Operator`（支持编译期 `prepare()` 预分配工作区，做到推理阶段零堆分配）；
   - 完整实现 `Conv2dOp`（支持 `1x1` 零 Im2Col 快路径与融合 ReLU）、`MaxPool2dOp`、`AdaptiveAvgPool2dOp`、`AddOp`（残差跳连 + 融合 ReLU）、`LinearOp`、`ReLUOp` 与数值稳定 `SoftmaxOp`；
   - 同步声明 Step 4 所需的 `mini_infer::transformer` 大模型解码算子接口，确保全工程头文件单一真相源。

---

## 2.1 `include/gemm_kernels.hpp`（完整源码）

将以下完整源码保存至 `mini-infer/include/gemm_kernels.hpp`：

```cpp
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace mini_infer {

enum class GemmImpl {
    V0_NAIVE = 0,     // 经典 IJK 三重循环（基线对照）
    V1_IKJ = 1,       // IKJ 连续访存优化
    V2_BLOCKED = 2,   // L1/L2 Cache Tiling 分块 (MC=64, NC=64, KC=64)
    V3_SIMD_OMP = 3   // Cache Tiling + AVX2/NEON FMA + OpenMP + 融合 Bias/ReLU
};

const char* gemm_impl_name(GemmImpl impl);

// NCHW 特征图 Im2Col 展开：
// 输入 data_im: [channels, height, width]
// 输出 data_col: [channels * kernel_h * kernel_w, out_h * out_w] (Row-Major)
void im2col_nchw(const float* data_im,
                 int channels,
                 int height,
                 int width,
                 int kernel_h,
                 int kernel_w,
                 int pad_h,
                 int pad_w,
                 int stride_h,
                 int stride_w,
                 int out_h,
                 int out_w,
                 float* data_col);

// 四代进化 SGEMM：计算 C[M, N] = A[M, K] * B[K, N] (均为 Row-Major)
void sgemm_v0_naive(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_v1_ikj(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_v2_blocked(int M, int N, int K, const float* A, const float* B, float* C);
void sgemm_v3_simd_omp(int M,
                       int N,
                       int K,
                       const float* A,
                       const float* B,
                       float* C,
                       const float* bias = nullptr,
                       bool fuse_relu = false);

// 统一调度入口（为 V0/V1/V2 补齐可选 Bias 与 ReLU，V3 内部直接融合完成）
void sgemm_dispatch(GemmImpl impl,
                    int M,
                    int N,
                    int K,
                    const float* A,
                    const float* B,
                    float* C,
                    const float* bias = nullptr,
                    bool fuse_relu = false);

// =========================================================================
// INT8 对称量化与定点算术重缩放 (M0 * 2^-shift)
// =========================================================================

struct QuantizedMatrix {
    std::vector<int8_t> data;   // Row-Major [rows, cols]
    std::vector<float> scales;  // per_channel=true 时大小为 rows；否则为 1
    int rows = 0;
    int cols = 0;
    bool per_channel = true;
};

struct FixedPointMultiplier {
    int32_t m0 = 0;       // Q31 定点尾数，范围 [2^30, 2^31 - 1]
    int total_shift = 0;  // 右移位数 (31 - exp)
};

// 将浮点缩放系数 real_multiplier 分解为 M0 * 2^(-total_shift)
FixedPointMultiplier compute_fixed_point_multiplier(double real_multiplier);

// 使用纯整数乘法 + 舍入右移执行 acc * real_multiplier
int32_t apply_fixed_point_multiplier(int32_t acc, const FixedPointMultiplier& fm);

// Per-Channel (按行) 对称量化至 [-127, 127]
QuantizedMatrix quantize_per_channel_sym(const float* src, int rows, int cols);

// Per-Tensor (全局单尺度) 对称量化至 [-127, 127]
QuantizedMatrix quantize_per_tensor_sym(const float* src, int rows, int cols);

// INT8 矩阵乘 (int8 x int8 -> int32 累加 -> 反量化至 FP32 输出)
void gemm_int8_symmetric(int M,
                         int N,
                         int K,
                         const QuantizedMatrix& qA,
                         const QuantizedMatrix& qB,
                         float* C_fp32,
                         const float* bias = nullptr,
                         bool fuse_relu = false);

// 纯整数链路 INT8 矩阵乘 (int8 x int8 -> int32 -> 定点移位 M0*2^-shift -> int8 输出)
void gemm_int8_symmetric_requant(int M,
                                 int N,
                                 int K,
                                 const QuantizedMatrix& qA,
                                 const QuantizedMatrix& qB,
                                 float out_scale,
                                 int8_t* C_int8);

}  // namespace mini_infer
```

---

## 2.2 `src/gemm_kernels.cpp`（完整源码）

注意 `sgemm_v3_simd_omp` 中的关键工程细节：
- 外层沿 `i0` 行分块执行 `#pragma omp parallel for schedule(static)`，不同线程写入完全不重叠的输出行，天然消除线程竞争与伪共享（False Sharing）；
- 每个 `i0` 块先用 `bias[i]`（或 `0.0f`）初始化，随后按 `k0 -> j0` 循环分块累加，**趁 `C[i0..i_end]` 仍热在 L1/L2 Cache 中时直接就地完成 ReLU**，省去一次完整的全矩阵内存回写；
- x86 平台使用 `_mm256_fmadd_ps`（2x8 路展开，单次迭代 16 个 `float`），ARM64/NEON 平台使用 `vfmaq_f32`（2x4 路展开），其他架构自动平滑退化为标量循环，且对任意非对齐尾部长度（如 `N = 49`、`N = 1000`）均保证 100% 边界安全。

将以下完整源码保存至 `mini-infer/src/gemm_kernels.cpp`：

```cpp
#include "gemm_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define MINI_INFER_USE_AVX2 1
#include <immintrin.h>
#elif defined(__ARM_NEON) || defined(__aarch64__)
#define MINI_INFER_USE_NEON 1
#include <arm_neon.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mini_infer {

const char* gemm_impl_name(GemmImpl impl) {
    switch (impl) {
        case GemmImpl::V0_NAIVE:    return "V0_NAIVE (IJK)";
        case GemmImpl::V1_IKJ:      return "V1_IKJ (Contiguous)";
        case GemmImpl::V2_BLOCKED:  return "V2_BLOCKED (Tiling 64x64x64)";
        case GemmImpl::V3_SIMD_OMP: return "V3_SIMD_OMP (Tiling+SIMD+OMP)";
        default:                    return "UNKNOWN";
    }
}

void im2col_nchw(const float* data_im,
                 int channels,
                 int height,
                 int width,
                 int kernel_h,
                 int kernel_w,
                 int pad_h,
                 int pad_w,
                 int stride_h,
                 int stride_w,
                 int out_h,
                 int out_w,
                 float* data_col) {
    const int col_w = out_h * out_w;
    const int channel_size = height * width;

    for (int c = 0; c < channels; ++c) {
        const float* im_channel = data_im + static_cast<size_t>(c) * channel_size;
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                const int col_row = (c * kernel_h + kh) * kernel_w + kw;
                float* col_ptr = data_col + static_cast<size_t>(col_row) * col_w;

                int in_row = -pad_h + kh;
                for (int oh = 0; oh < out_h; ++oh, in_row += stride_h) {
                    if (static_cast<unsigned>(in_row) >= static_cast<unsigned>(height)) {
                        std::memset(col_ptr, 0, static_cast<size_t>(out_w) * sizeof(float));
                        col_ptr += out_w;
                    } else {
                        const float* im_row_ptr = im_channel + static_cast<size_t>(in_row) * width;
                        int in_col = -pad_w + kw;
                        if (stride_w == 1) {
                            // stride_w == 1 时可分段拷贝，避免内层分支判断
                            int ow = 0;
                            for (; ow < out_w && in_col < 0; ++ow, ++in_col) {
                                col_ptr[ow] = 0.0f;
                            }
                            int valid_end = std::min(out_w, ow + (width - in_col));
                            if (valid_end > ow) {
                                std::memcpy(col_ptr + ow, im_row_ptr + in_col,
                                            static_cast<size_t>(valid_end - ow) * sizeof(float));
                                ow = valid_end;
                            }
                            for (; ow < out_w; ++ow) {
                                col_ptr[ow] = 0.0f;
                            }
                            col_ptr += out_w;
                        } else {
                            for (int ow = 0; ow < out_w; ++ow, in_col += stride_w) {
                                if (static_cast<unsigned>(in_col) < static_cast<unsigned>(width)) {
                                    *col_ptr++ = im_row_ptr[in_col];
                                } else {
                                    *col_ptr++ = 0.0f;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// Generation 0: 经典 IJK 朴素矩阵乘 (B 矩阵跨行跳跃访问，Cache Miss 极高)
// -------------------------------------------------------------------------
void sgemm_v0_naive(int M, int N, int K, const float* A, const float* B, float* C) {
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<size_t>(i) * K;
        float* c_row = C + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += a_row[k] * B[static_cast<size_t>(k) * N + j];
            }
            c_row[j] = sum;
        }
    }
}

// -------------------------------------------------------------------------
// Generation 1: IKJ 重排循环 (B 与 C 均为顺序连续访存，硬件预取器全速工作)
// -------------------------------------------------------------------------
void sgemm_v1_ikj(int M, int N, int K, const float* A, const float* B, float* C) {
    std::memset(C, 0, static_cast<size_t>(M) * N * sizeof(float));
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<size_t>(i) * K;
        float* c_row = C + static_cast<size_t>(i) * N;
        for (int k = 0; k < K; ++k) {
            const float a_ik = a_row[k];
            const float* b_row = B + static_cast<size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

// -------------------------------------------------------------------------
// Generation 2: L1/L2 Cache Tiling 分块 (MC=64, NC=64, KC=64)
// -------------------------------------------------------------------------
void sgemm_v2_blocked(int M, int N, int K, const float* A, const float* B, float* C) {
    constexpr int MC = 64;
    constexpr int NC = 64;
    constexpr int KC = 64;

    std::memset(C, 0, static_cast<size_t>(M) * N * sizeof(float));

    for (int i0 = 0; i0 < M; i0 += MC) {
        const int i_end = std::min(i0 + MC, M);
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int k_end = std::min(k0 + KC, K);
            for (int j0 = 0; j0 < N; j0 += NC) {
                const int j_end = std::min(j0 + NC, N);
                for (int i = i0; i < i_end; ++i) {
                    const float* a_row = A + static_cast<size_t>(i) * K;
                    float* c_row = C + static_cast<size_t>(i) * N;
                    for (int k = k0; k < k_end; ++k) {
                        const float a_ik = a_row[k];
                        const float* b_row = B + static_cast<size_t>(k) * N;
                        for (int j = j0; j < j_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}

// -------------------------------------------------------------------------
// Generation 3: Cache Tiling + AVX2/NEON FMA + OpenMP + 融合 Bias & ReLU
// -------------------------------------------------------------------------
void sgemm_v3_simd_omp(int M,
                       int N,
                       int K,
                       const float* A,
                       const float* B,
                       float* C,
                       const float* bias,
                       bool fuse_relu) {
    constexpr int MC = 64;
    constexpr int NC = 64;
    constexpr int KC = 64;

    const int num_row_tiles = (M + MC - 1) / MC;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int tile_i = 0; tile_i < num_row_tiles; ++tile_i) {
        const int i0 = tile_i * MC;
        const int i_end = std::min(i0 + MC, M);

        // 1. 直接用 bias (或 0.0f) 初始化当前行块，避免额外遍历
        for (int i = i0; i < i_end; ++i) {
            float* c_row = C + static_cast<size_t>(i) * N;
            if (bias != nullptr) {
                const float b_val = bias[i];
                int j = 0;
#if defined(MINI_INFER_USE_AVX2)
                const __m256 vb = _mm256_set1_ps(b_val);
                for (; j + 8 <= N; j += 8) {
                    _mm256_storeu_ps(c_row + j, vb);
                }
#elif defined(MINI_INFER_USE_NEON)
                const float32x4_t vb = vdupq_n_f32(b_val);
                for (; j + 4 <= N; j += 4) {
                    vst1q_f32(c_row + j, vb);
                }
#endif
                for (; j < N; ++j) {
                    c_row[j] = b_val;
                }
            } else {
                std::memset(c_row, 0, static_cast<size_t>(N) * sizeof(float));
            }
        }

        // 2. K-N 分块 SIMD FMA 乘加累加
        for (int k0 = 0; k0 < K; k0 += KC) {
            const int k_end = std::min(k0 + KC, K);
            for (int j0 = 0; j0 < N; j0 += NC) {
                const int j_end = std::min(j0 + NC, N);
                const int len = j_end - j0;

                for (int i = i0; i < i_end; ++i) {
                    const float* a_row = A + static_cast<size_t>(i) * K;
                    float* c_ptr = C + static_cast<size_t>(i) * N + j0;

                    for (int k = k0; k < k_end; ++k) {
                        const float a_ik = a_row[k];
                        const float* b_ptr = B + static_cast<size_t>(k) * N + j0;
                        int j = 0;

#if defined(MINI_INFER_USE_AVX2)
                        const __m256 va = _mm256_set1_ps(a_ik);
                        for (; j + 16 <= len; j += 16) {
                            __m256 vc0 = _mm256_loadu_ps(c_ptr + j);
                            __m256 vc1 = _mm256_loadu_ps(c_ptr + j + 8);
                            __m256 vb0 = _mm256_loadu_ps(b_ptr + j);
                            __m256 vb1 = _mm256_loadu_ps(b_ptr + j + 8);
                            vc0 = _mm256_fmadd_ps(va, vb0, vc0);
                            vc1 = _mm256_fmadd_ps(va, vb1, vc1);
                            _mm256_storeu_ps(c_ptr + j, vc0);
                            _mm256_storeu_ps(c_ptr + j + 8, vc1);
                        }
                        for (; j + 8 <= len; j += 8) {
                            __m256 vc = _mm256_loadu_ps(c_ptr + j);
                            __m256 vb = _mm256_loadu_ps(b_ptr + j);
                            vc = _mm256_fmadd_ps(va, vb, vc);
                            _mm256_storeu_ps(c_ptr + j, vc);
                        }
#elif defined(MINI_INFER_USE_NEON)
                        const float32x4_t va = vdupq_n_f32(a_ik);
                        for (; j + 8 <= len; j += 8) {
                            float32x4_t vc0 = vld1q_f32(c_ptr + j);
                            float32x4_t vc1 = vld1q_f32(c_ptr + j + 4);
                            float32x4_t vb0 = vld1q_f32(b_ptr + j);
                            float32x4_t vb1 = vld1q_f32(b_ptr + j + 4);
                            vc0 = vfmaq_f32(vc0, va, vb0);
                            vc1 = vfmaq_f32(vc1, va, vb1);
                            vst1q_f32(c_ptr + j, vc0);
                            vst1q_f32(c_ptr + j + 4, vc1);
                        }
                        for (; j + 4 <= len; j += 4) {
                            float32x4_t vc = vld1q_f32(c_ptr + j);
                            float32x4_t vb = vld1q_f32(b_ptr + j);
                            vc = vfmaq_f32(vc, va, vb);
                            vst1q_f32(c_ptr + j, vc);
                        }
#endif
                        for (; j < len; ++j) {
                            c_ptr[j] += a_ik * b_ptr[j];
                        }
                    }
                }
            }
        }

        // 3. 趁当前行块热在缓存中就地融合 ReLU
        if (fuse_relu) {
            for (int i = i0; i < i_end; ++i) {
                float* c_row = C + static_cast<size_t>(i) * N;
                int j = 0;
#if defined(MINI_INFER_USE_AVX2)
                const __m256 vzero = _mm256_setzero_ps();
                for (; j + 8 <= N; j += 8) {
                    __m256 vc = _mm256_loadu_ps(c_row + j);
                    _mm256_storeu_ps(c_row + j, _mm256_max_ps(vc, vzero));
                }
#elif defined(MINI_INFER_USE_NEON)
                const float32x4_t vzero = vdupq_n_f32(0.0f);
                for (; j + 4 <= N; j += 4) {
                    float32x4_t vc = vld1q_f32(c_row + j);
                    vst1q_f32(c_row + j, vmaxq_f32(vc, vzero));
                }
#endif
                for (; j < N; ++j) {
                    c_row[j] = c_row[j] > 0.0f ? c_row[j] : 0.0f;
                }
            }
        }
    }
}

void sgemm_dispatch(GemmImpl impl,
                    int M,
                    int N,
                    int K,
                    const float* A,
                    const float* B,
                    float* C,
                    const float* bias,
                    bool fuse_relu) {
    if (impl == GemmImpl::V3_SIMD_OMP) {
        sgemm_v3_simd_omp(M, N, K, A, B, C, bias, fuse_relu);
        return;
    }

    switch (impl) {
        case GemmImpl::V0_NAIVE:   sgemm_v0_naive(M, N, K, A, B, C); break;
        case GemmImpl::V1_IKJ:     sgemm_v1_ikj(M, N, K, A, B, C); break;
        case GemmImpl::V2_BLOCKED: sgemm_v2_blocked(M, N, K, A, B, C); break;
        default:                   sgemm_v3_simd_omp(M, N, K, A, B, C, bias, fuse_relu); return;
    }

    if (bias != nullptr || fuse_relu) {
        for (int i = 0; i < M; ++i) {
            float* c_row = C + static_cast<size_t>(i) * N;
            const float b_val = bias ? bias[i] : 0.0f;
            for (int j = 0; j < N; ++j) {
                float v = c_row[j] + b_val;
                c_row[j] = (fuse_relu && v < 0.0f) ? 0.0f : v;
            }
        }
    }
}

// =========================================================================
// INT8 对称量化与定点算术重缩放实现
// =========================================================================

FixedPointMultiplier compute_fixed_point_multiplier(double real_multiplier) {
    FixedPointMultiplier fm;
    if (real_multiplier <= 0.0) {
        fm.m0 = 0;
        fm.total_shift = 0;
        return fm;
    }
    int exp = 0;
    const double frac = std::frexp(real_multiplier, &exp);  // frac in [0.5, 1.0)
    int64_t q = static_cast<int64_t>(std::llround(frac * static_cast<double>(1LL << 31)));
    if (q == (1LL << 31)) {
        q >>= 1;
        exp += 1;
    }
    fm.m0 = static_cast<int32_t>(q);
    fm.total_shift = 31 - exp;
    return fm;
}

int32_t apply_fixed_point_multiplier(int32_t acc, const FixedPointMultiplier& fm) {
    if (fm.m0 == 0 || fm.total_shift >= 62) {
        return 0;
    }
    const int64_t prod = static_cast<int64_t>(acc) * static_cast<int64_t>(fm.m0);
    if (fm.total_shift > 0) {
        const int64_t round_offset = 1LL << (fm.total_shift - 1);
        if (prod >= 0) {
            return static_cast<int32_t>((prod + round_offset) >> fm.total_shift);
        }
        return -static_cast<int32_t>(((-prod) + round_offset) >> fm.total_shift);
    }
    if (fm.total_shift < 0) {
        return static_cast<int32_t>(prod << (-fm.total_shift));
    }
    return static_cast<int32_t>(prod);
}

QuantizedMatrix quantize_per_channel_sym(const float* src, int rows, int cols) {
    QuantizedMatrix qm;
    qm.rows = rows;
    qm.cols = cols;
    qm.per_channel = true;
    qm.data.resize(static_cast<size_t>(rows) * cols);
    qm.scales.resize(static_cast<size_t>(rows));

    for (int r = 0; r < rows; ++r) {
        const float* row_ptr = src + static_cast<size_t>(r) * cols;
        float max_abs = 0.0f;
        for (int c = 0; c < cols; ++c) {
            max_abs = std::max(max_abs, std::fabs(row_ptr[c]));
        }
        const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        qm.scales[r] = scale;

        int8_t* dst_row = qm.data.data() + static_cast<size_t>(r) * cols;
        for (int c = 0; c < cols; ++c) {
            int q = static_cast<int>(std::lrintf(row_ptr[c] * inv_scale));
            q = std::max(-127, std::min(127, q));
            dst_row[c] = static_cast<int8_t>(q);
        }
    }
    return qm;
}

QuantizedMatrix quantize_per_tensor_sym(const float* src, int rows, int cols) {
    QuantizedMatrix qm;
    qm.rows = rows;
    qm.cols = cols;
    qm.per_channel = false;
    const size_t total = static_cast<size_t>(rows) * cols;
    qm.data.resize(total);

    float max_abs = 0.0f;
    for (size_t i = 0; i < total; ++i) {
        max_abs = std::max(max_abs, std::fabs(src[i]));
    }
    const float scale = (max_abs > 1e-8f) ? (max_abs / 127.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    qm.scales = {scale};

    for (size_t i = 0; i < total; ++i) {
        int q = static_cast<int>(std::lrintf(src[i] * inv_scale));
        q = std::max(-127, std::min(127, q));
        qm.data[i] = static_cast<int8_t>(q);
    }
    return qm;
}

void gemm_int8_symmetric(int M,
                         int N,
                         int K,
                         const QuantizedMatrix& qA,
                         const QuantizedMatrix& qB,
                         float* C_fp32,
                         const float* bias,
                         bool fuse_relu) {
    if (qA.rows != M || qA.cols != K || qB.rows != K || qB.cols != N) {
        throw std::invalid_argument("gemm_int8_symmetric shape mismatch");
    }
    if (qB.per_channel) {
        throw std::invalid_argument("gemm_int8_symmetric expects qB to be per-tensor quantized");
    }
    const float scale_b = qB.scales[0];

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        std::vector<int32_t> acc_row(static_cast<size_t>(N), 0);
        const int8_t* a_row = qA.data.data() + static_cast<size_t>(i) * K;

        for (int k = 0; k < K; ++k) {
            const int32_t a_ik = static_cast<int32_t>(a_row[k]);
            const int8_t* b_row = qB.data.data() + static_cast<size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                acc_row[j] += a_ik * static_cast<int32_t>(b_row[j]);
            }
        }

        const float combined_scale = (qA.per_channel ? qA.scales[i] : qA.scales[0]) * scale_b;
        const float b_val = bias ? bias[i] : 0.0f;
        float* c_row = C_fp32 + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            float val = static_cast<float>(acc_row[j]) * combined_scale + b_val;
            c_row[j] = (fuse_relu && val < 0.0f) ? 0.0f : val;
        }
    }
}

void gemm_int8_symmetric_requant(int M,
                                 int N,
                                 int K,
                                 const QuantizedMatrix& qA,
                                 const QuantizedMatrix& qB,
                                 float out_scale,
                                 int8_t* C_int8) {
    if (qA.rows != M || qA.cols != K || qB.rows != K || qB.cols != N) {
        throw std::invalid_argument("gemm_int8_symmetric_requant shape mismatch");
    }
    if (qB.per_channel || out_scale <= 0.0f) {
        throw std::invalid_argument("Invalid quantization parameters for requantized GEMM");
    }

    const double scale_b = static_cast<double>(qB.scales[0]);
    const double inv_out_scale = 1.0 / static_cast<double>(out_scale);

    // 预计算每行的纯整数定点乘子 (M0, shift)
    std::vector<FixedPointMultiplier> row_fm(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) {
        const double scale_a = static_cast<double>(qA.per_channel ? qA.scales[i] : qA.scales[0]);
        row_fm[i] = compute_fixed_point_multiplier(scale_a * scale_b * inv_out_scale);
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < M; ++i) {
        std::vector<int32_t> acc_row(static_cast<size_t>(N), 0);
        const int8_t* a_row = qA.data.data() + static_cast<size_t>(i) * K;
        for (int k = 0; k < K; ++k) {
            const int32_t a_ik = static_cast<int32_t>(a_row[k]);
            const int8_t* b_row = qB.data.data() + static_cast<size_t>(k) * N;
            for (int j = 0; j < N; ++j) {
                acc_row[j] += a_ik * static_cast<int32_t>(b_row[j]);
            }
        }

        const FixedPointMultiplier& fm = row_fm[i];
        int8_t* dst_row = C_int8 + static_cast<size_t>(i) * N;
        for (int j = 0; j < N; ++j) {
            int32_t rq = apply_fixed_point_multiplier(acc_row[j], fm);
            rq = std::max(-127, std::min(127, rq));
            dst_row[j] = static_cast<int8_t>(rq);
        }
    }
}

}  // namespace mini_infer
```

---

## 2.3 `include/operator.hpp`（完整源码）

`operator.hpp` 统一定义了基础 CNN 算子体系以及 Step 4 中将在 `src/ops_transformer.cpp` 实现的大模型 Transformer Decoder 算子接口。

将以下完整源码保存至 `mini-infer/include/operator.hpp`：

```cpp
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "gemm_kernels.hpp"
#include "tensor.hpp"

namespace mini_infer {

class Operator {
public:
    virtual ~Operator() = default;
    virtual std::string type_name() const = 0;

    // 图编译阶段调用一次：允许算子按确定输入形状预分配 scratch 工作区（推理期 0 malloc）
    virtual void prepare(const std::vector<std::vector<int>>& /*input_shapes*/) {}

    // 前向计算：输出张量由外部（Arena）预先分配，算子不得重新分配 output
    virtual void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const = 0;
};

// 2D 卷积算子（已离线折叠 BN，支持 1x1 零 Im2Col 快路径、可选 Bias 与融合 ReLU）
class Conv2dOp : public Operator {
public:
    Conv2dOp(Tensor weight,
             Tensor bias,
             int stride,
             int padding,
             bool fuse_relu = false,
             GemmImpl gemm_impl = GemmImpl::V3_SIMD_OMP);

    std::string type_name() const override { return fuse_relu_ ? "Conv2d+ReLU" : "Conv2d"; }
    void prepare(const std::vector<std::vector<int>>& input_shapes) override;
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;

private:
    Tensor weight_;   // [out_c, in_c, kH, kW]
    Tensor bias_;     // [out_c] 或空张量
    int out_c_ = 0;
    int in_c_ = 0;
    int kh_ = 0;
    int kw_ = 0;
    int stride_h_ = 1;
    int stride_w_ = 1;
    int pad_h_ = 0;
    int pad_w_ = 0;
    bool fuse_relu_ = false;
    GemmImpl gemm_impl_ = GemmImpl::V3_SIMD_OMP;
    mutable AlignedBuffer col_workspace_;
};

// 2D 最大池化（严格对齐 PyTorch -inf 边界填充）
class MaxPool2dOp : public Operator {
public:
    MaxPool2dOp(int kernel_size, int stride, int padding);
    std::string type_name() const override { return "MaxPool2d"; }
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;

private:
    int kernel_size_ = 3;
    int stride_ = 2;
    int padding_ = 1;
};

// 自适应平均池化（支持 1x1 全局平均池化直出 [N, C] 或 [N, C, 1, 1]）
class AdaptiveAvgPool2dOp : public Operator {
public:
    explicit AdaptiveAvgPool2dOp(int out_h = 1, int out_w = 1);
    std::string type_name() const override { return "AdaptiveAvgPool2d"; }
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;

private:
    int out_h_ = 1;
    int out_w_ = 1;
};

// 逐元素相加（用于 ResNet 残差跳连，支持融合 ReLU）
class AddOp : public Operator {
public:
    explicit AddOp(bool fuse_relu = false);
    std::string type_name() const override { return fuse_relu_ ? "Add+ReLU" : "Add"; }
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;

private:
    bool fuse_relu_ = false;
};

// 全连接层：Y = X * W^T + b，权重布局与 PyTorch nn.Linear 一致 [out_features, in_features]
class LinearOp : public Operator {
public:
    LinearOp(Tensor weight, Tensor bias, bool fuse_relu = false);
    std::string type_name() const override { return fuse_relu_ ? "Linear+ReLU" : "Linear"; }
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;

private:
    Tensor weight_;  // [out_features, in_features]
    Tensor bias_;    // [out_features] 或空张量
    int out_features_ = 0;
    int in_features_ = 0;
    bool fuse_relu_ = false;
};

class ReLUOp : public Operator {
public:
    std::string type_name() const override { return "ReLU"; }
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;
};

class SoftmaxOp : public Operator {
public:
    std::string type_name() const override { return "Softmax"; }
    void forward(const std::vector<const Tensor*>& inputs, Tensor& output) const override;
};

// 数值稳定 1D Softmax 辅助函数
std::vector<float> softmax_1d(const float* logits, size_t n);

// =========================================================================
// Transformer / 端侧 SLM (Llama / Qwen 风格) 解码算子接口 (实现位于 src/ops_transformer.cpp)
// =========================================================================
namespace transformer {

// RMSNorm: out[i] = x[i] / sqrt(mean(x^2) + eps) * weight[i]
void rmsnorm(const float* x, const float* weight, float* out, int dim, float eps = 1e-6f);

// RoPE 旋转位置编码 (HuggingFace / Llama 半对分布局: (x[i], x[i + head_dim/2]))
void apply_rope(float* vec, int num_heads, int head_dim, int pos, float theta = 10000.0f);

// 预分配连续内存 KV-Cache: 形状 [max_seq_len, num_kv_heads, head_dim]
struct KVCache {
    int max_seq_len = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    int cur_len = 0;
    Tensor k_cache;
    Tensor v_cache;

    KVCache(int max_seq, int kv_heads, int h_dim);

    void append(const float* k_new, const float* v_new);
    const float* k_at(int pos, int kv_head) const;
    const float* v_at(int pos, int kv_head) const;
    void reset() { cur_len = 0; }
};

// 单步 Causal Grouped-Query Attention (应用 RoPE + 追加 KV-Cache + 缩放点积注意力)
void gqa_attention_decode_step(float* q,
                               float* k_new,
                               const float* v_new,
                               int num_q_heads,
                               int num_kv_heads,
                               int head_dim,
                               int pos,
                               KVCache& cache,
                               float* out,
                               float rope_theta = 10000.0f);

// SwiGLU 前馈网络: out = W_down * (SiLU(W_gate * x) ⊙ (W_up * x))
void swiglu_ffn(const float* x,
                const Tensor& w_gate,
                const Tensor& w_up,
                const Tensor& w_down,
                float* out);

struct TransformerBlockWeights {
    int hidden_dim = 0;
    int inter_dim = 0;
    int num_q_heads = 0;
    int num_kv_heads = 0;
    int head_dim = 0;
    float rms_eps = 1e-6f;
    float rope_theta = 10000.0f;

    Tensor rms_att_w;  // [hidden_dim]
    Tensor wq;         // [num_q_heads * head_dim, hidden_dim]
    Tensor wk;         // [num_kv_heads * head_dim, hidden_dim]
    Tensor wv;         // [num_kv_heads * head_dim, hidden_dim]
    Tensor wo;         // [hidden_dim, num_q_heads * head_dim]
    Tensor rms_ffn_w;  // [hidden_dim]
    Tensor w_gate;     // [inter_dim, hidden_dim]
    Tensor w_up;       // [inter_dim, hidden_dim]
    Tensor w_down;     // [hidden_dim, inter_dim]
};

// 完整单层 Pre-Norm Llama/Qwen Decoder Block 单步增量前向
void transformer_decoder_layer_forward(const float* x,
                                       int pos,
                                       const TransformerBlockWeights& weights,
                                       KVCache& cache,
                                       float* out);

}  // namespace transformer
}  // namespace mini_infer
```

---

## 2.4 `src/ops_basic.cpp`（完整源码）

将以下完整源码保存至 `mini-infer/src/ops_basic.cpp`：

```cpp
#include "operator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mini_infer {

// -------------------------------------------------------------------------
// Conv2dOp
// -------------------------------------------------------------------------
Conv2dOp::Conv2dOp(Tensor weight,
                   Tensor bias,
                   int stride,
                   int padding,
                   bool fuse_relu,
                   GemmImpl gemm_impl)
    : weight_(std::move(weight)),
      bias_(std::move(bias)),
      stride_h_(stride),
      stride_w_(stride),
      pad_h_(padding),
      pad_w_(padding),
      fuse_relu_(fuse_relu),
      gemm_impl_(gemm_impl) {
    if (weight_.ndim() != 4) {
        throw std::invalid_argument("Conv2dOp weight must be 4D [out_c, in_c, kH, kW]");
    }
    out_c_ = weight_.dim(0);
    in_c_ = weight_.dim(1);
    kh_ = weight_.dim(2);
    kw_ = weight_.dim(3);
    if (!bias_.empty() && (bias_.ndim() != 1 || bias_.dim(0) != out_c_)) {
        throw std::invalid_argument("Conv2dOp bias shape must be [out_c]");
    }
}

void Conv2dOp::prepare(const std::vector<std::vector<int>>& input_shapes) {
    if (input_shapes.empty() || input_shapes[0].size() != 4) return;
    const auto& in_shape = input_shapes[0];
    const int H = in_shape[2];
    const int W = in_shape[3];
    const int out_h = (H + 2 * pad_h_ - kh_) / stride_h_ + 1;
    const int out_w = (W + 2 * pad_w_ - kw_) / stride_w_ + 1;

    const bool skip_im2col =
        (kh_ == 1 && kw_ == 1 && stride_h_ == 1 && stride_w_ == 1 && pad_h_ == 0 && pad_w_ == 0);
    if (!skip_im2col) {
        const size_t col_elems =
            static_cast<size_t>(in_c_) * kh_ * kw_ * out_h * out_w;
        col_workspace_.resize(col_elems * sizeof(float));
    }
}

void Conv2dOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 1 || inputs[0] == nullptr) {
        throw std::invalid_argument("Conv2dOp expects exactly 1 input tensor");
    }
    const Tensor& x = *inputs[0];
    if (x.ndim() != 4 || x.dim(1) != in_c_) {
        throw std::invalid_argument("Conv2dOp input shape mismatch");
    }

    const int N = x.dim(0);
    const int H = x.dim(2);
    const int W = x.dim(3);
    const int out_h = (H + 2 * pad_h_ - kh_) / stride_h_ + 1;
    const int out_w = (W + 2 * pad_w_ - kw_) / stride_w_ + 1;

    if (output.ndim() != 4 || output.dim(0) != N || output.dim(1) != out_c_ ||
        output.dim(2) != out_h || output.dim(3) != out_w) {
        throw std::invalid_argument("Conv2dOp output tensor shape mismatch");
    }

    const int M = out_c_;
    const int K = in_c_ * kh_ * kw_;
    const int N_col = out_h * out_w;
    const float* bias_ptr = bias_.empty() ? nullptr : bias_.data();

    const bool skip_im2col =
        (kh_ == 1 && kw_ == 1 && stride_h_ == 1 && stride_w_ == 1 && pad_h_ == 0 && pad_w_ == 0);

    const size_t in_sample_stride = static_cast<size_t>(in_c_) * H * W;
    const size_t out_sample_stride = static_cast<size_t>(out_c_) * out_h * out_w;

    if (!skip_im2col) {
        const size_t needed_bytes = static_cast<size_t>(K) * N_col * sizeof(float);
        if (col_workspace_.size_bytes() < needed_bytes) {
            col_workspace_.resize(needed_bytes);
        }
    }

    for (int n = 0; n < N; ++n) {
        const float* x_ptr = x.data() + static_cast<size_t>(n) * in_sample_stride;
        float* y_ptr = output.data() + static_cast<size_t>(n) * out_sample_stride;

        const float* b_mat = nullptr;
        if (skip_im2col) {
            // 1x1 s=1 p=0 卷积：特征图内存布局天然等价于 [in_c, H*W]，零 Im2Col 开销
            b_mat = x_ptr;
        } else {
            float* col_buf = col_workspace_.as<float>();
            im2col_nchw(x_ptr, in_c_, H, W, kh_, kw_,
                        pad_h_, pad_w_, stride_h_, stride_w_, out_h, out_w, col_buf);
            b_mat = col_buf;
        }

        sgemm_dispatch(gemm_impl_, M, N_col, K, weight_.data(), b_mat, y_ptr, bias_ptr, fuse_relu_);
    }
}

// -------------------------------------------------------------------------
// MaxPool2dOp
// -------------------------------------------------------------------------
MaxPool2dOp::MaxPool2dOp(int kernel_size, int stride, int padding)
    : kernel_size_(kernel_size), stride_(stride), padding_(padding) {}

void MaxPool2dOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 1 || inputs[0] == nullptr) {
        throw std::invalid_argument("MaxPool2dOp expects 1 input tensor");
    }
    const Tensor& x = *inputs[0];
    const int N = x.dim(0);
    const int C = x.dim(1);
    const int H = x.dim(2);
    const int W = x.dim(3);
    const int out_h = (H + 2 * padding_ - kernel_size_) / stride_ + 1;
    const int out_w = (W + 2 * padding_ - kernel_size_) / stride_ + 1;

    if (output.dim(0) != N || output.dim(1) != C ||
        output.dim(2) != out_h || output.dim(3) != out_w) {
        throw std::invalid_argument("MaxPool2dOp output shape mismatch");
    }

    const int total_nc = N * C;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int nc = 0; nc < total_nc; ++nc) {
        const float* in_ch = x.data() + static_cast<size_t>(nc) * H * W;
        float* out_ch = output.data() + static_cast<size_t>(nc) * out_h * out_w;

        for (int oh = 0; oh < out_h; ++oh) {
            const int h_start = oh * stride_ - padding_;
            const int h_end = std::min(h_start + kernel_size_, H);
            const int h_beg = std::max(h_start, 0);

            for (int ow = 0; ow < out_w; ++ow) {
                const int w_start = ow * stride_ - padding_;
                const int w_end = std::min(w_start + kernel_size_, W);
                const int w_beg = std::max(w_start, 0);

                float max_val = -std::numeric_limits<float>::infinity();
                for (int ih = h_beg; ih < h_end; ++ih) {
                    const float* row = in_ch + static_cast<size_t>(ih) * W;
                    for (int iw = w_beg; iw < w_end; ++iw) {
                        if (row[iw] > max_val) {
                            max_val = row[iw];
                        }
                    }
                }
                out_ch[oh * out_w + ow] = max_val;
            }
        }
    }
}

// -------------------------------------------------------------------------
// AdaptiveAvgPool2dOp
// -------------------------------------------------------------------------
AdaptiveAvgPool2dOp::AdaptiveAvgPool2dOp(int out_h, int out_w) : out_h_(out_h), out_w_(out_w) {}

void AdaptiveAvgPool2dOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 1 || inputs[0] == nullptr) {
        throw std::invalid_argument("AdaptiveAvgPool2dOp expects 1 input tensor");
    }
    const Tensor& x = *inputs[0];
    const int N = x.dim(0);
    const int C = x.dim(1);
    const int H = x.dim(2);
    const int W = x.dim(3);

    const size_t expected_numel = static_cast<size_t>(N) * C * out_h_ * out_w_;
    if (output.numel() != expected_numel) {
        throw std::invalid_argument("AdaptiveAvgPool2dOp output numel mismatch");
    }

    const int total_nc = N * C;
    if (out_h_ == 1 && out_w_ == 1) {
        const float inv_hw = 1.0f / static_cast<float>(H * W);
        for (int nc = 0; nc < total_nc; ++nc) {
            const float* in_ch = x.data() + static_cast<size_t>(nc) * H * W;
            double sum = 0.0;
            for (int i = 0; i < H * W; ++i) {
                sum += static_cast<double>(in_ch[i]);
            }
            output[nc] = static_cast<float>(sum * inv_hw);
        }
        return;
    }

    for (int nc = 0; nc < total_nc; ++nc) {
        const float* in_ch = x.data() + static_cast<size_t>(nc) * H * W;
        float* out_ch = output.data() + static_cast<size_t>(nc) * out_h_ * out_w_;
        for (int oh = 0; oh < out_h_; ++oh) {
            const int h0 = (oh * H) / out_h_;
            const int h1 = ((oh + 1) * H + out_h_ - 1) / out_h_;
            for (int ow = 0; ow < out_w_; ++ow) {
                const int w0 = (ow * W) / out_w_;
                const int w1 = ((ow + 1) * W + out_w_ - 1) / out_w_;
                double sum = 0.0;
                int count = 0;
                for (int ih = h0; ih < h1; ++ih) {
                    for (int iw = w0; iw < w1; ++iw) {
                        sum += static_cast<double>(in_ch[ih * W + iw]);
                        ++count;
                    }
                }
                out_ch[oh * out_w_ + ow] = static_cast<float>(sum / static_cast<double>(count));
            }
        }
    }
}

// -------------------------------------------------------------------------
// AddOp (残差跳连 + 可选融合 ReLU)
// -------------------------------------------------------------------------
AddOp::AddOp(bool fuse_relu) : fuse_relu_(fuse_relu) {}

void AddOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 2 || inputs[0] == nullptr || inputs[1] == nullptr) {
        throw std::invalid_argument("AddOp expects exactly 2 input tensors");
    }
    const Tensor& a = *inputs[0];
    const Tensor& b = *inputs[1];
    if (a.numel() != b.numel() || a.numel() != output.numel()) {
        throw std::invalid_argument("AddOp input/output numel mismatch");
    }

    const size_t n = a.numel();
    const float* pa = a.data();
    const float* pb = b.data();
    float* po = output.data();

    if (fuse_relu_) {
        for (size_t i = 0; i < n; ++i) {
            float v = pa[i] + pb[i];
            po[i] = v > 0.0f ? v : 0.0f;
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            po[i] = pa[i] + pb[i];
        }
    }
}

// -------------------------------------------------------------------------
// LinearOp: Y[N, out_features] = X[N, in_features] * W[out_features, in_features]^T + b
// -------------------------------------------------------------------------
LinearOp::LinearOp(Tensor weight, Tensor bias, bool fuse_relu)
    : weight_(std::move(weight)), bias_(std::move(bias)), fuse_relu_(fuse_relu) {
    if (weight_.ndim() != 2) {
        throw std::invalid_argument("LinearOp weight must be 2D [out_features, in_features]");
    }
    out_features_ = weight_.dim(0);
    in_features_ = weight_.dim(1);
    if (!bias_.empty() && (bias_.ndim() != 1 || bias_.dim(0) != out_features_)) {
        throw std::invalid_argument("LinearOp bias shape must be [out_features]");
    }
}

void LinearOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 1 || inputs[0] == nullptr) {
        throw std::invalid_argument("LinearOp expects 1 input tensor");
    }
    const Tensor& x = *inputs[0];
    if (x.numel() % static_cast<size_t>(in_features_) != 0) {
        throw std::invalid_argument("LinearOp input numel not divisible by in_features");
    }
    const int batch = static_cast<int>(x.numel() / static_cast<size_t>(in_features_));
    if (output.numel() != static_cast<size_t>(batch) * out_features_) {
        throw std::invalid_argument("LinearOp output numel mismatch");
    }

    const float* w_data = weight_.data();
    const float* b_data = bias_.empty() ? nullptr : bias_.data();

    for (int n = 0; n < batch; ++n) {
        const float* x_row = x.data() + static_cast<size_t>(n) * in_features_;
        float* y_row = output.data() + static_cast<size_t>(n) * out_features_;

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int o = 0; o < out_features_; ++o) {
            const float* w_row = w_data + static_cast<size_t>(o) * in_features_;
            float acc = b_data ? b_data[o] : 0.0f;
            for (int k = 0; k < in_features_; ++k) {
                acc += w_row[k] * x_row[k];
            }
            y_row[o] = (fuse_relu_ && acc < 0.0f) ? 0.0f : acc;
        }
    }
}

// -------------------------------------------------------------------------
// ReLUOp & SoftmaxOp
// -------------------------------------------------------------------------
void ReLUOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 1 || inputs[0] == nullptr) {
        throw std::invalid_argument("ReLUOp expects 1 input tensor");
    }
    const Tensor& x = *inputs[0];
    const size_t n = x.numel();
    const float* px = x.data();
    float* po = output.data();
    for (size_t i = 0; i < n; ++i) {
        po[i] = px[i] > 0.0f ? px[i] : 0.0f;
    }
}

std::vector<float> softmax_1d(const float* logits, size_t n) {
    std::vector<float> probs(n, 0.0f);
    if (n == 0) return probs;

    float max_val = logits[0];
    for (size_t i = 1; i < n; ++i) {
        if (logits[i] > max_val) max_val = logits[i];
    }

    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float e = std::exp(logits[i] - max_val);
        probs[i] = e;
        sum += static_cast<double>(e);
    }

    const float inv_sum = static_cast<float>(1.0 / sum);
    for (size_t i = 0; i < n; ++i) {
        probs[i] *= inv_sum;
    }
    return probs;
}

void SoftmaxOp::forward(const std::vector<const Tensor*>& inputs, Tensor& output) const {
    if (inputs.size() != 1 || inputs[0] == nullptr) {
        throw std::invalid_argument("SoftmaxOp expects 1 input tensor");
    }
    const Tensor& x = *inputs[0];
    if (x.numel() != output.numel() || x.ndim() == 0) {
        throw std::invalid_argument("SoftmaxOp shape mismatch");
    }
    const int last_dim = x.dim(x.ndim() - 1);
    const size_t outer = x.numel() / static_cast<size_t>(last_dim);

    for (size_t r = 0; r < outer; ++r) {
        const float* in_row = x.data() + r * last_dim;
        float* out_row = output.data() + r * last_dim;
        auto probs = softmax_1d(in_row, static_cast<size_t>(last_dim));
        std::copy(probs.begin(), probs.end(), out_row);
    }
}

}  // namespace mini_infer
```

---

## 2.5 下一步

现在我们拥有了张量底座、零拷贝权重加载器与全套高性能算子内核。下一步我们将打造推理框架真正的“大脑”：**DAG 拓扑执行器、Liveness 活跃期静态 Arena 内存复用规划器，以及完整的 18 层 ResNet-18 构图器**。

👉 **[进入 Step 3：DAG 拓扑执行器、Arena 静态内存复用规划器与 ResNet-18 构图 →](/projects/mini-infer/step3-graph-and-memory-pool)**
