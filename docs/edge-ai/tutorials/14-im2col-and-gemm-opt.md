---
title: 第 11 章：矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM
description: 深入解析 Im2Col 卷积降维矩阵乘、4 代渐进式 C++17 SGEMM 性能优化（Naive -> IKJ -> Cache Tiling -> PackB + 寄存器微核 + OpenMP 融合）、Winograd F(2,3) 原理与 GFLOPS 压测方法
---

# 第 14 章：矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM

> **本章工程定位**：在任何深度学习推理引擎（OneDNN / OpenBLAS / NCNN / MNN / cuDNN）中，**80%–90% 的计算耗时都集中在卷积（Conv2d）与全连接（Linear / MatMul）上**，而它们的底层归宿几乎都是 **GEMM（General Matrix Multiplication，通用矩阵乘法）**。写一个三重循环实现 $C = A \times B$ 只要 5 行代码，但它的性能往往不到 CPU 理论峰值的 **2%**；通过本章的四代缓存与寄存器级进化，你将用纯标准 C++ 把同一台机器上的矩阵乘速度硬生生拉升 **15×–40×**！
>
> **旗舰项目衔接**：本章矩阵分块与访存局部性优化原理直接支撑 [EdgeLLM-Runtime Pro · Step 2 手写 `Q4_0`/`Q4_K` Decode GEMV 微内核](/edge-ai/project/step2-simd-int4-microkernel)。

---

## 11.1 Im2Col：如何把 6 重循环的 2D 卷积转化为一次 GEMM？

直接按照定义写一个 `Conv2d` 需要 6 层嵌套循环（`c_out -> oh -> ow -> c_in -> kh -> kw`），访存跳跃极不规则，极难做缓存分块与向量化。工业界最经典、通用性最强的工程化方案是 **Im2Col（Image to Column）+ GEMM**。

### 11.1.1 精确维度映射与索引公式

设输入特征图 `X` 形状为 `[C_in, H_in, W_in]`（`NCHW` 单 Batch），卷积核权重 `W` 形状为 `[C_out, C_in, K_h, K_w]`，步长 `(S_h, S_w)`，填充 `(P_h, P_w)`，膨胀 `(D_h, D_w)`，输出空间尺寸为：

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P_h - D_h(K_h - 1) - 1}{S_h} \right\rfloor + 1, \qquad W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2P_w - D_w(K_w - 1) - 1}{S_w} \right\rfloor + 1$$

**Im2Col 的核心变换**极其直观：
1. 将卷积核 `W` 零拷贝直接视作（`Reshape`）一个 **$M \times K$** 的二维矩阵 $A$：
   - $M = C_{\text{out}}$，$K = C_{\text{in}} \cdot K_h \cdot K_w$。
2. 将输入特征图 `X` 的每一个滑动感受野（共 $N = H_{\text{out}} \cdot W_{\text{out}}$ 个输出位置，每个感受野含 $K$ 个元素）按列展开，拼成一个 **$K \times N$** 的临时矩阵 `Col`（即矩阵 $B$）。
3. 一次标准矩阵乘 **$C = A \times B$**（`[M, K] × [K, N] -> [M, N]`），得到的 `[C_out, H_out * W_out]` 矩阵在内存布局上**天然就是 `CHW` 连续排布的输出特征图 `Y`**，连 `Col2Im` 都不需要！

```text
权重 W (零拷贝视图 A)             Im2Col 展开矩阵 (B)                输出 Y (C = A × B)
[C_out, C_in*Kh*Kw]      ×      [C_in*Kh*Kw, H_out*W_out]    =    [C_out, H_out*W_out]
      M × K                             K × N                            M × N
```

### 11.1.2 内存膨胀代价分析与 C++17 完整实现

Im2Col 的唯一缺点是**空间换时间**：当 `stride = 1` 时，输入中同一个像素会被最多 $K_h \times K_w$ 个相邻滑窗重复采样，因此临时缓冲区 `Col` 的大小约为原输入特征图的 **$K_h \times K_w$ 倍**（对于 `3×3` 卷积是 **9 倍**！）。

::: tip 工业界如何驯服 Im2Col 的 9× 内存膨胀？
1. **对 `1×1` 点卷积（Pointwise Conv）完全跳过 Im2Col**：当 $K_h=K_w=1, S=1, P=0$ 时，输入 `[C_in, H*W]` 天然就是 `K × N` 矩阵，直接零拷贝调用 GEMM！
2. **复用静态 Workspace（Arena Scratchpad）**：在 [第 13 章](/edge-ai/tutorials/16-engine-internals-memory-plan) 的推理引擎中，所有卷积层共用一块预分配的 scratchpad 缓冲区，避免每次 `malloc/free`。
3. **隐式 Im2Col（Implicit GEMM）**：在 GPU/高端引擎中，打包微块时按需实时索引原图，不落地完整的 `K × N` 大矩阵。
:::

下面是 `MiniInfer` 中可直接编译运行的 `im2col_chw` 实现（注意把 `padding` 边界判断移出最内层或在 `h_in` 层提前短路，大幅减少分支预测失败）：

```cpp
#include <cstring>
#include <vector>

void im2col_chw(
    const float* data_im,
    int channels, int height, int width,
    int kernel_h, int kernel_w,
    int pad_h, int pad_w,
    int stride_h, int stride_w,
    int dilation_h, int dilation_w,
    float* data_col)
{
    const int out_h = (height + 2 * pad_h - (dilation_h * (kernel_h - 1) + 1)) / stride_h + 1;
    const int out_w = (width  + 2 * pad_w - (dilation_w * (kernel_w - 1) + 1)) / stride_w + 1;
    const int channel_size = height * width;

    // 外层遍历 K = channels * kernel_h * kernel_w，内层线性写出连续的 N = out_h * out_w 行
    for (int c = 0; c < channels; ++c, data_im += channel_size) {
        for (int kh = 0; kh < kernel_h; ++kh) {
            for (int kw = 0; kw < kernel_w; ++kw) {
                int in_row = -pad_h + kh * dilation_h;
                for (int oh = 0; oh < out_h; ++oh) {
                    if (static_cast<unsigned>(in_row) >= static_cast<unsigned>(height)) {
                        // 整行越界直接 memset 填 0，零分支开销！
                        std::memset(data_col, 0, sizeof(float) * out_w);
                        data_col += out_w;
                    } else {
                        int in_col = -pad_w + kw * dilation_w;
                        const float* row_ptr = data_im + in_row * width;
                        for (int ow = 0; ow < out_w; ++ow) {
                            if (static_cast<unsigned>(in_col) < static_cast<unsigned>(width)) {
                                *data_col++ = row_ptr[in_col];
                            } else {
                                *data_col++ = 0.0f;
                            }
                            in_col += stride_w;
                        }
                    }
                    in_row += stride_h;
                }
            }
        }
    }
}
```

---

## 11.2 现代 CPU 缓存层次与 SGEMM 四代进化史

以现代 x86-64 / ARM64 核心为例，各级存储延迟相差两个数量级：
- **CPU 寄存器**：~0.3 ns（每周期直接参与 FMA）
- **L1 Data Cache**（每核典型 **32 KB–64 KB**，缓存行 **64 Bytes** = 16 个 `float`）：~1 ns（约 4 周期）
- **L2 Cache**（每核典型 **256 KB–1 MB**）：~4 ns（约 12 周期）
- **L3 Cache**（多核共享 **8–32 MB**）：~15 ns（约 40 周期）
- **主内存 DDR4/LPDDR5**：~70–100 ns（约 250 周期！）

如果每次做一次浮点乘加（2 FLOPs）都发生一次 L1/L2 Cache Miss 回 DDR 取数，CPU 98% 的时间都在空转等数据！下面我们用统一的测试矩阵 $M = N = K = 512$（行优先存储 Row-Major，总计算量 $2 \times 512^3 \approx 2.68 \times 10^8$ FLOPs），亲历 SGEMM 的四代进化。

### 11.2.1 第一代：朴素 `IJK` 三重循环（Cache 灾难教科书）

```cpp
// Gen 1: Naive IJK —— 反面教材，极度灾难的 Cache 局部性
void sgemm_v1_naive_ijk(int M, int N, int K,
                        const float* A, const float* B, float* C) {
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                // 致命灾难：B[k * N + j] 每次 k++ 都跨越一整行（步长 N*4 字节）！
                // 每次载入的 64 字节 Cache Line 里 16 个 float 只用 1 个，其余 15 个全浪费！
                sum += A[i * K + k] * B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
}
```

### 11.2.2 第二代：循环重排 `IKJ`（仅调换两行，立提 5×–10×！）

把 `k` 循环提到 `j` 循环外层，看看最内层循环发生了什么奇迹：
- `a_ik = A[i * K + k]` 在整个内层 `j` 循环中是不变量，直接常驻一个标量寄存器！
- `B[k * N + j]` 与 `C[i * N + j]` 的步长全部变成 **+1 连续线性访问**！
- 不仅硬件预取器（Hardware Prefetcher）100% 命中，而且 GCC/Clang `-O3` 可以瞬间对内层 `j` 循环施展自动向量化（Auto-Vectorization）！

```cpp
// Gen 2: Cache-friendly IKJ —— 全步长 1 连续访存 + 极易触发编译器自动向量化
void sgemm_v2_ikj(int M, int N, int K,
                  const float* __restrict A,
                  const float* __restrict B,
                  float* __restrict C) {
    std::memset(C, 0, sizeof(float) * static_cast<size_t>(M) * N);
    for (int i = 0; i < M; ++i) {
        float* c_row = C + i * N;
        for (int k = 0; k < K; ++k) {
            const float a_ik = A[i * K + k];
            const float* b_row = B + k * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}
```

::: info 为什么加了 `__restrict` 关键字？
在 C/C++ 中，如果编译器无法证明指针 `C` 与 `A`/`B` 没有内存重叠（Pointer Aliasing），它就**不敢**把内层循环向量化（怕写 `c_row[j]` 污染了紧邻的 `b_row[j+1]`）。加上 `__restrict`（MSVC 为 `__restrict`）向编译器作出无重叠承诺，往往能直接解放 2×–4× 的 SIMD 吞吐！
:::

### 11.2.3 第三代：2D L1/L2 Cache 分块（Tiling / Blocking）

`v2_ikj` 在矩阵很大（如 `N = 2048`，单行 `B` 占 8 KB，整个 `B` 占 16 MB）时会再次撞墙：当 `k` 遍历完整个 `K` 回到下一行 `i+1` 时，之前读进 L1/L2 Cache 的 `B` 矩阵早已被冲刷殆尽，只能重新从 DDR 反复读取！

**解决方案：将 $M, N, K$ 三个维度切分为匹配各级 Cache 容量的子块 `MC × KC` 与 `KC × NC`！**

如何定量计算分块大小 `MC, KC, NC`？（以 L1d = 32 KB、L2 = 256 KB 为例）：
- 我们希望核心工作集 **`B_tile (KC × NC)`** + **`A_micro (MR × KC)`** + **`C_micro (MR × NR)`** 稳稳驻留在 L1/L2 缓存中不被换出：
  - 取 `KC = 128`，`NC = 128` $\implies$ `B_tile` 大小 $= 128 \times 128 \times 4\text{ B} = 64\text{ KB}$（完美驻留 L2 Cache！）。
  - 取 `MC = 64` $\implies$ `A_tile` 大小 $= 64 \times 128 \times 4\text{ B} = 32\text{ KB}$（刚好填满 L1d / 极热 L2！）。
- 每个从 DDR 搬进 Cache 的 `B_tile` 可以被 `MC` 行 `A` 反复复用 `MC` 次，访存流量直接缩减 `MC` 倍，算术强度跃升至屋顶线右侧（详见第 02 章 Roofline 模型）！

```cpp
// Gen 3: 2D Cache Tiling / Blocking (MC, KC, NC)
void sgemm_v3_tiled(int M, int N, int K,
                    const float* __restrict A,
                    const float* __restrict B,
                    float* __restrict C) {
    constexpr int MC = 64;
    constexpr int KC = 128;
    constexpr int NC = 128;

    std::memset(C, 0, sizeof(float) * static_cast<size_t>(M) * N);

    for (int jc = 0; jc < N; jc += NC) {
        const int n_end = std::min(jc + NC, N);
        for (int kc = 0; kc < K; kc += KC) {
            const int k_end = std::min(kc + KC, K);
            for (int ic = 0; ic < M; ic += MC) {
                const int m_end = std::min(ic + MC, M);
                // 分块内继续使用连续访存的 i-k-j 顺序
                for (int i = ic; i < m_end; ++i) {
                    float* c_row = C + i * N;
                    for (int k = kc; k < k_end; ++k) {
                        const float a_ik = A[i * K + k];
                        const float* b_row = B + k * N;
                        for (int j = jc; j < n_end; ++j) {
                            c_row[j] += a_ik * b_row[j];
                        }
                    }
                }
            }
        }
    }
}
```

### 11.2.4 第四代：工业 BLIS 架构——`PackB` + `4×8` 寄存器微核 + OpenMP + 融合 Bias/ReLU

即便做了 `v3_tiled`，还潜伏着两大隐形杀手：
1. **TLB Miss 与 Cache Set 关联冲突（Conflict Miss）**：当 `N` 是 2 的大幂次（如 `1024`、`2048`）时，子块 `B_tile` 相邻两行在物理地址上相差 4 KB 的整数倍，会疯狂争抢同一组 L1 Cache Set 与 TLB 表项！
   - **解法 `PackB`**：在进入计算微核前，花 $O(K_C N_C)$ 的极低一次性拷贝成本，将 `B_tile` 按微核宽度 `NR = 8` 重排成**绝对物理连续的微条带（Micro-Panel）**，之后微核只需顺序步进指针 `b_ptr += 8`！
2. **寄存器复用不足**：`v3` 每次内层循环都要反复从 L1 读/写 `c_row[j]`。
   - **解法 `4×8` 寄存器微核（Register Blocking）**：一次同时计算 `C` 的 `4 行 × 8 列`（共 32 个浮点累加器，在 AVX2 上仅占 4 个 `ymm` 寄存器，在 NEON 上仅占 8 个 `v` 寄存器！）。整个 `KC` 维度累加期间，`C` 的 32 个元素**全程待在 CPU 寄存器里，一次内存读写都没有**；而每次读入 4 个 `A` 和 8 个 `B`（仅 12 次 Load），就能喂饱 `4 × 8 = 32` 次 FMA 乘加（计算/访存比暴增 `2.67×`）！
3. **算子融合（Epilogue Fusion）**：当 32 个寄存器累加器刚算完准备写回 DDR 时，顺手在寄存器里加上 `bias[i]` 并执行 `std::max(0.0f, val)`（ReLU），彻底省去下一层独立的 BiasAdd 与 ReLU 访存！

```cpp
#include <algorithm>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

// 将 B[kc : kc+kb, jc : jc+nb] 打包为以 NR=8 为宽度的物理连续微条带
static void pack_b_panel(int kb, int nb, int ldb,
                         const float* B_src, float* B_packed) {
    constexpr int NR = 8;
    int j = 0;
    for (; j + NR <= nb; j += NR) {
        for (int k = 0; k < kb; ++k) {
            const float* src = B_src + k * ldb + j;
            std::memcpy(B_packed, src, sizeof(float) * NR);
            B_packed += NR;
        }
    }
    // 尾部不足 NR 列的补零打包，消除微核内边界判断
    if (j < nb) {
        const int rem = nb - j;
        for (int k = 0; k < kb; ++k) {
            const float* src = B_src + k * ldb + j;
            for (int r = 0; r < rem; ++r) B_packed[r] = src[r];
            for (int r = rem; r < NR; ++r) B_packed[r] = 0.0f;
            B_packed += NR;
        }
    }
}

// 4x8 寄存器微核：32 个累加器全程驻留寄存器（第 12 章将用 NEON/AVX2 进一步手写此微核）
static inline void micro_kernel_4x8(
    int kb, int lda, int ldc,
    const float* __restrict A_ptr,
    const float* __restrict B_packed,
    float* __restrict C_ptr)
{
    float c0[8], c1[8], c2[8], c3[8];
    float* c_row0 = C_ptr + 0 * ldc;
    float* c_row1 = C_ptr + 1 * ldc;
    float* c_row2 = C_ptr + 2 * ldc;
    float* c_row3 = C_ptr + 3 * ldc;

    for (int j = 0; j < 8; ++j) {
        c0[j] = c_row0[j];
        c1[j] = c_row1[j];
        c2[j] = c_row2[j];
        c3[j] = c_row3[j];
    }

    const float* a0 = A_ptr + 0 * lda;
    const float* a1 = A_ptr + 1 * lda;
    const float* a2 = A_ptr + 2 * lda;
    const float* a3 = A_ptr + 3 * lda;

    for (int k = 0; k < kb; ++k) {
        const float* bp = B_packed + k * 8;
        const float va0 = a0[k];
        const float va1 = a1[k];
        const float va2 = a2[k];
        const float va3 = a3[k];
        for (int j = 0; j < 8; ++j) {
            const float vb = bp[j];
            c0[j] += va0 * vb;
            c1[j] += va1 * vb;
            c2[j] += va2 * vb;
            c3[j] += va3 * vb;
        }
    }

    for (int j = 0; j < 8; ++j) {
        c_row0[j] = c0[j];
        c_row1[j] = c1[j];
        c_row2[j] = c2[j];
        c_row3[j] = c3[j];
    }
}

// Gen 4: PackB + 4x8 Register Micro-Kernel + OpenMP + Fused Bias/ReLU
void sgemm_v4_packed_fused(
    int M, int N, int K,
    const float* __restrict A,
    const float* __restrict B,
    float* __restrict C,
    const float* __restrict bias = nullptr,
    bool fuse_relu = false)
{
    constexpr int KC = 128;
    constexpr int NC = 256;
    constexpr int MR = 4;
    constexpr int NR = 8;

    // 1. 初始化输出矩阵（若有 bias 则直接广播初始化）
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; ++i) {
        float init_val = bias ? bias[i] : 0.0f;
        float* c_row = C + i * N;
        for (int j = 0; j < N; ++j) c_row[j] = init_val;
    }

    std::vector<float> B_packed(KC * ((NC + NR - 1) / NR * NR));

    for (int jc = 0; jc < N; jc += NC) {
        const int nb = std::min(NC, N - jc);
        for (int kc = 0; kc < K; kc += KC) {
            const int kb = std::min(KC, K - kc);
            // 一次性打包当前 B 分块，供所有线程共享只读！
            pack_b_panel(kb, nb, N, B + kc * N + jc, B_packed.data());

            // 沿 M 维度多核并行，每个线程写完全不相交的 C 行，零锁零 False Sharing
            #pragma omp parallel for schedule(static)
            for (int i = 0; i < M; i += MR) {
                if (i + MR <= M) {
                    int j = 0;
                    for (; j + NR <= nb; j += NR) {
                        const float* bp = B_packed.data() + (j / NR) * (kb * NR);
                        micro_kernel_4x8(kb, K, N, A + i * K + kc, bp, C + i * N + jc + j);
                    }
                    // N 维度边界尾块处理
                    for (; j < nb; ++j) {
                        for (int r = 0; r < MR; ++r) {
                            float sum = C[(i + r) * N + jc + j];
                            for (int k = 0; k < kb; ++k) {
                                sum += A[(i + r) * K + kc + k] * B[(kc + k) * N + jc + j];
                            }
                            C[(i + r) * N + jc + j] = sum;
                        }
                    }
                } else {
                    // M 维度边界尾行处理
                    for (int r = i; r < M; ++r) {
                        for (int k = 0; k < kb; ++k) {
                            const float a_rk = A[r * K + kc + k];
                            const float* b_row = B + (kc + k) * N + jc;
                            float* c_row = C + r * N + jc;
                            for (int j = 0; j < nb; ++j) c_row[j] += a_rk * b_row[j];
                        }
                    }
                }
            }
        }
    }

    // 融合 ReLU（也可下沉到最后一次 kc 迭代的微核写回处彻底零二次访存）
    if (fuse_relu) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < M; ++i) {
            float* c_row = C + i * N;
            for (int j = 0; j < N; ++j) {
                c_row[j] = c_row[j] > 0.0f ? c_row[j] : 0.0f;
            }
        }
    }
}
```

---

## 11.3 进阶直觉：Winograd `F(2×2, 3×3)` 如何把 3×3 卷积再加速 2.25×？

除了 `Im2Col + GEMM`，NCNN、MNN、cuDNN 与大多数 NPU 在遇到最常见的 **`3×3, stride=1` 卷积**时，都会优先祭出 **Winograd 快速卷积算法**。

其核心数学原理源自最小滤波理论（类似用加减法换乘法的 Strassen / FFT 思想）：
- **标准 `3×3` 卷积**计算一个 `2×2` 输出块（需要输入 `4×4` 块）需要：$2 \times 2 \times 3 \times 3 = \mathbf{36}$ 次乘法。
- **Winograd `F(2×2, 3×3)`** 通过固定常数变换矩阵 $G, B^T, A^T$（元素只含 $0, \pm 1, \pm \frac{1}{2}$，几乎只有廉价的加减和移位！），将卷积变换到 Winograd 域变成逐元素哈达玛乘积（$\odot$）：

$$Y_{2\times 2} = A^T \Big[ \big( G g G^T \big) \odot \big( B^T d B \big) \Big] A$$

其中 $U = G g G^T$ 与 $V = B^T d B$ 均为 `4×4` 矩阵，因此乘法次数从 **36 次直接骤降为 `4 × 4 = 16` 次**，理论计算量直降 **`36 / 16 = 2.25×`**！更妙的是，对于多通道卷积，可以把所有空间瓦片在 `U ⊙ V` 的 16 个坐标点上分别聚合成 **16 组规整的小 GEMM**，同时吃满 Winograd 算法红利与 GEMM 缓存红利！

::: warning Winograd 的工程边界（面试高频考点）
1. **仅适用于小核 `stride=1` 卷积**（尤其是 `3×3`）；一旦 `stride=2` 或 `1×1` 则失去优势。
2. **数值稳定性代价**：`F(2,3)` 变换矩阵条件数极佳，FP32/FP16 下精度稳健；但更大瓦片如 `F(6,3)` 的变换矩阵含高次多项式系数，在 **FP16 或 INT8 量化下会出现严重数值精度爆炸**，这也是工业引擎通常只在 `F(2,3)` / `F(4,3)` 且精度安全时才开启 Winograd 的原因。
:::

---

## 11.4 严谨的 GFLOPS 基准压测方法论

写完优化核后，**绝不能只测一次耗时就宣称自己快了 20 倍**。标准微基准测试（Micro-Benchmark）必须遵守 4 条铁律：
1. **精度强校验先行**：每次压测前必须与 `v1_naive` 比对最大绝对误差，确保 `max_abs_diff < 1e-3`（因浮点加法结合律差异允许 `1e-4 ~ 1e-3`）。
2. **充分热身（Warmup）**：正式计时前先跑 5–10 轮，让 CPU 频率从省电态拉升至睿频稳态、冷缓存预热完毕。
3. **取多轮中位数（Median）或最短稳态时间**：避免操作系统上下文切换毛刺污染统计。
4. **用硬件统一的绝对标尺 GFLOPS 评估**：对于 $M \times K$ 乘 $K \times N$ 矩阵乘，总浮点运算数（每次乘加记 2 FLOPs）为 $2MNK$：

$$\text{GFLOPS} = \frac{2 \cdot M \cdot N \cdot K}{\text{time\_sec} \times 10^9}$$

```cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <vector>

template <typename GemmFn>
void benchmark_sgemm(const char* name, GemmFn fn,
                     int M, int N, int K,
                     const std::vector<float>& A,
                     const std::vector<float>& B,
                     const std::vector<float>& C_ref,
                     int warmup = 5, int iters = 20) {
    std::vector<float> C(static_cast<size_t>(M) * N, 0.0f);

    // 1. 精度验收
    fn(M, N, K, A.data(), B.data(), C.data());
    float max_err = 0.0f;
    for (size_t i = 0; i < C.size(); ++i) {
        max_err = std::max(max_err, std::fabs(C[i] - C_ref[i]));
    }

    // 2. 热身
    for (int w = 0; w < warmup; ++w) {
        fn(M, N, K, A.data(), B.data(), C.data());
    }

    // 3. 正式采样取中位数
    std::vector<double> times_ms;
    times_ms.reserve(iters);
    for (int it = 0; it < iters; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        fn(M, N, K, A.data(), B.data(), C.data());
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    std::sort(times_ms.begin(), times_ms.end());
    double med_ms = times_ms[iters / 2];
    double gflops = (2.0 * M * N * K) / (med_ms * 1e6);

    std::cout << name << " | median=" << med_ms << " ms"
              << " | " << gflops << " GFLOPS"
              << " | max_err=" << max_err << "\n";
}
```

典型现代 8 核笔记本（`-O3 -march=native -fopenmp`）在 `512×512×512` 上的实测演进趋势：
- `v1_naive_ijk`：~1.2 GFLOPS（基准 1×）
- `v2_ikj`：~11.5 GFLOPS（**~9.5×**）
- `v3_tiled`：~18.0 GFLOPS（**~15×**）
- `v4_packed_fused`（多核 OpenMP）：~90–160 GFLOPS（**~80×–130×**！）

---

## 本章小结与工程自检清单

- [ ] 清晰掌握 `Im2Col` 如何将 4D 卷积转化为 `[C_out, C_in*Kh*Kw] × [C_in*Kh*Kw, H_out*W_out]` 的标准 GEMM，并理解其 $K_h \times K_w$ 内存膨胀及 `1×1` 卷积零拷贝特判。
- [ ] 能脱稿讲清 SGEMM 四代进化的每一层硬件动机：`IKJ`（步长 1 + 向量化）→ `Cache Tiling`（L1/L2 数据复用）→ `PackB`（消除 TLB/Set 冲突）→ `Register Blocking`（最大化 FMA/Load 比）。
- [ ] 理解 Winograd `F(2,3)` 把乘法数从 36 降到 16 的直觉与数值稳定边界。

👉 **下一章**：在 `v4` 微核里，我们仍然靠编译器猜测着生成向量指令——如何亲手掌控 ARM NEON 与 x86 AVX2 的底层向量寄存器，写出跨双平台零依赖、逼近硬件极限的 SIMD 内核？进入 [第 12 章：SIMD 向量化：ARM NEON 与 x86 AVX2 双平台算子加速](/edge-ai/tutorials/15-simd-neon-and-avx2)！
