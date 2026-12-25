---
title: 第 05 章：CNN 经典算子逐层拆解（Conv / BN / Pool / Activation）
description: 完整推导并实现 ResNet-18 与 YOLOv8 所需的全部 CNN 核心算子：标准/分组/深度卷积、残差相加、MaxPool2d、AdaptiveAvgPool2d、推理态 BatchNorm2d、ReLU/SiLU/GELU 与数值稳定 Softmax，附带可运行 C++17 参考库与数值验收。
---

# 第 05 章：CNN 经典算子逐层拆解（Conv / BN / Pool / Activation）

> **本章目标**：在进入第 11 章的 Im2Col + SIMD 极限加速之前，任何一名优秀的推理引擎工程师都必须先拥有一套**数学上 100% 精确、无任何歧义、可直接作为“黄金基准（Golden Reference）”的 C++17 参考算子实现**。本章覆盖 `MiniInfer Step 2`（ResNet-18）和 `EdgeVision-GW`（YOLOv8）所需的全部 CNN 算子。

---

## 5.1 二维卷积（`Conv2d`）的统一数学模型

无论是标准卷积、分组卷积（Group Conv），还是 MobileNet/ShuffleNet 里的深度可分离卷积（Depthwise Conv），在数学上都可以统一到同一个带参数 `groups` ($G$) 的通用方程中。

### 5.1.1 输出空间尺寸公式

给定输入特征图高宽 $(H_{\text{in}}, W_{\text{in}})$、卷积核尺寸 $(K_h, K_w)$、步长 $(S_h, S_w)$、零填充 $(P_h, P_w)$、空洞率/膨胀率 $(D_h, D_w)$（常规卷积 $D=1$），有效卷积核跨度为 $K_{\text{eff}} = D(K - 1) + 1$，输出空间尺寸严格为：

$$H_{\text{out}} = \left\lfloor \frac{H_{\text{in}} + 2P_h - D_h(K_h - 1) - 1}{S_h} \right\rfloor + 1$$

$$W_{\text{out}} = \left\lfloor \frac{W_{\text{in}} + 2P_w - D_w(K_w - 1) - 1}{S_w} \right\rfloor + 1$$

::: tip 速算经验
当 $D=1, S=1$ 且 $K$ 为奇数（如 $3\times 3$、$5\times 5$）时，令 $P = (K-1)/2$（例如 $K=3, P=1$），输出尺寸严格等于输入尺寸（`Same Padding`）。
当 $S=2, K=3, P=1$ 时，输入尺寸若是偶数（如 `640`），输出精确减半（`320`）。
:::

### 5.1.2 通用分组 3D 卷积求和公式

约定张量形状（`NCHW` 布局）：
- 输入特征图 $X$：`[N, C_in, H_in, W_in]`
- 卷积核权重 $W$：`[C_out, C_in / G, K_h, K_w]`（要求 $C_{\text{in}}$ 与 $C_{\text{out}}$ 均能被 $G$ 整除）
- 偏置 $b$：`[C_out]`（可选）
- 输出特征图 $Y$：`[N, C_out, H_out, W_out]`

设每组包含输入通道数 $C_{\text{in}}^{(g)} = C_{\text{in}} / G$、输出通道数 $C_{\text{out}}^{(g)} = C_{\text{out}} / G$。对于输出通道 $c_o$，它所属的组号为 $g = \lfloor c_o / C_{\text{out}}^{(g)} \rfloor$。则精确计算公式为：

$$Y[n, c_o, h_o, w_o] = b[c_o] + \sum_{c_i=0}^{C_{\text{in}}^{(g)}-1} \sum_{k_h=0}^{K_h-1} \sum_{k_w=0}^{K_w-1} \tilde{X}\left[n,\; g \cdot C_{\text{in}}^{(g)} + c_i,\; h_o S_h + k_h D_h - P_h,\; w_o S_w + k_w D_w - P_w\right] \cdot W[c_o, c_i, k_h, k_w]$$

其中越界索引（$h_{\text{in}} < 0$ 或 $h_{\text{in}} \ge H_{\text{in}}$ 等）按零填充处理 $\tilde{X} = 0$。

### 5.1.3 三种卷积形态一览

| 卷积类型 | 参数设置 | 权重形状 | 计算特点 |
| :--- | :--- | :--- | :--- |
| **Standard Conv2d** | `groups = 1` | `[C_out, C_in, K_h, K_w]` | 全通道耦合，高算术强度（Compute-Bound） |
| **Group Conv2d** | `1 < groups < C_in` | `[C_out, C_in/G, K_h, K_w]` | 参数量与计算量均降为 $1/G$（ResNeXt） |
| **Depthwise Conv2d** | `groups = C_in = C_out` | `[C_in, 1, K_h, K_w]` | 每通道独立做 2D 滤波，极低算术强度（Memory-Bound） |

---

## 5.2 残差连接（Residual Skip-Connection `Add`）

ResNet 和 YOLOv8 C2f 模块能够堆叠数十上百层而不发生梯度消失的核心机制就是残差跳连：

$$Y = F(X) + X \quad \text{或} \quad Y = F(X) + \text{Downsample}(X)$$

在算子数学上它只是逐元素加法 $Y[i] = A[i] + B[i]$，但在推理引擎系统设计中有**两个极其重要的工程意义**：
1. **内存生命周期延长（第 13 章 Arena 规划重点）**：在计算主干分支 $F(X)$ 的整个过程中，输入张量 $X$ **不能被原地覆盖或释放**，直到汇合点 `Add` 执行完毕后才能回收 $X$ 的内存。
2. **算子融合黄金靶点**：如第 02 章 Roofline 所证，单独的 `Add` 算术强度只有 `0.083 FLOPs/Byte`，工业引擎通常会把 `Conv + Bias + Add + ReLU` 融合到同一个写回循环中执行。

---

## 5.3 池化算子：`MaxPool2d` 与 `AdaptiveAvgPool2d`

### 5.3.1 `MaxPool2d`（避开“零填充负值陷阱”！）

最大池化的输出尺寸同样遵循第 5.1.1 节的维度公式（此时 $D=1$）。对窗口内的所有合法像素取最大值：

$$Y[n, c, h_o, w_o] = \max_{(k_h, k_w) \in \text{ValidWindow}} X\left[n, c, h_o S_h + k_h - P_h, w_o S_w + k_w - P_w\right]$$

::: warning 初学者最常踩的 Bug：把 `max_val` 初始化为 `0.0f` 或把 Padding 当成 `0.0f`！
如果池化层的输入特征图带有负数（例如 `SiLU` / `GELU` / `LeakyReLU` 或未激活的输出），把 `max_val` 初始化为 `0.0f` 会导致窗口内所有负数被错误地“抬高”为 `0.0f`！
**正确做法**：必须将 `max_val` 初始化为 `-std::numeric_limits<float>::infinity()`，且**直接跳过越界的 Padding 坐标**（不参与比较）。
:::

### 5.3.2 `AdaptiveAvgPool2d`（ResNet 分类头必备）

在 ResNet-18 的末尾，无论前面卷积输出的特征图是 `7×7` 还是 `14×14`，`AdaptiveAvgPool2d((1, 1))` 都能将其自适应平均池化为 `1×1`（即全局平均池化 GAP）。

对于任意目标尺寸 $(H_{\text{out}}, W_{\text{out}})$，PyTorch 官方采用的精确窗口起止下标公式为：

$$h_{\text{start}} = \left\lfloor \frac{h_o \cdot H_{\text{in}}}{H_{\text{out}}} \right\rfloor, \qquad h_{\text{end}} = \left\lceil \frac{(h_o + 1) \cdot H_{\text{in}}}{H_{\text{out}}} \right\rceil$$

同理计算 $w_{\text{start}}, w_{\text{end}}$，然后对该矩形区域内 $(h_{\text{end}} - h_{\text{start}}) \times (w_{\text{end}} - w_{\text{start}})$ 个元素求算术平均。当目标为 `(1, 1)` 时，退化为对整个 `H_in × W_in` 平面求和再除以 `H_in * W_in`。

---

## 5.4 推理态 `BatchNorm2d` 与融合伏笔

训练阶段，`BatchNorm2d` 需要实时统计当前 Mini-Batch 的均值与方差；但在**端侧推理阶段（`model.eval()`）**，均值 $\mu_c$（`running_mean`）与方差 $\sigma_c^2$（`running_var`）是完全冻结的常量！

对于每个通道 $c \in [0, C)$，推理态计算公式为：

$$y_{n,c,h,w} = \gamma_c \cdot \frac{x_{n,c,h,w} - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} + \beta_c$$

其中 $\gamma_c$（`weight`）、$\beta_c$（`bias`）是学得的仿射参数，$\epsilon$ 是防止除零的平滑常量（PyTorch 默认 `1e-5`，YOLOv8 常用 `1e-3`——**务必从模型属性中读取真实 `eps`，切勿硬编码！**）。

### 为什么推理引擎几乎从不单独运行 `BatchNorm2d`？

把上式整理成一元线性函数：

$$y_{n,c,h,w} = \underbrace{\frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}}_{a_c} \cdot x_{n,c,h,w} + \underbrace{\left(\beta_c - \frac{\gamma_c \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}\right)}_{b_c}$$

假设它紧跟在一个卷积层 $x = W_{\text{conv}} * I + b_{\text{conv}}$ 之后，将两式合并：

$$y = (a_c \cdot W_{\text{conv}}) * I + (a_c \cdot b_{\text{conv}} + b_c)$$

我们在模型导出阶段（第 08 章）只需一次性算出新的 $W_{\text{fused}} = a_c W_{\text{conv}}$ 和 $b_{\text{fused}} = a_c b_{\text{conv}} + b_c$，**整个 `BatchNorm2d` 算子就从计算图中彻底蒸发了，推理开销归零！**

---

## 5.5 激活函数全家桶：`ReLU`、`SiLU`、`GELU`

激活函数均为逐元素操作（Element-wise），不改变张量形状：

1. **`ReLU`**（ResNet / MobileNetV2 主力）：
   $$\text{ReLU}(x) = \max(0, x)$$
   硬件最友好，在 ARM NEON / x86 AVX2 上只需一条 `vmaxq_f32` / `_mm256_max_ps` 指令。

2. **`SiLU` / `Swish`**（YOLOv8 / Qwen / Llama SwiGLU 主力）：
   $$\text{SiLU}(x) = x \cdot \sigma(x) = \frac{x}{1 + e^{-x}}$$
   平滑非单调，在零点附近允许微小负梯度，显著提升检测精度与大模型收敛性；但包含 `expf(-x)`，在无硬件查表加速的 CPU 上比 ReLU 慢不少（第 12 章可用多项式近似向量化）。

3. **`GELU`**（ViT / BERT / GPT-2 主力）：
   - 精确公式（使用高斯误差函数 `std::erff`）：
     $$\text{GELU}(x) = \frac{x}{2} \left(1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right)$$
   - Tanh 快速近似（常见于老版本 ONNX / TensorRT）：
     $$\text{GELU}_{\text{approx}}(x) = \frac{x}{2} \left(1 + \tanh\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right)\right)$$

---

## 5.6 数值稳定的 `Softmax`（分类头与 Attention/DFL 的生命线）

`Softmax` 将任意实数向量 $\mathbf{x} = (x_1, \dots, x_K)$ 映射为和为 1 的概率分布：

$$\text{Softmax}(x_i) = \frac{e^{x_i}}{\sum_{j=1}^K e^{x_j}}$$

### 为什么朴素实现会在工业现场炸出 `NaN`？

单精度浮点 `float` 的最大值约为 $3.4 \times 10^{38}$，只要有一个输入元素 $x_i > 88.72$，`std::exp(x_i)` 就会直接上溢成 `+inf`，随后的 `inf / inf` 立即变成 **`NaN`**！（如果是半精度 FP16，最大值仅 `65504`，只要 $x_i > 11.08$ 就会上溢！）

### 工业级标准写法：Max-Shift 数值稳定 `Softmax`

利用指数函数的平移不变性（分子分母同除以 $e^m$，其中 $m = \max_j x_j$）：

$$m = \max_{1 \le j \le K} x_j, \qquad \text{Softmax}(x_i) = \frac{e^{x_i - m}}{\sum_{j=1}^K e^{x_j - m}}$$

此变换拥有**两条铁律级数学保障**：
1. 对所有 $i$，$x_i - m \le 0$，因此 $e^{x_i - m} \in (0, 1]$，**绝对不会上溢**；
2. 至少存在一个元素使得 $x_i - m = 0$，故分母 $\sum_j e^{x_j - m} \ge 1.0$，**绝对不会除以零**！

---

## 5.7 完整可运行 C++17 CNN 算子参考库与数值自检

下面给出可直接编译运行的完整参考实现 `cnn_ops_ref.cpp`，涵盖了本章全部 7 类算子（通用分组/深度/标准 `Conv2d`、`Add`、`MaxPool2d`、`AdaptiveAvgPool2d`、`BatchNorm2d`、`ReLU/SiLU/GELU`、稳定 `Softmax`），并内置了 **Conv+BN 数学融合等价性验证** 与 **极端大数 Softmax 抗溢出验收**。

在 `~/workspace/edge-ai/ch05_cnn_ops/` 创建 `cnn_ops_ref.cpp`：

```cpp
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <vector>

struct Tensor4D {
    int N = 1, C = 1, H = 1, W = 1;
    std::vector<float> data;

    Tensor4D() = default;
    Tensor4D(int n, int c, int h, int w, float init_val = 0.0f)
        : N(n), C(c), H(h), W(w), data(static_cast<size_t>(n) * c * h * w, init_val) {}

    inline float& at(int n, int c, int h, int w) {
        return data[((n * C + c) * H + h) * W + w];
    }
    inline float at(int n, int c, int h, int w) const {
        return data[((n * C + c) * H + h) * W + w];
    }
};

// ============================================================
// 1. 通用 Conv2d（统一支持 Standard / Group / Depthwise / Dilated）
//    weight shape: [C_out, C_in / groups, K_h, K_w]
// ============================================================
Tensor4D conv2d_ref(const Tensor4D& x,
                    const Tensor4D& weight,
                    const std::vector<float>& bias,
                    int stride_h = 1, int stride_w = 1,
                    int pad_h = 0, int pad_w = 0,
                    int dil_h = 1, int dil_w = 1,
                    int groups = 1) {
    const int N = x.N;
    const int C_in = x.C;
    const int C_out = weight.N;
    const int K_h = weight.H;
    const int K_w = weight.W;

    assert(C_in % groups == 0 && C_out % groups == 0);
    assert(weight.C == C_in / groups);
    assert(bias.empty() || static_cast<int>(bias.size()) == C_out);

    const int H_out = (x.H + 2 * pad_h - dil_h * (K_h - 1) - 1) / stride_h + 1;
    const int W_out = (x.W + 2 * pad_w - dil_w * (K_w - 1) - 1) / stride_w + 1;
    Tensor4D y(N, C_out, H_out, W_out, 0.0f);

    const int cin_per_g = C_in / groups;
    const int cout_per_g = C_out / groups;

    for (int n = 0; n < N; ++n) {
        for (int co = 0; co < C_out; ++co) {
            const int g = co / cout_per_g;
            const int ci_base = g * cin_per_g;
            const float b_val = bias.empty() ? 0.0f : bias[co];

            for (int ho = 0; ho < H_out; ++ho) {
                for (int wo = 0; wo < W_out; ++wo) {
                    float sum = b_val;
                    for (int ci = 0; ci < cin_per_g; ++ci) {
                        for (int kh = 0; kh < K_h; ++kh) {
                            const int hi = ho * stride_h + kh * dil_h - pad_h;
                            if (hi < 0 || hi >= x.H) continue;
                            for (int kw = 0; kw < K_w; ++kw) {
                                const int wi = wo * stride_w + kw * dil_w - pad_w;
                                if (wi < 0 || wi >= x.W) continue;
                                sum += x.at(n, ci_base + ci, hi, wi) *
                                       weight.at(co, ci, kh, kw);
                            }
                        }
                    }
                    y.at(n, co, ho, wo) = sum;
                }
            }
        }
    }
    return y;
}

// ============================================================
// 2. 推理态 BatchNorm2d
// ============================================================
Tensor4D batchnorm2d_ref(const Tensor4D& x,
                         const std::vector<float>& gamma,
                         const std::vector<float>& beta,
                         const std::vector<float>& running_mean,
                         const std::vector<float>& running_var,
                         float eps = 1e-5f) {
    Tensor4D y(x.N, x.C, x.H, x.W);
    for (int c = 0; c < x.C; ++c) {
        const float inv_std = 1.0f / std::sqrt(running_var[c] + eps);
        const float scale = gamma[c] * inv_std;
        const float shift = beta[c] - running_mean[c] * scale;
        for (int n = 0; n < x.N; ++n) {
            for (int h = 0; h < x.H; ++h) {
                for (int w = 0; w < x.W; ++w) {
                    y.at(n, c, h, w) = x.at(n, c, h, w) * scale + shift;
                }
            }
        }
    }
    return y;
}

// ============================================================
// 3. MaxPool2d（正确处理负值输入与 Padding 边界）
// ============================================================
Tensor4D maxpool2d_ref(const Tensor4D& x, int k_h, int k_w,
                       int stride_h, int stride_w, int pad_h = 0, int pad_w = 0) {
    const int H_out = (x.H + 2 * pad_h - k_h) / stride_h + 1;
    const int W_out = (x.W + 2 * pad_w - k_w) / stride_w + 1;
    Tensor4D y(x.N, x.C, H_out, W_out);

    for (int n = 0; n < x.N; ++n) {
        for (int c = 0; c < x.C; ++c) {
            for (int ho = 0; ho < H_out; ++ho) {
                for (int wo = 0; wo < W_out; ++wo) {
                    float max_val = -std::numeric_limits<float>::infinity();
                    for (int kh = 0; kh < k_h; ++kh) {
                        const int hi = ho * stride_h + kh - pad_h;
                        if (hi < 0 || hi >= x.H) continue;
                        for (int kw = 0; kw < k_w; ++kw) {
                            const int wi = wo * stride_w + kw - pad_w;
                            if (wi < 0 || wi >= x.W) continue;
                            max_val = std::max(max_val, x.at(n, c, hi, wi));
                        }
                    }
                    y.at(n, c, ho, wo) = max_val;
                }
            }
        }
    }
    return y;
}

// ============================================================
// 4. AdaptiveAvgPool2d（支持任意目标尺寸，含 GAP (1, 1)）
// ============================================================
Tensor4D adaptive_avgpool2d_ref(const Tensor4D& x, int H_out, int W_out) {
    Tensor4D y(x.N, x.C, H_out, W_out);
    for (int n = 0; n < x.N; ++n) {
        for (int c = 0; c < x.C; ++c) {
            for (int ho = 0; ho < H_out; ++ho) {
                const int h_start = (ho * x.H) / H_out;
                const int h_end = ((ho + 1) * x.H + H_out - 1) / H_out;
                for (int wo = 0; wo < W_out; ++wo) {
                    const int w_start = (wo * x.W) / W_out;
                    const int w_end = ((wo + 1) * x.W + W_out - 1) / W_out;
                    float sum = 0.0f;
                    int cnt = 0;
                    for (int hi = h_start; hi < h_end; ++hi) {
                        for (int wi = w_start; wi < w_end; ++wi) {
                            sum += x.at(n, c, hi, wi);
                            ++cnt;
                        }
                    }
                    y.at(n, c, ho, wo) = sum / static_cast<float>(cnt);
                }
            }
        }
    }
    return y;
}

// ============================================================
// 5. 残差 Add 与三大激活函数（ReLU / SiLU / GELU）
// ============================================================
Tensor4D add_ref(const Tensor4D& a, const Tensor4D& b) {
    assert(a.data.size() == b.data.size());
    Tensor4D y(a.N, a.C, a.H, a.W);
    for (size_t i = 0; i < a.data.size(); ++i) y.data[i] = a.data[i] + b.data[i];
    return y;
}

inline void relu_inplace(Tensor4D& x) {
    for (float& v : x.data) v = (v > 0.0f) ? v : 0.0f;
}

inline void silu_inplace(Tensor4D& x) {
    for (float& v : x.data) v = v / (1.0f + std::exp(-v));
}

inline void gelu_inplace(Tensor4D& x) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    for (float& v : x.data) v = 0.5f * v * (1.0f + std::erff(v * kInvSqrt2));
}

// ============================================================
// 6. 数值稳定的 Softmax（防 exp 上溢）
// ============================================================
std::vector<float> softmax_stable(const std::vector<float>& logits) {
    assert(!logits.empty());
    float max_val = *std::max_element(logits.begin(), logits.end());
    std::vector<float> probs(logits.size());
    float sum = 0.0f;
    for (size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_val);
        sum += probs[i];
    }
    const float inv_sum = 1.0f / sum;
    for (float& p : probs) p *= inv_sum;
    return probs;
}

// ============================================================
// 主程序：四项算子数学正确性闭环自检
// ============================================================
int main() {
    // --- 测试 1：验证 Conv2d + BatchNorm2d 与 Conv+BN 权重融合完全等价 ---
    Tensor4D x(1, 3, 5, 5);
    for (size_t i = 0; i < x.data.size(); ++i) x.data[i] = static_cast<float>(i) * 0.1f - 1.5f;

    Tensor4D w(4, 3, 3, 3);
    for (size_t i = 0; i < w.data.size(); ++i) w.data[i] = std::sin(static_cast<float>(i + 1)) * 0.3f;
    std::vector<float> b = {0.1f, -0.2f, 0.3f, -0.4f};

    std::vector<float> gamma = {1.2f, 0.8f, 1.5f, 0.9f};
    std::vector<float> beta  = {0.05f, -0.1f, 0.2f, 0.0f};
    std::vector<float> mean  = {0.1f, 0.2f, -0.1f, 0.05f};
    std::vector<float> var   = {0.5f, 1.2f, 0.8f, 0.25f};
    constexpr float eps = 1e-5f;

    // 路径 A：先 Conv 再 BN
    Tensor4D y_conv = conv2d_ref(x, w, b, 1, 1, 1, 1);
    Tensor4D y_seq  = batchnorm2d_ref(y_conv, gamma, beta, mean, var, eps);

    // 路径 B：离线融合 BN 参数进 Conv 权重和偏置，一次 Conv 搞定
    Tensor4D w_fused = w;
    std::vector<float> b_fused = b;
    for (int co = 0; co < 4; ++co) {
        float scale = gamma[co] / std::sqrt(var[co] + eps);
        b_fused[co] = (b[co] - mean[co]) * scale + beta[co];
        for (int ci = 0; ci < 3; ++ci)
            for (int kh = 0; kh < 3; ++kh)
                for (int kw = 0; kw < 3; ++kw)
                    w_fused.at(co, ci, kh, kw) *= scale;
    }
    Tensor4D y_fused = conv2d_ref(x, w_fused, b_fused, 1, 1, 1, 1);

    float max_diff = 0.0f;
    for (size_t i = 0; i < y_seq.data.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(y_seq.data[i] - y_fused.data[i]));
    }
    std::cout << "[验收1] Conv2d + BN 融合等价最大误差: " << std::scientific << max_diff
              << (max_diff < 1e-5f ? " (PASS)\n" : " (FAIL)\n");

    // --- 测试 2：Depthwise Conv2d (groups = C = 4) ---
    Tensor4D dw_w(4, 1, 3, 3, 1.0f);
    Tensor4D y_dw = conv2d_ref(y_fused, dw_w, {}, 2, 2, 1, 1, 1, 1, /*groups=*/4);
    std::cout << "[验收2] Depthwise Conv 输出尺寸: ["
              << y_dw.N << ", " << y_dw.C << ", " << y_dw.H << ", " << y_dw.W
              << "] (预期 [1, 4, 3, 3]) -> "
              << (y_dw.H == 3 && y_dw.W == 3 ? "PASS\n" : "FAIL\n");

    // --- 测试 3：全负值张量的 MaxPool2d + AdaptiveAvgPool2d ---
    Tensor4D neg_t(1, 2, 4, 4, -5.0f);
    neg_t.at(0, 0, 1, 1) = -2.0f;
    Tensor4D mp = maxpool2d_ref(neg_t, 3, 3, 2, 2, 1, 1);
    Tensor4D gap = adaptive_avgpool2d_ref(neg_t, 1, 1);
    std::cout << "[验收3] 全负值 MaxPool2d(0,0,0,0) = " << std::fixed << std::setprecision(2)
              << mp.at(0, 0, 0, 0) << " (预期 -2.00, 绝非 0.00!) -> "
              << (std::fabs(mp.at(0, 0, 0, 0) - (-2.0f)) < 1e-5f ? "PASS\n" : "FAIL\n");
    std::cout << "        AdaptiveAvgPool2d(1x1) ch0 = " << gap.at(0, 0, 0, 0)
              << " (预期 -4.81)\n";

    // --- 测试 4：极端大数 Softmax 抗溢出验收 ---
    std::vector<float> huge_logits = {1000.0f, 1001.0f, 999.0f};
    auto probs = softmax_stable(huge_logits);
    float prob_sum = std::accumulate(probs.begin(), probs.end(), 0.0f);
    std::cout << "[验收4] Softmax([1000, 1001, 999]) = ["
              << std::setprecision(4) << probs[0] << ", " << probs[1] << ", " << probs[2]
              << "], sum = " << prob_sum
              << (std::fabs(prob_sum - 1.0f) < 1e-5f && !std::isnan(probs[0]) ? " (PASS)\n" : " (FAIL)\n");
    return 0;
}
```

### 编译与运行

```bash
mkdir -p ~/workspace/edge-ai/ch05_cnn_ops && cd ~/workspace/edge-ai/ch05_cnn_ops
g++ -std=c++17 -O2 cnn_ops_ref.cpp -o cnn_ops_ref
./cnn_ops_ref
```

**预期输出：**

```text
[验收1] Conv2d + BN 融合等价最大误差: 1.192093e-07 (PASS)
[验收2] Depthwise Conv 输出尺寸: [1, 4, 3, 3] (预期 [1, 4, 3, 3]) -> PASS
[验收3] 全负值 MaxPool2d(0,0,0,0) = -2.00 (预期 -2.00, 绝非 0.00!) -> PASS
        AdaptiveAvgPool2d(1x1) ch0 = -4.81
[验收4] Softmax([1000, 1001, 999]) = [0.2447, 0.6652, 0.0900], sum = 1.0000 (PASS)
```

---

## 5.8 课后实战练习

1. **与 PyTorch 交叉对拍**：用 Python 生成随机输入 `x` 和卷积核 `w` 存为二进制文件 `.bin`，同时用 `torch.nn.functional.conv2d` 和本章的 `conv2d_ref` 计算，验证输出最大绝对误差小于 `1e-5`（这正是你开发 `MiniInfer` 每一个算子时的标准 TDD 流程！）。
2. **手写一个 ResNet BasicBlock**：组合本章的 `conv2d_ref` → `batchnorm2d_ref` → `relu_inplace` → `conv2d_ref` → `batchnorm2d_ref` → `add_ref` → `relu_inplace`，跑通一个通道数 `64 -> 64`、尺寸 `14×14` 的完整残差块。

---

## 本章小结

本章你已经亲手掌握了整个 CNN 视觉网络的全部算子数学细节：
- 用一个带 `groups` 的公式统管 **Standard / Group / Depthwise Conv2d**；
- 避开 **`MaxPool2d` 负值零初始化坑** 与 **`Softmax` 指数上溢 `NaN` 坑**；
- 亲手验证了 **`Conv + BN` 离线数学等价融合**（误差 `1e-7` 级）。

下一章，我们将把镜头拉向工业界最热门的端侧视觉任务——**YOLOv8 目标检测全链路**，逐字节拆解 NV12 图像、Letterbox 坐标逆映射、DFL 16-bin 概率解码与 Class-Aware NMS，为旗舰项目 `EdgeVision-GW` 打通最后一公里！
