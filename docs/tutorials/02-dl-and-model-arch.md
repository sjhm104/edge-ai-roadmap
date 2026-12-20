# 第 02 章：写给 C++ 工程师的神经网络与张量内存布局

> **本章核心目标**：剥离深度学习教材里晦涩的微积分与概率论包装，用你最熟悉的 **`struct`、连续一维指针、步长（Stride）与字节对齐** 彻底看穿张量（Tensor）、CNN 与 Transformer 的运行时本质。

---

## 一、 张量（Tensor）在内存里到底是什么？

在 Python / PyTorch 里看似神秘的四维张量 `shape = [N, C, H, W]`，在端侧 C++ 推理引擎底层，仅仅是**一块一维连续分配的物理内存缓冲区（`uint8_t*` 或 `float*`）加上维度元信息（Shape & Strides）**——和你解析 IEC 104 变长报文时拿着 `const uint8_t* buf` 加偏移量取字段没有任何本质区别！

### 1. 三大核心内存排布：`NCHW` vs `NHWC` vs `NC4HW4`

假设有一个 `1 × 4 × 2 × 2`（Batch=1, Channel=4, Height=2, Width=2）的特征图：

| 内存布局 | 物理内存最内层（连续相邻）元素 | 寻址偏移公式 `offset(n, c, h, w)` | 适用生态与硬件偏好 |
| :--- | :--- | :--- | :--- |
| **`NCHW`**（Channel-First） | 同一通道同一行的相邻像素 `w` | `((n*C + c)*H + h)*W + w` | PyTorch 默认、ONNX 标准、NVIDIA TensorRT FP32/FP16 默认 |
| **`NHWC`**（Channel-Last） | 同一像素位置 `(h,w)` 的所有通道 `c` | `((n*H + h)*W + w)*C + c` | TensorFlow / TFLite、**绝大多数端侧 NPU（RKNN/QNN）与 TensorRT INT8** |
| **`NC4HW4`**（SIMD 分块打包） | 每 4 个通道捆成一组放在最内层连续存储 | `(((n*(C/4) + c/4)*H + h)*W + w)*4 + (c%4)` | **腾讯 `ncnn`、阿里 `MNN`** 在 ARM NEON / 移动端 GPU 上的独门杀器 |

::: warning 为什么端侧 NPU 普遍偏爱 `NHWC`？
在卷积计算每个输出像素时，需要把输入对应窗口在**所有输入通道 $C_{\text{in}}$** 上的值同时喂进矩阵乘累加器。如果采用 `NHWC`，同一像素的 $C_{\text{in}}$ 个字节在 DRAM 里是**物理紧挨着**的，DMA 一次突发传输（Burst Read）就能满带宽抓走；而如果是 `NCHW`，每读一个通道就要跳跃 $H \times W$ 字节，不仅破坏突发访存，还会让转换工具在你的模型首尾强行插入高开销的 `Transpose` 算子！
:::

---

## 二、 动手写一个支持零拷贝视图与布局转换的现代 C++17 `Tensor` 类

下面这 110 行代码是理解一切推理引擎（`ncnn::Mat`、`MNN::Tensor`、`ggml_tensor`）的基石：

```cpp
#include <vector>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <iostream>
#include <cstdlib>

// 64 字节 Cache Line 对齐内存分配器（兼顾 ARM NEON 与 AVX2）
struct AlignedDeleter {
    void operator()(float* p) const {
#if defined(_MSC_VER)
        _aligned_free(p);
#else
        std::free(p);
#endif
    }
};

class Tensor {
public:
    Tensor(std::vector<int> shape) : shape_(std::move(shape)) {
        strides_.resize(shape_.size());
        int stride = 1;
        for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
            strides_[i] = stride;
            stride *= shape_[i];
        }
        numel_ = stride;
        size_t bytes = ((numel_ * sizeof(float) + 63) / 64) * 64;
#if defined(_MSC_VER)
        float* raw = static_cast<float*>(_aligned_malloc(bytes, 64));
#else
        float* raw = static_cast<float*>(std::aligned_alloc(64, bytes));
#endif
        if (!raw) throw std::bad_alloc();
        data_ = std::shared_ptr<float>(raw, AlignedDeleter{});
    }

    // 零拷贝 Reshape：只改元数据，绝不触发 memcpy！
    Tensor view(std::vector<int> new_shape) const {
        int new_numel = std::accumulate(new_shape.begin(), new_shape.end(), 1, std::multiplies<int>());
        if (new_numel != numel_) throw std::invalid_argument("View numel mismatch!");
        Tensor v = *this; // 共享同一个 std::shared_ptr<float> 底层内存
        v.shape_ = std::move(new_shape);
        int s = 1;
        v.strides_.resize(v.shape_.size());
        for (int i = static_cast<int>(v.shape_.size()) - 1; i >= 0; --i) {
            v.strides_[i] = s;
            s *= v.shape_[i];
        }
        return v;
    }

    float& at(int n, int c, int h, int w) {
        return data_.get()[n * strides_[0] + c * strides_[1] + h * strides_[2] + w * strides_[3]];
    }

    const float* data() const { return data_.get(); }
    float* mutable_data() { return data_.get(); }
    int numel() const { return numel_; }
    const std::vector<int>& shape() const { return shape_; }

private:
    std::vector<int> shape_;
    std::vector<int> strides_;
    int numel_{0};
    std::shared_ptr<float> data_;
};

// NCHW -> NHWC 显式重排示例
Tensor nchw_to_nhwc(const Tensor& src) {
    const auto& s = src.shape(); // [N, C, H, W]
    int N = s[0], C = s[1], H = s[2], W = s[3];
    Tensor dst({N, H, W, C});
    const float* in = src.data();
    float* out = dst.mutable_data();

    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < H; ++h) {
            for (int w = 0; w < W; ++w) {
                for (int c = 0; c < C; ++c) {
                    int in_idx  = ((n * C + c) * H + h) * W + w;
                    int out_idx = ((n * H + h) * W + w) * C + c;
                    out[out_idx] = in[in_idx];
                }
            }
        }
    }
    return dst;
}
```

---

## 三、 推理工程师必须熟记的两大家族算子剖析

在推理期（前向传播），所有复杂的训练技巧（Dropout、Label Smoothing、Loss 分支）全部消失，只剩下纯净的确定性算子图：

### 1. 视觉模型主干（CNN / YOLO / ResNet）
- **`Conv2d`（二维卷积）**：推理引擎底层几乎从不按教科书那样滑窗四重循环硬算！而是转化为：
  - **`Im2Col + GEMM`**：把滑窗展开成二维大矩阵，直接调用高度优化的矩阵乘核；
  - **`Winograd F(2x2, 3x3)`**：利用代数变换把 `3x3` 卷积的乘法次数降低 **2.25 倍**（`ncnn` / `MNN` 核心加速手段）。
- **`SiLU / Swish`（$x \cdot \sigma(x)$）与 `GELU`**：现代模型常用激活函数。注意其中的指数运算 `exp(-x)` 在低端 NPU 上可能靠查表（LUT）拟合，是**量化掉点的高发区**。
- **`Concat` 与 `Split`**：纯内存搬运（甚至通过内存规划实现零拷贝地址拼接），算术强度为 0。

### 2. 端侧大模型与多模态主干（Transformer / Qwen / Llama / ViT）
- **`RMSNorm`**：替代传统 LayerNorm，省掉减均值操作，计算 $y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum x_j^2 + \epsilon}} \cdot w_i$。因涉及平方和开根号，**必须保持 FP16/FP32 累加**，绝不可粗暴压成 INT8！
- **`RoPE`（旋转位置编码）**：对 Query 和 Key 向量按两两元素做复数平面旋转（三角函数 `cos/sin` 表可预先离线算好缓存！）。
- **`GQA`（Grouped-Query Attention）与 `KV Cache`**：
  - 自回归生成第 $t$ 个词时，前 $t-1$ 个词算出来的 Key 和 Value 矩阵必须缓存在内存中（即 `KV Cache`），否则每次都要重算历史所有词，复杂度从 $O(t)$ 退化到 $O(t^2)$。
  - 在端侧 C++ 实现中，`KV Cache` 就是一个预分配好的环形或分页环形缓冲区（`[n_layers, 2, max_seq_len, n_kv_heads, head_dim]`）。

---

## 四、 本章动手实验清单

1. 扩展上方 `Tensor` 类，增加 `nchw_to_nc4hw4` 和 `nc4hw4_to_nchw` 两个成员函数（提示：当通道数 `C` 不是 4 的整数倍时，向上补零对齐到 `(C + 3) / 4 * 4`）。
2. 手算一个参数题：`Qwen2.5-1.5B`（28 层，`n_kv_heads = 2`，`head_dim = 128`）当上下文长度 `seq_len = 2048`、使用 `FP16` 存储时，`KV Cache` 总共占用多少 MB 内存？（答案：$2 \times 28 \times 2 \times 128 \times 2048 \times 2 \text{ Bytes} = 56 \text{ MB}$，非常小巧，这正是 GQA 对端侧芯片的巨大贡献！）
