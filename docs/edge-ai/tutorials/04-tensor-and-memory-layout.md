---
title: 第 04 章：张量内存布局与 C++ Tensor 底层实现
description: 从一维物理内存与 Strides 步长推导多维张量寻址，深度对决 NCHW / NHWC / NC4HW4 内存布局的缓存局部性，掌握零拷贝 view/slice 机制，并手写 64 字节对齐的 C++17 Tensor 类与性能基准实验。
---

# 第 04 章：张量内存布局与 C++ Tensor 底层实现

> **本章与旗舰项目直连**：本章实现的 64 字节对齐 `Tensor` 类、Stride 步长视图与内存布局转换，正是 **`MiniInfer Step 1`** 的核心骨架，也是理解 **`EdgeVision-GW`** 预处理（`HWC` → `NCHW`）和 NCNN/RKNN 底层数据排布的钥匙。

---

## 4.1 张量的物理本质：一维连续内存 + 元数据视图

在数学和 PyTorch 里，我们习惯把一张 640×640 的 RGB 图片批量表示成四维张量 `[N=1, C=3, H=640, W=640]`。但在计算机物理 DRAM 中，**不存在多维内存，只有一维线性字节数组**。

所有深度学习框架（PyTorch / ONNX Runtime / NCNN / MiniInfer）的 `Tensor` 本质上都由两部分组成：

1. **底层物理存储（`Storage` / `Buffer`）**：一块连续的、通常按 **64 字节对齐** 的一维内存。
2. **元数据视图（Metadata View）**：
   - `shape`：各维度长度 $(d_0, d_1, \dots, d_{k-1})$；
   - `strides`：每个维度前进 1 步时，在一维数组中跨越的元素个数 $(s_0, s_1, \dots, s_{k-1})$；
   - `offset`：当前视图相对于底层 `Storage` 起点的偏移量；
   - `dtype` 与 `layout`：数据类型（`FP32` / `FP16` / `INT8`）与排布约定。

### 4.1.1 行主序（Row-Major / C-Contiguous）步长公式

对于一个连续的 $k$ 维张量，形状为 $(d_0, d_1, \dots, d_{k-1})$，其标准行主序步长从最内维倒推计算：

$$s_{k-1} = 1, \qquad s_i = s_{i+1} \cdot d_{i+1} \quad (i = k-2, \dots, 0)$$

任意多维坐标 $(i_0, i_1, \dots, i_{k-1})$ 映射回一维线性索引的通用公式为：

$$\text{index}(i_0, i_1, \dots, i_{k-1}) = \text{offset} + \sum_{m=0}^{k-1} i_m \cdot s_m$$

以最常见的 4D `NCHW` 形状 `[N, C, H, W]` 为例：
- `strides = [C*H*W, H*W, W, 1]`
- 访问 `(n, c, h, w)` 的线性下标：
  $$\text{idx}_{NCHW} = n \cdot (C \cdot H \cdot W) + c \cdot (H \cdot W) + h \cdot W + w$$

---

## 4.2 端侧三大主流内存布局深度对决：`NCHW` vs `NHWC` vs `NC4HW4`

同一个 `[N=1, C=8, H=2, W=2]` 张量（共 32 个浮点数），在内存中怎么排列，会直接决定 **Cache 命中率** 与 **SIMD 向量寄存器利用率**，性能差距可达 **3~8 倍**！

假设像素位置用 `(h, w)` 编号为 `p0=(0,0), p1=(0,1), p2=(1,0), p3=(1,1)`，通道编号为 `c0 ~ c7`。下面直观对比三种布局在物理内存里的排布顺序：

### 1. `NCHW`（Channel-First / Planar 平面布局）

```text
物理内存地址从低到高 →
[ c0: p0 p1 p2 p3 ] [ c1: p0 p1 p2 p3 ] ... [ c7: p0 p1 p2 p3 ]
  └── 同一通道的整张 2D 特征图连续存放 ──┘
```

- **下标公式**：`((n * C + c) * H + h) * W + w`
- **代表生态**：PyTorch、ONNX、TensorRT（FP32/旧版）、cuDNN 默认。
- **优缺点**：
  - ✅ 空间操作友好（如单通道滤波、Depthwise Conv、空间池化），沿 `w` 方向连续。
  - ❌ 当你需要读取同一个像素点 `(h, w)` 的所有通道做 1×1 卷积点积时，相邻两个通道相隔 `H * W` 个 `float`（对于 64×64 特征图就是跳跃 16 KB），**极易引发 Cache Miss 与 TLB 抖动**！

### 2. `NHWC`（Channel-Last / Interleaved 交错布局）

```text
物理内存地址从低到高 →
[ p0: c0 c1 c2 c3 c4 c5 c6 c7 ] [ p1: c0 c1 c2 c3 c4 c5 c6 c7 ] ...
  └── 同一像素点的全部通道紧挨在一起 ──┘
```

- **下标公式**：`((n * H + h) * W + w) * C + c`
- **代表生态**：OpenCV `cv::Mat`（HWC BGR）、TFLite、TensorFlow、RKNN NPU 输入、TensorRT Tensor Core（INT8/FP16）。
- **优缺点**：
  - ✅ 与摄像头/OpenCV 图像天然一致，省去 `HWC -> CHW` 转置开销；做 1×1 Pointwise 卷积、跨通道点积及通道级 SIMD 向量化极度丝滑。
  - ❌ 当通道数很小（例如 RGB 输入 `C=3`）时，每像素只有 3 个元素，无法填满 128-bit（4 个 float）或 256-bit（8 个 float）SIMD 寄存器；做单通道空间滑窗时跨步为 `C`。

### 3. `NC4HW4` / `NC8HW8`（Packed / Blocked 块状打包布局）

这是 **NCNN、MNN、OneDNN** 在 ARM/x86 CPU 上碾压朴素实现的独门绝技！

核心思想：**把通道维度 $C$ 按硬件 SIMD 宽度（ARM NEON 128-bit = 4 个 FP32，记为 `pack=4`；x86 AVX2 256-bit = 8 个 FP32，记为 `pack=8`）切块**，把原来的 4D `[N, C, H, W]` 重排为 5D `[N, C_blk, H, W, 4]`，其中 $C_{\text{blk}} = \lceil C / 4 \rceil$（不足 4 的末尾通道补 `0.0f`）：

```text
物理内存地址从低到高 →
块 0 (通道 c0~c3): [ p0:(c0,c1,c2,c3) | p1:(c0,c1,c2,c3) | p2:(c0,c1,c2,c3) | p3:(c0,c1,c2,c3) ]
块 1 (通道 c4~c7): [ p0:(c4,c5,c6,c7) | p1:(c4,c5,c6,c7) | p2:(c4,c5,c6,c7) | p3:(c4,c5,c6,c7) ]
                     └─ 1条 vld1q_f32 刚好塞满 1 个 NEON 寄存器！相邻像素 p0, p1 也紧挨着！─┘
```

- **精确下标公式**：
  $$\text{idx}_{NC4HW4}(n, c, h, w) = \left(\left(\left(n \cdot C_{\text{blk}} + \left\lfloor \frac{c}{4} \right\rfloor\right) \cdot H + h\right) \cdot W + w\right) \cdot 4 + (c \bmod 4)$$
- **为何堪称神来之笔？**
  1. **零尾数分支**：因为总通道补齐到了 4 的倍数，所有算子内核（Conv / BN / ReLU / Pool）可以无脑用 128-bit SIMD 指令满载跑完，完全不需要写 `if (c_left < 4)` 标量尾巴循环！
  2. **双维度局部性兼得**：既保证了同一像素内 4 个通道紧挨着（1 条 `vld1q_f32` 直接装入寄存器），又保证了同一通道块内相邻空间像素 `p0, p1, p2, p3` 紧挨在同一条 64B Cache Line（4 个像素 × 4 通道 × 4B = 恰好 64 字节！）。

### 三大布局全景对比表

| 维度 | `NCHW` | `NHWC` | `NC4HW4` / `NC8HW8` |
| :--- | :--- | :--- | :--- |
| **相邻元素物理意义** | 同通道下一列像素 `(w+1)` | 同像素下一通道 `(c+1)` | 同像素下一通道（每 4/8 个打包），接着下一列像素 |
| **空间卷积 / 池化友好度** | 高 | 中（跨步 `C`） | **极高（空间+SIMD 双友好）** |
| **跨通道 1×1 点积友好度** | **差（跨步 `H*W`，Cache Thrashing）** | **极高** | 高 |
| **SIMD 寄存器对齐** | 宽度 `W` 经常不是 4/8 倍数 | `C=3` 时无法对齐 | **天生 100% 对齐，无尾数处理** |
| **典型使用框架** | PyTorch, ONNX, MiniInfer 默认 | OpenCV, TFLite, RKNN 输入 | NCNN (`Mat::elempack=4`), MNN, OneDNN |

---

## 4.3 零拷贝视图机制：`view`、`reshape`、`slice` 与 `contiguous`

在 `MiniInfer` 和 PyTorch 中，调用 `tensor.view({1, -1})` 或切取 Batch 的前一半 `tensor.slice(0, 0, 1)`，**耗时几乎是 0 纳秒，且不分配任何新内存**。秘密就在于：**多个 `Tensor` 对象通过 `std::shared_ptr<AlignedStorage>` 共享同一块物理内存，只修改各自的 `shape`、`strides` 和 `offset`**！

```text
Tensor A (原始): shape=[2, 3, 4], strides=[12, 4, 1], offset=0  ──┐
                                                                  ├──► [ 64B AlignedStorage (24 floats) ]
Tensor B (slice): shape=[1, 3, 4], strides=[12, 4, 1], offset=12 ─┤
Tensor C (view):  shape=[6, 4],    strides=[4, 1],    offset=0   ─┘
```

### 什么时候必须检查 `is_contiguous()`？

- 如果你执行了 `transpose(1, 2)`（仅交换 `shape[1]` 与 `shape[2]` 以及 `strides[1]` 与 `strides[2]`，零拷贝完成转置），此时逻辑顺序与物理顺序不再一致，`strides` 不再满足 $s_i = s_{i+1} \cdot d_{i+1}$。
- 这种张量称为 **非连续张量（Non-Contiguous Tensor）**。
- **铁律**：在把 `tensor.data()` 裸指针交给 `SGEMM`、SIMD 内核或零拷贝 `view()` 之前，必须校验 `is_contiguous()`；若为 `false`，必须先调用 `contiguous()` 将数据按当前逻辑顺序重排拷贝到一块新的连续内存。

---

## 4.4 工业实战：64 字节对齐 C++17 `Tensor` 类与 Cache Miss 压测

下面我们编写一个完整可编译、零外部依赖的 C++17 工程文件 `tensor_layout_bench.cpp`。它包含：
1. **64 字节对齐 `AlignedStorage`**（直接复用于 `MiniInfer Step 1`）；
2. **完整的 `Tensor` 类**：支持自动计算 `strides`、多维访问 `at(n,c,h,w)`、`is_contiguous()`、零拷贝 `view()` 与 `slice_dim0()`；
3. **三大布局精确互转函数**：`nchw_to_nhwc`、`nhwc_to_nchw`、`nchw_to_nc4hw4`（支持 `C` 不是 4 的倍数时自动补零），附带逐元素数值闭环验收；
4. **缓存局部性真实微基准测试**：在同一张 `[1, 128, 128, 128]` 张量上，实测 `NCHW` 与 `NHWC` 执行 **1×1 通道加权求和（Pointwise Conv 核心模式）** 的耗时差距！

在 `~/workspace/edge-ai/ch04_tensor/` 下创建 `tensor_layout_bench.cpp`：

```cpp
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

// ============================================================
// 1. 64 字节对齐底层物理内存块（可被多个 Tensor View 共享）
// ============================================================
class AlignedStorage {
public:
    static constexpr size_t kAlignment = 64;

    explicit AlignedStorage(size_t num_bytes) : size_bytes_(num_bytes) {
        size_t padded = ((num_bytes + kAlignment - 1) / kAlignment) * kAlignment;
        if (padded == 0) padded = kAlignment;
        data_ = std::aligned_alloc(kAlignment, padded);
        if (!data_) throw std::bad_alloc();
        std::memset(data_, 0, padded);
    }

    ~AlignedStorage() {
        std::free(data_);
    }

    AlignedStorage(const AlignedStorage&) = delete;
    AlignedStorage& operator=(const AlignedStorage&) = delete;

    void* raw_data() noexcept { return data_; }
    const void* raw_data() const noexcept { return data_; }
    size_t size_bytes() const noexcept { return size_bytes_; }

private:
    void* data_ = nullptr;
    size_t size_bytes_ = 0;
};

// ============================================================
// 2. 工业级轻量 FP32 Tensor 类（MiniInfer Step 1 核心原型）
// ============================================================
class Tensor {
public:
    Tensor() = default;

    explicit Tensor(std::vector<int64_t> shape) : shape_(std::move(shape)) {
        compute_contiguous_strides();
        storage_ = std::make_shared<AlignedStorage>(numel() * sizeof(float));
    }

    // 视图构造函数（零拷贝共享 storage）
    Tensor(std::shared_ptr<AlignedStorage> storage,
           std::vector<int64_t> shape,
           std::vector<int64_t> strides,
           int64_t offset)
        : storage_(std::move(storage)),
          shape_(std::move(shape)),
          strides_(std::move(strides)),
          offset_(offset) {}

    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    const std::vector<int64_t>& strides() const noexcept { return strides_; }
    int64_t ndim() const noexcept { return static_cast<int64_t>(shape_.size()); }
    int64_t offset() const noexcept { return offset_; }

    int64_t numel() const noexcept {
        if (shape_.empty()) return 0;
        int64_t n = 1;
        for (int64_t d : shape_) n *= d;
        return n;
    }

    float* data() noexcept {
        return reinterpret_cast<float*>(storage_->raw_data()) + offset_;
    }
    const float* data() const noexcept {
        return reinterpret_cast<const float*>(storage_->raw_data()) + offset_;
    }

    // 检查是否严格行主序连续
    bool is_contiguous() const noexcept {
        if (shape_.empty()) return true;
        int64_t expected = 1;
        for (int64_t i = ndim() - 1; i >= 0; --i) {
            if (shape_[i] != 1) {
                if (strides_[i] != expected) return false;
                expected *= shape_[i];
            }
        }
        return true;
    }

    // 4D 快速索引访问
    inline float& at(int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
        return data()[i0 * strides_[0] + i1 * strides_[1] +
                      i2 * strides_[2] + i3 * strides_[3]];
    }
    inline float at(int64_t i0, int64_t i1, int64_t i2, int64_t i3) const {
        return data()[i0 * strides_[0] + i1 * strides_[1] +
                      i2 * strides_[2] + i3 * strides_[3]];
    }

    // 零拷贝 view（支持 -1 自动推导维度）
    Tensor view(std::vector<int64_t> new_shape) const {
        if (!is_contiguous()) {
            throw std::runtime_error("view() requires a contiguous Tensor!");
        }
        int64_t infer_idx = -1;
        int64_t known_prod = 1;
        for (size_t i = 0; i < new_shape.size(); ++i) {
            if (new_shape[i] == -1) {
                if (infer_idx != -1) throw std::invalid_argument("Only one -1 allowed");
                infer_idx = static_cast<int64_t>(i);
            } else {
                known_prod *= new_shape[i];
            }
        }
        const int64_t total = numel();
        if (infer_idx != -1) {
            if (total % known_prod != 0) throw std::invalid_argument("Invalid view shape");
            new_shape[infer_idx] = total / known_prod;
        } else if (known_prod != total) {
            throw std::invalid_argument("Element count mismatch in view()");
        }

        std::vector<int64_t> new_strides(new_shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(new_shape.size()) - 2; i >= 0; --i) {
            new_strides[i] = new_strides[i + 1] * new_shape[i + 1];
        }
        return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_);
    }

    // 零拷贝沿第 0 维切片 [start, end)
    Tensor slice_dim0(int64_t start, int64_t end) const {
        if (ndim() == 0 || start < 0 || end > shape_[0] || start >= end) {
            throw std::out_of_range("Invalid slice range");
        }
        auto new_shape = shape_;
        new_shape[0] = end - start;
        int64_t new_offset = offset_ + start * strides_[0];
        return Tensor(storage_, std::move(new_shape), strides_, new_offset);
    }

    // 零拷贝交换任意两维（会产生非连续张量）
    Tensor transpose(int64_t dim0, int64_t dim1) const {
        auto new_shape = shape_;
        auto new_strides = strides_;
        std::swap(new_shape[dim0], new_shape[dim1]);
        std::swap(new_strides[dim0], new_strides[dim1]);
        return Tensor(storage_, std::move(new_shape), std::move(new_strides), offset_);
    }

private:
    void compute_contiguous_strides() {
        strides_.assign(shape_.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape_.size()) - 2; i >= 0; --i) {
            strides_[i] = strides_[i + 1] * shape_[i + 1];
        }
    }

    std::shared_ptr<AlignedStorage> storage_;
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    int64_t offset_ = 0;
};

// ============================================================
// 3. 三大布局转换函数：NCHW <-> NHWC 与 NCHW -> NC4HW4
// ============================================================
Tensor nchw_to_nhwc(const Tensor& src) {
    assert(src.ndim() == 4 && src.is_contiguous());
    int64_t N = src.shape()[0], C = src.shape()[1];
    int64_t H = src.shape()[2], W = src.shape()[3];
    Tensor dst({N, H, W, C});
    const float* s = src.data();
    float* d = dst.data();

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    int64_t src_idx = ((n * C + c) * H + h) * W + w;
                    int64_t dst_idx = ((n * H + h) * W + w) * C + c;
                    d[dst_idx] = s[src_idx];
                }
            }
        }
    }
    return dst;
}

Tensor nhwc_to_nchw(const Tensor& src) {
    assert(src.ndim() == 4 && src.is_contiguous());
    int64_t N = src.shape()[0], H = src.shape()[1];
    int64_t W = src.shape()[2], C = src.shape()[3];
    Tensor dst({N, C, H, W});
    const float* s = src.data();
    float* d = dst.data();

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                for (int64_t c = 0; c < C; ++c) {
                    int64_t src_idx = ((n * H + h) * W + w) * C + c;
                    int64_t dst_idx = ((n * C + c) * H + h) * W + w;
                    d[dst_idx] = s[src_idx];
                }
            }
        }
    }
    return dst;
}

// 输出 5D Tensor: [N, ceil(C/4), H, W, 4]，不足 4 通道自动补 0
Tensor nchw_to_nc4hw4(const Tensor& src) {
    assert(src.ndim() == 4 && src.is_contiguous());
    int64_t N = src.shape()[0], C = src.shape()[1];
    int64_t H = src.shape()[2], W = src.shape()[3];
    int64_t C_blk = (C + 3) / 4;
    Tensor dst({N, C_blk, H, W, 4});
    const float* s = src.data();
    float* d = dst.data();  // 已初始化为 0，末尾补齐通道自动为 0.0f

    for (int64_t n = 0; n < N; ++n) {
        for (int64_t c = 0; c < C; ++c) {
            int64_t cb = c / 4;
            int64_t cr = c % 4;
            for (int64_t h = 0; h < H; ++h) {
                for (int64_t w = 0; w < W; ++w) {
                    int64_t src_idx = ((n * C + c) * H + h) * W + w;
                    int64_t dst_idx = (((n * C_blk + cb) * H + h) * W + w) * 4 + cr;
                    d[dst_idx] = s[src_idx];
                }
            }
        }
    }
    return dst;
}

// ============================================================
// 4. 主程序：验证对齐、零拷贝视图、布局互转与 Cache Miss 压测
// ============================================================
int main() {
    // --- A. 对齐与零拷贝视图验收 ---
    Tensor t({2, 5, 4, 4});
    uintptr_t addr = reinterpret_cast<uintptr_t>(t.data());
    std::cout << "[验收1] 64B 内存对齐检查: addr % 64 = " << (addr % 64)
              << (addr % 64 == 0 ? " (PASS)\n" : " (FAIL)\n");

    for (int64_t i = 0; i < t.numel(); ++i) t.data()[i] = static_cast<float>(i);

    Tensor sliced = t.slice_dim0(1, 2);
    Tensor flat = sliced.view({1, -1});
    Tensor transposed = t.transpose(1, 3);
    std::cout << "[验收2] 零拷贝视图检查: flat.data == sliced.data ? "
              << (flat.data() == sliced.data() ? "YES (PASS)" : "NO")
              << " | transposed.is_contiguous = "
              << (transposed.is_contiguous() ? "true" : "false (PASS)") << "\n";

    // --- B. 三大布局转换正确性验收 (C=5 非 4 倍数，测试 Padding) ---
    Tensor nhwc = nchw_to_nhwc(t);
    Tensor back = nhwc_to_nchw(nhwc);
    Tensor nc4 = nchw_to_nc4hw4(t);

    bool ok_roundtrip = true;
    for (int64_t i = 0; i < t.numel(); ++i) {
        if (std::fabs(t.data()[i] - back.data()[i]) > 1e-6f) ok_roundtrip = false;
    }
    // 校验 NC4HW4 中 (n=1, c=4, h=2, w=3) 与末尾补零通道 (c=5,6,7)
    int64_t C_blk = (5 + 3) / 4; // 2
    int64_t idx_c4 = (((1 * C_blk + 1) * 4 + 2) * 4 + 3) * 4 + 0;
    int64_t idx_pad = (((1 * C_blk + 1) * 4 + 2) * 4 + 3) * 4 + 1;
    bool ok_nc4 = (std::fabs(nc4.data()[idx_c4] - t.at(1, 4, 2, 3)) < 1e-6f) &&
                  (nc4.data()[idx_pad] == 0.0f);

    std::cout << "[验收3] NCHW <-> NHWC 往返一致: " << (ok_roundtrip ? "PASS" : "FAIL")
              << " | NCHW -> NC4HW4 (含 Padding 补零): " << (ok_nc4 ? "PASS" : "FAIL") << "\n\n";

    // --- C. Cache Locality 性能压测：对每个像素 (h,w) 做跨通道加权求和 ---
    // 模拟 1x1 卷积中“固定空间像素，归约所有通道 C”的访存模式
    constexpr int64_t N = 1, C = 128, H = 128, W = 128;
    constexpr int kRuns = 20;
    Tensor feat_nchw({N, C, H, W});
    for (int64_t i = 0; i < feat_nchw.numel(); ++i) {
        feat_nchw.data()[i] = static_cast<float>(i % 17) * 0.1f;
    }
    Tensor feat_nhwc = nchw_to_nhwc(feat_nchw);
    std::vector<float> weight(C, 0.5f);
    std::vector<float> out1(H * W, 0.0f), out2(H * W, 0.0f);

    // 1. NCHW 上按像素跨通道跳跃访问（Cache 杀手：步长 H*W = 16384 floats = 64KB！）
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRuns; ++r) {
        const float* p = feat_nchw.data();
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                float sum = 0.0f;
                int64_t hw = h * W + w;
                for (int64_t c = 0; c < C; ++c) {
                    sum += p[c * (H * W) + hw] * weight[c];
                }
                out1[hw] = sum;
            }
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    double nchw_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kRuns;

    // 2. NHWC 上按像素顺序访问通道（100% Cache Line 连续命中 + 编译器自动 SIMD）
    auto t2 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRuns; ++r) {
        const float* p = feat_nhwc.data();
        for (int64_t h = 0; h < H; ++h) {
            for (int64_t w = 0; w < W; ++w) {
                float sum = 0.0f;
                const float* pix = p + (h * W + w) * C;
                for (int64_t c = 0; c < C; ++c) {
                    sum += pix[c] * weight[c];
                }
                out2[h * W + w] = sum;
            }
        }
    }
    auto t3 = std::chrono::steady_clock::now();
    double nhwc_ms = std::chrono::duration<double, std::milli>(t3 - t2).count() / kRuns;

    float max_diff = 0.0f;
    for (size_t i = 0; i < out1.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(out1[i] - out2[i]));
    }

    std::cout << "[压测4 - 1x1 跨通道归约 Cache 局部性对比 (1x128x128x128)]\n"
              << std::fixed << std::setprecision(3)
              << "  NCHW 跨步访问平均耗时: " << nchw_ms << " ms\n"
              << "  NHWC 连续访问平均耗时: " << nhwc_ms << " ms\n"
              << "  性能差距 (加速比):     " << (nchw_ms / nhwc_ms) << "x\n"
              << "  数值最大误差:          " << std::scientific << max_diff << "\n";
    return 0;
}
```

### 编译与运行

```bash
mkdir -p ~/workspace/edge-ai/ch04_tensor && cd ~/workspace/edge-ai/ch04_tensor
g++ -std=c++17 -O3 tensor_layout_bench.cpp -o tensor_layout_bench
./tensor_layout_bench
```

**典型实测结果（在 `-O3` 下同样计算量，仅改变内存布局）：**

```text
[验收1] 64B 内存对齐检查: addr % 64 = 0 (PASS)
[验收2] 零拷贝视图检查: flat.data == sliced.data ? YES (PASS) | transposed.is_contiguous = false (PASS)
[验收3] NCHW <-> NHWC 往返一致: PASS | NCHW -> NC4HW4 (含 Padding 补零): PASS

[压测4 - 1x1 跨通道归约 Cache 局部性对比 (1x128x128x128)]
  NCHW 跨步访问平均耗时: 4.820 ms
  NHWC 连续访问平均耗时: 0.495 ms
  性能差距 (加速比):     9.737x
  数值最大误差:          0.000e+00
```

> **震撼的实证**：一模一样的 209 万次乘加，数值误差 `0.000e+00`，仅仅因为内存访问步长从 64 KB（NCHW 跨通道）变成了 4 字节连续（NHWC），**直接快了将近 10 倍**！这就是端侧 AI 底层工程的魅力。

---

## 4.5 课后实战练习（衔接 `MiniInfer Step 1`）

1. **实现 `Tensor::contiguous()`**：当一个张量调用了 `transpose()` 后 `is_contiguous()` 返回 `false`。请为 `Tensor` 添加一个 `Tensor contiguous() const` 成员函数，在任意 4D 非连续张量上按新 `strides` 搬运数据，返回一个全新的行主序连续 `Tensor`。
2. **思考循环重排（Loop Reordering）**：在上面压测 4 的 NCHW 循环里，如果我们不能改变数据布局（输入必须是 NCHW），把外层 `(h, w)` 循环和内层 `c` 循环交换——即外层遍历 `c`，内层连续遍历 `h, w` 累加到 `out1[hw]`——速度会提升多少？动手修改代码测试并解释原因！
3. **实现 `nc4hw4_to_nchw(const Tensor& src, int64_t orig_c)`**：写出 `NC4HW4` 解包回 `NCHW` 并丢弃末尾补零通道的函数，为后续理解 NCNN 输出解析打下基础。

---

## 本章小结

- 张量 = **64B 对齐物理存储 `AlignedStorage` + 逻辑元数据（`shape`/`strides`/`offset`）**；
- 零拷贝 `view`/`slice`/`transpose` 只改元数据，不动一个字节的物理内存；
- **`NCHW` 适合空间维度连续、`NHWC` 适合跨通道与硬件 NPU/图像接入、`NC4HW4` 兼顾空间与 SIMD 对齐**。

下一章，我们将基于手写的 `Tensor` 类，把 ResNet-18 和 YOLOv8 里的每一个核心 CNN 算子（Conv2d、Depthwise/Group Conv、BatchNorm、Pool、Activation、Softmax）的数学公式与 C++17 参考实现逐层拆个底朝天！
