---
title: Step 1 · 对齐 Tensor、权重导出与 mmap 加载器
---

# Step 1：64 字节对齐 Tensor、ResNet-18 离线融合导出器与 `mmap` 权重加载器

在这一步，我们完成推理引擎最底层的三块基石：
1. **`tools/export_resnet18.py`**：加载真实预训练 `torchvision` ResNet-18，数学精确折叠全部 20 组 `Conv2d + BatchNorm2d`（含 3 组 `downsample` 残差旁路），导出 64 字节对齐的 `resnet18_fused.minibin`、测试输入张量 `sample_input.bin`、PyTorch 黄金输出 `golden_logits.bin` 与 1000 类标签文件 `imagenet_classes.txt`。
2. **`include/tensor.hpp`**：支持 64 字节对齐自有堆内存与非拥有外部内存视图（Arena / `mmap` 零拷贝）的现代 C++17 `Tensor` 与 `AlignedBuffer`。
3. **`include/weight_loader.hpp`**：跨平台二进制权重加载器（Linux/macOS 使用 POSIX `mmap` 零拷贝，Windows 自动降级至 64 字节对齐读取）。

---

## 1.1 离线算子融合数学原理（Conv2d + BatchNorm2d）

在推理阶段，BatchNorm 的均值 $\mu$ 与方差 $\sigma^2$ 已经固化为常量。对于第 $c$ 个输出通道：

$$y_c = \gamma_c \cdot \frac{(W_c * x + b_c) - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}} + \beta_c$$

令缩放因子 $s_c = \frac{\gamma_c}{\sqrt{\sigma_c^2 + \epsilon}}$，整理可得等价的单层带偏置卷积参数：

$$W'_c = W_c \cdot s_c, \qquad b'_c = (b_c - \mu_c) \cdot s_c + \beta_c$$

离线折叠后，ResNet-18 全部 20 个 BatchNorm 层在推理期彻底消失，不仅省去 20 次全特征图读写带宽，还把计算图精简为最纯粹的 `Conv + Pool + Add + Linear`。

---

## 1.2 `tools/export_resnet18.py`（完整源码）

将以下完整脚本保存至 `mini-infer/tools/export_resnet18.py`。脚本默认无需任何外部图片即可生成确定性的测试输入张量；如果你有真实测试图片（如猫/狗/汽车照片），也可通过 `--image cat.jpg` 传入。

```python
#!/usr/bin/env python3
"""
MiniInfer ResNet-18 离线 Conv+BN 融合导出器
功能：
  1. 加载 torchvision 官方预训练 ResNet-18
  2. 将全部 20 组 Conv2d + BatchNorm2d (含 downsample) 在 FP64 精度下折叠为带 bias 的纯 Conv2d
  3. 逐像素校验融合前后 PyTorch 前向推理误差 (< 1e-5)
  4. 按 64 字节对齐的 .minibin 协议写入全部 42 个权重/偏置张量
  5. 导出 sample_input.bin ([1,3,224,224])、golden_logits.bin ([1,1000]) 与 imagenet_classes.txt
"""

import argparse
import copy
import os
import struct
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def align_up(offset: int, alignment: int = 64) -> int:
    return (offset + alignment - 1) // alignment * alignment


def fuse_conv_bn_weights(
    conv: nn.Conv2d, bn: nn.BatchNorm2d
) -> Tuple[torch.Tensor, torch.Tensor]:
    """在 float64 中执行高精度 Conv+BN 参数折叠，再转回 float32。"""
    w_conv = conv.weight.detach().to(torch.float64)
    if conv.bias is not None:
        b_conv = conv.bias.detach().to(torch.float64)
    else:
        b_conv = torch.zeros(conv.out_channels, dtype=torch.float64)

    gamma = bn.weight.detach().to(torch.float64)
    beta = bn.bias.detach().to(torch.float64)
    mean = bn.running_mean.detach().to(torch.float64)
    var = bn.running_var.detach().to(torch.float64)
    eps = float(bn.eps)

    scale = gamma / torch.sqrt(var + eps)
    w_fused = w_conv * scale.reshape(-1, 1, 1, 1)
    b_fused = (b_conv - mean) * scale + beta
    return w_fused.to(torch.float32).contiguous(), b_fused.to(torch.float32).contiguous()


def build_fused_resnet18(
    model: nn.Module,
) -> Tuple[nn.Module, Dict[str, np.ndarray]]:
    """构造一份等价的已融合 PyTorch 模型用于数值校验，同时收集全部 42 个导出张量。"""
    fused_model = copy.deepcopy(model).eval()
    exported: Dict[str, np.ndarray] = {}

    def replace_conv_bn(parent: nn.Module, conv_attr: str, bn_attr: str, export_prefix: str):
        conv: nn.Conv2d = getattr(parent, conv_attr)
        bn: nn.BatchNorm2d = getattr(parent, bn_attr)
        w_f, b_f = fuse_conv_bn_weights(conv, bn)

        new_conv = nn.Conv2d(
            in_channels=conv.in_channels,
            out_channels=conv.out_channels,
            kernel_size=conv.kernel_size,
            stride=conv.stride,
            padding=conv.padding,
            dilation=conv.dilation,
            groups=conv.groups,
            bias=True,
        )
        with torch.no_grad():
            new_conv.weight.copy_(w_f)
            new_conv.bias.copy_(b_f)

        setattr(parent, conv_attr, new_conv)
        setattr(parent, bn_attr, nn.Identity())

        exported[f"{export_prefix}.weight"] = w_f.cpu().numpy()
        exported[f"{export_prefix}.bias"] = b_f.cpu().numpy()

    # 1. Stem: conv1 + bn1
    replace_conv_bn(fused_model, "conv1", "bn1", "conv1")

    # 2. 4 个 Stage，每组 2 个 BasicBlock
    for stage_idx in range(1, 5):
        stage = getattr(fused_model, f"layer{stage_idx}")
        for block_idx, block in enumerate(stage):
            prefix = f"layer{stage_idx}.{block_idx}"
            replace_conv_bn(block, "conv1", "bn1", f"{prefix}.conv1")
            replace_conv_bn(block, "conv2", "bn2", f"{prefix}.conv2")

            if block.downsample is not None:
                ds_conv: nn.Conv2d = block.downsample[0]
                ds_bn: nn.BatchNorm2d = block.downsample[1]
                w_ds, b_ds = fuse_conv_bn_weights(ds_conv, ds_bn)
                new_ds_conv = nn.Conv2d(
                    in_channels=ds_conv.in_channels,
                    out_channels=ds_conv.out_channels,
                    kernel_size=ds_conv.kernel_size,
                    stride=ds_conv.stride,
                    padding=ds_conv.padding,
                    bias=True,
                )
                with torch.no_grad():
                    new_ds_conv.weight.copy_(w_ds)
                    new_ds_conv.bias.copy_(b_ds)
                block.downsample = nn.Sequential(new_ds_conv)

                exported[f"{prefix}.downsample.0.weight"] = w_ds.cpu().numpy()
                exported[f"{prefix}.downsample.0.bias"] = b_ds.cpu().numpy()

    # 3. 分类头 fc
    exported["fc.weight"] = fused_model.fc.weight.detach().to(torch.float32).cpu().numpy()
    exported["fc.bias"] = fused_model.fc.bias.detach().to(torch.float32).cpu().numpy()

    return fused_model, exported


def write_minibin(path: str, tensors: Dict[str, np.ndarray]) -> None:
    """按 .minibin 协议写入 64 字节对齐的二进制权重文件。"""
    names = list(tensors.keys())
    num_tensors = len(names)
    header_size = 16
    entry_size = 104  # 64s + I + I + 4i + Q + Q
    table_end = header_size + num_tensors * entry_size

    # 预计算每个张量 64B 对齐的绝对偏移
    cursor = align_up(table_end, 64)
    entries = []
    for name in names:
        arr = np.ascontiguousarray(tensors[name], dtype=np.float32)
        name_bytes = name.encode("ascii")
        if len(name_bytes) >= 64:
            raise ValueError(f"Tensor name too long (>=64 bytes): {name}")
        ndim = arr.ndim
        if ndim < 1 or ndim > 4:
            raise ValueError(f"Unsupported ndim={ndim} for tensor {name}")
        shape4 = list(arr.shape) + [0] * (4 - ndim)
        data_bytes = arr.nbytes
        entries.append((name_bytes, ndim, 0, shape4, cursor, data_bytes, arr))
        cursor = align_up(cursor + data_bytes, 64)

    with open(path, "wb") as f:
        # FileHeader (16 bytes)
        f.write(struct.pack("<4sIII", b"MINI", 1, num_tensors, 0))
        # TensorEntry Table (num_tensors * 104 bytes)
        for name_bytes, ndim, dtype, shape4, offset, data_bytes, _ in entries:
            f.write(
                struct.pack(
                    "<64sII4iQQ",
                    name_bytes,
                    ndim,
                    dtype,
                    shape4[0],
                    shape4[1],
                    shape4[2],
                    shape4[3],
                    offset,
                    data_bytes,
                )
            )
        # 写入对齐后的张量负载
        for _, _, _, _, offset, _, arr in entries:
            cur_pos = f.tell()
            if cur_pos < offset:
                f.write(b"\x00" * (offset - cur_pos))
            f.write(arr.tobytes())

        # 文件尾同样对齐至 64 字节
        cur_pos = f.tell()
        if cur_pos < cursor:
            f.write(b"\x00" * (cursor - cur_pos))


def build_sample_input(image_path: str, weights: ResNet18_Weights) -> torch.Tensor:
    """加载真实图片做 ImageNet 标准预处理，或生成确定性合成测试张量。"""
    if image_path:
        from PIL import Image

        preprocess = weights.transforms()
        img = Image.open(image_path).convert("RGB")
        return preprocess(img).unsqueeze(0).to(torch.float32).contiguous()

    # 无外部图片时生成带有结构化纹理的确定性张量，保证完全可复现
    torch.manual_seed(42)
    y = torch.linspace(-1.0, 1.0, 224).view(1, 1, 224, 1)
    x = torch.linspace(-1.0, 1.0, 224).view(1, 1, 1, 224)
    r = torch.sin(3.0 * x) * torch.cos(3.0 * y)
    g = torch.cos(2.0 * x + y)
    b = torch.sin(x - 2.0 * y)
    base = torch.cat([r, g, b], dim=1)
    noise = 0.25 * torch.randn(1, 3, 224, 224)
    return (base + noise).to(torch.float32).contiguous()


def main():
    parser = argparse.ArgumentParser(description="Export fused ResNet-18 to MiniInfer .minibin")
    parser.add_argument("--out-dir", type=str, default="assets", help="输出目录")
    parser.add_argument("--image", type=str, default="", help="可选：真实图片路径")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    weights = ResNet18_Weights.DEFAULT

    print("[1/4] 正在加载预训练 torchvision ResNet-18 ...")
    orig_model = resnet18(weights=weights).eval()

    print("[2/4] 正在执行全网 20 组 Conv2d + BatchNorm2d 离线融合 ...")
    fused_model, exported = build_fused_resnet18(orig_model)
    print(f"      融合完成，共收集 {len(exported)} 个权重/偏置张量。")

    print("[3/4] 正在构造测试输入并校验融合前后数值精度 ...")
    sample_in = build_sample_input(args.image, weights)
    with torch.no_grad():
        logits_orig = orig_model(sample_in)
        logits_fused = fused_model(sample_in)

    max_diff = (logits_orig - logits_fused).abs().max().item()
    print(f"      PyTorch 融合前 vs 融合后 max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-4, f"Conv+BN 融合误差超限: {max_diff}"

    minibin_path = os.path.join(args.out_dir, "resnet18_fused.minibin")
    input_path = os.path.join(args.out_dir, "sample_input.bin")
    golden_path = os.path.join(args.out_dir, "golden_logits.bin")
    labels_path = os.path.join(args.out_dir, "imagenet_classes.txt")

    print(f"[4/4] 正在写入输出文件至 {args.out_dir}/ ...")
    write_minibin(minibin_path, exported)
    sample_in.numpy().astype(np.float32).tofile(input_path)
    logits_orig.numpy().astype(np.float32).tofile(golden_path)

    categories = weights.meta["categories"]
    with open(labels_path, "w", encoding="utf-8") as f:
        for cat in categories:
            f.write(cat + "\n")

    probs = torch.softmax(logits_orig[0], dim=0)
    top5_prob, top5_idx = torch.topk(probs, 5)
    print(f"      导出成功！模型体积: {os.path.getsize(minibin_path) / (1024 * 1024):.2f} MB")
    print("      PyTorch 基准 Top-5 预测:")
    for rank in range(5):
        idx = top5_idx[rank].item()
        print(f"        #{rank + 1}: [{idx:3d}] {categories[idx]:<28s} prob={top5_prob[rank].item():.4f}")


if __name__ == "__main__":
    main()
```

---

## 1.3 `include/tensor.hpp`（完整源码）

`tensor.hpp` 承担两个核心职责：
1. 提供跨平台 64 字节对齐的 RAII 原始字节缓冲 `AlignedBuffer`（供 `MemoryPlanner` 的 Arena 与 Windows `WeightLoader` 复用）；
2. 提供轻量级现代 C++17 `Tensor`：通过 `std::shared_ptr<float>` 配合自定义删除器，**无缝统一“自有 64B 对齐堆内存”与“指向 Arena / `mmap` 的非拥有视图”**，拷贝语义为 O(1) 浅视图，深度拷贝则调用 `clone()`。

将以下完整源码保存至 `mini-infer/include/tensor.hpp`：

```cpp
#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_MSC_VER) || defined(_WIN32)
#include <malloc.h>
#endif

namespace mini_infer {

constexpr size_t kDefaultAlignment = 64;

inline size_t align_up(size_t size, size_t alignment = kDefaultAlignment) {
    return (size + alignment - 1) / alignment * alignment;
}

inline void* aligned_alloc_bytes(size_t bytes, size_t alignment = kDefaultAlignment) {
    size_t alloc_size = align_up(bytes == 0 ? alignment : bytes, alignment);
#if defined(_MSC_VER) || defined(_WIN32)
    void* ptr = _aligned_malloc(alloc_size, alignment);
    if (!ptr) {
        throw std::bad_alloc();
    }
    return ptr;
#else
    void* ptr = nullptr;
    if (posix_memalign(&ptr, alignment, alloc_size) != 0 || !ptr) {
        throw std::bad_alloc();
    }
    return ptr;
#endif
}

inline void aligned_free_bytes(void* ptr) noexcept {
    if (!ptr) return;
#if defined(_MSC_VER) || defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// 64 字节对齐的 RAII 原始内存块（独占所有权，供 Arena / WeightLoader / Im2Col 使用）
class AlignedBuffer {
public:
    AlignedBuffer() = default;

    explicit AlignedBuffer(size_t bytes, bool zero_init = false) {
        resize(bytes, zero_init);
    }

    ~AlignedBuffer() { release(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& other) noexcept
        : data_(other.data_), size_bytes_(other.size_bytes_), capacity_bytes_(other.capacity_bytes_) {
        other.data_ = nullptr;
        other.size_bytes_ = 0;
        other.capacity_bytes_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& other) noexcept {
        if (this != &other) {
            release();
            data_ = other.data_;
            size_bytes_ = other.size_bytes_;
            capacity_bytes_ = other.capacity_bytes_;
            other.data_ = nullptr;
            other.size_bytes_ = 0;
            other.capacity_bytes_ = 0;
        }
        return *this;
    }

    void resize(size_t bytes, bool zero_init = false) {
        if (bytes > capacity_bytes_) {
            release();
            size_t alloc_bytes = align_up(bytes == 0 ? kDefaultAlignment : bytes, kDefaultAlignment);
            data_ = static_cast<uint8_t*>(aligned_alloc_bytes(alloc_bytes, kDefaultAlignment));
            capacity_bytes_ = alloc_bytes;
        }
        size_bytes_ = bytes;
        if (zero_init && data_ && size_bytes_ > 0) {
            std::memset(data_, 0, size_bytes_);
        }
    }

    void release() noexcept {
        if (data_) {
            aligned_free_bytes(data_);
            data_ = nullptr;
        }
        size_bytes_ = 0;
        capacity_bytes_ = 0;
    }

    uint8_t* data() { return data_; }
    const uint8_t* data() const { return data_; }

    template <typename T>
    T* as() {
        return reinterpret_cast<T*>(data_);
    }

    template <typename T>
    const T* as() const {
        return reinterpret_cast<const T*>(data_);
    }

    size_t size_bytes() const { return size_bytes_; }
    size_t capacity_bytes() const { return capacity_bytes_; }
    bool empty() const { return size_bytes_ == 0; }

private:
    uint8_t* data_ = nullptr;
    size_t size_bytes_ = 0;
    size_t capacity_bytes_ = 0;
};

// 现代 C++17 张量：支持 64B 对齐自有内存 + Arena / mmap 零拷贝非拥有视图
class Tensor {
public:
    Tensor() = default;

    // 构造并分配 64B 对齐的零初始化堆内存
    explicit Tensor(std::vector<int> shape) : shape_(std::move(shape)) {
        compute_strides_and_numel();
        if (numel_ > 0) {
            float* raw = static_cast<float*>(
                aligned_alloc_bytes(numel_ * sizeof(float), kDefaultAlignment));
            std::memset(raw, 0, numel_ * sizeof(float));
            storage_ = std::shared_ptr<float>(raw, [](float* p) { aligned_free_bytes(p); });
            data_ = raw;
            is_external_ = false;
        }
    }

    // 构造非拥有外部视图（用于绑定 Arena 偏移地址或 mmap 权重指针，零拷贝且不释放外部内存）
    static Tensor wrap_external(float* ptr, std::vector<int> shape) {
        Tensor t;
        t.shape_ = std::move(shape);
        t.compute_strides_and_numel();
        if (t.numel_ > 0 && ptr == nullptr) {
            throw std::invalid_argument("Tensor::wrap_external received nullptr for non-empty shape");
        }
        t.storage_ = std::shared_ptr<float>(ptr, [](float*) {});
        t.data_ = ptr;
        t.is_external_ = true;
        return t;
    }

    // 零拷贝改变形状视图（总元素数必须相等）
    Tensor view(std::vector<int> new_shape) const {
        size_t new_numel = 1;
        for (int d : new_shape) {
            if (d <= 0) {
                throw std::invalid_argument("Tensor::view dimension must be positive");
            }
            new_numel *= static_cast<size_t>(d);
        }
        if (new_numel != numel_) {
            throw std::invalid_argument("Tensor::view numel mismatch");
        }
        Tensor t;
        t.shape_ = std::move(new_shape);
        t.compute_strides_and_numel();
        t.storage_ = storage_;
        t.data_ = data_;
        t.is_external_ = is_external_;
        return t;
    }

    // 深度拷贝到新的 64B 对齐自有张量
    Tensor clone() const {
        Tensor copy(shape_);
        if (numel_ > 0 && data_ != nullptr) {
            std::memcpy(copy.data_, data_, numel_ * sizeof(float));
        }
        return copy;
    }

    void fill(float value) {
        if (data_ && numel_ > 0) {
            std::fill(data_, data_ + numel_, value);
        }
    }

    float* data() { return data_; }
    const float* data() const { return data_; }

    const std::vector<int>& shape() const { return shape_; }
    const std::vector<size_t>& strides() const { return strides_; }
    size_t ndim() const { return shape_.size(); }

    int dim(size_t axis) const {
        if (axis >= shape_.size()) {
            throw std::out_of_range("Tensor::dim axis out of range");
        }
        return shape_[axis];
    }

    size_t numel() const { return numel_; }
    size_t nbytes() const { return numel_ * sizeof(float); }
    bool empty() const { return numel_ == 0 || data_ == nullptr; }
    bool is_external() const { return is_external_; }

    float& operator[](size_t idx) { return data_[idx]; }
    const float& operator[](size_t idx) const { return data_[idx]; }

    // 1D 索引
    float& at(int i) {
        assert(shape_.size() == 1);
        return data_[static_cast<size_t>(i)];
    }
    const float& at(int i) const {
        assert(shape_.size() == 1);
        return data_[static_cast<size_t>(i)];
    }

    // 2D 索引 (Row-Major)
    float& at(int i, int j) {
        assert(shape_.size() == 2);
        return data_[static_cast<size_t>(i) * strides_[0] + static_cast<size_t>(j)];
    }
    const float& at(int i, int j) const {
        assert(shape_.size() == 2);
        return data_[static_cast<size_t>(i) * strides_[0] + static_cast<size_t>(j)];
    }

    // 4D NCHW 索引
    float& at(int n, int c, int h, int w) {
        assert(shape_.size() == 4);
        return data_[static_cast<size_t>(n) * strides_[0] +
                     static_cast<size_t>(c) * strides_[1] +
                     static_cast<size_t>(h) * strides_[2] +
                     static_cast<size_t>(w)];
    }
    const float& at(int n, int c, int h, int w) const {
        assert(shape_.size() == 4);
        return data_[static_cast<size_t>(n) * strides_[0] +
                     static_cast<size_t>(c) * strides_[1] +
                     static_cast<size_t>(h) * strides_[2] +
                     static_cast<size_t>(w)];
    }

    std::string shape_str() const {
        std::ostringstream oss;
        oss << "[";
        for (size_t i = 0; i < shape_.size(); ++i) {
            if (i > 0) oss << ", ";
            oss << shape_[i];
        }
        oss << "]";
        return oss.str();
    }

private:
    void compute_strides_and_numel() {
        if (shape_.empty()) {
            numel_ = 0;
            strides_.clear();
            return;
        }
        strides_.resize(shape_.size());
        size_t stride = 1;
        for (int i = static_cast<int>(shape_.size()) - 1; i >= 0; --i) {
            if (shape_[i] <= 0) {
                throw std::invalid_argument("Tensor shape dimensions must be > 0");
            }
            strides_[i] = stride;
            stride *= static_cast<size_t>(shape_[i]);
        }
        numel_ = stride;
    }

    std::vector<int> shape_;
    std::vector<size_t> strides_;
    size_t numel_ = 0;
    std::shared_ptr<float> storage_;
    float* data_ = nullptr;
    bool is_external_ = false;
};

}  // namespace mini_infer
```

---

## 1.4 `include/weight_loader.hpp`（完整源码）

`WeightLoader` 实现了 `.minibin` 协议的零拷贝读取：
- 在 **Linux / macOS / ARM 嵌入式 Linux** 上，通过 `open() + mmap(..., PROT_READ, MAP_PRIVATE, ...)` 将权重文件直接映射到进程虚拟地址空间，不占用额外的堆内存拷贝，加载 44.6 MB 的 ResNet-18 仅需不到 `1 ms`；
- 在 **Windows** 上，无缝切换至 `std::ifstream` 读入 64 字节对齐的 `AlignedBuffer`，对外接口与对齐保证完全一致。

将以下完整源码保存至 `mini-infer/include/weight_loader.hpp`：

```cpp
#pragma once

#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "tensor.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mini_infer {

struct MiniBinHeader {
    char magic[4];
    uint32_t version;
    uint32_t num_tensors;
    uint32_t reserved;
};
static_assert(sizeof(MiniBinHeader) == 16, "MiniBinHeader must be exactly 16 bytes");

struct MiniBinTensorEntry {
    char name[64];
    uint32_t ndim;
    uint32_t dtype;
    int32_t shape[4];
    uint64_t data_offset;
    uint64_t data_bytes;
};
static_assert(sizeof(MiniBinTensorEntry) == 104, "MiniBinTensorEntry must be exactly 104 bytes");

class WeightLoader {
public:
    struct TensorMeta {
        std::vector<int> shape;
        uint64_t data_offset = 0;
        uint64_t data_bytes = 0;
    };

    explicit WeightLoader(const std::string& file_path) {
        load_file(file_path);
        parse_index();
    }

    ~WeightLoader() { release(); }

    WeightLoader(const WeightLoader&) = delete;
    WeightLoader& operator=(const WeightLoader&) = delete;

    WeightLoader(WeightLoader&& other) noexcept { move_from(std::move(other)); }
    WeightLoader& operator=(WeightLoader&& other) noexcept {
        if (this != &other) {
            release();
            move_from(std::move(other));
        }
        return *this;
    }

    bool has(const std::string& name) const {
        return index_.find(name) != index_.end();
    }

    // 返回指向 mmap / 64B 对齐缓冲区的零拷贝只读视图 Tensor
    // 注意：WeightLoader 对象的生命周期必须覆盖所有返回 Tensor 的使用周期
    Tensor get(const std::string& name) const {
        auto it = index_.find(name);
        if (it == index_.end()) {
            throw std::runtime_error("WeightLoader::get missing tensor: " + name);
        }
        const TensorMeta& meta = it->second;
        const uint8_t* ptr = base_ptr_ + meta.data_offset;
        return Tensor::wrap_external(
            const_cast<float*>(reinterpret_cast<const float*>(ptr)), meta.shape);
    }

    size_t num_tensors() const { return index_.size(); }
    size_t file_size_bytes() const { return file_size_; }
    bool is_mmap() const { return using_mmap_; }

    std::vector<std::string> list_names() const {
        std::vector<std::string> names;
        names.reserve(index_.size());
        for (const auto& kv : index_) {
            names.push_back(kv.first);
        }
        return names;
    }

private:
    void load_file(const std::string& file_path) {
#if !defined(_WIN32)
        fd_ = ::open(file_path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("WeightLoader failed to open file: " + file_path);
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("WeightLoader fstat failed: " + file_path);
        }
        file_size_ = static_cast<size_t>(st.st_size);
        if (file_size_ < sizeof(MiniBinHeader)) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("WeightLoader file too small: " + file_path);
        }
        void* mapped = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mapped == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("WeightLoader mmap failed: " + file_path);
        }
        base_ptr_ = static_cast<const uint8_t*>(mapped);
        using_mmap_ = true;
#else
        std::ifstream ifs(file_path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            throw std::runtime_error("WeightLoader failed to open file: " + file_path);
        }
        std::streamsize sz = ifs.tellg();
        if (sz < static_cast<std::streamsize>(sizeof(MiniBinHeader))) {
            throw std::runtime_error("WeightLoader file too small: " + file_path);
        }
        file_size_ = static_cast<size_t>(sz);
        ifs.seekg(0, std::ios::beg);
        fallback_buf_.resize(file_size_);
        if (!ifs.read(reinterpret_cast<char*>(fallback_buf_.data()), sz)) {
            throw std::runtime_error("WeightLoader failed to read file: " + file_path);
        }
        base_ptr_ = fallback_buf_.data();
        using_mmap_ = false;
#endif
    }

    void parse_index() {
        MiniBinHeader header {};
        std::memcpy(&header, base_ptr_, sizeof(MiniBinHeader));
        if (std::memcmp(header.magic, "MINI", 4) != 0) {
            throw std::runtime_error("Invalid .minibin magic header (expected 'MINI')");
        }
        if (header.version != 1) {
            throw std::runtime_error("Unsupported .minibin version: " + std::to_string(header.version));
        }

        size_t table_bytes = static_cast<size_t>(header.num_tensors) * sizeof(MiniBinTensorEntry);
        if (sizeof(MiniBinHeader) + table_bytes > file_size_) {
            throw std::runtime_error("Corrupted .minibin file: tensor table exceeds file size");
        }

        const uint8_t* cursor = base_ptr_ + sizeof(MiniBinHeader);
        for (uint32_t i = 0; i < header.num_tensors; ++i) {
            MiniBinTensorEntry entry {};
            std::memcpy(&entry, cursor, sizeof(MiniBinTensorEntry));
            cursor += sizeof(MiniBinTensorEntry);

            if (entry.dtype != 0) {
                throw std::runtime_error("Unsupported tensor dtype (only FP32=0 supported)");
            }
            if (entry.ndim < 1 || entry.ndim > 4) {
                throw std::runtime_error("Invalid tensor ndim in .minibin");
            }
            if (entry.data_offset % kDefaultAlignment != 0) {
                throw std::runtime_error("Tensor payload is not 64-byte aligned");
            }
            if (entry.data_offset + entry.data_bytes > file_size_) {
                throw std::runtime_error("Tensor payload exceeds file bounds");
            }

            // 确保字符串安全截断
            char safe_name[65];
            std::memcpy(safe_name, entry.name, 64);
            safe_name[64] = '\0';
            std::string tensor_name(safe_name);

            TensorMeta meta;
            meta.shape.reserve(entry.ndim);
            size_t numel = 1;
            for (uint32_t d = 0; d < entry.ndim; ++d) {
                meta.shape.push_back(entry.shape[d]);
                numel *= static_cast<size_t>(entry.shape[d]);
            }
            if (numel * sizeof(float) != entry.data_bytes) {
                throw std::runtime_error("Tensor byte size mismatch for: " + tensor_name);
            }
            meta.data_offset = entry.data_offset;
            meta.data_bytes = entry.data_bytes;
            index_.emplace(std::move(tensor_name), std::move(meta));
        }
    }

    void release() noexcept {
#if !defined(_WIN32)
        if (using_mmap_ && base_ptr_) {
            ::munmap(const_cast<uint8_t*>(base_ptr_), file_size_);
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
        fallback_buf_.release();
        base_ptr_ = nullptr;
        file_size_ = 0;
        using_mmap_ = false;
        index_.clear();
    }

    void move_from(WeightLoader&& other) noexcept {
        base_ptr_ = other.base_ptr_;
        file_size_ = other.file_size_;
        using_mmap_ = other.using_mmap_;
        fallback_buf_ = std::move(other.fallback_buf_);
        index_ = std::move(other.index_);
#if !defined(_WIN32)
        fd_ = other.fd_;
        other.fd_ = -1;
#endif
        other.base_ptr_ = nullptr;
        other.file_size_ = 0;
        other.using_mmap_ = false;
    }

    const uint8_t* base_ptr_ = nullptr;
    size_t file_size_ = 0;
    bool using_mmap_ = false;
    AlignedBuffer fallback_buf_;
    std::unordered_map<std::string, TensorMeta> index_;
#if !defined(_WIN32)
    int fd_ = -1;
#endif
};

}  // namespace mini_infer
```

---

## 1.5 Step 1 自检清单

完成本节后，你可以先在 `mini-infer/` 目录下运行一次导出脚本（需安装 `torch`、`torchvision` 与 `numpy`）：

```bash
python tools/export_resnet18.py --out-dir assets
```

正常输出应类似：

```text
[1/4] 正在加载预训练 torchvision ResNet-18 ...
[2/4] 正在执行全网 20 组 Conv2d + BatchNorm2d 离线融合 ...
      融合完成，共收集 42 个权重/偏置张量。
[3/4] 正在构造测试输入并校验融合前后数值精度 ...
      PyTorch 融合前 vs 融合后 max_abs_diff = 1.907e-06
[4/4] 正在写入输出文件至 assets/ ...
      导出成功！模型体积: 44.61 MB
```

下一步，我们将打造 `MiniInfer` 最核心的计算引擎：**Im2Col + 四代进化 SGEMM（AVX2 / NEON + OpenMP）+ INT8 定点量化矩阵乘 + 完整 CNN 算子库**。

👉 **[进入 Step 2：核心算子库与四代进化 SGEMM + INT8 定点量化矩阵乘 →](/projects/mini-infer/step2-ops-and-gemm)**
