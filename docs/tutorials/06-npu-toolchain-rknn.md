# 第 06 章：国产 NPU 芯片架构与 RKNN 板端零拷贝实战

> **本章核心目标**：国内智能硬件、机器人、车载与边缘网关岗位中，超过 70% 都会接触国产 SoC/NPU（瑞芯微 RK3588/RK3576、地平线征程、华为昇腾、爱芯元智等）。本章以生态最普及的 **RK3588（6 TOPS 三核 NPU）** 为样板，打通 **“PC 端交叉量化转换 → 板端 C++ Zero-Copy 零拷贝推理 → 算子回退排障”** 全链路，一套心法通吃所有国产芯片 SDK！

---

## 一、 一通百通：所有国产 NPU 工具链的“标准两段式”范式

不管你以后入职的公司用的是瑞芯微 `RKNN`、高通 `QNN`、地平线 `OpenExplorer` 还是华为昇腾 `CANN (ATC)`，它们的工作流 **100% 遵循完全相同的两段式架构**：

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">HOST PC · x86 Ubuntu</div>
    <div class="step-title">离线模型编译转换器</div>
    <div class="step-desc">Python 环境运行（如 rknn-toolkit2）：读取 ONNX + 校准图片集 → 图融合 → INT8 定点化 → SRAM 分块排布 → 生成私有二进制模型（.rknn / .om / .bin）。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">TARGET BOARD · ARM64 SoC</div>
    <div class="step-title">板端轻量 C/C++ Runtime</div>
    <div class="step-desc">板卡上绝不装臃肿的 Python/PyTorch！仅链接几 MB 的 librockchip_rknnrt.so，通过纯 C/C++ API 与内核 NPU 驱动经 DMA 零拷贝交互。</div>
  </div>
</div>

---

## 二、 PC 端：使用 `rknn-toolkit2` 将 ONNX 编译为 INT8 `.rknn`

注意一个关键工程细节：**把图像均值方差归一化（Mean / Std）直接配置进 NPU 转换脚本里**！这样上板推理时，直接把原始 `uint8 [0~255]` 图像字节喂给 NPU 硬件即可，NPU 输入引擎会在读取 DMA 数据流的同时用硬件电路顺带把减均值除方差做完，白省好几毫秒的 CPU 浮点转换耗时！

```python
# build_rknn_int8.py (在 x86 Ubuntu 开发机上运行)
from rknn.api import RKNN

def convert_onnx_to_rknn(onnx_path: str, calib_txt: str, out_rknn: str):
    rknn = RKNN(verbose=False)

    # 1. 配置目标芯片型号与硬件内置归一化 (RGB 0~255 -> 减 0 除 255)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="rk3588",
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="kl_divergence", # 启用第04章讲的 KL 散度抗离群点校准
        optimization_level=3,
    )

    # 2. 加载静态 Shape ONNX 模型
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        raise RuntimeError("Load ONNX failed!")

    # 3. 执行离线图优化与 INT8 PTQ 校准 (calib_txt 每行存一张真实场景校准图路径)
    ret = rknn.build(do_quantization=True, dataset=calib_txt)
    if ret != 0:
        raise RuntimeError("Build RKNN failed!")

    # 4. 导出板端二进制模型
    rknn.export_rknn(out_rknn)

    # 5. 连板性能剖析：通过 ADB/SSH 连上开发板可直接打印逐层耗时与算子回退报告！
    # rknn.init_runtime(target="rk3588", perf_debug=True, eval_mem=True)
    # rknn.eval_perf()
    rknn.release()
    print(f"[Success] Exported INT8 NPU model to {out_rknn}")

if __name__ == "__main__":
    convert_onnx_to_rknn("yolov8n_cut.onnx", "calibration_200.txt", "yolov8n_rk3588_int8.rknn")
```

---

## 三、 板端王牌：普通 `rknn_inputs_set` vs **DMA 零拷贝（Zero-Copy）C++ API**

90% 的网上入门教程都在教 `rknn_inputs_set`——每次推理都要把用户态内存里的图片往内核 NPU 驱动缓冲区里做一次 `memcpy`（1080P 图像加上多输出张量来回拷贝就要白白浪费 2~4 ms 和宝贵的总线带宽）。

**资深端侧工程师必用 `rknn_create_mem` + `rknn_set_io_mem` 零拷贝接口**：直接让 NPU 驱动分配一块物理连续（或 IOMMU 映射）的 DMA 缓冲区映射回用户态指针，RGA 硬件缩放结果直接写进这块物理地址，NPU 原地开算，**全程 0 次 `memcpy`**！

```cpp
// rknn_zero_copy_engine.hpp
#pragma once
#include "rknn_api.h"
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

class RknnZeroCopyEngine {
public:
    explicit RknnZeroCopyEngine(const std::string& model_path, rknn_core_mask core_mask = RKNN_NPU_CORE_0) {
        // 1. 读取 .rknn 模型并初始化上下文
        std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
        if (!ifs) throw std::runtime_error("Cannot open rknn file: " + model_path);
        size_t model_size = ifs.tellg();
        std::vector<uint8_t> model_buf(model_size);
        ifs.seekg(0);
        ifs.read(reinterpret_cast<char*>(model_buf.data()), model_size);

        if (rknn_init(&ctx_, model_buf.data(), model_size, 0, nullptr) < 0) {
            throw std::runtime_error("rknn_init failed!");
        }

        // 2. 绑定指定 NPU 核心（RK3588 拥有 Core 0 / Core 1 / Core 2 三个独立 2-TOPS 核心，可多实例并行或三核联动 RKNN_NPU_CORE_0_1_2）
        rknn_set_core_mask(ctx_, core_mask);

        // 3. 查询输入输出张量个数与属性
        rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));

        std::memset(&in_attr_, 0, sizeof(in_attr_));
        in_attr_.index = 0;
        rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &in_attr_, sizeof(in_attr_));

        // 零拷贝关键：输入直接传 UINT8 NHWC，把归一化与量化交给 NPU 硬件前端！
        in_attr_.type = RKNN_TENSOR_UINT8;
        in_attr_.fmt  = RKNN_TENSOR_NHWC;
        in_mem_ = rknn_create_mem(ctx_, in_attr_.size_with_stride);
        rknn_set_io_mem(ctx_, in_mem_, &in_attr_);

        // 4. 为所有输出张量预分配 DMA 零拷贝内存
        out_attrs_.resize(io_num_.n_output);
        out_mems_.resize(io_num_.n_output, nullptr);
        for (uint32_t i = 0; i < io_num_.n_output; ++i) {
            std::memset(&out_attrs_[i], 0, sizeof(rknn_tensor_attr));
            out_attrs_[i].index = i;
            rknn_query(ctx_, RKNN_QUERY_NATIVE_OUTPUT_ATTR, &out_attrs_[i], sizeof(rknn_tensor_attr));
            out_mems_[i] = rknn_create_mem(ctx_, out_attrs_[i].size_with_stride);
            rknn_set_io_mem(ctx_, out_mems_[i], &out_attrs_[i]);
        }
    }

    ~RknnZeroCopyEngine() {
        if (in_mem_) rknn_destroy_mem(ctx_, in_mem_);
        for (auto* m : out_mems_) {
            if (m) rknn_destroy_mem(ctx_, m);
        }
        if (ctx_) rknn_destroy(ctx_);
    }

    // 直接获取输入 DMA 缓冲区的虚拟地址（或 fd 传给 RGA 硬件直接写入！）
    uint8_t* input_dma_virt_addr() const {
        return static_cast<uint8_t*>(in_mem_->virt_addr);
    }
    int input_dma_fd() const { return in_mem_->fd; }

    void run_sync() {
        // 若由 CPU 写入过 virt_addr，调用 rknn_mem_sync 刷新 Cache 到物理内存（RGA 硬写 fd 则无需此步）
        rknn_mem_sync(ctx_, in_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);

        if (rknn_run(ctx_, nullptr) < 0) {
            throw std::runtime_error("rknn_run execution failed");
        }

        for (auto* m : out_mems_) {
            rknn_mem_sync(ctx_, m, RKNN_MEMORY_SYNC_FROM_DEVICE);
        }
    }

    const int8_t* output_int8_ptr(size_t idx) const {
        return static_cast<const int8_t*>(out_mems_.at(idx)->virt_addr);
    }
    const rknn_tensor_attr& output_attr(size_t idx) const { return out_attrs_.at(idx); }

private:
    rknn_context ctx_{0};
    rknn_input_output_num io_num_{};
    rknn_tensor_attr in_attr_{};
    rknn_tensor_mem* in_mem_{nullptr};
    std::vector<rknn_tensor_attr> out_attrs_;
    std::vector<rknn_tensor_mem*> out_mems_;
};
```

---

## 四、 板端排障第一招：抓出“悄悄回退到 CPU 的叛徒算子”

开启 `perf_debug=True` 后，工具链会打印每一层的执行设备列（`Target`）：
- 如果看到全表都是 `NPU`，说明整个图在 NPU 内部闭环一气呵成；
- 一旦看到中间夹着一两个 **`CPU`**（例如某个 `LayerNorm`、5D `Transpose` 或 `GridSample`），NPU 就必须停下来等待中断、刷新 Cache、让 CPU 算完再刷回 NPU，**仅一个回退算子就能让整网延迟暴涨 3 倍！**
- **解决套路**：在 ONNX 阶段用等效的 `1x1 Conv` 或 4D 算子组合替换该冷门算子，或在尾部直接截断交给 C++ 流水线异步处理。
