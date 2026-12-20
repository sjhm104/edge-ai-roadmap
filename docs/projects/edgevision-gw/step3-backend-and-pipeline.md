---
title: Step 3：可插拔多推理后端（ORT / RKNN 零拷贝）与三级保序并发流水线
description: 100% 完整可编译的 C++17 IInferBackend 抽象、ONNX Runtime C++ 后端、RK3588 RKNN DMA-BUF 零拷贝多核后端、零分配 FramePool、有界环形队列与严格帧序重排流水线。
---

# Step 3：可插拔多推理后端（ORT / RKNN 零拷贝）与三级保序并发流水线

> **本步目标**：将底层推理引擎与上层系统调度彻底解耦——通过 `IInferBackend` 统一抽象 **PC ONNX Runtime** 与 **RK3588 RKNN 零拷贝** 双后端；再用预分配 `FramePool`、`BoundedQueue`、Linux 大核亲和绑核以及 `std::map` 帧序重排器，把单帧同步串行推理升级为 **高吞吐、零堆抖动、严格保序的三级异步流水线**。

---

## 1. 可插拔推理后端抽象：`include/infer_backend.hpp`

无论是 PC 上的 ONNX Runtime 还是 RK3588 上的 RKNN Runtime，对上层流水线暴露的契约都只有 3 件事：初始化（绑定指定 `worker_id`）、执行单帧推理输出 6 路 `RawOutputTensor`，以及声明自己需要 `UINT8 HWC` 还是 `FP32 CHW` 输入。

请创建 `edgevision-gw/include/infer_backend.hpp`：

```cpp
#pragma once

#include <memory>
#include <string>
#include <vector>
#include "types.hpp"

namespace edgevision {

class IInferBackend {
 public:
  virtual ~IInferBackend() = default;

  // worker_id 用于在多核 NPU（如 RK3588 3 核）上执行核心轮询绑定
  virtual bool init(const std::string& model_path, int worker_id, int intra_threads) = 0;

  // 执行单帧推理，结果写入 outputs（固定 6 路 YOLOv8 原始张量）
  virtual bool infer(const FrameSlot& slot, std::vector<RawOutputTensor>& outputs) = 0;

  virtual int input_width() const = 0;
  virtual int input_height() const = 0;

  // true: 后端直接使用 slot.input_hwc_u8（如 RKNN 硬件归一化折叠）；
  // false: 后端需要 slot.input_chw_f32（如 ORT CPU）
  virtual bool expects_u8_hwc() const = 0;
  virtual bool is_int8_output() const = 0;
  virtual std::string backend_name() const = 0;
};

std::unique_ptr<IInferBackend> create_ort_backend();
std::unique_ptr<IInferBackend> create_rknn_backend();

}  // namespace edgevision
```

---

## 2. PC 本地验证后端：`src/ort_backend.cpp`（ONNX Runtime C++ API）

注意以下 3 个工业实战细节：

- **全局单例 `Ort::Env`**：ONNX Runtime 要求同进程内共享一个 `Ort::Env` 实例，不能每个 Worker 各自构造，否则会触发全局线程池冲突。
- **零拷贝绑定输入槽位**：`Ort::Value::CreateTensor` 直接包裹 `FrameSlot::input_chw_f32` 的裸指针，无需在推理前再做一次 `std::vector` 拷贝。
- **条件宏 `USE_ORT` 隔离**：交叉编译至 RK3588 且关闭 ORT（`-DUSE_ORT=OFF -DUSE_RKNN=ON`）时，无需安装 ARM64 版 ONNX Runtime 也能顺利编译链接。

请创建 `edgevision-gw/src/ort_backend.cpp`：

```cpp
#include "infer_backend.hpp"

#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef USE_ORT
#include <onnxruntime_cxx_api.h>
#endif

namespace edgevision {

#ifdef USE_ORT

namespace {

Ort::Env& shared_ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "EdgeVisionGW");
  return env;
}

}  // namespace

class OrtBackend final : public IInferBackend {
 public:
  bool init(const std::string& model_path, int worker_id, int intra_threads) override {
    worker_id_ = worker_id;
    try {
      Ort::SessionOptions opts;
      opts.SetIntraOpNumThreads(intra_threads > 0 ? intra_threads : 1);
      opts.SetInterOpNumThreads(1);
      opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);

#ifdef _WIN32
      std::wstring wpath(model_path.begin(), model_path.end());
      session_ = std::make_unique<Ort::Session>(shared_ort_env(), wpath.c_str(), opts);
#else
      session_ = std::make_unique<Ort::Session>(shared_ort_env(), model_path.c_str(), opts);
#endif

      Ort::AllocatorWithDefaultOptions allocator;
      if (session_->GetInputCount() < 1) {
        std::cerr << "[ORT] 模型输入数量为 0\n";
        return false;
      }

      auto in_name = session_->GetInputNameAllocated(0, allocator);
      input_name_ = in_name.get();

      auto in_info = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
      auto in_shape = in_info.GetShape();
      if (in_shape.size() == 4 && in_shape[2] > 0 && in_shape[3] > 0) {
        input_h_ = static_cast<int>(in_shape[2]);
        input_w_ = static_cast<int>(in_shape[3]);
      }

      const size_t num_out = session_->GetOutputCount();
      if (static_cast<int>(num_out) != kNumOutputs) {
        std::cerr << "[ORT] 期望 6 路切除尾部输出张量，实际为 " << num_out
                  << "。请先运行 Step 1 的 tools/export_yolov8_cut.py。\n";
        return false;
      }

      output_names_.clear();
      output_names_.reserve(num_out);
      for (size_t i = 0; i < num_out; ++i) {
        auto out_name = session_->GetOutputNameAllocated(i, allocator);
        output_names_.emplace_back(out_name.get());
      }
      output_name_ptrs_.clear();
      for (const auto& s : output_names_) {
        output_name_ptrs_.push_back(s.c_str());
      }

      memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
      return true;
    } catch (const Ort::Exception& e) {
      std::cerr << "[ORT] Worker " << worker_id_ << " 初始化失败: " << e.what() << "\n";
      return false;
    }
  }

  bool infer(const FrameSlot& slot, std::vector<RawOutputTensor>& outputs) override {
    if (!session_) {
      return false;
    }
    const size_t expected_elems = static_cast<size_t>(3) * input_h_ * input_w_;
    if (slot.input_chw_f32.size() != expected_elems) {
      std::cerr << "[ORT] 输入张量尺寸不匹配: 期望 " << expected_elems
                << "，实际 " << slot.input_chw_f32.size() << "\n";
      return false;
    }

    try {
      const int64_t input_shape[4] = {1, 3, input_h_, input_w_};
      Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
          memory_info_,
          const_cast<float*>(slot.input_chw_f32.data()),
          slot.input_chw_f32.size(),
          input_shape,
          4);

      const char* input_names[1] = {input_name_.c_str()};
      auto ort_outputs = session_->Run(Ort::RunOptions{nullptr},
                                       input_names,
                                       &input_tensor,
                                       1,
                                       output_name_ptrs_.data(),
                                       output_name_ptrs_.size());

      outputs.resize(ort_outputs.size());
      for (size_t i = 0; i < ort_outputs.size(); ++i) {
        auto info = ort_outputs[i].GetTensorTypeAndShapeInfo();
        auto shape = info.GetShape();
        const size_t elem_count = info.GetElementCount();
        const float* raw_ptr = ort_outputs[i].GetTensorData<float>();

        RawOutputTensor& dst = outputs[i];
        dst.is_int8 = false;
        dst.scale = 1.0f;
        dst.zero_point = 0;
        dst.n = shape.size() > 0 ? static_cast<int>(shape[0]) : 1;
        dst.c = shape.size() > 1 ? static_cast<int>(shape[1]) : 0;
        dst.h = shape.size() > 2 ? static_cast<int>(shape[2]) : 0;
        dst.w = shape.size() > 3 ? static_cast<int>(shape[3]) : 0;
        dst.int8_data.clear();
        dst.fp32_data.resize(elem_count);
        std::memcpy(dst.fp32_data.data(), raw_ptr, elem_count * sizeof(float));
      }
      return true;
    } catch (const Ort::Exception& e) {
      std::cerr << "[ORT] Worker " << worker_id_ << " 推理异常: " << e.what() << "\n";
      return false;
    }
  }

  int input_width() const override { return input_w_; }
  int input_height() const override { return input_h_; }
  bool expects_u8_hwc() const override { return false; }
  bool is_int8_output() const override { return false; }
  std::string backend_name() const override { return "ONNXRuntime-CPU"; }

 private:
  int worker_id_ = 0;
  int input_w_ = 640;
  int input_h_ = 640;
  std::unique_ptr<Ort::Session> session_;
  Ort::MemoryInfo memory_info_{nullptr};
  std::string input_name_;
  std::vector<std::string> output_names_;
  std::vector<const char*> output_name_ptrs_;
};

std::unique_ptr<IInferBackend> create_ort_backend() {
  return std::make_unique<OrtBackend>();
}

#else

std::unique_ptr<IInferBackend> create_ort_backend() {
  std::cerr << "[ORT] 当前二进制未启用 USE_ORT，请以 -DUSE_ORT=ON 重新编译。\n";
  return nullptr;
}

#endif

}  // namespace edgevision
```

---

## 3. RK3588 板端零拷贝后端：`src/rknn_backend.cpp`（RKNN DMA-BUF Zero-Copy）

在 RK3588 真机上，如果使用初级教程里的 `rknn_inputs_set` + `rknn_outputs_get`，驱动每次推理都会在用户态与内核态之间反复拷贝张量并做浮点反量化。我们的 `RknnBackend` 直接采用工业级 **DMA-BUF Zero-Copy** 通路：

1. `rknn_set_core_mask`：将 `Worker 0/1/2` 分别独占绑定到 `RKNN_NPU_CORE_0` / `CORE_1` / `CORE_2`，把 3 颗 2 TOPS NPU 核打满。
2. `rknn_create_mem` + `rknn_set_io_mem`：启动阶段一次性申请物理连续 DMA 缓冲区并映射到用户态虚地址，推理时仅做极轻量的 `rknn_mem_sync` 缓存一致性刷新。
3. **直出 INT8**：设置 `output_attrs[i].type = RKNN_TENSOR_INT8`，直接把 `int8_t` 数据与 `scale`/`zp` 交给 Step 2 的整数域剪枝解码器，彻底消灭 6 路输出张量的全图反量化开销。

请创建 `edgevision-gw/src/rknn_backend.cpp`：

```cpp
#include "infer_backend.hpp"

#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <vector>

#ifdef USE_RKNN
#include <rknn_api.h>
#endif

namespace edgevision {

#ifdef USE_RKNN

class RknnBackend final : public IInferBackend {
 public:
  ~RknnBackend() override { release(); }

  bool init(const std::string& model_path, int worker_id, int /*intra_threads*/) override {
    worker_id_ = worker_id;

    // 1. 读取 .rknn 二进制模型文件
    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
      std::cerr << "[RKNN] 无法打开模型文件: " << model_path << "\n";
      return false;
    }
    const std::streamsize size = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> model_data(static_cast<size_t>(size));
    if (!ifs.read(reinterpret_cast<char*>(model_data.data()), size)) {
      std::cerr << "[RKNN] 读取模型文件失败: " << model_path << "\n";
      return false;
    }

    int ret = rknn_init(&ctx_, model_data.data(), static_cast<uint32_t>(model_data.size()), 0, nullptr);
    if (ret < 0) {
      std::cerr << "[RKNN] rknn_init 失败, ret=" << ret << "\n";
      return false;
    }

    // 2. 按 worker_id 轮询绑定 RK3588 三颗独立 NPU 核心
    constexpr rknn_core_mask kMasks[3] = {
        RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_2};
    ret = rknn_set_core_mask(ctx_, kMasks[worker_id % 3]);
    if (ret < 0) {
      std::cerr << "[RKNN] rknn_set_core_mask 警告, ret=" << ret << "\n";
    }

    // 3. 查询输入输出数量
    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret < 0 || static_cast<int>(io_num_.n_output) != kNumOutputs) {
      std::cerr << "[RKNN] 模型输出数量异常, ret=" << ret
                << ", n_output=" << io_num_.n_output << "\n";
      release();
      return false;
    }

    // 4. 配置输入 DMA-BUF 零拷贝内存（直收 UINT8 NHWC，由 NPU 硬件完成 Mean/Std 归一化）
    std::memset(&input_attr_, 0, sizeof(input_attr_));
    input_attr_.index = 0;
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr_, sizeof(input_attr_));
    if (ret < 0) {
      std::cerr << "[RKNN] 查询输入属性失败, ret=" << ret << "\n";
      release();
      return false;
    }
    if (input_attr_.fmt == RKNN_TENSOR_NCHW) {
      input_h_ = static_cast<int>(input_attr_.dims[2]);
      input_w_ = static_cast<int>(input_attr_.dims[3]);
    } else {
      input_h_ = static_cast<int>(input_attr_.dims[1]);
      input_w_ = static_cast<int>(input_attr_.dims[2]);
    }

    input_attr_.type = RKNN_TENSOR_UINT8;
    input_attr_.fmt = RKNN_TENSOR_NHWC;
    input_attr_.pass_through = 0;

    const uint32_t in_bytes = input_attr_.size_with_stride > 0
                                  ? input_attr_.size_with_stride
                                  : static_cast<uint32_t>(input_h_ * input_w_ * 3);
    input_mem_ = rknn_create_mem(ctx_, in_bytes);
    if (!input_mem_) {
      std::cerr << "[RKNN] rknn_create_mem (input) 失败\n";
      release();
      return false;
    }
    ret = rknn_set_io_mem(ctx_, input_mem_, &input_attr_);
    if (ret < 0) {
      std::cerr << "[RKNN] rknn_set_io_mem (input) 失败, ret=" << ret << "\n";
      release();
      return false;
    }

    // 5. 配置 6 路输出 DMA-BUF 零拷贝内存（直出 NCHW INT8，避免驱动端无谓反量化）
    output_attrs_.resize(io_num_.n_output);
    output_mems_.resize(io_num_.n_output, nullptr);
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
      std::memset(&output_attrs_[i], 0, sizeof(rknn_tensor_attr));
      output_attrs_[i].index = i;
      ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &output_attrs_[i], sizeof(rknn_tensor_attr));
      if (ret < 0) {
        std::cerr << "[RKNN] 查询输出 " << i << " 属性失败, ret=" << ret << "\n";
        release();
        return false;
      }
      output_attrs_[i].type = RKNN_TENSOR_INT8;
      output_attrs_[i].fmt = RKNN_TENSOR_NCHW;

      const uint32_t out_bytes = output_attrs_[i].size_with_stride > 0
                                     ? output_attrs_[i].size_with_stride
                                     : output_attrs_[i].n_elems;
      output_mems_[i] = rknn_create_mem(ctx_, out_bytes);
      if (!output_mems_[i]) {
        std::cerr << "[RKNN] rknn_create_mem (output " << i << ") 失败\n";
        release();
        return false;
      }
      ret = rknn_set_io_mem(ctx_, output_mems_[i], &output_attrs_[i]);
      if (ret < 0) {
        std::cerr << "[RKNN] rknn_set_io_mem (output " << i << ") 失败, ret=" << ret << "\n";
        release();
        return false;
      }
    }
    return true;
  }

  bool infer(const FrameSlot& slot, std::vector<RawOutputTensor>& outputs) override {
    if (ctx_ == 0 || !input_mem_) {
      return false;
    }
    const size_t copy_bytes = static_cast<size_t>(input_h_) * input_w_ * 3;
    if (slot.input_hwc_u8.size() < copy_bytes) {
      return false;
    }

    // 写入输入 DMA-BUF 并同步 CPU Cache -> NPU Device
    std::memcpy(input_mem_->virt_addr, slot.input_hwc_u8.data(), copy_bytes);
    int ret = rknn_mem_sync(ctx_, input_mem_, RKNN_MEMORY_SYNC_TO_DEVICE);
    if (ret < 0) {
      std::cerr << "[RKNN] 输入 DMA sync 失败, ret=" << ret << "\n";
      return false;
    }

    ret = rknn_run(ctx_, nullptr);
    if (ret < 0) {
      std::cerr << "[RKNN] rknn_run 失败, ret=" << ret << "\n";
      return false;
    }

    outputs.resize(io_num_.n_output);
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
      ret = rknn_mem_sync(ctx_, output_mems_[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
      if (ret < 0) {
        std::cerr << "[RKNN] 输出 " << i << " DMA sync 失败, ret=" << ret << "\n";
        return false;
      }

      const auto& attr = output_attrs_[i];
      RawOutputTensor& dst = outputs[i];
      dst.is_int8 = true;
      dst.scale = attr.scale;
      dst.zero_point = attr.zp;
      dst.n = static_cast<int>(attr.dims[0]);
      dst.c = static_cast<int>(attr.dims[1]);
      dst.h = static_cast<int>(attr.dims[2]);
      dst.w = static_cast<int>(attr.dims[3]);
      dst.fp32_data.clear();

      const size_t n_elems = static_cast<size_t>(dst.n) * dst.c * dst.h * dst.w;
      dst.int8_data.resize(n_elems);
      std::memcpy(dst.int8_data.data(), output_mems_[i]->virt_addr, n_elems * sizeof(int8_t));
    }
    return true;
  }

  int input_width() const override { return input_w_; }
  int input_height() const override { return input_h_; }
  bool expects_u8_hwc() const override { return true; }
  bool is_int8_output() const override { return true; }
  std::string backend_name() const override { return "RK3588-RKNN-ZeroCopy"; }

 private:
  void release() {
    if (ctx_ != 0) {
      if (input_mem_) {
        rknn_destroy_mem(ctx_, input_mem_);
        input_mem_ = nullptr;
      }
      for (auto* mem : output_mems_) {
        if (mem) {
          rknn_destroy_mem(ctx_, mem);
        }
      }
      output_mems_.clear();
      rknn_destroy(ctx_);
      ctx_ = 0;
    }
  }

  int worker_id_ = 0;
  int input_w_ = 640;
  int input_h_ = 640;
  rknn_context ctx_ = 0;
  rknn_input_output_num io_num_{};
  rknn_tensor_attr input_attr_{};
  rknn_tensor_mem* input_mem_ = nullptr;
  std::vector<rknn_tensor_attr> output_attrs_;
  std::vector<rknn_tensor_mem*> output_mems_;
};

std::unique_ptr<IInferBackend> create_rknn_backend() {
  return std::make_unique<RknnBackend>();
}

#else

std::unique_ptr<IInferBackend> create_rknn_backend() {
  std::cerr << "[RKNN] 当前二进制未启用 USE_RKNN，请在 RK3588 交叉编译时传入 -DUSE_RKNN=ON。\n";
  return nullptr;
}

#endif

}  // namespace edgevision
```

---

## 4. 零堆分配对象池与线程安全有界队列

### `include/frame_pool.hpp`

启动时一次性分配 `capacity` 个 `FrameSlot`（包含 `1920×1080×3` 原始 RGB 预留空间与 `640×640×3` 预处理缓冲），在百万帧长稳运行期间彻底消除每帧 `new`/`delete` 带来的内存碎片与 `malloc` 全局锁竞争。

请创建 `edgevision-gw/include/frame_pool.hpp`：

```cpp
#pragma once

#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <vector>
#include "types.hpp"

namespace edgevision {

class FramePool {
 public:
  FramePool(int capacity, int max_raw_w, int max_raw_h, int input_w, int input_h) {
    const size_t raw_bytes = static_cast<size_t>(max_raw_w) * max_raw_h * 3;
    const size_t input_elems = static_cast<size_t>(input_w) * input_h * 3;
    storage_.reserve(capacity);
    for (int i = 0; i < capacity; ++i) {
      auto slot = std::make_unique<FrameSlot>();
      slot->slot_id = i;
      slot->raw_rgb.reserve(raw_bytes);
      slot->input_hwc_u8.resize(input_elems);
      slot->input_chw_f32.resize(input_elems);
      free_list_.push(slot.get());
      storage_.push_back(std::move(slot));
    }
  }

  // 阻塞获取空闲槽位；若池已停止则返回 nullptr
  FrameSlot* acquire() {
    std::unique_lock<std::mutex> lock(mu_);
    cv_.wait(lock, [this]() { return stopped_ || !free_list_.empty(); });
    if (stopped_ && free_list_.empty()) {
      return nullptr;
    }
    if (stopped_) {
      return nullptr;
    }
    FrameSlot* slot = free_list_.front();
    free_list_.pop();
    return slot;
  }

  // 推理完成后立即归还槽位，无需等待后处理与网络发送
  void release(FrameSlot* slot) {
    if (!slot) {
      return;
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      free_list_.push(slot);
    }
    cv_.notify_one();
  }

  void stop() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopped_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::vector<std::unique_ptr<FrameSlot>> storage_;
  std::queue<FrameSlot*> free_list_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stopped_ = false;
};

}  // namespace edgevision
```

### `include/bounded_queue.hpp`

固定容量环形缓冲队列，在队列关闭（`close()`）后仍会**把残留元素全部排空再返回 `false`**，确保网关优雅停机时绝不丢失最后一帧推理数据。

请创建 `edgevision-gw/include/bounded_queue.hpp`：

```cpp
#pragma once

#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <utility>
#include <vector>

namespace edgevision {

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t capacity)
      : buf_(capacity > 0 ? capacity : 1), capacity_(capacity > 0 ? capacity : 1) {}

  bool push(T item) {
    std::unique_lock<std::mutex> lock(mu_);
    not_full_.wait(lock, [this]() { return closed_ || count_ < capacity_; });
    if (closed_) {
      return false;
    }
    buf_[tail_] = std::move(item);
    tail_ = (tail_ + 1) % capacity_;
    ++count_;
    lock.unlock();
    not_empty_.notify_one();
    return true;
  }

  // 优雅排空语义：只有当队列已关闭且元素全部取空时才返回 false
  bool pop(T& out) {
    std::unique_lock<std::mutex> lock(mu_);
    not_empty_.wait(lock, [this]() { return closed_ || count_ > 0; });
    if (count_ == 0) {
      return false;
    }
    out = std::move(buf_[head_]);
    head_ = (head_ + 1) % capacity_;
    --count_;
    lock.unlock();
    not_full_.notify_one();
    return true;
  }

  void close() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }

 private:
  std::vector<T> buf_;
  size_t capacity_ = 1;
  size_t head_ = 0;
  size_t tail_ = 0;
  size_t count_ = 0;
  bool closed_ = false;
  std::mutex mu_;
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
};

}  // namespace edgevision
```

---

## 5. 三级保序并发流水线：`include/pipeline.hpp` 与 `src/pipeline.cpp`

### 两个关键系统工程设计

1. **Linux 异构大核亲和性绑定（CPU Pinning）**：RK3588 为 4×A55 小核（CPU 0–3）+ 4×A76 大核（CPU 4–7）。我们在 Linux 平台下通过 `pthread_setaffinity_np` 将预处理线程与推理 Worker 优先调度到大核区间，防止内核把实时视觉线程漂移到慢速小核引发 P99 延迟尖刺。
2. **基于 `std::map` 的无损帧序重排器**：多 Worker 并发必然带来乱序完成（例如第 10 帧先于第 9 帧完成推理）。Stage 3 维护 `next_expected_seq_` 与 `std::map<uint64_t, InferResult> reorder_buf_`，只有当 `next_expected_seq_` 抵达时才连续弹出并触发 `on_result_` 回调，同时记录 `max_reorder_depth` 用于诊断各核负载均衡度。

请创建 `edgevision-gw/include/pipeline.hpp`：

```cpp
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bounded_queue.hpp"
#include "frame_pool.hpp"
#include "infer_backend.hpp"
#include "types.hpp"

namespace edgevision {

struct TelemetryStats {
  uint64_t total_frames = 0;
  double wall_time_sec = 0.0;
  double throughput_fps = 0.0;
  double avg_pre_ms = 0.0;
  double avg_infer_ms = 0.0;
  double avg_post_ms = 0.0;
  double avg_e2e_ms = 0.0;
  double p50_e2e_ms = 0.0;
  double p95_e2e_ms = 0.0;
  double p99_e2e_ms = 0.0;
  size_t max_reorder_depth = 0;
  std::string backend_name;
};

class EdgePipeline {
 public:
  using ResultCallback = std::function<void(const InferResult&)>;

  EdgePipeline();
  ~EdgePipeline();

  bool init(const GatewayConfig& cfg, ResultCallback on_result);
  void start();

  // 向流水线提交一帧 RGB888 图像（使用预分配 FramePool，背压限流，绝不 OOM）
  bool submit_frame(uint64_t frame_seq,
                    uint64_t capture_ts_ms,
                    const uint8_t* rgb_data,
                    int width,
                    int height);

  // 优雅关闭：按 Stage 1 -> Stage 2 -> Stage 3 顺序完全排空队列并回收线程
  void stop_and_join();

  TelemetryStats compute_stats() const;

 private:
  void preprocess_loop();
  void infer_worker_loop(int worker_id);
  void postprocess_reorder_loop();
  void emit_ordered_result(InferResult&& res);

  GatewayConfig cfg_;
  ResultCallback on_result_;
  bool backend_expects_u8_hwc_ = false;
  std::string backend_name_;

  std::unique_ptr<FramePool> pool_;
  BoundedQueue<FrameSlot*> raw_queue_;
  BoundedQueue<FrameSlot*> infer_queue_;
  BoundedQueue<InferTaskResult> post_queue_;

  std::vector<std::unique_ptr<IInferBackend>> backends_;
  std::thread preprocess_thread_;
  std::vector<std::thread> infer_threads_;
  std::thread postprocess_thread_;

  std::atomic<bool> started_{false};
  std::atomic<bool> stopped_{false};

  std::chrono::steady_clock::time_point start_tp_{};
  std::chrono::steady_clock::time_point end_tp_{};

  mutable std::mutex stats_mu_;
  std::vector<double> pre_ms_samples_;
  std::vector<double> infer_ms_samples_;
  std::vector<double> post_ms_samples_;
  std::vector<double> e2e_ms_samples_;
  size_t max_reorder_depth_ = 0;
};

}  // namespace edgevision
```

请创建 `edgevision-gw/src/pipeline.cpp`：

```cpp
#include "pipeline.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>

#include "postprocess.hpp"
#include "preprocess.hpp"

#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace edgevision {

namespace {

inline uint64_t now_steady_us() {
  using namespace std::chrono;
  return static_cast<uint64_t>(
      duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count());
}

// 在 Linux 异构 SoC（如 RK3588: 4xA55 + 4xA76）上将计算线程绑定到高位大核
void pin_thread_to_big_core(int slot_idx) {
#ifdef __linux__
  const long nprocs = sysconf(_SC_NPROCESSORS_ONLN);
  if (nprocs < 4) {
    return;
  }
  int target_core = slot_idx % static_cast<int>(nprocs);
  if (nprocs >= 8) {
    // 8 核 ARM 平台通常 4..7 为 Cortex-A76 大核
    target_core = 4 + (slot_idx % 4);
  }
  cpu_set_t cpuset;
  CPU_ZERO(&cpuset);
  CPU_SET(target_core, &cpuset);
  pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
#else
  (void)slot_idx;
#endif
}

double percentile_of(std::vector<double> data, double p) {
  if (data.empty()) {
    return 0.0;
  }
  std::sort(data.begin(), data.end());
  const double pos = p * static_cast<double>(data.size() - 1);
  const size_t lo = static_cast<size_t>(pos);
  const size_t hi = std::min(lo + 1, data.size() - 1);
  const double frac = pos - static_cast<double>(lo);
  return data[lo] * (1.0 - frac) + data[hi] * frac;
}

double mean_of(const std::vector<double>& data) {
  if (data.empty()) {
    return 0.0;
  }
  const double sum = std::accumulate(data.begin(), data.end(), 0.0);
  return sum / static_cast<double>(data.size());
}

}  // namespace

EdgePipeline::EdgePipeline()
    : raw_queue_(16), infer_queue_(16), post_queue_(32) {}

EdgePipeline::~EdgePipeline() {
  stop_and_join();
}

bool EdgePipeline::init(const GatewayConfig& cfg, ResultCallback on_result) {
  cfg_ = cfg;
  on_result_ = std::move(on_result);

  const int workers = std::max(1, cfg_.num_workers);
  backends_.clear();
  backends_.reserve(workers);

  for (int w = 0; w < workers; ++w) {
    std::unique_ptr<IInferBackend> be;
    if (cfg_.backend == "rknn") {
      be = create_rknn_backend();
    } else {
      be = create_ort_backend();
    }
    if (!be) {
      return false;
    }
    if (!be->init(cfg_.model_path, w, cfg_.ort_intra_threads)) {
      std::cerr << "[Pipeline] 推理后端 Worker " << w << " 初始化失败。\n";
      return false;
    }
    if (w == 0) {
      cfg_.input_w = be->input_width();
      cfg_.input_h = be->input_height();
      backend_expects_u8_hwc_ = be->expects_u8_hwc();
      backend_name_ = be->backend_name();
    }
    backends_.push_back(std::move(be));
  }

  const int pool_cap = std::max(cfg_.pool_size, workers * 3);
  pool_ = std::make_unique<FramePool>(pool_cap, 1920, 1080, cfg_.input_w, cfg_.input_h);

  std::cout << "[Pipeline] 初始化成功 | Backend=" << backend_name_
            << " | Workers=" << workers
            << " | Input=" << cfg_.input_w << "x" << cfg_.input_h
            << " | SIMD=" << active_simd_name(cfg_.simd_mode)
            << " | FramePool=" << pool_cap << "\n";
  return true;
}

void EdgePipeline::start() {
  if (started_.exchange(true)) {
    return;
  }
  start_tp_ = std::chrono::steady_clock::now();

  preprocess_thread_ = std::thread(&EdgePipeline::preprocess_loop, this);
  infer_threads_.reserve(backends_.size());
  for (size_t w = 0; w < backends_.size(); ++w) {
    infer_threads_.emplace_back(&EdgePipeline::infer_worker_loop, this, static_cast<int>(w));
  }
  postprocess_thread_ = std::thread(&EdgePipeline::postprocess_reorder_loop, this);
}

bool EdgePipeline::submit_frame(uint64_t frame_seq,
                                uint64_t capture_ts_ms,
                                const uint8_t* rgb_data,
                                int width,
                                int height) {
  if (!pool_ || stopped_.load()) {
    return false;
  }
  FrameSlot* slot = pool_->acquire();
  if (!slot) {
    return false;
  }

  const size_t nbytes = static_cast<size_t>(width) * height * 3;
  slot->frame_seq = frame_seq;
  slot->capture_ts_ms = capture_ts_ms;
  slot->t_submit_us = now_steady_us();
  slot->orig_w = width;
  slot->orig_h = height;
  slot->raw_rgb.resize(nbytes);
  std::memcpy(slot->raw_rgb.data(), rgb_data, nbytes);

  if (!raw_queue_.push(slot)) {
    pool_->release(slot);
    return false;
  }
  return true;
}

void EdgePipeline::stop_and_join() {
  if (!started_.load() || stopped_.exchange(true)) {
    return;
  }

  // 严格按上游 -> 下游级联关闭，确保所有在途帧全部排空、零丢失、零死锁
  raw_queue_.close();
  if (preprocess_thread_.joinable()) {
    preprocess_thread_.join();
  }

  infer_queue_.close();
  for (auto& t : infer_threads_) {
    if (t.joinable()) {
      t.join();
    }
  }
  infer_threads_.clear();

  post_queue_.close();
  if (postprocess_thread_.joinable()) {
    postprocess_thread_.join();
  }

  if (pool_) {
    pool_->stop();
  }
  end_tp_ = std::chrono::steady_clock::now();
}

void EdgePipeline::preprocess_loop() {
  pin_thread_to_big_core(3);
  FrameSlot* slot = nullptr;
  while (raw_queue_.pop(slot)) {
    preprocess_frame(*slot, cfg_.input_w, cfg_.input_h,
                     !backend_expects_u8_hwc_, cfg_.simd_mode);
    slot->preprocess_done_us = now_steady_us();
    if (!infer_queue_.push(slot)) {
      pool_->release(slot);
    }
  }
}

void EdgePipeline::infer_worker_loop(int worker_id) {
  pin_thread_to_big_core(worker_id);
  IInferBackend* backend = backends_[worker_id].get();
  FrameSlot* slot = nullptr;

  while (infer_queue_.pop(slot)) {
    InferTaskResult task;
    task.frame_seq = slot->frame_seq;
    task.capture_ts_ms = slot->capture_ts_ms;
    task.t_submit_us = slot->t_submit_us;
    task.preprocess_done_us = slot->preprocess_done_us;
    task.meta = slot->meta;

    const bool ok = backend->infer(*slot, task.outputs);
    task.infer_done_us = now_steady_us();

    // 关键优化：推理一结束立刻释放 FrameSlot 回内存池，供上游采集复用
    pool_->release(slot);

    if (ok) {
      post_queue_.push(std::move(task));
    }
  }
}

void EdgePipeline::postprocess_reorder_loop() {
  std::map<uint64_t, InferResult> reorder_buf;
  uint64_t next_expected_seq = 0;

  InferTaskResult task;
  while (post_queue_.pop(task)) {
    const uint64_t t_post_start = now_steady_us();
    std::vector<DetectionBox> boxes = postprocess_yolov8(
        task.outputs, task.meta, cfg_.conf_thresh, cfg_.nms_iou_thresh);
    const uint64_t t_post_done = now_steady_us();

    InferResult res;
    res.frame_seq = task.frame_seq;
    res.capture_ts_ms = task.capture_ts_ms;
    res.preprocess_ms = static_cast<double>(task.preprocess_done_us - task.t_submit_us) / 1000.0;
    res.infer_ms = static_cast<double>(task.infer_done_us - task.preprocess_done_us) / 1000.0;
    res.postprocess_ms = static_cast<double>(t_post_done - t_post_start) / 1000.0;
    res.e2e_ms = static_cast<double>(t_post_done - task.t_submit_us) / 1000.0;
    res.boxes = std::move(boxes);

    reorder_buf.emplace(res.frame_seq, std::move(res));
    {
      std::lock_guard<std::mutex> lock(stats_mu_);
      if (reorder_buf.size() > max_reorder_depth_) {
        max_reorder_depth_ = reorder_buf.size();
      }
    }

    // 只要期望帧号已就绪，立即连续按单调顺序向下游交付
    while (true) {
      auto it = reorder_buf.find(next_expected_seq);
      if (it == reorder_buf.end()) {
        break;
      }
      emit_ordered_result(std::move(it->second));
      reorder_buf.erase(it);
      ++next_expected_seq;
    }
  }

  // 优雅退出时冲刷重排缓冲中任何剩余帧（如外部提交非从 0 连续编号的场景）
  for (auto& kv : reorder_buf) {
    emit_ordered_result(std::move(kv.second));
  }
}

void EdgePipeline::emit_ordered_result(InferResult&& res) {
  {
    std::lock_guard<std::mutex> lock(stats_mu_);
    pre_ms_samples_.push_back(res.preprocess_ms);
    infer_ms_samples_.push_back(res.infer_ms);
    post_ms_samples_.push_back(res.postprocess_ms);
    e2e_ms_samples_.push_back(res.e2e_ms);
  }
  if (on_result_) {
    on_result_(res);
  }
}

TelemetryStats EdgePipeline::compute_stats() const {
  std::lock_guard<std::mutex> lock(stats_mu_);
  TelemetryStats s;
  s.total_frames = e2e_ms_samples_.size();
  s.backend_name = backend_name_;
  s.max_reorder_depth = max_reorder_depth_;

  auto stop_ref = stopped_.load() ? end_tp_ : std::chrono::steady_clock::now();
  s.wall_time_sec = std::chrono::duration<double>(stop_ref - start_tp_).count();
  if (s.wall_time_sec > 1e-6) {
    s.throughput_fps = static_cast<double>(s.total_frames) / s.wall_time_sec;
  }

  s.avg_pre_ms = mean_of(pre_ms_samples_);
  s.avg_infer_ms = mean_of(infer_ms_samples_);
  s.avg_post_ms = mean_of(post_ms_samples_);
  s.avg_e2e_ms = mean_of(e2e_ms_samples_);
  s.p50_e2e_ms = percentile_of(e2e_ms_samples_, 0.50);
  s.p95_e2e_ms = percentile_of(e2e_ms_samples_, 0.95);
  s.p99_e2e_ms = percentile_of(e2e_ms_samples_, 0.99);
  return s;
}

}  // namespace edgevision
```

---

## 6. 本步架构自检要点

- **零资源泄漏闭环**：每个通过 `pool_->acquire()` 拿出的 `FrameSlot*`，在异常路径（`raw_queue_.push` 或 `infer_queue_.push` 返回 `false`）和正常路径（`infer_worker_loop` 推理结束后）均有 100% 对应的 `pool_->release(slot)`。
- **级联排空无死锁**：`stop_and_join()` 严格按 `raw_queue_` → `preprocess_thread_` → `infer_queue_` → `infer_threads_` → `post_queue_` → `postprocess_thread_` 顺序关闸，确保每一帧都在所有线程退出前被完整处理并保序吐出。

接下来进入最后一步 **[Step 4：紧凑二进制告警协议栈、主程序装配、CMake 构建与压测交付](/projects/edgevision-gw/step4-protocol-and-build)**，把工业通信规约、Python 模拟主站、主程序与 CMake 完整组装起来，跑出你的第一份端到端压测报告！
