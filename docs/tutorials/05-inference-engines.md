# 第 05 章：主流端侧推理引擎架构与 C++17 生产级封装

> **本章核心目标**：理清市面上眼花缭乱的推理框架（`ncnn`、`MNN`、`ONNX Runtime`、`TensorRT`、`TFLite`）各自的生态领地，并写出符合工业车规/嵌入式标准的 **零裸指针、RAII 线程安全 C++17 推理引擎封装**。

---

## 一、 五大主流推理框架选型决策表

不要试图平均用力把所有框架源码都啃一遍，先搞懂选型边界，再**“精读一个纯 C++ 框架（`ncnn`）+ 熟练一个硬件厂商引擎（`TensorRT` 或 `RKNN`）”**：

| 推理引擎 | 主导团队 | 核心杀手锏 | 最强统治场景 | 模型转换链路 |
| :--- | :--- | :--- | :--- | :--- |
| **`ncnn`** | 腾讯优图 | **极致无第三方依赖纯 C++**，手写大量 ARM NEON 汇编与 Vulkan 移动端 GPU 加速，二进制体积仅几百 KB | Android / iOS App、树莓派、无 NPU 的各种嵌入式 ARM Linux 板卡 | `PyTorch -> PNNX -> .param + .bin`（强烈推荐官方 `pnnx` 工具，比走 ONNX 更稳！） |
| **`MNN`** | 阿里巴巴 | 架构抽象极优雅（几何计算 + 内存池复用），CPU/OpenCL/Metal 性能均衡，内置强大的 `MNN-LLM` 端侧大模型引擎 | 手机跨端超分/分割/小大模型、轻量 IoT Linux | `ONNX -> MNNConvert -> .mnn` |
| **`TensorRT`** | NVIDIA | GPU 图层融合天花板（Myelin 编译器 + Kernel Auto-Tuning 自动搜索最优 CUDA 核） | **智驾域控（NVIDIA Orin）**、工业边缘盒（Jetson 系列）、服务端推理 | `ONNX -> trtexec -> .engine / .plan` |
| **`ONNX Runtime`** | 微软 | 跨平台兼容性之王，通过 **EP（Execution Provider）** 插件机制一键挂载 CPU/CUDA/TensorRT/CoreML/QNN | PC 端侧软件（AI PC Windows/macOS）、算法与板端精度对齐基准 | 直接加载 `.onnx` |
| **`TFLite` / `LiteRT`** | Google | MCU 超轻量微控制器生态（`TFLite Micro` 可跑在几十 KB 内存的 STM32 / ESP32 上） | 语音唤醒词检测、穿戴传感器超低功耗 MCU | `SavedModel / PyTorch -> .tflite` |

---

## 二、 剖析推理引擎内部执行生命周期（避免 99% 的线上事故）

无论哪款推理框架，底层都严格区分 **“重型冷启动对象（全局共享）”** 与 **“轻量每次推理上下文（线程独占）”**：

1. **模型网络定义与权重对象**（如 `ncnn::Net`、`nvinfer1::ICudaEngine`、`Ort::Session`）：
   - 加载耗时几十毫秒到数秒，占用几十 MB 内存；
   - **只读且线程安全**：整个进程生命周期内只初始化 **1 次**，多线程共享同一个实例！
2. **执行上下文与工作空间**（如 `ncnn::Extractor`、`nvinfer1::IExecutionContext`）：
   - 保存本次输入对应的中间层特征图内存偏移；
   - **非线程安全**：每个工作线程创建自己的 `Context`（或每次推理从池中取用），绝不能多个线程同时并发调用同一个 `IExecutionContext::enqueueV3`！

---

## 三、 生产级 C++17 `ncnn` 视觉推理引擎封装实战

下面是一份可直接集成进嵌入式 Linux 项目的现代 C++17 封装代码，涵盖大核绑定、内存池复用、FP16 加速与异常安全：

```cpp
// edge_ncnn_detector.hpp
#pragma once
#include <ncnn/net.h>
#include <ncnn/cpu.h>
#include <string>
#include <vector>
#include <memory>
#include <stdexcept>

struct DetectionBox {
    int class_id;
    float score;
    float x1, y1, x2, y2;
};

struct EngineConfig {
    std::string param_path;
    std::string bin_path;
    int input_w = 640;
    int input_h = 640;
    int num_threads = 4;
    bool bind_big_cores = true;   // RK3588 等大小核芯片务必绑 A76 大核
    bool use_fp16_arithmetic = true; // 开启 ARMv8.2 FP16 指令加速
};

class EdgeNcnnDetector {
public:
    explicit EdgeNcnnDetector(const EngineConfig& cfg) : cfg_(cfg) {
        if (cfg_.bind_big_cores) {
            // 2 表示仅绑定高性能大核，防止大小核调度造成尾延迟毛刺
            ncnn::set_cpu_powersave(2);
        }

        // 配置轻量级 PoolAllocator 与 WorkspaceAllocator 实现中间特征图零拷贝复用
        net_.opt.use_packing_layout = true; // 启用 NC4HW4 / NC8HW8 SIMD 布局
        net_.opt.num_threads = cfg_.num_threads;
        net_.opt.use_fp16_packed = cfg_.use_fp16_arithmetic;
        net_.opt.use_fp16_storage = cfg_.use_fp16_arithmetic;
        net_.opt.use_fp16_arithmetic = cfg_.use_fp16_arithmetic;
        net_.opt.blob_allocator = &blob_pool_;
        net_.opt.workspace_allocator = &workspace_pool_;

        if (net_.load_param(cfg_.param_path.c_str()) != 0) {
            throw std::runtime_error("Failed to load ncnn param: " + cfg_.param_path);
        }
        if (net_.load_model(cfg_.bin_path.c_str()) != 0) {
            throw std::runtime_error("Failed to load ncnn model bin: " + cfg_.bin_path);
        }
    }

    // 禁用拷贝，允许移动（遵循 C++ Rule of Five）
    EdgeNcnnDetector(const EdgeNcnnDetector&) = delete;
    EdgeNcnnDetector& operator=(const EdgeNcnnDetector&) = delete;
    ~EdgeNcnnDetector() { net_.clear(); }

    std::vector<DetectionBox> infer_rgb(const uint8_t* rgb_data, int img_w, int img_h) const {
        // 1. 硬件加速缩放 + 转 Tensor（内部已用 ARM NEON 加速）
        ncnn::Mat in = ncnn::Mat::from_pixels_resize(
            rgb_data, ncnn::Mat::PIXEL_RGB, img_w, img_h, cfg_.input_w, cfg_.input_h
        );

        const float norm_vals[3] = {1.0f / 255.0f, 1.0f / 255.0f, 1.0f / 255.0f};
        in.substract_mean_normalize(nullptr, norm_vals);

        // 2. Extractor 为轻量级栈对象，每次调用独立状态
        ncnn::Extractor ex = net_.create_extractor();
        ex.input("in0", in);

        ncnn::Mat out;
        if (ex.extract("out0", out) != 0) {
            throw std::runtime_error("ncnn extract failed");
        }

        // 3. 解析输出张量并执行置信度过滤 + NMS（略，详见项目 P1 完整代码）
        std::vector<DetectionBox> results;
        parse_and_nms(out, img_w, img_h, results);
        return results;
    }

private:
    void parse_and_nms(const ncnn::Mat& out, int orig_w, int orig_h,
                       std::vector<DetectionBox>& boxes) const {
        const float scale_x = static_cast<float>(orig_w) / cfg_.input_w;
        const float scale_y = static_cast<float>(orig_h) / cfg_.input_h;
        for (int i = 0; i < out.h; ++i) {
            const float* row = out.row(i);
            float score = row[4];
            if (score > 0.45f) {
                boxes.push_back({
                    static_cast<int>(row[5]), score,
                    row[0] * scale_x, row[1] * scale_y,
                    row[2] * scale_x, row[3] * scale_y
                });
            }
        }
    }

    EngineConfig cfg_;
    ncnn::Net net_;
    mutable ncnn::UnlockedPoolAllocator blob_pool_;
    mutable ncnn::PoolAllocator workspace_pool_;
};
```

---

## 四、 NVIDIA TensorRT 10.x 现代 C++ RAII 与异步 CUDA Stream 要点

如果你投递智能驾驶（Orin 平台）或工业视觉工控机，面试必考 **TensorRT C++ API**：

1. **离线序列化原则**：绝不要在车载程序每次开机时现场编译 ONNX（耗时数分钟）！提前在目标同款芯片上用 `trtexec --onnx=model.onnx --saveEngine=model_int8.engine --int8 --fp16` 编译出 `.engine` 二进制文件，运行时直接 `deserializeCudaEngine` 秒级加载。
2. **智能指针管理**：TensorRT 10.x 对象均可直接交给 `std::unique_ptr<nvinfer1::ICudaEngine>` 自动析构，无需手动调用旧版废弃的 `->destroy()`。
3. **锁页内存（Pinned Memory）+ 异步流（`cudaStream_t`）**：主机侧输入/输出 Buffer 必须用 `cudaMallocHost` 分配锁页内存，配合 `cudaMemcpyAsync` 与 `context->enqueueV3(stream)`，才能让 PCIe 数据传输与 GPU 核函数计算真正重叠并行！

---

## 五、 本章动手实验清单

1. 在本地 Ubuntu / WSL2 下源码编译 `Tencent/ncnn`（仅需 `cmake -B build && cmake --build build -j`），跑通官方 `examples/yolov8.cpp`。
2. 对比上面代码中 `ncnn::set_cpu_powersave(0)`（全核混跑）与 `set_cpu_powersave(2)`（仅绑大核）在大小核处理器上连续推理 500 次的 P99 尾延迟差异。
