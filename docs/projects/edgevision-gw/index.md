---
title: 旗舰项目一总览：EdgeVision-GW 架构蓝图与目录结构
description: EdgeVision-GW 工业级边缘视觉推理与二进制通信网关完整架构设计、目录树、双后端策略与环境自检命令。
---

# 旗舰项目一：`EdgeVision-GW` 架构蓝图与目录结构

> **项目一句话定位**：一个面向电力/工业巡检场景的 **C++17 高并发边缘视觉推理与二进制通信网关**——把「YOLOv8 图手术 + INT8 量化诊断修复 + 双平台 SIMD 前后处理 + 可插拔 ORT/RKNN 零拷贝多核推理 + 严格保序流水线 + 断网续传紧凑二进制告警规约」做成一套 **零 TODO、100% 可编译运行** 的工业交付物。

---

## 1. 为什么这个项目是 C/C++ 与通信协议工程师的「绝杀名片」

如果你过去从事嵌入式 C/C++、工业网关或电力通信协议（如 IEC 60870-5-104、DL/T 645、Modbus TCP、MQTT/Protobuf）开发，转型端侧 AI 时最忌讳**完全丢掉老本行、去和应届生卷纯 Python 算法调参**。

真实工业现场（变电站安全帽/违章作业识别、输电线路缺陷巡检、工厂传送带异物检测）的边缘盒子，从来不是跑一个 `python detect.py` 就完事了，它面临四大刚性工程约束：

1. **端到端确定性低延迟**：不能只看模型单帧推理 6 ms，结果预处理拷贝占 12 ms、后处理 `Sigmoid/Softmax` 占 8 ms，整条链路 P99 飙到 40 ms 以上。
2. **无堆内存抖动与零泄漏**：工业边缘网关要求 7×24 小时无人值守运行，推理热路径绝不允许每帧 `new`/`malloc` 几 MB 图像缓冲区导致内存碎片化。
3. **多核并发下的帧序一致性**：RK3588 有 3 颗独立 NPU 核心，3 个 Worker 并行推理时，第 102 帧可能比第 101 帧先出结果；如果直接乱序推送给主站或跟踪模块，告警时间线会彻底错乱。
4. **弱网环境下的工业级通信可靠性**：变电站/厂区网络偶发抖动时，推理流水线**绝不能被阻塞在 `send()` 系统调用上**，且断网期间的告警必须落入定长环形缓存，待 TCP 恢复后自动按序补发，配合 CRC16 校验杜绝半包/粘包与字节翻转。

`EdgeVision-GW` 正是围绕这 4 条真实工业红线从零构建的端到端系统。

---

## 2. 系统全局架构蓝图

整个系统分为 **离线模型工具链（Python）** 与 **在线高性能网关（C++17）** 两大部分，并在在线侧采用经典的 **三级异步无锁/有界并发流水线**：

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">OFFLINE · STEP 1</div>
    <div class="step-title">图手术与量化诊断</div>
    <div class="step-desc">切除 YOLOv8 Detect 尾部，导出 6 路规整 4D 张量；静态 INT8 校准 + 逐层 Cosine/SQNR 混合精度回退；可选编译 RK3588 RKNN。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 1 · STEP 2</div>
    <div class="step-title">预分配池 + SIMD 预处理</div>
    <div class="step-desc">固定槽位 <code>FramePool</code> 零分配复用；双线性 Letterbox + AVX2 / ARM NEON 向量化归一化（CHW FP32 或 HWC U8）。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 2 · STEP 3</div>
    <div class="step-title">K 路并发推理后端</div>
    <div class="step-desc">统一 <code>IInferBackend</code> 抽象：PC 端走 ONNX Runtime C++，RK3588 走 RKNN DMA-BUF 零拷贝 + 3 核 NPU 绑定 + 大核亲和。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 3 · STEP 2 &amp; 3</div>
    <div class="step-title">极速 DFL/NMS + 帧序重排</div>
    <div class="step-desc">INT8 整数域阈值剪枝过滤 99%+ 网格，16-bin DFL 解码 + 类别感知 NMS；基于 <code>std::map</code> 严格按 <code>frame_seq</code> 单调输出。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 4 · STEP 4</div>
    <div class="step-title">二进制规约与断网续传</div>
    <div class="step-desc">封装 <code>0x68</code> 帧头 + 紧凑二进制目标数组 + <code>CRC16-Modbus</code>；非阻塞 TCP 后台线程自动重连，断网环形缓存零丢帧。</div>
  </div>
</div>

### 流水线线程与内存流转模型

```text
  [Frame Producer / Camera / Benchmark]
         │  1. pool.acquire() -> FrameSlot* (零堆分配)
         ▼
  ┌──────────────────┐   BoundedQueue<FrameSlot*> (raw_queue_)
  │  Preprocess Thr  │ ──► 双线性 Letterbox + AVX2/NEON 归一化，记录 LetterboxMeta
  └──────────────────┘
         │  2. push(slot) -> BoundedQueue<FrameSlot*> (infer_queue_)
         ├───────────────────┬───────────────────┐
         ▼                   ▼                   ▼
  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
  │ Infer Wkr 0  │    │ Infer Wkr 1  │    │ Infer Wkr 2  │   每 Worker 独占 IInferBackend
  │ (NPU Core 0) │    │ (NPU Core 1) │    │ (NPU Core 2) │   推理结束立即 pool.release(slot)!
  └──────────────┘    └──────────────┘    └──────────────┘
         │                   │                   │
         └───────────────────┴───────────────────┘
                             │  3. push(InferTaskResult) -> post_queue_
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │        Postprocess & Monotonic Reorder Thread          │
  │  6-Tensor DFL Decode -> Inv-Letterbox -> Class NMS     │
  │  std::map<uint64_t, InferResult> 按 frame_seq 严格重排  │
  └────────────────────────────────────────────────────────┘
                             │  4. on_result() -> enqueue_alarm() (< 2 us 非阻塞)
                             ▼
  ┌────────────────────────────────────────────────────────┐
  │   AlarmClient Sender Thread (0x68 + CRC16 + RingBuf)   │ ═══ TCP :9104 ═══► mock_master.py
  └────────────────────────────────────────────────────────┘
```

---

## 3. 完整工程目录结构

接下来的 4 个 Step 会逐一交付以下**全部 21 个文件**。所有头文件、结构体字段、函数签名与 CMake 构建目标均经过全链路对齐验证：

```text
edgevision-gw/
├── CMakeLists.txt                   # Step 4 · Modern CMake（支持 PC ORT / RK3588 RKNN / ASan）
├── cmake/
│   └── toolchain-aarch64.cmake      # Step 4 · ARM64 Linux 交叉编译工具链定义
├── tools/
│   ├── export_yolov8_cut.py         # Step 1 · YOLOv8n 尾部手术导出 6 路 4D ONNX + onnxsim + 精度验证
│   ├── quant_doctor.py              # Step 1 · 静态 INT8 QDQ 量化、逐层 Cosine/SQNR 诊断与混合精度修复
│   ├── build_rknn.py                # Step 1 · RK3588 RKNN INT8 转换脚本（Mean/Std 硬件折叠 + KL 校准）
│   └── mock_master.py               # Step 4 · 模拟电力/工业主站（TCP 9104 端口解包 0x68 帧 + CRC16 校验）
├── include/
│   ├── types.hpp                    # Step 2 · 全链路核心数据结构（LetterboxMeta / FrameSlot / RawOutputTensor 等）
│   ├── preprocess.hpp               # Step 2 · 双线性 Letterbox 与 Scalar / AVX2 / ARM NEON 归一化声明
│   ├── postprocess.hpp              # Step 2 · FP32 & INT8 双路径 YOLOv8 DFL 解码与类别感知 NMS 声明
│   ├── infer_backend.hpp            # Step 3 · 可插拔推理后端抽象接口 IInferBackend 与工厂函数
│   ├── frame_pool.hpp               # Step 3 · 预分配定长内存槽位池 FramePool（推理热路径零 malloc）
│   ├── bounded_queue.hpp            # Step 3 · 线程安全有界环形队列 BoundedQueue<T>（支持优雅排空关闭）
│   ├── pipeline.hpp                 # Step 3 · 三级并发保序流水线 EdgePipeline 与延迟遥测统计声明
│   └── alarm_protocol.hpp           # Step 4 · 紧凑二进制告警协议结构体、CRC16-Modbus 与 AlarmClient 声明
└── src/
    ├── preprocess.cpp               # Step 2 · 完整双线性 Letterbox + Scalar / AVX2 / NEON 向量化核实现
    ├── postprocess.cpp              # Step 2 · 完整 6 张量解析 + 整数域阈值剪枝 + DFL + 逆映射 + Class-Aware NMS
    ├── ort_backend.cpp              # Step 3 · 完整 ONNX Runtime C++ API 推理后端（跨平台 Windows/Linux）
    ├── rknn_backend.cpp             # Step 3 · 完整 RK3588 RKNN DMA-BUF 零拷贝多核后端（USE_RKNN 宏隔离）
    ├── pipeline.cpp                 # Step 3 · 完整三级流水线调度、Linux 大核绑核、帧序重排与 P50/P95/P99 统计
    ├── alarm_client.cpp             # Step 4 · 跨平台非阻塞 TCP 客户端、断网重连状态机与定长离线环形缓存
    └── main.cpp                     # Step 4 · 主程序装配、零依赖 PPM 图像读取/合成压测源与端到端报告输出
```

---

## 4. 双后端开发与交付策略

为了让你**无需等待买开发板、今天就能在电脑上完整跑通所有 C++ 代码与协议闭环**，`EdgeVision-GW` 采用严格的双后端解耦设计：

| 维度 | PC 本地验证模式（默认） | RK3588 板端交付模式 |
| :--- | :--- | :--- |
| **CMake 编译选项** | `-DUSE_ORT=ON -DUSE_RKNN=OFF` | `-DUSE_ORT=OFF -DUSE_RKNN=ON -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64.cmake` |
| **模型文件** | `models/yolov8n_cut_mixed_int8.onnx`（或 `yolov8n_cut.onnx`） | `models/yolov8n_rk3588_int8.rknn` |
| **预处理输出格式** | `CHW FP32`（`input_chw_f32`，经 **x86 AVX2** 向量化除以 `255.0f`） | `HWC UINT8`（`input_hwc_u8`，Mean/Std 由 NPU 硬件折叠，零额外浮点归一化开销） |
| **推理数据通路** | `Ort::Value::CreateTensor` 绑定预分配槽位 → `Ort::Session::Run` | `rknn_create_mem` DMA-BUF 零拷贝内存 → `rknn_mem_sync` → `rknn_run` |
| **后处理路径** | 6 路 `FP32` 张量路径 + 对数阈值预过滤 + DFL + NMS | 6 路 `INT8` 张量路径 + **整数域阈值剪枝** + 局部反量化 DFL + NMS |
| **上层流水线与规约** | **100% 复用同一套 `EdgePipeline`、`FramePool`、`AlarmClient` 代码** | **100% 复用同一套代码，零改动直连真实或模拟主站** |

---

## 5. 环境前置自检命令

在进入 Step 1 之前，请先创建工作目录并检查本机（推荐使用 **VMware Ubuntu 24.04.5 LTS**、原生 Linux 或 WSL2；Windows PowerShell 同样完全兼容）的编译器、CMake 与 Python 环境：

```bash
# 1. 创建完整项目目录骨架
mkdir -p edgevision-gw/{cmake,tools,include,src,models,calib_images,build}
cd edgevision-gw

# 2. 检查 C++17 编译器与 CMake 版本（要求 g++ >= 9 或 clang++ >= 10，cmake >= 3.16）
g++ --version
cmake --version

# 3. 创建隔离的 Python 虚拟环境并安装 Step 1 & Step 4 所需依赖
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install ultralytics onnx onnxsim onnxruntime numpy pillow
```

### 获取 ONNX Runtime C++ SDK（供 Step 3 & Step 4 编译使用）

PC 端 C++ 编译仅需下载官方预编译的 **ONNX Runtime C++ 发行包**（无需从源码编译，解压即用）：

```bash
# 以 Linux x86_64 为例（版本号可按官方最新 Release 替换，推荐 >= 1.17.1）
mkdir -p third_party && cd third_party
wget https://github.com/microsoft/onnxruntime/releases/download/v1.18.1/onnxruntime-linux-x64-1.18.1.tgz
tar -xzf onnxruntime-linux-x64-1.18.1.tgz
mv onnxruntime-linux-x64-1.18.1 onnxruntime
cd ..

# 验证头文件与动态库就位
ls third_party/onnxruntime/include/onnxruntime_cxx_api.h
ls third_party/onnxruntime/lib/libonnxruntime.so
```

::: tip Windows 原生编译用户提示
如果你不使用 VMware/WSL2，而是直接在 Windows 上使用 Visual Studio 2022 + CMake，请从 ONNX Runtime GitHub Releases 下载 `onnxruntime-win-x64-1.18.1.zip` 并解压到 `edgevision-gw/third_party/onnxruntime/`。本项目全部 C++ 代码（包括 `ort_backend.cpp` 宽字符路径与 `alarm_client.cpp` WinSock2 套接字）已原生兼容 Windows 与 Linux 双平台。
:::

环境检查通过后，立刻进入 **[Step 1：YOLOv8 模型导出、ONNX 尾部手术与 INT8 量化诊断修复 →](/projects/edgevision-gw/step1-model-and-quant)**。
