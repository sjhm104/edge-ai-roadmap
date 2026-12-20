# 18 周端侧 AI 部署转型全景路线图与课程依赖表

> **核心设计原则：强耦合、零跳跃、学以致用。**  
> 本站摒弃“只讲概念不落代码”或“贴几段残缺项目片段”的浮躁做法。**18 章核心教程与 2 大旗舰全源码项目（`EdgeVision-GW` + `MiniInfer`）一一咬合**——项目源码里出现的每一个公式、内存布局、SIMD 指令、量化技巧和并发队列，都会在对应的前置教程里从零讲透。

---

## 一、 18 章教程如何严丝合缝支撑两大旗舰实战项目？

在开始学习前，先看清全局依赖地图，你永远不会迷茫“学这一章到底有什么用”：

| 教学模块 | 涵盖章节 | 直接支撑的旗舰项目模块 |
| :--- | :--- | :--- |
| **模块一 · 工程底座与体系结构** | [CH01 环境](/tutorials/01-env-and-toolchain) · [CH02 Roofline](/tutorials/02-hardware-and-roofline) · [CH03 现代 C++17](/tutorials/03-modern-cpp-for-ai) | 为 **两大项目** 提供完整的 Linux/WSL2 编译环境、性能瓶颈分析方法论、RAII 句柄管理、64B 对齐与多线程并发基础 |
| **模块二 · 算子数学与计算细节** | [CH04 Tensor 内存](/tutorials/04-tensor-and-memory-layout) · [CH05 CNN 算子](/tutorials/05-cnn-operators-math) · [CH06 YOLO 全链路](/tutorials/06-vision-yolo-pipeline) · [CH07 Transformer/SLM](/tutorials/07-transformer-and-slm-math) | **CH04/05/07** 直接支撑 **`MiniInfer`** 全部算子数学；**CH06** 直接支撑 **`EdgeVision-GW`** 的 Letterbox 逆映射、DFL 与 NMS 后处理 |
| **模块三 · 计算图与量化深水区** | [CH08 ONNX 图手术](/tutorials/08-onnx-and-graph-surgery) · [CH09 量化原理](/tutorials/09-quantization-principles) · [CH10 掉点急救/INT4](/tutorials/10-quantization-rescue-and-int4) | 直接支撑 **`EdgeVision-GW Step 1`**（YOLOv8 截断导出 + `quant_doctor.py` 敏感度修复）与 **`MiniInfer Step 2`**（INT8 定点 GEMM） |
| **模块四 · 底层算子与引擎内核** | [CH11 Cache 分块 GEMM](/tutorials/11-im2col-and-gemm-opt) · [CH12 AVX2/NEON SIMD](/tutorials/12-simd-neon-and-avx2) · [CH13 DAG/Arena 内存规划](/tutorials/13-engine-internals-memory-plan) · [CH14 CUDA](/tutorials/14-cuda-fundamentals) | 100% 支撑 **`MiniInfer Step 2~4`**（四代进化 SGEMM、Kahn 拓扑排序与 Arena 静态内存复用），同时驱动 **`EdgeVision-GW Step 2`** SIMD 预处理 |
| **模块五 · 工业引擎与板端交付** | [CH15 ORT/NCNN/TRT](/tutorials/15-ort-ncnn-tensorrt) · [CH16 RKNN 零拷贝](/tutorials/16-npu-rknn-zero-copy) · [CH17 流水线与规约](/tutorials/17-pipeline-protocol-profiling) · [CH18 现代 CMake/ASan](/tutorials/18-cmake-cross-compile-delivery) | 100% 支撑 **`EdgeVision-GW Step 3~4`**（可插拔多后端、RK3588 DMA 零拷贝、三级保序流水线、`0x68` 二进制规约与交叉编译交付） |

---

## 二、 为什么你的 C/C++ 与电力通信底子是天然护城河？

| 你已熟悉的通信/嵌入式经验 | 对应的端侧 AI 部署核心概念 | 迁移优势说明 |
| :--- | :--- | :--- |
| **电力规约报文解析**（IEC 104 / Modbus 帧头、大小端、位域拆解） | **张量步长寻址与二进制模型解析**（`NCHW` / `NHWC` / `NC4HW4`、自定义 `.minibin` 权重加载） | 本质都是连续物理内存上的字节偏移与对齐访问 |
| **定点数标度变换**（遥测原始码值 `int16` × 系数 + 偏移 → 物理量） | **INT8 模型量化与定点移位重缩放**（$r = S \cdot (q - Z)$，$M = M_0 \cdot 2^{-n}$） | 秒懂直觉：遥测标度系数就是量化里的 `Scale` 和 `Zero-Point` |
| **串口/网口环形缓冲区与零拷贝收发** | **推理引擎 Arena 内存复用池与 DMA-BUF 零拷贝** | 杜绝运行期 `malloc/free` 抖动，消除 CPU↔NPU 额外拷贝 |
| **多通道采集 + 状态机报文上报并发架构** | **采集 → 多核推理 → 保序后处理三级异步流水线** | 无缝复用有界无锁队列、大核亲和性绑定与断网缓存重传 |

---

## 三、 交互式 18 周通关打卡清单

每天业余投入 **1.5 ~ 2 小时**（周末 4~6 小时敲项目代码），点击下方条目即可打卡并同步至首页进度条：

<ProgressChecklist />

---

## 四、 推荐的“两条腿走路”学习节奏

1. **第 1 ~ 12 周：先拿下硬核造轮子代表作 `MiniInfer`**（零硬件成本！仅需你手头的 Windows WSL2 或任意 Linux PC）：
   - 按顺序精读 **CH01 → CH05 → CH07 → CH09 → CH11 → CH13**，同步动手从零敲完 **[旗舰项目二 · MiniInfer](/projects/mini-infer/)** 的全部 4 个 Step。
   - 验收成果：在终端看到自己纯手写的 C++17 推理引擎加载真实 PyTorch `ResNet-18` 权重，输出误差 `< 1e-5` 的图像分类结果，并打印出 20 倍+ 的 GEMM 加速比与 75%+ 的内存复用压缩率！
2. **第 13 ~ 17 周：攻克工业生产落地代表作 `EdgeVision-GW`**：
   - 精读 **CH06 → CH08 → CH10 → CH15 → CH18**，动手敲完 **[旗舰项目一 · EdgeVision-GW](/projects/edgevision-gw/)**。
   - 验收成果：先在 PC 上用 ONNX Runtime 后端 100% 跑通 YOLOv8 截断模型、量化掉点修复、AVX2 SIMD 预处理、三级保序流水线与二进制 TCP 告警主站联调；若此时入手了 RK3588 开发板，直接开启 `-DUSE_RKNN=ON` 交叉编译上板，瞬间解锁三核 NPU 零拷贝 85+ FPS 实战履历！
3. **第 18 周：作品集打磨与求职突围**：
   - 将两个完整可运行仓库整理好 `README.md`、架构图与实测 Benchmark 表格，精读 [本科突围与高频面试真题](/roadmap/interview-guide)，精准投递智驾 Tier1、机器人/无人机、芯片原厂 SDK 与头部 AIoT 岗位。
