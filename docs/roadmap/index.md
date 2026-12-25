# 30 周端侧 AI × 机器人与具身智能路线图与课程依赖表

> **战略定位：双方向融合，攻守兼备。**  
> 本站完整整合面向 **C/C++ 与工业通信工程师** 的高壁垒成长路线——**Track A（传统视觉/NPU 工业网关，本科转行最稳健跳板）**、**Track B（层级 B 端侧 LLM/VLM/稀疏 MoE C++ 工程化，卡位 2026 前沿）** 与 **Track C（ROS 2 Jazzy + SocketCAN + MuJoCo + 双系统 VLA 具身控制部署，高壁垒稀缺延伸）**。用 **30 章严密核心教程** 严丝合缝支撑 **4 大全源码旗舰项目**。

---

## 一、 为什么你的电力通信 / C++ 背景切入双方向极其占优势？

| 你现有的硬技能 | 在端侧 AI（CV/LLM）里的复用 | 在机器人 / 具身智能里的复用 |
| :--- | :--- | :--- |
| **`IEC 104 / Modbus` 报文解析与 CRC 校验** | 工业视觉告警网关 `0x68`/CRC16 规约、断网续传 | `SocketCAN` / `MIT 8B` 电机帧位域打包、EtherCAT PDO/SDO、超时重连 |
| **定点标度与量纲换算** | 模型 INT8 量化 `scale/zero_point` 与 Q4 反量化 | 关节位置/速度/力矩整型 ↔ 浮点物理量映射（防溢出钳位） |
| **环形缓冲、线程同步与内存池** | 视频采集/NPU 推理三级保序流水线、Arena 内存规划 | 双系统 VLA `Action Chunk` 无锁双缓冲、零堆分配 500 Hz 实时环 |
| **看门狗（Watchdog）与故障保护逻辑** | 推理服务卡顿检测、热稳态降频与断链自恢复 | 推理超时/CAN 丢帧切入**主动阻尼（Active Damping）安全状态机** |

---

## 二、 2026 新小模型（`Qwen4-35B-A3B`、`Mistral-5-Nano` 等）改变了什么？

| 2026 新范式变化 | 代表模型 | 对端侧 C++ 部署工程的直接影响 | 本站对应章节 |
| :--- | :--- | :--- | :--- |
| **混合线性注意力**（`Gated DeltaNet` + `QSA` / `Gated Attention` 3:1） | `Qwen3.5`（0.8B–9B）、`Qwen4-35B-A3B` | **状态不再只是 KV Cache**！线性层使用**固定大小循环状态**，做 Prefix Caching 必须保存双轨快照且不能随意按 Token 截断 | [CH08 · Gated DeltaNet 与 QSA](/tutorials/08-hybrid-linear-attention-deltanet) |
| **稀疏 MoE 路由**（总参巨大，单步激活极小） | `Qwen4-35B-A3B`（35B/3B）、`Mistral-5-Nano`（95.2B/6.7B） | **总参决定能不能装进内存，激活参决定 Decode 吐字速度**！`CPU+GPU 混合卸载（Offload）` 与专家权重布局变成必修课 | [CH09 · 稀疏 MoE 与查表](/tutorials/09-moe-engram-multimodal-mtp) · [CH20](/tutorials/20-llamacpp-cpp-api-and-offload) |
| **超大静态 N-Gram 查表**（PLE / Engram） | `Qwen4-35B-A3B`（额外 ~20B 查表） | 查表几乎不耗算力，非常适合通过 OS `mmap` **独立常驻 Host RAM**，节省宝贵显存 | [CH09](/tutorials/09-moe-engram-multimodal-mtp) · [EdgeLLM Step 1](/projects/edgellm-runtime/step1-model-quant-and-memory) |
| **原生多模态 + 可调 Thinking 推理深度** | `Qwen3.5`、`Qwen4-35B-A3B`、`Mistral-5-Nano` | 端侧必须控制视觉 Token 预算，并支持按场景动态切换 `reasoning_effort` / `` `<think>` `` 开关防止简单指令白白耗电 | [CH22 · Thinking 与工具调用](/tutorials/22-llm-runtime-opt-and-tooling) |
| **原生 MTP（多 Token 预测）与 GBNF 工具调用** | `Qwen4-35B-A3B` 等 | 用投机解码一次验证多 Token 突破带宽墙；用文法约束让 `0.8B/2B` 小模型实现 **100% 合法结构化设备控制** | [CH22](/tutorials/22-llm-runtime-opt-and-tooling) · [EdgeLLM Step 3](/projects/edgellm-runtime/step3-thinking-grammar-and-tools) |
| **具身 VLA 双系统异步解耦** | `OpenVLA`、`π0`、`ACT` | 非实时域（20–50 Hz）输出 `Action Chunk`，实时域（500 Hz–1 kHz）做时间集成与安全阻尼兜底 | [CH29 · VLA 双系统](/tutorials/29-embodied-vla-dual-system) · [CH30](/tutorials/30-robot-safety-fsm-and-delivery) |

---

## 三、 30 章教程与四大旗舰项目 1-to-1 依赖地图

| 教学模块 | 涵盖章节 | 直接支撑的旗舰项目 |
| :--- | :--- | :--- |
| **模块一 · 工程底座与硬件体系** | [CH01 环境](/tutorials/01-env-and-toolchain) · [CH02 Roofline](/tutorials/02-hardware-and-roofline) · [CH03 现代 C++17](/tutorials/03-modern-cpp-for-ai) | 全部四大项目共用的 **Ubuntu 24.04.5 LTS** 环境、性能模型与 C++17 底层内功 |
| **模块二 · 视觉算子与检测链路** | [CH04 Tensor](/tutorials/04-tensor-and-memory-layout) · [CH05 CNN](/tutorials/05-cnn-operators-math) · [CH06 YOLO 全链路](/tutorials/06-vision-yolo-pipeline) | **`EdgeVision-GW`** 前后处理 + **`MiniInfer`** CNN 算子 |
| **模块三 · 现代小模型架构** | [CH07 Transformer](/tutorials/07-transformer-and-slm-math) · [CH08 Gated DeltaNet/QSA](/tutorials/08-hybrid-linear-attention-deltanet) · [CH09 MoE/PLE/MTP](/tutorials/09-moe-engram-multimodal-mtp) | **`EdgeLLM-Runtime`**（架构与内存精算）+ **`MiniInfer Step 4`** |
| **模块四 · 计算图与全栈量化** | [CH10 ONNX](/tutorials/10-onnx-and-graph-surgery) · [CH11 量化原理](/tutorials/11-quantization-principles) · [CH12 掉点急救](/tutorials/12-quantization-rescue-and-int4) · [CH13 GGUF/imatrix/AWQ/KV](/tutorials/13-llm-quant-gguf-awq-kvcache) | **`EdgeVision-GW Step 1`** + **`EdgeLLM-Runtime Step 1`** + **`MiniInfer Step 2`** + **`EmbodiedCtrl-VLA Step 1`** |
| **模块五 · 底层加速与引擎内核** | [CH14 分块 GEMM](/tutorials/14-im2col-and-gemm-opt) · [CH15 AVX2/NEON](/tutorials/15-simd-neon-and-avx2) · [CH16 DAG/Arena](/tutorials/16-engine-internals-memory-plan) · [CH17 CUDA](/tutorials/17-cuda-fundamentals) | **`MiniInfer Step 2–4`** + **`EdgeVision-GW Step 2`** |
| **模块六 · 工业引擎与系统交付** | [CH18 ORT/NCNN/TRT](/tutorials/18-ort-ncnn-tensorrt) · [CH19 RKNN 零拷贝](/tutorials/19-npu-rknn-zero-copy) · [CH20 llama.cpp](/tutorials/20-llamacpp-cpp-api-and-offload) · [CH21 跨端 LLM](/tutorials/21-cross-platform-llm-engines) · [CH22 优化与工具](/tutorials/22-llm-runtime-opt-and-tooling) · [CH23 流水线/规约](/tutorials/23-pipeline-protocol-profiling) · [CH24 CMake/ASan](/tutorials/24-cmake-cross-compile-delivery) | **`EdgeVision-GW Step 3–4`** + **`EdgeLLM-Runtime Step 2–4`** |
| **模块七 · 机器人与具身智能工程** | [CH25 ROS 2 Jazzy](/tutorials/25-ros2-dds-realtime-comms) · [CH26 SocketCAN/实时环](/tutorials/26-socketcan-ethercat-realtime-loop) · [CH27 运动学/TF2](/tutorials/27-kinematics-tf-sensor-sync) · [CH28 SLAM/MuJoCo](/tutorials/28-slam-nav2-and-mujoco-sim) · [CH29 VLA 双系统](/tutorials/29-embodied-vla-dual-system) · [CH30 安全 FSM](/tutorials/30-robot-safety-fsm-and-delivery) | **`EmbodiedCtrl-VLA Step 1–4`**（100% 在 VMware Ubuntu 24.04.5 纯 CPU 闭环） |

---

## 四、 交互式 30 周双方向通关打卡清单

点击条目即可打卡并同步至首页进度条（本地浏览器存储，隐私安全）：

<ProgressChecklist />

---

## 五、 推荐投递与学习策略（三池分层，稳进高增）

- **Track A · 主线稳健池（先稳稳跳出电力制造业）**：用 **`EdgeVision-GW` + `MiniInfer`** 主投工业视觉、安防边缘计算、智驾感知 Tier 1 与国产芯片 SDK 岗——原有通信协议与 C++ 底座直接加分。
- **Track B · 前沿端侧 LLM 池（层级 B 工程化）**：用 **`EdgeLLM-Runtime` + `MiniInfer`** 加投 AI PC 客户端、智能座舱端侧助手、AI 硬件与端侧多模态应用工程岗；积累 1–2 年履历后向算子/内核研发跃迁。
- **Track C · 机器人与具身智能高壁垒池**：在完成 Track A 底座后，用 **`EmbodiedCtrl-VLA` + `EdgeVision-GW`** 投递人形/四足/协作机械臂公司的 **ROS 2 中间件工程师、实时运控软件工程师、具身 VLA 板端部署工程师**——同时懂“CAN/DDS 硬实时”与“ONNX/TRT 推理优化”的本科 C++ 候选人在 2026 市场极度稀缺！
