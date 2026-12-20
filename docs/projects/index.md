# 四大简历级板端实战项目总览与硬件实验室选型

> **核心理念**：本科学历求职端侧 AI，简历上的项目**宁缺毋滥**。与其罗列五个只调了 Python API 的玩具 Demo，不如吃透下面四个**有架构深度、有底层 C++17 代码、有优化前后硬指标对比**的工程代表作（选做其中 **2 ~ 3 个** 放到你的 GitHub 并附带详细 README 与压测图表，足以通过绝大多数一线硬件/车载/机器人厂简历关）。

---

## 一、 四大实战项目能力覆盖矩阵

| 项目编号与名称 | 核心考察能力标签 | 硬件依赖要求 | 建议放入简历顺序 |
| :--- | :--- | :--- | :--- |
| **[P1 · 工业边缘视觉巡检智能网关](/projects/p1-edge-vision-gateway)** | `YOLOv8 截断改图` · `RK3588 三核 NPU / NCNN` · `C++17 多线程流水线` · **`工业通信规约二进制上报`** | RK3588/RK3576 开发板（无板可用 Linux PC + NCNN 跑通全套流水线） | **第 1 主打项目**（完美衔接你原有的通信协议与 C++ 履历！） |
| **[P2 · INT8 量化掉点诊断与混合精度工具](/projects/p2-quantization-rescue)** | `PTQ 校准` · `逐层余弦相似度 & SQNR 扫描` · `敏感层定位` · `FP16+INT8 混合精度` | **零硬件成本**（纯 PC CPU / 免费 Colab GPU 即可完整复现） | **第 2 核心项目**（直击 90% 面试官必问的量化排障痛点） |
| **[P3 · 从零手写 C++17 / NEON 推理内核](/projects/p3-custom-simd-operators)** | `手写 Tensor 与内存池` · `DAG 拓扑执行器` · `Im2Col + SGEMM` · `ARM NEON / OpenMP` · `Google Benchmark` | **零硬件成本**（本地 PC x86 或任意 ARM Linux / 树莓派均可跑） | **硬核加分轮子**（彻底粉碎“本科生不懂框架底层”的刻板印象） |
| **[P4 · 端侧离线大模型 C++ 流式推理终端](/projects/p4-edge-llm-assistant)** | `Qwen 1.5B/3B` · `llama.cpp C API / RKLLM` · `GGUF Q4_K_M` · `Prefix Cache 首字加速` · `JSON 语法约束` | 任意笔记本电脑或 4GB+ 内存的 ARM 开发板 | **前沿热点项目**（对口智能座舱、机器人与 AI 硬件新兴高薪岗） |

---

## 二、 几百元搭起个人端侧 AI 硬件实验室：开发板避坑指南

不要一上来花几千块买昂贵的新款开发套件！按以下性价比阶梯按需配置即可：

| 预算档位 | 推荐硬件型号 | 核心算力规格 | 适合练习的工具链 | 选购避坑提示 |
| :--- | :--- | :--- | :--- | :--- |
| **0 元起步档** | 现有个人电脑开启 **WSL2 (Ubuntu 22.04/24.04)** + Google Colab 免费 T4 GPU | x86 多核 CPU + 云端 NVIDIA T4 (INT8 Tensor Core) | `ONNX`、`ncnn`、`MNN`、`llama.cpp`、`TensorRT` | 前 6 周完全够用！先在 PC 上把图优化、量化与 C++ 框架练熟 |
| **300 ~ 450 元甜点档** | **瑞芯微 RK3576 开发板**（如香橙派 / 鲁班猫 / 瑞莎对应型号，4GB/8GB 内存） | 4×A72 + 4×A53 + **6 TOPS NPU**（支持 INT4/INT8/FP16 与端侧 LLM） | `rknn-toolkit2`、`rkllm`、`ARM NEON`、`RGA` | 架构比老芯片更新，原生支持 INT4 大模型，性价比极高 |
| **500 ~ 750 元全能旗舰档** | **瑞芯微 RK3588 / RK3588S 开发板**（建议 **8GB 内存版**，方便同时跑 3B 大模型） | 4×A76 + 4×A55 + **6 TOPS 三核独立 NPU** + Mali-G610 GPU | `rknn-toolkit2`、`rkllm`、三核并发流水线、OpenCL | **国内边缘计算与机器人行业事实标准板**，社区排障资料最多，二手回血也极快 |
| **1200 ~ 1800 元车载智驾进阶档** | 二手 **NVIDIA Jetson Orin Nano (8GB)** | 6 核 ARM A78AE + **1024 核 Ampere GPU (40 TOPS INT8)** | `CUDA`、`TensorRT`、`Nsight Systems`、`Triton` | 专门冲刺 **自动驾驶域控（Orin 平台）** 岗位的同学可选，否则先买 RK3588 足够 |

::: tip 开发连板最高效姿势
开发板买回来**不需要接显示器和键鼠**！一根网线插在家里路由器上（或 Type-C 虚拟网卡直连电脑），在 VS Code / Antigravity 里开启 **Remote - SSH** 连上去运行与 `gdb` / `perf` 调试，主工程代码一律在宿主机 WSL2 上交叉编译后秒传开发板，体验丝滑如本地。
:::
