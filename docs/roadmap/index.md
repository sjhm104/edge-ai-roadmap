# 16 周端侧 AI 部署转型全景路线图

> **定位坐标**：面向拥有 **C/C++ 与底层通信协议/嵌入式基础** 的工程师。  
> **核心策略**：绕开硕博内卷的“云端炼丹发论文”赛道，直击企业最缺人的 **“模型压缩量化 + 异构推理引擎 + 底层算子与 C++ 系统调优”** 硬核工程岗。

---

## 一、 为什么你的 C/C++ 与通信协议底子是“降维打击”？

很多从互联网业务或纯 Python 算法转端侧部署的同学，一碰到指针生命周期、字节对齐、交叉编译和板端内存溢出就寸步难行。而你在电力通信研发中积累的底层肌肉记忆，恰好与端侧 AI 核心概念一一对应：

| 你已熟悉的通信/嵌入式经验 | 对应的端侧 AI 部署核心概念 | 迁移难度与优势说明 |
| :--- | :--- | :--- |
| **电力规约报文解析**（如 IEC 104 / Modbus 帧头、字节序、位域拆解） | **张量内存布局与模型二进制解析**（`NCHW` / `NHWC` / `NC4HW4`、GGUF / ONNX Protobuf 结构） | **极易迁移**：本质都是连续物理内存上的字节偏移（Stride）与对齐访问 |
| **定点数标度变换**（遥测原始码值 `int16` × 比例系数 + 偏移量 → 物理工程值） | **INT8 / INT4 模型量化与反量化**（$r = S \cdot (q - Z)$，定点乘加替代浮点运算） | **秒懂直觉**：电力遥测标度系数就是量化里的 `Scale` 和 `Zero-Point`！ |
| **串口/网口环形缓冲区（RingBuffer）与零拷贝收发** | **推理引擎 Arena 内存池与 CPU↔NPU DMA 零拷贝** | **核心壁垒**：避免高频 `malloc/free` 碎片，消除跨异构核 `memcpy` 开销 |
| **多通道采集 + 规约解析 + 状态机上报并发架构** | **视频流解码 → 预处理 → 多核 NPU 推理 → NMS 后处理异步流水线** | **无缝复用**：利用有界无锁队列（Lock-free Queue）或双缓冲（Ping-Pong）隐藏 I/O 延迟 |
| **板卡 Linux 交叉编译、驱动联调与看门狗守护** | **aarch64 工具链构建 NCNN / RKNN / llama.cpp 及工业边缘网关交付** | **企业刚需**：算法工程师最头疼的板端环境与稳定性，正是你的主场 |

::: tip 转型第一原则：做减法，不走弯路
- **不需要学什么**：不需要手推复杂的反向传播梯度公式、不需要买多卡服务器从头预训练模型、不需要深究花哨的损失函数改进技巧。
- **必须死磕什么**：**计算图结构（ONNX）**、**INT8/INT4 量化与掉点修复**、**至少两款主流推理框架源码与 C++ 封装（NCNN / TensorRT / RKNN）**、**ARM NEON / CUDA 硬件加速**、**可量化的 Profiling 性能调优指标**。
:::

---

## 二、 交互式 16 周通关打卡清单

每天投入 **1.5 ~ 2 小时**（周末投入 4~6 小时实操板端代码），按下面 16 个里程碑稳步推进。点击任意条目即可标记完成，进度自动保存在本地浏览器：

<ProgressChecklist />

---

## 三、 四大阶段详细执行指南与时间分配

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">PHASE 01 · 第 1-4 周</div>
    <div class="step-title">体系结构与计算图</div>
    <div class="step-desc">吃透 Roofline 访存瓶颈、Tensor 内存排布与 ONNX 图融合改写。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">PHASE 02 · 第 5-7 周</div>
    <div class="step-title">模型量化深水区</div>
    <div class="step-desc">攻克 PTQ 校准、QAT 微调与逐层敏感度混合精度急救。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">PHASE 03 · 第 8-12 周</div>
    <div class="step-title">推理引擎与底层算子</div>
    <div class="step-desc">NCNN / TensorRT / RKNN 上板零拷贝，手写 ARM NEON 与轻量推理核。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">PHASE 04 · 第 13-16 周</div>
    <div class="step-title">多线程系统与大模型</div>
    <div class="step-desc">打满多核 NPU 流水线，部署端侧 SLM 大模型，打磨作品集拿 Offer。</div>
  </div>
</div>

### 阶段一：打通“算法模型 → 计算图”的桥梁（第 1 ~ 4 周）

1. **硬件第一性原理（Week 1）**：精读 [第 01 章：端侧硬件体系与 Roofline 模型](/tutorials/01-mindset-and-arch)。搞清楚为什么 `1x1` 卷积、`3x3` 普通卷积和 Depthwise 卷积在开发板上耗时天差地别（算力受限 vs 带宽受限）。
2. **内存视角看网络（Week 2）**：精读 [第 02 章：写给 C++ 工程师的网络与内存布局](/tutorials/02-dl-and-model-arch)。只把神经网络当成有向无环图（DAG）里的数据流变换，亲手用 C++17 写一个 200 行的 `Tensor<float>` 类，支持 `NCHW` 转 `NHWC`。
3. **ONNX 枢纽实战（Week 3 ~ 4）**：精读 [第 03 章：ONNX 中间表示与计算图融合](/tutorials/03-onnx-and-graph-opt)。安装 PyTorch（仅 CPU 版即可）与 `onnx`、`onnxsim`、`onnxruntime`，配合网页版 [Netron](https://netron.app) 拆解 ResNet-18 与 YOLOv8n 的每一个节点，手写脚本完成 `Conv + BatchNorm` 权重折叠。

### 阶段二：建立核心竞争壁垒——模型量化（第 5 ~ 7 周）

面试端侧岗位时，**“量化后精度掉点怎么排查？”** 是出现率超过 90% 的必考题。

1. **吃透量化数学与硬件执行（Week 5）**：精读 [第 04 章：模型量化原理与掉点急救 SOP](/tutorials/04-quantization-deep-dive)。区分 Per-Tensor 与 Per-Channel 量化，写一个 100 行 Python 脚本验证 MinMax、Percentile 与 KL 散度三种校准截断策略的量化误差差异。
2. **完成简历项目二（Week 6 ~ 7）**：动手复现 [实战项目 P2：INT8 量化掉点诊断与混合精度工具](/projects/p2-quantization-rescue)。计算每一层 FP32 与 INT8 输出张量的余弦相似度（Cosine Similarity），定位 Top-5 敏感算子回退至 FP16，生成一份图文并茂的调优实验记录放到你的 GitHub 上。

### 阶段三：推理引擎、国产 NPU 上板与底层算子（第 8 ~ 12 周）

建议在此时花 **350 ~ 550 元** 入手一块 **RK3588 或 RK3576 开发板**（如香橙派 Orange Pi 5 / 鲁班猫 LubanCat 4 / 瑞莎 Rock 5，自带 6 TOPS NPU 与四核 A76 + 四核 A55，生态文档极丰富）。如果暂时不买板子，可先在本地 x86 Linux（WSL2）+ `NCNN` / `ONNX Runtime` + 云端免费 T4 GPU（Colab / Kaggle）练 `TensorRT`。

1. **C++17 封装主流推理引擎（Week 8）**：精读 [第 05 章：主流推理引擎与 C++17 封装实战](/tutorials/05-inference-engines)。彻底告别全局变量和裸指针，用 RAII 管理权重、上下文与显存缓冲区。
2. **板端 NPU 全链路与零拷贝（Week 9 ~ 10）**：精读 [第 06 章：国产 NPU 架构与 RKNN 板端零拷贝](/tutorials/06-npu-toolchain-rknn)。对比普通 API 与基于物理连续内存（DMA-BUF）的 `Zero-Copy` 接口在 1080P 图像输入下的延迟差距。
3. **SIMD 向量化与自研推理核（Week 11 ~ 12）**：精读 [第 07 章：ARM NEON 指令集与 CUDA 算子加速](/tutorials/07-simd-neon-cuda)，并完成 [实战项目 P3：从零手写 C++17 / NEON 推理内核（Mini-Infer）](/projects/p3-custom-simd-operators)。对于本科学历候选人，**GitHub 上有一个代码规范、带单元测试与 Benchmark 的手写 C++ 推理框架**，杀伤力远超十门网课证书。

### 阶段四：高吞吐系统流水线、端侧大模型与求职冲刺（第 13 ~ 16 周）

1. **打满芯片算力并融合原行业优势（Week 13）**：精读 [第 08 章：高吞吐 C++ 内存池与多线程流水线](/tutorials/08-cpp-pipeline-engineering)，完成 [实战项目 P1：工业边缘视觉巡检智能网关](/projects/p1-edge-vision-gateway)。将单线程串行的 18 FPS 推升至三核 NPU 并行流水线的 85+ FPS，并用你拿手的通信规约报文把结构化告警发出去！
2. **拥抱端侧大模型（SLM）新浪潮（Week 14）**：精读 [第 09 章：端侧大模型部署与极致压缩](/tutorials/09-on-device-llm)，完成 [实战项目 P4：端侧离线大模型 C++ 流式推理终端](/projects/p4-edge-llm-assistant)。在板端或笔记本 CPU/NPU 上用 C++ 跑通 Qwen2.5/Qwen3 1.5B~3B INT4 推理，实测首字延迟（TTFT）与解码吞吐（TPS）。
3. **工程规范与求职收官（Week 15 ~ 16）**：精读 [第 10 章：现代 CMake、交叉编译与工程化交付](/tutorials/10-build-and-cross-compile) 以及 [本科突围与高频面试真题](/roadmap/interview-guide)，整理 3~4 个公开高质量 GitHub 仓库与性能剖析报告，启动精准投递。

---

## 四、 每周时间管理模板（在职“骑驴找马”版）

- **周一至周五（每晚 20:30 ~ 22:30，共 10 小时）**：
  - 前 40 分钟：阅读本站对应章节教程，拿纸笔手画内存排布图或量化数据流图。
  - 后 80 分钟：在 WSL2 Ubuntu 或 SSH 连入开发板上敲 C++ / Python 实验代码，每天至少提交一次 Git Commit。
- **周六（4 小时整块时间）**：
  - 攻克综合项目模块（如接通双缓冲队列、跑量化敏感度扫描、用 `perf` 抓火焰图）。
- **周日（2 小时复盘沉淀）**：
  - 将本周踩过的坑（例如：某个算子在 RKNN 上回退到了 CPU、或者 `NHWC` 对齐步长算错导致花屏）以及优化前后的耗时对比表，直接写成一篇新 Markdown 笔记更新到你这个个人网站上！
