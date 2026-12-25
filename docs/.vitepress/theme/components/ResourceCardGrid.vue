<script setup lang="ts">
import { ref, computed } from 'vue'

const props = withDefaults(defineProps<{
  track?: 'edge-ai' | 'embodied'
}>(), {
  track: 'edge-ai'
})

interface ResourceItem {
  title: string
  category: string
  tag: string
  desc: string
  url: string
  mustRead?: boolean
}

const edgeAiCategories = ['全部', '推理引擎', '芯片 NPU SDK', '手写轮子与算子', '公开神课与手册', '剖析工具与模型站']
const embodiedCategories = ['全部', '中间件与总线', '运动学与控制框架', '仿真与 SLAM/导航', '具身 VLA 与模仿/强化学习', '剖析工具与经典神课']

const categories = computed(() =>
  props.track === 'embodied' ? embodiedCategories : edgeAiCategories
)
const activeCategory = ref<string>('全部')
const searchQuery = ref<string>('')

const searchPlaceholder = computed(() =>
  props.track === 'embodied'
    ? '筛选关键词（如 ROS2、MuJoCo、Pinocchio、Nav2、VLA、LeRobot...）'
    : '筛选关键词（如 Qwen4、llama.cpp、RK3588、NEON、量化、TensorRT...）'
)

const edgeAiResources: ResourceItem[] = [
  // 1. 推理引擎 (13)
  {
    title: 'Tencent / ncnn',
    category: '推理引擎',
    tag: '纯 C++ · ARM NEON · Vulkan',
    desc: '端侧 C++ 工程师必读第一源码！无任何第三方依赖，手写极致 ARM NEON 汇编与 NC4HW4 内存排布，配套 PNNX 模型转换神器。',
    url: 'https://github.com/Tencent/ncnn',
    mustRead: true
  },
  {
    title: 'ggml-org / llama.cpp',
    category: '推理引擎',
    tag: '端侧大模型事实标准 · C/C++',
    desc: '纯 C/C++ 实现的大模型跨平台本地推理引擎，定义 GGUF 格式与 K-Quants 量化，支持 ARM NEON DotProd、KleidiAI、CUDA 与 Metal。',
    url: 'https://github.com/ggml-org/llama.cpp',
    mustRead: true
  },
  {
    title: 'alibaba / MNN',
    category: '推理引擎',
    tag: '移动端与 IoT · MNN-LLM',
    desc: '阿里开源轻量级推理引擎，几何计算与静态内存池架构极为优雅，内置高性能端侧大模型与多模态推理套件 MNN-LLM。',
    url: 'https://github.com/alibaba/MNN',
    mustRead: true
  },
  {
    title: 'NVIDIA / TensorRT',
    category: '推理引擎',
    tag: '车载智驾 Orin · GPU 推理王牌',
    desc: '英伟达官方高性能深度学习推理开源组件、Plugin 自定义算子源码与 C++ Samples，投递自动驾驶域控必啃仓库。',
    url: 'https://github.com/NVIDIA/TensorRT',
    mustRead: true
  },
  {
    title: 'microsoft / onnxruntime',
    category: '推理引擎',
    tag: '跨平台通用基准 · QDQ 量化',
    desc: '微软开源跨平台推理引擎，支持通过 Execution Provider 挂载 CPU/CUDA/TensorRT/QNN/CoreML，是精度对齐的黄金标尺。',
    url: 'https://github.com/microsoft/onnxruntime'
  },
  {
    title: 'pytorch / executorch',
    category: '推理引擎',
    tag: 'PyTorch 官方端侧栈',
    desc: 'Meta 推出的新一代 PyTorch 原生移动端、穿戴设备与嵌入式 MCU 端侧部署运行时，无缝衔接苹果 CoreML、高通与 ARM Ethos-U。',
    url: 'https://github.com/pytorch/executorch'
  },
  {
    title: 'mlc-ai / mlc-llm',
    category: '推理引擎',
    tag: '陈天奇团队 · AI 编译器部署',
    desc: '基于 Apache TVM 编译技术栈的大模型通用端侧编译部署引擎，一次编译原生运行于 iOS、Android、WebGPU 与各类 GPU。',
    url: 'https://github.com/mlc-ai/mlc-llm'
  },
  {
    title: 'google-ai-edge / LiteRT-LM',
    category: '推理引擎',
    tag: 'Android · WebGPU · LLGuidance 约束解码',
    desc: 'Google AI Edge 面向端侧生成式大模型的官方编排运行时，采用 .litertlm 自包含包（权重+分词器+元数据），覆盖 Android、ChromeOS、WebGPU 与 Apple Silicon。',
    url: 'https://github.com/google-ai-edge/LiteRT-LM',
    mustRead: true
  },
  {
    title: 'vllm-project / vllm',
    category: '推理引擎',
    tag: '本地工作站 MoE · 高吞吐服务',
    desc: '面向工作站/单节点 GPU 部署 Qwen4-35B-A3B、Mistral-5-Nano 等混合架构与 MoE 模型的高吞吐推理服务引擎（含 PagedAttention 与推理模式解析）。',
    url: 'https://github.com/vllm-project/vllm'
  },
  {
    title: 'sgl-project / sglang',
    category: '推理引擎',
    tag: 'RadixAttention 前缀复用 · 结构化输出',
    desc: '高性能本地大模型推理框架，以 RadixAttention 自动前缀复用和极速约束解码闻名，适合与 llama.cpp 做工作站吞吐基准对比。',
    url: 'https://github.com/sgl-project/sglang'
  },
  {
    title: 'google-ai-edge / LiteRT (TFLite)',
    category: '推理引擎',
    tag: 'Android · MCU 超低功耗',
    desc: 'Google 官方端侧推理运行时（原 TensorFlow Lite），在手机端与百 KB 内存级微控制器（TFLite Micro）拥有极广覆盖。',
    url: 'https://github.com/google-ai-edge/LiteRT'
  },
  {
    title: 'openvinotoolkit / openvino',
    category: '推理引擎',
    tag: 'Intel AI PC · 工控机加速',
    desc: '在工业视觉 x86 工控机与 Intel Core Ultra (CPU + iGPU + NPU) 上压榨推理吞吐的首选官方套件，自带强大的 NNCF 量化压缩库。',
    url: 'https://github.com/openvinotoolkit/openvino'
  },
  {
    title: 'OpenPPL / ppl.nn',
    category: '推理引擎',
    tag: '商汤开源 · 现代 C++ 架构',
    desc: '商汤高性能推理引擎，纯现代 C++ 编写，代码规范清晰，适合学习工业级图优化与多后端调度设计。',
    url: 'https://github.com/OpenPPL/ppl.nn'
  },
  {
    title: 'NVIDIA / TensorRT-LLM',
    category: '推理引擎',
    tag: '大模型高性能 CUDA 内核',
    desc: '融合 In-flight Batching、Paged KV Cache、FP8/INT4 AWQ 量化的极致大模型推理库（支持 Jetson AGX Orin）。',
    url: 'https://github.com/NVIDIA/TensorRT-LLM'
  },
  {
    title: 'PaddlePaddle / Paddle-Lite',
    category: '推理引擎',
    tag: '国产芯片广泛适配',
    desc: '飞桨轻量化端侧推理引擎，针对国内大量 ARM 工控板与国产 NPU 做了开箱即用的 OCR 与检测模型适配。',
    url: 'https://github.com/PaddlePaddle/Paddle-Lite'
  },
  {
    title: 'Tencent / TNN',
    category: '推理引擎',
    tag: '移动端跨平台视觉',
    desc: '腾讯优图与微信团队联合开源的移动端统一推理框架，针对手机 CPU/GPU 算子调优有丰富参考实现。',
    url: 'https://github.com/Tencent/TNN'
  },

  // 2. 芯片 NPU SDK 与实战生态 (14)
  {
    title: 'airockchip / rknn-toolkit2',
    category: '芯片 NPU SDK',
    tag: '瑞芯微 RK3588 / RK3576 必备',
    desc: '瑞芯微官方第二代 NPU 模型转换、INT8 混合精度量化、连板性能剖析与板端 C/C++ Runtime API（librknnrt）核心仓库。',
    url: 'https://github.com/airockchip/rknn-toolkit2',
    mustRead: true
  },
  {
    title: 'airockchip / rknn_model_zoo',
    category: '芯片 NPU SDK',
    tag: '官方板端 C++ 零拷贝范例库',
    desc: '包含 YOLOv5/v8/v11、PP-OCR、ResNet、Seg、Whisper 等数十个模型在 RK3588 上的完整导出改图脚本与 C++ RGA 零拷贝代码！',
    url: 'https://github.com/airockchip/rknn_model_zoo',
    mustRead: true
  },
  {
    title: 'airockchip / rknn-llm (RKLLM)',
    category: '芯片 NPU SDK',
    tag: 'RK3588 NPU 跑端侧大模型',
    desc: '瑞芯微官方端侧大语言模型与多模态 VLM 部署工具链，支持将 Qwen / DeepSeek 蒸馏小模型量化为 W4A16 在板端 NPU 低功耗流式推理。',
    url: 'https://github.com/airockchip/rknn-llm'
  },
  {
    title: 'NVIDIA Jetson AI Lab',
    category: '芯片 NPU SDK',
    tag: 'Orin 车载与具身机器人官方站',
    desc: '英伟达官方边缘 AI 实验室教程库，涵盖 Jetson Orin 上部署 VLA 机器人模型、SLM、VLM、TensorRT 与 ROS2 硬件加速实战。',
    url: 'https://www.jetson-ai-lab.com/',
    mustRead: true
  },
  {
    title: 'AXERA-TECH / ax-samples',
    category: '芯片 NPU SDK',
    tag: '爱芯元智 NPU · 代码极优雅',
    desc: '国产黑马芯片爱芯元智（AX650N / AX630C）官方 C++ 板端部署示例集，代码简洁工整，非常适合参考工业级视觉部署写法。',
    url: 'https://github.com/AXERA-TECH/ax-samples'
  },
  {
    title: 'Qualcomm AI Hub & QNN Docs',
    category: '芯片 NPU SDK',
    tag: '高通骁龙手机 · 8295 智能座舱',
    desc: '高通官方端侧模型量化编译云测平台与 Qualcomm AI Engine Direct (QNN) Hexagon NPU 开发文档，手机厂与车企座舱岗位必看。',
    url: 'https://aihub.qualcomm.com/'
  },
  {
    title: '华为昇腾 Ascend CANN 开发者社区',
    category: '芯片 NPU SDK',
    tag: '达芬奇架构 · ATC / AscendCL',
    desc: '华为昇腾边缘（香橙派 AIpro / Atlas 200I）官方工具链文档、AscendCL C++ 零拷贝接口与 Ascend C 自定义算子教程。',
    url: 'https://www.hiascend.com/developer'
  },
  {
    title: '地平线 Horizon OpenExplorer 社区',
    category: '芯片 NPU SDK',
    tag: '征程系列智驾芯片 · RDK 开发板',
    desc: '国产智驾芯片主力地平线天工开物（OpenExplorer）PTQ/QAT 量化手册与 RDK X3/X5 机器人开发板 C++ 部署指南。',
    url: 'https://developer.d-robotics.cc/'
  },
  {
    title: 'ARM-software / kleidiai',
    category: '芯片 NPU SDK',
    tag: 'ARM 官方大模型微内核库',
    desc: 'ARM 官方专门为端侧 AI 框架（已集成至 llama.cpp / ExecuTorch / MediaPipe）打造的高性能 INT4/INT8 SME2 & NEON 矩阵乘微内核。',
    url: 'https://github.com/ARM-software/kleidiai'
  },
  {
    title: 'apple / coremltools',
    category: '芯片 NPU SDK',
    tag: 'Apple Neural Engine (ANE)',
    desc: '苹果官方模型转换与 4-bit 调色板量化（Palettization）工具包，将 PyTorch 模型极致压榨运行于 Apple Silicon ANE 神经引擎。',
    url: 'https://github.com/apple/coremltools'
  },
  {
    title: 'espressif / esp-dl',
    category: '芯片 NPU SDK',
    tag: '乐鑫 ESP32-S3 / P4 · MCU 端侧',
    desc: '乐鑫官方面向几十元级物联网 MCU 的 C++ 深度学习推理与 SIMD 指令集加速库，支持 INT8/INT16 定点手写算子。',
    url: 'https://github.com/espressif/esp-dl'
  },
  {
    title: 'ARM-software / ComputeLibrary (ACL)',
    category: '芯片 NPU SDK',
    tag: 'ARM Cortex-A & Mali GPU 官方算子库',
    desc: 'ARM 官方底层视觉与神经网络算子加速库，包含大量教科书级别的 NEON 汇编与 OpenCL Kernel 实现。',
    url: 'https://github.com/ARM-software/ComputeLibrary'
  },
  {
    title: 'airockchip / librga',
    category: '芯片 NPU SDK',
    tag: '2D 硬件图像缩放/旋转/转色域',
    desc: '瑞芯微独立硬件 RGA（Raster Graphic Acceleration）C/C++ 库，不占一滴 CPU/NPU 算力完成 1080P NV12↔RGB 与 Letterbox 缩放。',
    url: 'https://github.com/airockchip/librga'
  },
  {
    title: 'NVIDIA-AI-IOT / jetson_benchmarks',
    category: '芯片 NPU SDK',
    tag: 'DLA + GPU 并发调优基准',
    desc: '英伟达官方 Jetson 平台同时压满 GPU 与两颗独立 DLA（深度学习加速器）的端侧异构流水线参考代码。',
    url: 'https://github.com/NVIDIA-AI-IOT/jetson_benchmarks'
  },

  // 3. 手写轮子、算子加速与图改写实战 (13)
  {
    title: 'zjhellofss / KuiperInfer',
    category: '手写轮子与算子',
    tag: 'C++17 从零手写推理框架神作',
    desc: '国内端侧求职人手必刷的开源教学项目！带你用现代 C++17 从零写出 Tensor、PNNX 计算图拓扑解析与 YOLOv5/ResNet 完整推理。',
    url: 'https://github.com/zjhellofss/KuiperInfer',
    mustRead: true
  },
  {
    title: 'flame / how-to-optimize-gemm',
    category: '手写轮子与算子',
    tag: '矩阵乘性能优化圣经',
    desc: '德州大学奥斯汀分校出品：一步步用 C 语言将朴素三层循环矩阵乘通过分块（Tiling）、寄存器打包与 SIMD 优化提升数十倍贴近硬件峰值！',
    url: 'https://github.com/flame/how-to-optimize-gemm',
    mustRead: true
  },
  {
    title: 'karpathy / llama2.c',
    category: '手写轮子与算子',
    tag: '700 行纯 C 看懂大模型推理',
    desc: 'Andrej Karpathy 大神仅用单文件 700 行无依赖纯 C 代码完整实现 Llama 架构权重加载、RMSNorm、RoPE、KV Cache 与采样全过程！',
    url: 'https://github.com/karpathy/llama2.c',
    mustRead: true
  },
  {
    title: 'daquexian / onnx-simplifier',
    category: '手写轮子与算子',
    tag: 'ONNX 图折叠必装神器',
    desc: '由 ncnn 核心维护者开发，一键常量折叠并消除 PyTorch 导出 ONNX 中的破碎胶水节点，上板转换前必跑步骤。',
    url: 'https://github.com/daquexian/onnx-simplifier'
  },
  {
    title: 'NVIDIA / TensorRT OSS — onnx-graphsurgeon',
    category: '手写轮子与算子',
    tag: 'ONNX 外科改图利器',
    desc: '比原生 Protobuf API 好用十倍的 ONNX 图增删改查 Python 库，轻松完成截断后处理、替换自定义算子与拓扑清理。',
    url: 'https://docs.nvidia.com/deeplearning/tensorrt/onnx-graphsurgeon/docs/index.html'
  },
  {
    title: 'Popover / CUDA-Pointpillars & NVIDIA CUDA Samples',
    category: '手写轮子与算子',
    tag: 'CUDA 官方核函数范例库',
    desc: '英伟达官方维护的数百个 CUDA C++ 核函数示例，从矩阵转置 Shared Memory Bank Conflict 消除到 Warp Shuffle 规约应有尽有。',
    url: 'https://github.com/NVIDIA/cuda-samples'
  },
  {
    title: 'XL2248 / Gemmology & ARM NEON 优化案例 (nihui 知乎/仓库)',
    category: '手写轮子与算子',
    tag: 'ncnn 作者 nihui 硬核分享',
    desc: '腾讯 ncnn 作者 nihui 的 GitHub 主页与周边工具链（pnnx、ruapu CPU 指令集探测、ncnn Vulkan/NEON 算子实现宝库）。',
    url: 'https://github.com/nihui'
  },
  {
    title: 'mit-han-lab / llm-awq',
    category: '手写轮子与算子',
    tag: 'MIT 韩松团队 · W4A16 量化经典',
    desc: '端侧大模型 INT4 激活感知权重量化（AWQ）与 TinyChat 端侧 C++/CUDA 推理引擎官方开源实现（MLSys 最佳论文）。',
    url: 'https://github.com/mit-han-lab/llm-awq'
  },
  {
    title: 'pytorch / ao (torchao)',
    category: '手写轮子与算子',
    tag: 'PyTorch 原生量化与稀疏库',
    desc: 'PyTorch 官方新一代模型架构优化库，提供简洁易读的 INT4/INT8/FP8 PTQ 与 QAT 量化实现，完美对接 ExecuTorch。',
    url: 'https://github.com/pytorch/ao'
  },
  {
    title: 'onnx / onnx',
    category: '手写轮子与算子',
    tag: 'ONNX 官方算子规范手册',
    desc: '遇到生僻算子属性拿不准语义时，直接查官方 Operators.md 规范定义与各 Opset 版本演进说明。',
    url: 'https://onnx.ai/onnx/operators/'
  },
  {
    title: 'google / benchmark',
    category: '手写轮子与算子',
    tag: 'C++ 微基准压测工业标准',
    desc: '手写完 ARM NEON 或内存池优化后，必须用 Google Benchmark 排除冷启动抖动与编译器死代码消除，输出权威加速比数据。',
    url: 'https://github.com/google/benchmark'
  },
  {
    title: 'cameron314 / readerwriterqueue',
    category: '手写轮子与算子',
    tag: '工业级 C++ 单头文件无锁队列',
    desc: '极致轻量的 C++11/17 无锁环形队列实现，单头文件即可嵌入你的端侧视频采集↔NPU 推理多级流水线。',
    url: 'https://github.com/cameron314/readerwriterqueue'
  },
  {
    title: 'shouxieai / infer (tensorRT_Pro 参考生态)',
    category: '手写轮子与算子',
    tag: 'TensorRT C++ RAII 多流封装',
    desc: '针对车载与工控视觉场景的高吞吐 TensorRT C++ 异步多 Batch 推理与 CUDA 核函数前后处理工程化封装参考。',
    url: 'https://github.com/shouxieai/infer'
  },

  // 4. 公开神课与权威技术手册 (11)
  {
    title: 'MIT 6.5940: TinyML and Efficient Deep Learning Computing',
    category: '公开神课与手册',
    tag: '韩松教授端侧 AI 第一神课',
    desc: 'MIT Song Han 教授主讲（全套免费视频 + PPT + Colab 实验）！系统讲透剪枝、PTQ/QAT 量化、神经架构搜索、端侧 LLM 与硬件加速器原理。',
    url: 'https://efficientml.ai/',
    mustRead: true
  },
  {
    title: 'MLC.ai: Machine Learning Compilation (陈天奇公开课)',
    category: '公开神课与手册',
    tag: '机器学习编译入门天花板',
    desc: 'TVM / llama / MLC-LLM 核心缔造者陈天奇主讲（含中文视频与在线讲义），带你理解高层计算图如何一步步变换为底层循环分块与硬件指令。',
    url: 'https://mlc.ai/zh/',
    mustRead: true
  },
  {
    title: 'Arm Intrinsics 交互式指令集官方速查手册',
    category: '公开神课与手册',
    tag: '写 ARM NEON 代码案头必备',
    desc: 'ARM 官方在线速查表：可按数据类型（int8/fp16/fp32）与操作（Load/FMA/DotProd）秒查每一个 NEON Intrinsics 函数的伪代码与对应汇编周期！',
    url: 'https://developer.arm.com/architectures/instruction-sets/intrinsics',
    mustRead: true
  },
  {
    title: 'Arm Neon Programmer’s Guide & Optimization Learn Path',
    category: '公开神课与手册',
    tag: 'ARM 官方向量化编程教程',
    desc: 'ARM 官方学习路径，从寄存器排布、自动向量化编译器提示讲到手写图像处理与矩阵乘内联函数。',
    url: 'https://learn.arm.com/learning-paths/cross-platform/neon/'
  },
  {
    title: 'NVIDIA CUDA C++ Programming Guide',
    category: '公开神课与手册',
    tag: 'GPU 异构编程最权威一手文档',
    desc: '不要买二手过时翻译书，直接读官方指南前 6 章（SIMT 执行模型、全局内存合并访问、Shared Memory 与异步 Stream）。',
    url: 'https://docs.nvidia.com/cuda/cuda-c-programming-guide/'
  },
  {
    title: 'NVIDIA Deep Learning Performance Guide',
    category: '公开神课与手册',
    tag: 'Roofline 与 Tensor Core 对齐指南',
    desc: '英伟达官方出品的推理与训练性能调优手册，深入剖析算术强度计算、通道数 8/16 倍数对齐如何触发 Tensor Core 满速运行。',
    url: 'https://docs.nvidia.com/deeplearning/performance/index.html'
  },
  {
    title: 'A White Paper on Neural Network Quantization (Qualcomm)',
    category: '公开神课与手册',
    tag: '端侧量化工业界必读白皮书',
    desc: '高通 AI 研究院出品的经典量化综述白皮书（arXiv:2106.08295），把 PTQ、跨层均衡（CLE）、AdaRound 与 QAT 工程细节讲得极为透彻。',
    url: 'https://arxiv.org/abs/2106.08295'
  },
  {
    title: 'Stanford CS149: Parallel Computing',
    category: '公开神课与手册',
    tag: 'SIMD · 多核 Cache · 异构并行基础',
    desc: '斯坦福硬核并行计算公开课，帮你彻底打通多核 CPU Cache 一致性、SIMD 向量化、工作窃取队列与 GPU 架构底层脉络。',
    url: 'https://gfxcourses.stanford.edu/cs149/'
  },
  {
    title: 'CS:APP《深入理解计算机系统》(第 3 版) 第 5 & 第 6 章',
    category: '公开神课与手册',
    tag: '程序性能优化与存储器山圣经',
    desc: '重点重温第 5 章（消除循环低效率、展开与指令级并行）及第 6 章（存储器层次结构与局部性分块），这是所有算子优化的母本。',
    url: 'https://csapp.cs.cmu.edu/'
  },
  {
    title: 'Modern CMake 实战指南 (An Introduction to Modern CMake)',
    category: '公开神课与手册',
    tag: '告别凌乱构建脚本',
    desc: '简明现代 CMake 3.15+ 在线电子书，一晚上彻底掌握 Target 属性传递、交叉编译与包管理最佳实践。',
    url: 'https://cliutils.gitlab.io/modern-cmake/'
  },
  {
    title: 'Hugging Face Quantization 概览手册',
    category: '公开神课与手册',
    tag: 'AWQ · GPTQ · GGUF · bitsandbytes',
    desc: '清晰对比当代主流大模型低比特量化算法的设计取舍与适用硬件生态。',
    url: 'https://huggingface.co/docs/transformers/quantization/overview'
  },

  // 5. 剖析工具与国内高速模型站 (11)
  {
    title: 'Netron (网页在线版，免安装即拖即看)',
    category: '剖析工具与模型站',
    tag: '模型结构可视化第一神器',
    desc: '端侧工程师每天打开十次的必备工具！直接在浏览器拖入 .onnx / .rknn / .tflite / .param / .gguf 即可高清查看完整算子拓扑与张量 Shape。',
    url: 'https://netron.app/',
    mustRead: true
  },
  {
    title: 'Compiler Explorer (Godbolt 在线汇编观察器)',
    category: '剖析工具与模型站',
    tag: '实时查看 C++ 生成的 ARM64 NEON 汇编',
    desc: '输入你的 C++ 算子代码，编译器选 ARM64 gcc -O3 -march=armv8.2-a+dotprod，右侧实时高亮看循环到底有没有成功编译出 fmla / sdot 向量指令！',
    url: 'https://godbolt.org/',
    mustRead: true
  },
  {
    title: 'ModelScope 魔搭社区',
    category: '剖析工具与模型站',
    tag: '国内满速下载 Qwen GGUF & ONNX 模型',
    desc: '阿里维护的国内高速开源模型仓库，无需折腾网络代理即可跑满带宽下载 Qwen2.5/Qwen3 全系列 GGUF 量化权重与视觉骨干模型。',
    url: 'https://modelscope.cn/models'
  },
  {
    title: 'Perfetto UI (系统级异构时间线分析器)',
    category: '剖析工具与模型站',
    tag: '多线程与 CPU/NPU 流水线气泡可视化',
    desc: 'Google 出品的高性能 Trace 浏览器网站，支持直接导入 Android / Linux ftrace 或自定义 C++ Chrome Tracing JSON 查看微秒级并发时序。',
    url: 'https://ui.perfetto.dev/'
  },
  {
    title: 'brendangregg / FlameGraph',
    category: '剖析工具与模型站',
    tag: 'Linux perf CPU 热点火焰图',
    desc: '性能大师 Brendan Gregg 开源脚本，将板端 perf record 采样栈一键转换为交互式 SVG 火焰图，三秒揪出吃掉 CPU 的罪魁函数。',
    url: 'https://github.com/brendangregg/FlameGraph'
  },
  {
    title: 'NVIDIA Nsight Systems',
    category: '剖析工具与模型站',
    tag: 'Orin / Jetson / CUDA 异步流剖析必备',
    desc: '车载与边缘 GPU 开发必装：在同一时间轴上清晰透视 CPU 线程、PCIe/NVLink 拷贝、CUDA Stream 核函数与 TensorRT 算子间隙。',
    url: 'https://developer.nvidia.com/nsight-systems'
  },
  {
    title: 'rbonghi / jetson_stats (jtop)',
    category: '剖析工具与模型站',
    tag: 'Jetson 开发板终端实时仪表盘',
    desc: '在 SSH 终端优雅监控 Jetson 各核 CPU/GPU/DLA 负载、EMC 内存带宽、温度墙与功耗模式。',
    url: 'https://github.com/rbonghi/jetson_stats'
  },
  {
    title: 'Hugging Face — Bartowski / Qwen Official GGUF Hub',
    category: '剖析工具与模型站',
    tag: '官方预量化端侧 GGUF 权重库',
    desc: '通义千问官方 Hugging Face 组织主页，提供原生 Qwen2.5 / Qwen3 0.6B~7B 各档位 GGUF、AWQ 与 GPTQ 预量化模型。',
    url: 'https://huggingface.co/Qwen'
  },
  {
    title: 'Google Sanitizers (ASan / TSan / UBSan) 官方 Wiki',
    category: '剖析工具与模型站',
    tag: 'C++ 内存越界与数据竞争排障',
    desc: '编译期加上 -fsanitize=address 或 -fsanitize=thread，在板端上线前把指针越界和多线程竞态消灭在摇篮里。',
    url: 'https://github.com/google/sanitizers'
  },
  {
    title: 'OpenCV 官方交叉编译与轻量裁剪文档',
    category: '剖析工具与模型站',
    tag: '裁剪只剩 core + imgproc 静态库',
    desc: '上板切忌编入几百 MB 全套 OpenCV！通过 -DBUILD_LIST=core,imgproc,imgcodecs 可裁剪出仅 3MB 的极小静态库。',
    url: 'https://docs.opencv.org/4.x/d0/d76/tutorial_arm_crosscompile_with_cmake.html'
  },
  {
    title: 'Linux V4L2 & DMA-BUF 内核官方文档',
    category: '剖析工具与模型站',
    tag: '摄像头零拷贝驱动缓冲交互规范',
    desc: '当你需要在板端彻底绕开 OpenCV VideoCapture、直接从 MIPI/USB 摄像头拿 DMA-BUF 文件描述符传给 NPU 时查阅的一手权威手册。',
    url: 'https://docs.kernel.org/driver-api/dma-buf.html'
  }
]

const embodiedResources: ResourceItem[] = [
  // 1. 中间件与总线 (5)
  { title: 'ROS 2 Jazzy Jalisco Official Docs', category: '中间件与总线', tag: 'Ubuntu 24.04.5 官方 LTS 主线', desc: '覆盖 EventsExecutor、进程内零拷贝、rmw_zenoh、TF2、Nav2 与 rclcpp 实时编程最佳实践。', url: 'https://docs.ros.org/en/jazzy/', mustRead: true },
  { title: 'eclipse-cyclonedds / cyclonedds', category: '中间件与总线', tag: '轻量高性能 DDS', desc: '广泛用于无人机、机械臂与四足的 C 语言开源 DDS 实现，与 iceoryx 原生协同零拷贝。', url: 'https://github.com/eclipse-cyclonedds/cyclonedds' },
  { title: 'eclipse-iceoryx / iceoryx', category: '中间件与总线', tag: '共享内存零拷贝 IPC', desc: '专为自动驾驶与机器人打造的零拷贝 Loaned Messages 引擎，消除跨进程序列化开销。', url: 'https://github.com/eclipse-iceoryx/iceoryx' },
  { title: 'linux-can / can-utils', category: '中间件与总线', tag: 'SocketCAN 抓包神器', desc: '包含 candump / cansend / cangen，在 vcan0 上调试 MIT 8B 电机帧的命令行利器。', url: 'https://github.com/linux-can/can-utils' },
  { title: 'OpenEtherCATsociety / SOEM', category: '中间件与总线', tag: '开源 EtherCAT 主站', desc: '人形与工业臂千赫兹伺服总线最常用轻量级 C 主站，适合对照理解 PDO/SDO 与分布式时钟。', url: 'https://github.com/OpenEtherCATsociety/SOEM' },

  // 2. 运动学与控制框架 (4)
  { title: 'ros-controls / ros2_control', category: '运动学与控制框架', tag: '标准硬件抽象框架', desc: 'HardwareInterface + ResourceManager + ControllerManager，无缝切换仿真与真机。', url: 'https://github.com/ros-controls/ros2_control', mustRead: true },
  { title: 'stack-of-tasks / pinocchio', category: '运动学与控制框架', tag: 'C++ 极速动力学库', desc: '机器人运动学与动力学工业事实标准（RNEA / CRBA / 雅可比微秒级求解）。', url: 'https://github.com/stack-of-tasks/pinocchio', mustRead: true },
  { title: 'Eigen (C++ 线性代数底座)', category: '运动学与控制框架', tag: '纯头文件 · SO(3)/SE(3)', desc: '四元数、SVD、矩阵求逆与 EKF/Pinocchio 的共同数学基石。', url: 'https://eigen.tuxfamily.org/' },
  { title: 'RobotLocomotion / drake', category: '运动学与控制框架', tag: 'MIT 运控与优化标杆', desc: 'MIT 开源机器人建模、轨迹优化、QP/MPC 与仿真系统，适合进阶精读。', url: 'https://github.com/RobotLocomotion/drake' },

  // 3. 仿真与 SLAM/导航 (7)
  { title: 'google-deepmind / mujoco', category: '仿真与 SLAM/导航', tag: '纯 CPU 500 Hz 仿真器', desc: 'DeepMind 开源高速刚体动力学 C SDK，无 GPU 的 VMware 也能流畅跑千赫兹力控闭环。', url: 'https://github.com/google-deepmind/mujoco', mustRead: true },
  { title: 'ros-controls / mujoco_ros2_control', category: '仿真与 SLAM/导航', tag: 'MuJoCo ↔ ros2_control 桥接', desc: '把 MuJoCo 挂载为标准 ros2_control 硬件插件，实现 Sim-to-Real 一键切换。', url: 'https://github.com/ros-controls/mujoco_ros2_control' },
  { title: 'isaac-sim / IsaacLab', category: '仿真与 SLAM/导航', tag: 'GPU 大规模 RL 并行仿真', desc: 'NVIDIA 基于 Isaac Sim 的机器人强化学习训练框架（需独显工作站/云 GPU）。', url: 'https://github.com/isaac-sim/IsaacLab' },
  { title: 'ros-navigation / navigation2 (Nav2)', category: '仿真与 SLAM/导航', tag: 'ROS 2 自主导航标准栈', desc: 'Costmap2D、Smac/NavFn 全局规划、DWB/MPPI 局部控制与行为树全栈源码。', url: 'https://github.com/ros-navigation/navigation2', mustRead: true },
  { title: 'SteveMacenski / slam_toolbox', category: '仿真与 SLAM/导航', tag: '2D 激光建图与定位', desc: 'ROS 2 Jazzy 默认在线/离线激光 SLAM 工具箱，AMR 工程必备。', url: 'https://github.com/SteveMacenski/slam_toolbox' },
  { title: 'hku-mars / FAST_LIO', category: '仿真与 SLAM/导航', tag: '紧耦合 LiDAR-IMU 里程计', desc: '基于 IESKF 与增量 ikd-Tree 的工业级高速激光惯导 SLAM 经典开源实现。', url: 'https://github.com/hku-mars/FAST_LIO', mustRead: true },
  { title: 'BehaviorTree / BehaviorTree.CPP', category: '仿真与 SLAM/导航', tag: '现代 C++17 行为树', desc: 'Nav2 底层决策调度引擎，支持动态 XML 加载与可视化节点状态追踪。', url: 'https://github.com/BehaviorTree/BehaviorTree.CPP' },

  // 4. 具身 VLA 与模仿/强化学习 (4)
  { title: 'huggingface / lerobot', category: '具身 VLA 与模仿/强化学习', tag: 'ACT / Diffusion / 轻量 VLA', desc: '当前最活跃的开源具身生态，覆盖数据集格式、遥操作、策略训练与导出。', url: 'https://github.com/huggingface/lerobot', mustRead: true },
  { title: 'Physical-Intelligence / openpi', category: '具身 VLA 与模仿/强化学习', tag: 'π0 / π0-FAST / π0.5 官方栈', desc: '理解 Flow Matching 动作块预测、视觉语言主干与高频动作专家双系统解耦。', url: 'https://github.com/Physical-Intelligence/openpi', mustRead: true },
  { title: 'openvla / openvla', category: '具身 VLA 与模仿/强化学习', tag: '经典 7B 开源 VLA', desc: '离散 Action Token 自回归 VLA 基座，适合与 Flow Matching 方案对比延迟。', url: 'https://github.com/openvla/openvla' },
  { title: 'real-stanford / diffusion_policy', category: '具身 VLA 与模仿/强化学习', tag: '扩散策略开创之作', desc: '多峰灵巧操作动作分布建模经典仓库，配合 DDIM 步数裁剪优化端侧推理。', url: 'https://github.com/real-stanford/diffusion_policy' },

  // 5. 剖析工具与经典神课 (4)
  { title: 'Foxglove Studio', category: '剖析工具与经典神课', tag: 'ROS 2 / MCAP 可视化神器', desc: '替代传统 RViz 的现代机器人多模态时间线、3D 点云与曲线调试台。', url: 'https://foxglove.dev/' },
  { title: 'facontidavide / PlotJuggler', category: '剖析工具与经典神课', tag: '高频控制波形剖析器', desc: '排查关节力矩震荡、跟踪误差与 500 Hz 抖动尖峰的第一时间序列分析工具。', url: 'https://github.com/facontidavide/PlotJuggler', mustRead: true },
  { title: 'Modern Robotics (Lynch & Park)', category: '剖析工具与经典神课', tag: '现代旋量运动学/动力学圣经', desc: '系统讲透 SO(3)/SE(3)、雅可比、刚体动力学与控制的免费权威教材与配套视频。', url: 'https://modernrobotics.northwestern.edu/' },
  { title: 'MIT 6.8210: Robotic Manipulation', category: '剖析工具与经典神课', tag: 'Russ Tedrake 公开神课', desc: '覆盖机械臂操控、优化控制、感知与学习策略的免费在线讲义与实验。', url: 'https://manipulation.csail.mit.edu/' }
]

const resources = computed(() =>
  props.track === 'embodied' ? embodiedResources : edgeAiResources
)

const filteredResources = computed(() => {
  const q = searchQuery.value.trim().toLowerCase()
  return resources.value.filter((item) => {
    const matchCat = activeCategory.value === '全部' || item.category === activeCategory.value
    if (!matchCat) return false
    if (!q) return true
    return (
      item.title.toLowerCase().includes(q) ||
      item.tag.toLowerCase().includes(q) ||
      item.desc.toLowerCase().includes(q)
    )
  })
})
</script>

<template>
  <div class="res-hub">
    <!-- Filter & Search Bar -->
    <div class="res-toolbar">
      <div class="cat-pills">
        <button
          v-for="cat in categories"
          :key="cat"
          class="cat-pill"
          :class="{ active: activeCategory === cat }"
          @click="activeCategory = cat"
        >
          {{ cat }}
        </button>
      </div>
      <div class="search-wrap">
        <input
          v-model="searchQuery"
          type="text"
          :placeholder="searchPlaceholder"
          class="res-search-input"
        />
      </div>
    </div>

    <div class="res-count">
      当前展示 <strong>{{ filteredResources.length }}</strong> / {{ resources.length }} 项权威工程资源（带 <span class="star-badge">★ 必刷核心</span> 标记的建议优先收藏精读）
    </div>

    <!-- Resource Cards Grid -->
    <div class="res-grid">
      <a
        v-for="item in filteredResources"
        :key="item.title"
        :href="item.url"
        target="_blank"
        rel="noopener noreferrer"
        class="res-card"
      >
        <div class="res-card-top">
          <span class="res-cat">{{ item.category }}</span>
          <span v-if="item.mustRead" class="star-badge">★ 必刷核心</span>
        </div>
        <h3 class="res-title">{{ item.title }}</h3>
        <div class="res-tag">{{ item.tag }}</div>
        <p class="res-desc">{{ item.desc }}</p>
        <div class="res-link-row">
          <span>直达官方地址</span>
          <span>↗</span>
        </div>
      </a>
    </div>
  </div>
</template>

<style scoped>
.res-hub {
  margin: 24px 0 40px;
}

.res-toolbar {
  display: flex;
  flex-direction: column;
  gap: 14px;
  margin-bottom: 16px;
}

.cat-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
}

.cat-pill {
  padding: 7px 16px;
  border-radius: 980px;
  font-size: 13.5px;
  font-weight: 500;
  border: 1px solid var(--apple-border);
  background: var(--apple-surface);
  color: var(--apple-ink-secondary);
  cursor: pointer;
  transition: all 0.18s ease;
}

.cat-pill:hover {
  border-color: var(--apple-blue);
  color: var(--apple-ink);
}

.cat-pill.active {
  background: var(--apple-blue);
  border-color: var(--apple-blue);
  color: #ffffff;
  font-weight: 600;
}

.res-search-input {
  width: 100%;
  padding: 11px 18px;
  border-radius: 14px;
  border: 1px solid var(--apple-border-strong);
  background: var(--apple-surface);
  color: var(--apple-ink);
  font-size: 14px;
  outline: none;
  transition: border-color 0.2s ease, box-shadow 0.2s ease;
}

.res-search-input:focus {
  border-color: var(--apple-blue);
  box-shadow: 0 0 0 3px var(--apple-blue-soft);
}

.res-count {
  font-size: 13px;
  color: var(--apple-ink-secondary);
  margin-bottom: 18px;
}

.star-badge {
  display: inline-block;
  font-size: 11px;
  font-weight: 700;
  color: var(--apple-blue);
  background: var(--apple-blue-soft);
  padding: 2px 8px;
  border-radius: 99px;
}

.res-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 16px;
}

.res-card {
  display: flex;
  flex-direction: column;
  padding: 22px 24px;
  border-radius: 20px;
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  text-decoration: none !important;
  box-shadow: var(--apple-shadow-sm);
  transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}

.res-card:hover {
  transform: translateY(-3px);
  border-color: var(--apple-blue);
  box-shadow: var(--apple-shadow-md);
}

.res-card-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 8px;
}

.res-cat {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--apple-ink-tertiary);
}

.res-title {
  margin: 0 0 6px !important;
  font-size: 17px !important;
  font-weight: 700 !important;
  color: var(--apple-ink) !important;
  letter-spacing: -0.015em;
}

.res-tag {
  font-size: 12px;
  font-weight: 600;
  color: var(--apple-blue);
  margin-bottom: 10px;
}

.res-desc {
  font-size: 13.5px !important;
  line-height: 1.6 !important;
  color: var(--apple-ink-secondary) !important;
  margin: 0 0 16px !important;
  flex: 1;
}

.res-link-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  font-size: 13px;
  font-weight: 600;
  color: var(--apple-blue);
  padding-top: 10px;
  border-top: 1px solid var(--apple-border);
}

@media (max-width: 820px) {
  .res-grid {
    grid-template-columns: 1fr;
  }
}
</style>
