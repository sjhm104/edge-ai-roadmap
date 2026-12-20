# Edge AI Studio · 端侧 AI 部署工程全景指南

> 专为 **C/C++ 与底层通信/嵌入式背景工程师** 打造的端侧 AI 部署完整教学与工程实战网站。  
> 在线访问：**[https://sjhm104.github.io/edge-ai-roadmap/](https://sjhm104.github.io/edge-ai-roadmap/)**

## 核心架构：18 章严密教程 × 2 大全源码旗舰项目

- **18 周全景学习路径**：明确每一章前置教程与实战项目模块的 1-to-1 依赖关系，内置本地进度打卡与本科求职 15 道面试母题精讲。
- **5 大模块 · 18 章体系化核心教程**：覆盖 WSL2/交叉编译环境、Roofline 硬件模型、现代 C++17 推理内功、张量内存布局、CNN/YOLOv8(Letterbox/DFL/NMS)/Transformer(RoPE/KV-Cache) 算子数学、ONNX 图手术、PTQ/KL/QAT/INT4 量化与掉点诊断、Im2Col+Cache 分块 GEMM、x86 AVX2 & ARM NEON 双平台 SIMD、DAG 拓扑与 Arena 内存规划、CUDA 入门、ORT/NCNN/TensorRT/RKNN 零拷贝及高吞吐并发流水线与现代 CMake。
- **2 大零省略旗舰实战项目**（每项目含 5 篇完整分步工程手册，所有头文件/源码/构建脚本/测试工具全部提供）：
  1. **EdgeVision-GW**：高吞吐工业边缘视觉推理引擎与紧凑二进制告警通信网关（PC ONNX Runtime 零硬件成本跑通 + RK3588 三核 NPU 零拷贝无缝切换）。
  2. **MiniInfer**：零第三方 AI 依赖纯手写现代 C++17 神经网络推理框架（真实跑通 PyTorch ResNet-18 精度对齐 `< 1e-5` + 四代进化 GEMM + INT8 定点核 + Transformer KV-Cache）。
- **62 项可分类检索权威资源全景**：主流推理引擎、芯片原厂 NPU SDK、手写轮子神库、MIT 6.5940 / MLC 公开课与性能剖析工具直达链接。

## 本地预览与构建

```bash
npm install
npm run docs:dev
```
