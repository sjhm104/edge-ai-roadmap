# Edge AI Studio · 端侧 AI 部署工程全景指南

> 专为 **C/C++ 与底层通信/嵌入式背景工程师** 打造的端侧 AI 推理与异构计算实战知识库。  
> 在线访问：**[https://sjhm104.github.io/edge-ai-roadmap/](https://sjhm104.github.io/edge-ai-roadmap/)**

## 核心模块

- **全景学习路径（16 周通关）**：从 C/C++ 与通信协议栈经验平滑迁移至端侧异构推理，含可交互本地学习进度追踪与本科求职突围指南。
- **10 章硬核工程教程**：覆盖硬件 Roofline 模型、ONNX 计算图改写与算子融合、PTQ/QAT 量化原理与掉点急救、NCNN / TensorRT / RKNN 架构实战、ARM NEON / CUDA 算子加速、无锁多线程推理流水线、端侧小大模型（SLM）部署及现代 CMake 交叉编译。
- **4 大简历级实战项目**：边缘视觉巡检智能网关、INT8 量化精度诊断工具、从零手写 C++17 / NEON 轻量推理内核（Mini-Infer）、端侧离线大模型流式推理终端。
- **60+ 权威资源矩阵**：主流推理引擎、芯片原厂 NPU SDK、公开神课（MIT 6.5940 / MLC）、开发板选型与性能剖析工具直达链接。

## 本地预览与构建

```bash
npm install
npm run docs:dev
```

修改 `docs/` 目录下的任意 Markdown 文件并推送到 `main` 分支，GitHub Actions 将自动构建并更新 GitHub Pages。
