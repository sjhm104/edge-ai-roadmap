# Edge AI Studio · 端侧 AI × 机器人与具身智能工程全景指南

> 专为 **C/C++ 与底层通信/嵌入式背景工程师** 打造的完整教学与工程实战网站——同时覆盖 **端侧视觉/NPU 工业落地**、**2026 端侧大模型/混合架构/稀疏 MoE（层级 B C++ 工程化）** 与 **机器人底层通信/实时控制/具身 VLA 部署**。  
> 默认实验基座：**VMware Workstation + Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco**（纯 CPU/AVX2 + `vcan0` + `MuJoCo` 零 GPU 跑通全部主线）。  
> 在线访问：**[https://sjhm104.github.io/edge-ai-roadmap/](https://sjhm104.github.io/edge-ai-roadmap/)**

## 核心架构：七大模块 30 章教程 × 4 大全源码旗舰项目

- **30 周双方向学习路径**：明确每一章教程与四大项目的 1-to-1 依赖关系，内置本地进度打卡与求职面试真题全解（Q1–Q25）。
- **7 大模块 · 30 章体系化核心教程**：涵盖环境工具链、Roofline、C++17 推理内功、Tensor/CNN/YOLOv8、Transformer、**Gated DeltaNet 混合线性注意力与 QSA**、**稀疏 MoE 与 PLE/Engram 查表、原生多模态与 MTP**、ONNX 图手术、INT8/KL/混合精度、**GGUF/imatrix/AWQ/KV-Cache 量化**、Im2Col+分块 GEMM、AVX2/NEON 双平台 SIMD、DAG 与 Arena 内存池、CUDA 入门、ORT/NCNN/TensorRT/RKNN、**`llama.cpp` 原生 C API 与 MoE 卸载**、**ExecuTorch/MNN-LLM/LiteRT-LM/RKLLM 横评**、**Prefix Cache/Thinking 分离/GBNF 工具调用**、流水线规约与现代 CMake，以及 **ROS 2 Jazzy DDS 零拷贝、SocketCAN/EtherCAT 实时循环、运动学与多传感器同步、SLAM/Nav2 与 MuJoCo 仿真、双系统 VLA Action Chunking、机器人安全状态机**。
- **4 大零省略旗舰实战项目**（各含 5 篇完整分步工程手册）：
  1. **EdgeVision-GW**：工业边缘视觉推理引擎与 `0x68`/CRC16 通信网关（PC ORT + RK3588 NPU 零拷贝）。
  2. **MiniInfer**：零第三方 AI 依赖纯手写 C++17 推理内核（ResNet-18 误差 `< 1e-5` + 四代 GEMM + INT8 + Arena + KV-Cache）。
  3. **EdgeLLM-Runtime**：层级 B 端侧大模型 C++ 推理引擎（`libllama` RAII + `Qwen3.5/Qwen4-35B-A3B/Mistral-5-Nano` 内存精算器 + 混合状态 Prefix Cache + Thinking 流式分离 + GBNF Tool Calling + TTFT/TPS 压测）。
  4. **EmbodiedCtrl-VLA**：双系统具身实时控制与 VLA 部署引擎（ROS 2 Jazzy + 轻量 VLA ONNX/INT8 导出 + MIT 8B `SocketCAN vcan0` + 纯 CPU `MuJoCo` 500 Hz 物理闭环 + 双缓冲 Temporal Ensembling + 主动阻尼安全 FSM）。
- **AI 导师协作**：根目录内置 [`AGENTS.md`](./AGENTS.md) 与 [`PROGRESS.md`](./PROGRESS.md)，用任意编程 Agent 打开本仓库即可基于你的真实进度开展启发式答疑与验收。
- **权威资源全景**：一站式检索推理引擎、芯片 NPU SDK、端侧 LLM 运行时、机器人/具身智能生态、公开神课与剖析工具。

## 本地预览与单次推送（避免 GitHub Actions 邮件刷屏）

```bash
npm install
npm run docs:dev   # 本地热更新预览
npm run docs:build # 本地生产构建校验（Windows PowerShell 使用 npm.cmd）
```

每次修改完成后，建议通过本地 `git add -A && git commit -m "..." && git push` **单次合并推送**，仅触发 1 次 GitHub Pages 构建。
