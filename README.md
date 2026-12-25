# Edge AI × Embodied Studio · 双分站硬核学习与实战平台

> 面向 **C/C++ 与工业通信/嵌入式背景工程师** 的同站双分站平台——根主页选择方向后分别进入完全独立的专属学习空间，**每个方向精简聚焦唯一一个零省略、工业级高质量旗舰项目**。  
> 默认实验基座：**VMware Workstation + Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco**（零 GPU 跑通全部主线）。  
> 在线访问：**[https://sjhm104.github.io/edge-ai-roadmap/](https://sjhm104.github.io/edge-ai-roadmap/)**

## 双分站架构

### 1. 端侧 AI 部署分站（`/edge-ai/`）
- **6 大模块 · 24 章完整教程**：围绕 **Qwen4** 混合架构（`Gated DeltaNet + QSA`、256E Top-8 MoE、20.5B PLE `--lazy-mode auto` 懒加载、`--spec-type draft-mtp`）、全栈量化、手写 SIMD 微内核、推理引擎与工业交付。
- **唯一融合旗舰项目：`EdgeLLM-Runtime Pro`**（6 篇全源码）：整合 **Qwen4 内存与 TPS 精算器 + 手写 C++17 AVX2/NEON `Q4_0/Q4_K` 微内核与 Arena 内存池 + `libllama` RAII 双轨状态缓存 + Thinking/GBNF + `0x68`/CRC16 工业设备控制网关**。
- 独立 **24 周打卡清单**、**Q1–Q20 面试真题库**、**65 项权威资源库**。

### 2. 机器人与具身智能分站（`/embodied/`）
- **5 大模块 · 15 章精炼进阶教程**：复用端侧 AI 的 C++/ONNX/量化底座，系统打通 `ROS 2 Jazzy` 零拷贝、`SocketCAN/EtherCAT` 实时闭环、`ros2_control`、`SO(3)/SE(3)` 与 DLS-IK、`Pinocchio` 动力学、阻抗/MPC/WBC、传感器同步与 EKF/ESKF、SLAM/Nav2、`MuJoCo` 纯 CPU 仿真、RL 运控部署（PPO）、ACT/Flow Matching、双系统 VLA、端侧优化与安全 FSM。
- **唯一全栈旗舰项目：`EmbodiedCtrl-VLA Pro`**（6 篇全源码）：整合 **真实 `MuJoCo` 6-DOF MJCF 物理仿真被控体 + MIT 8B `vcan0` 驱动 + FK/DLS-IK/重力前馈补偿 + 混合精度 VLA + Wait-Free `TripleBuffer` + 6 状态主动阻尼 FSM + CRC32 黑匣子飞行记录仪 + ROS 2 Jazzy 桥接**。
- 独立 **15 周打卡清单**、**R1–R15 面试真题库**、**24 项权威资源库**。

## AI 导师协作 & 本地构建

根目录内置 [`AGENTS.md`](./AGENTS.md) 与 [`PROGRESS.md`](./PROGRESS.md)，用任意编程 Agent 打开本仓库即可基于你的真实进度开展答疑与验收。

```bash
npm install
npm run docs:dev   # 本地热更新预览
npm run docs:build # 本地生产构建校验（Windows PowerShell 使用 npm.cmd）
```
