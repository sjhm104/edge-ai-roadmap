---
aside: false
---

# 机器人与具身智能权威开源生态与资源库

> 严选 **24 个经过实战检验的官方核心仓库、物理仿真器、动力学求解库、SLAM/Nav2 框架、具身 VLA 生态与经典神课**，全部对齐 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco**。  
> *(寻找 `llama.cpp`、RKNN、TensorRT、GGUF 与端侧 LLM 加速资源？请前往独立的 **[端侧 AI 资源库 →](/edge-ai/resources/)**)*

<ResourceCardGrid track="embodied" />

---

## 附：机器人学习“主干四件套”建议

1. **通信与驱动主干**：`ROS 2 Jazzy` 官方文档 + `ros2_control` + `can-utils`。
2. **数学与运控主干**：`Eigen` + `Pinocchio`（C++17 刚体动力学工业标准）。
3. **仿真闭环主干**：纯 CPU 首选 **`google-deepmind/mujoco`**，无需 GPU 即可在 VMware 里跑通 500 Hz 力控。
4. **具身策略主干**：先啃 **`huggingface/lerobot`**（ACT / Diffusion / 轻量 VLA），再对照 **`openpi`** 理解双系统 Flow Matching 工程设计。
