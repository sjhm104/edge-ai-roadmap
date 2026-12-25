---
aside: false
---

# 端侧 AI 部署权威开源仓库与学习资源全景

> 严选 **65 个经过实战检验的一手官方 GitHub 仓库、芯片原厂 NPU 开发者社区、端侧大模型运行时、名校公开神课与底层剖析工具**，支持按类别切换与即时关键词检索。  
> *(寻找 ROS 2、MuJoCo、Pinocchio、LeRobot、VLA 等机器人资源？请前往独立的 **[具身智能资源库 →](/embodied/resources/)**)*

<ResourceCardGrid track="edge-ai" />

---

## 附：高效使用三原则

1. **先精读双标杆源码**：先读 **`Tencent/ncnn`**（纯 C++ NEON 视觉典范）+ **`ggml-org/llama.cpp`**（纯 C/C++ 大模型与 Qwen4 懒加载典范），再结合目标芯片原厂 SDK（如 `rknn_model_zoo` / `TensorRT`）。
2. **先跑实验再补课**：看 **MIT 6.5940 (`efficientml.ai`)** 或 **陈天奇 `mlc.ai`** 时，按当前章节精准挑看量化、编译与端侧 LLM 对应课次。
3. **养成查一手规范的习惯**：写 SIMD 指令直接查 **Arm Intrinsics 手册** + **Godbolt**；遇到 ONNX 报错直接查 **ONNX Operators 规范表**。
