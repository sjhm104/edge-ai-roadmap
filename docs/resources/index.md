---
aside: false
---

# 端侧 AI × 机器人/具身权威开源仓库与学习资源全景

> 拒绝收藏夹吃灰与营销号二手拼凑软文。这里严选了 **78 个经过实战检验的一手官方 GitHub 仓库、芯片原厂 NPU 开发者社区、端侧大模型运行时、机器人与具身智能核心生态、名校公开神课与底层剖析工具**，支持按类别切换与即时关键词检索。

<ResourceCardGrid />

---

## 附：怎么最高效地使用这份资料表？（四不原则）

1. **不要同时啃三套推理框架源码**：先精读 **`Tencent/ncnn`**（视觉与纯 C++ NEON 典范）+ **`ggml-org/llama.cpp`**（端侧大模型纯 C/C++ 典范），再配合你手头开发板对应的那一套原厂 SDK（如 `rknn_model_zoo` 或 `TensorRT`），足以应付 95% 的技术面深挖。
2. **机器人方向抓“主干三角”就够了**：先啃透 **`ROS 2 Jazzy` 官方文档** + **`ros2_control`** + **`google-deepmind/mujoco`**，再对照 **`huggingface/lerobot`** / **`openpi`** 理解 VLA 双系统部署，切忌一头扎进十几个仿真器来回折腾。
3. **先跑通实验再补理论课**：看 **MIT 6.5940 (`efficientml.ai`)** 或 **陈天奇 `mlc.ai`** 时，挑与你当周任务直接相关的章节（例如第 5 周专门看 Song Han 讲 Quantization 的那两节课），边看边改代码，吸收效率提升五倍。
4. **养成查一手英文/官方规范的习惯**：写 ARM NEON 指令直接查 **Arm Intrinsics 交互手册** + 丢进 **Godbolt** 看生成汇编；遇到 ONNX 算子报错直接查 **ONNX Operators 规范表**；调试 CAN 帧直接挂上 `can-utils` (`candump vcan0`)。
