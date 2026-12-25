# 15 周机器人与具身智能路线图与课程依赖表

> **分站定位：精炼进阶，零冗余，单项目打穿。**  
> 本分站专注 **机器人底层通信、实时控制、运动学/动力学、SLAM/Nav2、纯 CPU MuJoCo 仿真与双系统 VLA 部署**。复用 **[端侧 AI 分站](/edge-ai/)** 的 C++17 / ONNX / 量化基础，用 **15 章高密度教程** 全力铸造 **1 个全栈硬核旗舰项目：[EmbodiedCtrl-VLA Pro](/embodied/project/)**。

---

## 一、 电力通信 / C++ 背景切入机器人与具身智能的天然优势

| 你现有的硬技能 | 在机器人与具身智能里的直接映射 |
| :--- | :--- |
| **`IEC 104 / Modbus` 报文解析与 CRC** | `SocketCAN` / `MIT 8B` 电机帧位域打包、EtherCAT PDO/SDO、超时重连与黑匣子 CRC32 |
| **定点标度与量纲换算** | 关节位置 / 速度 / 力矩整型 ↔ 浮点物理量映射与软硬限位钳位 |
| **环形缓冲与零堆分配内存管理** | 20 Hz VLA 推理 ↔ 500 Hz 伺服控制 Wait-Free `TripleBuffer` 解耦 |
| **断链看门狗与 Fail-Safe 保护** | 推理超时 / CAN 丢帧平滑切入**主动阻尼（Active Damping）安全状态机** |

---

## 二、 前置建议（共享自端侧 AI 分站）

在开始本分站 `CH11–CH15`（RL / ACT / VLA 部署）前，建议按需先浏览端侧 AI 分站的 4 篇基础章节：
- [C++17 推理内功（RAII / 对齐 / 绑核）](/edge-ai/tutorials/03-modern-cpp-for-ai)
- [ONNX 图机制与导出排坑](/edge-ai/tutorials/10-onnx-and-graph-surgery)
- [模型量化原理与掉点急救](/edge-ai/tutorials/11-quantization-principles)
- [ORT / TensorRT 推理后端封装](/edge-ai/tutorials/18-ort-ncnn-tensorrt)

---

## 三、 15 章教程与 `EmbodiedCtrl-VLA Pro` 1-to-1 依赖地图

| 教学模块 | 涵盖章节 | 直接支撑的旗舰项目步骤 |
| :--- | :--- | :--- |
| **模块一 · 中间件、总线与硬件抽象** | [CH01 ROS 2 Jazzy](/embodied/tutorials/01-ros2-jazzy-dds-zerocopy) · [CH02 SocketCAN/实时环](/embodied/tutorials/02-socketcan-ethercat-rt-loop) · [CH03 ros2_control](/embodied/tutorials/03-ros2-control-and-hardware-abstraction) | **[Step 2 · MIT SocketCAN 与被控体](/embodied/project/step2-mit-socketcan-and-mujoco-plant)** + **[Step 5 · ROS 2 桥接](/embodied/project/step5-rt-loop-ros2-build-and-resume)** |
| **模块二 · 运动学、动力学与现代运控** | [CH04 SE(3)/DLS-IK](/embodied/tutorials/04-se3-kinematics-tf2-and-ik) · [CH05 动力学/Pinocchio](/embodied/tutorials/05-rigid-body-dynamics-and-pinocchio) · [CH06 阻抗/MPC/WBC](/embodied/tutorials/06-impedance-mpc-and-wbc) | **[Step 3 · FK/DLS-IK 与重力前馈补偿](/embodied/project/step3-kinematics-gravity-and-vla)** |
| **模块三 · 感知同步、SLAM 与导航** | [CH07 时间同步/EKF](/embodied/tutorials/07-sensor-sync-and-state-estimation) · [CH08 SLAM 全栈](/embodied/tutorials/08-lidar-visual-slam-engineering) · [CH09 Nav2/行为树](/embodied/tutorials/09-nav2-path-planning-and-bt) | 补齐移动机器人/AMR/四足巡检岗位高频面试必备工程面 |
| **模块四 · 仿真、RL 与模仿学习** | [CH10 MuJoCo 仿真](/embodied/tutorials/10-mujoco-cpu-physics-simulation) · [CH11 PPO RL 部署](/embodied/tutorials/11-rl-locomotion-and-sim2real) · [CH12 ACT/Flow Matching](/embodied/tutorials/12-imitation-learning-act-diffusion) | **[Step 1 · 策略导出](/embodied/project/step1-vla-policy-and-quant)** + **[Step 2 · MuJoCo 6-DOF](/embodied/project/step2-mit-socketcan-and-mujoco-plant)** |
| **模块五 · VLA 双系统与安全交付** | [CH13 VLA 双系统](/embodied/tutorials/13-vla-dual-system-architecture) · [CH14 VLA 端侧优化](/embodied/tutorials/14-edge-vla-inference-optimization) · [CH15 安全 FSM](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery) | **[Step 4 · 双缓冲/FSM/黑匣子](/embodied/project/step4-chunk-buffer-safety-and-blackbox)** + **[Step 5 · 500 Hz 验收](/embodied/project/step5-rt-loop-ros2-build-and-resume)** |

---

## 四、 交互式 15 周打卡清单（独立保存）

<ProgressChecklist track="embodied" />

---

## 五、 求职投递策略

- **首选高匹配池**：人形/四足/协作臂公司的 **ROS 2 中间件研发工程师**、**机器人嵌入式/总线驱动工程师**、**具身 VLA 板端部署工程师**。
- **差异化王牌**：同时能讲清楚 **`MIT 8B SocketCAN` + `clock_nanosleep` 抖动分析 + `DLS-IK` 重力补偿** 和 **ONNX Action-Head 混合精度 + `TripleBuffer` 双系统解耦** 的本科 C++ 候选人在 2026 市场极为稀缺！
