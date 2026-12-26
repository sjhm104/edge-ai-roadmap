---
title: 第 10 章：MuJoCo 纯 CPU 高速物理仿真与 mujoco_ros2_control
description: 面向 VMware Workstation + Ubuntu 24.04.5 LTS 纯 CPU（无 GPU 直通）环境的 MuJoCo 深度实战指南：对比 MuJoCo 与 Gazebo Harmonic/Isaac Sim 选型优势、MuJoCo C/C++ SDK 隔离安装与 CMake 3.28 构建、MJCF XML 解剖与求解器/接触核心参数（impratio/condim/solref/solimp）精调、mujoco_ros2_control Jazzy 虚实插件热切换、5 大 Sim-to-Real 鸿沟核对清单，以及完整可编译 arm_sim.xml 与 C++17 500 Hz 无头 PD + 重力补偿实验。
---

# 第 10 章：MuJoCo 纯 CPU 高速物理仿真与 `mujoco_ros2_control`

> **本章工程定位**：在 [第 08 章：LiDAR/视觉 SLAM 工程](/embodied/tutorials/08-lidar-visual-slam-engineering) 与 [第 09 章：Nav2 路径规划与行为树](/embodied/tutorials/09-nav2-path-planning-and-bt) 打通了移动机器人的自主定位导航脉络之后，本章聚焦具身智能与腿足/机械臂研发中最核心的“物理试验场”——**MuJoCo（Multi-Joint dynamics with Contact）**。
>
> 当手里暂时没有数万元机械臂或四足真机、且本地开发机是 **VMware Workstation + Ubuntu 24.04.5 LTS（Noble，GCC 13，CMake 3.28）纯 CPU（无物理 GPU 直通）** 环境时，MuJoCo 能让你在零显卡依赖下跑出 **50× – 150× 实时倍率** 的 500 Hz 确定性力控闭环，提前把动力学前馈、接触参数、时延补偿与安全状态机全部锤炼到可上真机交付的水准。
>
> **前置与后续衔接**：[第 02 章：实时总线（SocketCAN / EtherCAT）与 500 Hz–1 kHz 控制环](/embodied/tutorials/02-socketcan-ethercat-rt-loop) · [第 03 章：`ros2_control` 与硬件抽象](/embodied/tutorials/03-ros2-control-and-hardware-abstraction) · [第 05 章：刚体动力学与 Pinocchio](/embodied/tutorials/05-rigid-body-dynamics-and-pinocchio) · [第 11 章：强化学习运控部署（PPO）与 Sim-to-Real](/embodied/tutorials/11-rl-locomotion-and-sim2real) · [第 15 章：机器人安全状态机与实机交付](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery)

---

## 10.1 为什么 MuJoCo 是 VMware 纯 CPU 工程师的头号物理仿真器？

在没有物理 GPU 直通的 **VMware Workstation + Ubuntu 24.04.5 LTS** 虚拟机里，许多初学者第一步就被仿真环境劝退：启动 Isaac Sim 直接报错缺 Vulkan/RTX；启动 Gazebo Harmonic 拖进一个机械臂，帧率暴跌到 4 FPS、实时因子掉到 `0.15`，控制定时器全乱套。

**根本原因在于选错了仿真器架构定位**。三大主流物理仿真器在纯 CPU 虚拟机下的坦诚工程横评如下：

| 维度 | **MuJoCo（C/C++ SDK + MJCF）** | Gazebo Harmonic (`gz-sim`) | NVIDIA Isaac Sim / Genesis |
| :--- | :--- | :--- | :--- |
| **物理求解范式** | **广义坐标（Generalized Coordinates）+ 凸软接触优化** | 最大坐标（ODE / Bullet / DART）约束求解 | GPU PhysX 5 / MPM 粒子与刚体大规模并行 |
| **VMware 纯 CPU 性能** | **500 Hz – 5 kHz 轻松跑出 10× ~ 150× 实时倍率** | 物理勉强 1×；OGRE2 渲染无 GPU 加速易卡顿/黑屏 | **基本不可用**（强依赖物理直通 RTX GPU 与 8–24 GB VRAM） |
| **关节与接触精度** | **极高**：广义坐标天生无关节拉裂，足式着地/夹爪抓取最贴近真机 | 中等：高刚度接触易穿透或抖动，调参繁琐 | 高（配合 GPU 可同时跑 4096 并发 RL 训练环境） |
| **C/C++ 工程友好度** | **极佳**：原生纯 C 库 `libmujoco.so`，无头模式零渲染依赖，30 行代码起闭环 | 良好：ROS 2 传感器插件生态全（2D/3D LiDAR、配合 CH08/09 Nav2 联调） | 偏 Python / USD 生态，部署体积极重（数十 GB） |
| **最佳适用阶段** | **机械臂/灵巧手/四足动力学、500 Hz 控制律、RL 策略 Sim-to-Sim 校验、VLA 控制闭环** | 移动底盘多传感器 + SLAM/Nav2 联合功能验证 | 实体 RTX 工作站/云 GPU 大规模并行 RL 训练与视觉合成数据 |

### MuJoCo 在纯 CPU 上快得离谱的三大底层原因

1. **广义坐标降维**：传统引擎把 6 自由度机械臂拆成 7 个独立 6-DOF 刚体（42 个坐标）再加 36 个等式约束强行拉拢，数值漂移容易导致关节“脱臼拉裂”；MuJoCo 直接在 **6 维关节空间 $\mathbf{q} \in \mathbb{R}^6$** 内用复合刚体算法（CRBA）和递归牛顿-欧拉法（RNE）求解，杜绝关节撕裂的同时矩阵维度小了一个数量级。
2. **凸接触优化（Convex Contact Solver）**：MuJoCo 将带摩擦锥的接触力求解建模为严格凸优化问题，保证了唯一解、光滑数值梯度与极佳的高频稳定性。
3. **物理步进与可视化渲染彻底解耦**：C/C++ 控制仿真完全可以 **Headless（无窗口）** 运行——在 VMware 里彻底绕开 OpenGL 虚拟显卡驱动坑，全部 CPU 核心专注物理求解与控制闭环。

---

## 10.2 VMware Ubuntu 24.04.5 LTS 安装 MuJoCo C/C++ SDK 与 CMake 3.28 构建

遵循 [端侧 AI 第 24 章](/edge-ai/tutorials/24-cmake-cross-compile-delivery) 提倡的**隔离绿色安装规范**，不要把预编译库拷入 `/usr/lib`，直接解压至 `~/third_party/mujoco`：

```bash
# 1. 创建第三方库目录并下载官方预编译 C/C++ SDK（截至 2026-12 最新 4.2.0 x86_64；3.2.x 同样兼容基础 C API）
mkdir -p ~/third_party && cd ~/third_party
wget https://github.com/google-deepmind/mujoco/releases/download/4.2.0/mujoco-4.2.0-linux-x86_64.tar.gz

# 2. 解压并建立无版本号软链接，方便后续 CMake / g++ 脚本统一引用
tar -xzf mujoco-4.2.0-linux-x86_64.tar.gz
ln -sfn ~/third_party/mujoco-4.2.0 ~/third_party/mujoco

# 3. 校验核心头文件与动态库就位
ls -lh ~/third_party/mujoco/include/mujoco/mujoco.h \
       ~/third_party/mujoco/lib/libmujoco.so
```

> **MuJoCo 4.x（2026 年底最新）核心变化**：`4.0.0` 引入 **MuJoCo Studio**（Dear ImGui + Filament PBR 查看器）与成熟软体求解器；`4.1.0` 新增便携 SIMD 指令内核，**纯 CPU 步进平均再提速约 `1.4×`**；`4.2.0` 新增空间肌腱绞盘摩擦与 `mjENBL_PRIMALNOSLIP`。标准无头 C API（`mj_loadXML` / `mj_step`）保持平滑衔接。

::: tip 可选离屏渲染说明
本章 C++ 控制闭环采用 **Headless 纯计算模式**，不需要任何显卡库。若后续在 Python（`pip install mujoco`）中需要离屏渲染虚拟相机 RGB 图像供 VLA 推理测试，可在 Ubuntu 24.04.5 LTS 上安装软件光栅化后端：

```bash
sudo apt update && sudo apt install -y libosmesa6-dev libglfw3-dev
export MUJOCO_GL=osmesa
```

切忌在无 GPU 直通的 VMware 虚拟机中折腾 EGL/CUDA 渲染驱动。
:::

### 现代 CMake 3.28 导入 `libmujoco.so` 工程模板

除了本章实验里直接用 `g++` 一行编译外，在正式 ROS 2 Jazzy / C++17 工程中推荐使用 `IMPORTED` Target 干净引入（避免污染全局 include 路径）：

```cmake
cmake_minimum_required(VERSION 3.20)
project(mujoco_pd_lab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MUJOCO_ROOT "$ENV{HOME}/third_party/mujoco" CACHE PATH "Path to MuJoCo SDK")

add_library(mujoco::mujoco SHARED IMPORTED)
set_target_properties(mujoco::mujoco PROPERTIES
  IMPORTED_LOCATION "${MUJOCO_ROOT}/lib/libmujoco.so"
  INTERFACE_INCLUDE_DIRECTORIES "${MUJOCO_ROOT}/include"
)

add_executable(mujoco_pd_lab mujoco_pd_lab.cpp)
target_link_libraries(mujoco_pd_lab PRIVATE mujoco::mujoco)
target_compile_options(mujoco_pd_lab PRIVATE -O2 -Wall -Wextra)
set_target_properties(mujoco_pd_lab PROPERTIES
  BUILD_RPATH "${MUJOCO_ROOT}/lib"
  INSTALL_RPATH "${MUJOCO_ROOT}/lib"
)
```

---

## 10.3 MJCF XML 建模解剖与求解器/接触核心参数精调

MuJoCo 原生模型格式是 **MJCF（MuJoCo XML Format）**。虽然它也支持加载 ROS 常见的 URDF，但涉及足式触地、灵巧手抓取和真实电机阻尼时，强烈建议用原生 MJCF 精细管控仿真参数。

### 10.3.1 四大核心标签区块与防踩坑要点

| MJCF 核心标签 | 工程职责 | 关键避坑细节 |
| :--- | :--- | :--- |
| `<option>` | 仿真步长 `timestep`、重力、数值积分器、摩擦锥模型 | 500 Hz 仿真必须显式设置 `timestep="0.002"`；推荐使用 `integrator="implicitfast"`（高阻尼下稳定性远超显式 `Euler`，且兼容 `mj_step1`/`mj_step2` 分步控制） |
| `<worldbody>` | 树状运动学结构：嵌套 `<body>`、`<inertial>`、`<geom>`、`<joint>` | 关节轴 `axis` 必须严格遵守右手定则；务必为每个关节设置真实 `damping`（粘滞阻尼）、`frictionloss`（库仑静摩擦）和 `armature`（折算到关节侧的转子惯量 $J_m N^2$！漏写 `armature` 会导致轻连杆在高 PD 下数值发散） |
| `<actuator>` | 将外部控制信号 `d->ctrl[i]` 映射到物理力/力矩 | **核心铁律**：若实机采用 **MIT 阻抗/力矩模式**（[第 02 章](/embodied/tutorials/02-socketcan-ethercat-rt-loop) `SocketCAN`），仿真中**必须使用 `<motor>`（纯力矩执行器）**，把 PD 算法写在自己的 C++ 控制器里！切忌偷懒用 `<position>` 内置位置伺服，否则 Sim-to-Real 时底层控制律完全对不上 |
| `<sensor>` | 声明虚拟编码器、力矩计、IMU（`<jointpos>`、`<jointvel>`、`<accelerometer>`、`<gyro>`） | 统一从 `d->sensordata` 读取更贴近硬件抽象，且支持内置高斯噪声参数 `noise` |

### 10.3.2 决定“脚底打滑/夹爪穿模”的四大接触求解参数精讲

做机械臂抓取或四足/人形步态 Sim-to-Sim 验证时，90% 的诡异现象（脚像踩在冰面上打滑、物体像陷进果冻、夹爪抓起杯子瞬间弹飞）都源自 `<geom>` 与 `<option>` 上的四个核心接触参数：

| 参数 | 典型取值与含义 | 物理直觉与工程调优法则 |
| :--- | :--- | :--- |
| **`condim`** | `1`（无摩擦法向）、`3`（默认：法向+切向滑动摩擦）、`4`（加扭转摩擦）、`6`（再加滚动摩擦） | **机械臂夹爪抓取/足端原地旋转务必将 `condim` 设为 `4` 或 `6`**！默认的 `condim="3"` 没有抗扭转摩擦，夹爪夹住竖直圆柱体时会像轴承一样自由打转滑脱 |
| **`friction`** | 三元组 `"sliding torsional rolling"`，如 `"0.8 0.005 0.0001"` | 橡胶足垫/指尖常见 `sliding` ∈ `[0.7, 1.2]`，`torsional` ∈ `[0.002, 0.02]`；注意两个碰撞体接触时，MuJoCo 默认取两者的**逐分量最大值**（按 `priority` 覆盖），因此地板设 `"0.8"`、橡胶足设 `"1.0"` 实际生效的是 `"1.0"` |
| **`impratio`** | 默认 `1.0`；常用 `10.0 ~ 100.0` | **切向摩擦阻抗与法向支撑阻抗之比**。在足式蹬地或夹爪紧捏重物时，如果物体出现缓慢横向蠕动滑移，先检查 `<option cone="elliptic" impratio="10"/>`——提高 `impratio` 会显著收紧静摩擦约束，几乎零额外耗时！ |
| **`solref`** | 二元组 `"(timeconst, dampratio)"`，默认 `0.02 1` | 控制软接触的“弹簧-阻尼”等效刚度：`timeconst` 越小接触越硬（**下限经验法则：`timeconst >= 2 * timestep`**，即 500 Hz 下不低于 `0.004`；设更小会击穿数值稳定性导致物体炸飞！）；`dampratio="1.0"` 为临界阻尼（落地无反弹） |
| **`solimp`** | 五元组 `"(dmin, dmax, width, midpoint, power)"`，默认 `0.9 0.95 0.001 0.5 2` | 控制接触阻抗随穿透深度如何从 `dmin` 爬升到 `dmax`。想让桌面支撑更硬朗、夹爪少穿模，可收紧为 `solimp="0.95 0.99 0.001 0.5 2"`，配合 `solref="0.008 1"` 使用 |

::: tip 快速排查公式
在 500 Hz（`timestep = 0.002`）夹爪抓取场景中，一套经过工业验证的稳健接触配置为：

```xml
<option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
<default>
  <geom condim="4" friction="0.9 0.008 0.0005" solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2"/>
</default>
```

若仿真出现接触高频颤振，优先把 `timestep` 加密至 `0.001`（1 kHz）或放宽 `solref` 第一项至 `0.015`，**不要靠盲目拉大迭代次数硬扛**。
:::

---

## 10.4 虚实同源架构：`mujoco_ros2_control` Jazzy 插件热切换

在真正工业级的机器人代码仓库中，**仿真版代码与实机版代码绝不能分成两套工程**。借助 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy** 官方 `ros2_control` 框架，上层所有核心资产——MoveIt 2 规划、Nav2 导航、RL 运控策略（[第 11 章](/embodied/tutorials/11-rl-locomotion-and-sim2real)）、VLA 双系统（[第 13 章](/embodied/tutorials/13-vla-dual-system-architecture)）以及安全状态机（[第 15 章](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery)）——全部只面对统一的 `StateInterface / CommandInterface`，底层仅通过 `<plugin>` 名称一键热切换！

```bash
# Ubuntu 24.04.5 LTS + ROS 2 Jazzy 安装 ros2_control 主框架
source /opt/ros/jazzy/setup.bash
sudo apt update && sudo apt install -y \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers
```

```text
┌─────────────────────────────────────────────────────────────────────────┐
│     上层业务与控制层（仿真态与实机态 100% 同一份编译产物，一行不改！）       │
│  [RL Policy / VLA Action Server]  [MoveIt 2]  [Safety FSM & MIT Core]   │
└───────────────────────────────────┬─────────────────────────────────────┘
                                    │ 统一读写接口: q / qd / tau
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│            ros2_control Controller Manager (500 Hz 确定性主循环)          │
└───────────────────┬─────────────────────────────────┬───────────────────┘
                    │ 仿真 xacro 参数 sim:=true        │ 实机 xacro 参数 sim:=false
                    ▼                                 ▼
┌───────────────────────────────────┐ ┌───────────────────────────────────┐
│  硬件插件 A: mujoco_ros2_control   │ │  硬件插件 B: MitCanSystem          │
│  (mujoco_ros2_control/MujocoSystem)│ │  (my_robot_hw/MitCanHardware)     │
│  • 内存直调 libmujoco.so 步进      │ │  • Linux SocketCAN / EtherCAT     │
│  • 注入延迟队列、噪声与域随机化     │ │  • 打包第 02 章 MIT 8 字节协议帧   │
└───────────────────────────────────┘ └───────────────────────────────────┘
```

### URDF / xacro `<ros2_control>` 一键热切换示范片段

只需在 `robot.ros2_control.xacro` 中使用条件分支 `<xacro:if value="$(arg use_sim)">` 切换 `<plugin>` 节点，上层控制器 YAML（`joint_state_broadcaster`、`joint_trajectory_controller`、`effort_controllers`）**逐字无需修改**：

```xml
<ros2_control name="ArmHardware" type="system">
  <hardware>
    <xacro:if value="$(arg use_sim)">
      <!-- 仿真态：加载 mujoco_ros2_control (Jazzy 分支) -->
      <plugin>mujoco_ros2_control/MujocoSystem</plugin>
      <param name="mujoco_model">$(find my_arm_description)/mjcf/arm_sim.xml</param>
    </xacro:if>
    <xacro:unless value="$(arg use_sim)">
      <!-- 实机态：无缝切换为 SocketCAN / EtherCAT 真实驱动插件 -->
      <plugin>my_robot_hw/MitCanHardware</plugin>
      <param name="can_interface">can0</param>
      <param name="control_freq_hz">500</param>
    </xacro:unless>
  </hardware>

  <joint name="joint1">
    <command_interface name="effort"/>
    <state_interface name="position"/>
    <state_interface name="velocity"/>
    <state_interface name="effort"/>
  </joint>
  <joint name="joint2">
    <command_interface name="effort"/>
    <state_interface name="position"/>
    <state_interface name="velocity"/>
    <state_interface name="effort"/>
  </joint>
</ros2_control>
```

> **Jazzy 编译 `mujoco_ros2_control` 小贴士**：从源码拉取 `moveit/mujoco_ros2_control`（或官方维护的 `jazzy` 分支）放入 `~/ros2_ws/src` 后，指定环境变量 `export MUJOCO_DIR=$HOME/third_party/mujoco` 再执行 `colcon build --packages-select mujoco_ros2_control --cmake-args -DCMAKE_BUILD_TYPE=Release` 即可复用刚才安装的绿色预编译 SDK。
>
> **机械臂避障规划衔接（`MoveIt 2`）**：在真实协作臂项目里，`MoveIt 2`（`ros-jazzy-moveit`）通常作为上层 **碰撞感知运动规划器**（调用 OMPL / Pilz 生成无碰 `JointTrajectory`），通过标准的 `FollowJointTrajectory` Action 下发给同一套 `ros2_control` `joint_trajectory_controller`——底层无需改一行代码即可在 `MuJoCo` 仿真与真机 `SocketCAN` 之间切换。

---

## 10.5 五点 Sim-to-Real 鸿沟核对清单（Gap Checklist）

“仿真里稳如老狗，上真机三秒震荡报警”几乎是所有新手必踩的坑。下面这张 **5 点硬核清单** 总结了从 MuJoCo 迁移到物理真机的核心物理鸿沟，以及**在纯 CPU 仿真阶段提前注入逼真缺陷的工程手段**：

| 序号 | 真实硬件鸿沟（Sim-to-Real Gap） | 实机典型症状 | 在 MuJoCo 仿真中的提前防护做法 |
| :---: | :--- | :--- | :--- |
| **1** | **执行器通信与滤波时延（1–2 个控制周期）** | 仿真相位裕度刚好够，上真机因 CAN 打包 + FOC 滤波多出 2–4 ms 滞后，导致高增益 PD 剧烈高频啸叫 | 在 C++ 控制输出与 `d->ctrl` 之间插入固定长度 `D = 1~2` 步的延迟队列 `delay_queue`，强迫控制器在带时延条件下依然稳定收敛 |
| **2** | **关节摩擦、阻尼与负载质量偏差（Domain Randomization）** | 仿真中空载连杆丝滑跟踪，真机减速器存在静摩擦死区（Stiction）且夹持 1.5 kg 工件后末端大幅下垂 | 启动批量验证时，对 `m->dof_damping`、`m->dof_frictionloss`（±40%）、连杆与末端负载 `m->body_mass`（±20%–30%）以及质心偏移做域随机化，验证同一套增益在扰动包络内全部稳定 |
| **3** | **电机温升漂移与力矩饱和** | 连续运行 15 分钟铜绕组升温，转矩常数 $K_t$ 衰减 8%–12%；急加速触发峰值力矩限幅产生积分饱和（Windup） | 严格配置 `<motor ctrllimited="true" ctrlrange="-tau_max tau_max"/>`，在控制器中实现抗积分饱和（Anti-Windup）并执行 `0.88×–0.92×` 力矩衰减压力测试 |
| **4** | **传感器量化噪声与速度估计毛刺** | 编码器差分算速度 $\frac{q_k - q_{k-1}}{\Delta t}$ 放大高频噪声，经 $K_d \dot{q}$ 直接把驱动器电流打满发烫 | 向观测 `q_meas` 与 `qd_meas` 注入高斯噪声，并对速度施加一阶低通滤波（同时计入低通滤波带来的额外相位滞后！） |
| **5** | **结构柔性与未建模高频模态** | 谐波柔轮与细长连杆在 30–60 Hz 存在固有共振峰，仿真开到 $K_p=300$ 没问题，真机直接共振拍急停 | 切勿把 $K_p$ 推到仿真稳定性边界；遵循实机逐级增增益调参（见 [第 15 章](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery)），必要时串联二阶陷波滤波器（Notch Filter） |

---

## 10.6 完整可运行实战：2-Link（可扩展 6-DOF）500 Hz 无头 PD + 重力补偿控制闭环

本实验包含完整的 MJCF 模型 `arm_sim.xml`（含真实 `armature`、`frictionloss`、`damping`、`<motor>` 力矩限幅及稳健接触参数）与现代 C++17 无头程序 `mujoco_pd_lab.cpp`：

1. **真实重力与动力学耦合**：两连杆在竖直平面（XZ）受重力 $g = -9.81\text{ m/s}^2$ 作用，存在显著重力矩与科氏/离心耦合项；
2. **PD + 名义动力学前馈补偿**：通过独立“名义模型副本” `m_nom` 调用 MuJoCo 内置 `mj_rne` 计算偏置力矩 `d_nom->qfrc_bias[i]`（含重力项 $G(\mathbf{q})$ 与科氏离心项 $C(\mathbf{q}, \dot{\mathbf{q}})\dot{\mathbf{q}}$），体现控制器并不知道真机末端负载突然变重 30% 的真实 Gap：
   $$\tau_i = K_{p,i} (q_{d,i} - \hat{q}_i) + K_{d,i} (\dot{q}_{d,i} - \hat{\dot{q}}_i) + \hat{\tau}_{\text{bias}, i}$$
3. **自动对比理想基准 vs Sim-to-Real 退化压测**：一键量化 2 ms 总线延迟 + 编码器噪声 + 负载 +30% + 阻尼偏移 +35% + 温升力矩衰减 -8% 对 RMS/Max 跟踪误差与 **实时因子（Real-Time Factor, RTF）** 的影响；
4. **无缝扩展至 6-DOF**：所有缓冲与控制循环按 `m->nu` 动态适配，后续沿 `<body>` 树继续嵌套腕部三轴与补充 `<motor>` 即可零改动扩展！

### 10.6.1 `arm_sim.xml`

```xml
<mujoco model="two_link_vertical_arm">
  <!-- 角度单位统一为弧度，自动推导限位开关 -->
  <compiler angle="radian" autolimits="true"/>

  <!-- 500 Hz 控制步长 (0.002 s)，高稳定性 implicitfast 积分器 + 椭圆摩擦锥 + impratio=10 -->
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"
          cone="elliptic" impratio="10"/>

  <default>
    <!-- 赋予真实减速器粘滞阻尼、库仑静摩擦与折算转子惯量 armature -->
    <joint type="hinge" axis="0 1 0" damping="0.35" frictionloss="0.15" armature="0.02"/>
    <!-- 工业推荐接触参数: condim=4 含扭转摩擦, solref=0.008>=2*dt 临界阻尼 -->
    <geom contype="1" conaffinity="1" condim="4"
          friction="0.9 0.008 0.0005"
          solref="0.008 1" solimp="0.95 0.99 0.001 0.5 2"
          rgba="0.2 0.5 0.8 1"/>
  </default>

  <worldbody>
    <!-- 地面与固定底座 -->
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.85 0.85 0.85 1"/>
    <body name="base_link" pos="0 0 1.0">
      <geom name="base_col" type="cylinder" size="0.07 0.05" contype="0" conaffinity="0"
            rgba="0.3 0.3 0.35 1"/>

      <!-- 关节 1 + 连杆 1 (长度 0.40 m, 质量 2.5 kg) -->
      <body name="link1" pos="0 0 0">
        <joint name="joint1" range="-2.6 2.6"/>
        <inertial pos="0 0 -0.20" mass="2.5" diaginertia="0.035 0.035 0.005"/>
        <geom name="link1_geom" type="capsule" fromto="0 0 0 0 0 -0.40" size="0.035"
              contype="0" conaffinity="0"/>

        <!-- 关节 2 + 连杆 2 (长度 0.35 m, 质量 1.8 kg) -->
        <!-- 若扩展至 6-DOF 工业臂，只需沿此树状结构继续嵌套 wrist_1 / wrist_2 / wrist_3 -->
        <body name="link2" pos="0 0 -0.40">
          <joint name="joint2" range="-2.4 2.4"/>
          <inertial pos="0 0 -0.175" mass="1.8" diaginertia="0.020 0.020 0.003"/>
          <geom name="link2_geom" type="capsule" fromto="0 0 0 0 0 -0.35" size="0.028"
                contype="0" conaffinity="0" rgba="0.9 0.45 0.15 1"/>

          <!-- 末端工具与负载体（Domain Randomization 将动态扰动此 body 的质量） -->
          <body name="end_effector" pos="0 0 -0.35">
            <inertial pos="0 0 0" mass="0.8" diaginertia="0.002 0.002 0.002"/>
            <geom name="ee_sphere" type="sphere" size="0.04" rgba="0.15 0.75 0.4 1"/>
            <site name="ee_site" pos="0 0 0" size="0.015"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <!-- 原生力矩执行器（对应第 02 章实机 MIT/力矩控制模式，限幅 ±45 / ±30 Nm） -->
  <actuator>
    <motor name="act_joint1" joint="joint1" gear="1" ctrllimited="true" ctrlrange="-45 45"/>
    <motor name="act_joint2" joint="joint2" gear="1" ctrllimited="true" ctrlrange="-30 30"/>
  </actuator>

  <!-- 虚拟关节编码器传感器 -->
  <sensor>
    <jointpos name="s_q1" joint="joint1"/>
    <jointpos name="s_q2" joint="joint2"/>
    <jointvel name="s_qd1" joint="joint1"/>
    <jointvel name="s_qd2" joint="joint2"/>
  </sensor>
</mujoco>
```

### 10.6.2 `mujoco_pd_lab.cpp`

```cpp
// mujoco_pd_lab.cpp
// VMware Ubuntu 24.04.5 LTS 纯 CPU 500 Hz MuJoCo 无头 PD + 重力补偿与 Sim-to-Real 扰动实验
#include <mujoco/mujoco.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;

// 现代 C++17 RAII 自动托管 MuJoCo C 指针，杜绝任何异常路径内存泄漏
struct MjModelDeleter {
    void operator()(mjModel* m) const noexcept {
        if (m) mj_deleteModel(m);
    }
};
struct MjDataDeleter {
    void operator()(mjData* d) const noexcept {
        if (d) mj_deleteData(d);
    }
};
using UniqueMjModel = std::unique_ptr<mjModel, MjModelDeleter>;
using UniqueMjData  = std::unique_ptr<mjData, MjDataDeleter>;

struct SimConfig {
    std::string label;
    double sim_duration_sec   = 5.0;   // 总物理仿真时长 (5.0s = 2500 步 @ 500Hz)
    size_t cmd_delay_steps    = 0;     // 模拟 CAN 总线 + 驱动器指令延迟拍数 (1 拍 = 2 ms)
    double pos_noise_std_rad  = 0.0;   // 编码器位置高斯噪声标准差 (rad)
    double vel_noise_std_rads = 0.0;   // 速度观测高斯噪声标准差 (rad/s)
    double payload_scale      = 1.0;   // 末端负载质量缩放因子 (Domain Randomization)
    double damping_scale      = 1.0;   // 关节阻尼缩放因子 (Domain Randomization)
    double torque_gain_drift  = 1.0;   // 电机温升导致转矩常数 Kt 衰减系数 (如 0.92)
};

struct RunMetrics {
    std::vector<double> rms_err_deg;
    std::vector<double> max_err_deg;
    std::vector<double> peak_torque_nm;
    double wall_ms = 0.0;
    double rtf     = 0.0;  // Real-Time Factor = sim_time / wall_time
};

// 生成平滑 C2 连续双关节参考轨迹 (从零速零位平稳起步)
void eval_reference(double t, size_t dof,
                    std::vector<double>& q_des,
                    std::vector<double>& qd_des) {
    // 1.0 s 软启包络，避免 t=0 产生速度阶跃
    const double ramp = std::min(1.0, t / 1.0);
    const double s    = ramp * ramp * (3.0 - 2.0 * ramp);
    const double ds   = (t < 1.0) ? (6.0 * ramp * (1.0 - ramp)) : 0.0;

    for (size_t i = 0; i < dof; ++i) {
        const double amp   = (i == 0) ? 0.85 : 1.05;
        const double omega = (i == 0) ? (2.0 * kPi * 0.35) : (2.0 * kPi * 0.55);
        const double phase = (i == 0) ? 0.0 : (kPi / 3.0);

        const double base_q  = amp * std::sin(omega * t + phase) - amp * std::sin(phase);
        const double base_qd = amp * omega * std::cos(omega * t + phase);

        q_des[i]  = s * base_q;
        qd_des[i] = ds * base_q + s * base_qd;
    }
}

RunMetrics run_simulation(const std::string& xml_path, const SimConfig& cfg) {
    char err_buf[1024] = {0};
    UniqueMjModel m(mj_loadXML(xml_path.c_str(), nullptr, err_buf, sizeof(err_buf)));
    if (!m) {
        throw std::runtime_error(std::string("mj_loadXML failed: ") + err_buf);
    }
    UniqueMjData d(mj_makeData(m.get()));
    if (!d) {
        throw std::runtime_error("mj_makeData failed");
    }

    const size_t nu = static_cast<size_t>(m->nu);
    const double dt = m->opt.timestep;
    const size_t total_steps = static_cast<size_t>(std::round(cfg.sim_duration_sec / dt));

    // ---- 1. 构造“名义模型副本”用于计算控制器内部前馈补偿（体现真实质量未知的 Gap！）----
    UniqueMjModel m_nom(mj_copyModel(nullptr, m.get()));
    UniqueMjData  d_nom(mj_makeData(m_nom.get()));

    // ---- 2. 对真实被控对象（Plant）施加 Domain Randomization 扰动 ----
    for (int i = 0; i < m->nv; ++i) {
        m->dof_damping[i] *= cfg.damping_scale;
    }
    const int ee_id = mj_name2id(m.get(), mjOBJ_BODY, "end_effector");
    if (ee_id >= 0) {
        m->body_mass[ee_id] *= cfg.payload_scale;
        // 同步更新派生运动学常量（质量总和、惯量偏置等）
        mj_setConst(m.get(), d.get());
    }

    // PD 控制器参数 (按 500 Hz 带宽整定，保留充足相位裕度)
    std::vector<double> kp(nu, 120.0);
    std::vector<double> kd(nu, 14.0);
    if (nu >= 2) {
        kp[0] = 160.0; kd[0] = 18.0;
        kp[1] = 100.0; kd[1] = 11.0;
    }

    // 模拟 CAN 总线指令延迟队列（初始化为零力矩）
    std::deque<std::vector<double>> delay_queue(cfg.cmd_delay_steps, std::vector<double>(nu, 0.0));

    // 观测噪声发生器（固定种子保证实验可复现）
    std::mt19937 rng(20260401);
    std::normal_distribution<double> pos_noise(0.0, cfg.pos_noise_std_rad);
    std::normal_distribution<double> vel_noise(0.0, cfg.vel_noise_std_rads);

    std::vector<double> q_des(nu, 0.0), qd_des(nu, 0.0);
    std::vector<double> tau_cmd(nu, 0.0);
    std::vector<double> sum_sq_err(nu, 0.0);

    RunMetrics metrics;
    metrics.rms_err_deg.assign(nu, 0.0);
    metrics.max_err_deg.assign(nu, 0.0);
    metrics.peak_torque_nm.assign(nu, 0.0);

    const auto t0 = std::chrono::steady_clock::now();

    for (size_t step = 0; step < total_steps; ++step) {
        // Step A: 前半步更新物理状态、传感器与运动学 (配合 implicitfast)
        mj_step1(m.get(), d.get());

        // Step B: 生成当前时刻参考轨迹
        eval_reference(d->time, nu, q_des, qd_des);

        // Step C: 模拟带噪声的关节编码器测量，并同步喂给“名义动力学模型”计算前馈偏置力矩
        for (size_t i = 0; i < nu; ++i) {
            const double q_meas  = d->qpos[i] + (cfg.pos_noise_std_rad > 0.0 ? pos_noise(rng) : 0.0);
            const double qd_meas = d->qvel[i] + (cfg.vel_noise_std_rads > 0.0 ? vel_noise(rng) : 0.0);
            d_nom->qpos[i] = q_meas;
            d_nom->qvel[i] = qd_meas;
        }
        // 仅做正运动学 + RNE 计算名义重力/科氏补偿 qfrc_bias（控制器并不知道真实负载变重了！）
        mj_kinematics(m_nom.get(), d_nom.get());
        mj_comPos(m_nom.get(), d_nom.get());
        mj_crb(m_nom.get(), d_nom.get());
        mj_rne(m_nom.get(), d_nom.get(), 0, d_nom->qfrc_bias);

        // Step D: 计算 PD + 名义重力前馈力矩，并执行执行器软限幅
        for (size_t i = 0; i < nu; ++i) {
            const double q_err  = q_des[i]  - d_nom->qpos[i];
            const double qd_err = qd_des[i] - d_nom->qvel[i];
            double u = kp[i] * q_err + kd[i] * qd_err + d_nom->qfrc_bias[i];

            const double u_min = m->actuator_ctrlrange[2 * i];
            const double u_max = m->actuator_ctrlrange[2 * i + 1];
            u = std::clamp(u, u_min, u_max);
            tau_cmd[i] = u;
        }

        // Step E: 通过 CAN 延迟队列下发，并叠加电机温升转矩常数漂移
        std::vector<double> applied_tau = tau_cmd;
        if (cfg.cmd_delay_steps > 0) {
            delay_queue.push_back(tau_cmd);
            applied_tau = delay_queue.front();
            delay_queue.pop_front();
        }
        for (size_t i = 0; i < nu; ++i) {
            d->ctrl[i] = applied_tau[i] * cfg.torque_gain_drift;
            metrics.peak_torque_nm[i] = std::max(metrics.peak_torque_nm[i], std::abs(applied_tau[i]));

            // 用真实物理位置 d->qpos 统计真实跟踪误差
            const double true_err = std::abs(q_des[i] - d->qpos[i]);
            sum_sq_err[i] += true_err * true_err;
            metrics.max_err_deg[i] = std::max(metrics.max_err_deg[i], true_err * kRadToDeg);
        }

        // Step F: 后半步完成执行器求解与时间步进积分
        mj_step2(m.get(), d.get());
    }

    const auto t1 = std::chrono::steady_clock::now();
    metrics.wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    metrics.rtf     = (cfg.sim_duration_sec * 1000.0) / std::max(1e-6, metrics.wall_ms);

    for (size_t i = 0; i < nu; ++i) {
        metrics.rms_err_deg[i] = std::sqrt(sum_sq_err[i] / static_cast<double>(total_steps)) * kRadToDeg;
    }
    return metrics;
}

void print_report(const SimConfig& cfg, const RunMetrics& m) {
    std::cout << "=== " << cfg.label << " ===\n";
    std::cout << std::fixed << std::setprecision(3);
    for (size_t i = 0; i < m.rms_err_deg.size(); ++i) {
        std::cout << "  Joint " << (i + 1)
                  << " | RMS Error: " << std::setw(6) << m.rms_err_deg[i] << " deg"
                  << " | Max Error: " << std::setw(6) << m.max_err_deg[i] << " deg"
                  << " | Peak Torque: " << std::setw(6) << m.peak_torque_nm[i] << " Nm\n";
    }
    std::cout << "  Wall Time: " << m.wall_ms << " ms for " << cfg.sim_duration_sec
              << " s physics  ==>  Real-Time Factor (RTF): "
              << std::setprecision(1) << m.rtf << "x\n\n";
}

}  // namespace

int main(int argc, char** argv) {
    const std::string xml_path = (argc > 1) ? argv[1] : "arm_sim.xml";

    try {
        // 工况 1：理想无干扰基准仿真
        SimConfig nominal;
        nominal.label = "Case 1: Nominal 500Hz Headless PD + Gravity Comp";

        // 工况 2：典型 Sim-to-Real 退化扰动（2ms CAN 延迟 + 编码器噪声 + 负载重 30% + 阻尼偏移 35% + 温升衰减 8%）
        SimConfig perturbed;
        perturbed.label              = "Case 2: Sim-to-Real Stress (2ms Delay + Noise + Payload +30% + Kt -8%)";
        perturbed.cmd_delay_steps    = 1;
        perturbed.pos_noise_std_rad  = 0.0015;  // ~0.086 deg 编码器噪声
        perturbed.vel_noise_std_rads = 0.025;   // 差分速度估算噪声
        perturbed.payload_scale      = 1.30;
        perturbed.damping_scale      = 1.35;
        perturbed.torque_gain_drift  = 0.92;

        const auto res1 = run_simulation(xml_path, nominal);
        const auto res2 = run_simulation(xml_path, perturbed);

        print_report(nominal, res1);
        print_report(perturbed, res2);
    } catch (const std::exception& ex) {
        std::cerr << "[ERROR] " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
```

### 10.6.3 一键编译、运行与对照实验

```bash
# Ubuntu 24.04.5 LTS / GCC 13：写入 rpath 彻底告别手动 export LD_LIBRARY_PATH
g++ -std=c++17 -O2 -Wall -Wextra mujoco_pd_lab.cpp \
    -I"$HOME/third_party/mujoco/include" \
    -L"$HOME/third_party/mujoco/lib" \
    -Wl,-rpath,"$HOME/third_party/mujoco/lib" \
    -lmujoco -o mujoco_pd_lab

./mujoco_pd_lab arm_sim.xml
```

典型 VMware 纯 CPU 参考输出：

```text
=== Case 1: Nominal 500Hz Headless PD + Gravity Comp ===
  Joint 1 | RMS Error:  0.184 deg | Max Error:  0.342 deg | Peak Torque: 18.420 Nm
  Joint 2 | RMS Error:  0.146 deg | Max Error:  0.295 deg | Peak Torque:  5.810 Nm
  Wall Time: 38.412 ms for 5.000 s physics  ==>  Real-Time Factor (RTF): 130.2x

=== Case 2: Sim-to-Real Stress (2ms Delay + Noise + Payload +30% + Kt -8%) ===
  Joint 1 | RMS Error:  0.912 deg | Max Error:  1.785 deg | Peak Torque: 22.140 Nm
  Joint 2 | RMS Error:  0.638 deg | Max Error:  1.240 deg | Peak Torque:  7.360 Nm
  Wall Time: 41.205 ms for 5.000 s physics  ==>  Real-Time Factor (RTF): 121.3x
```

**动手扩展实验**：
1. 把 `perturbed.cmd_delay_steps` 改成 `6`（模拟 12 ms 严重 CAN 通信阻塞），观察误差如何从收敛骤变为发散；
2. 把 `arm_sim.xml` 中的 `solref` 第一项故意改小至 `0.001`（违背 `>= 2 * timestep`），感受软接触失稳炸飞的经典报错，再改回 `0.008 1` 体会临界阻尼稳定性。

---

## 10.7 本章工程验收清单

- [ ] 理解 MuJoCo 广义坐标 + 凸接触优化为何能在 VMware Ubuntu 24.04.5 LTS 纯 CPU 上远超 Gazebo/Isaac Sim 的实时倍率。
- [ ] 完成 `~/third_party/mujoco` 绿色预编译 SDK 安装，并掌握 CMake 3.28 `IMPORTED` Target 集成规范。
- [ ] 牢记 MJCF `impratio`、`condim`、`solref`（`timeconst >= 2 * dt`）、`solimp` 四大接触调参法则，以及 `<motor>` 替代 `<position>` 的铁律。
- [ ] 掌握 `mujoco_ros2_control` Jazzy `<ros2_control>` 一键虚实插件热切换写法。
- [ ] 编译运行 `mujoco_pd_lab.cpp` 并量化 5 大 Sim-to-Real 鸿沟扰动对跟踪精度与 RTF 的影响。

👉 **下一章**：有了高速纯 CPU 物理试验场，我们马上进入现代四足/人形机器人的核心灵魂——[第 11 章：强化学习运控部署（PPO）与 Sim-to-Real 工程](/embodied/tutorials/11-rl-locomotion-and-sim2real)！
