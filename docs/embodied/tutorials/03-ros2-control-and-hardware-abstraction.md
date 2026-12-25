---
title: 第 03 章：ros2_control 硬件抽象层与控制器架构
description: 工业级 ROS 2 Jazzy ros2_control 全栈解耦指南：SystemInterface/SensorInterface/ActuatorInterface 三大抽象接口、ResourceManager 与 ControllerManager 调度机制、完整生命周期（on_init/on_configure/on_activate/read/write）、URDF ros2_control 标签与 ros2_controllers YAML 实战，以及完整可编译 ROS 2 Jazzy C++17 自定义 MitCanHardwareInterface 插件（含 pluginlib XML、CMakeLists.txt、package.xml 与零硬件 Mock 回环验证）。
---

# 第 03 章：`ros2_control` 硬件抽象层与控制器架构

> **本章工程定位**：在 [第 01 章](/embodied/tutorials/01-ros2-jazzy-dds-zerocopy) 打通了上层 ROS 2 Jazzy 零拷贝通信，在 [第 02 章](/embodied/tutorials/02-socketcan-ethercat-rt-loop) 手写了底层 SocketCAN / EtherCAT 1 kHz 实时总线收发之后，一个直接决定工程能否长期维护的架构问题摆在面前：**如果你换了一家关节电机（比如从宇树换成达妙或 EtherCAT 伺服），或者想把真机控制器原封不动切到 MuJoCo / Gazebo 仿真器里跑回归测试，难道要把上层规划和控制器代码全部重写吗？**
>
> **`ros2_control`** 正是 ROS 2 生态中解决这一问题的标准**硬件抽象层（Hardware Abstraction Layer, HAL）**。它用类似“电力规约驱动适配器 + 内存点表映射”的架构，把**实时控制器算法**与**物理总线驱动**彻底解耦，让同一套 PID / 阻抗 / 轨迹控制器可以零代码改动地在真机 CAN、EtherCAT 与仿真后端之间一键切换。
>
> **前置知识衔接**：[第 01 章：ROS 2 Jazzy 与 DDS 实时通信](/embodied/tutorials/01-ros2-jazzy-dds-zerocopy) · [第 02 章：SocketCAN / EtherCAT 与 1 kHz 硬实时控制环](/embodied/tutorials/02-socketcan-ethercat-rt-loop) · [第 03 章（AI 基础）：现代 C++17 核心内功](/edge-ai/tutorials/03-modern-cpp-for-ai)

---

## 03.1 为什么工业机器人必须引入 `ros2_control`？

如果直接在每个 ROS 2 Node 里 `open()` 一个 `can0` socket 并自己开线程跑控制器，一旦系统扩张到“底盘 + 双臂 + 灵巧手 + 头部云台”，很快就会遭遇三场工程灾难：

1. **总线争抢与竞态**：两个控制器同时向同一个 `can0` 写帧，或同时读取接收队列导致丢帧；
2. **非实时 DDS 污染硬实时环**：上层通过 Topic `/joint_cmd` 下发指令给驱动节点，经过序列化与内核协议栈后抖动轻松突破 `5–20 ms`；
3. **仿真与真机两套代码（Sim-Real 代码分叉）**：仿真里订阅 Gazebo Topic，真机里调 SocketCAN API，最后“仿真跑通、真机炸机”。

`ros2_control` 通过**同进程插件化 + 静态内存指针绑定（StateInterface / CommandInterface）**同时消灭了上述三大痛点：

```text
┌──────────────────────────────────────────────────────────────────────────────────┐
│  上层规划与任务层（MoveIt 2 / Nav2 / VLA Action Client）   [非实时 · 10~50 Hz]     │
│  通过 ROS 2 Action / Topic 与控制器交互（例如 /follow_joint_trajectory）           │
└───────────────────────────────────────┬──────────────────────────────────────────┘
                                        │ (无锁缓冲 / RealtimeBuffer 跨线程交接)
┌───────────────────────────────────────▼──────────────────────────────────────────┐
│  controller_manager（单进程 · 实时控制主循环 control_node · 500 Hz ~ 1 kHz）        │
│  ┌────────────────────────────────────────────────────────────────────────────┐  │
│  │  Controllers（pluginlib 动态加载，每周期调用 update(time, period)）          │  │
│  │  • joint_state_broadcaster (只读 StateInterface → 发布 /joint_states)       │  │
│  │  • joint_trajectory_controller (读写位置/速度/力矩接口)                      │  │
│  │  • diff_drive_controller / forward_command_controller / 自定义阻抗控制器     │  │
│  └──────────────────────────┬───────────────────────────▲─────────────────────┘  │
│                             │ 写入 CommandInterface      │ 读取 StateInterface    │
│                             │ (裸 double* 内存引用!)     │ (裸 double* 内存引用!) │
│  ┌──────────────────────────▼───────────────────────────┴─────────────────────┐  │
│  │  ResourceManager（所有权仲裁器：独占租借 CommandInterface，防两控制器抢同一轴）│  │
│  │  统一维护一张扁平全局点表："<joint>/<interface>" -> double* 内存地址          │  │
│  └──────────────────────────┬───────────────────────────▲─────────────────────┘  │
│                             │ 调用 write(time, period)  │ 调用 read(time, period)│
│  ┌──────────────────────────▼───────────────────────────┴─────────────────────┐  │
│  │  Hardware Components（pluginlib 动态加载）                                   │  │
│  │  • SystemInterface  (读写多关节整机，如 6-DOF 机械臂 / 四足机器人)             │  │
│  │  • ActuatorInterface (单电机执行器抽象)                                      │  │
│  │  • SensorInterface  (只读传感器，如六维力/IMU/编码器)                        │  │
│  └────────────────────────────────────────────────────────────────────────────┘  │
└───────────────────────────────────────┬──────────────────────────────────────────┘
                                        │ SocketCAN (MIT 协议) / EtherCAT PDO / Sim
                                        ▼
                       物理关节电机驱动器 / MuJoCo 仿真插件
```

### 电力自动化与嵌入式 C++ 类比（秒懂全局点表设计！）

| `ros2_control` 核心概念 | 电力规约 / 嵌入式 SCADA 等价物 | 工程本质与性能保障 |
| :--- | :--- | :--- |
| **`ResourceManager`** | **RTU 实时数据库 / 全局共享点表（Point Table）** | 在初始化期将所有关节的 `position` / `velocity` / `effort` 映射为唯一键名与 `double*` 指针 |
| **`StateInterface`** | **遥测/遥信点（AI/DI，只读共享内存）** | 控制器持有的 `LoanedStateInterface` 只允许读取底层 `read()` 刷新的物理值 |
| **`CommandInterface`** | **遥控/遥调点（AO/DO，独占互斥所有权）** | 任意时刻**只能有一个活跃控制器**租借某关节的某个控制接口，杜绝双主站争控 |
| **`HardwareInterface`** | **南向规约驱动适配器（IEC 104 / Modbus / CAN）** | 只负责字节流封包、定点量化缩放、超时看门狗与硬件生命周期，不含任何控制律 |
| **`ControllerInterface`** | **AGC/AVC 闭环调控策略模块** | 只面向抽象 SI 单位（`rad`, `rad/s`, `N·m`）做数学计算，不关心底层是 CAN 还是仿真 |
| **`read() -> update() -> write()`** | **PLC 扫描周期（输入采样 → 逻辑运算 → 输出刷新）** | **单线程确定性顺序执行，零序列化、零动态内存分配、零 DDS 拷贝！** |

> **关键性能认知**：在实时控制主循环中，控制器读写 `CommandInterface` / `StateInterface` 本质上就是**解引用一个预绑定的 `double*` 指针**（纳秒级耗时），没有任何哈希查找、字符串拼接或加锁开销！

---

## 03.2 三大硬件接口类型与生命周期状态机

### 03.2.1 `SystemInterface` vs `ActuatorInterface` vs `SensorInterface`

| 抽象基类 | 导出接口 | 典型硬件与适用场景 | 工程选择建议 |
| :--- | :--- | :--- | :--- |
| **`SystemInterface`** | `State` + `Command`（多关节整体） | 多轴共用一条 CAN/EtherCAT 总线（如 6-DOF 臂、四足、人形机器人、差速底盘） | **90% 具身智能项目首选！** 方便统一帧同步、批量打包发送与总线仲裁 |
| **`ActuatorInterface`** | `State` + `Command`（严格 1 关节） | 每个电机独立一根 RS-485/串口或独立驱动盒，按单轴热插拔复用 | 适合模块化单关节测试台或积木式多轴拼装 |
| **`SensorInterface`** | 仅 `State`（严格只读） | 六维力/力矩传感器（ATI/坤维）、独立 IMU、绝对值拉线编码器 | 强制只读语义，防止误导出 `CommandInterface` |

### 03.2.2 `ros2_control` 生命周期状态机（Jazzy 标准）

`ros2_control` 在 Jazzy 中深度复用 `rclcpp_lifecycle` 的状态转移语义。工程落地时，**必须明确每个回调里允许做什么、严禁做什么**：

```text
  [Unconfigured]
        │  on_init(HardwareInfo)       ← 解析 URDF 参数/校验关节数与接口名，不打开硬件!
        │  on_configure(State)         ← 初始化内存缓冲区、创建 SocketCAN / 打开串口
        ▼
   [Inactive] ◄──── on_deactivate()    ← 安全下电/发送零力矩或阻尼模式帧 (stop motors!)
        │  on_activate(State)          ← 使能电机、读取初始编码器同步 command=state 防飞车!
        ▼
    [Active]  ◄══► read(t, dt) → Controller::update(t, dt) → write(t, dt)  (1 kHz!)
        │
  on_error() / on_cleanup() / on_shutdown()  ← 关闭 fd、释放资源、触发安全急停
```

> **真机防飞车生死线（`on_activate` 无扰切换 Bumpless Transfer）**：
> 在 `on_activate()` 中，**必须先从硬件读取一次当前真实关节角，并把 `hw_commands_pos_` 赋值为 `hw_states_pos_`**！否则若默认 `hw_commands_pos_ = 0.0` 而机械臂当前停在 `1.5 rad`，电机使能的一瞬间就会收到 `1.5 rad` 的阶跃目标，以最大力矩暴甩撞毁工装！这与电力系统并网前必须“追踪当前实测设定值（Track Mode）”实现无扰切换完全一致。

### 03.2.3 ROS 2 Jazzy 中 `on_init` / `export_interfaces` API 要点

相比早期旧版接口，**ROS 2 Jazzy** 推荐的 `ros2_control`（4.x）最佳实践包括：
- 使用 `hardware_interface::CallbackReturn`（`SUCCESS` / `ERROR` / `FAILURE`）与 `hardware_interface::return_type`（`OK` / `ERROR`）；
- `on_init(const hardware_interface::HardwareInfo & info)` 中先调用父类 `SystemInterface::on_init(info)` 并校验每个 `<joint>` 的 `command_interfaces` 与 `state_interfaces` 数量与名称；
- 生产级实时环内（`read()` / `write()`）**严禁**调用 `RCLCPP_INFO`（会触发堆分配和 I/O 阻塞）、**严禁** `std::vector::push_back` 或 `throw` 异常。如果必须打印故障日志，使用 `RCLCPP_ERROR_THROTTLED` 或通过无锁环形队列投递给后台非实时线程。
- Jazzy 也内置了 `mock_components/GenericSystem` 替代了旧版独立测试桩，用于快速无硬件验证控制器链。

---

## 03.3 URDF `<ros2_control>` 标签与 `ros2_controllers.yaml` 配置

在 `ros2_control` 体系里，硬件插件的加载参数全部通过 **URDF 中的 `<ros2_control>` 标签** 声明，而控制器的加载与频率配置集中在 **`ros2_controllers.yaml`** 中。

### 03.3.1 URDF `<ros2_control>` 声明示例（支持参数化切换仿真/真机）

```xml
<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro" name="mit_arm_2dof">

  <xacro:arg name="use_mock_hardware" default="true"/>
  <xacro:arg name="can_interface" default="vcan0"/>

  <!-- 简化连杆与关节定义（完整运动学惯量详见第 04/05 章） -->
  <link name="base_link"/>
  <link name="link1"/>
  <link name="link2"/>

  <joint name="joint1" type="revolute">
    <parent link="base_link"/>
    <child link="link1"/>
    <origin xyz="0 0 0.15" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-3.1416" upper="3.1416" effort="12.0" velocity="20.0"/>
  </joint>

  <joint name="joint2" type="revolute">
    <parent link="link1"/>
    <child link="link2"/>
    <origin xyz="0.35 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-2.50" upper="2.50" effort="12.0" velocity="20.0"/>
  </joint>

  <!-- 核心：ros2_control 硬件插件与接口点表声明 -->
  <ros2_control name="MitArmSystem" type="system">
    <hardware>
      <plugin>mit_can_hardware/MitCanHardwareInterface</plugin>
      <param name="can_interface">$(arg can_interface)</param>
      <param name="use_mock">$(arg use_mock_hardware)</param>
      <param name="watchdog_timeout_ms">20</param>
      <param name="p_max">12.5</param>
      <param name="v_max">30.0</param>
      <param name="t_max">12.0</param>
      <param name="kp_max">500.0</param>
      <param name="kd_max">5.0</param>
    </hardware>

    <joint name="joint1">
      <param name="motor_can_id">1</param>
      <param name="feedback_can_id">0x11</param>
      <param name="gear_ratio">1.0</param>
      <param name="zero_offset_rad">0.0</param>
      <param name="default_kp">25.0</param>
      <param name="default_kd">1.2</param>
      <command_interface name="position">
        <param name="min">-3.1416</param>
        <param name="max">3.1416</param>
      </command_interface>
      <command_interface name="velocity"/>
      <command_interface name="effort"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
      <state_interface name="effort"/>
    </joint>

    <joint name="joint2">
      <param name="motor_can_id">2</param>
      <param name="feedback_can_id">0x12</param>
      <param name="gear_ratio">1.0</param>
      <param name="zero_offset_rad">0.0</param>
      <param name="default_kp">20.0</param>
      <param name="default_kd">1.0</param>
      <command_interface name="position">
        <param name="min">-2.50</param>
        <param name="max">2.50</param>
      </command_interface>
      <command_interface name="velocity"/>
      <command_interface name="effort"/>
      <state_interface name="position"/>
      <state_interface name="velocity"/>
      <state_interface name="effort"/>
    </joint>
  </ros2_control>
</robot>
```

> **提示**：上例在 `xacro` 模式下使用 `$(arg ...)` 语法。如果直接以纯 `.urdf` 加载而不经 `xacro` 展开，请把 `$(arg can_interface)` 直接写为具体字符串 `vcan0`。

### 03.3.2 `config/ros2_controllers.yaml`

```yaml
controller_manager:
  ros__parameters:
    update_rate: 500  # 500 Hz (每周期 2.0 ms，与第 02 章 SocketCAN 实验室对齐)

    joint_state_broadcaster:
      type: joint_state_broadcaster/JointStateBroadcaster

    arm_trajectory_controller:
      type: joint_trajectory_controller/JointTrajectoryController

    forward_effort_controller:
      type: forward_command_controller/ForwardCommandController

joint_state_broadcaster:
  ros__parameters:
    joints:
      - joint1
      - joint2
    interfaces:
      - position
      - velocity
      - effort

arm_trajectory_controller:
  ros__parameters:
    joints:
      - joint1
      - joint2
    command_interfaces:
      - position
    state_interfaces:
      - position
      - velocity
    state_publish_rate: 50.0
    action_monitor_rate: 20.0
    allow_partial_joints_goal: false
    open_loop_control: false
    allow_integration_in_goal_trajectories: true
    constraints:
      stopped_velocity_tolerance: 0.02
      goal_time: 0.5
      joint1:
        goal: 0.03
        trajectory: 0.10
      joint2:
        goal: 0.03
        trajectory: 0.10

# 仅在 inactive 切换模式下按需激活，避免与 arm_trajectory_controller 同时争用同一关节
forward_effort_controller:
  ros__parameters:
    joints:
      - joint1
      - joint2
    interface_name: effort
```

---

## 03.4 完整可编译 ROS 2 Jazzy C++17 自定义硬件插件实战：`mit_can_hardware`

下面我们构建一个**生产骨架级、零占位省略、完整可编译**的 `ros2_control` 插件包 **`mit_can_hardware`**：
- 内置 [第 02 章](/embodied/tutorials/02-socketcan-ethercat-rt-loop) 的 **MIT 8 字节 CAN 位域定点量化/反量化协议**；
- 同时支持 **真实 Linux SocketCAN（`can0` / `vcan0`）** 与 **内置一阶阻尼 Mock 回环（`use_mock:=true`）**，即使不接电机甚至不建 `vcan0` 也能立刻验证控制闭环；
- 实现 **无扰切换（Bumpless Transfer）**、**非阻塞 `recv()` 读取与通信看门狗（Watchdog）**、**关节软件限位与力矩限幅**、以及**安全停机发送零力矩阻尼帧**！

### 03.4.1 目录结构

```text
~/ros2_ws/src/mit_can_hardware/
├── CMakeLists.txt
├── package.xml
├── mit_can_hardware.xml
├── include/mit_can_hardware/
│   └── mit_can_hardware.hpp
├── src/
│   └── mit_can_hardware.cpp
├── urdf/
│   └── mit_arm_2dof.urdf.xacro
├── config/
│   └── ros2_controllers.yaml
└── launch/
    └── bringup.launch.py
```

### 03.4.2 安装 ROS 2 Jazzy 依赖（Ubuntu 24.04.5 LTS）

```bash
sudo apt update
sudo apt install -y \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers \
  ros-jazzy-controller-manager \
  ros-jazzy-hardware-interface \
  ros-jazzy-pluginlib \
  ros-jazzy-xacro \
  ros-jazzy-robot-state-publisher \
  can-utils
```

### 03.4.3 `package.xml`

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>mit_can_hardware</name>
  <version>1.0.0</version>
  <description>Production-style ROS 2 Jazzy ros2_control SystemInterface plugin for MIT-protocol SocketCAN actuators with built-in mock fallback and watchdog.</description>
  <maintainer email="robotics@example.com">Robotics Engineer</maintainer>
  <license>Apache-2.0</license>

  <buildtool_depend>ament_cmake</buildtool_depend>

  <depend>hardware_interface</depend>
  <depend>pluginlib</depend>
  <depend>rclcpp</depend>
  <depend>rclcpp_lifecycle</depend>

  <exec_depend>controller_manager</exec_depend>
  <exec_depend>joint_state_broadcaster</exec_depend>
  <exec_depend>joint_trajectory_controller</exec_depend>
  <exec_depend>forward_command_controller</exec_depend>
  <exec_depend>robot_state_publisher</exec_depend>
  <exec_depend>xacro</exec_depend>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

### 03.4.4 `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.20)
project(mit_can_hardware LANGUAGES CXX)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(ament_cmake REQUIRED)
find_package(hardware_interface REQUIRED)
find_package(pluginlib REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_lifecycle REQUIRED)

add_library(${PROJECT_NAME} SHARED
  src/mit_can_hardware.cpp
)

target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)

ament_target_dependencies(${PROJECT_NAME}
  hardware_interface
  pluginlib
  rclcpp
  rclcpp_lifecycle
)

pluginlib_export_plugin_description_file(hardware_interface mit_can_hardware.xml)

install(
  DIRECTORY include/
  DESTINATION include
)

install(
  TARGETS ${PROJECT_NAME}
  EXPORT export_${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(
  DIRECTORY urdf config launch
  DESTINATION share/${PROJECT_NAME}
)

ament_export_include_directories(include)
ament_export_libraries(${PROJECT_NAME})
ament_export_targets(export_${PROJECT_NAME})
ament_export_dependencies(hardware_interface pluginlib rclcpp rclcpp_lifecycle)

ament_package()
```

### 03.4.5 `mit_can_hardware.xml`（`pluginlib` 注册清单）

```xml
<library path="mit_can_hardware">
  <class name="mit_can_hardware/MitCanHardwareInterface"
         type="mit_can_hardware::MitCanHardwareInterface"
         base_class_type="hardware_interface::SystemInterface">
    <description>
      SocketCAN MIT-mode hardware interface plugin for ROS 2 Jazzy ros2_control,
      supporting deterministic fixed-point packing, bumpless activation,
      communication watchdog, and zero-hardware mock simulation.
    </description>
  </class>
</library>
```

> **新手头号踩坑**：`mit_can_hardware.xml` 中的 `name` 属性（`mit_can_hardware/MitCanHardwareInterface`）必须与 URDF `<plugin>` 标签里的字符串**逐字符完全一致**，而 `type` 必须是 C++ 里的**完整命名空间 + 类名**（`mit_can_hardware::MitCanHardwareInterface`）！

### 03.4.6 `include/mit_can_hardware/mit_can_hardware.hpp`

```cpp
#ifndef MIT_CAN_HARDWARE__MIT_CAN_HARDWARE_HPP_
#define MIT_CAN_HARDWARE__MIT_CAN_HARDWARE_HPP_

#include <cstdint>
#include <string>
#include <vector>

#include "hardware_interface/handle.hpp"
#include "hardware_interface/hardware_info.hpp"
#include "hardware_interface/system_interface.hpp"
#include "hardware_interface/types/hardware_interface_return_values.hpp"
#include "hardware_interface/types/hardware_interface_type_values.hpp"
#include "rclcpp/macros.hpp"
#include "rclcpp_lifecycle/state.hpp"

namespace mit_can_hardware
{

struct MitLimits
{
  double p_max = 12.5;   // rad
  double v_max = 30.0;   // rad/s
  double t_max = 12.0;   // N*m
  double kp_max = 500.0; // N*m/rad
  double kd_max = 5.0;   // N*m*s/rad
};

struct JointConfig
{
  std::string name;
  uint32_t motor_can_id = 1;
  uint32_t feedback_can_id = 0x11;
  double gear_ratio = 1.0;
  double zero_offset_rad = 0.0;
  double default_kp = 20.0;
  double default_kd = 1.0;
  double pos_min = -3.1416;
  double pos_max = 3.1416;
};

class MitCanHardwareInterface : public hardware_interface::SystemInterface
{
public:
  RCLCPP_SHARED_PTR_DEFINITIONS(MitCanHardwareInterface)

  MitCanHardwareInterface() = default;
  ~MitCanHardwareInterface() override;

  hardware_interface::CallbackReturn on_init(
    const hardware_interface::HardwareInfo & info) override;

  hardware_interface::CallbackReturn on_configure(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_cleanup(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_activate(
    const rclcpp_lifecycle::State & previous_state) override;

  hardware_interface::CallbackReturn on_deactivate(
    const rclcpp_lifecycle::State & previous_state) override;

  std::vector<hardware_interface::StateInterface> export_state_interfaces() override;
  std::vector<hardware_interface::CommandInterface> export_command_interfaces() override;

  hardware_interface::return_type read(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

  hardware_interface::return_type write(
    const rclcpp::Time & time, const rclcpp::Duration & period) override;

private:
  // MIT 定点量化辅助函数（与第 02 章完全对齐）
  static uint16_t float_to_uint(double x, double x_min, double x_max, int bits);
  static double uint_to_float(uint16_t x_int, double x_min, double x_max, int bits);
  static uint32_t parse_u32(const std::string & s, uint32_t fallback);
  static double parse_double(const std::string & s, double fallback);
  static bool parse_bool(const std::string & s, bool fallback);

  bool open_can_socket();
  void close_can_socket();
  bool send_special_cmd(uint32_t can_id, uint8_t last_byte);
  bool send_mit_frame(size_t idx, double p_des, double v_des,
                      double kp, double kd, double t_ff);
  void drain_can_rx(int64_t now_ns);

  // 配置参数
  std::string can_interface_{"vcan0"};
  bool use_mock_{true};
  int64_t watchdog_timeout_ns_{20'000'000LL};  // 20 ms
  MitLimits limits_{};
  std::vector<JointConfig> joints_;

  // SocketCAN 文件描述符
  int can_fd_{-1};
  bool hardware_active_{false};

  // 全局连续内存点表（与 ros2_control 指针零拷贝绑定，严禁运行期 resize!）
  std::vector<double> hw_state_pos_;
  std::vector<double> hw_state_vel_;
  std::vector<double> hw_state_eff_;
  std::vector<double> hw_cmd_pos_;
  std::vector<double> hw_cmd_vel_;
  std::vector<double> hw_cmd_eff_;
  std::vector<int64_t> last_rx_ns_;
  std::vector<bool> rx_ever_received_;
  std::vector<bool> fault_latched_;
  std::vector<double> mock_prev_pos_;
};

}  // namespace mit_can_hardware

#endif  // MIT_CAN_HARDWARE__MIT_CAN_HARDWARE_HPP_
```

### 03.4.7 `src/mit_can_hardware.cpp`

```cpp
#include "mit_can_hardware/mit_can_hardware.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "pluginlib/class_list_macros.hpp"
#include "rclcpp/rclcpp.hpp"

namespace mit_can_hardware
{

namespace
{
const rclcpp::Logger kLogger = rclcpp::get_logger("MitCanHardwareInterface");
}  // namespace

MitCanHardwareInterface::~MitCanHardwareInterface()
{
  close_can_socket();
}

uint16_t MitCanHardwareInterface::float_to_uint(double x, double x_min, double x_max, int bits)
{
  const double clamped = std::clamp(x, x_min, x_max);
  const double span = x_max - x_min;
  const uint32_t max_int = (1U << bits) - 1U;
  return static_cast<uint16_t>((clamped - x_min) * static_cast<double>(max_int) / span);
}

double MitCanHardwareInterface::uint_to_float(uint16_t x_int, double x_min, double x_max, int bits)
{
  const double span = x_max - x_min;
  const uint32_t max_int = (1U << bits) - 1U;
  return (static_cast<double>(x_int) * span / static_cast<double>(max_int)) + x_min;
}

uint32_t MitCanHardwareInterface::parse_u32(const std::string & s, uint32_t fallback)
{
  if (s.empty()) {
    return fallback;
  }
  try {
    return static_cast<uint32_t>(std::stoul(s, nullptr, 0));  // 支持十进制与 0x 十六进制
  } catch (...) {
    return fallback;
  }
}

double MitCanHardwareInterface::parse_double(const std::string & s, double fallback)
{
  if (s.empty()) {
    return fallback;
  }
  try {
    return std::stod(s);
  } catch (...) {
    return fallback;
  }
}

bool MitCanHardwareInterface::parse_bool(const std::string & s, bool fallback)
{
  if (s == "true" || s == "True" || s == "1") {
    return true;
  }
  if (s == "false" || s == "False" || s == "0") {
    return false;
  }
  return fallback;
}

hardware_interface::CallbackReturn MitCanHardwareInterface::on_init(
  const hardware_interface::HardwareInfo & info)
{
  if (hardware_interface::SystemInterface::on_init(info) !=
      hardware_interface::CallbackReturn::SUCCESS)
  {
    return hardware_interface::CallbackReturn::ERROR;
  }

  // 解析 <hardware> 参数
  auto get_hw_param = [&](const std::string & key) -> std::string {
    auto it = info_.hardware_parameters.find(key);
    return (it != info_.hardware_parameters.end()) ? it->second : "";
  };

  if (const auto v = get_hw_param("can_interface"); !v.empty()) {
    can_interface_ = v;
  }
  use_mock_ = parse_bool(get_hw_param("use_mock"), true);
  const double wd_ms = parse_double(get_hw_param("watchdog_timeout_ms"), 20.0);
  watchdog_timeout_ns_ = static_cast<int64_t>(std::max(5.0, wd_ms) * 1'000'000.0);

  limits_.p_max = parse_double(get_hw_param("p_max"), limits_.p_max);
  limits_.v_max = parse_double(get_hw_param("v_max"), limits_.v_max);
  limits_.t_max = parse_double(get_hw_param("t_max"), limits_.t_max);
  limits_.kp_max = parse_double(get_hw_param("kp_max"), limits_.kp_max);
  limits_.kd_max = parse_double(get_hw_param("kd_max"), limits_.kd_max);

  const size_t n = info_.joints.size();
  if (n == 0) {
    RCLCPP_FATAL(kLogger, "No joints defined in <ros2_control> URDF block.");
    return hardware_interface::CallbackReturn::ERROR;
  }

  joints_.resize(n);
  hw_state_pos_.assign(n, 0.0);
  hw_state_vel_.assign(n, 0.0);
  hw_state_eff_.assign(n, 0.0);
  hw_cmd_pos_.assign(n, 0.0);
  hw_cmd_vel_.assign(n, 0.0);
  hw_cmd_eff_.assign(n, 0.0);
  last_rx_ns_.assign(n, 0);
  rx_ever_received_.assign(n, false);
  fault_latched_.assign(n, false);
  mock_prev_pos_.assign(n, 0.0);

  for (size_t i = 0; i < n; ++i) {
    const auto & jinfo = info_.joints[i];
    auto get_j_param = [&](const std::string & key) -> std::string {
      auto it = jinfo.parameters.find(key);
      return (it != jinfo.parameters.end()) ? it->second : "";
    };

    JointConfig cfg;
    cfg.name = jinfo.name;
    cfg.motor_can_id = parse_u32(get_j_param("motor_can_id"), static_cast<uint32_t>(i + 1));
    cfg.feedback_can_id = parse_u32(get_j_param("feedback_can_id"), 0x10U + cfg.motor_can_id);
    cfg.gear_ratio = parse_double(get_j_param("gear_ratio"), 1.0);
    if (std::fabs(cfg.gear_ratio) < 1e-6) {
      RCLCPP_FATAL(kLogger, "Joint '%s' has invalid gear_ratio=%.6f", cfg.name.c_str(), cfg.gear_ratio);
      return hardware_interface::CallbackReturn::ERROR;
    }
    cfg.zero_offset_rad = parse_double(get_j_param("zero_offset_rad"), 0.0);
    cfg.default_kp = parse_double(get_j_param("default_kp"), 20.0);
    cfg.default_kd = parse_double(get_j_param("default_kd"), 1.0);
    cfg.pos_min = -limits_.p_max;
    cfg.pos_max = limits_.p_max;

    // 校验 command_interfaces 与 state_interfaces
    for (const auto & ci : jinfo.command_interfaces) {
      if (ci.name == hardware_interface::HW_IF_POSITION) {
        cfg.pos_min = parse_double(ci.min, cfg.pos_min);
        cfg.pos_max = parse_double(ci.max, cfg.pos_max);
      } else if (ci.name != hardware_interface::HW_IF_VELOCITY &&
                 ci.name != hardware_interface::HW_IF_EFFORT)
      {
        RCLCPP_FATAL(kLogger, "Unsupported command interface '%s' on joint '%s'",
                     ci.name.c_str(), cfg.name.c_str());
        return hardware_interface::CallbackReturn::ERROR;
      }
    }
    for (const auto & si : jinfo.state_interfaces) {
      if (si.name != hardware_interface::HW_IF_POSITION &&
          si.name != hardware_interface::HW_IF_VELOCITY &&
          si.name != hardware_interface::HW_IF_EFFORT)
      {
        RCLCPP_FATAL(kLogger, "Unsupported state interface '%s' on joint '%s'",
                     si.name.c_str(), cfg.name.c_str());
        return hardware_interface::CallbackReturn::ERROR;
      }
    }

    joints_[i] = cfg;
    RCLCPP_INFO(kLogger, "Configured joint[%zu]=%s tx=0x%X rx=0x%X ratio=%.2f limits=[%.2f, %.2f]",
                i, cfg.name.c_str(), cfg.motor_can_id, cfg.feedback_can_id,
                cfg.gear_ratio, cfg.pos_min, cfg.pos_max);
  }

  RCLCPP_INFO(kLogger, "on_init OK | mode=%s | iface=%s | watchdog=%.1f ms",
              use_mock_ ? "MOCK" : "SOCKETCAN", can_interface_.c_str(), wd_ms);
  return hardware_interface::CallbackReturn::SUCCESS;
}

bool MitCanHardwareInterface::open_can_socket()
{
  close_can_socket();
  can_fd_ = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (can_fd_ < 0) {
    RCLCPP_ERROR(kLogger, "socket(PF_CAN) failed: %s", std::strerror(errno));
    return false;
  }

  struct ifreq ifr {};
  std::strncpy(ifr.ifr_name, can_interface_.c_str(), IFNAMSIZ - 1);
  if (::ioctl(can_fd_, SIOCGIFINDEX, &ifr) < 0) {
    RCLCPP_ERROR(kLogger, "ioctl(SIOCGIFINDEX, %s) failed: %s",
                 can_interface_.c_str(), std::strerror(errno));
    close_can_socket();
    return false;
  }

  struct sockaddr_can addr {};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(can_fd_, reinterpret_cast<struct sockaddr *>(&addr), sizeof(addr)) < 0) {
    RCLCPP_ERROR(kLogger, "bind(%s) failed: %s", can_interface_.c_str(), std::strerror(errno));
    close_can_socket();
    return false;
  }

  // 非阻塞模式：绝不允许 read() 在实时周期中卡死 controller_manager!
  const int flags = ::fcntl(can_fd_, F_GETFL, 0);
  if (flags < 0 || ::fcntl(can_fd_, F_SETFL, flags | O_NONBLOCK) < 0) {
    RCLCPP_ERROR(kLogger, "fcntl(O_NONBLOCK) failed: %s", std::strerror(errno));
    close_can_socket();
    return false;
  }

  // 内核级 CAN ID 白名单滤波，减少无关总线帧拷贝开销
  std::vector<struct can_filter> filters;
  filters.reserve(joints_.size());
  for (const auto & j : joints_) {
    struct can_filter f {};
    f.can_id = j.feedback_can_id;
    f.can_mask = CAN_SFF_MASK;
    filters.push_back(f);
  }
  if (!filters.empty()) {
    (void)::setsockopt(can_fd_, SOL_CAN_RAW, CAN_RAW_FILTER,
                       filters.data(), static_cast<socklen_t>(filters.size() * sizeof(struct can_filter)));
  }

  return true;
}

void MitCanHardwareInterface::close_can_socket()
{
  if (can_fd_ >= 0) {
    ::close(can_fd_);
    can_fd_ = -1;
  }
}

bool MitCanHardwareInterface::send_special_cmd(uint32_t can_id, uint8_t last_byte)
{
  if (can_fd_ < 0) {
    return false;
  }
  struct can_frame frame {};
  frame.can_id = can_id & CAN_SFF_MASK;
  frame.can_dlc = 8;
  std::memset(frame.data, 0xFF, 7);
  frame.data[7] = last_byte;
  return ::write(can_fd_, &frame, sizeof(frame)) == static_cast<ssize_t>(sizeof(frame));
}

bool MitCanHardwareInterface::send_mit_frame(
  size_t idx, double p_des, double v_des, double kp, double kd, double t_ff)
{
  if (can_fd_ < 0) {
    return false;
  }
  const auto & j = joints_[idx];
  const double p_motor = (std::clamp(p_des, j.pos_min, j.pos_max) + j.zero_offset_rad) * j.gear_ratio;
  const double v_motor = v_des * j.gear_ratio;
  const double t_motor = std::clamp(t_ff / j.gear_ratio, -limits_.t_max, limits_.t_max);

  const uint16_t p_int = float_to_uint(p_motor, -limits_.p_max, limits_.p_max, 16);
  const uint16_t v_int = float_to_uint(v_motor, -limits_.v_max, limits_.v_max, 12);
  const uint16_t kp_int = float_to_uint(kp, 0.0, limits_.kp_max, 12);
  const uint16_t kd_int = float_to_uint(kd, 0.0, limits_.kd_max, 12);
  const uint16_t t_int = float_to_uint(t_motor, -limits_.t_max, limits_.t_max, 12);

  struct can_frame frame {};
  frame.can_id = j.motor_can_id & CAN_SFF_MASK;
  frame.can_dlc = 8;
  frame.data[0] = static_cast<uint8_t>((p_int >> 8) & 0xFF);
  frame.data[1] = static_cast<uint8_t>(p_int & 0xFF);
  frame.data[2] = static_cast<uint8_t>((v_int >> 4) & 0xFF);
  frame.data[3] = static_cast<uint8_t>(((v_int & 0x0F) << 4) | ((kp_int >> 8) & 0x0F));
  frame.data[4] = static_cast<uint8_t>(kp_int & 0xFF);
  frame.data[5] = static_cast<uint8_t>((kd_int >> 4) & 0xFF);
  frame.data[6] = static_cast<uint8_t>(((kd_int & 0x0F) << 4) | ((t_int >> 8) & 0x0F));
  frame.data[7] = static_cast<uint8_t>(t_int & 0xFF);

  const ssize_t nbytes = ::write(can_fd_, &frame, sizeof(frame));
  return nbytes == static_cast<ssize_t>(sizeof(frame));
}

void MitCanHardwareInterface::drain_can_rx(int64_t now_ns)
{
  if (can_fd_ < 0) {
    return;
  }
  struct can_frame frame {};
  while (true) {
    const ssize_t nbytes = ::read(can_fd_, &frame, sizeof(frame));
    if (nbytes < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }
      break;
    }
    if (nbytes != static_cast<ssize_t>(sizeof(frame)) || frame.can_dlc < 6) {
      continue;
    }
    const uint32_t rx_id = frame.can_id & CAN_SFF_MASK;
    for (size_t i = 0; i < joints_.size(); ++i) {
      if (rx_id == joints_[i].feedback_can_id) {
        const uint16_t p_int = static_cast<uint16_t>((frame.data[1] << 8) | frame.data[2]);
        const uint16_t v_int = static_cast<uint16_t>((frame.data[3] << 4) | (frame.data[4] >> 4));
        const uint16_t t_int = static_cast<uint16_t>(((frame.data[4] & 0x0F) << 8) | frame.data[5]);

        const double p_m = uint_to_float(p_int, -limits_.p_max, limits_.p_max, 16);
        const double v_m = uint_to_float(v_int, -limits_.v_max, limits_.v_max, 12);
        const double t_m = uint_to_float(t_int, -limits_.t_max, limits_.t_max, 12);

        hw_state_pos_[i] = (p_m / joints_[i].gear_ratio) - joints_[i].zero_offset_rad;
        hw_state_vel_[i] = v_m / joints_[i].gear_ratio;
        hw_state_eff_[i] = t_m * joints_[i].gear_ratio;
        last_rx_ns_[i] = now_ns;
        rx_ever_received_[i] = true;
        break;
      }
    }
  }
}

hardware_interface::CallbackReturn MitCanHardwareInterface::on_configure(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  if (!use_mock_) {
    if (!open_can_socket()) {
      return hardware_interface::CallbackReturn::ERROR;
    }
  }
  RCLCPP_INFO(kLogger, "on_configure OK (%s)", use_mock_ ? "mock loop" : can_interface_.c_str());
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn MitCanHardwareInterface::on_cleanup(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  close_can_socket();
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn MitCanHardwareInterface::on_activate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  const int64_t now_ns = rclcpp::Clock(RCL_STEADY_TIME).now().nanoseconds();
  std::fill(fault_latched_.begin(), fault_latched_.end(), false);

  if (!use_mock_) {
    // 1. 发送 MIT 使能帧: FF FF FF FF FF FF FF FC
    for (const auto & j : joints_) {
      (void)send_special_cmd(j.motor_can_id, 0xFC);
    }
    // 2. 尝试读取初始反馈帧
    drain_can_rx(now_ns);
  }

  // 3. 无扰切换 (Bumpless Transfer): 令 command = 当前 state，杜绝上电飞车!
  for (size_t i = 0; i < joints_.size(); ++i) {
    hw_cmd_pos_[i] = hw_state_pos_[i];
    hw_cmd_vel_[i] = 0.0;
    hw_cmd_eff_[i] = 0.0;
    mock_prev_pos_[i] = hw_state_pos_[i];
    last_rx_ns_[i] = now_ns;
    rx_ever_received_[i] = use_mock_ ? true : rx_ever_received_[i];
  }

  hardware_active_ = true;
  RCLCPP_INFO(kLogger, "on_activate OK: bumpless commands synced to current joint states.");
  return hardware_interface::CallbackReturn::SUCCESS;
}

hardware_interface::CallbackReturn MitCanHardwareInterface::on_deactivate(
  const rclcpp_lifecycle::State & /*previous_state*/)
{
  hardware_active_ = false;
  if (!use_mock_ && can_fd_ >= 0) {
    // 先发零力矩纯阻尼帧平稳停机，再发失能帧 FF..FD
    for (size_t i = 0; i < joints_.size(); ++i) {
      (void)send_mit_frame(i, 0.0, 0.0, 0.0, 1.0, 0.0);
      (void)send_special_cmd(joints_[i].motor_can_id, 0xFD);
    }
  }
  RCLCPP_INFO(kLogger, "on_deactivate OK: actuators safely disabled.");
  return hardware_interface::CallbackReturn::SUCCESS;
}

std::vector<hardware_interface::StateInterface>
MitCanHardwareInterface::export_state_interfaces()
{
  std::vector<hardware_interface::StateInterface> state_interfaces;
  state_interfaces.reserve(joints_.size() * 3);
  for (size_t i = 0; i < joints_.size(); ++i) {
    state_interfaces.emplace_back(
      joints_[i].name, hardware_interface::HW_IF_POSITION, &hw_state_pos_[i]);
    state_interfaces.emplace_back(
      joints_[i].name, hardware_interface::HW_IF_VELOCITY, &hw_state_vel_[i]);
    state_interfaces.emplace_back(
      joints_[i].name, hardware_interface::HW_IF_EFFORT, &hw_state_eff_[i]);
  }
  return state_interfaces;
}

std::vector<hardware_interface::CommandInterface>
MitCanHardwareInterface::export_command_interfaces()
{
  std::vector<hardware_interface::CommandInterface> cmd_interfaces;
  cmd_interfaces.reserve(joints_.size() * 3);
  for (size_t i = 0; i < joints_.size(); ++i) {
    cmd_interfaces.emplace_back(
      joints_[i].name, hardware_interface::HW_IF_POSITION, &hw_cmd_pos_[i]);
    cmd_interfaces.emplace_back(
      joints_[i].name, hardware_interface::HW_IF_VELOCITY, &hw_cmd_vel_[i]);
    cmd_interfaces.emplace_back(
      joints_[i].name, hardware_interface::HW_IF_EFFORT, &hw_cmd_eff_[i]);
  }
  return cmd_interfaces;
}

hardware_interface::return_type MitCanHardwareInterface::read(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & period)
{
  const double dt = std::max(1e-5, period.seconds());

  if (use_mock_) {
    // 一阶低通惯性 Mock 模型（时间常数 tau = 0.05 s），无硬件也可直观观测轨迹平滑跟踪
    const double alpha = std::clamp(dt / (0.05 + dt), 0.0, 1.0);
    for (size_t i = 0; i < joints_.size(); ++i) {
      const double target = std::clamp(hw_cmd_pos_[i], joints_[i].pos_min, joints_[i].pos_max);
      const double next_pos = hw_state_pos_[i] + alpha * (target - hw_state_pos_[i]);
      hw_state_vel_[i] = (next_pos - mock_prev_pos_[i]) / dt;
      hw_state_eff_[i] = joints_[i].default_kp * (target - next_pos) -
                         joints_[i].default_kd * hw_state_vel_[i] + hw_cmd_eff_[i];
      hw_state_eff_[i] = std::clamp(hw_state_eff_[i], -limits_.t_max, limits_.t_max);
      mock_prev_pos_[i] = next_pos;
      hw_state_pos_[i] = next_pos;
    }
    return hardware_interface::return_type::OK;
  }

  const int64_t now_ns = rclcpp::Clock(RCL_STEADY_TIME).now().nanoseconds();
  drain_can_rx(now_ns);

  // 通信看门狗检查：仅在已收到过至少一帧后触发超时锁存
  if (hardware_active_) {
    for (size_t i = 0; i < joints_.size(); ++i) {
      if (rx_ever_received_[i] && (now_ns - last_rx_ns_[i] > watchdog_timeout_ns_)) {
        fault_latched_[i] = true;
      }
    }
  }
  return hardware_interface::return_type::OK;
}

hardware_interface::return_type MitCanHardwareInterface::write(
  const rclcpp::Time & /*time*/, const rclcpp::Duration & /*period*/)
{
  if (use_mock_) {
    return hardware_interface::return_type::OK;
  }

  for (size_t i = 0; i < joints_.size(); ++i) {
    if (fault_latched_[i]) {
      // 故障降级：立即转为纯阻尼模式 (Kp=0, Kd=1.5, tau_ff=0)，防止失控甩臂!
      (void)send_mit_frame(i, hw_state_pos_[i], 0.0, 0.0, 1.5, 0.0);
      continue;
    }
    (void)send_mit_frame(
      i,
      hw_cmd_pos_[i],
      hw_cmd_vel_[i],
      joints_[i].default_kp,
      joints_[i].default_kd,
      hw_cmd_eff_[i]);
  }
  return hardware_interface::return_type::OK;
}

}  // namespace mit_can_hardware

PLUGINLIB_EXPORT_CLASS(
  mit_can_hardware::MitCanHardwareInterface,
  hardware_interface::SystemInterface)
```

### 03.4.8 `launch/bringup.launch.py`

```python
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import Command, FindExecutable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    use_mock = LaunchConfiguration("use_mock")
    can_interface = LaunchConfiguration("can_interface")

    robot_description_content = Command([
        PathJoinSubstitution([FindExecutable(name="xacro")]),
        " ",
        PathJoinSubstitution([FindPackageShare("mit_can_hardware"), "urdf", "mit_arm_2dof.urdf.xacro"]),
        " use_mock_hardware:=", use_mock,
        " can_interface:=", can_interface,
    ])
    robot_description = {"robot_description": robot_description_content}

    controllers_yaml = PathJoinSubstitution([
        FindPackageShare("mit_can_hardware"), "config", "ros2_controllers.yaml"
    ])

    return LaunchDescription([
        DeclareLaunchArgument("use_mock", default_value="true"),
        DeclareLaunchArgument("can_interface", default_value="vcan0"),

        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[robot_description, controllers_yaml],
            output="screen",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[robot_description],
            output="screen",
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=["joint_state_broadcaster", "--controller-manager", "/controller_manager"],
        ),
        Node(
            package="controller_manager",
            executable="spawner",
            arguments=["arm_trajectory_controller", "--controller-manager", "/controller_manager"],
        ),
    ])
```

### 03.4.9 编译、启动与验证（Ubuntu 24.04.5 LTS + ROS 2 Jazzy）

```bash
source /opt/ros/jazzy/setup.bash
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws
# 将上述文件放入 src/mit_can_hardware/ 后编译
colcon build --packages-select mit_can_hardware --symlink-install
source install/setup.bash

# 方式 1：零硬件内置 Mock 回环一键启动
ros2 launch mit_can_hardware bringup.launch.py use_mock:=true

# 方式 2（另开终端）：建立 vcan0 虚拟总线验证真实 SocketCAN 收发（结合 candump 抓包!）
sudo modprobe vcan && sudo ip link add dev vcan0 type vcan && sudo ip link set up vcan0
candump vcan0 &
ros2 launch mit_can_hardware bringup.launch.py use_mock:=false can_interface:=vcan0
```

在第三个终端检查硬件接口点表与控制器状态，并下发一条测试轨迹：

```bash
source /opt/ros/jazzy/setup.bash
ros2 control list_hardware_interfaces
ros2 control list_controllers

# 下发一条 2 秒内运动到 (0.8 rad, -0.5 rad) 的平滑轨迹
ros2 action send_goal /arm_trajectory_controller/follow_joint_trajectory \
  control_msgs/action/FollowJointTrajectory \
  "{trajectory: {joint_names: ['joint1', 'joint2'], points: [{positions: [0.8, -0.5], time_from_start: {sec: 2, nanosec: 0}}]}}"
```

预期输出片段：

```text
command interfaces
	joint1/effort [available] [unclaimed]
	joint1/position [available] [claimed]
	joint1/velocity [available] [unclaimed]
	joint2/effort [available] [unclaimed]
	joint2/position [available] [claimed]
	joint2/velocity [available] [unclaimed]
state interfaces
	joint1/effort
	joint1/position
	joint1/velocity
	joint2/effort
	joint2/position
	joint2/velocity

joint_state_broadcaster    joint_state_broadcaster/JointStateBroadcaster      active
arm_trajectory_controller  joint_trajectory_controller/JointTrajectoryController  active
```

在 `use_mock:=false` 模式下，`candump vcan0` 将持续以 500 Hz 刷出标准 8 字节 MIT 控制帧（ID `0x001` 与 `0x002`）。

---

## 03.5 高频工程踩坑与面试追问清单

| 常见故障 / 面试追问 | 根因定位 | 工业级标准答案 / 修复动作 |
| :--- | :--- | :--- |
| **`Could not load library ... pluginlib`** | `mit_can_hardware.xml` 的 `name` 与 URDF `<plugin>` 不一致，或忘记 `pluginlib_export_plugin_description_file` | 核对 `ros2 pkg xml` 与 `install/share/mit_can_hardware/mit_can_hardware.xml`，确认 `PLUGINLIB_EXPORT_CLASS` 基类为 `hardware_interface::SystemInterface` |
| **控制器激活报错 `could not claim interface`** | 另一个活跃控制器（如 `forward_effort_controller`）或重复定义已占用同一关节的 `CommandInterface` | 用 `ros2 control list_hardware_interfaces` 查看 `[claimed]` 状态，先用 `ros2 control switch_controllers --deactivate ... --activate ...` 原子切换 |
| **面试问：`ros2_control` 的 `read/update/write` 怎么保证实时性？** | 若只回答“ROS 2 很快”直接挂 | 答出三要点：① **同进程指针绑定**（零 DDS 序列化）；② `controller_manager` 内部线程配置 `SCHED_FIFO` + `PREEMPT_RT` + 预分配内存；③ 非实时 Topic 交互全部走 `realtime_tools::RealtimeBuffer` / `RealtimePublisher` 无锁交接 |
| **面试问：实时环里 CAN 断线怎么办？** | 阻塞 `read()` 会拖死整台机器人所有关节 | Socket 必设 `O_NONBLOCK`；独立维护每轴 `last_rx_ns_`，超过看门狗阈值（如 `20 ms`）立即锁存故障并降级输出 `Kp=0, Kd=1.5, t_ff=0` 纯阻尼保护帧 |
| **面试问：为什么 `on_activate` 必须做无扰切换？** | 防止命令缓冲区残留 `0.0` 或上一模式旧值导致使能瞬间暴冲 | `on_activate()` 读取当前编码器实测值后，立刻执行 `hw_cmd_pos_ = hw_state_pos_` 并清零 `hw_cmd_vel_` / `hw_cmd_eff_` |

## 03.6 本章工程验收清单

- [ ] 能画出 `ControllerManager` → `ResourceManager` → `SystemInterface` 的数据流，并解释为何 `StateInterface`/`CommandInterface` 是零拷贝内存指针映射。
- [ ] 分清 `SystemInterface`、`ActuatorInterface`、`SensorInterface` 的边界，能说清 `on_init` / `on_configure` / `on_activate` / `on_deactivate` 各自的职责与禁忌。
- [ ] 已在 Ubuntu 24.04.5 LTS + ROS 2 Jazzy 上用 `colcon build` 编译通过 `mit_can_hardware`，并通过 `ros2 control list_hardware_interfaces` 看到 6 个 state 与 6 个 command 接口。
- [ ] 已验证 `use_mock:=true` 下 `FollowJointTrajectory` 动作平滑收敛，且在 `vcan0` 下能通过 `candump` 捕获 500 Hz 标准 MIT 8 字节帧。
