---
title: 第 15 章：机器人安全状态机、故障注入与实机交付
description: 揭示实验室 Demo 与具身机器人量产团队（宇树/智元/大疆/工业臂与 AGV）的真正分水岭：6 状态确定性安全状态机（Safety FSM）与 ESTOP 锁存人工复归；纵深防御控制护栏（NaN 净化/软限位/Slew-Rate 速率限制/无传感碰撞残差检测）；多源分层看门狗与 Active Damping 主动阻尼卸力；ROS 2 Jazzy MCAP 与零分配环形黑匣子故障录波；实机首次上电 6 步保命清单；以及完整可编译 C++17 安全状态机与故障注入自动化测试套件。
---

# 第 15 章：机器人安全状态机、故障注入与实机交付

> **本章工程定位**：在宇树（Unitree）、智元（Agibot）、大疆、协作机械臂与工业 AMR 公司的工程面试及试用期考核中，区分“玩具级实验室 Demo 选手”与“能扛实机交付的核心工程师”的终极标尺，往往**不是**你的 VLA 抓取成功率高出 2%，而是——**当神经网络吐出 `NaN`、USB 相机突然掉线、CAN 总线松动丢包、或者机械臂末端撞到人手时，你的底层 C++ 系统能否在 2 毫秒内优雅卸力停机，保住价值数万元的减速器和现场工程师的安全！**
>
> **致电力通信与自动化背景的你**：这一章是你**存量工程基因彻底爆发的主场**。电力系统继电保护的核心信条是“**宁可可靠动作跳闸（Fail-Safe），绝不拒动或误合闸**”；而工业机器人运行在 500–1000 Hz 的底层安全状态机，本质上就是一套**硬实时机电微机保护与故障录波装置**！
>
> **前置衔接**：[端侧 AI 第 24 章：ASan/TSan 与 systemd 工业交付](/edge-ai/tutorials/24-cmake-cross-compile-delivery) · [第 10 章：MuJoCo 仿真与 Sim-to-Real 鸿沟](/embodied/tutorials/10-mujoco-cpu-physics-simulation) · [第 13 章：具身双系统与 Action Chunking](/embodied/tutorials/13-vla-dual-system-architecture) · [第 14 章：端侧 VLA 推理优化](/embodied/tutorials/14-edge-vla-inference-optimization)

---

## 15.1 确定性安全有限状态机（Deterministic Safety FSM）

任何接入真实伺服电机的 C++ 控制程序，都严禁把业务指令直接透传给 `SocketCAN` / EtherCAT 驱动，而必须由一台**单线程、零动态分配、状态转移严格受守卫条件约束的确定性安全状态机**统管全局生命周期：

```text
                       ┌───────────────────┐
                       │       INIT        │◀──────────────────────────────────────────┐
                       │ (上电自检/全零输出) │                                           │
                       └─────────┬─────────┘                                           │
                                 │ [守卫 G1: CAN 全部节点在线 && 硬件故障字 == 0]         │
                                 ▼                                                     │
                       ┌───────────────────┐                                           │
                       │    CALIBRATING    │                                           │
                       │ (编码器零点/限位验) │                                           │
                       └─────────┬─────────┘                                           │
                                 │ [守卫 G2: 校准完成 && 全轴在软限位内 && 无扰对齐 q_cmd=q]│
                                 ▼                                                     │
             ┌────────▶┌───────────────────┐                                           │
             │         │       READY       │                                           │
             │         │ (低刚度保持/待使能) │                                           │
             │         └─────────┬─────────┘                                           │
             │                   │ [守卫 G3: 人工使能 && 全看门狗正常 && 零指令校验通过]   │
             │                   ▼                                                     │
[守卫 G5:     │         ┌───────────────────┐                                           │
 链路恢复 &&  │         │      ACTIVE       │                                           │
 速度归零 &&  │         │ (VLA/轨迹闭环执行) │                                           │
 人工确认恢复] │         └─────────┬─────────┘                                           │
             │                   │ [软故障: VLA>150ms / 相机>100ms / 指令NaN / 暂停]     │
             │                   ▼                                                     │
             │         ┌───────────────────┐                                           │
             └─────────┤   DAMPING_SAFE    │                                           │
                       │(Kp=0, Kd=safe 软着陆)                                          │
                       └─────────┬─────────┘                                           │
                                 │                                                     │
         [任意状态遭遇硬故障: 硬件急停 / CAN>10ms / 传感器NaN / 持续碰撞 / 过流过温]       │
                                 ▼                                                     │
                       ┌───────────────────┐                                           │
                       │   ESTOP_LATCHED   ├───────────────────────────────────────────┘
                       │ (急停锁存/禁止自动恢复)  [守卫 G6: 硬急停释放 && 故障清零 &&
                       └───────────────────┘      人工显式复位 && 零指令校验通过！]
```

### 15.1.1 严守三大工业级状态机铁律

1. **无扰切换（Bumpless Transfer）**：
   从 `CALIBRATING → READY` 或 `DAMPING_SAFE → READY` 时，必须把控制器内部记忆的期望位置强制刷新为当前实测关节角 `last_q_cmd = q_meas`、前馈力矩清零 `last_tau_cmd = 0`。如果残留着 10 分钟前的旧目标角，使能瞬间就会像弹簧弹射一样猛甩！
2. **故障分级降级（Graded Degradation）**：
   - **上层感知/推理软故障**（VLA 卡顿、相机瞬断、上层吐出非法数值）：此时底层电机与总线完全健康，切入 **`DAMPING_SAFE`** 温柔阻尼减速，现场恢复后可按流程安全回到 `READY`；
   - **底层通信/物理硬故障**（CAN 掉线、硬件驱动报警、碰撞过载、急停拍下）：直接一票否决锁死在 **`ESTOP_LATCHED`**！
3. **为什么 `ESTOP_LATCHED` 必须“锁存（Latched）”且严禁自动恢复？**
   类比电力系统的**“事故闭锁与人工复归”**：假设一根 CAN 线接触不良闪断了 30 ms 后瞬间接通，或者操作员刚拍下急停正在伸手去整理机械臂上的线束——如果软件检测到通信恢复就自动切回 `ACTIVE`，此时上层 VLA 队列里还挂着旧动作指令，机械臂会瞬间以满额定力矩砸向操作员！
   因此退出 `ESTOP_LATCHED` 必须同时过四道硬锁：
   - 实体急停按钮已物理旋起释放，驱动器无硬件故障码；
   - CAN 总线心跳恢复正常；
   - 收到**人工显式下发的 `CLEAR_FAULT` 复位指令**；
   - **零指令校验（Zero-Command Verification）**：校验当前上层命令与实测位置偏差极小、期望速度与前馈力矩接近零，且复位后**仅允许回到 `INIT` 重新走自检流程，绝不允许一步跳回 `ACTIVE`**！

---

## 15.2 纵深防御控制护栏（Defense-in-Depth Control Guards）

在 `ACTIVE` 状态下，上层 VLA 神经网络本质上是一个**不可信的统计黑盒**——哪怕在测试集上 99.9% 正常，一旦面对逆光眩光或视野外遮挡，仍然可能输出 `NaN`、`Inf` 或单帧跳变 `1.5 rad` 的离谱动作。因此伺服层必须在发送总线帧前串联 **5 道确定性物理护栏**：

| 层级 | 防护模块 | 数学规则与工程参数示例 | 拦截的致命故障 |
| :---: | :--- | :--- | :--- |
| **L1** | **非有限值净化（Sanity Gate）** | 对所有 `q_des, qd_des, t_ff` 及传感器 `q_meas, qd_meas, tau_meas` 执行 `std::isfinite()` 检查 | 拦截推理溢出 `NaN`/`Inf`，防止污染后续滤波与限幅（注意：`std::clamp(NaN, a, b)` 行为不安全，必须先判 `isfinite`！） |
| **L2** | **关节位置软限位（Soft Joint Limits）** | $q_{\text{des}} \leftarrow \text{clamp}(q_{\text{des}},\; q_{\min} + \delta_{\text{margin}},\; q_{\max} - \delta_{\text{margin}})$，常见留出 $\delta_{\text{margin}} = 3^\circ\text{–}6^\circ$ 缓冲墙 | 防止机械臂以高速猛撞金属硬限位挡块，保护谐波减速器与外壳 |
| **L3** | **速度与力矩硬限幅（Vel / Torque Clamps）** | $|\dot{q}_{\text{des}}| \le \dot{q}_{\max}$， $|\tau_{\text{cmd}}| \le \tau_{\max}$ | 限制单轴最大动能与接触挤压伤害上限 |
| **L4** | **双速率限制器（Slew-Rate Limiter）** | 限制相邻 500 Hz 节拍最大增量：$\lvert\Delta q_{\text{cmd}}\rvert \le \dot{q}_{\text{slew}} \Delta t$，$\lvert\Delta \tau_{\text{cmd}}\rvert \le \dot{\tau}_{\text{slew}} \Delta t$ | **彻底消灭模式切换、策略重置或网络跳变瞬间的阶跃机械冲击与减速器打齿！** |
| **L5** | **无外力传感碰撞残差检测** | 位置跟踪残差 $\lvert q_{\text{cmd}} - q_{\text{meas}}\rvert > e_{\text{coll}}$ **且** 电机实测力矩残差 $\lvert \tau_{\text{meas}} - \tau_{\text{expected}}\rvert > \tau_{\text{coll}}$，连续保持 $N_{\text{deb}} = 5$ 拍（10 ms 去抖） | 识别撞桌、卡阻、夹手等物理异常；用“双判据 + 去抖”过滤纯高速启停的正常惯性电流尖峰，大幅降低误报 |

---

## 15.3 多源分层看门狗与 Active Damping（主动阻尼卸力）

### 15.3.1 三源看门狗超时分级策略

一套具身智能系统跨越了三大异步硬件链路，必须为每条链路设立独立的**单调时钟看门狗（绝不可使用会被 NTP 跳变改写的 `system_clock`，一律用 `CLOCK_MONOTONIC` / `steady_clock`！）**：

| 看门狗源 | 超时阈值（典型工业值） | 故障判定含义 | 触发动作 |
| :--- | :---: | :--- | :--- |
| **VLA 推理看门狗** | **`> 150 ms`**（基于 `obs_timestamp_ns`） | NPU/GPU 热节流降频、Python 推理进程 OOM 崩溃或动作块耗尽 | 平滑切入 **`DAMPING_SAFE`** |
| **视觉相机帧率看门狗** | **`> 100 ms`** | USB 3.0 掉线、GMSL 线缆抖动松脱或曝光卡死（此时机器人已“失明”） | 平滑切入 **`DAMPING_SAFE`** |
| **CAN / EtherCAT 总线 RX 看门狗** | **`> 10 ms`**（约丢失 5 帧 500 Hz 心跳） | 总线断线、驱动器掉电或 Bus-Off（底层物理闭环已失控！） | 立即锁存 **`ESTOP_LATCHED`**（同时驱动器内置硬件看门狗也会同步卸力） |

### 15.3.2 核心工程哲学：为什么切 `Active Damping` 而不是直接设力矩为 0？

新手写急停/超时保护最容易犯两个极端错误：
- **错误 A（直接输出 `tau = 0` / 彻底断电）**：对于自重 15 kg 的 6-DOF 协作臂或双足人形机器人，突然把电机力矩归零等于**让整条沉重机械臂在重力下自由落体**，砸碎昂贵的末端夹爪、腕部相机甚至桌面工装！
- **错误 B（继续保持高刚度 `Kp = 150` 锁死在当前位置）**：如果超时恰逢机械臂已经撞到工位护栏或夹到人手，高刚度位置环会拼命加大电流硬顶，直接烧毁电机驱动板或造成严重人员挤压伤！

**工业黄金解——Active Damping（主动纯阻尼模式）**：
在 MIT 伺服控制帧中，直接下发：

$$K_p = 0, \qquad K_d = K_{d,\text{safe}}, \qquad q_{\text{des}} = 0, \qquad \dot{q}_{\text{des}} = 0, \qquad \tau_{\text{ff}} = 0$$

对应的物理输出力矩为纯粹的负反馈粘滞阻尼：

$$\tau_{\text{safe}} = -K_{d,\text{safe}} \, \dot{q}_{\text{meas}}$$

它的物理手感极其美妙——**就像把整条机械臂浸进了高粘度液压阻尼油里**：
1. 任何高速甩动都会瞬间被反向阻尼力矩温和刹停，绝不会反冲弹射；
2. 即使在重力下也会极慢、极柔和地“软着陆”停下（如果关节配有常闭电磁抱闸 Brake，监测到 $|\dot{q}_{\text{meas}}| < 0.05\text{ rad/s}$ 后再安全闭合机械抱闸锁死）；
3. 现场人员用手也能轻松平稳地把机械臂推开脱困！

---

## 15.4 高频黑匣子飞行记录仪（Flight Recorder：MCAP + 零分配环形录波）

实机调试最让人崩溃的一句话是：“刚才机械臂猛抖了一下触发急停，但我没开终端日志，现在复现不出来了！”

工业级机器人系统必须采用**双轨黑匣子录波体系**：

### 1. 标准 ROS 2 Jazzy 全链路录制：`rosbag2` + `MCAP`

在 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy** 中，高性能二进制容器 **`MCAP`** 已成为 `rosbag2` 官方默认存储格式（单文件自带索引、流式写入崩溃不损坏、支持 Foxglove Studio 直接拖入回放关节曲线与 3D 模型）：

```bash
# Ubuntu 24.04.5 LTS + ROS 2 Jazzy 环境加载与 MCAP 录包命令
source /opt/ros/jazzy/setup.bash
sudo apt install -y ros-jazzy-rosbag2-storage-mcap

# 仅录制高频控制与状态核心 Topic（配合 --max-bag-size 防止写爆板载 eMMC！）
ros2 bag record -s mcap --max-bag-size 536870912 \
    /joint_states /vla/action_chunk /safety/fsm_status /can/motor_telemetry
```

### 2. 硬实时伺服内嵌：零分配内存环形黑匣子（类比电力 COMTRADE 故障录波器）

`rosbag2` 属于用户态异步通信，一旦进程崩了或 Linux 页缓存刷盘卡顿，最关键的事故前最后 50 毫秒往往还没发出就被截断了。因此，500 Hz 伺服线程内部必须内嵌一个**零 `malloc` 固定容量环形缓冲区（例如 `4096` 帧 = 最近 8.2 秒逐 2 ms 全量波形）**：
- 正常运行时，每一拍只把紧凑二进制 `TelemetryFrame`（约 64–128 字节，含单调时间戳、状态机枚举、故障掩码、期望/实测 $q, \dot{q}, \tau$ 与 CRC32 校验）原地覆盖写入环形数组，**耗时不足 200 纳秒，绝对不做任何磁盘 I/O**；
- 一旦触发 `DAMPING_SAFE` 或 `ESTOP_LATCHED`，立刻触发 **故障录波冻结（Freeze Snapshot）**，把事发前 8 秒的完整二进制波形交由低优先级后台线程异步落盘为 `.bin` 故障文件——事后一查波形，到底是 VLA 吐了尖峰、CAN 丢了第 3 号电机帧，还是碰撞触发了残差阈值，10 秒定责！

---

## 15.5 实机首次上电调试 6 步保命清单（Power-On Commissioning Checklist）

当你将来从 VMware + MuJoCo 毕业，真正站在价值十几万元的实体机械臂或四足机器人前准备第一次通电跑自己写的 C++ 代码时，请把下面这 6 步刻在工位贴纸上，**严格按序逐项签字打钩，绝不跳步！**

::: danger 实机上电 6 步铁律（少做一步都可能打齿/烧板/伤人！）
1. **第 1 步 · 程控稳压电源限流上电 + 急停按钮在手边**
   - 严禁首次调试直接挂高倍率满电锂电池！必须接实验室可调直流电源，设好额定电压并把**限流值卡死在 2–3 A**；
   - 亲自按拍一次**物理硬件急停蘑菇头**，用万用表确认它切断的是主电机功率母线，同时主控工控机逻辑电保持在线便于读取故障日志。
2. **第 2 步 · 零力矩只读总线验证（`candump` 验心跳）**
   - 下发纯只读 / 零力矩帧（`Kp = 0, Kd = 0, t_ff = 0`），运行 `candump -ta can0` 与 `ip -details -statistics link show can0`；
   - 验收标准：所有关节电机 ID 全部回包、收发频率稳锁 500/1000 Hz、`bus-error / dropped / overrun` 严格为 `0`，各轴母线电压与温度正常。
3. **第 3 步 · 坐标系极性与零点限位逐轴手掰核验**
   - 保持零力矩模式，用手逐个轻掰每一根关节轴约 $\pm 15^\circ$，核对编码器读数变化方向与 MJCF/URDF 模型右手定则 **100% 一致**；
   - **极性装反（正转读负角）是实机最大杀手**：一旦带负反馈 PD 上电，符号反了会瞬间变成正反馈全速猛甩！同时逐一验证软限位告警点触发准确。
4. **第 4 步 · 无碰撞空间低增益阻尼 → 低增益 PD 原地保持**
   - 先把机械臂摆到四周清空的安全悬空姿态；先只开纯小阻尼（`Kp = 0, Kd = 0.5 ~ 1.0`），用手轻推感受阻力丝滑无异响；
   - 再启用极低刚度原地保持（`Kp = 2 ~ 5`，软件力矩限幅锁死在额定值 **15%** 以内），确认零啸叫、零漂移。
5. **第 5 步 · 低速小包络轨迹 + 现场故障注入实测**
   - 运行极低速正弦测试（频率 `0.1 Hz`，幅值 `±10°`）；
   - **现场必须真拔线/真注入测试**：故意 `kill -STOP` 暂停 VLA 进程（验 `> 150 ms` 丝滑切 `DAMPING_SAFE`）、拔掉相机 USB（验 `> 100 ms` 切阻尼）、轻手挡住末端（验碰撞检测秒停）、模拟断 CAN（验 `ESTOP_LATCHED` 锁存且不自动弹起）！
6. **第 6 步 · 逐步放开增益与围栏内全栈 VLA 闭环**
   - 确认前 5 步零报错且黑匣子波形顺滑无毛刺后，在桌铺防护软垫/安全围栏内，逐级恢复正式控制增益与速度上限，正式切入第 13 章的双系统 VLA 闭环！
:::

---

## 15.6 实战实验：C++17 工业级 Safety FSM + 护栏 + 故障注入全自动测试套件

下面这份完全自包含、零第三方依赖的 C++17 程序 `robot_safety_fsm_lab.cpp`，完整实现了本章全部工业组件，并内置 **6 组硬核故障注入自动化 `assert` 测试**：
- Test 1：标准上电流程 `INIT → CALIBRATING → READY → ACTIVE`，以及 Slew-Rate Limiter 抑制阶跃冲击 + 关节软限位验收；
- Test 2：**VLA 推理超时（`> 150 ms`）** 故障注入 → 验证自动转入 `DAMPING_SAFE` 且输出为 Active Damping（`Kp = 0, Kd = safe_damp, t_ff = 0`）；
- Test 3：**相机断流超时（`> 100 ms`）** 故障注入 → 验证自动转入 `DAMPING_SAFE`；
- Test 4：**CAN 总线心跳丢失（`> 10 ms`）** 故障注入 → 验证强制锁存 `ESTOP_LATCHED`、心跳恢复不自动自启、非零指令复位被拒、人工清除故障 + 零指令校验通过后仅退回 `INIT`；
- Test 5：**实机撞障卡阻（跟踪误差 + 力矩残差持续 10 ms 超阈）** → 验证触发 `ESTOP_LATCHED` 且零分配环形黑匣子自动冻结事发前波形并全部通过 CRC32 校验；
- Test 6：**`NaN` 毒指令注入** → 验证 L1 净化门第一时间拦截，确保发往总线的所有浮点指令 100% 有限安全！

将以下代码保存为 `robot_safety_fsm_lab.cpp`：

```cpp
// robot_safety_fsm_lab.cpp
// Ubuntu 24.04.5 LTS 纯标准 C++17 机器人安全状态机 + 纵深护栏 + 多源看门狗 + 环形黑匣子 + 故障注入测试套件
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>

namespace {

constexpr size_t  kDof            = 6;
constexpr double  kDt             = 0.002;   // 500 Hz 伺服周期 (2 ms)
constexpr int64_t kCanTimeoutMs   = 10;      // CAN 总线 RX 心跳超时红线 (硬故障 -> ESTOP)
constexpr int64_t kCamTimeoutMs   = 100;     // 相机帧流超时红线 (软故障 -> DAMPING_SAFE)
constexpr int64_t kVlaTimeoutMs   = 150;     // VLA 推理超时红线 (软故障 -> DAMPING_SAFE)
constexpr size_t  kCollisionTicks = 5;       // 碰撞残差持续 5 拍 (10 ms) 去抖确认

using JointVec = std::array<double, kDof>;

enum class SafetyState : uint8_t {
    INIT = 0,
    CALIBRATING,
    READY,
    ACTIVE,
    DAMPING_SAFE,
    ESTOP_LATCHED
};

const char* state_name(SafetyState s) {
    switch (s) {
        case SafetyState::INIT:          return "INIT";
        case SafetyState::CALIBRATING:   return "CALIBRATING";
        case SafetyState::READY:         return "READY";
        case SafetyState::ACTIVE:        return "ACTIVE";
        case SafetyState::DAMPING_SAFE:  return "DAMPING_SAFE";
        case SafetyState::ESTOP_LATCHED: return "ESTOP_LATCHED";
    }
    return "UNKNOWN";
}

// 故障位掩码定义（便于黑匣子紧凑记录与规约上送）
enum FaultBit : uint32_t {
    FAULT_NONE        = 0u,
    FAULT_VLA_TIMEOUT = 1u << 0,
    FAULT_CAM_TIMEOUT = 1u << 1,
    FAULT_CAN_TIMEOUT = 1u << 2,
    FAULT_CMD_NAN     = 1u << 3,
    FAULT_SENSOR_NAN  = 1u << 4,
    FAULT_COLLISION   = 1u << 5,
    FAULT_HW_ESTOP    = 1u << 6,
    FAULT_HW_DRIVER   = 1u << 7,
};

struct SafetyConfig {
    double q_min_hard       = -2.50;   // 机械硬限位下界 (rad)
    double q_max_hard       =  2.50;   // 机械硬限位上界 (rad)
    double soft_margin      =  0.10;   // 软限位缓冲墙 (~5.7 deg)
    double qd_max           =  3.00;   // 最大允许关节速度 (rad/s)
    double tau_max          = 40.00;   // 最大允许关节力矩 (Nm)
    double pos_slew_rate    =  2.50;   // 位置速率上限 (rad/s -> 0.005 rad / 2ms)
    double tau_slew_rate    = 400.0;   // 力矩速率上限 (Nm/s  -> 0.8 Nm / 2ms)
    double kp_active        = 80.0;    // ACTIVE 模式默认刚度
    double kd_active        =  8.0;    // ACTIVE 模式默认阻尼
    double kd_safe_damping  =  4.5;    // DAMPING_SAFE 主动纯阻尼系数
    double coll_pos_err_rad =  0.25;   // 碰撞判定位置残差阈值 (rad)
    double coll_tau_res_nm  = 12.0;    // 碰撞判定力矩残差阈值 (Nm)
};

// 底层硬件实时反馈（来自 SocketCAN / EtherCAT 驱动）
struct HardwareState {
    int64_t  now_ms            = 0;
    int64_t  last_can_rx_ms    = 0;
    int64_t  last_cam_rx_ms    = 0;
    int64_t  last_vla_obs_ms   = 0;
    bool     hard_estop_active = false;
    bool     calib_done        = false;
    uint32_t hw_driver_faults  = 0;
    JointVec q_meas{};
    JointVec qd_meas{};
    JointVec tau_meas{};       // 电机实际电流换算力矩
};

// 上层策略/操作员输入指令
struct PolicyCommand {
    bool     req_start_calib   = false;
    bool     req_enable_active = false;
    bool     req_pause         = false;
    bool     req_clear_damping = false;
    bool     req_human_reset   = false;  // 人工显式复归 ESTOP 开关
    JointVec q_des{};
    JointVec qd_des{};
    JointVec t_ff{};
};

// 最终下发至底层 MIT/力矩总线的受保护安全指令
struct SafeMotorCommand {
    SafetyState state = SafetyState::INIT;
    uint32_t    fault_mask = FAULT_NONE;
    double      kp = 0.0;
    double      kd = 0.0;
    JointVec    q_cmd{};
    JointVec    qd_cmd{};
    JointVec    t_ff{};
    JointVec    tau_equiv{};   // 等效期望合成力矩（供仿真校验与黑匣子记录）
};

// 紧凑二进制黑匣子帧（固定 POD，显式对齐无隐式填充字节，零动态分配，附带 CRC32 校验）
struct TelemetryFrame {
    int64_t  time_ms     = 0;
    uint8_t  state       = 0;
    uint8_t  reserved[3] = {0, 0, 0};  // 显式填充，确保 CRC32 覆盖零未定义 padding
    uint32_t fault_mask  = 0;
    float    q_meas_0    = 0.0f;
    float    q_cmd_0     = 0.0f;
    float    tau_out_0   = 0.0f;
    uint32_t crc32       = 0;
};

uint32_t compute_crc32(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int b = 0; b < 8; ++b) {
            const uint32_t poly = (crc & 1u) ? 0xEDB88320u : 0u;
            crc = (crc >> 1) ^ poly;
        }
    }
    return ~crc;
}

uint32_t frame_crc(const TelemetryFrame& f) {
    return compute_crc32(reinterpret_cast<const uint8_t*>(&f),
                         offsetof(TelemetryFrame, crc32));
}

// 零分配环形黑匣子飞行记录仪（事故瞬间自动冻结事发前 N 帧波形）
template <size_t Capacity>
class FlightRecorder {
public:
    void push(const TelemetryFrame& raw) noexcept {
        TelemetryFrame f = raw;
        f.crc32 = frame_crc(f);
        ring_[head_] = f;
        head_ = (head_ + 1) % Capacity;
        if (count_ < Capacity) ++count_;
    }

    void freeze_on_fault() noexcept {
        if (frozen_) return;
        frozen_count_ = count_;
        const size_t start = (count_ == Capacity) ? head_ : 0;
        for (size_t i = 0; i < count_; ++i) {
            snapshot_[i] = ring_[(start + i) % Capacity];
        }
        frozen_ = true;
    }

    void rearm() noexcept {
        frozen_ = false;
        frozen_count_ = 0;
    }

    bool   has_frozen_snapshot() const noexcept { return frozen_; }
    size_t frozen_count() const noexcept { return frozen_count_; }

    bool verify_snapshot_integrity() const noexcept {
        if (!frozen_ || frozen_count_ == 0) return false;
        for (size_t i = 0; i < frozen_count_; ++i) {
            if (snapshot_[i].crc32 != frame_crc(snapshot_[i])) return false;
        }
        return true;
    }

    const TelemetryFrame& frozen_last() const noexcept {
        return snapshot_[frozen_count_ - 1];
    }

private:
    std::array<TelemetryFrame, Capacity> ring_{};
    std::array<TelemetryFrame, Capacity> snapshot_{};
    size_t head_         = 0;
    size_t count_        = 0;
    size_t frozen_count_ = 0;
    bool   frozen_       = false;
};

bool all_finite(const JointVec& v) noexcept {
    for (double x : v) {
        if (!std::isfinite(x)) return false;
    }
    return true;
}

class RobotSafetyFSM {
public:
    explicit RobotSafetyFSM(const SafetyConfig& cfg, FlightRecorder<256>& recorder)
        : cfg_(cfg), recorder_(recorder) {}

    SafetyState state() const noexcept { return state_; }
    uint32_t    fault_mask() const noexcept { return fault_mask_; }

    SafeMotorCommand step(const HardwareState& hw, const PolicyCommand& cmd) {
        const SafetyState prev_state = state_;

        // ==================== 1. 全量传感器与硬故障检查 ====================
        uint32_t hard_faults = FAULT_NONE;
        if (hw.hard_estop_active) hard_faults |= FAULT_HW_ESTOP;
        if (hw.hw_driver_faults != 0) hard_faults |= FAULT_HW_DRIVER;
        if ((hw.now_ms - hw.last_can_rx_ms) > kCanTimeoutMs) hard_faults |= FAULT_CAN_TIMEOUT;
        if (!all_finite(hw.q_meas) || !all_finite(hw.qd_meas) || !all_finite(hw.tau_meas)) {
            hard_faults |= FAULT_SENSOR_NAN;
        }

        // 任何状态下出现硬故障 -> 立即无条件锁存 ESTOP_LATCHED！
        if (hard_faults != FAULT_NONE) {
            fault_mask_ |= hard_faults;
            state_ = SafetyState::ESTOP_LATCHED;
            collision_ticks_ = 0;
        }

        // ==================== 2. 软看门狗与指令合法性检查 ====================
        uint32_t soft_faults = FAULT_NONE;
        if ((hw.now_ms - hw.last_vla_obs_ms) > kVlaTimeoutMs) soft_faults |= FAULT_VLA_TIMEOUT;
        if ((hw.now_ms - hw.last_cam_rx_ms)  > kCamTimeoutMs) soft_faults |= FAULT_CAM_TIMEOUT;
        if (!all_finite(cmd.q_des) || !all_finite(cmd.qd_des) || !all_finite(cmd.t_ff)) {
            soft_faults |= FAULT_CMD_NAN;
        }

        // ==================== 3. 状态机确定性转移 ====================
        switch (state_) {
            case SafetyState::INIT:
                if (cmd.req_start_calib && hard_faults == FAULT_NONE) {
                    state_ = SafetyState::CALIBRATING;
                }
                break;

            case SafetyState::CALIBRATING:
                if (hw.calib_done && joints_within_soft_limits(hw.q_meas)) {
                    // 无扰切换 (Bumpless Transfer)：强制把内部基准对齐当前物理实测角
                    last_q_cmd_   = hw.q_meas;
                    last_tau_cmd_ = JointVec{};
                    fault_mask_   = FAULT_NONE;
                    state_        = SafetyState::READY;
                }
                break;

            case SafetyState::READY:
                // 在 READY 状态保持跟踪当前角度，准备进入 ACTIVE
                last_q_cmd_   = clamp_soft_pos(hw.q_meas);
                last_tau_cmd_ = JointVec{};
                if (cmd.req_enable_active && soft_faults == FAULT_NONE &&
                    zero_command_verified(hw, cmd)) {
                    collision_ticks_ = 0;
                    state_ = SafetyState::ACTIVE;
                }
                break;

            case SafetyState::ACTIVE:
                if (soft_faults != FAULT_NONE) {
                    fault_mask_ |= soft_faults;
                    state_ = SafetyState::DAMPING_SAFE;
                } else if (cmd.req_pause) {
                    state_ = SafetyState::DAMPING_SAFE;
                }
                break;

            case SafetyState::DAMPING_SAFE:
                if (cmd.req_clear_damping && soft_faults == FAULT_NONE &&
                    max_abs_vel(hw.qd_meas) < 0.05) {
                    last_q_cmd_   = clamp_soft_pos(hw.q_meas);
                    last_tau_cmd_ = JointVec{};
                    fault_mask_   = FAULT_NONE;
                    state_        = SafetyState::READY;
                }
                break;

            case SafetyState::ESTOP_LATCHED:
                // 铁律：仅允许在全部硬故障清除 + 人工显式复位 + 零指令校验通过后退回 INIT！
                if (hard_faults == FAULT_NONE && cmd.req_human_reset &&
                    zero_command_verified(hw, cmd)) {
                    fault_mask_      = FAULT_NONE;
                    collision_ticks_ = 0;
                    last_q_cmd_      = clamp_soft_pos(hw.q_meas);
                    last_tau_cmd_    = JointVec{};
                    state_           = SafetyState::INIT;
                }
                break;
        }

        // ==================== 4. 控制输出生成 + 纵深防御护栏 + 碰撞检测 ====================
        SafeMotorCommand out{};
        out.state      = state_;
        out.fault_mask = fault_mask_;

        if (state_ == SafetyState::ACTIVE) {
            out.kp = cfg_.kp_active;
            out.kd = cfg_.kd_active;

            const double max_dq   = cfg_.pos_slew_rate * kDt;
            const double max_dtau = cfg_.tau_slew_rate * kDt;

            bool collision_now = false;
            for (size_t j = 0; j < kDof; ++j) {
                // L2: 关节位置软限位
                const double q_soft = std::clamp(
                    cmd.q_des[j],
                    cfg_.q_min_hard + cfg_.soft_margin,
                    cfg_.q_max_hard - cfg_.soft_margin);
                // L4: 位置 Slew-Rate 速率限制（防止阶跃打齿）
                const double dq = std::clamp(q_soft - last_q_cmd_[j], -max_dq, max_dq);
                out.q_cmd[j] = last_q_cmd_[j] + dq;

                // L3: 速度硬限幅
                out.qd_cmd[j] = std::clamp(cmd.qd_des[j], -cfg_.qd_max, cfg_.qd_max);

                // L3 + L4: 前馈力矩硬限幅与速率限制
                const double t_raw = std::clamp(cmd.t_ff[j], -cfg_.tau_max, cfg_.tau_max);
                const double dt_ff = std::clamp(t_raw - last_tau_cmd_[j], -max_dtau, max_dtau);
                out.t_ff[j] = last_tau_cmd_[j] + dt_ff;

                // 合成等效期望力矩并硬限幅
                const double tau_exp = std::clamp(
                    out.kp * (out.q_cmd[j] - hw.q_meas[j]) +
                    out.kd * (out.qd_cmd[j] - hw.qd_meas[j]) +
                    out.t_ff[j],
                    -cfg_.tau_max, cfg_.tau_max);
                out.tau_equiv[j] = tau_exp;

                // L5: 无外力传感器碰撞检测（跟踪位置残差 && 实测力矩残差双判据）
                const double pos_err = std::abs(out.q_cmd[j] - hw.q_meas[j]);
                const double tau_res = std::abs(hw.tau_meas[j] - tau_exp);
                if (pos_err > cfg_.coll_pos_err_rad && tau_res > cfg_.coll_tau_res_nm) {
                    collision_now = true;
                }

                last_q_cmd_[j]   = out.q_cmd[j];
                last_tau_cmd_[j] = out.t_ff[j];
            }

            if (collision_now) {
                ++collision_ticks_;
                if (collision_ticks_ >= kCollisionTicks) {
                    fault_mask_ |= FAULT_COLLISION;
                    state_       = SafetyState::ESTOP_LATCHED;
                    out          = build_estop_output(hw);
                }
            } else {
                collision_ticks_ = 0;
            }
        } else if (state_ == SafetyState::READY) {
            // READY 状态以低刚度原地保持当前姿态
            out.kp = 10.0;
            out.kd = 2.0;
            for (size_t j = 0; j < kDof; ++j) {
                out.q_cmd[j]     = last_q_cmd_[j];
                out.qd_cmd[j]    = 0.0;
                out.t_ff[j]      = 0.0;
                out.tau_equiv[j] = std::clamp(
                    out.kp * (out.q_cmd[j] - hw.q_meas[j]) - out.kd * hw.qd_meas[j],
                    -cfg_.tau_max, cfg_.tau_max);
            }
        } else if (state_ == SafetyState::DAMPING_SAFE) {
            // Active Damping：Kp=0, Kd=safe_damp, t_ff=0 温柔粘滞阻尼刹停，严禁自由落体！
            out = build_active_damping_output(hw);
        } else if (state_ == SafetyState::ESTOP_LATCHED) {
            out = build_estop_output(hw);
        } else {
            // INIT / CALIBRATING: 纯零力矩输出
            out.kp = 0.0;
            out.kd = 0.0;
        }

        // ==================== 5. 零分配环形黑匣子逐拍录波 ====================
        TelemetryFrame tf{};
        tf.time_ms    = hw.now_ms;
        tf.state      = static_cast<uint8_t>(state_);
        tf.fault_mask = fault_mask_;
        tf.q_meas_0   = std::isfinite(hw.q_meas[0]) ? static_cast<float>(hw.q_meas[0]) : 0.0f;
        tf.q_cmd_0    = static_cast<float>(out.q_cmd[0]);
        tf.tau_out_0  = static_cast<float>(out.tau_equiv[0]);
        recorder_.push(tf);

        // 首次跌入安全降级或急停状态时，立刻原子冻结事发前全量黑匣子波形！
        const bool entered_fault =
            (state_ == SafetyState::DAMPING_SAFE || state_ == SafetyState::ESTOP_LATCHED) &&
            (prev_state != state_);
        if (entered_fault) {
            recorder_.freeze_on_fault();
        }
        return out;
    }

private:
    SafeMotorCommand build_active_damping_output(const HardwareState& hw) const {
        SafeMotorCommand out{};
        out.state      = SafetyState::DAMPING_SAFE;
        out.fault_mask = fault_mask_;
        out.kp         = 0.0;
        out.kd         = cfg_.kd_safe_damping;
        for (size_t j = 0; j < kDof; ++j) {
            const double qd = std::isfinite(hw.qd_meas[j]) ? hw.qd_meas[j] : 0.0;
            out.q_cmd[j]     = 0.0;
            out.qd_cmd[j]    = 0.0;
            out.t_ff[j]      = 0.0;
            out.tau_equiv[j] = std::clamp(-out.kd * qd, -cfg_.tau_max, cfg_.tau_max);
        }
        return out;
    }

    SafeMotorCommand build_estop_output(const HardwareState& hw) const {
        SafeMotorCommand out{};
        out.state      = SafetyState::ESTOP_LATCHED;
        out.fault_mask = fault_mask_;
        out.kp         = 0.0;
        // 若 CAN 仍在线（如碰撞急停），发送纯阻尼防重臂砸台；若 CAN 断线则驱动器自执行硬件急停
        const bool can_alive = ((hw.now_ms - hw.last_can_rx_ms) <= kCanTimeoutMs) &&
                               all_finite(hw.qd_meas);
        out.kd = can_alive ? cfg_.kd_safe_damping : 0.0;
        for (size_t j = 0; j < kDof; ++j) {
            out.tau_equiv[j] = can_alive
                ? std::clamp(-out.kd * hw.qd_meas[j], -cfg_.tau_max, cfg_.tau_max)
                : 0.0;
        }
        return out;
    }

    bool joints_within_soft_limits(const JointVec& q) const noexcept {
        for (double x : q) {
            if (!std::isfinite(x)) return false;
            if (x < cfg_.q_min_hard + cfg_.soft_margin ||
                x > cfg_.q_max_hard - cfg_.soft_margin) {
                return false;
            }
        }
        return true;
    }

    JointVec clamp_soft_pos(const JointVec& q) const noexcept {
        JointVec res{};
        for (size_t j = 0; j < kDof; ++j) {
            const double val = std::isfinite(q[j]) ? q[j] : 0.0;
            res[j] = std::clamp(val,
                                cfg_.q_min_hard + cfg_.soft_margin,
                                cfg_.q_max_hard - cfg_.soft_margin);
        }
        return res;
    }

    bool zero_command_verified(const HardwareState& hw, const PolicyCommand& cmd) const noexcept {
        if (!all_finite(cmd.q_des) || !all_finite(cmd.qd_des) || !all_finite(cmd.t_ff)) {
            return false;
        }
        for (size_t j = 0; j < kDof; ++j) {
            if (std::abs(cmd.q_des[j] - hw.q_meas[j]) > 0.08) return false;
            if (std::abs(cmd.qd_des[j]) > 0.10) return false;
            if (std::abs(cmd.t_ff[j]) > 1.00) return false;
        }
        return true;
    }

    static double max_abs_vel(const JointVec& qd) noexcept {
        double m = 0.0;
        for (double v : qd) m = std::max(m, std::abs(v));
        return m;
    }

    SafetyConfig         cfg_;
    FlightRecorder<256>& recorder_;
    SafetyState          state_           = SafetyState::INIT;
    uint32_t             fault_mask_      = FAULT_NONE;
    size_t               collision_ticks_ = 0;
    JointVec             last_q_cmd_{};
    JointVec             last_tau_cmd_{};
};

// 辅助函数：构造健康的硬件与零指令快照
HardwareState make_healthy_hw(int64_t t_ms) {
    HardwareState hw{};
    hw.now_ms          = t_ms;
    hw.last_can_rx_ms  = t_ms;
    hw.last_cam_rx_ms  = t_ms;
    hw.last_vla_obs_ms = t_ms;
    hw.calib_done      = true;
    return hw;
}

void bring_to_active(RobotSafetyFSM& fsm, HardwareState& hw) {
    PolicyCommand cmd{};
    cmd.q_des = hw.q_meas;

    if (fsm.state() == SafetyState::INIT) {
        cmd.req_start_calib = true;
        fsm.step(hw, cmd);
        assert(fsm.state() == SafetyState::CALIBRATING);
    }
    if (fsm.state() == SafetyState::CALIBRATING) {
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        cmd.req_start_calib = false;
        fsm.step(hw, cmd);
        assert(fsm.state() == SafetyState::READY);
    }
    if (fsm.state() == SafetyState::READY) {
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        cmd.req_enable_active = true;
        fsm.step(hw, cmd);
        assert(fsm.state() == SafetyState::ACTIVE);
    }
}

}  // namespace

int main() {
    SafetyConfig cfg{};
    FlightRecorder<256> recorder;
    RobotSafetyFSM fsm(cfg, recorder);

    int64_t t_ms = 1000;
    HardwareState hw = make_healthy_hw(t_ms);

    // ==================== Test 1: 标准启动 + Slew-Rate 速率限幅 + 关节软限位 ====================
    bring_to_active(fsm, hw);
    {
        PolicyCommand spike_cmd{};
        spike_cmd.q_des[0] = 3.50;  // 故意输入越界 + 巨幅阶跃指令！
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;

        const SafeMotorCommand out1 = fsm.step(hw, spike_cmd);
        assert(out1.state == SafetyState::ACTIVE);
        // 单拍位移绝不超过 pos_slew_rate * kDt = 0.005 rad
        assert(std::abs(out1.q_cmd[0] - 0.005) < 1e-9);

        // 持续 600 拍逼近限位，确认牢牢卡在软限位墙 2.40 rad（不触碰 2.50 rad 硬限位）
        SafeMotorCommand out_last = out1;
        for (int k = 0; k < 600; ++k) {
            hw.now_ms += 2;
            hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
            hw.q_meas[0] = out_last.q_cmd[0];  // 模拟机械臂正常跟随
            out_last = fsm.step(hw, spike_cmd);
        }
        assert(out_last.q_cmd[0] <= (cfg.q_max_hard - cfg.soft_margin) + 1e-9);
        assert(std::abs(out_last.q_cmd[0] - 2.40) < 1e-6);
        std::cout << "[PASS] Test 1: Startup FSM + Slew-Rate Limiter (0.005 rad/tick) + Soft Limit (2.40 rad)\n";
    }

    // ==================== Test 2: VLA 推理超时 (> 150 ms) -> Active Damping ====================
    {
        recorder.rearm();
        hw.qd_meas[0] = 1.20;  // 模拟机械臂正以 1.2 rad/s 运动
        const int64_t stale_vla_ts = hw.now_ms;
        hw.now_ms += 160;      // 模拟推理线程卡死 160 ms
        hw.last_can_rx_ms  = hw.now_ms;
        hw.last_cam_rx_ms  = hw.now_ms;
        hw.last_vla_obs_ms = stale_vla_ts;

        PolicyCommand cmd{};
        cmd.q_des = hw.q_meas;
        const SafeMotorCommand out = fsm.step(hw, cmd);

        assert(out.state == SafetyState::DAMPING_SAFE);
        assert((out.fault_mask & FAULT_VLA_TIMEOUT) != 0);
        assert(out.kp == 0.0 && out.kd == cfg.kd_safe_damping && out.t_ff[0] == 0.0);
        // Active Damping 必须输出与速度方向相反的制动力矩 (-4.5 * 1.2 = -5.4 Nm)
        assert(out.tau_equiv[0] < -5.0 && out.tau_equiv[0] > -6.0);
        std::cout << "[PASS] Test 2: VLA Stall (>150ms) -> DAMPING_SAFE (Active Damping tau="
                  << std::fixed << std::setprecision(2) << out.tau_equiv[0] << " Nm)\n";
    }

    // ==================== Test 3: 阻尼停稳恢复 READY/ACTIVE + 相机断流 (> 100 ms) ====================
    {
        // 先让手臂完全停稳，所有看门狗恢复，人工确认退出阻尼回到 READY -> ACTIVE
        hw.now_ms += 20;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        hw.qd_meas = JointVec{};
        PolicyCommand recover{};
        recover.q_des = hw.q_meas;
        recover.req_clear_damping = true;
        fsm.step(hw, recover);
        assert(fsm.state() == SafetyState::READY);

        bring_to_active(fsm, hw);

        // 注入相机断流 110 ms
        const int64_t stale_cam_ts = hw.now_ms;
        hw.now_ms += 110;
        hw.last_can_rx_ms  = hw.now_ms;
        hw.last_vla_obs_ms = hw.now_ms;
        hw.last_cam_rx_ms  = stale_cam_ts;
        PolicyCommand hold{};
        hold.q_des = hw.q_meas;
        const SafeMotorCommand out = fsm.step(hw, hold);

        assert(out.state == SafetyState::DAMPING_SAFE);
        assert((out.fault_mask & FAULT_CAM_TIMEOUT) != 0);
        std::cout << "[PASS] Test 3: Camera Drop (>100ms) -> DAMPING_SAFE\n";
    }

    // ==================== Test 4: CAN 丢心跳 (> 10 ms) -> ESTOP_LATCHED + 人工复位与零指令校验 ====================
    {
        // 切回 ACTIVE
        hw.now_ms += 10;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        PolicyCommand clear_cmd{};
        clear_cmd.q_des = hw.q_meas;
        clear_cmd.req_clear_damping = true;
        fsm.step(hw, clear_cmd);
        bring_to_active(fsm, hw);

        // 注入 CAN 总线断线 12 ms
        const int64_t stale_can_ts = hw.now_ms;
        hw.now_ms += 12;
        hw.last_cam_rx_ms  = hw.now_ms;
        hw.last_vla_obs_ms = hw.now_ms;
        hw.last_can_rx_ms  = stale_can_ts;
        PolicyCommand hold{};
        hold.q_des = hw.q_meas;
        const SafeMotorCommand out_estop = fsm.step(hw, hold);

        assert(out_estop.state == SafetyState::ESTOP_LATCHED);
        assert((out_estop.fault_mask & FAULT_CAN_TIMEOUT) != 0);
        assert(out_estop.kp == 0.0 && out_estop.kd == 0.0 && out_estop.tau_equiv[0] == 0.0);

        // 验证 4a：CAN 心跳自动恢复后，若无人工复位，必须继续死锁在 ESTOP_LATCHED！
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        fsm.step(hw, hold);
        assert(fsm.state() == SafetyState::ESTOP_LATCHED);

        // 验证 4b：人工按了复位，但上层挂着危险非零前馈力矩 -> 零指令校验必须拒绝复位！
        PolicyCommand unsafe_reset = hold;
        unsafe_reset.req_human_reset = true;
        unsafe_reset.t_ff[0] = 18.0;
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        fsm.step(hw, unsafe_reset);
        assert(fsm.state() == SafetyState::ESTOP_LATCHED);

        // 验证 4c：人工复位 + 零指令校验全部通过 -> 安全退回 INIT（绝不直接跳 ACTIVE！）
        PolicyCommand safe_reset = hold;
        safe_reset.req_human_reset = true;
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        fsm.step(hw, safe_reset);
        assert(fsm.state() == SafetyState::INIT);
        std::cout << "[PASS] Test 4: CAN Loss (>10ms) -> ESTOP_LATCHED + Latch/Zero-Cmd Reset Verified\n";
    }

    // ==================== Test 5: 碰撞/堵转力矩残差注入 + 环形黑匣子冻结与 CRC32 校验 ====================
    {
        hw.q_meas = JointVec{};
        hw.qd_meas = JointVec{};
        hw.tau_meas = JointVec{};
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        bring_to_active(fsm, hw);
        recorder.rearm();

        // 模拟机械臂被桌面护栏死死卡在 0.0 rad，但上层持续指令其冲向 0.60 rad，实测碰撞反作用力矩骤增
        PolicyCommand push_cmd{};
        push_cmd.q_des[0] = 0.60;
        for (int k = 0; k < 100 && fsm.state() == SafetyState::ACTIVE; ++k) {
            hw.now_ms += 2;
            hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
            hw.q_meas[0]   = 0.0;     // 物理堵转不动
            hw.tau_meas[0] = -15.0;   // 反向碰撞外力矩造成显著力矩残差
            fsm.step(hw, push_cmd);
        }

        assert(fsm.state() == SafetyState::ESTOP_LATCHED);
        assert((fsm.fault_mask() & FAULT_COLLISION) != 0);
        assert(recorder.has_frozen_snapshot());
        assert(recorder.verify_snapshot_integrity());
        const TelemetryFrame& last = recorder.frozen_last();
        assert(last.state == static_cast<uint8_t>(SafetyState::ESTOP_LATCHED));
        std::cout << "[PASS] Test 5: Collision Residual Spike -> ESTOP_LATCHED + Black-Box Frozen ("
                  << recorder.frozen_count() << " frames, CRC32 OK)\n";
    }

    // ==================== Test 6: VLA 吐出 NaN 毒指令拦截测试 ====================
    {
        // 人工安全复位回到 ACTIVE
        hw.tau_meas = JointVec{};
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        PolicyCommand reset_cmd{};
        reset_cmd.q_des = hw.q_meas;
        reset_cmd.req_human_reset = true;
        fsm.step(hw, reset_cmd);
        assert(fsm.state() == SafetyState::INIT);
        bring_to_active(fsm, hw);

        // 注入 NaN 毒动作
        PolicyCommand nan_cmd{};
        nan_cmd.q_des[2] = std::numeric_limits<double>::quiet_NaN();
        hw.now_ms += 2;
        hw.last_can_rx_ms = hw.last_cam_rx_ms = hw.last_vla_obs_ms = hw.now_ms;
        const SafeMotorCommand out = fsm.step(hw, nan_cmd);

        assert(out.state == SafetyState::DAMPING_SAFE);
        assert((out.fault_mask & FAULT_CMD_NAN) != 0);
        assert(all_finite(out.q_cmd) && all_finite(out.qd_cmd) && all_finite(out.tau_equiv));
        std::cout << "[PASS] Test 6: NaN Poison VLA Command Intercepted -> DAMPING_SAFE (Output 100% Finite)\n";
    }

    std::cout << "\n====================================================================\n";
    std::cout << "  ALL 6 ROBOT SAFETY FSM & FAULT-INJECTION SUITES PASSED! ("
              << state_name(fsm.state()) << ")\n";
    std::cout << "====================================================================\n";
    return 0;
}
```

### 一键编译与 ASan/UBSan 零缺陷验证（Ubuntu 24.04.5 LTS）

```bash
# 1. 标准 Release 编译运行全部 6 组故障注入自动化断言
g++ -std=c++17 -O2 -Wall -Wextra robot_safety_fsm_lab.cpp -o robot_safety_fsm_lab
./robot_safety_fsm_lab

# 2. 开启 ASan + UBSan 确认零越界、零未定义行为（工业交付发版必跑！）
g++ -std=c++17 -O1 -g -fsanitize=address,undefined -Wall -Wextra \
    robot_safety_fsm_lab.cpp -o robot_safety_fsm_asan
./robot_safety_fsm_asan
```

---

## 具身智能 15 章终极毕业验收清单：从端侧 AI 到具身机器人全栈交付

恭喜你走完**机器人与具身智能 15 章独立课程**的完整硬核长征！现在你已同时手握**端侧 AI 推理部署（视觉/NPU + 端侧大模型）**与**机器人实时控制交付（ROS 2 Jazzy + `SocketCAN` + MuJoCo + RL/模仿学习 + 双系统 VLA + 工业级安全状态机）**两大稀缺武器库：

- [ ] **实时通信与控制底座**：掌握 ROS 2 Jazzy/DDS 零拷贝、`SocketCAN`/EtherCAT 实时总线与 `ros2_control` 虚实同源抽象（第 01–06 章）。
- [ ] **状态估计、导航与仿真闭环**：掌握多传感器同步、SLAM/Nav2 工程脉络，能在 VMware Ubuntu 24.04.5 LTS 纯 CPU 环境下运行百倍实时因子的 MuJoCo C++17 500 Hz 力控仿真并量化 Sim-to-Real Gap（第 07–10 章）。
- [ ] **策略学习与双系统 VLA 引擎**：掌握 RL 运控部署（PPO）、模仿学习（LeRobot/ACT/Flow Matching）、System 2（`Qwen4` / `EdgeLLM-Runtime`）+ System 1（VLA）+ 500 Hz 伺服三层解耦、时延补偿、Temporal Ensembling、Action Head 混合精度保护与 Jetson Orin CUDA Graph 优化（第 11–14 章）。
- [ ] **实机安全与交付铁律**：能独立编写带 6 状态安全状态机、Slew-Rate 速率限制、无传感碰撞检测、三源看门狗、Active Damping 软着陆与零分配环形黑匣子的 C++17 伺服安全核心，并熟练背诵与执行实机首次上电 6 步保命清单（第 15 章）。

🚀 **把 15 章硬核内功沉淀为不可替代的简历护城河**：
- 结合 [端侧 AI 推理部署项目 · EdgeLLM-Runtime](/edge-ai/project/) 与本课程综合实战项目，立即前往 👉 [具身智能综合实战项目总览](/embodied/project/) 打造一个**“无锁双系统具身控制中间件（MuJoCo 500 Hz 闭环 + Temporal Ensembling + 工业级 Safety FSM 与黑匣子录波）”**硬核代表作——直接击中具身智能与工业机器人企业最渴求的工程稀缺能力！
