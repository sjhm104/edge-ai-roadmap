---
title: Step 2：MIT 8B SocketCAN 协议与真实 6-DOF MuJoCo 物理仿真被控体
description: 100% 完整源码：全局共享类型与 6 态 SafetyState (robot_types.hpp)、MIT 8B/6B 紧凑位域协议 (mit_protocol.hpp)、非阻塞 SocketCAN 驱动 (robot_bus.hpp / socketcan_bus.cpp)、6-DOF 轻量协作臂 MJCF 模型 (models/arm_6dof.xml) 以及支持 MuJoCo C SDK / 解析动力学双后端的 1kHz 仿真伺服节点 (mujoco_can_plant.cpp)。
---

# Step 2：MIT 8B `SocketCAN` 协议与真实 6-DOF `MuJoCo` 物理仿真被控体

> **本步目标**：交付底层总线驱动与高保真物理仿真本体全部 **6 个零省略文件**：
> 1. `include/robot_types.hpp`：统一全链路常量、纳秒 `CLOCK_MONOTONIC` 时钟、**6 状态 `SafetyState`**（新增 `CALIBRATING` 零偏标定态）与遥测结构；
> 2. `include/mit_protocol.hpp`：逐位精确的 MIT 电机 **8B 控制帧（`0x101..0x106`）** 与 **6B 反馈帧（`0x201..0x206`）** 编解码与启动自检；
> 3. `include/robot_bus.hpp` + `src/socketcan_bus.cpp`：面向 500 Hz 硬实时环的 RAII 非阻塞 `PF_CAN` 驱动（内核态 `CAN_RAW_FILTER` 隔离回环帧）；
> 4. `models/arm_6dof.xml`：**6-DOF 轻量协作机械臂 MJCF 模型**，其连杆长度、质心与质量与 Step 3 的 C++ FK/IK/重力前馈补偿 **100% 严格同源**；
> 5. `src/mujoco_can_plant.cpp`：**1 kHz 物理仿真伺服节点**，`#ifdef USE_MUJOCO` 驱动真实 MuJoCo `mj_step`，`#else` 无缝回退到与 `kinematics_ik` 同源的解析 6 轴重力+二阶动力学；原生支持 `--inject-at-sec` / `--inject-drop-ms` CAN 断链与 `--inject-spike-sec` / `--inject-spike-nm` 碰撞尖峰注入。

---

## 1. 6-DOF 协作臂统一几何与质量参数表

为确保 **MuJoCo MJCF 物理仿真** 与 **Step 3 C++ 几何 FK / 雅可比 / DLS-IK / 重力前馈补偿** 之间零建模偏差，我们固定以下唯一机械参数：

| 连杆 / 关节 | 相对父坐标系偏移 `(x, y, z)` m | 旋转轴 | 连杆质心（本体系）`(x, y, z)` m | 质量 `kg` | 软限位 `rad` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `base_link` | `(0, 0, 0.12)` | — | — | — | — |
| `j1` / `link1` | `(0, 0, 0.08)`（`j2` 在此） | `+Z` | `(0, 0, 0.040)` | `0.90` | `[-2.6, +2.6]` |
| `j2` / `link2` | `(0, 0, 0.28)` | `+Y` | `(0, 0, 0.140)` | `0.95` | `[-2.2, +2.2]` |
| `j3` / `link3` | `(0, 0, 0.24)` | `+Y` | `(0, 0, 0.120)` | `0.65` | `[-2.5, +2.5]` |
| `j4` / `link4` | `(0, 0, 0.09)` | `+Z` | `(0, 0, 0.045)` | `0.32` | `[-2.8, +2.8]` |
| `j5` / `link5` | `(0, 0, 0.08)` | `+Y` | `(0, 0, 0.040)` | `0.24` | `[-2.4, +2.4]` |
| `j6` / `link6` | `(0, 0, 0.05)`（`ee_site` 在此） | `+Z` | `(0, 0, 0.025)` | `0.16` | `[-3.0, +3.0]` |

> 当机械臂完全水平伸展（`q = [0, +pi/2, 0, 0, 0, 0]`）时，肩关节 `j2` 所受最大重力矩约为 **`8.28 N·m`**，留足了相对于 `max_torque_nm = 14.0 N·m` 与 `collision_torque_nm = 16.0 N·m` 的安全裕量；而未开启重力前馈（`Kp = 45`）时仅重力静差就会产生约 **`0.184 rad`（10.5°）** 下垂，开启 Step 3 的重力前馈 $\tau_g(q)$ 后可被几乎完全消除！

---

## 2. 完整源码：`include/robot_types.hpp`

请创建 `embodied-ctrl-vla-pro/include/robot_types.hpp`：

```cpp
#pragma once

#include <array>
#include <cstdint>

#if defined(__linux__)
#include <time.h>
#else
#include <chrono>
#endif

namespace embodied {

constexpr int kNumJoints = 6;
constexpr int kChunkHorizon = 16;
constexpr int kObsDim = 24;
constexpr int kPolicyFreqHz = 20;
constexpr int kControlFreqHz = 500;
constexpr int64_t kPolicyStepNs = 50'000'000LL;    // 50 ms (20 Hz)
constexpr int64_t kControlPeriodNs = 2'000'000LL;  // 2 ms (500 Hz)

constexpr uint32_t kCanCmdBaseId = 0x101;  // 0x101..0x106
constexpr uint32_t kCanFbkBaseId = 0x201;  // 0x201..0x206

inline int64_t now_ns() {
#if defined(__linux__)
  struct timespec ts {};
  ::clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL +
         static_cast<int64_t>(ts.tv_nsec);
#else
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             Clock::now().time_since_epoch())
      .count();
#endif
}

inline double ns_to_ms(int64_t ns) {
  return static_cast<double>(ns) * 1e-6;
}

inline double ns_to_us(int64_t ns) {
  return static_cast<double>(ns) * 1e-3;
}

struct JointFeedback {
  uint8_t joint_id = 0;
  uint8_t fault_code = 0;
  float pos = 0.0f;     // rad
  float vel = 0.0f;     // rad/s
  float torque = 0.0f;  // N*m
  int64_t rx_ts_ns = 0;
};

struct JointState {
  std::array<float, kNumJoints> q{};
  std::array<float, kNumJoints> dq{};
  std::array<float, kNumJoints> tau{};
  std::array<uint8_t, kNumJoints> fault_code{};
  std::array<int64_t, kNumJoints> last_rx_ns{};
  int64_t stamp_ns = 0;
  bool valid = false;
};

struct JointCommand {
  std::array<float, kNumJoints> q_des{};
  std::array<float, kNumJoints> dq_des{};
  std::array<float, kNumJoints> kp{};
  std::array<float, kNumJoints> kd{};
  std::array<float, kNumJoints> tau_ff{};
  int64_t stamp_ns = 0;
};

struct ActionChunk {
  uint64_t seq = 0;
  int64_t obs_ts_ns = 0;                  // 采样观测时间戳 t0（延迟补偿基准）
  int64_t publish_ts_ns = 0;              // 推理完成写入时间
  double infer_ms = 0.0;                  // ORT 单次前向耗时
  std::array<float, kNumJoints> q_obs{};  // t0 时刻关节角锚点
  std::array<std::array<float, kNumJoints>, kChunkHorizon> q_targets{};
  bool valid = false;
};

// 6 状态主动阻尼安全有限状态机
enum class SafetyState : uint8_t {
  INIT = 0,
  CALIBRATING = 1,
  READY = 2,
  ACTIVE = 3,
  DAMPING_SAFE = 4,
  ESTOP_LATCHED = 5
};

inline const char* safety_state_name(SafetyState s) {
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

// 黑匣子故障触发原因编码（写入二进制文件头 ECVLA1）
enum class FaultReason : uint32_t {
  NONE = 0,
  CAN_TIMEOUT = 1,
  POLICY_TIMEOUT = 2,
  COLLISION_TORQUE = 3,
  MOTOR_HW_FAULT = 4,
  NON_FINITE_CMD = 5,
  CALIB_ABORTED = 6
};

struct SafetyLimits {
  std::array<float, kNumJoints> q_min{-2.6f, -2.2f, -2.5f, -2.8f, -2.4f, -3.0f};
  std::array<float, kNumJoints> q_max{ 2.6f,  2.2f,  2.5f,  2.8f,  2.4f,  3.0f};
  float max_vel_rad_s = 6.0f;                 // 速度前馈上限 (rad/s)
  float max_torque_nm = 14.0f;                // 前馈力矩限幅 (N*m)
  float collision_torque_nm = 16.0f;          // 实测碰撞力矩急停阈值 (N*m)
  float max_step_delta_rad = 0.020f;          // 2ms 单拍斜率上限 (等效 10 rad/s)
  float active_kp = 45.0f;                    // ACTIVE 正常位置刚度
  float active_kd = 2.8f;                     // ACTIVE 正常速度阻尼
  float damping_kd = 3.5f;                    // DAMPING_SAFE 纯阻尼卸荷系数
  int64_t policy_timeout_ns = 150'000'000LL;  // VLA 推理看门狗：150 ms
  int64_t can_timeout_ns = 20'000'000LL;      // CAN 反馈看门狗：20 ms
  int64_t calib_hold_ns = 100'000'000LL;      // CALIBRATING 静止保持：100 ms (50 拍)
  float calib_max_vel_rad_s = 0.25f;          // CALIBRATING 允许最大静止抖动速度
};

struct TelemetryMetrics {
  uint64_t rt_ticks = 0;
  uint64_t policy_runs = 0;
  uint64_t can_tx_frames = 0;
  uint64_t can_rx_frames = 0;
  uint64_t watchdog_triggers = 0;
  uint64_t estop_triggers = 0;
  uint64_t blackbox_freezes = 0;
  double loop_jitter_p50_us = 0.0;
  double loop_jitter_p95_us = 0.0;
  double loop_jitter_p99_us = 0.0;
  double loop_jitter_max_us = 0.0;
  double vla_infer_p50_ms = 0.0;
  double vla_infer_p99_ms = 0.0;
  double tracking_rmse_rad = 0.0;
  double final_max_err_rad = 0.0;
  double final_ee_err_m = 0.0;
  SafetyState final_state = SafetyState::INIT;
};

}  // namespace embodied
```

---

## 3. 完整源码：`include/mit_protocol.hpp`

标准 MIT 关节控制帧为 `16 + 12 + 12 + 12 + 12 = 64 bit`（8 字节大端紧凑位域，CAN ID `0x101..0x106`），反馈帧为 `4 + 4 + 16 + 12 + 12 = 48 bit`（6 字节，CAN ID `0x201..0x206`）。

请创建 `embodied-ctrl-vla-pro/include/mit_protocol.hpp`：

```cpp
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace embodied {
namespace mit {

constexpr float kPosMin = -12.5f;
constexpr float kPosMax = 12.5f;
constexpr float kVelMin = -30.0f;
constexpr float kVelMax = 30.0f;
constexpr float kKpMin = 0.0f;
constexpr float kKpMax = 500.0f;
constexpr float kKdMin = 0.0f;
constexpr float kKdMax = 5.0f;
constexpr float kTorqueMin = -18.0f;
constexpr float kTorqueMax = 18.0f;

constexpr int kPosBits = 16;
constexpr int kVelBits = 12;
constexpr int kKpBits = 12;
constexpr int kKdBits = 12;
constexpr int kTorqueBits = 12;

static_assert(kPosBits + kVelBits + kKpBits + kKdBits + kTorqueBits == 64,
              "MIT command payload must pack into exactly 64 bits (8 bytes)");

struct MitCmdDecoded {
  float pos = 0.0f;
  float vel = 0.0f;
  float kp = 0.0f;
  float kd = 0.0f;
  float torque = 0.0f;
};

struct MitFeedbackDecoded {
  uint8_t joint_id = 0;
  uint8_t fault_code = 0;
  float pos = 0.0f;
  float vel = 0.0f;
  float torque = 0.0f;
};

inline uint16_t float_to_uint(float x, float x_min, float x_max, int bits) {
  const float clamped = std::clamp(x, x_min, x_max);
  const float span = x_max - x_min;
  const float max_int = static_cast<float>((1u << bits) - 1u);
  const long rounded = std::lround(((clamped - x_min) / span) * max_int);
  return static_cast<uint16_t>(
      std::clamp<long>(rounded, 0L, static_cast<long>((1u << bits) - 1u)));
}

inline float uint_to_float(uint16_t x_int, float x_min, float x_max, int bits) {
  const float span = x_max - x_min;
  const float max_int = static_cast<float>((1u << bits) - 1u);
  return (static_cast<float>(x_int) / max_int) * span + x_min;
}

inline void pack_mit_cmd(float pos, float vel, float kp, float kd, float torque,
                         std::array<uint8_t, 8>& out) {
  const uint16_t p_int = float_to_uint(pos, kPosMin, kPosMax, kPosBits);
  const uint16_t v_int = float_to_uint(vel, kVelMin, kVelMax, kVelBits);
  const uint16_t kp_int = float_to_uint(kp, kKpMin, kKpMax, kKpBits);
  const uint16_t kd_int = float_to_uint(kd, kKdMin, kKdMax, kKdBits);
  const uint16_t t_int = float_to_uint(torque, kTorqueMin, kTorqueMax, kTorqueBits);

  out[0] = static_cast<uint8_t>((p_int >> 8) & 0xFFu);
  out[1] = static_cast<uint8_t>(p_int & 0xFFu);
  out[2] = static_cast<uint8_t>((v_int >> 4) & 0xFFu);
  out[3] = static_cast<uint8_t>(((v_int & 0x0Fu) << 4) | ((kp_int >> 8) & 0x0Fu));
  out[4] = static_cast<uint8_t>(kp_int & 0xFFu);
  out[5] = static_cast<uint8_t>((kd_int >> 4) & 0xFFu);
  out[6] = static_cast<uint8_t>(((kd_int & 0x0Fu) << 4) | ((t_int >> 8) & 0x0Fu));
  out[7] = static_cast<uint8_t>(t_int & 0xFFu);
}

inline MitCmdDecoded unpack_mit_cmd(const uint8_t* data) {
  const uint16_t p_int = static_cast<uint16_t>((static_cast<uint16_t>(data[0]) << 8) | data[1]);
  const uint16_t v_int = static_cast<uint16_t>((static_cast<uint16_t>(data[2]) << 4) | (data[3] >> 4));
  const uint16_t kp_int = static_cast<uint16_t>((static_cast<uint16_t>(data[3] & 0x0Fu) << 8) | data[4]);
  const uint16_t kd_int = static_cast<uint16_t>((static_cast<uint16_t>(data[5]) << 4) | (data[6] >> 4));
  const uint16_t t_int = static_cast<uint16_t>((static_cast<uint16_t>(data[6] & 0x0Fu) << 8) | data[7]);

  MitCmdDecoded cmd{};
  cmd.pos = uint_to_float(p_int, kPosMin, kPosMax, kPosBits);
  cmd.vel = uint_to_float(v_int, kVelMin, kVelMax, kVelBits);
  cmd.kp = uint_to_float(kp_int, kKpMin, kKpMax, kKpBits);
  cmd.kd = uint_to_float(kd_int, kKdMin, kKdMax, kKdBits);
  cmd.torque = uint_to_float(t_int, kTorqueMin, kTorqueMax, kTorqueBits);
  return cmd;
}

inline void pack_mit_feedback(uint8_t joint_id, uint8_t fault_code,
                              float pos, float vel, float torque,
                              std::array<uint8_t, 6>& out) {
  const uint16_t p_int = float_to_uint(pos, kPosMin, kPosMax, kPosBits);
  const uint16_t v_int = float_to_uint(vel, kVelMin, kVelMax, kVelBits);
  const uint16_t t_int = float_to_uint(torque, kTorqueMin, kTorqueMax, kTorqueBits);

  out[0] = static_cast<uint8_t>(((fault_code & 0x0Fu) << 4) | (joint_id & 0x0Fu));
  out[1] = static_cast<uint8_t>((p_int >> 8) & 0xFFu);
  out[2] = static_cast<uint8_t>(p_int & 0xFFu);
  out[3] = static_cast<uint8_t>((v_int >> 4) & 0xFFu);
  out[4] = static_cast<uint8_t>(((v_int & 0x0Fu) << 4) | ((t_int >> 8) & 0x0Fu));
  out[5] = static_cast<uint8_t>(t_int & 0xFFu);
}

inline MitFeedbackDecoded unpack_mit_feedback(const uint8_t* data) {
  const uint8_t joint_id = static_cast<uint8_t>(data[0] & 0x0Fu);
  const uint8_t fault_code = static_cast<uint8_t>((data[0] >> 4) & 0x0Fu);
  const uint16_t p_int = static_cast<uint16_t>((static_cast<uint16_t>(data[1]) << 8) | data[2]);
  const uint16_t v_int = static_cast<uint16_t>((static_cast<uint16_t>(data[3]) << 4) | (data[4] >> 4));
  const uint16_t t_int = static_cast<uint16_t>((static_cast<uint16_t>(data[4] & 0x0Fu) << 8) | data[5]);

  MitFeedbackDecoded fbk{};
  fbk.joint_id = joint_id;
  fbk.fault_code = fault_code;
  fbk.pos = uint_to_float(p_int, kPosMin, kPosMax, kPosBits);
  fbk.vel = uint_to_float(v_int, kVelMin, kVelMax, kVelBits);
  fbk.torque = uint_to_float(t_int, kTorqueMin, kTorqueMax, kTorqueBits);
  return fbk;
}

inline bool self_test_mit_protocol() {
  std::array<uint8_t, 8> cmd_buf{};
  pack_mit_cmd(1.2345f, -4.321f, 45.0f, 2.8f, -6.75f, cmd_buf);
  const MitCmdDecoded cmd = unpack_mit_cmd(cmd_buf.data());
  if (std::fabs(cmd.pos - 1.2345f) > 5e-4f ||
      std::fabs(cmd.vel - (-4.321f)) > 0.015f ||
      std::fabs(cmd.kp - 45.0f) > 0.15f ||
      std::fabs(cmd.kd - 2.8f) > 0.002f ||
      std::fabs(cmd.torque - (-6.75f)) > 0.01f) {
    return false;
  }

  std::array<uint8_t, 6> fbk_buf{};
  pack_mit_feedback(3, 2, -2.15f, 3.75f, 11.2f, fbk_buf);
  const MitFeedbackDecoded fbk = unpack_mit_feedback(fbk_buf.data());
  if (fbk.joint_id != 3 || fbk.fault_code != 2 ||
      std::fabs(fbk.pos - (-2.15f)) > 5e-4f ||
      std::fabs(fbk.vel - 3.75f) > 0.015f ||
      std::fabs(fbk.torque - 11.2f) > 0.01f) {
    return false;
  }
  return true;
}

}  // namespace mit
}  // namespace embodied
```

---

## 4. 完整源码：`include/robot_bus.hpp` 与 `src/socketcan_bus.cpp`

### `include/robot_bus.hpp`

请创建 `embodied-ctrl-vla-pro/include/robot_bus.hpp`：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "robot_types.hpp"

namespace embodied {

struct CanBusStats {
  uint64_t tx_frames = 0;
  uint64_t rx_frames = 0;
  uint64_t tx_errors = 0;
  uint64_t rx_errors = 0;
};

class IRobotBus {
 public:
  virtual ~IRobotBus() = default;

  virtual bool open(const std::string& ifname) = 0;
  virtual void close() = 0;
  virtual bool is_open() const = 0;

  virtual bool send_joint_cmd(uint8_t joint_id, float pos, float vel,
                              float kp, float kd, float torque) = 0;
  virtual bool send_all_cmds(const JointCommand& cmd) = 0;
  virtual int poll_joint_feedback(std::vector<JointFeedback>& out_fbks,
                                  int timeout_ms) = 0;

  virtual CanBusStats stats() const = 0;
};

class SocketCanBus final : public IRobotBus {
 public:
  SocketCanBus() = default;
  ~SocketCanBus() override;

  SocketCanBus(const SocketCanBus&) = delete;
  SocketCanBus& operator=(const SocketCanBus&) = delete;

  bool open(const std::string& ifname) override;
  void close() override;
  bool is_open() const override { return sock_fd_ >= 0; }

  bool send_joint_cmd(uint8_t joint_id, float pos, float vel,
                      float kp, float kd, float torque) override;
  bool send_all_cmds(const JointCommand& cmd) override;
  int poll_joint_feedback(std::vector<JointFeedback>& out_fbks,
                          int timeout_ms) override;

  CanBusStats stats() const override { return stats_; }

 private:
  int sock_fd_ = -1;
  std::string ifname_;
  CanBusStats stats_{};
};

}  // namespace embodied
```

### `src/socketcan_bus.cpp`

请创建 `embodied-ctrl-vla-pro/src/socketcan_bus.cpp`：

```cpp
#include "robot_bus.hpp"

#include <array>
#include <cerrno>
#include <cstring>
#include <iostream>

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include "mit_protocol.hpp"

namespace embodied {

SocketCanBus::~SocketCanBus() {
  close();
}

bool SocketCanBus::open(const std::string& ifname) {
  close();

  const int fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd < 0) {
    std::cerr << "[SocketCanBus] socket(PF_CAN) failed: " << std::strerror(errno) << "\n";
    return false;
  }

  // 内核态硬件过滤：仅接收 0x201..0x206 反馈帧，彻底屏蔽下行指令回环
  std::array<struct can_filter, kNumJoints> filters{};
  for (int j = 0; j < kNumJoints; ++j) {
    filters[j].can_id = kCanFbkBaseId + static_cast<uint32_t>(j);
    filters[j].can_mask = CAN_SFF_MASK;
  }
  if (::setsockopt(fd, SOL_CAN_RAW, CAN_RAW_FILTER,
                   filters.data(), static_cast<socklen_t>(sizeof(filters))) < 0) {
    std::cerr << "[SocketCanBus] setsockopt(CAN_RAW_FILTER) failed: "
              << std::strerror(errno) << "\n";
    ::close(fd);
    return false;
  }

  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    std::cerr << "[SocketCanBus] fcntl(O_NONBLOCK) failed: " << std::strerror(errno) << "\n";
    ::close(fd);
    return false;
  }

  struct ifreq ifr {};
  std::strncpy(ifr.ifr_name, ifname.c_str(), IFNAMSIZ - 1);
  if (::ioctl(fd, SIOCGIFINDEX, &ifr) < 0) {
    std::cerr << "[SocketCanBus] ioctl(SIOCGIFINDEX) for '" << ifname
              << "' failed: " << std::strerror(errno)
              << " (Did you run ./tools/setup_vcan.sh?)\n";
    ::close(fd);
    return false;
  }

  struct sockaddr_can addr {};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::cerr << "[SocketCanBus] bind(" << ifname << ") failed: "
              << std::strerror(errno) << "\n";
    ::close(fd);
    return false;
  }

  sock_fd_ = fd;
  ifname_ = ifname;
  stats_ = CanBusStats{};
  return true;
}

void SocketCanBus::close() {
  if (sock_fd_ >= 0) {
    ::close(sock_fd_);
    sock_fd_ = -1;
  }
}

bool SocketCanBus::send_joint_cmd(uint8_t joint_id, float pos, float vel,
                                  float kp, float kd, float torque) {
  if (sock_fd_ < 0 || joint_id >= kNumJoints) {
    return false;
  }

  struct can_frame frame {};
  frame.can_id = kCanCmdBaseId + static_cast<uint32_t>(joint_id);
  frame.can_dlc = 8;

  std::array<uint8_t, 8> payload{};
  mit::pack_mit_cmd(pos, vel, kp, kd, torque, payload);
  std::memcpy(frame.data, payload.data(), 8);

  const ssize_t n = ::write(sock_fd_, &frame, sizeof(frame));
  if (n != static_cast<ssize_t>(sizeof(frame))) {
    ++stats_.tx_errors;
    return false;
  }
  ++stats_.tx_frames;
  return true;
}

bool SocketCanBus::send_all_cmds(const JointCommand& cmd) {
  bool all_ok = true;
  for (int j = 0; j < kNumJoints; ++j) {
    const bool ok = send_joint_cmd(static_cast<uint8_t>(j),
                                   cmd.q_des[j], cmd.dq_des[j],
                                   cmd.kp[j], cmd.kd[j], cmd.tau_ff[j]);
    if (!ok) {
      all_ok = false;
    }
  }
  return all_ok;
}

int SocketCanBus::poll_joint_feedback(std::vector<JointFeedback>& out_fbks,
                                      int timeout_ms) {
  out_fbks.clear();
  if (sock_fd_ < 0) {
    return -1;
  }

  if (timeout_ms > 0) {
    struct pollfd pfd {};
    pfd.fd = sock_fd_;
    pfd.events = POLLIN;
    const int prc = ::poll(&pfd, 1, timeout_ms);
    if (prc <= 0) {
      return prc;
    }
  }

  constexpr int kMaxDrainFrames = 64;
  int received = 0;
  for (int i = 0; i < kMaxDrainFrames; ++i) {
    struct can_frame frame {};
    const ssize_t n = ::read(sock_fd_, &frame, sizeof(frame));
    if (n < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        break;
      }
      ++stats_.rx_errors;
      break;
    }
    if (n != static_cast<ssize_t>(sizeof(frame)) || frame.can_dlc < 6) {
      ++stats_.rx_errors;
      continue;
    }

    const mit::MitFeedbackDecoded decoded = mit::unpack_mit_feedback(frame.data);
    if (decoded.joint_id >= kNumJoints) {
      ++stats_.rx_errors;
      continue;
    }

    JointFeedback fbk{};
    fbk.joint_id = decoded.joint_id;
    fbk.fault_code = decoded.fault_code;
    fbk.pos = decoded.pos;
    fbk.vel = decoded.vel;
    fbk.torque = decoded.torque;
    fbk.rx_ts_ns = now_ns();

    out_fbks.push_back(fbk);
    ++stats_.rx_frames;
    ++received;
  }
  return received;
}

}  // namespace embodied
```

---

## 5. 新增完整 MJCF 物理模型：`models/arm_6dof.xml`

该 MJCF 文件使用 **1 kHz 半隐式欧拉积分**（`timestep="0.001"`, `integrator="implicitfast"`），每个 `<joint>` 的 `range`、`axis`、`pos` 与 `<inertial>` 质心/质量均与 Step 3 `src/kinematics_ik.cpp` 精确对齐，每个 `<motor>` 的 `ctrlrange` 精确匹配 MIT 协议力矩量程 `[-18, 18] N·m`（详见 [MuJoCo 纯 CPU 物理仿真](/embodied/tutorials/10-mujoco-cpu-physics-simulation)）。

请创建 `embodied-ctrl-vla-pro/models/arm_6dof.xml`：

```xml
<mujoco model="embodied_ctrl_vla_pro_6dof">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>

  <default>
    <joint limited="true" damping="0.18" armature="0.03" frictionloss="0.02"/>
    <geom contype="1" conaffinity="1" rgba="0.22 0.45 0.72 1"/>
    <motor ctrllimited="true" ctrlrange="-18 18"/>
  </default>

  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512"
             rgb1="0.88 0.90 0.92" rgb2="0.78 0.81 0.85"/>
    <material name="floor_mat" texture="grid" texrepeat="8 8" reflectance="0.1"/>
    <material name="dark_metal" rgba="0.20 0.22 0.26 1"/>
    <material name="accent_orange" rgba="0.90 0.42 0.14 1"/>
  </asset>

  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.9 0.9 0.9"/>
    <geom name="floor" type="plane" size="2.0 2.0 0.05" material="floor_mat"/>

    <!-- 基座固定在世界原点，高度 0.12 m -->
    <body name="base_link" pos="0 0 0">
      <geom name="base_pedestal" type="cylinder" size="0.09 0.06" pos="0 0 0.06" material="dark_metal"/>

      <!-- Joint 1: 基座旋转 Yaw (+Z) -->
      <body name="link1" pos="0 0 0.12">
        <inertial pos="0 0 0.04" mass="0.90" diaginertia="0.0045 0.0045 0.0038"/>
        <joint name="j1" type="hinge" axis="0 0 1" range="-2.6 2.6" damping="0.35" armature="0.06"/>
        <geom name="geom_link1" type="cylinder" size="0.055 0.04" pos="0 0 0.04" rgba="0.28 0.32 0.38 1"/>

        <!-- Joint 2: 肩部俯仰 Pitch (+Y) -->
        <body name="link2" pos="0 0 0.08">
          <inertial pos="0 0 0.14" mass="0.95" diaginertia="0.0085 0.0085 0.0022"/>
          <joint name="j2" type="hinge" axis="0 1 0" range="-2.2 2.2" damping="0.40" armature="0.08"/>
          <geom name="geom_link2" type="capsule" fromto="0 0 0 0 0 0.28" size="0.036"/>

          <!-- Joint 3: 肘部俯仰 Pitch (+Y) -->
          <body name="link3" pos="0 0 0.28">
            <inertial pos="0 0 0.12" mass="0.65" diaginertia="0.0052 0.0052 0.0014"/>
            <joint name="j3" type="hinge" axis="0 1 0" range="-2.5 2.5" damping="0.30" armature="0.06"/>
            <geom name="geom_link3" type="capsule" fromto="0 0 0 0 0 0.24" size="0.030" material="dark_metal"/>

            <!-- Joint 4: 腕部滚转 Roll (+Z) -->
            <body name="link4" pos="0 0 0.24">
              <inertial pos="0 0 0.045" mass="0.32" diaginertia="0.0012 0.0012 0.0006"/>
              <joint name="j4" type="hinge" axis="0 0 1" range="-2.8 2.8" damping="0.18" armature="0.03"/>
              <geom name="geom_link4" type="capsule" fromto="0 0 0 0 0 0.09" size="0.024"/>

              <!-- Joint 5: 腕部俯仰 Pitch (+Y) -->
              <body name="link5" pos="0 0 0.09">
                <inertial pos="0 0 0.04" mass="0.24" diaginertia="0.0008 0.0008 0.0004"/>
                <joint name="j5" type="hinge" axis="0 1 0" range="-2.4 2.4" damping="0.15" armature="0.025"/>
                <geom name="geom_link5" type="capsule" fromto="0 0 0 0 0 0.08" size="0.021" material="dark_metal"/>

                <!-- Joint 6: 法兰滚转 Roll (+Z) -->
                <body name="link6" pos="0 0 0.08">
                  <inertial pos="0 0 0.025" mass="0.16" diaginertia="0.0004 0.0004 0.0003"/>
                  <joint name="j6" type="hinge" axis="0 0 1" range="-3.0 3.0" damping="0.12" armature="0.02"/>
                  <geom name="geom_link6" type="cylinder" size="0.024 0.025" pos="0 0 0.025" material="accent_orange"/>
                  <site name="ee_site" pos="0 0 0.05" size="0.015" rgba="0.95 0.15 0.15 1"/>
                </body>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <motor name="act_j1" joint="j1" gear="1"/>
    <motor name="act_j2" joint="j2" gear="1"/>
    <motor name="act_j3" joint="j3" gear="1"/>
    <motor name="act_j4" joint="j4" gear="1"/>
    <motor name="act_j5" joint="j5" gear="1"/>
    <motor name="act_j6" joint="j6" gear="1"/>
  </actuator>
</mujoco>
```

---

## 6. 新增双后端 1 kHz 物理仿真伺服节点：`src/mujoco_can_plant.cpp`

本文件同时支撑两种零摩擦工作模式：
- **模式 A（`-DUSE_MUJOCO=ON`）**：加载 `models/arm_6dof.xml` 驱动真实 **`MuJoCo 4.2.0` C SDK `mj_step`**（完整多体惯性耦合、科氏力/离心力与重力场；2026-12-16 发布的 `4.2.0` 在 `4.0.0` MuJoCo Studio 与 `4.1.0` 可移植 SIMD ~1.4× CPU 加速基础上新增 `mjENBL_PRIMALNOSLIP`，而本项目使用的标准 C API `mj_loadXML` / `mj_makeData` / `mj_step` / `mj_forward` 保持完全兼容）；
- **模式 B（`-DUSE_MUJOCO=OFF`，默认零依赖）**：无缝回退到解析 6-DOF 二阶动力学，并直接复用 Step 3 的 `kinematics::gravity_torque(q)` 施加真实重力载荷——保证无论是否安装 MuJoCo，重力前馈 A/B 对比实验都具有完全一致的物理真实性！

::: tip `MuJoCo 4.x` `mj_loadXML` 排查提示
若从旧版 `3.x` 升级至 **`mujoco-4.2.0`** 后出现加载或链接报错，优先核查三项：1. `MUJOCO_ROOT/include/mujoco/mujoco.h` 与 `MUJOCO_ROOT/lib/libmujoco.so` 是否来自同一版本压缩包（可用 `ldd build_mj/mujoco_can_plant` 确认 RPATH）；2. 启动日志打印的 `mj_versionString()` 是否为 `4.2.0`；3. `mj_loadXML` 第二参数传 `nullptr` 时依赖进程工作目录解析相对资源，建议始终传入有效路径并检查 `mj_err` 错误缓冲区文本。
:::

请创建 `embodied-ctrl-vla-pro/src/mujoco_can_plant.cpp`：

```cpp
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

#include <fcntl.h>
#include <linux/can.h>
#include <linux/can/raw.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifdef USE_MUJOCO
#include <mujoco/mujoco.h>
#endif

#include "kinematics_ik.hpp"
#include "mit_protocol.hpp"
#include "robot_types.hpp"

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
  g_running.store(false, std::memory_order_relaxed);
}

struct PlantConfig {
  std::string iface = "vcan0";
  std::string mjcf_path = "models/arm_6dof.xml";
  int physics_hz = 1000;
  int feedback_hz = 500;
  std::array<float, embodied::kNumJoints> init_q{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  double inject_at_sec = -1.0;      // CAN 断联注入起始时刻 (秒，负数表示关闭)
  int inject_drop_ms = 0;           // CAN 断联持续时长 (ms)
  double inject_spike_sec = -1.0;   // 外部碰撞力矩尖峰起始时刻 (秒，负数表示关闭)
  float inject_spike_nm = 17.5f;    // 碰撞力矩幅值 (N*m)
  int inject_spike_joint = 2;       // 碰撞注入关节号 (0..5)
};

bool parse_csv_floats(const std::string& csv, std::array<float, embodied::kNumJoints>& out) {
  std::stringstream ss(csv);
  std::string token;
  int idx = 0;
  while (std::getline(ss, token, ',') && idx < embodied::kNumJoints) {
    try {
      out[static_cast<size_t>(idx++)] = std::stof(token);
    } catch (...) {
      return false;
    }
  }
  return idx == embodied::kNumJoints;
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --iface <name>            SocketCAN interface (default: vcan0)\n"
            << "  --mjcf <path>             MJCF model path when built with -DUSE_MUJOCO=ON\n"
            << "  --init-q <q0,..,q5>       Initial 6-DOF joint angles in rad\n"
            << "  --inject-at-sec <sec>     Start time to drop CAN feedback (default: off)\n"
            << "  --inject-drop-ms <ms>     Duration of CAN feedback blackout in ms\n"
            << "  --inject-spike-sec <sec>  Start time to inject collision torque spike\n"
            << "  --inject-spike-nm <nm>    Collision torque amplitude in N*m (default: 17.5)\n"
            << "  --inject-spike-joint <j>  Target joint index 0..5 for spike (default: 2)\n";
}

int open_plant_can_socket(const std::string& ifname) {
  const int fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd < 0) {
    std::cerr << "[Plant] socket(PF_CAN) failed: " << std::strerror(errno) << "\n";
    return -1;
  }

  // 本体仅接收主控下发的 0x101..0x106 控制帧
  std::array<struct can_filter, embodied::kNumJoints> filters{};
  for (int j = 0; j < embodied::kNumJoints; ++j) {
    filters[static_cast<size_t>(j)].can_id = embodied::kCanCmdBaseId + static_cast<uint32_t>(j);
    filters[static_cast<size_t>(j)].can_mask = CAN_SFF_MASK;
  }
  if (::setsockopt(fd, SOL_CAN_RAW, CAN_RAW_FILTER,
                   filters.data(), static_cast<socklen_t>(sizeof(filters))) < 0) {
    std::cerr << "[Plant] setsockopt(CAN_RAW_FILTER) failed: " << std::strerror(errno) << "\n";
    ::close(fd);
    return -1;
  }

  const int flags = ::fcntl(fd, F_GETFL, 0);
  if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
    std::cerr << "[Plant] fcntl(O_NONBLOCK) failed: " << std::strerror(errno) << "\n";
    ::close(fd);
    return -1;
  }

  struct ifreq ifr {};
  std::strncpy(ifr.ifr_name, ifname.c_str(), IFNAMSIZ - 1);
  if (::ioctl(fd, SIOCGIFINDEX, &ifr) < 0) {
    std::cerr << "[Plant] Interface '" << ifname << "' not found: "
              << std::strerror(errno) << "\n";
    ::close(fd);
    return -1;
  }

  struct sockaddr_can addr {};
  addr.can_family = AF_CAN;
  addr.can_ifindex = ifr.ifr_ifindex;
  if (::bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
    std::cerr << "[Plant] bind(" << ifname << ") failed: " << std::strerror(errno) << "\n";
    ::close(fd);
    return -1;
  }
  return fd;
}

void timespec_add_ns(struct timespec& ts, int64_t delta_ns) {
  ts.tv_nsec += delta_ns;
  while (ts.tv_nsec >= 1'000'000'000LL) {
    ts.tv_nsec -= 1'000'000'000LL;
    ts.tv_sec += 1;
  }
}

}  // namespace

int main(int argc, char** argv) {
  using namespace embodied;

  if (!mit::self_test_mit_protocol()) {
    std::cerr << "[Plant] FATAL: MIT protocol self-test failed!\n";
    return 1;
  }

  PlantConfig cfg{};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--iface" && i + 1 < argc) {
      cfg.iface = argv[++i];
    } else if (arg == "--mjcf" && i + 1 < argc) {
      cfg.mjcf_path = argv[++i];
    } else if (arg == "--init-q" && i + 1 < argc) {
      if (!parse_csv_floats(argv[++i], cfg.init_q)) {
        std::cerr << "[Plant] Invalid --init-q format (need 6 comma-separated floats)\n";
        return 1;
      }
    } else if (arg == "--inject-at-sec" && i + 1 < argc) {
      cfg.inject_at_sec = std::stod(argv[++i]);
    } else if (arg == "--inject-drop-ms" && i + 1 < argc) {
      cfg.inject_drop_ms = std::stoi(argv[++i]);
    } else if (arg == "--inject-spike-sec" && i + 1 < argc) {
      cfg.inject_spike_sec = std::stod(argv[++i]);
    } else if (arg == "--inject-spike-nm" && i + 1 < argc) {
      cfg.inject_spike_nm = std::stof(argv[++i]);
    } else if (arg == "--inject-spike-joint" && i + 1 < argc) {
      cfg.inject_spike_joint = std::clamp(std::stoi(argv[++i]), 0, kNumJoints - 1);
    } else {
      std::cerr << "[Plant] Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  const int sock_fd = open_plant_can_socket(cfg.iface);
  if (sock_fd < 0) {
    return 1;
  }

#ifdef USE_MUJOCO
  char mj_err[1024] = {0};
  mjModel* mj_model = mj_loadXML(cfg.mjcf_path.c_str(), nullptr, mj_err, sizeof(mj_err));
  if (!mj_model) {
    std::cerr << "[Plant] FATAL: mj_loadXML('" << cfg.mjcf_path
              << "') failed: " << mj_err << "\n";
    ::close(sock_fd);
    return 1;
  }
  mjData* mj_data = mj_makeData(mj_model);
  if (!mj_data || mj_model->nq < kNumJoints || mj_model->nu < kNumJoints) {
    std::cerr << "[Plant] FATAL: Invalid MJCF model (expected nq>=6, nu>=6).\n";
    if (mj_data) mj_deleteData(mj_data);
    mj_deleteModel(mj_model);
    ::close(sock_fd);
    return 1;
  }
  mj_model->opt.timestep = 1.0 / static_cast<double>(cfg.physics_hz);
  for (int j = 0; j < kNumJoints; ++j) {
    mj_data->qpos[j] = static_cast<mjtNum>(cfg.init_q[static_cast<size_t>(j)]);
    mj_data->qvel[j] = 0.0;
  }
  mj_forward(mj_model, mj_data);
  std::cout << "[Plant] Backend: MuJoCo C SDK " << mj_versionString()
            << " (4.2.0-ready) | MJCF='" << cfg.mjcf_path << "'\n";
#else
  // 解析回退动力学：有效关节惯量与粘性阻尼，并施加与 kinematics_ik 同源的真实重力载荷
  const std::array<float, kNumJoints> inertia{0.18f, 0.22f, 0.14f, 0.06f, 0.05f, 0.03f};
  const std::array<float, kNumJoints> friction{0.35f, 0.40f, 0.30f, 0.18f, 0.15f, 0.12f};
  const std::array<float, kNumJoints> q_lim_min{-2.6f, -2.2f, -2.5f, -2.8f, -2.4f, -3.0f};
  const std::array<float, kNumJoints> q_lim_max{ 2.6f,  2.2f,  2.5f,  2.8f,  2.4f,  3.0f};
  std::cout << "[Plant] Backend: Analytical 6-DOF Dynamics + Gravity (build with -DUSE_MUJOCO=ON for real MuJoCo)\n";
#endif

  std::array<float, kNumJoints> q = cfg.init_q;
  std::array<float, kNumJoints> dq{};
  std::array<float, kNumJoints> tau_meas{};
  std::array<mit::MitCmdDecoded, kNumJoints> active_cmd{};
  std::array<int64_t, kNumJoints> last_cmd_ns{};

  const int64_t period_ns = 1'000'000'000LL / cfg.physics_hz;
  const float dt = 1.0f / static_cast<float>(cfg.physics_hz);
  const int fbk_div = std::max(1, cfg.physics_hz / cfg.feedback_hz);

  std::cout << "[Plant] Ready on '" << cfg.iface << "' (" << cfg.physics_hz
            << " Hz physics, " << cfg.feedback_hz << " Hz feedback)\n";
  if (cfg.inject_at_sec >= 0.0 && cfg.inject_drop_ms > 0) {
    std::cout << "[Plant] Fault Injection ARMED: CAN blackout "
              << cfg.inject_drop_ms << " ms at t=" << cfg.inject_at_sec << "s\n";
  }
  if (cfg.inject_spike_sec >= 0.0) {
    std::cout << "[Plant] Fault Injection ARMED: Collision spike "
              << cfg.inject_spike_nm << " N*m on joint[" << cfg.inject_spike_joint
              << "] at t=" << cfg.inject_spike_sec << "s\n";
  }

  struct timespec next_tick {};
  ::clock_gettime(CLOCK_MONOTONIC, &next_tick);

  int64_t mission_start_ns = 0;
  uint64_t tick = 0;
  uint64_t rx_cmds = 0;
  uint64_t tx_fbks = 0;

  while (g_running.load(std::memory_order_relaxed)) {
    timespec_add_ns(next_tick, period_ns);
    ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_tick, nullptr);

    const int64_t t_now = now_ns();

    // 1. 排空下行 MIT 控制帧 (0x101..0x106)
    for (int k = 0; k < 64; ++k) {
      struct can_frame frame {};
      const ssize_t n = ::read(sock_fd, &frame, sizeof(frame));
      if (n < 0) {
        break;
      }
      if (n == static_cast<ssize_t>(sizeof(frame)) && frame.can_dlc == 8) {
        const uint32_t can_id = frame.can_id & CAN_SFF_MASK;
        if (can_id >= kCanCmdBaseId && can_id < kCanCmdBaseId + kNumJoints) {
          const int j = static_cast<int>(can_id - kCanCmdBaseId);
          active_cmd[static_cast<size_t>(j)] = mit::unpack_mit_cmd(frame.data);
          last_cmd_ns[static_cast<size_t>(j)] = t_now;
          ++rx_cmds;
          if (mission_start_ns == 0) {
            mission_start_ns = t_now;
            std::cout << "[Plant] First controller command received! Mission timer started.\n";
          }
        }
      }
    }

    const double mission_sec =
        (mission_start_ns > 0) ? (static_cast<double>(t_now - mission_start_ns) * 1e-9) : -1.0;

    const bool drop_active =
        (mission_sec >= 0.0 && cfg.inject_at_sec >= 0.0 && cfg.inject_drop_ms > 0 &&
         mission_sec >= cfg.inject_at_sec &&
         mission_sec < cfg.inject_at_sec + static_cast<double>(cfg.inject_drop_ms) * 1e-3);

    const bool spike_active =
        (mission_sec >= 0.0 && cfg.inject_spike_sec >= 0.0 &&
         mission_sec >= cfg.inject_spike_sec &&
         mission_sec < cfg.inject_spike_sec + 0.12);

    // 2. 计算 6 轴电机输出力矩（含主控断联 > 100ms 驱动器本地被动阻尼）
    std::array<float, kNumJoints> tau_motor{};
    std::array<float, kNumJoints> tau_ext{};
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      const bool cmd_fresh = (last_cmd_ns[idx] > 0) && ((t_now - last_cmd_ns[idx]) <= 100'000'000LL);
      if (cmd_fresh) {
        const auto& c = active_cmd[idx];
        tau_motor[idx] = c.kp * (c.pos - q[idx]) + c.kd * (c.vel - dq[idx]) + c.torque;
      } else {
        tau_motor[idx] = -1.5f * dq[idx];
      }
      tau_motor[idx] = std::clamp(tau_motor[idx], mit::kTorqueMin, mit::kTorqueMax);
      tau_ext[idx] = (spike_active && j == cfg.inject_spike_joint) ? cfg.inject_spike_nm : 0.0f;
      tau_meas[idx] = std::clamp(tau_motor[idx] + tau_ext[idx], mit::kTorqueMin, mit::kTorqueMax);
    }

    // 3. 单步物理积分 (1 kHz)
#ifdef USE_MUJOCO
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      mj_data->ctrl[j] = static_cast<mjtNum>(tau_motor[idx]);
      mj_data->qfrc_applied[j] = static_cast<mjtNum>(-tau_ext[idx]);
    }
    mj_step(mj_model, mj_data);
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      q[idx] = static_cast<float>(mj_data->qpos[j]);
      dq[idx] = static_cast<float>(mj_data->qvel[j]);
    }
#else
    // tau_g_hold 为平衡重力所需电机前馈力矩 -> 重力本身对关节施加的力矩为 -tau_g_hold
    const auto tau_g_hold = kinematics::gravity_torque(q);
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      const float tau_net = tau_motor[idx] - tau_g_hold[idx] - friction[idx] * dq[idx] - tau_ext[idx];
      const float acc = tau_net / inertia[idx];
      dq[idx] = std::clamp(dq[idx] + acc * dt, -15.0f, 15.0f);
      q[idx] += dq[idx] * dt;
      if (q[idx] > q_lim_max[idx]) {
        q[idx] = q_lim_max[idx];
        dq[idx] = std::min(0.0f, -0.2f * dq[idx]);
      } else if (q[idx] < q_lim_min[idx]) {
        q[idx] = q_lim_min[idx];
        dq[idx] = std::max(0.0f, -0.2f * dq[idx]);
      }
    }
#endif

    // 4. 500 Hz 上行反馈帧 (0x201..0x206)
    if ((tick % static_cast<uint64_t>(fbk_div)) == 0 && !drop_active) {
      for (int j = 0; j < kNumJoints; ++j) {
        const size_t idx = static_cast<size_t>(j);
        struct can_frame frame {};
        frame.can_id = kCanFbkBaseId + static_cast<uint32_t>(j);
        frame.can_dlc = 6;
        std::array<uint8_t, 6> payload{};
        mit::pack_mit_feedback(static_cast<uint8_t>(j), 0, q[idx], dq[idx], tau_meas[idx], payload);
        std::memcpy(frame.data, payload.data(), 6);
        if (::write(sock_fd, &frame, sizeof(frame)) == static_cast<ssize_t>(sizeof(frame))) {
          ++tx_fbks;
        }
      }
    }

    if (tick > 0 && (tick % static_cast<uint64_t>(cfg.physics_hz)) == 0) {
      std::cout << std::fixed << std::setprecision(3)
                << "[Plant t=" << (mission_sec >= 0.0 ? mission_sec : 0.0)
                << "s] q=[" << q[0] << ", " << q[1] << ", " << q[2] << ", "
                << q[3] << ", " << q[4] << ", " << q[5] << "]"
                << " | rx_cmd=" << rx_cmds << " tx_fbk=" << tx_fbks
                << (drop_active ? " [CAN_BLACKOUT]" : "")
                << (spike_active ? " [COLLISION_SPIKE]" : "") << "\n";
    }

    ++tick;
  }

#ifdef USE_MUJOCO
  mj_deleteData(mj_data);
  mj_deleteModel(mj_model);
#endif
  ::close(sock_fd);
  std::cout << "[Plant] Shutdown cleanly. Total rx_cmd=" << rx_cmds
            << ", tx_fbk=" << tx_fbks << "\n";
  return 0;
}
```

---

## 7. 本步设计核验清单

- `models/arm_6dof.xml` 质量/质心/关节轴与 Step 3 `kinematics_ik.cpp` 参数 100% 对齐；
- `mujoco_can_plant.cpp` 通过 `#ifdef USE_MUJOCO` 实现**零改动切换真实 `MuJoCo 4.2.0` C SDK 与解析重力动力学**；
- 控制器仅订阅 `0x201..0x206`，仿真本体仅订阅 `0x101..0x106`，双向内核过滤零回环干扰。

接下来进入 **[Step 3：C++17 FK / DLS 抗奇异逆运动学、重力前馈补偿与零分配 VLA 推理核 →](/embodied/project/step3-kinematics-gravity-and-vla)**。
