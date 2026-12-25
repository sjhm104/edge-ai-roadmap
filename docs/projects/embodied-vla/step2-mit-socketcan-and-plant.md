---
title: Step 2：MIT 协议 8 字节位域编解码、SocketCAN 总线驱动与 6 轴虚拟伺服本体
description: 100% 完整 C++17 源码：全局共享类型与单调时钟 robot_types.hpp、MIT 电机 8 字节紧凑位域协议 mit_protocol.hpp、非阻塞 Linux SocketCAN 驱动 socketcan_bus.cpp，以及带二阶动力学与双故障注入的 1kHz 6 轴虚拟伺服本体 sim_motor_plant.cpp。
---

# Step 2：MIT 协议 8 字节位域编解码、SocketCAN 总线驱动与 6 轴虚拟伺服本体

> **本步目标**：把通信协议与底层 C/C++ 工程优势直接平移到机器人伺服控制层——交付 5 个零省略核心文件：
> 1. `include/robot_types.hpp`：统一全链路结构体、CAN ID 映射表、安全边界常量与基于 `CLOCK_MONOTONIC` 的纳秒时钟；
> 2. `include/mit_protocol.hpp`：逐位精确的 **MIT 电机控制协议**（8 字节指令帧 + 6 字节反馈帧）无损编解码与自检断言；
> 3. `include/robot_bus.hpp` 与 `src/socketcan_bus.cpp`：面向 500 Hz 硬实时环路的 RAII 非阻塞 Linux `PF_CAN` 驱动（内核硬件过滤器隔离自发回环帧，热路径零堆分配）；
> 4. `src/sim_motor_plant.cpp`：独立可运行的 **1 kHz 6 轴二阶动力学虚拟伺服本体**，支持命令行实时注入 **CAN 断联丢包** 与 **外部碰撞力矩尖峰**，让你用 `candump vcan0` 实时抓包观摩完整物理闭环。

---

## 1. MIT 电机协议 8 字节紧凑位域设计

以 MIT Mini Cheetah、达妙（DM-J4310）、小米 CyberGear 为代表的准直驱机器人关节电机，为了在 1 Mbps 经典 CAN 单帧（最大 8 字节）内同时下发 **位置、速度、刚度、阻尼、前馈力矩** 5 个浮点控制量，采用了极度紧凑的 **16 + 12 + 12 + 12 + 12 = 64 bit（恰好 8 字节）大端位域封包**：

### 下行控制帧（主控 → 伺服，CAN ID `0x101..0x106`，长度 8 字节）

| 字段 | 位宽 | 物理量程 | 字节与位分布（MSB-first） |
| :--- | :---: | :--- | :--- |
| `p_des`（目标位置） | `16 bit` | `[-12.5, +12.5] rad` | `buf[0] = p[15:8]`, `buf[1] = p[7:0]` |
| `v_des`（目标速度） | `12 bit` | `[-30.0, +30.0] rad/s` | `buf[2] = v[11:4]`, `buf[3][7:4] = v[3:0]` |
| `kp`（位置刚度） | `12 bit` | `[0.0, 500.0] N·m/rad` | `buf[3][3:0] = kp[11:8]`, `buf[4] = kp[7:0]` |
| `kd`（速度阻尼） | `12 bit` | `[0.0, 5.0] N·m·s/rad` | `buf[5] = kd[11:4]`, `buf[6][7:4] = kd[3:0]` |
| `t_ff`（前馈力矩） | `12 bit` | `[-18.0, +18.0] N·m` | `buf[6][3:0] = t[11:8]`, `buf[7] = t[7:0]` |

### 上行反馈帧（伺服 → 主控，CAN ID `0x201..0x206`，长度 6 字节）

| 字段 | 位宽 | 说明 | 字节与位分布 |
| :--- | :---: | :--- | :--- |
| `fault_code` / `joint_id` | `4 + 4 bit` | 高 4 位故障码（`0=OK`），低 4 位关节号（`0..5`） | `buf[0] = (fault << 4) | (id & 0x0F)` |
| `p_act`（实际位置） | `16 bit` | `[-12.5, +12.5] rad` | `buf[1] = p[15:8]`, `buf[2] = p[7:0]` |
| `v_act`（实际速度） | `12 bit` | `[-30.0, +30.0] rad/s` | `buf[3] = v[11:4]`, `buf[4][7:4] = v[3:0]` |
| `t_act`（实测力矩） | `12 bit` | `[-18.0, +18.0] N·m` | `buf[4][3:0] = t[11:8]`, `buf[5] = t[7:0]` |

---

## 2. 完整源码：`include/robot_types.hpp`

请创建 `embodied-vla/include/robot_types.hpp`（注意：在 Linux 下直接使用 `clock_gettime(CLOCK_MONOTONIC)`，确保与 Step 4 的 `clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, ...)` 共享完全一致的时钟纪元）：

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <string>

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
  int64_t obs_ts_ns = 0;      // 采样观测时间戳 t0（用于延迟补偿插值）
  int64_t publish_ts_ns = 0;  // 推理结束并写入缓冲时间戳
  double infer_ms = 0.0;      // ONNX Runtime 单次前向耗时
  std::array<float, kNumJoints> q_obs{};  // t0 时刻的关节角锚点（保证 [0, 50ms] 零跳变连续插值）
  std::array<std::array<float, kNumJoints>, kChunkHorizon> q_targets{};
  bool valid = false;
};

enum class SafetyState : uint8_t {
  INIT = 0,
  READY = 1,
  ACTIVE = 2,
  DAMPING_SAFE = 3,
  ESTOP_LATCHED = 4
};

inline const char* safety_state_name(SafetyState s) {
  switch (s) {
    case SafetyState::INIT:          return "INIT";
    case SafetyState::READY:         return "READY";
    case SafetyState::ACTIVE:        return "ACTIVE";
    case SafetyState::DAMPING_SAFE:  return "DAMPING_SAFE";
    case SafetyState::ESTOP_LATCHED: return "ESTOP_LATCHED";
  }
  return "UNKNOWN";
}

struct SafetyLimits {
  std::array<float, kNumJoints> q_min{-2.6f, -2.2f, -2.5f, -2.8f, -2.4f, -3.0f};
  std::array<float, kNumJoints> q_max{ 2.6f,  2.2f,  2.5f,  2.8f,  2.4f,  3.0f};
  float max_vel_rad_s = 6.0f;                 // 速度指令安全上限 (rad/s)
  float max_torque_nm = 14.0f;                // 前馈力矩安全限幅 (N*m)
  float collision_torque_nm = 16.0f;          // 反馈力矩碰撞检测阈值 (N*m)
  float max_step_delta_rad = 0.020f;          // 2ms 单拍最大位置斜率 (等效 10 rad/s)
  float active_kp = 45.0f;                    // ACTIVE 正常位置刚度
  float active_kd = 2.8f;                     // ACTIVE 正常速度阻尼
  float damping_kd = 3.5f;                    // DAMPING_SAFE 纯阻尼卸荷系数
  int64_t policy_timeout_ns = 150'000'000LL;  // VLA 推理看门狗阈值：150 ms
  int64_t can_timeout_ns = 20'000'000LL;      // CAN 反馈看门狗阈值：20 ms
};

struct TelemetryMetrics {
  uint64_t rt_ticks = 0;
  uint64_t policy_runs = 0;
  uint64_t can_tx_frames = 0;
  uint64_t can_rx_frames = 0;
  uint64_t watchdog_triggers = 0;
  uint64_t estop_triggers = 0;
  double loop_jitter_p50_us = 0.0;
  double loop_jitter_p95_us = 0.0;
  double loop_jitter_p99_us = 0.0;
  double loop_jitter_max_us = 0.0;
  double vla_infer_p50_ms = 0.0;
  double vla_infer_p99_ms = 0.0;
  double tracking_rmse_rad = 0.0;
  double final_max_err_rad = 0.0;
  SafetyState final_state = SafetyState::INIT;
};

}  // namespace embodied
```

---

## 3. 完整源码：`include/mit_protocol.hpp`

请创建 `embodied-vla/include/mit_protocol.hpp`（包含四舍五入无偏量化 `std::lround`、编解码全实现与启动自检函数 `self_test_mit_protocol()`）：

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
  return static_cast<uint16_t>(std::clamp<long>(rounded, 0L, static_cast<long>((1u << bits) - 1u)));
}

inline float uint_to_float(uint16_t x_int, float x_min, float x_max, int bits) {
  const float span = x_max - x_min;
  const float max_int = static_cast<float>((1u << bits) - 1u);
  return (static_cast<float>(x_int) / max_int) * span + x_min;
}

// 打包 8 字节 MIT 伺服控制帧（16b pos | 12b vel | 12b kp | 12b kd | 12b torque）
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

// 打包 6 字节 MIT 伺服反馈帧（4b fault | 4b id | 16b pos | 12b vel | 12b torque）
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

// 启动自检：验证位域打包/解包误差严格低于单比特量化分辨率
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

抽象出 `IRobotBus` 接口后，未来从 `vcan0` 切换到物理 USB-CAN（`can0`）甚至 EtherCAT / RS485 驱动时，上层 500 Hz 实时闭环与安全状态机一行代码都无需改动。

### `include/robot_bus.hpp`

请创建 `embodied-vla/include/robot_bus.hpp`：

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

  // 轮询并排空接收队列中的反馈帧（timeout_ms = 0 表示完全非阻塞）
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

请创建 `embodied-vla/src/socketcan_bus.cpp`：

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

  // 在内核态仅放行伺服反馈 ID（0x201..0x206），避免控制器唤醒处理无关帧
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

  // 设为非阻塞模式，保证 500Hz 实时线程绝不在 read/write 上卡死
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

  // 每次调用最多排空 64 帧，既防止缓冲区积压陈旧数据，又给实时拍耗时设硬上限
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

## 5. 完整源码：6 轴二阶动力学虚拟伺服本体 `src/sim_motor_plant.cpp`

`sim_motor_plant` 是一个独立的物理仿真进程，它在 1 kHz 周期内执行半隐式欧拉积分：

$$\tau_{\text{ctrl}, j} = \text{clip}\!\left(K_{p,j}(p_{\text{des},j} - q_j) + K_{d,j}(v_{\text{des},j} - \dot{q}_j) + \tau_{\text{ff},j},\; -18,\; +18\right)$$

$$a_j = \frac{\tau_{\text{ctrl}, j} - b_j \dot{q}_j - \tau_{\text{ext}, j}}{I_j}, \quad \dot{q}_j \leftarrow \dot{q}_j + a_j \Delta t, \quad q_j \leftarrow q_j + \dot{q}_j \Delta t$$

并且原生支持两大**故障注入命令行开关**：
- `--inject-at-sec <T> --inject-drop-ms <D>`：在运行到 `T` 秒时暂停发送 CAN 反馈帧 `D` 毫秒，用于实测控制器的 **20 ms CAN 看门狗自动切入 `DAMPING_SAFE` 与平滑恢复**；
- `--inject-spike-sec <T> --inject-spike-nm <N>`：在 `T` 秒时对 2 号关节施加外部碰撞力矩尖峰（默认 `17.5 N·m`），用于实测控制器的 **碰撞急停锁死 `ESTOP_LATCHED`**！

请创建 `embodied-vla/src/sim_motor_plant.cpp`：

```cpp
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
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

#include "mit_protocol.hpp"
#include "robot_types.hpp"

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
  g_running.store(false, std::memory_order_relaxed);
}

struct PlantConfig {
  std::string iface = "vcan0";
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
      out[idx++] = std::stof(token);
    } catch (...) {
      return false;
    }
  }
  return idx == embodied::kNumJoints;
}

void print_usage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "  --iface <name>            SocketCAN interface (default: vcan0)\n"
            << "  --init-q <q0,..,q5>       Initial 6-DOF joint angles in rad\n"
            << "  --inject-at-sec <sec>     Start time to drop CAN feedback (default: off)\n"
            << "  --inject-drop-ms <ms>     Duration of CAN feedback blackout in ms\n"
            << "  --inject-spike-sec <sec>  Start time to inject collision torque spike\n"
            << "  --inject-spike-nm <nm>    Collision torque amplitude in N*m (default: 17.5)\n";
}

int open_plant_can_socket(const std::string& ifname) {
  const int fd = ::socket(PF_CAN, SOCK_RAW, CAN_RAW);
  if (fd < 0) {
    std::cerr << "[Plant] socket(PF_CAN) failed: " << std::strerror(errno) << "\n";
    return -1;
  }

  // 伺服本体仅监听主控下发的 0x101..0x106 命令帧
  std::array<struct can_filter, embodied::kNumJoints> filters{};
  for (int j = 0; j < embodied::kNumJoints; ++j) {
    filters[j].can_id = embodied::kCanCmdBaseId + static_cast<uint32_t>(j);
    filters[j].can_mask = CAN_SFF_MASK;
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

  // 6 轴物理惯量 (kg*m^2) 与粘性阻尼 (N*m*s/rad)：肩/肘大惯量，腕部小惯量
  const std::array<float, kNumJoints> inertia{0.18f, 0.22f, 0.16f, 0.08f, 0.06f, 0.04f};
  const std::array<float, kNumJoints> friction{0.35f, 0.40f, 0.30f, 0.18f, 0.15f, 0.12f};

  std::array<float, kNumJoints> q = cfg.init_q;
  std::array<float, kNumJoints> dq{};
  std::array<float, kNumJoints> tau_meas{};
  std::array<mit::MitCmdDecoded, kNumJoints> active_cmd{};
  std::array<int64_t, kNumJoints> last_cmd_ns{};

  const int64_t period_ns = 1'000'000'000LL / cfg.physics_hz;
  const float dt = 1.0f / static_cast<float>(cfg.physics_hz);
  const int fbk_div = std::max(1, cfg.physics_hz / cfg.feedback_hz);

  std::cout << "[Plant] 6-DOF Virtual Servo Plant started on '" << cfg.iface
            << "' (" << cfg.physics_hz << " Hz physics, " << cfg.feedback_hz << " Hz feedback)\n";
  if (cfg.inject_at_sec >= 0.0 && cfg.inject_drop_ms > 0) {
    std::cout << "[Plant] Fault Injection ARMED: CAN feedback blackout "
              << cfg.inject_drop_ms << " ms at t=" << cfg.inject_at_sec << "s\n";
  }
  if (cfg.inject_spike_sec >= 0.0) {
    std::cout << "[Plant] Fault Injection ARMED: Collision torque "
              << cfg.inject_spike_nm << " N*m on joint[" << cfg.inject_spike_joint
              << "] at t=" << cfg.inject_spike_sec << "s\n";
  }

  struct timespec next_tick {};
  ::clock_gettime(CLOCK_MONOTONIC, &next_tick);

  // 计时基准：从收到第一帧控制命令后开始计算故障注入时间，方便多终端先后启动
  int64_t mission_start_ns = 0;
  uint64_t tick = 0;
  uint64_t rx_cmds = 0;
  uint64_t tx_fbks = 0;

  while (g_running.load(std::memory_order_relaxed)) {
    timespec_add_ns(next_tick, period_ns);
    ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_tick, nullptr);

    const int64_t t_now = now_ns();

    // 1. 排空本周期所有下行 MIT 控制帧（0x101..0x106）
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
          active_cmd[j] = mit::unpack_mit_cmd(frame.data);
          last_cmd_ns[j] = t_now;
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

    // 判定是否处于故障注入窗口
    const bool drop_active =
        (mission_sec >= 0.0 && cfg.inject_at_sec >= 0.0 && cfg.inject_drop_ms > 0 &&
         mission_sec >= cfg.inject_at_sec &&
         mission_sec < cfg.inject_at_sec + static_cast<double>(cfg.inject_drop_ms) * 1e-3);

    const bool spike_active =
        (mission_sec >= 0.0 && cfg.inject_spike_sec >= 0.0 &&
         mission_sec >= cfg.inject_spike_sec &&
         mission_sec < cfg.inject_spike_sec + 0.12);

    // 2. 6 轴二阶动力学半隐式欧拉积分
    for (int j = 0; j < kNumJoints; ++j) {
      float tau_motor = 0.0f;
      const bool cmd_fresh = (last_cmd_ns[j] > 0) && ((t_now - last_cmd_ns[j]) <= 100'000'000LL);
      if (cmd_fresh) {
        const auto& c = active_cmd[j];
        tau_motor = c.kp * (c.pos - q[j]) + c.kd * (c.vel - dq[j]) + c.torque;
      } else {
        // 驱动器内置保护：主控断联 > 100ms 自动卸去刚度并进入温和被动阻尼
        tau_motor = -1.5f * dq[j];
      }
      tau_motor = std::clamp(tau_motor, mit::kTorqueMin, mit::kTorqueMax);

      const float tau_ext =
          (spike_active && j == cfg.inject_spike_joint) ? cfg.inject_spike_nm : 0.0f;

      // 实测电流环力矩反映外部碰撞阻力矩
      tau_meas[j] = std::clamp(tau_motor + tau_ext, mit::kTorqueMin, mit::kTorqueMax);

      const float tau_net = tau_motor - friction[j] * dq[j] - tau_ext;
      const float acc = tau_net / inertia[j];
      dq[j] = std::clamp(dq[j] + acc * dt, -15.0f, 15.0f);
      q[j] += dq[j] * dt;

      // 机械硬限位保护 [-3.14, 3.14] rad
      if (q[j] > 3.14f) {
        q[j] = 3.14f;
        dq[j] = std::min(0.0f, -0.2f * dq[j]);
      } else if (q[j] < -3.14f) {
        q[j] = -3.14f;
        dq[j] = std::max(0.0f, -0.2f * dq[j]);
      }
    }

    // 3. 以 500 Hz 频率上报 6 关节 MIT 反馈帧（若未处于 CAN 断联故障注入窗口）
    if ((tick % static_cast<uint64_t>(fbk_div)) == 0 && !drop_active) {
      for (int j = 0; j < kNumJoints; ++j) {
        struct can_frame frame {};
        frame.can_id = kCanFbkBaseId + static_cast<uint32_t>(j);
        frame.can_dlc = 6;
        std::array<uint8_t, 6> payload{};
        mit::pack_mit_feedback(static_cast<uint8_t>(j), 0, q[j], dq[j], tau_meas[j], payload);
        std::memcpy(frame.data, payload.data(), 6);
        if (::write(sock_fd, &frame, sizeof(frame)) == static_cast<ssize_t>(sizeof(frame))) {
          ++tx_fbks;
        }
      }
    }

    // 4. 每秒打印一次状态摘要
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

  ::close(sock_fd);
  std::cout << "[Plant] Shutdown cleanly. Total rx_cmd=" << rx_cmds
            << ", tx_fbk=" << tx_fbks << "\n";
  return 0;
}
```

---

## 6. 本步设计核验清单

进入 Step 3 前，确认以下底层工程红线已全部落地：
- **单调时钟纪元对齐**：`robot_types.hpp` 与 `sim_motor_plant.cpp` 均绑定 `CLOCK_MONOTONIC`，为 Step 4 纳秒级抖动测量奠定精确基准；
- **位域协议零歧义**：`mit_protocol.hpp` 同时被控制器（`socketcan_bus.cpp`）与仿真伺服（`sim_motor_plant.cpp`）共享，且内置启动期 `self_test_mit_protocol()` 验证；
- **非阻塞 + 内核过滤**：控制器只收 `0x201..0x206`，本体只收 `0x101..0x106`，二者互不触发无效系统调用唤醒。

接下来进入 **[Step 3：无锁双缓冲 Action Chunk 时序融合、多层安全状态机与 20Hz ONNX 异步推理引擎 →](/projects/embodied-vla/step3-chunk-buffer-safety-and-vla)**。
