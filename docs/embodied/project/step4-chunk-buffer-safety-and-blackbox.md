---
title: Step 4：无锁双缓冲、时间集成、6 状态主动阻尼 FSM 与 CRC32 黑匣子飞行记录仪
description: 100% 完整源码：Wait-Free TripleBuffer、SPSC ActionChunkRing 与 Cubic Hermite 上采样 TemporalEnsembler (action_chunk_buffer.hpp)，6 状态主动阻尼 SafetyFSM (safety_fsm.hpp / .cpp)，以及零堆分配环形二进制黑匣子飞行记录仪与 Python CRC32 取证解码器 (blackbox_recorder.hpp / .cpp / tools/decode_blackbox.py)。
---

# Step 4：无锁双缓冲、时间集成、6 状态主动阻尼 FSM 与 CRC32 黑匣子飞行记录仪

> **本步目标**：打造工业级具身控制系统的“**中枢神经与事故黑匣子**”，交付 **6 个零省略源码文件**：
> 1. `include/action_chunk_buffer.hpp`：Wait-Free `TripleBuffer<T>`、无锁 SPSC `ActionChunkRing`，以及支持 **延迟补偿 + 指数加权融合 + Cubic Hermite $C^1$ 上采样**的 `TemporalEnsembler`；
> 2. `include/safety_fsm.hpp` + `src/safety_fsm.cpp`：**6 状态主动阻尼安全 FSM**（`INIT → CALIBRATING → READY → ACTIVE → DAMPING_SAFE → ESTOP_LATCHED`），集成 100 ms 零偏/静止标定保持、四层限幅滤网与双看门狗故障边沿信号；
> 3. `include/blackbox_recorder.hpp` + `src/blackbox_recorder.cpp`：**零堆分配环形二进制黑匣子**（预分配 `2,048` 拍 = `4.096 s` 500 Hz 全量状态与前馈波形），故障发生瞬间锁存并写入带 **IEEE 802.3 CRC32 双重校验** 的 `ECVLA1` 二进制文件；
> 4. `tools/decode_blackbox.py`：离线取证解码脚本，严格校验文件头与载荷 CRC32，还原 FSM 迁移时间线、关节峰值指标并支持 `--csv` 导出绘图。

---

## 1. 完整源码：`include/action_chunk_buffer.hpp`

相比普通线性插值，**Cubic Hermite 三次样条上采样**在每个 50 ms 策略节拍边界保持位置 $q$ 与切线速度 $\dot{q}$ 同时 $C^1$ 连续，彻底消除 20 Hz → 500 Hz 升频时每 50 ms 出现一次的速度拐点冲击（参见 [模仿学习 ACT 与 Diffusion](/embodied/tutorials/12-imitation-learning-act-diffusion) 与 [VLA 双系统架构](/embodied/tutorials/13-vla-dual-system-architecture)）。

请创建 `embodied-ctrl-vla-pro/include/action_chunk_buffer.hpp`：

```cpp
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "robot_types.hpp"

namespace embodied {

// ============================================================================
// Wait-Free TripleBuffer<T>（单写单读、零互斥锁、C++17 acquire/release 严格无竞争）
// ============================================================================
template <typename T>
class TripleBuffer {
 public:
  TripleBuffer() = default;
  TripleBuffer(const TripleBuffer&) = delete;
  TripleBuffer& operator=(const TripleBuffer&) = delete;

  void publish(const T& value) {
    slots_[write_idx_] = value;
    const uint8_t prev = dirty_slot_.exchange(
        static_cast<uint8_t>(write_idx_ | kDirtyBit), std::memory_order_acq_rel);
    write_idx_ = static_cast<uint8_t>(prev & kIdxMask);
  }

  bool consume(T& out) {
    const uint8_t cur = dirty_slot_.load(std::memory_order_relaxed);
    if ((cur & kDirtyBit) == 0) {
      return false;
    }
    const uint8_t prev = dirty_slot_.exchange(read_idx_, std::memory_order_acq_rel);
    read_idx_ = static_cast<uint8_t>(prev & kIdxMask);
    out = slots_[read_idx_];
    return true;
  }

 private:
  static constexpr uint8_t kDirtyBit = 0x04u;
  static constexpr uint8_t kIdxMask = 0x03u;

  std::array<T, 3> slots_{};
  alignas(64) uint8_t write_idx_{0};
  alignas(64) std::atomic<uint8_t> dirty_slot_{1};
  alignas(64) uint8_t read_idx_{2};
};

// ============================================================================
// Lock-Free SPSC ActionChunkRing（20Hz 推理线程 -> 500Hz 控制线程）
// ============================================================================
class ActionChunkRing {
 public:
  static constexpr size_t kCapacity = 8;
  static_assert((kCapacity & (kCapacity - 1)) == 0, "kCapacity must be power of 2");

  ActionChunkRing() = default;
  ActionChunkRing(const ActionChunkRing&) = delete;
  ActionChunkRing& operator=(const ActionChunkRing&) = delete;

  bool try_push(const ActionChunk& chunk) {
    const uint64_t w = write_idx_.load(std::memory_order_relaxed);
    const uint64_t r = read_idx_.load(std::memory_order_acquire);
    if ((w - r) >= kCapacity) {
      dropped_count_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    slots_[w & (kCapacity - 1)] = chunk;
    write_idx_.store(w + 1, std::memory_order_release);
    latest_publish_ns_.store(chunk.publish_ts_ns, std::memory_order_release);
    pushed_count_.fetch_add(1, std::memory_order_relaxed);
    return true;
  }

  bool try_pop(ActionChunk& out) {
    const uint64_t r = read_idx_.load(std::memory_order_relaxed);
    const uint64_t w = write_idx_.load(std::memory_order_acquire);
    if (r == w) {
      return false;
    }
    out = slots_[r & (kCapacity - 1)];
    read_idx_.store(r + 1, std::memory_order_release);
    return true;
  }

  int64_t latest_publish_ns() const {
    return latest_publish_ns_.load(std::memory_order_acquire);
  }
  uint64_t pushed_count() const {
    return pushed_count_.load(std::memory_order_relaxed);
  }
  uint64_t dropped_count() const {
    return dropped_count_.load(std::memory_order_relaxed);
  }

 private:
  std::array<ActionChunk, kCapacity> slots_{};
  alignas(64) std::atomic<uint64_t> write_idx_{0};
  alignas(64) std::atomic<uint64_t> read_idx_{0};
  alignas(64) std::atomic<int64_t> latest_publish_ns_{0};
  std::atomic<uint64_t> pushed_count_{0};
  std::atomic<uint64_t> dropped_count_{0};
};

// ============================================================================
// TemporalEnsembler（运行于 500Hz RT 线程私有内存，零堆分配、零锁）
// 支持：推理延迟补偿 u=(now-obs)/0.05 + exp(-m*age) + Cubic Hermite C1 上采样
// ============================================================================
enum class InterpMode : uint8_t {
  LINEAR = 0,
  CUBIC_HERMITE = 1
};

class TemporalEnsembler {
 public:
  static constexpr size_t kMaxHistory = 8;

  explicit TemporalEnsembler(float decay_m = 0.45f,
                             InterpMode mode = InterpMode::CUBIC_HERMITE)
      : decay_m_(std::max(0.0f, decay_m)), mode_(mode) {}

  void set_interp_mode(InterpMode mode) { mode_ = mode; }
  InterpMode interp_mode() const { return mode_; }

  void ingest(const ActionChunk& chunk) {
    if (!chunk.valid) {
      return;
    }
    history_[head_] = chunk;
    head_ = (head_ + 1) % kMaxHistory;
    if (count_ < kMaxHistory) {
      ++count_;
    }
    latest_publish_ns_ = chunk.publish_ts_ns;
  }

  void clear() {
    count_ = 0;
    head_ = 0;
    latest_publish_ns_ = 0;
  }

  int64_t latest_publish_ns() const { return latest_publish_ns_; }
  size_t buffered_chunks() const { return count_; }

  bool sample(int64_t now_ts_ns,
              std::array<float, kNumJoints>& q_out,
              std::array<float, kNumJoints>& dq_out) const {
    if (count_ == 0) {
      return false;
    }

    constexpr double kStepSec = static_cast<double>(kPolicyStepNs) * 1e-9;  // 0.05 s
    std::array<double, kNumJoints> q_acc{};
    std::array<double, kNumJoints> dq_acc{};
    double weight_sum = 0.0;

    for (size_t age = 0; age < count_; ++age) {
      const size_t idx = (head_ + kMaxHistory - 1 - age) % kMaxHistory;
      const ActionChunk& c = history_[idx];
      if (!c.valid) {
        continue;
      }

      const double dt_sec = static_cast<double>(now_ts_ns - c.obs_ts_ns) * 1e-9;
      if (dt_sec < -0.005) {
        continue;
      }

      const double u = std::max(0.0, dt_sec) / kStepSec;
      if (u > static_cast<double>(kChunkHorizon)) {
        continue;
      }

      int i0 = static_cast<int>(std::floor(u));
      if (i0 >= kChunkHorizon) {
        i0 = kChunkHorizon - 1;
      }
      const int i1 = i0 + 1;
      const double s = std::clamp(u - static_cast<double>(i0), 0.0, 1.0);
      const double w = std::exp(-static_cast<double>(decay_m_) * static_cast<double>(age));

      for (int j = 0; j < kNumJoints; ++j) {
        const double p0 = knot_pos(c, i0, j);
        const double p1 = knot_pos(c, i1, j);

        double q_interp = 0.0;
        double dq_interp = 0.0;
        if (mode_ == InterpMode::CUBIC_HERMITE) {
          // 中心有限差分估算节拍切线斜率 m0, m1（单位：rad / 策略步）
          const double pm = knot_pos(c, std::max(0, i0 - 1), j);
          const double pp = knot_pos(c, std::min(kChunkHorizon, i1 + 1), j);
          const double m0 = (i0 == 0) ? (p1 - p0) : 0.5 * (p1 - pm);
          const double m1 = (i1 == kChunkHorizon) ? (p1 - p0) : 0.5 * (pp - p0);

          const double s2 = s * s;
          const double s3 = s2 * s;
          const double h00 = 2.0 * s3 - 3.0 * s2 + 1.0;
          const double h10 = s3 - 2.0 * s2 + s;
          const double h01 = -2.0 * s3 + 3.0 * s2;
          const double h11 = s3 - s2;
          q_interp = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1;

          // 解析一阶导数 dq/ds 除步长 kStepSec 得到连续目标速度 (rad/s)
          const double dh00 = 6.0 * s2 - 6.0 * s;
          const double dh10 = 3.0 * s2 - 4.0 * s + 1.0;
          const double dh01 = -6.0 * s2 + 6.0 * s;
          const double dh11 = 3.0 * s2 - 2.0 * s;
          dq_interp = (dh00 * p0 + dh10 * m0 + dh01 * p1 + dh11 * m1) / kStepSec;
        } else {
          q_interp = (1.0 - s) * p0 + s * p1;
          dq_interp = (p1 - p0) / kStepSec;
        }

        q_acc[static_cast<size_t>(j)] += w * q_interp;
        dq_acc[static_cast<size_t>(j)] += w * dq_interp;
      }
      weight_sum += w;
    }

    if (weight_sum <= 1e-12) {
      return false;
    }

    const double inv_w = 1.0 / weight_sum;
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      q_out[idx] = static_cast<float>(q_acc[idx] * inv_w);
      dq_out[idx] = static_cast<float>(dq_acc[idx] * inv_w);
    }
    return true;
  }

 private:
  static double knot_pos(const ActionChunk& c, int knot_idx, int joint_idx) {
    if (knot_idx <= 0) {
      return static_cast<double>(c.q_obs[static_cast<size_t>(joint_idx)]);
    }
    const int k = std::min(knot_idx - 1, kChunkHorizon - 1);
    return static_cast<double>(c.q_targets[static_cast<size_t>(k)][static_cast<size_t>(joint_idx)]);
  }

  float decay_m_ = 0.45f;
  InterpMode mode_ = InterpMode::CUBIC_HERMITE;
  std::array<ActionChunk, kMaxHistory> history_{};
  size_t head_ = 0;
  size_t count_ = 0;
  int64_t latest_publish_ns_ = 0;
};

}  // namespace embodied
```

---

## 2. 完整源码：6 状态主动阻尼安全状态机 `include/safety_fsm.hpp` 与 `src/safety_fsm.cpp`

```text
  [INIT] ──(6轴CAN在线)──► [CALIBRATING] ──(100ms静止稳态标定)──► [READY] ──(首帧VLA新鲜)──► [ACTIVE]
                                │                                    │                         │  ▲
                         (CAN超时>20ms)                       (CAN超时>20ms)       (CAN>20ms / VLA>150ms)
                                └──────────────────────────┬─────────┘                         ▼  │
                                                           └──────────────────────────► [DAMPING_SAFE]
                                                                                     (Kp=0, Kd=3.5 卸荷)
                               (任何状态: 驱动报错码!=0 或 |tau|>16N·m 或 NaN/Inf)
                                                           ▼
                                                     [ESTOP_LATCHED] (永久锁死纯阻尼，仅允许人工 reset)
```

### `include/safety_fsm.hpp`

请创建 `embodied-ctrl-vla-pro/include/safety_fsm.hpp`：

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "robot_types.hpp"

namespace embodied {

// 黑匣子故障标志位掩码
namespace fault_flag {
constexpr uint8_t kCanStale = 1u << 0;
constexpr uint8_t kPolicyStale = 1u << 1;
constexpr uint8_t kSlewClamped = 1u << 2;
constexpr uint8_t kLimitClamped = 1u << 3;
}  // namespace fault_flag

class SafetyFSM {
 public:
  explicit SafetyFSM(SafetyLimits limits = SafetyLimits{}, bool auto_recover = true);

  JointCommand filter_command(int64_t now_ts_ns,
                              const JointState& state,
                              bool has_policy_target,
                              int64_t latest_policy_publish_ns,
                              const std::array<float, kNumJoints>& raw_q_des,
                              const std::array<float, kNumJoints>& raw_dq_des,
                              const std::array<float, kNumJoints>& raw_tau_ff);

  void trigger_estop(const std::string& reason, FaultReason code);
  void reset_estop();

  // 消费一次性故障边沿事件（用于触发黑匣子第一时间冻结落盘）
  bool consume_fault_trigger(FaultReason& out_reason);

  SafetyState state() const { return state_; }
  uint8_t last_fault_flags() const { return last_fault_flags_; }
  const std::string& last_fault_reason() const { return last_fault_reason_; }
  uint64_t watchdog_triggers() const { return watchdog_triggers_; }
  uint64_t estop_triggers() const { return estop_triggers_; }
  uint64_t recovery_count() const { return recovery_count_; }
  uint64_t slew_clamps() const { return slew_clamps_; }
  uint64_t limit_clamps() const { return limit_clamps_; }

 private:
  JointCommand make_damping_cmd(int64_t now_ts_ns, const JointState& state, float kd) const;
  bool check_can_fresh(int64_t now_ts_ns, const JointState& state) const;
  bool check_hardware_or_collision_fault(const JointState& state,
                                         std::string& reason,
                                         FaultReason& code) const;
  void enter_damping_safe(const std::string& reason, FaultReason code);

  SafetyLimits limits_{};
  bool auto_recover_ = true;
  SafetyState state_ = SafetyState::INIT;
  std::array<float, kNumJoints> last_cmd_q_{};
  int64_t calib_since_ns_ = 0;
  int64_t healthy_since_ns_ = 0;

  bool pending_fault_trigger_ = false;
  FaultReason pending_fault_code_ = FaultReason::NONE;
  uint8_t last_fault_flags_ = 0;

  std::string last_fault_reason_;
  uint64_t watchdog_triggers_ = 0;
  uint64_t estop_triggers_ = 0;
  uint64_t recovery_count_ = 0;
  uint64_t slew_clamps_ = 0;
  uint64_t limit_clamps_ = 0;
};

}  // namespace embodied
```

### `src/safety_fsm.cpp`

请创建 `embodied-ctrl-vla-pro/src/safety_fsm.cpp`：

```cpp
#include "safety_fsm.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>

namespace embodied {

SafetyFSM::SafetyFSM(SafetyLimits limits, bool auto_recover)
    : limits_(limits), auto_recover_(auto_recover) {}

JointCommand SafetyFSM::make_damping_cmd(int64_t now_ts_ns,
                                         const JointState& state,
                                         float kd) const {
  JointCommand cmd{};
  cmd.stamp_ns = now_ts_ns;
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    cmd.q_des[idx] = state.q[idx];
    cmd.dq_des[idx] = 0.0f;
    cmd.kp[idx] = 0.0f;
    cmd.kd[idx] = kd;
    cmd.tau_ff[idx] = 0.0f;
  }
  return cmd;
}

bool SafetyFSM::check_can_fresh(int64_t now_ts_ns, const JointState& state) const {
  if (!state.valid) {
    return false;
  }
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    if (state.last_rx_ns[idx] <= 0) {
      return false;
    }
    if ((now_ts_ns - state.last_rx_ns[idx]) > limits_.can_timeout_ns) {
      return false;
    }
  }
  return true;
}

bool SafetyFSM::check_hardware_or_collision_fault(const JointState& state,
                                                  std::string& reason,
                                                  FaultReason& code) const {
  if (!state.valid) {
    return false;
  }
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    if (state.fault_code[idx] != 0) {
      std::ostringstream oss;
      oss << "MOTOR_HW_FAULT(joint=" << j
          << ", code=" << static_cast<int>(state.fault_code[idx]) << ")";
      reason = oss.str();
      code = FaultReason::MOTOR_HW_FAULT;
      return true;
    }
    if (std::fabs(state.tau[idx]) > limits_.collision_torque_nm) {
      std::ostringstream oss;
      oss << "COLLISION_TORQUE_EXCEEDED(joint=" << j
          << ", tau=" << state.tau[idx] << " N*m)";
      reason = oss.str();
      code = FaultReason::COLLISION_TORQUE;
      return true;
    }
  }
  return false;
}

void SafetyFSM::enter_damping_safe(const std::string& reason, FaultReason code) {
  state_ = SafetyState::DAMPING_SAFE;
  last_fault_reason_ = reason;
  ++watchdog_triggers_;
  healthy_since_ns_ = 0;
  pending_fault_trigger_ = true;
  pending_fault_code_ = code;
}

void SafetyFSM::trigger_estop(const std::string& reason, FaultReason code) {
  if (state_ != SafetyState::ESTOP_LATCHED) {
    state_ = SafetyState::ESTOP_LATCHED;
    last_fault_reason_ = reason;
    ++estop_triggers_;
    pending_fault_trigger_ = true;
    pending_fault_code_ = code;
    std::cerr << "[SafetyFSM] !!! ESTOP_LATCHED triggered: " << reason << " !!!\n";
  }
}

void SafetyFSM::reset_estop() {
  if (state_ == SafetyState::ESTOP_LATCHED) {
    state_ = SafetyState::INIT;
    calib_since_ns_ = 0;
    healthy_since_ns_ = 0;
    last_fault_reason_.clear();
    std::cout << "[SafetyFSM] ESTOP manually cleared -> returning to INIT.\n";
  }
}

bool SafetyFSM::consume_fault_trigger(FaultReason& out_reason) {
  if (!pending_fault_trigger_) {
    return false;
  }
  out_reason = pending_fault_code_;
  pending_fault_trigger_ = false;
  pending_fault_code_ = FaultReason::NONE;
  return true;
}

JointCommand SafetyFSM::filter_command(int64_t now_ts_ns,
                                       const JointState& state,
                                       bool has_policy_target,
                                       int64_t latest_policy_publish_ns,
                                       const std::array<float, kNumJoints>& raw_q_des,
                                       const std::array<float, kNumJoints>& raw_dq_des,
                                       const std::array<float, kNumJoints>& raw_tau_ff) {
  last_fault_flags_ = 0;

  // 最高优先级：驱动硬件错误 / 碰撞力矩尖峰 -> 立即永久锁死 ESTOP_LATCHED
  std::string hw_reason;
  FaultReason hw_code = FaultReason::NONE;
  if (state_ != SafetyState::ESTOP_LATCHED &&
      check_hardware_or_collision_fault(state, hw_reason, hw_code)) {
    trigger_estop(hw_reason, hw_code);
  }

  if (state_ == SafetyState::ESTOP_LATCHED) {
    return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
  }

  const bool can_fresh = check_can_fresh(now_ts_ns, state);
  const bool policy_fresh =
      has_policy_target &&
      latest_policy_publish_ns > 0 &&
      ((now_ts_ns - latest_policy_publish_ns) <= limits_.policy_timeout_ns);

  if (!can_fresh) last_fault_flags_ |= fault_flag::kCanStale;
  if (!policy_fresh) last_fault_flags_ |= fault_flag::kPolicyStale;

  // ---------------- 状态 1：INIT ----------------
  if (state_ == SafetyState::INIT) {
    if (can_fresh) {
      calib_since_ns_ = now_ts_ns;
      state_ = SafetyState::CALIBRATING;
      std::cout << "[SafetyFSM] INIT -> CALIBRATING (all 6 joints CAN online, verifying stability)\n";
    }
    return make_damping_cmd(now_ts_ns, state, 0.5f);
  }

  // ---------------- 状态 2：CALIBRATING（100ms 静止稳态确认）----------------
  if (state_ == SafetyState::CALIBRATING) {
    if (!can_fresh) {
      enter_damping_safe("CAN_TIMEOUT_DURING_CALIB", FaultReason::CALIB_ABORTED);
      std::cerr << "[SafetyFSM] CALIBRATING -> DAMPING_SAFE (CAN lost)\n";
      return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
    }
    float max_dq = 0.0f;
    for (int j = 0; j < kNumJoints; ++j) {
      max_dq = std::max(max_dq, std::fabs(state.dq[static_cast<size_t>(j)]));
    }
    if (max_dq > limits_.calib_max_vel_rad_s) {
      calib_since_ns_ = now_ts_ns;  // 仍在晃动，重置静止计时
    } else if ((now_ts_ns - calib_since_ns_) >= limits_.calib_hold_ns) {
      last_cmd_q_ = state.q;
      state_ = SafetyState::READY;
      std::cout << "[SafetyFSM] CALIBRATING -> READY (100ms zero-velocity hold passed)\n";
    }
    return make_damping_cmd(now_ts_ns, state, 1.5f);
  }

  // ---------------- 状态 3：READY ----------------
  if (state_ == SafetyState::READY) {
    if (!can_fresh) {
      enter_damping_safe("CAN_FEEDBACK_TIMEOUT", FaultReason::CAN_TIMEOUT);
      std::cerr << "[SafetyFSM] READY -> DAMPING_SAFE (CAN timeout)\n";
      return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
    }

    if (policy_fresh) {
      last_cmd_q_ = state.q;
      state_ = SafetyState::ACTIVE;
      std::cout << "[SafetyFSM] READY -> ACTIVE (VLA policy stream locked)\n";
    } else {
      JointCommand hold_cmd{};
      hold_cmd.stamp_ns = now_ts_ns;
      for (int j = 0; j < kNumJoints; ++j) {
        const size_t idx = static_cast<size_t>(j);
        hold_cmd.q_des[idx] = last_cmd_q_[idx];
        hold_cmd.dq_des[idx] = 0.0f;
        hold_cmd.kp[idx] = 0.5f * limits_.active_kp;
        hold_cmd.kd[idx] = limits_.active_kd;
        hold_cmd.tau_ff[idx] = std::clamp(raw_tau_ff[idx], -limits_.max_torque_nm, limits_.max_torque_nm);
      }
      return hold_cmd;
    }
  }

  // ---------------- 状态 4：DAMPING_SAFE ----------------
  if (state_ == SafetyState::DAMPING_SAFE) {
    if (auto_recover_ && can_fresh && policy_fresh) {
      float max_dq = 0.0f;
      for (int j = 0; j < kNumJoints; ++j) {
        max_dq = std::max(max_dq, std::fabs(state.dq[static_cast<size_t>(j)]));
      }
      if (max_dq < 0.8f) {
        if (healthy_since_ns_ == 0) {
          healthy_since_ns_ = now_ts_ns;
        } else if ((now_ts_ns - healthy_since_ns_) >= 300'000'000LL) {
          last_cmd_q_ = state.q;
          state_ = SafetyState::ACTIVE;
          healthy_since_ns_ = 0;
          ++recovery_count_;
          std::cout << "[SafetyFSM] DAMPING_SAFE -> ACTIVE (auto-recovered after 300ms healthy hold)\n";
        }
      } else {
        healthy_since_ns_ = 0;
      }
    } else {
      healthy_since_ns_ = 0;
    }

    if (state_ == SafetyState::DAMPING_SAFE) {
      return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
    }
  }

  // ---------------- 状态 5：ACTIVE ----------------
  if (!can_fresh) {
    enter_damping_safe("CAN_FEEDBACK_TIMEOUT", FaultReason::CAN_TIMEOUT);
    std::cerr << "[SafetyFSM] ACTIVE -> DAMPING_SAFE (Watchdog: CAN feedback stale > "
              << ns_to_ms(limits_.can_timeout_ns) << " ms)\n";
    return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
  }

  if (!policy_fresh) {
    enter_damping_safe("VLA_POLICY_TIMEOUT", FaultReason::POLICY_TIMEOUT);
    std::cerr << "[SafetyFSM] ACTIVE -> DAMPING_SAFE (Watchdog: VLA chunk stale > "
              << ns_to_ms(limits_.policy_timeout_ns) << " ms)\n";
    return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
  }

  // 四层运动学与动力学安全滤网
  JointCommand out{};
  out.stamp_ns = now_ts_ns;
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    if (!std::isfinite(raw_q_des[idx]) || !std::isfinite(raw_dq_des[idx]) ||
        !std::isfinite(raw_tau_ff[idx])) {
      trigger_estop("NON_FINITE_POLICY_COMMAND", FaultReason::NON_FINITE_CMD);
      return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
    }

    float q_target = std::clamp(raw_q_des[idx], limits_.q_min[idx], limits_.q_max[idx]);
    if (q_target != raw_q_des[idx]) {
      ++limit_clamps_;
      last_fault_flags_ |= fault_flag::kLimitClamped;
    }

    const float delta = q_target - last_cmd_q_[idx];
    const float clamped_delta =
        std::clamp(delta, -limits_.max_step_delta_rad, limits_.max_step_delta_rad);
    if (clamped_delta != delta) {
      ++slew_clamps_;
      last_fault_flags_ |= fault_flag::kSlewClamped;
    }
    const float q_safe = last_cmd_q_[idx] + clamped_delta;
    last_cmd_q_[idx] = q_safe;

    const float dq_safe = std::clamp(raw_dq_des[idx], -limits_.max_vel_rad_s, limits_.max_vel_rad_s);
    const float tau_safe = std::clamp(raw_tau_ff[idx], -limits_.max_torque_nm, limits_.max_torque_nm);

    out.q_des[idx] = q_safe;
    out.dq_des[idx] = dq_safe;
    out.kp[idx] = limits_.active_kp;
    out.kd[idx] = limits_.active_kd;
    out.tau_ff[idx] = tau_safe;
  }

  return out;
}

}  // namespace embodied
```

---

## 3. 新增完整源码：零堆分配 CRC32 黑匣子飞行记录仪

采用类似航空飞行记录仪与电力继电保护故障录波器的定长环形二进制设计（`ECVLA1`）：
- **启动期一次性分配** `2,048` 拍缓冲区（每拍 `136` 字节，总计仅 **278 KB**，覆盖 `500 Hz × 4.096 s` 完整波形），`record()` 热路径**绝对零 `malloc`、零系统调用**；
- **双重 IEEE 802.3 CRC32 完整性校验**：同时保护 48 字节文件头与全部二进制记录载荷，杜绝异常断电导致残缺日志误导排障；
- **首次故障锁存保护**：第一次触发 `DAMPING_SAFE` / `ESTOP_LATCHED` 时立刻按时间顺序（最旧→最新）冻结落盘，防止后续级联告警覆盖根因瞬态。

### `include/blackbox_recorder.hpp`

请创建 `embodied-ctrl-vla-pro/include/blackbox_recorder.hpp`：

```cpp
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "robot_types.hpp"

namespace embodied {

#pragma pack(push, 1)
struct BlackboxFileHeader {
  char magic[8];            // "ECVLA1\0\0"
  uint32_t version;         // 1
  uint32_t record_size;     // 136
  uint32_t record_count;    // 实际写入记录数
  uint32_t trigger_index;   // 触发故障的记录索引 (0..record_count-1)
  uint32_t trigger_reason;  // FaultReason 枚举值
  uint32_t reserved;        // 保留置 0
  int64_t freeze_ts_ns;     // 冻结时间戳 (CLOCK_MONOTONIC)
  uint32_t payload_crc32;   // 载荷数据 IEEE 802.3 CRC32
  uint32_t header_crc32;    // 前 44 字节文件头 IEEE 802.3 CRC32
};

struct BlackboxRecord {
  int64_t stamp_ns;
  uint32_t tick;
  uint8_t fsm_state;
  uint8_t fault_flags;
  uint16_t policy_age_ms;
  float q[kNumJoints];
  float dq[kNumJoints];
  float tau[kNumJoints];
  float q_des[kNumJoints];
  float tau_ff[kNumJoints];
};
#pragma pack(pop)

static_assert(sizeof(BlackboxFileHeader) == 48, "BlackboxFileHeader must be exactly 48 bytes");
static_assert(sizeof(BlackboxRecord) == 136, "BlackboxRecord must be exactly 136 bytes");

uint32_t crc32_ieee(const uint8_t* data, size_t len);

class BlackboxRecorder {
 public:
  explicit BlackboxRecorder(size_t capacity = 2048);

  // 500Hz 热路径调用：纯 memcpy 写入预分配环形缓冲，零堆分配
  void record(int64_t stamp_ns,
              uint32_t tick,
              SafetyState fsm_state,
              uint8_t fault_flags,
              uint16_t policy_age_ms,
              const JointState& state,
              const JointCommand& cmd);

  // 按时间序冻结并落盘至二进制文件（默认首次故障触发后锁存，避免被次生告警覆盖）
  bool freeze_and_dump(const std::string& path,
                       FaultReason reason,
                       int64_t freeze_ts_ns);

  bool is_frozen() const { return frozen_; }
  uint64_t freeze_count() const { return freeze_count_; }
  size_t recorded_count() const { return count_; }
  void clear();

 private:
  std::vector<BlackboxRecord> ring_;
  size_t head_ = 0;   // 下一条写入位置
  size_t count_ = 0;  // 已记录条数 (<= capacity)
  bool frozen_ = false;
  uint64_t freeze_count_ = 0;
};

}  // namespace embodied
```

### `src/blackbox_recorder.cpp`

请创建 `embodied-ctrl-vla-pro/src/blackbox_recorder.cpp`：

```cpp
#include "blackbox_recorder.hpp"

#include <cstring>
#include <fstream>
#include <iostream>

namespace embodied {

namespace {

uint32_t compute_crc32_update(uint32_t crc, const uint8_t* data, size_t len) {
  static const auto table = []() {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; ++bit) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();

  for (size_t i = 0; i < len; ++i) {
    crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc;
}

}  // namespace

uint32_t crc32_ieee(const uint8_t* data, size_t len) {
  return ~compute_crc32_update(0xFFFFFFFFu, data, len);
}

BlackboxRecorder::BlackboxRecorder(size_t capacity)
    : ring_(capacity > 0 ? capacity : 2048) {}

void BlackboxRecorder::clear() {
  head_ = 0;
  count_ = 0;
  frozen_ = false;
}

void BlackboxRecorder::record(int64_t stamp_ns,
                              uint32_t tick,
                              SafetyState fsm_state,
                              uint8_t fault_flags,
                              uint16_t policy_age_ms,
                              const JointState& state,
                              const JointCommand& cmd) {
  if (frozen_ || ring_.empty()) {
    return;
  }

  BlackboxRecord& rec = ring_[head_];
  rec.stamp_ns = stamp_ns;
  rec.tick = tick;
  rec.fsm_state = static_cast<uint8_t>(fsm_state);
  rec.fault_flags = fault_flags;
  rec.policy_age_ms = policy_age_ms;
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    rec.q[idx] = state.q[idx];
    rec.dq[idx] = state.dq[idx];
    rec.tau[idx] = state.tau[idx];
    rec.q_des[idx] = cmd.q_des[idx];
    rec.tau_ff[idx] = cmd.tau_ff[idx];
  }

  head_ = (head_ + 1) % ring_.size();
  if (count_ < ring_.size()) {
    ++count_;
  }
}

bool BlackboxRecorder::freeze_and_dump(const std::string& path,
                                       FaultReason reason,
                                       int64_t freeze_ts_ns) {
  if (frozen_ || count_ == 0) {
    return false;
  }

  // 重排为从最旧到最新的时间顺序
  std::vector<BlackboxRecord> ordered;
  ordered.reserve(count_);
  const size_t start = (count_ == ring_.size()) ? head_ : 0;
  for (size_t i = 0; i < count_; ++i) {
    ordered.push_back(ring_[(start + i) % ring_.size()]);
  }

  const size_t payload_bytes = ordered.size() * sizeof(BlackboxRecord);
  const uint32_t payload_crc = crc32_ieee(
      reinterpret_cast<const uint8_t*>(ordered.data()), payload_bytes);

  BlackboxFileHeader hdr{};
  std::memcpy(hdr.magic, "ECVLA1\0\0", 8);
  hdr.version = 1;
  hdr.record_size = static_cast<uint32_t>(sizeof(BlackboxRecord));
  hdr.record_count = static_cast<uint32_t>(ordered.size());
  hdr.trigger_index = static_cast<uint32_t>(ordered.size() - 1);
  hdr.trigger_reason = static_cast<uint32_t>(reason);
  hdr.reserved = 0;
  hdr.freeze_ts_ns = freeze_ts_ns;
  hdr.payload_crc32 = payload_crc;
  hdr.header_crc32 = crc32_ieee(
      reinterpret_cast<const uint8_t*>(&hdr),
      sizeof(BlackboxFileHeader) - sizeof(uint32_t));

  std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
  if (!ofs.is_open()) {
    std::cerr << "[Blackbox] Failed to open dump path: " << path << "\n";
    return false;
  }
  ofs.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
  ofs.write(reinterpret_cast<const char*>(ordered.data()),
            static_cast<std::streamsize>(payload_bytes));
  ofs.close();

  if (!ofs) {
    std::cerr << "[Blackbox] Write error while dumping to: " << path << "\n";
    return false;
  }

  frozen_ = true;
  ++freeze_count_;
  std::cout << "[Blackbox] FROZEN & DUMPED -> '" << path
            << "' (" << ordered.size() << " ticks, reason="
            << static_cast<uint32_t>(reason)
            << ", crc32=0x" << std::hex << payload_crc << std::dec << ")\n";
  return true;
}

}  // namespace embodied
```

---

## 4. 新增离线取证解码器：`tools/decode_blackbox.py`

请创建 `embodied-ctrl-vla-pro/tools/decode_blackbox.py`：

```python
#!/usr/bin/env python3
"""
EmbodiedCtrl-VLA Pro — Step 4:
ECVLA1 二进制黑匣子飞行记录仪解码与 IEEE 802.3 CRC32 校验工具。
支持打印 FSM 迁移时间线、关节峰值力矩/速度、故障触发前后快照及导出 CSV。
"""

from __future__ import annotations

import argparse
import csv
import struct
import zlib
from pathlib import Path

HDR_FMT = "<8sIIIIIIqII"
HDR_SIZE = struct.calcsize(HDR_FMT)  # 48 bytes
REC_FMT = "<qIBBH30f"
REC_SIZE = struct.calcsize(REC_FMT)  # 136 bytes

STATE_NAMES = {
    0: "INIT",
    1: "CALIBRATING",
    2: "READY",
    3: "ACTIVE",
    4: "DAMPING_SAFE",
    5: "ESTOP_LATCHED",
}

REASON_NAMES = {
    0: "NONE/EOT",
    1: "CAN_TIMEOUT",
    2: "POLICY_TIMEOUT",
    3: "COLLISION_TORQUE",
    4: "MOTOR_HW_FAULT",
    5: "NON_FINITE_CMD",
    6: "CALIB_ABORTED",
}


def decode_flags(mask: int) -> str:
    tags = []
    if mask & (1 << 0):
        tags.append("CAN_STALE")
    if mask & (1 << 1):
        tags.append("VLA_STALE")
    if mask & (1 << 2):
        tags.append("SLEW")
    if mask & (1 << 3):
        tags.append("LIMIT")
    return "|".join(tags) if tags else "-"


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode EmbodiedCtrl-VLA Pro ECVLA1 blackbox dump")
    parser.add_argument("dump_path", type=Path, help="Path to blackbox_dump.bin")
    parser.add_argument("--around", type=int, default=8, help="Number of ticks before trigger to print")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV output path")
    args = parser.parse_args()

    raw = args.dump_path.read_bytes()
    if len(raw) < HDR_SIZE:
        raise SystemExit(f"[ERROR] File too small ({len(raw)} bytes < {HDR_SIZE})")

    (
        magic,
        version,
        record_size,
        record_count,
        trigger_index,
        trigger_reason,
        _reserved,
        freeze_ts_ns,
        payload_crc32,
        header_crc32,
    ) = struct.unpack(HDR_FMT, raw[:HDR_SIZE])

    if magic != b"ECVLA1\x00\x00":
        raise SystemExit(f"[ERROR] Bad magic: {magic!r} (expected b'ECVLA1\\x00\\x00')")
    if record_size != REC_SIZE:
        raise SystemExit(f"[ERROR] Record size mismatch: {record_size} != {REC_SIZE}")

    calc_hdr_crc = zlib.crc32(raw[: HDR_SIZE - 4]) & 0xFFFFFFFF
    if calc_hdr_crc != header_crc32:
        raise SystemExit(
            f"[ERROR] Header CRC32 mismatch! file=0x{header_crc32:08x}, calc=0x{calc_hdr_crc:08x}"
        )

    payload = raw[HDR_SIZE:]
    expected_len = record_count * record_size
    if len(payload) != expected_len:
        raise SystemExit(f"[ERROR] Payload length mismatch: {len(payload)} != {expected_len}")

    calc_payload_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if calc_payload_crc != payload_crc32:
        raise SystemExit(
            f"[ERROR] Payload CRC32 mismatch! file=0x{payload_crc32:08x}, calc=0x{calc_payload_crc:08x}"
        )

    print("================ ECVLA1 黑匣子取证报告 ================")
    print(f"  File           : {args.dump_path} ({len(raw)} bytes)")
    print(f"  Format Version : v{version} | CRC32: HEADER=OK PAYLOAD=OK (0x{payload_crc32:08x})")
    print(f"  Records        : {record_count} ticks ({record_count * 0.002:.3f} s @ 500 Hz)")
    print(
        f"  Trigger        : index={trigger_index} | "
        f"reason={REASON_NAMES.get(trigger_reason, f'UNKNOWN({trigger_reason})')}"
    )
    print(f"  Freeze TS (ns) : {freeze_ts_ns}")

    records = []
    transitions = []
    prev_state = None
    peak_tau = [0.0] * 6
    peak_dq = [0.0] * 6

    for i in range(record_count):
        off = i * REC_SIZE
        unpacked = struct.unpack(REC_FMT, payload[off : off + REC_SIZE])
        stamp_ns, tick, fsm_state, fault_flags, policy_age_ms = unpacked[:5]
        floats = unpacked[5:]
        q = floats[0:6]
        dq = floats[6:12]
        tau = floats[12:18]
        q_des = floats[18:24]
        tau_ff = floats[24:30]

        if fsm_state != prev_state:
            transitions.append((tick, STATE_NAMES.get(fsm_state, str(fsm_state)), decode_flags(fault_flags)))
            prev_state = fsm_state

        for j in range(6):
            peak_tau[j] = max(peak_tau[j], abs(tau[j]))
            peak_dq[j] = max(peak_dq[j], abs(dq[j]))

        records.append((stamp_ns, tick, fsm_state, fault_flags, policy_age_ms, q, dq, tau, q_des, tau_ff))

    print("\n  [FSM Timeline]")
    for tick, st_name, fl in transitions:
        print(f"    tick={tick:5d} -> {st_name:<14} (flags={fl})")

    print("\n  [Joint Peak Telemetry]")
    print("    peak |tau| (N*m) : " + ", ".join(f"j{j}={peak_tau[j]:.2f}" for j in range(6)))
    print("    peak |dq| (rad/s): " + ", ".join(f"j{j}={peak_dq[j]:.2f}" for j in range(6)))

    start_idx = max(0, record_count - max(1, args.around))
    print(f"\n  [Last {record_count - start_idx} Ticks Before Freeze]")
    print(f"    {'Tick':>6} | {'FSM':<13} | {'Age(ms)':>7} | {'Flags':<14} | {'q[2]':>7} | {'q_des[2]':>8} | {'tau[2]':>7} | {'tau_ff[1]':>9}")
    for rec in records[start_idx:]:
        _, tick, st, fl, age_ms, q, _, tau, q_des, tau_ff = rec
        print(
            f"    {tick:6d} | {STATE_NAMES.get(st, str(st)):<13} | {age_ms:7d} | "
            f"{decode_flags(fl):<14} | {q[2]:7.3f} | {q_des[2]:8.3f} | {tau[2]:7.2f} | {tau_ff[1]:9.2f}"
        )

    if args.csv is not None:
        with args.csv.open("w", newline="") as f:
            writer = csv.writer(f)
            header = ["stamp_ns", "tick", "fsm_state", "fault_flags", "policy_age_ms"]
            for prefix in ("q", "dq", "tau", "q_des", "tau_ff"):
                header.extend([f"{prefix}_{j}" for j in range(6)])
            writer.writerow(header)
            for rec in records:
                stamp_ns, tick, st, fl, age_ms, q, dq, tau, q_des, tau_ff = rec
                writer.writerow([stamp_ns, tick, st, fl, age_ms, *q, *dq, *tau, *q_des, *tau_ff])
        print(f"\n  [CSV] Exported {len(records)} rows -> {args.csv}")

    print("=======================================================")


if __name__ == "__main__":
    main()
```

---

## 5. 本步完成核验

至此，项目最核心的并发、融合、安全与故障录波模块全部到位：
- `TripleBuffer<T>` 与 `ActionChunkRing` 彻底零互斥锁；
- `TemporalEnsembler` 提供 Cubic Hermite $C^1$ 平滑升频；
- `SafetyFSM` 完成 6 状态迁移并在故障瞬间发出一次性 `consume_fault_trigger()` 边沿信号；
- `BlackboxRecorder` 与 `decode_blackbox.py` 的二进制格式字节级严格匹配（`48` 字节头 + `N × 136` 字节载荷 + 双重 CRC32）。

最后进入 **[Step 5：500 Hz 闭环主程、ROS 2 Jazzy 桥接、Modern CMake 与 STAR 简历模板 →](/embodied/project/step5-rt-loop-ros2-build-and-resume)**。
