---
title: Step 3：无锁双缓冲 Action Chunk 时序融合、多层安全状态机与 20Hz ONNX 异步推理引擎
description: 100% 完整 C++17 源码：无数据竞争等待自由 TripleBuffer、无锁 SPSC ActionChunkRing、延迟补偿指数加权 TemporalEnsembler、五态双看门狗安全状态机 SafetyFSM，以及零堆分配 ONNX Runtime C++17 异步 VLA 推理引擎。
---

# Step 3：无锁双缓冲 Action Chunk 时序融合、多层安全状态机与 20Hz ONNX 异步推理引擎

> **本步目标**：打通具身智能“**慢思考（20 Hz 非实时神经网络）**”与“**快反射（500 Hz 确定性实时伺服）**”之间的工程深水区——交付 5 个零省略核心文件：
> 1. `include/action_chunk_buffer.hpp`：等待自由（Wait-Free）`TripleBuffer<T>` 状态邮箱、无锁单生产单消费 `ActionChunkRing` 队列，以及支持**推理延迟补偿 + 指数加权融合 + 20 Hz→500 Hz 连续插值**的 `TemporalEnsembler`；
> 2. `include/safety_fsm.hpp` 与 `src/safety_fsm.cpp`：五态安全有限状态机（`INIT → READY → ACTIVE → DAMPING_SAFE → ESTOP_LATCHED`），集成软限位、2 ms 斜率限制（Slew-Rate Limiter）、**VLA 150 ms / CAN 20 ms 双看门狗自动阻尼卸荷**与**碰撞力矩急停锁死**；
> 3. `include/vla_policy.hpp` 与 `src/vla_policy.cpp`：基于 **ONNX Runtime C++17 API** 的 RAII 推理引擎，预绑定固定输入/输出缓冲实现热路径零 `malloc`，并内置启动预热与输出 `NaN/Inf` 拦截防线。

---

## 1. 为什么 20 Hz 策略不能直接喂给 500 Hz 伺服？

如果把 20 Hz 推理输出的关节角直接阶跃下发给 500 Hz 关节电机，系统会在实际硬件上立刻暴露 3 个致命问题：
1. **阶跃冲击（50 ms 锯齿波）**：每 50 ms 目标位置跳变一次，微分项 $K_d (\dot{q}_{\text{des}} - \dot{q})$ 与位置误差突变会导致电流尖峰与机械啸叫；
2. **推理延迟相位滞后**：当 VLA 推理耗时 $\Delta t_{\text{infer}} = 18\text{ ms}$ 时，模型输出的第 0 步对应的其实是“18 ms 之前”的状态，若不按 `obs_ts_ns` 做时间偏移补偿，闭环会因相位滞后而振荡；
3. **跨线程锁抖动（Priority Inversion）**：若 20 Hz 非实时线程与 500 Hz 实时线程共用一把 `std::mutex`，一旦非实时线程在持锁时被操作系统调度换出，500 Hz 实时环路就会发生毫秒级超时抖动。

我们的三层解决方案完全在 C++17 标准内存模型内消除上述隐患：
- **跨线程零锁通信**：用 **Wait-Free `TripleBuffer<T>`** 从 500 Hz 向 20 Hz 传递最新本体状态，用 **Lock-Free SPSC `ActionChunkRing`** 从 20 Hz 向 500 Hz 推送带时间戳的 `ActionChunk`；
- **延迟补偿与指数时序融合（ACT Temporal Ensembling）**：在 500 Hz 线程私有内存内保留最近 `8` 个有效 Chunk，对每个 Chunk 按 $u = (t_{\text{now}} - t_{\text{obs}}) / 0.05$ 进行延迟对齐与分段线性插值（以 `q_obs` 为 $u=0$ 锚点），再按指数权重 $w_{\text{age}} = \exp(-m \cdot \text{age})$ 对所有覆盖当前时刻的 Chunk 加权融合，同时解析求出连续前馈速度 $\dot{q}_{\text{des}}$；
- **独立安全兜底**：所有融合结果在落盘到 CAN 帧前必须强制穿过 `SafetyFSM::filter_command()`，确保即便神经网络抽风或总线断联，物理本体也绝对安全。

---

## 2. 完整源码：`include/action_chunk_buffer.hpp`

请创建 `embodied-vla/include/action_chunk_buffer.hpp`（严格满足 C++17 `acquire/release` 内存序，在 GCC 13 + ASan/TSan 下均零数据竞争）：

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
// Wait-Free TripleBuffer<T>（单写单读、零互斥锁、严格零数据竞争）
// 用于 500Hz RT 线程 -> 20Hz 推理线程传递最新 JointState，或 ROS2 目标位姿传递
// ============================================================================
template <typename T>
class TripleBuffer {
 public:
  TripleBuffer() = default;
  TripleBuffer(const TripleBuffer&) = delete;
  TripleBuffer& operator=(const TripleBuffer&) = delete;

  // 生产者调用：等待自由写入最新快照
  void publish(const T& value) {
    slots_[write_idx_] = value;
    const uint8_t prev = dirty_slot_.exchange(
        static_cast<uint8_t>(write_idx_ | kDirtyBit), std::memory_order_acq_rel);
    write_idx_ = static_cast<uint8_t>(prev & kIdxMask);
  }

  // 消费者调用：若有新数据则无锁交换槽位并拷出，返回 true；否则返回 false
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
  static constexpr size_t kCapacity = 8;  // 必须为 2 的幂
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
// TemporalEnsembler（运行在 500Hz RT 线程内部，零堆分配、零锁）
// 实现：延迟补偿时间索引 + [q_obs, q_targets[0..15]] 连续线性插值 + 指数加权融合
// ============================================================================
class TemporalEnsembler {
 public:
  static constexpr size_t kMaxHistory = 8;

  explicit TemporalEnsembler(float decay_m = 0.45f)
      : decay_m_(std::max(0.0f, decay_m)) {}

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

  // 在任意 500Hz 时刻 now_ts_ns 采样融合后的平滑目标位置 q_out 与前馈速度 dq_out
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

    // age = 0 为最新 Chunk（权重最高 1.0），age 越大权重按 exp(-m * age) 指数衰减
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

      // 连续步长索引 u in [0.0, kChunkHorizon]，自动补偿推理耗时 (t_now - t_obs)
      const double u = std::max(0.0, dt_sec) / kStepSec;
      if (u > static_cast<double>(kChunkHorizon)) {
        continue;  // 该 Chunk 已经越过 800ms 预测时域
      }

      int i0 = static_cast<int>(std::floor(u));
      if (i0 >= kChunkHorizon) {
        i0 = kChunkHorizon - 1;
      }
      const int i1 = i0 + 1;
      const float alpha = std::clamp(static_cast<float>(u - static_cast<double>(i0)), 0.0f, 1.0f);

      const double w = std::exp(-static_cast<double>(decay_m_) * static_cast<double>(age));
      for (int j = 0; j < kNumJoints; ++j) {
        const float p0 = (i0 == 0) ? c.q_obs[j] : c.q_targets[static_cast<size_t>(i0 - 1)][j];
        const float p1 = c.q_targets[static_cast<size_t>(i1 - 1)][j];
        const float q_interp = (1.0f - alpha) * p0 + alpha * p1;
        const float dq_interp = (p1 - p0) / static_cast<float>(kStepSec);

        q_acc[j] += w * static_cast<double>(q_interp);
        dq_acc[j] += w * static_cast<double>(dq_interp);
      }
      weight_sum += w;
    }

    if (weight_sum <= 1e-12) {
      return false;
    }

    const double inv_w = 1.0 / weight_sum;
    for (int j = 0; j < kNumJoints; ++j) {
      q_out[j] = static_cast<float>(q_acc[j] * inv_w);
      dq_out[j] = static_cast<float>(dq_acc[j] * inv_w);
    }
    return true;
  }

 private:
  float decay_m_ = 0.45f;
  std::array<ActionChunk, kMaxHistory> history_{};
  size_t head_ = 0;
  size_t count_ = 0;
  int64_t latest_publish_ns_ = 0;
};

}  // namespace embodied
```

---

## 3. 完整源码：多层安全状态机 `include/safety_fsm.hpp` 与 `src/safety_fsm.cpp`

真机具身系统里，神经网络永远只能给出“**建议指令（Proposal）**”，而不能直接决定下发给伺服的“**执行指令（Actuation）**”。`SafetyFSM` 强制实施五态迁移逻辑：

```text
  [INIT] ──(6轴CAN全部在线)──► [READY] ──(收到首帧新鲜VLA Chunk)──► [ACTIVE]
                                  │                                   │  ▲
                         (CAN超时>20ms)         (CAN超时>20ms 或 VLA超时>150ms)
                                  ▼                                   ▼  │ (持续健康300ms
                            [DAMPING_SAFE] ◄──────────────────────────┘  │  且速度收敛后
                            (Kp=0, Kd=3.5 纯阻尼卸荷)                     │  重新锁存 q 恢复)
                                  │
                     (硬件故障码 != 0 或 实测力矩 > 16.0 N·m)
                                  ▼
                           [ESTOP_LATCHED]  (永久锁死纯阻尼，仅允许人工 reset_estop)
```

### `include/safety_fsm.hpp`

请创建 `embodied-vla/include/safety_fsm.hpp`：

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <string>

#include "robot_types.hpp"

namespace embodied {

class SafetyFSM {
 public:
  explicit SafetyFSM(SafetyLimits limits = SafetyLimits{}, bool auto_recover = true);

  // 每个 500Hz 控制拍强制调用：执行状态迁移、看门狗监控与四层运动限幅
  JointCommand filter_command(int64_t now_ts_ns,
                              const JointState& state,
                              bool has_policy_target,
                              int64_t latest_policy_publish_ns,
                              const std::array<float, kNumJoints>& raw_q_des,
                              const std::array<float, kNumJoints>& raw_dq_des,
                              const std::array<float, kNumJoints>& raw_tau_ff);

  void trigger_estop(const std::string& reason);
  void reset_estop();

  SafetyState state() const { return state_; }
  const std::string& last_fault_reason() const { return last_fault_reason_; }
  uint64_t watchdog_triggers() const { return watchdog_triggers_; }
  uint64_t estop_triggers() const { return estop_triggers_; }
  uint64_t recovery_count() const { return recovery_count_; }
  uint64_t slew_clamps() const { return slew_clamps_; }
  uint64_t limit_clamps() const { return limit_clamps_; }

 private:
  JointCommand make_damping_cmd(int64_t now_ts_ns, const JointState& state, float kd) const;
  bool check_can_fresh(int64_t now_ts_ns, const JointState& state) const;
  bool check_hardware_or_collision_fault(const JointState& state, std::string& reason) const;

  SafetyLimits limits_{};
  bool auto_recover_ = true;
  SafetyState state_ = SafetyState::INIT;
  std::array<float, kNumJoints> last_cmd_q_{};
  int64_t healthy_since_ns_ = 0;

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

请创建 `embodied-vla/src/safety_fsm.cpp`：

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
    cmd.q_des[j] = state.q[j];
    cmd.dq_des[j] = 0.0f;
    cmd.kp[j] = 0.0f;
    cmd.kd[j] = kd;
    cmd.tau_ff[j] = 0.0f;
  }
  return cmd;
}

bool SafetyFSM::check_can_fresh(int64_t now_ts_ns, const JointState& state) const {
  if (!state.valid) {
    return false;
  }
  for (int j = 0; j < kNumJoints; ++j) {
    if (state.last_rx_ns[j] <= 0) {
      return false;
    }
    if ((now_ts_ns - state.last_rx_ns[j]) > limits_.can_timeout_ns) {
      return false;
    }
  }
  return true;
}

bool SafetyFSM::check_hardware_or_collision_fault(const JointState& state,
                                                  std::string& reason) const {
  if (!state.valid) {
    return false;
  }
  for (int j = 0; j < kNumJoints; ++j) {
    if (state.fault_code[j] != 0) {
      std::ostringstream oss;
      oss << "MOTOR_HW_FAULT(joint=" << j
          << ", code=" << static_cast<int>(state.fault_code[j]) << ")";
      reason = oss.str();
      return true;
    }
    if (std::fabs(state.tau[j]) > limits_.collision_torque_nm) {
      std::ostringstream oss;
      oss << "COLLISION_TORQUE_EXCEEDED(joint=" << j
          << ", tau=" << state.tau[j] << " N*m)";
      reason = oss.str();
      return true;
    }
  }
  return false;
}

void SafetyFSM::trigger_estop(const std::string& reason) {
  if (state_ != SafetyState::ESTOP_LATCHED) {
    state_ = SafetyState::ESTOP_LATCHED;
    last_fault_reason_ = reason;
    ++estop_triggers_;
    std::cerr << "[SafetyFSM] !!! ESTOP_LATCHED triggered: " << reason << " !!!\n";
  }
}

void SafetyFSM::reset_estop() {
  if (state_ == SafetyState::ESTOP_LATCHED) {
    state_ = SafetyState::INIT;
    healthy_since_ns_ = 0;
    last_fault_reason_.clear();
    std::cout << "[SafetyFSM] ESTOP manually cleared -> returning to INIT.\n";
  }
}

JointCommand SafetyFSM::filter_command(int64_t now_ts_ns,
                                       const JointState& state,
                                       bool has_policy_target,
                                       int64_t latest_policy_publish_ns,
                                       const std::array<float, kNumJoints>& raw_q_des,
                                       const std::array<float, kNumJoints>& raw_dq_des,
                                       const std::array<float, kNumJoints>& raw_tau_ff) {
  // 最高优先级：任何状态下检测到驱动器硬件报错或碰撞力矩越限，立即锁死 ESTOP
  std::string hw_reason;
  if (state_ != SafetyState::ESTOP_LATCHED &&
      check_hardware_or_collision_fault(state, hw_reason)) {
    trigger_estop(hw_reason);
  }

  if (state_ == SafetyState::ESTOP_LATCHED) {
    return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
  }

  const bool can_fresh = check_can_fresh(now_ts_ns, state);
  const bool policy_fresh =
      has_policy_target &&
      latest_policy_publish_ns > 0 &&
      ((now_ts_ns - latest_policy_publish_ns) <= limits_.policy_timeout_ns);

  // ---------------- 状态 1：INIT ----------------
  if (state_ == SafetyState::INIT) {
    if (can_fresh) {
      last_cmd_q_ = state.q;
      state_ = SafetyState::READY;
      std::cout << "[SafetyFSM] INIT -> READY (all 6 joints CAN feedback online)\n";
    }
    return make_damping_cmd(now_ts_ns, state, 0.5f);
  }

  // ---------------- 状态 2：READY ----------------
  if (state_ == SafetyState::READY) {
    if (!can_fresh) {
      state_ = SafetyState::DAMPING_SAFE;
      last_fault_reason_ = "CAN_FEEDBACK_TIMEOUT";
      ++watchdog_triggers_;
      healthy_since_ns_ = 0;
      std::cerr << "[SafetyFSM] READY -> DAMPING_SAFE (reason: CAN_FEEDBACK_TIMEOUT)\n";
      return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
    }

    if (policy_fresh) {
      last_cmd_q_ = state.q;  // 重新锚定当前位置，确保进入 ACTIVE 第一拍零跳变
      state_ = SafetyState::ACTIVE;
      std::cout << "[SafetyFSM] READY -> ACTIVE (VLA policy stream locked)\n";
    } else {
      JointCommand hold_cmd{};
      hold_cmd.stamp_ns = now_ts_ns;
      for (int j = 0; j < kNumJoints; ++j) {
        hold_cmd.q_des[j] = last_cmd_q_[j];
        hold_cmd.dq_des[j] = 0.0f;
        hold_cmd.kp[j] = 0.5f * limits_.active_kp;
        hold_cmd.kd[j] = limits_.active_kd;
        hold_cmd.tau_ff[j] = 0.0f;
      }
      return hold_cmd;
    }
  }

  // ---------------- 状态 3：DAMPING_SAFE ----------------
  if (state_ == SafetyState::DAMPING_SAFE) {
    if (auto_recover_ && can_fresh && policy_fresh) {
      float max_dq = 0.0f;
      for (int j = 0; j < kNumJoints; ++j) {
        max_dq = std::max(max_dq, std::fabs(state.dq[j]));
      }
      if (max_dq < 0.8f) {
        if (healthy_since_ns_ == 0) {
          healthy_since_ns_ = now_ts_ns;
        } else if ((now_ts_ns - healthy_since_ns_) >= 300'000'000LL) {
          // 连续健康保持 300ms 且关节速度平稳：重新锁存当前位置并平滑恢复 ACTIVE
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

  // ---------------- 状态 4：ACTIVE ----------------
  if (!can_fresh) {
    state_ = SafetyState::DAMPING_SAFE;
    last_fault_reason_ = "CAN_FEEDBACK_TIMEOUT";
    ++watchdog_triggers_;
    healthy_since_ns_ = 0;
    std::cerr << "[SafetyFSM] ACTIVE -> DAMPING_SAFE (Watchdog: CAN feedback stale > "
              << ns_to_ms(limits_.can_timeout_ns) << " ms)\n";
    return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
  }

  if (!policy_fresh) {
    state_ = SafetyState::DAMPING_SAFE;
    last_fault_reason_ = "VLA_POLICY_TIMEOUT";
    ++watchdog_triggers_;
    healthy_since_ns_ = 0;
    std::cerr << "[SafetyFSM] ACTIVE -> DAMPING_SAFE (Watchdog: VLA chunk stale > "
              << ns_to_ms(limits_.policy_timeout_ns) << " ms)\n";
    return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
  }

  // 4 层运动学与动力学安全滤网
  JointCommand out{};
  out.stamp_ns = now_ts_ns;
  for (int j = 0; j < kNumJoints; ++j) {
    // 第 1 层：NaN / Inf 防呆拦截
    if (!std::isfinite(raw_q_des[j]) || !std::isfinite(raw_dq_des[j]) ||
        !std::isfinite(raw_tau_ff[j])) {
      trigger_estop("NON_FINITE_POLICY_COMMAND");
      return make_damping_cmd(now_ts_ns, state, limits_.damping_kd);
    }

    // 第 2 层：关节位置软限位钳制
    float q_target = std::clamp(raw_q_des[j], limits_.q_min[j], limits_.q_max[j]);
    if (q_target != raw_q_des[j]) {
      ++limit_clamps_;
    }

    // 第 3 层：2ms 斜率限制器（Slew-Rate Limiter），彻底杜绝位置阶跃冲击
    const float delta = q_target - last_cmd_q_[j];
    const float clamped_delta =
        std::clamp(delta, -limits_.max_step_delta_rad, limits_.max_step_delta_rad);
    if (clamped_delta != delta) {
      ++slew_clamps_;
    }
    const float q_safe = last_cmd_q_[j] + clamped_delta;
    last_cmd_q_[j] = q_safe;

    // 第 4 层：速度前馈与力矩前馈钳制
    const float dq_safe = std::clamp(raw_dq_des[j], -limits_.max_vel_rad_s, limits_.max_vel_rad_s);
    const float tau_safe = std::clamp(raw_tau_ff[j], -limits_.max_torque_nm, limits_.max_torque_nm);

    out.q_des[j] = q_safe;
    out.dq_des[j] = dq_safe;
    out.kp[j] = limits_.active_kp;
    out.kd[j] = limits_.active_kd;
    out.tau_ff[j] = tau_safe;
  }

  return out;
}

}  // namespace embodied
```

---

## 4. 完整源码：ONNX Runtime C++17 异步策略推理引擎 `include/vla_policy.hpp` 与 `src/vla_policy.cpp`

`VlaPolicy` 在 `load()` 阶段完成模型加载、输入/输出张量名读取与 3 次热身推理，在 `infer()` 热路径中直接把预分配成员数组 `input_buf_` 与 `output_buf_` 封装为 `Ort::Value` 传入 `Ort::Session::Run` 的 **7 参数预分配输出重载**，做到每次 20 Hz 推理**零输出内存分配**。

### `include/vla_policy.hpp`

请创建 `embodied-vla/include/vla_policy.hpp`：

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <onnxruntime_cxx_api.h>

#include "robot_types.hpp"

namespace embodied {

class VlaPolicy {
 public:
  VlaPolicy();
  ~VlaPolicy() = default;

  VlaPolicy(const VlaPolicy&) = delete;
  VlaPolicy& operator=(const VlaPolicy&) = delete;

  bool load(const std::string& onnx_path, int intra_op_threads = 2);
  bool is_loaded() const { return session_ != nullptr; }

  // 零堆分配前向推理：组装 24 维观测 -> ONNX Runtime -> 输出带时间戳 16x6 ActionChunk
  bool infer(const JointState& state,
             const std::array<float, kNumJoints>& target_q,
             uint64_t seq,
             ActionChunk& out_chunk);

  uint64_t infer_count() const { return infer_count_; }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_info_;
  Ort::RunOptions run_opts_;
  std::unique_ptr<Ort::Session> session_;

  std::string input_name_;
  std::string output_name_;

  // 预分配静态 IO 缓冲区，推理热路径彻底零 malloc
  std::array<float, kObsDim> input_buf_{};
  std::array<float, kChunkHorizon * kNumJoints> output_buf_{};
  std::array<int64_t, 2> input_shape_{1, kObsDim};
  std::array<int64_t, 3> output_shape_{1, kChunkHorizon, kNumJoints};

  uint64_t infer_count_ = 0;
};

}  // namespace embodied
```

### `src/vla_policy.cpp`

请创建 `embodied-vla/src/vla_policy.cpp`：

```cpp
#include "vla_policy.hpp"

#include <cmath>
#include <iostream>

namespace embodied {

VlaPolicy::VlaPolicy()
    : env_(ORT_LOGGING_LEVEL_WARNING, "EmbodiedCtrlVLA"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      run_opts_() {}

bool VlaPolicy::load(const std::string& onnx_path, int intra_op_threads) {
  try {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intra_op_threads > 0 ? intra_op_threads : 1);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);

    session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name_alloc = session_->GetInputNameAllocated(0, allocator);
    auto out_name_alloc = session_->GetOutputNameAllocated(0, allocator);
    input_name_ = in_name_alloc.get();
    output_name_ = out_name_alloc.get();

    // 验证输入输出维度与 Step 1 契约完全匹配
    const auto in_dims = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out_dims = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_dims.size() != 2 || in_dims[1] != kObsDim ||
        out_dims.size() != 3 || out_dims[1] != kChunkHorizon || out_dims[2] != kNumJoints) {
      std::cerr << "[VlaPolicy] Unexpected ONNX tensor shape! Expected obs=[1," << kObsDim
                << "], action_chunk=[1," << kChunkHorizon << "," << kNumJoints << "]\n";
      session_.reset();
      return false;
    }

    // 预热 3 次，提前完成 ONNX Runtime 内存池与线程池初始化
    JointState dummy_state{};
    dummy_state.valid = true;
    dummy_state.stamp_ns = now_ns();
    std::array<float, kNumJoints> dummy_goal{};
    ActionChunk warmup_chunk{};
    for (int i = 0; i < 3; ++i) {
      if (!infer(dummy_state, dummy_goal, 0, warmup_chunk)) {
        session_.reset();
        return false;
      }
    }
    infer_count_ = 0;

    std::cout << "[VlaPolicy] Loaded '" << onnx_path << "' (input='" << input_name_
              << "', output='" << output_name_ << "', intra_threads=" << intra_op_threads
              << ", warmup=" << warmup_chunk.infer_ms << " ms)\n";
    return true;
  } catch (const Ort::Exception& e) {
    std::cerr << "[VlaPolicy] ONNX Runtime load error: " << e.what() << "\n";
    session_.reset();
    return false;
  }
}

bool VlaPolicy::infer(const JointState& state,
                      const std::array<float, kNumJoints>& target_q,
                      uint64_t seq,
                      ActionChunk& out_chunk) {
  if (!session_) {
    return false;
  }

  // 与 Step 1 Python 训练脚本完全对齐的 24 维观测张量组装：
  // [0..5]=q, [6..11]=dq, [12..17]=target_q, [18..23]=tanh(target_q - q)
  for (int j = 0; j < kNumJoints; ++j) {
    input_buf_[static_cast<size_t>(j)] = state.q[j];
    input_buf_[static_cast<size_t>(kNumJoints + j)] = state.dq[j];
    input_buf_[static_cast<size_t>(2 * kNumJoints + j)] = target_q[j];
    input_buf_[static_cast<size_t>(3 * kNumJoints + j)] = std::tanh(target_q[j] - state.q[j]);
  }

  out_chunk.seq = seq;
  out_chunk.obs_ts_ns = (state.stamp_ns > 0) ? state.stamp_ns : now_ns();
  out_chunk.q_obs = state.q;
  out_chunk.valid = false;

  try {
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, input_buf_.data(), input_buf_.size(),
        input_shape_.data(), input_shape_.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, output_buf_.data(), output_buf_.size(),
        output_shape_.data(), output_shape_.size());

    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};

    const int64_t t0 = now_ns();
    session_->Run(run_opts_, in_names, &input_tensor, 1, out_names, &output_tensor, 1);
    const int64_t t1 = now_ns();

    // 拷贝并校验所有 16*6 浮点数为有限值，防止 NaN 渗透到伺服层
    for (int k = 0; k < kChunkHorizon; ++k) {
      for (int j = 0; j < kNumJoints; ++j) {
        const float val = output_buf_[static_cast<size_t>(k * kNumJoints + j)];
        if (!std::isfinite(val)) {
          std::cerr << "[VlaPolicy] Non-finite output detected at step=" << k
                    << ", joint=" << j << "\n";
          return false;
        }
        out_chunk.q_targets[static_cast<size_t>(k)][static_cast<size_t>(j)] = val;
      }
    }

    out_chunk.infer_ms = ns_to_ms(t1 - t0);
    out_chunk.publish_ts_ns = t1;
    out_chunk.valid = true;
    ++infer_count_;
    return true;
  } catch (const Ort::Exception& e) {
    std::cerr << "[VlaPolicy] Inference exception: " << e.what() << "\n";
    return false;
  }
}

}  // namespace embodied
```

---

## 5. 本步架构核验

至此，项目最核心的三大软件工程壁垒（无锁跨线程缓冲与时序融合、五态双看门狗安全状态机、零堆分配 ONNX Runtime 策略引擎）已全部完成。接下来进入最终合龙阶段 —— **[Step 4：500Hz 确定性主控闭环、可选 ROS 2 Jazzy 桥接、CMake 构建与故障验收压测 →](/projects/embodied-vla/step4-rt-loop-ros2-and-build)**。
