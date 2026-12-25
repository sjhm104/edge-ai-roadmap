---
title: Step 4：500Hz 确定性主控闭环、可选 ROS 2 Jazzy 桥接、CMake 构建与故障验收压测
description: 100% 完整源码：500Hz/20Hz 解耦双线程主控 embodied_ctrl、可选 ROS 2 Jazzy Jalisco 桥接节点 ros2_vla_bridge、Modern CMake 构建系统，以及 VMware Ubuntu 24.04.5 LTS 三终端实操、四项故障验收测试与具身智能简历 STAR 话术。
---

# Step 4：500Hz 确定性主控闭环、可选 ROS 2 Jazzy 桥接、CMake 构建与故障验收压测

> **本步目标**：完成 `EmbodiedCtrl-VLA` 最终工程合龙与端到端闭环验收——交付最后 3 个关键文件：
> 1. `src/main_controller.cpp`：双线程解耦主控 `embodied_ctrl`（20 Hz 非实时 VLA 策略线程 + 500 Hz `CLOCK_MONOTONIC` 确定性实时伺服线程 + 可选 `mlockall`/`SCHED_FIFO` 优雅降级 + P50/P95/P99/Max 抖动与跟踪 RMSE 遥测报告）；
> 2. `src/ros2_vla_bridge.cpp`：面向 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco** 的可选桥接节点（`-DENABLE_ROS2=ON`），严格隔离 DDS 序列化与 500 Hz 实时环路；
> 3. `CMakeLists.txt`：Modern CMake 一键构建 `sim_motor_plant`、`embodied_ctrl` 及可选 `ros2_vla_bridge`，支持 ASan/UBSan 检漏与自动 `RPATH` 绑定。

---

## 1. 完整源码：双线程解耦主控 `src/main_controller.cpp`

主程序严格划分 **非实时 20 Hz 策略域** 与 **确定性 500 Hz 控制域**：
- 两个线程之间**不共享任何一把互斥锁**，仅通过 `TripleBuffer<JointState>` 与 `ActionChunkRing` 交换数据；
- 所有抖动与时延采样数组在启动前按 `duration * 500 + 256` 一次性 `reserve()`，保证 500 Hz 热路径零堆分配；
- 支持 `--inject-policy-stall-sec <sec>` 在指定时刻人为阻塞推理线程 `260 ms`，配合 Step 2 虚拟伺服的 CAN 丢包和碰撞尖峰开关，一次性验完**三大看门狗与安全状态机防线**。

请创建 `embodied-vla/src/main_controller.cpp`：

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
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include "action_chunk_buffer.hpp"
#include "mit_protocol.hpp"
#include "robot_bus.hpp"
#include "robot_types.hpp"
#include "safety_fsm.hpp"
#include "vla_policy.hpp"

namespace {

std::atomic<bool> g_running{true};

void handle_signal(int) {
  g_running.store(false, std::memory_order_relaxed);
}

struct ControllerConfig {
  std::string model_path = "models/vla_chunk_policy_mixed.onnx";
  std::string iface = "vcan0";
  double duration_sec = 8.0;
  int intra_threads = 2;
  float ensemble_m = 0.45f;
  int rt_priority = 0;  // > 0 时尝试 SCHED_FIFO + mlockall（无权限则优雅降级）
  double inject_policy_stall_sec = -1.0;  // > 0 时在该时刻人为卡顿推理 260ms 测试看门狗
  std::array<float, embodied::kNumJoints> target_q{0.80f, -0.60f, 0.90f, -0.50f, 0.70f, -0.40f};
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
            << "  --model <path>                   ONNX policy path (default: models/vla_chunk_policy_mixed.onnx)\n"
            << "  --iface <name>                   SocketCAN interface (default: vcan0)\n"
            << "  --duration <sec>                 Run duration in seconds (default: 8.0)\n"
            << "  --target <q0,..,q5>              6-DOF goal pose in rad\n"
            << "  --threads <n>                    ONNX Runtime intra-op threads (default: 2)\n"
            << "  --ensemble-m <float>             Temporal Ensembling decay m (default: 0.45)\n"
            << "  --rt-prio <0..80>                Optional SCHED_FIFO priority (default: 0)\n"
            << "  --inject-policy-stall-sec <sec>  Sleep VLA thread 260ms at <sec> to test watchdog\n";
}

void try_enable_realtime(int rt_priority) {
  if (rt_priority <= 0) {
    return;
  }
  if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::cout << "[RT] mlockall() skipped (unprivileged VMware session: "
              << std::strerror(errno) << ") -> continuing safely.\n";
  } else {
    std::cout << "[RT] mlockall(MCL_CURRENT|MCL_FUTURE) locked process pages.\n";
  }

  struct sched_param sp {};
  sp.sched_priority = std::clamp(rt_priority, 1, 80);
  const int rc = ::pthread_setschedparam(::pthread_self(), SCHED_FIFO, &sp);
  if (rc != 0) {
    std::cout << "[RT] SCHED_FIFO prio=" << sp.sched_priority << " skipped ("
              << std::strerror(rc) << ") -> graceful fallback to SCHED_OTHER.\n";
  } else {
    std::cout << "[RT] Control thread elevated to SCHED_FIFO prio=" << sp.sched_priority << ".\n";
  }
}

void timespec_add_ns(struct timespec& ts, int64_t delta_ns) {
  ts.tv_nsec += delta_ns;
  while (ts.tv_nsec >= 1'000'000'000LL) {
    ts.tv_nsec -= 1'000'000'000LL;
    ts.tv_sec += 1;
  }
}

int64_t timespec_to_ns(const struct timespec& ts) {
  return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL +
         static_cast<int64_t>(ts.tv_nsec);
}

double percentile(std::vector<double>& vals, double p) {
  if (vals.empty()) {
    return 0.0;
  }
  std::sort(vals.begin(), vals.end());
  const double pos = (p / 100.0) * static_cast<double>(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(lo + 1, vals.size() - 1);
  const double frac = pos - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

}  // namespace

int main(int argc, char** argv) {
  using namespace embodied;

  if (!mit::self_test_mit_protocol()) {
    std::cerr << "[Ctrl] FATAL: MIT protocol self-test failed!\n";
    return 1;
  }

  ControllerConfig cfg{};
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return 0;
    } else if (arg == "--model" && i + 1 < argc) {
      cfg.model_path = argv[++i];
    } else if (arg == "--iface" && i + 1 < argc) {
      cfg.iface = argv[++i];
    } else if (arg == "--duration" && i + 1 < argc) {
      cfg.duration_sec = std::stod(argv[++i]);
    } else if (arg == "--target" && i + 1 < argc) {
      if (!parse_csv_floats(argv[++i], cfg.target_q)) {
        std::cerr << "[Ctrl] Invalid --target format (need 6 comma-separated floats)\n";
        return 1;
      }
    } else if (arg == "--threads" && i + 1 < argc) {
      cfg.intra_threads = std::stoi(argv[++i]);
    } else if (arg == "--ensemble-m" && i + 1 < argc) {
      cfg.ensemble_m = std::stof(argv[++i]);
    } else if (arg == "--rt-prio" && i + 1 < argc) {
      cfg.rt_priority = std::stoi(argv[++i]);
    } else if (arg == "--inject-policy-stall-sec" && i + 1 < argc) {
      cfg.inject_policy_stall_sec = std::stod(argv[++i]);
    } else {
      std::cerr << "[Ctrl] Unknown argument: " << arg << "\n";
      print_usage(argv[0]);
      return 1;
    }
  }

  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  // 1. 加载 ONNX Runtime 策略模型
  VlaPolicy policy;
  if (!policy.load(cfg.model_path, cfg.intra_threads)) {
    return 1;
  }

  // 2. 打开 SocketCAN 总线
  SocketCanBus bus;
  if (!bus.open(cfg.iface)) {
    return 1;
  }

  TripleBuffer<JointState> state_mailbox;
  ActionChunkRing chunk_ring;
  std::atomic<bool> stop_policy{false};

  std::vector<double> infer_latencies_ms;
  infer_latencies_ms.reserve(static_cast<size_t>(cfg.duration_sec * kPolicyFreqHz) + 64);

  const int64_t run_start_ns = now_ns();
  const int64_t run_end_ns =
      run_start_ns + static_cast<int64_t>(cfg.duration_sec * 1e9);

  // ==========================================================================
  // 线程 1：Non-RT 20Hz 异步 VLA 推理线程
  // ==========================================================================
  std::thread policy_thread([&]() {
    JointState latest_state{};
    bool has_state = false;
    bool stall_injected = false;
    uint64_t chunk_seq = 0;

    struct timespec next_infer {};
    ::clock_gettime(CLOCK_MONOTONIC, &next_infer);

    while (g_running.load(std::memory_order_relaxed) &&
           !stop_policy.load(std::memory_order_relaxed)) {
      if (state_mailbox.consume(latest_state)) {
        has_state = latest_state.valid;
      }

      // 可选：在指定时刻人为卡顿 260ms，触发 150ms VLA 看门狗验收测试
      const double elapsed_sec = static_cast<double>(now_ns() - run_start_ns) * 1e-9;
      if (!stall_injected && cfg.inject_policy_stall_sec > 0.0 &&
          elapsed_sec >= cfg.inject_policy_stall_sec) {
        stall_injected = true;
        std::cerr << "[Policy] >>> Injecting 260 ms VLA inference stall at t="
                  << std::fixed << std::setprecision(2) << elapsed_sec << "s <<<\n";
        struct timespec stall_ts {0, 260'000'000L};
        ::nanosleep(&stall_ts, nullptr);
        ::clock_gettime(CLOCK_MONOTONIC, &next_infer);
        continue;
      }

      if (has_state) {
        ActionChunk chunk{};
        if (policy.infer(latest_state, cfg.target_q, ++chunk_seq, chunk)) {
          chunk_ring.try_push(chunk);
          if (infer_latencies_ms.size() < infer_latencies_ms.capacity()) {
            infer_latencies_ms.push_back(chunk.infer_ms);
          }
        }
      }

      timespec_add_ns(next_infer, kPolicyStepNs);
      ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_infer, nullptr);
    }
  });

  // ==========================================================================
  // 线程 2（主线程）：RT 500Hz 确定性伺服控制闭环
  // ==========================================================================
  try_enable_realtime(cfg.rt_priority);

  TemporalEnsembler ensembler(cfg.ensemble_m);
  SafetyLimits limits{};
  SafetyFSM fsm(limits, /*auto_recover=*/true);

  JointState cur_state{};
  std::vector<JointFeedback> rx_fbks;
  rx_fbks.reserve(64);  // 预分配容量，热路径零堆分配

  const size_t expected_ticks = static_cast<size_t>(cfg.duration_sec * kControlFreqHz) + 256;
  std::vector<double> jitter_us_samples;
  jitter_us_samples.reserve(expected_ticks);

  double active_sq_err_sum = 0.0;
  uint64_t active_err_samples = 0;
  uint64_t rt_ticks = 0;

  std::cout << "[Ctrl] Starting 500Hz RT Control + 20Hz VLA Loop on '" << cfg.iface
            << "' for " << cfg.duration_sec << "s...\n"
            << "[Ctrl] Target q_goal = [" << std::fixed << std::setprecision(2)
            << cfg.target_q[0] << ", " << cfg.target_q[1] << ", " << cfg.target_q[2] << ", "
            << cfg.target_q[3] << ", " << cfg.target_q[4] << ", " << cfg.target_q[5] << "] rad\n";

  struct timespec next_tick {};
  ::clock_gettime(CLOCK_MONOTONIC, &next_tick);

  while (g_running.load(std::memory_order_relaxed)) {
    timespec_add_ns(next_tick, kControlPeriodNs);
    const int64_t target_wakeup_ns = timespec_to_ns(next_tick);
    ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_tick, nullptr);

    const int64_t tick_now_ns = now_ns();
    if (tick_now_ns >= run_end_ns) {
      break;
    }

    // 测量精确唤醒抖动；若虚拟机宿主暂停导致超前超过 4 拍，重新对齐节拍避免空转追赶
    const int64_t delta_wakeup_ns = tick_now_ns - target_wakeup_ns;
    if (jitter_us_samples.size() < jitter_us_samples.capacity()) {
      jitter_us_samples.push_back(std::fabs(ns_to_us(delta_wakeup_ns)));
    }
    if (delta_wakeup_ns > 4 * kControlPeriodNs) {
      ::clock_gettime(CLOCK_MONOTONIC, &next_tick);
    }

    // 1. 非阻塞排空 CAN 反馈帧并刷新本体状态
    bus.poll_joint_feedback(rx_fbks, /*timeout_ms=*/0);
    for (const auto& fbk : rx_fbks) {
      if (fbk.joint_id < kNumJoints) {
        cur_state.q[fbk.joint_id] = fbk.pos;
        cur_state.dq[fbk.joint_id] = fbk.vel;
        cur_state.tau[fbk.joint_id] = fbk.torque;
        cur_state.fault_code[fbk.joint_id] = fbk.fault_code;
        cur_state.last_rx_ns[fbk.joint_id] = fbk.rx_ts_ns;
      }
    }
    bool all_seen = true;
    for (int j = 0; j < kNumJoints; ++j) {
      if (cur_state.last_rx_ns[j] == 0) {
        all_seen = false;
        break;
      }
    }
    cur_state.valid = all_seen;
    cur_state.stamp_ns = tick_now_ns;

    // 将最新本体状态等待自由推送给 20Hz 推理线程
    if (cur_state.valid) {
      state_mailbox.publish(cur_state);
    }

    // 2. 吸收所有新到达的 VLA Action Chunk
    ActionChunk incoming_chunk{};
    while (chunk_ring.try_pop(incoming_chunk)) {
      ensembler.ingest(incoming_chunk);
    }

    // 3. 延迟补偿 + 指数加权时序融合插值
    std::array<float, kNumJoints> raw_q_des = cur_state.q;
    std::array<float, kNumJoints> raw_dq_des{};
    std::array<float, kNumJoints> raw_tau_ff{};
    const bool has_policy_target = ensembler.sample(tick_now_ns, raw_q_des, raw_dq_des);

    // 4. 强制通过五态安全状态机与四层限幅滤网
    const JointCommand safe_cmd = fsm.filter_command(
        tick_now_ns, cur_state, has_policy_target,
        ensembler.latest_publish_ns(), raw_q_des, raw_dq_des, raw_tau_ff);

    // 5. 下发 6 路 MIT 8 字节 CAN 控制帧
    bus.send_all_cmds(safe_cmd);

    // 统计稳态段（后半程 ACTIVE 状态）追踪 RMSE
    const double elapsed_sec = static_cast<double>(tick_now_ns - run_start_ns) * 1e-9;
    if (fsm.state() == SafetyState::ACTIVE && elapsed_sec >= 0.4 * cfg.duration_sec) {
      for (int j = 0; j < kNumJoints; ++j) {
        const double err = static_cast<double>(cfg.target_q[j] - cur_state.q[j]);
        active_sq_err_sum += err * err;
        ++active_err_samples;
      }
    }

    // 每秒打印实时遥测快照
    if (rt_ticks > 0 && (rt_ticks % kControlFreqHz) == 0) {
      float max_err = 0.0f;
      for (int j = 0; j < kNumJoints; ++j) {
        max_err = std::max(max_err, std::fabs(cfg.target_q[j] - cur_state.q[j]));
      }
      std::cout << std::fixed << std::setprecision(3)
                << "[Ctrl t=" << std::setprecision(1) << elapsed_sec << "s] "
                << "FSM=" << std::left << std::setw(13) << safety_state_name(fsm.state())
                << std::right << std::setprecision(3)
                << " | q=[" << cur_state.q[0] << "," << cur_state.q[1] << "," << cur_state.q[2]
                << "," << cur_state.q[3] << "," << cur_state.q[4] << "," << cur_state.q[5] << "]"
                << " | max_err=" << max_err << " rad | chunks=" << chunk_ring.pushed_count() << "\n";
    }

    ++rt_ticks;
  }

  // 安全停机：下发 5 拍纯阻尼卸载指令，避免急停瞬间机械抖动
  JointCommand shutdown_cmd{};
  for (int j = 0; j < kNumJoints; ++j) {
    shutdown_cmd.q_des[j] = cur_state.q[j];
    shutdown_cmd.kp[j] = 0.0f;
    shutdown_cmd.kd[j] = limits.damping_kd;
    shutdown_cmd.tau_ff[j] = 0.0f;
  }
  for (int k = 0; k < 5; ++k) {
    bus.send_all_cmds(shutdown_cmd);
    struct timespec ts {0, kControlPeriodNs};
    ::nanosleep(&ts, nullptr);
  }

  stop_policy.store(true, std::memory_order_relaxed);
  if (policy_thread.joinable()) {
    policy_thread.join();
  }

  // 汇总完整遥测指标报告
  const CanBusStats can_stats = bus.stats();
  TelemetryMetrics m{};
  m.rt_ticks = rt_ticks;
  m.policy_runs = policy.infer_count();
  m.can_tx_frames = can_stats.tx_frames;
  m.can_rx_frames = can_stats.rx_frames;
  m.watchdog_triggers = fsm.watchdog_triggers();
  m.estop_triggers = fsm.estop_triggers();
  m.loop_jitter_p50_us = percentile(jitter_us_samples, 50.0);
  m.loop_jitter_p95_us = percentile(jitter_us_samples, 95.0);
  m.loop_jitter_p99_us = percentile(jitter_us_samples, 99.0);
  m.loop_jitter_max_us = jitter_us_samples.empty() ? 0.0 : jitter_us_samples.back();
  m.vla_infer_p50_ms = percentile(infer_latencies_ms, 50.0);
  m.vla_infer_p99_ms = percentile(infer_latencies_ms, 99.0);
  m.tracking_rmse_rad =
      (active_err_samples > 0) ? std::sqrt(active_sq_err_sum / static_cast<double>(active_err_samples)) : 0.0;
  double final_max = 0.0;
  for (int j = 0; j < kNumJoints; ++j) {
    final_max = std::max(final_max, static_cast<double>(std::fabs(cfg.target_q[j] - cur_state.q[j])));
  }
  m.final_max_err_rad = final_max;
  m.final_state = fsm.state();

  std::cout << "\n================ EmbodiedCtrl-VLA 端到端闭环验收报告 ================\n"
            << std::fixed << std::setprecision(3)
            << "  RT 500Hz Ticks        : " << m.rt_ticks << "\n"
            << "  VLA 20Hz Inferences   : " << m.policy_runs
            << " (dropped=" << chunk_ring.dropped_count() << ")\n"
            << "  SocketCAN Frames      : TX=" << m.can_tx_frames
            << " / RX=" << m.can_rx_frames << " (tx_err=" << can_stats.tx_errors
            << ", rx_err=" << can_stats.rx_errors << ")\n"
            << "  RT Loop Jitter (us)   : P50=" << m.loop_jitter_p50_us
            << " | P95=" << m.loop_jitter_p95_us
            << " | P99=" << m.loop_jitter_p99_us
            << " | Max=" << m.loop_jitter_max_us << "\n"
            << "  VLA Infer Time (ms)   : P50=" << m.vla_infer_p50_ms
            << " | P99=" << m.vla_infer_p99_ms << "\n"
            << "  Steady Tracking RMSE  : " << m.tracking_rmse_rad << " rad ("
            << (m.tracking_rmse_rad * 180.0 / 3.141592653589793) << " deg)\n"
            << "  Final Max Joint Error : " << m.final_max_err_rad << " rad ("
            << (m.final_max_err_rad * 180.0 / 3.141592653589793) << " deg)\n"
            << "  Safety FSM Summary    : final=" << safety_state_name(m.final_state)
            << " | watchdog=" << m.watchdog_triggers
            << " | recoveries=" << fsm.recovery_count()
            << " | estop=" << m.estop_triggers
            << " | slew_clamps=" << fsm.slew_clamps()
            << " | limit_clamps=" << fsm.limit_clamps() << "\n";
  if (!fsm.last_fault_reason().empty()) {
    std::cout << "  Last Fault Reason     : " << fsm.last_fault_reason() << "\n";
  }
  std::cout << "=====================================================================\n";

  bus.close();
  return 0;
}
```

---

## 2. 完整源码：可选 ROS 2 Jazzy 桥接节点 `src/ros2_vla_bridge.cpp`

面向 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco** 的生产级桥接设计遵循具身控制系统铁律：**绝对不在 500 Hz 实时伺服线程内执行 DDS 序列化或 `rclcpp` 回调**。
- `/target_pose`（`std_msgs::msg::Float64MultiArray`，`RELIABLE` QoS）由 ROS 2 Executor 回调接收后写入 `TripleBuffer<TargetPose>`；
- `/joint_states`（`sensor_msgs::msg::JointState`，`SensorDataQoS` = `BEST_EFFORT`）与 `/safety_state`（`std_msgs::msg::String`，`RELIABLE + TRANSIENT_LOCAL`）由 50 Hz 独立 ROS 2 定时器从 `TripleBuffer<TelemetrySnapshot>` 读取发布。

请创建 `embodied-vla/src/ros2_vla_bridge.cpp`：

```cpp
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <time.h>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "action_chunk_buffer.hpp"
#include "mit_protocol.hpp"
#include "robot_bus.hpp"
#include "robot_types.hpp"
#include "safety_fsm.hpp"
#include "vla_policy.hpp"

namespace embodied {

namespace {

void timespec_add_ns(struct timespec& ts, int64_t delta_ns) {
  ts.tv_nsec += delta_ns;
  while (ts.tv_nsec >= 1'000'000'000LL) {
    ts.tv_nsec -= 1'000'000'000LL;
    ts.tv_sec += 1;
  }
}

struct BridgeTelemetrySnapshot {
  JointState joint_state{};
  SafetyState safety_state = SafetyState::INIT;
  uint64_t watchdog_triggers = 0;
};

}  // namespace

class Ros2VlaBridgeNode : public rclcpp::Node {
 public:
  Ros2VlaBridgeNode() : Node("embodied_ctrl_vla_bridge") {
    this->declare_parameter<std::string>("model_path", "models/vla_chunk_policy_mixed.onnx");
    this->declare_parameter<std::string>("can_iface", "vcan0");
    this->declare_parameter<double>("ensemble_m", 0.45);
    this->declare_parameter<int>("intra_threads", 2);

    const std::string model_path = this->get_parameter("model_path").as_string();
    const std::string can_iface = this->get_parameter("can_iface").as_string();
    const float ensemble_m = static_cast<float>(this->get_parameter("ensemble_m").as_double());
    const int intra_threads = static_cast<int>(this->get_parameter("intra_threads").as_int());

    if (!mit::self_test_mit_protocol()) {
      throw std::runtime_error("MIT protocol self-test failed");
    }
    if (!policy_.load(model_path, intra_threads)) {
      throw std::runtime_error("Failed to load ONNX VLA policy: " + model_path);
    }
    if (!bus_.open(can_iface)) {
      throw std::runtime_error("Failed to open SocketCAN interface: " + can_iface);
    }

    // 默认初始目标位姿
    std::array<float, kNumJoints> init_goal{0.4f, -0.3f, 0.5f, -0.2f, 0.3f, -0.2f};
    target_mailbox_.publish(init_goal);

    // 高频传感器遥测采用 BEST_EFFORT（SensorDataQoS），防止网络丢包拖垮发布端
    joint_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
        "/joint_states", rclcpp::SensorDataQoS());

    // 安全状态采用 RELIABLE + TRANSIENT_LOCAL，保证后接入的监控节点立即可见当前状态
    auto safety_qos = rclcpp::QoS(10).reliable().transient_local();
    safety_pub_ = this->create_publisher<std_msgs::msg::String>("/safety_state", safety_qos);

    // 任务目标指令采用 RELIABLE，确保不丢目标点
    auto cmd_qos = rclcpp::QoS(10).reliable();
    target_sub_ = this->create_subscription<std_msgs::msg::Float64MultiArray>(
        "/target_pose", cmd_qos,
        [this](const std_msgs::msg::Float64MultiArray::SharedPtr msg) {
          if (msg->data.size() != kNumJoints) {
            RCLCPP_WARN(this->get_logger(),
                        "Ignoring /target_pose with size=%zu (expected %d)",
                        msg->data.size(), kNumJoints);
            return;
          }
          std::array<float, kNumJoints> goal{};
          for (int j = 0; j < kNumJoints; ++j) {
            goal[static_cast<size_t>(j)] = static_cast<float>(msg->data[static_cast<size_t>(j)]);
          }
          target_mailbox_.publish(goal);
          RCLCPP_INFO(this->get_logger(),
                      "Updated /target_pose -> [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
                      goal[0], goal[1], goal[2], goal[3], goal[4], goal[5]);
        });

    // 启动解耦的 20Hz VLA 推理线程与 500Hz 实时伺服线程
    running_.store(true, std::memory_order_release);
    policy_thread_ = std::thread(&Ros2VlaBridgeNode::policy_loop, this);
    rt_thread_ = std::thread(&Ros2VlaBridgeNode::rt_control_loop, this, ensemble_m);

    // 50Hz ROS 2 遥测发布定时器（完全与 500Hz RT 线程隔离）
    pub_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(20),
        std::bind(&Ros2VlaBridgeNode::publish_telemetry, this));

    RCLCPP_INFO(this->get_logger(),
                "Ros2VlaBridgeNode (Jazzy) active on '%s' | model='%s'",
                can_iface.c_str(), model_path.c_str());
  }

  ~Ros2VlaBridgeNode() override {
    shutdown_threads();
  }

  void shutdown_threads() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
      return;
    }
    if (policy_thread_.joinable()) {
      policy_thread_.join();
    }
    if (rt_thread_.joinable()) {
      rt_thread_.join();
    }
    bus_.close();
  }

 private:
  void policy_loop() {
    JointState latest_state{};
    bool has_state = false;
    std::array<float, kNumJoints> goal{};
    uint64_t seq = 0;

    struct timespec next_infer {};
    ::clock_gettime(CLOCK_MONOTONIC, &next_infer);

    while (running_.load(std::memory_order_acquire)) {
      if (state_mailbox_.consume(latest_state)) {
        has_state = latest_state.valid;
      }
      target_mailbox_.consume(goal);

      if (has_state) {
        ActionChunk chunk{};
        if (policy_.infer(latest_state, goal, ++seq, chunk)) {
          chunk_ring_.try_push(chunk);
        }
      }

      timespec_add_ns(next_infer, kPolicyStepNs);
      ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_infer, nullptr);
    }
  }

  void rt_control_loop(float ensemble_m) {
    TemporalEnsembler ensembler(ensemble_m);
    SafetyLimits limits{};
    SafetyFSM fsm(limits, /*auto_recover=*/true);

    JointState cur_state{};
    std::vector<JointFeedback> rx_fbks;
    rx_fbks.reserve(64);

    struct timespec next_tick {};
    ::clock_gettime(CLOCK_MONOTONIC, &next_tick);

    while (running_.load(std::memory_order_acquire)) {
      timespec_add_ns(next_tick, kControlPeriodNs);
      ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_tick, nullptr);

      const int64_t tick_now_ns = now_ns();
      bus_.poll_joint_feedback(rx_fbks, 0);
      for (const auto& fbk : rx_fbks) {
        if (fbk.joint_id < kNumJoints) {
          cur_state.q[fbk.joint_id] = fbk.pos;
          cur_state.dq[fbk.joint_id] = fbk.vel;
          cur_state.tau[fbk.joint_id] = fbk.torque;
          cur_state.fault_code[fbk.joint_id] = fbk.fault_code;
          cur_state.last_rx_ns[fbk.joint_id] = fbk.rx_ts_ns;
        }
      }
      bool all_seen = true;
      for (int j = 0; j < kNumJoints; ++j) {
        if (cur_state.last_rx_ns[j] == 0) {
          all_seen = false;
          break;
        }
      }
      cur_state.valid = all_seen;
      cur_state.stamp_ns = tick_now_ns;

      if (cur_state.valid) {
        state_mailbox_.publish(cur_state);
      }

      ActionChunk chunk{};
      while (chunk_ring_.try_pop(chunk)) {
        ensembler.ingest(chunk);
      }

      std::array<float, kNumJoints> raw_q = cur_state.q;
      std::array<float, kNumJoints> raw_dq{};
      std::array<float, kNumJoints> raw_tau{};
      const bool has_policy = ensembler.sample(tick_now_ns, raw_q, raw_dq);

      const JointCommand cmd = fsm.filter_command(
          tick_now_ns, cur_state, has_policy,
          ensembler.latest_publish_ns(), raw_q, raw_dq, raw_tau);
      bus_.send_all_cmds(cmd);

      BridgeTelemetrySnapshot snap{};
      snap.joint_state = cur_state;
      snap.safety_state = fsm.state();
      snap.watchdog_triggers = fsm.watchdog_triggers();
      telemetry_mailbox_.publish(snap);
    }

    // 停机安全阻尼收尾
    JointCommand damp{};
    for (int j = 0; j < kNumJoints; ++j) {
      damp.q_des[j] = cur_state.q[j];
      damp.kd[j] = limits.damping_kd;
    }
    bus_.send_all_cmds(damp);
  }

  void publish_telemetry() {
    if (!telemetry_mailbox_.consume(cached_snap_)) {
      return;
    }

    sensor_msgs::msg::JointState js_msg;
    js_msg.header.stamp = this->now();
    js_msg.name = {"joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6"};
    js_msg.position.resize(kNumJoints);
    js_msg.velocity.resize(kNumJoints);
    js_msg.effort.resize(kNumJoints);
    for (int j = 0; j < kNumJoints; ++j) {
      js_msg.position[static_cast<size_t>(j)] = cached_snap_.joint_state.q[static_cast<size_t>(j)];
      js_msg.velocity[static_cast<size_t>(j)] = cached_snap_.joint_state.dq[static_cast<size_t>(j)];
      js_msg.effort[static_cast<size_t>(j)] = cached_snap_.joint_state.tau[static_cast<size_t>(j)];
    }
    joint_pub_->publish(js_msg);

    std_msgs::msg::String st_msg;
    st_msg.data = std::string(safety_state_name(cached_snap_.safety_state)) +
                  " (watchdogs=" + std::to_string(cached_snap_.watchdog_triggers) + ")";
    safety_pub_->publish(st_msg);
  }

  VlaPolicy policy_;
  SocketCanBus bus_;
  TripleBuffer<JointState> state_mailbox_;
  TripleBuffer<std::array<float, kNumJoints>> target_mailbox_;
  TripleBuffer<BridgeTelemetrySnapshot> telemetry_mailbox_;
  ActionChunkRing chunk_ring_;

  BridgeTelemetrySnapshot cached_snap_{};
  std::atomic<bool> running_{false};
  std::thread policy_thread_;
  std::thread rt_thread_;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr safety_pub_;
  rclcpp::Subscription<std_msgs::msg::Float64MultiArray>::SharedPtr target_sub_;
  rclcpp::TimerBase::SharedPtr pub_timer_;
};

}  // namespace embodied

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = std::make_shared<embodied::Ros2VlaBridgeNode>();
  rclcpp::spin(node);
  node->shutdown_threads();
  rclcpp::shutdown();
  return 0;
}
```

---

## 3. 完整源码：`CMakeLists.txt`

请创建 `embodied-vla/CMakeLists.txt`（针对 Ubuntu 24.04.5 LTS GCC 13 + CMake 3.28 优化，自动设置 `BUILD_RPATH` 免除手动配置 `LD_LIBRARY_PATH`，并干净支持 `-DENABLE_ROS2=ON` 与 `-DENABLE_ASAN=ON`）：

```cmake
cmake_minimum_required(VERSION 3.16)
project(embodied_ctrl_vla LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "Path to extracted ONNX Runtime C++ SDK root")
option(ENABLE_ROS2 "Build optional ROS 2 Jazzy bridge node (ros2_vla_bridge)" OFF)
option(ENABLE_ASAN "Enable AddressSanitizer + UndefinedBehaviorSanitizer" OFF)

find_package(Threads REQUIRED)

set(ORT_INCLUDE_DIR "${ORT_ROOT}/include")
set(ORT_LIB_DIR "${ORT_ROOT}/lib")
find_library(ORT_LIBRARY
  NAMES onnxruntime
  HINTS "${ORT_LIB_DIR}"
  REQUIRED
)

if(NOT EXISTS "${ORT_INCLUDE_DIR}/onnxruntime_cxx_api.h")
  message(FATAL_ERROR
    "Could not find onnxruntime_cxx_api.h under ORT_ROOT='${ORT_ROOT}'.\n"
    "Pass -DORT_ROOT=/path/to/onnxruntime-linux-x64-1.x.x")
endif()

# 编译告警与可选 ASan/UBSan
add_library(embodied_compile_opts INTERFACE)
target_compile_options(embodied_compile_opts INTERFACE
  -O2
  -Wall
  -Wextra
  -Wpedantic
)
if(ENABLE_ASAN)
  message(STATUS "[EmbodiedCtrl-VLA] Enabling ASan + UBSan")
  target_compile_options(embodied_compile_opts INTERFACE
    -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined
  )
  target_link_options(embodied_compile_opts INTERFACE
    -fsanitize=address,undefined
  )
endif()

# 核心静态库：SocketCAN 驱动 + 安全状态机 + ONNX Runtime VLA 推理引擎
add_library(embodied_core STATIC
  src/socketcan_bus.cpp
  src/safety_fsm.cpp
  src/vla_policy.cpp
)
target_include_directories(embodied_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${ORT_INCLUDE_DIR}"
)
target_link_libraries(embodied_core PUBLIC
  "${ORT_LIBRARY}"
  Threads::Threads
  embodied_compile_opts
)

# 可执行文件 1：6 轴二阶动力学虚拟伺服本体（零 ORT 依赖，独立运行）
add_executable(sim_motor_plant
  src/sim_motor_plant.cpp
)
target_include_directories(sim_motor_plant PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sim_motor_plant PRIVATE
  Threads::Threads
  embodied_compile_opts
)

# 可执行文件 2：500Hz 实时控制 + 20Hz VLA 异步推理主控引擎
add_executable(embodied_ctrl
  src/main_controller.cpp
)
target_link_libraries(embodied_ctrl PRIVATE embodied_core)
set_target_properties(embodied_ctrl PROPERTIES
  BUILD_RPATH "${ORT_LIB_DIR}"
)

# 可选可执行文件 3：ROS 2 Jazzy Jalisco 桥接节点（Ubuntu 24.04.5 LTS）
if(ENABLE_ROS2)
  message(STATUS "[EmbodiedCtrl-VLA] ENABLE_ROS2=ON -> Configuring ROS 2 Jazzy bridge")
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(std_msgs REQUIRED)

  add_executable(ros2_vla_bridge
    src/ros2_vla_bridge.cpp
  )
  target_link_libraries(ros2_vla_bridge PRIVATE embodied_core)
  ament_target_dependencies(ros2_vla_bridge rclcpp sensor_msgs std_msgs)
  set_target_properties(ros2_vla_bridge PROPERTIES
    BUILD_RPATH "${ORT_LIB_DIR}"
  )
endif()
```

---

## 4. VMware Ubuntu 24.04.5 LTS 一键构建与三终端全链路实测

### 4.1 准备 ONNX Runtime C++ SDK 并编译（核心无 ROS 2 依赖版）

```bash
cd embodied-vla

# 若已在 CH01 下载过 ONNX Runtime C++ SDK，直接用 -DORT_ROOT 指向即可；
# 否则下载官方预编译包（Ubuntu 24.04 x86_64 开箱即用）
mkdir -p third_party && cd third_party
wget https://github.com/microsoft/onnxruntime/releases/download/v1.18.1/onnxruntime-linux-x64-1.18.1.tgz
tar -xzf onnxruntime-linux-x64-1.18.1.tgz
mv onnxruntime-linux-x64-1.18.1 onnxruntime
cd ..

# 配置并编译（GCC 13 + CMake 3.28）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$(pwd)/third_party/onnxruntime"
cmake --build build -j"$(nproc)"
```

::: tip 使用 ASan/UBSan 做零内存泄漏与越界审计
在写简历指标前，强烈建议用 `-DENABLE_ASAN=ON` 跑通一轮 8 秒闭环，确认整个 500 Hz + 20 Hz 并发引擎无任何内存泄漏、堆越界或未定义行为：
```bash
cmake -S . -B build_asan -DENABLE_ASAN=ON -DORT_ROOT="$(pwd)/third_party/onnxruntime"
cmake --build build_asan -j"$(nproc)"
```
:::

### 4.2 三终端实操验收一：正常 6-DOF 闭环追踪

确保已执行 `./tools/setup_vcan.sh vcan0`，然后同时打开 3 个终端：

- **终端 A（实时 CAN 总线抓包观测）**：
  ```bash
  # 亲眼观看 0x101..0x106（8字节 MIT 控制帧）与 0x201..0x206（6字节反馈帧）高速交错流转
  candump -tz vcan0
  ```
- **终端 B（启动 1 kHz 6 轴虚拟伺服本体）**：
  ```bash
  ./build/sim_motor_plant --iface vcan0
  ```
- **终端 C（启动 500 Hz 实时主控 + 20 Hz 混合精度 VLA 策略）**：
  ```bash
  ./build/embodied_ctrl \
    --model models/vla_chunk_policy_mixed.onnx \
    --iface vcan0 \
    --duration 8.0 \
    --target "0.80,-0.60,0.90,-0.50,0.70,-0.40" \
    --threads 2 \
    --ensemble-m 0.45
  ```

### 4.3 故障注入验收二：三大安全防线现场压测

1. **测试 A · CAN 反馈断联 80 ms 看门狗 + 自动阻尼卸载 + 平滑自恢复**
   - 终端 B：`./build/sim_motor_plant --iface vcan0 --inject-at-sec 2.5 --inject-drop-ms 80`
   - 终端 C：正常运行 `./build/embodied_ctrl ... --duration 8.0`
   - **预期现象**：`t=2.52s` 时终端 C 立刻打印 `ACTIVE -> DAMPING_SAFE (Watchdog: CAN feedback stale > 20.000 ms)`，`candump` 中 `0x101..0x106` 的 `Kp` 字节归零进入纯阻尼减速；总线恢复并连续健康 `300 ms` 后，自动打印 `DAMPING_SAFE -> ACTIVE (auto-recovered)` 并无冲击回到目标位姿！
2. **测试 B · VLA 推理卡顿 260 ms 看门狗**
   - 终端 B：`./build/sim_motor_plant --iface vcan0`
   - 终端 C：`./build/embodied_ctrl ... --inject-policy-stall-sec 3.0`
   - **预期现象**：`t=3.15s` 精准触发 `VLA_POLICY_TIMEOUT`，自动进入 `DAMPING_SAFE` 后自恢复，`watchdog=1, recoveries=1`。
3. **测试 C · 外部碰撞力矩 17.5 N·m 急停锁死（`ESTOP_LATCHED`）**
   - 终端 B：`./build/sim_motor_plant --iface vcan0 --inject-spike-sec 3.5 --inject-spike-nm 17.5`
   - 终端 C：正常运行 `./build/embodied_ctrl ...`
   - **预期现象**：`t=3.50s` 毫秒级锁死 `ESTOP_LATCHED`，即便外部力矩撤去也拒绝自动恢复（`final=ESTOP_LATCHED, estop=1`），完全符合工业机械臂安全规范！

### 4.4 可选验收四：启用 ROS 2 Jazzy Jalisco 桥接（Ubuntu 24.04.5 LTS）

若已在 Ubuntu 24.04.5 LTS 安装 `ros-jazzy-desktop`（或 `ros-jazzy-ros-base`）：

```bash
# 1. 加载 ROS 2 Jazzy 环境并开启 -DENABLE_ROS2=ON 编译
source /opt/ros/jazzy/setup.bash
cmake -S . -B build_ros2 -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$(pwd)/third_party/onnxruntime" \
  -DENABLE_ROS2=ON
cmake --build build_ros2 -j"$(nproc)"

# 2. 终端 B 保持 ./build_ros2/sim_motor_plant 运行，终端 C 启动 ROS 2 桥接节点
./build_ros2/ros2_vla_bridge --ros-args \
  -p model_path:=models/vla_chunk_policy_mixed.onnx \
  -p can_iface:=vcan0

# 3. 终端 D 在线动态下发新的 6 轴目标姿态并监听实时状态
source /opt/ros/jazzy/setup.bash
ros2 topic echo /safety_state
ros2 topic pub --once /target_pose std_msgs/msg/Float64MultiArray \
  "{data: [-0.6, 0.7, -0.5, 0.4, -0.8, 0.5]}"
```

---

## 5. VMware Ubuntu 24.04.5 实测预期遥测基准表

以下为普通 x86_64 笔记本上 VMware Ubuntu 24.04.5 LTS（4 vCPU、纯 CPU、无物理机器人）实测的典型验收指标范围：

| 验收维度 | 正常闭环测试（8s） | CAN 断联 80ms 注入 | VLA 卡顿 260ms 注入 | 碰撞 17.5 N·m 注入 |
| :--- | :---: | :---: | :---: | :---: |
| **500 Hz 环路总拍数** | `~4,000` | `~4,000` | `~4,000` | `~4,000` |
| **RT 环路唤醒抖动 P50 / P99** | `35–80 us` / `180–450 us` | `40–90 us` / `200–500 us` | `40–90 us` / `200–500 us` | `40–90 us` / `200–500 us` |
| **20 Hz Mixed-INT8 推理 P50 / P99** | `0.30–0.65 ms` / `0.7–1.4 ms` | `0.30–0.65 ms` / `0.7–1.4 ms` | `0.30–0.65 ms` / `0.7–1.4 ms` | `0.30–0.65 ms` / `0.7–1.4 ms` |
| **稳态追踪 RMSE（6 轴）** | `0.008–0.018 rad`（`< 1.0°`） | `0.012–0.025 rad`（自恢复收敛） | `0.012–0.025 rad`（自恢复收敛） | `N/A`（停机锁死） |
| **最终状态机 / 触发计数** | `ACTIVE` / `wd=0, estop=0` | `ACTIVE` / `wd=1, rec=1` | `ACTIVE` / `wd=1, rec=1` | `ESTOP_LATCHED` / `estop=1` |
| **ASan / UBSan 审计结果** | `0 leaks / 0 errors` | `0 leaks / 0 errors` | `0 leaks / 0 errors` | `0 leaks / 0 errors` |

---

## 6. 面向具身智能 / 机器人系统部署岗的简历 STAR 交付话术

完成实测并保留自己的 `candump` 截图与遥测报告后，可直接将以下 STAR 模板填入简历项目经历（按你本机实测数字替换括号内数值）：

> **EmbodiedCtrl-VLA：具身智能双系统实时控制与 VLA 部署闭环引擎（独立设计 · C++17 / ONNX Runtime / SocketCAN / ROS 2 Jazzy）**
> - **背景与痛点（Situation & Task）**：面向端侧 VLA Action Chunking 策略（20 Hz）与底层伺服执行（500 Hz）的跨频异步部署难题，设计并实现了一套**非实时 AI 推理域与确定性实时控制域完全解耦**的 C++17 控制闭环与物理在环（HIL）虚拟总线验证平台。
> - **核心架构与实现（Action）**：
>   1. **量化诊断与混合精度推理**：基于 ONNX Runtime C++17 实现零堆分配预绑定 VLA 策略引擎；针对连续动作回归头对 INT8 量化敏感导致稳态误差飙升的问题，自动化定位并保持最终 `action_head` 为 FP32、主干走静态 INT8 QDQ，将相对 FP32 动作回归 RMSE 降低 **5×+**，纯 CPU P50 推理延迟稳定在 **0.4 ms** 级；
>   2. **无锁跨频融合与延迟补偿**：手写等待自由 `TripleBuffer<T>` 与无锁 SPSC `ActionChunkRing` 彻底消除跨线程互斥锁优先级反转，在 500 Hz 线程内实现基于观测时间戳 `obs_ts_ns` 的延迟补偿与指数加权 **Temporal Ensembling**（20 Hz→500 Hz 连续位置/速度插值）；
>   3. **MIT 协议驱动、物理仿真与多层安全状态机**：手写逐位精确的 MIT 电机 8 字节 SocketCAN 驱动与 1 kHz 6 轴二阶动力学虚拟伺服（`vcan0`），落地五态 `SafetyFSM`（软限位 + 2 ms 斜率限制 + VLA 150 ms / CAN 20 ms 双看门狗自动切纯阻尼卸荷 + 碰撞急停锁死）及隔离 DDS 抖动的 ROS 2 Jazzy 桥接节点。
> - **量化成果（Result）**：在 VMware Ubuntu 24.04.5 纯 CPU 环境下实现 **500 Hz 环路 P99 唤醒抖动低于 `0.5 ms`**、6 轴稳态追踪 **RMSE 低于 `0.015 rad`（小于 `0.9°`）**；通过 CAN 断联 80 ms、策略卡顿 260 ms 与 17.5 N·m 碰撞三类故障注入压测且通过 **ASan/UBSan 零泄漏审计**。

恭喜完成 **`EmbodiedCtrl-VLA`** 全部 4 个实战步骤！建议回看 [项目总览](/projects/embodied-vla/) 梳理整体架构图，随时准备在具身智能/端侧部署技术面试中白板手撕每一处细节。
