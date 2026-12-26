---
title: Step 5：500 Hz 闭环主程、ROS 2 Jazzy 桥接、Modern CMake 与 STAR 简历模板
description: 100% 完整源码：集成重力前馈补偿、Cubic Hermite 双缓冲、6 态主动阻尼 FSM 与 CRC32 黑匣子的 500Hz 主控 embodied_ctrl，可选 ROS 2 Jazzy Jalisco 隔离桥接节点 ros2_vla_bridge，Modern CMakeLists.txt，3 终端 4 故障场景验收命令与具身智能求职 STAR 简历模板。
---

# Step 5：500 Hz 闭环主程、ROS 2 Jazzy 桥接、Modern CMake 与 STAR 简历模板

> **本步目标**：完成 `EmbodiedCtrl-VLA Pro` 全部 **24 个文件**的最终合龙与端到端验收——交付最后 **3 个完整源码文件**：
> 1. `src/main_controller.cpp`：20 Hz / 500 Hz 无锁双线程闭环主控 `embodied_ctrl`，集成 **MIT/运动学启动自检、重力前馈补偿（支持 `--no-gravity-comp` A/B 对比）、Cubic Hermite 时序融合、6 态主动阻尼 FSM、故障触发 CRC32 黑匣子落盘、末端笛卡尔误差与任务级收斂指标（`settled_within_20mm` / `hold_time_ms` / `settling_time_ms`）** 及 `--inject-policy-stall-sec` 策略卡顿注入；
> 2. `src/ros2_vla_bridge.cpp`：面向 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco** 的隔离桥接节点（`-DENABLE_ROS2=ON`；生态注记：`ROS 2 Lyrical Luth` 已于 2026 年 5 月发布，本项目仍严格以 Jazzy 为目标基线）；
> 3. `CMakeLists.txt`：Modern CMake 一键支持 `-DORT_ROOT` / `-DUSE_MUJOCO`（`mujoco-4.2.0`） / `-DENABLE_ROS2` / `-DENABLE_ASAN`，并自动写入 `BUILD_RPATH`。

---

## 1. 完整源码：500 Hz 闭环主程 `src/main_controller.cpp`

请创建 `embodied-ctrl-vla-pro/src/main_controller.cpp`：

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
#include <thread>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include "action_chunk_buffer.hpp"
#include "blackbox_recorder.hpp"
#include "kinematics_ik.hpp"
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
  std::string blackbox_path = "blackbox_dump.bin";
  double duration_sec = 8.0;
  int intra_threads = 2;
  float ensemble_m = 0.45f;
  bool use_gravity_comp = true;
  bool use_cubic_interp = true;
  int rt_priority = 0;
  double inject_policy_stall_sec = -1.0;
  std::array<float, embodied::kNumJoints> target_q{0.80f, -0.60f, 0.90f, -0.50f, 0.70f, -0.40f};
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
            << "  --model <path>                   ONNX policy path (default: models/vla_chunk_policy_mixed.onnx)\n"
            << "  --iface <name>                   SocketCAN interface (default: vcan0)\n"
            << "  --blackbox-out <path>            CRC32 blackbox dump file (default: blackbox_dump.bin)\n"
            << "  --duration <sec>                 Run duration in seconds (default: 8.0)\n"
            << "  --target <q0,..,q5>              6-DOF goal pose in rad\n"
            << "  --threads <n>                    ONNX Runtime intra-op threads (default: 2)\n"
            << "  --ensemble-m <float>             Temporal Ensembling decay m (default: 0.45)\n"
            << "  --interp <cubic|linear>          Upsampling mode (default: cubic)\n"
            << "  --no-gravity-comp                Disable tau_g(q) feedforward (for A/B test)\n"
            << "  --rt-prio <0..80>                Optional SCHED_FIFO priority (default: 0)\n"
            << "  --inject-policy-stall-sec <sec>  Sleep VLA thread 260ms at <sec> to test watchdog\n";
}

void try_enable_realtime(int rt_priority) {
  if (rt_priority <= 0) {
    return;
  }
  if (::mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::cout << "[RT] mlockall() skipped (unprivileged VM session: "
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
  std::string kin_err;
  if (!kinematics::self_test_kinematics(&kin_err)) {
    std::cerr << "[Ctrl] FATAL: Kinematics self-test failed: " << kin_err << "\n";
    return 1;
  }
  std::cout << "[SelfTest] PASS: MIT 8B protocol + 6-DOF FK/Jacobian/Gravity/DLS-IK\n";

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
    } else if (arg == "--blackbox-out" && i + 1 < argc) {
      cfg.blackbox_path = argv[++i];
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
    } else if (arg == "--interp" && i + 1 < argc) {
      const std::string m = argv[++i];
      if (m == "cubic") {
        cfg.use_cubic_interp = true;
      } else if (m == "linear") {
        cfg.use_cubic_interp = false;
      } else {
        std::cerr << "[Ctrl] Invalid --interp value: " << m << " (use cubic or linear)\n";
        return 1;
      }
    } else if (arg == "--no-gravity-comp") {
      cfg.use_gravity_comp = false;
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

  VlaPolicy policy;
  if (!policy.load(cfg.model_path, cfg.intra_threads)) {
    return 1;
  }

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
  const int64_t run_end_ns = run_start_ns + static_cast<int64_t>(cfg.duration_sec * 1e9);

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

  TemporalEnsembler ensembler(
      cfg.ensemble_m,
      cfg.use_cubic_interp ? InterpMode::CUBIC_HERMITE : InterpMode::LINEAR);
  SafetyLimits limits{};
  SafetyFSM fsm(limits, /*auto_recover=*/true);
  BlackboxRecorder blackbox(2048);  // 预分配 4.096s @ 500Hz，热路径零 malloc

  JointState cur_state{};
  std::vector<JointFeedback> rx_fbks;
  rx_fbks.reserve(64);

  const size_t expected_ticks = static_cast<size_t>(cfg.duration_sec * kControlFreqHz) + 256;
  std::vector<double> jitter_us_samples;
  jitter_us_samples.reserve(expected_ticks);

  double active_sq_err_sum = 0.0;
  uint64_t active_err_samples = 0;
  uint64_t rt_ticks = 0;

  // 任务级验收指标：末端误差 <= 20 mm 且连续保持 >= 200 ms（100 拍 @ 500 Hz）
  constexpr double kSettleEeThreshM = 0.020;
  constexpr int64_t kSettleHoldNs = 200'000'000LL;
  int64_t active_enter_ns = -1;
  int64_t within_20mm_since_ns = -1;
  int64_t current_hold_ns = 0;
  int64_t max_hold_ns = 0;
  bool settled_within_20mm = false;
  double settling_time_ms = -1.0;

  const kinematics::Pose goal_ee = kinematics::compute_fk(cfg.target_q);
  std::cout << "[Ctrl] Starting 500Hz RT + 20Hz VLA on '" << cfg.iface
            << "' | interp=" << (cfg.use_cubic_interp ? "cubic_hermite" : "linear")
            << " | gravity_comp=" << (cfg.use_gravity_comp ? "ON" : "OFF") << "\n"
            << "[Ctrl] Goal q=[" << std::fixed << std::setprecision(2)
            << cfg.target_q[0] << "," << cfg.target_q[1] << "," << cfg.target_q[2] << ","
            << cfg.target_q[3] << "," << cfg.target_q[4] << "," << cfg.target_q[5]
            << "] rad | EE_xyz=[" << std::setprecision(3)
            << goal_ee.pos.x << "," << goal_ee.pos.y << "," << goal_ee.pos.z << "] m\n";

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

    const int64_t delta_wakeup_ns = tick_now_ns - target_wakeup_ns;
    if (jitter_us_samples.size() < jitter_us_samples.capacity()) {
      jitter_us_samples.push_back(std::fabs(ns_to_us(delta_wakeup_ns)));
    }
    if (delta_wakeup_ns > 4 * kControlPeriodNs) {
      ::clock_gettime(CLOCK_MONOTONIC, &next_tick);
    }

    // 1. 非阻塞排空 CAN 反馈帧 (0x201..0x206)
    bus.poll_joint_feedback(rx_fbks, /*timeout_ms=*/0);
    for (const auto& fbk : rx_fbks) {
      if (fbk.joint_id < kNumJoints) {
        const size_t idx = static_cast<size_t>(fbk.joint_id);
        cur_state.q[idx] = fbk.pos;
        cur_state.dq[idx] = fbk.vel;
        cur_state.tau[idx] = fbk.torque;
        cur_state.fault_code[idx] = fbk.fault_code;
        cur_state.last_rx_ns[idx] = fbk.rx_ts_ns;
      }
    }
    bool all_seen = true;
    for (int j = 0; j < kNumJoints; ++j) {
      if (cur_state.last_rx_ns[static_cast<size_t>(j)] == 0) {
        all_seen = false;
        break;
      }
    }
    cur_state.valid = all_seen;
    cur_state.stamp_ns = tick_now_ns;

    if (cur_state.valid) {
      state_mailbox.publish(cur_state);
    }

    // 2. 吸收所有新到达的 ActionChunk 并执行延迟补偿 + Cubic Hermite 上采样融合
    ActionChunk incoming_chunk{};
    while (chunk_ring.try_pop(incoming_chunk)) {
      ensembler.ingest(incoming_chunk);
    }
    std::array<float, kNumJoints> raw_q_des = cur_state.q;
    std::array<float, kNumJoints> raw_dq_des{};
    std::array<float, kNumJoints> raw_tau_ff{};
    const bool has_policy_target = ensembler.sample(tick_now_ns, raw_q_des, raw_dq_des);

    // 3. 叠加 6 轴连杆重力前馈补偿 tau_g(q)
    if (cfg.use_gravity_comp && cur_state.valid) {
      raw_tau_ff = kinematics::gravity_torque(cur_state.q);
    }

    // 4. 强制通过 6 状态主动阻尼 SafetyFSM 与四层安全滤网
    const int64_t latest_pub_ns = ensembler.latest_publish_ns();
    const JointCommand safe_cmd = fsm.filter_command(
        tick_now_ns, cur_state, has_policy_target,
        latest_pub_ns, raw_q_des, raw_dq_des, raw_tau_ff);

    // 5. 写入零堆分配黑匣子环形缓冲；首次故障边沿触发立即冻结 CRC32 落盘
    const uint16_t policy_age_ms = (latest_pub_ns > 0 && tick_now_ns > latest_pub_ns)
                                       ? static_cast<uint16_t>(std::min<int64_t>(65535, (tick_now_ns - latest_pub_ns) / 1'000'000LL))
                                       : 65535;
    blackbox.record(tick_now_ns, static_cast<uint32_t>(rt_ticks),
                    fsm.state(), fsm.last_fault_flags(), policy_age_ms,
                    cur_state, safe_cmd);

    FaultReason fault_code = FaultReason::NONE;
    if (fsm.consume_fault_trigger(fault_code)) {
      blackbox.freeze_and_dump(cfg.blackbox_path, fault_code, tick_now_ns);
    }

    // 6. 下发 6 路 MIT 8B CAN 控制帧 (0x101..0x106)
    bus.send_all_cmds(safe_cmd);

    const double elapsed_sec = static_cast<double>(tick_now_ns - run_start_ns) * 1e-9;
    double tick_ee_err_m = -1.0;
    if (cur_state.valid && fsm.state() == SafetyState::ACTIVE) {
      if (active_enter_ns < 0) {
        active_enter_ns = tick_now_ns;
      }
      tick_ee_err_m = kinematics::vec3_distance(goal_ee.pos, kinematics::compute_fk(cur_state.q).pos);
      if (tick_ee_err_m <= kSettleEeThreshM) {
        if (within_20mm_since_ns < 0) {
          within_20mm_since_ns = tick_now_ns;
        }
        current_hold_ns = tick_now_ns - within_20mm_since_ns;
        if (current_hold_ns > max_hold_ns) {
          max_hold_ns = current_hold_ns;
        }
        if (!settled_within_20mm && current_hold_ns >= kSettleHoldNs) {
          settled_within_20mm = true;
          settling_time_ms = ns_to_ms(within_20mm_since_ns - active_enter_ns);
        }
      } else {
        within_20mm_since_ns = -1;
        current_hold_ns = 0;
      }
    } else if (within_20mm_since_ns >= 0) {
      within_20mm_since_ns = -1;
      current_hold_ns = 0;
    }

    if (fsm.state() == SafetyState::ACTIVE && elapsed_sec >= 0.4 * cfg.duration_sec) {
      for (int j = 0; j < kNumJoints; ++j) {
        const double err = static_cast<double>(cfg.target_q[static_cast<size_t>(j)] - cur_state.q[static_cast<size_t>(j)]);
        active_sq_err_sum += err * err;
        ++active_err_samples;
      }
    }

    if (rt_ticks > 0 && (rt_ticks % kControlFreqHz) == 0) {
      float max_err = 0.0f;
      for (int j = 0; j < kNumJoints; ++j) {
        max_err = std::max(max_err, std::fabs(cfg.target_q[static_cast<size_t>(j)] - cur_state.q[static_cast<size_t>(j)]));
      }
      const double ee_err_mm = ((tick_ee_err_m >= 0.0)
                                    ? tick_ee_err_m
                                    : kinematics::vec3_distance(goal_ee.pos, kinematics::compute_fk(cur_state.q).pos)) * 1000.0;
      std::cout << std::fixed << std::setprecision(3)
                << "[Ctrl t=" << std::setprecision(1) << elapsed_sec << "s] "
                << "FSM=" << std::left << std::setw(13) << safety_state_name(fsm.state())
                << std::right << std::setprecision(3)
                << " | max_err=" << max_err << " rad"
                << " | ee_err=" << std::setprecision(1) << ee_err_mm << " mm"
                << " | chunks=" << chunk_ring.pushed_count() << "\n";
    }

    ++rt_ticks;
  }

  // 若全程零故障未触发冻结，则在正常结束时落盘一份可供解码验证的黑匣子快照
  if (!blackbox.is_frozen()) {
    blackbox.freeze_and_dump(cfg.blackbox_path, FaultReason::NONE, now_ns());
  }

  // 安全停机：下发 5 拍纯阻尼卸荷指令
  JointCommand shutdown_cmd{};
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    shutdown_cmd.q_des[idx] = cur_state.q[idx];
    shutdown_cmd.kp[idx] = 0.0f;
    shutdown_cmd.kd[idx] = limits.damping_kd;
    shutdown_cmd.tau_ff[idx] = 0.0f;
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

  const CanBusStats can_stats = bus.stats();
  TelemetryMetrics m{};
  m.rt_ticks = rt_ticks;
  m.policy_runs = policy.infer_count();
  m.can_tx_frames = can_stats.tx_frames;
  m.can_rx_frames = can_stats.rx_frames;
  m.watchdog_triggers = fsm.watchdog_triggers();
  m.estop_triggers = fsm.estop_triggers();
  m.blackbox_freezes = blackbox.freeze_count();
  m.loop_jitter_p50_us = percentile(jitter_us_samples, 50.0);
  m.loop_jitter_p95_us = percentile(jitter_us_samples, 95.0);
  m.loop_jitter_p99_us = percentile(jitter_us_samples, 99.0);
  m.loop_jitter_max_us = jitter_us_samples.empty() ? 0.0 : jitter_us_samples.back();
  m.vla_infer_p50_ms = percentile(infer_latencies_ms, 50.0);
  m.vla_infer_p99_ms = percentile(infer_latencies_ms, 99.0);
  m.tracking_rmse_rad = (active_err_samples > 0)
                            ? std::sqrt(active_sq_err_sum / static_cast<double>(active_err_samples))
                            : 0.0;
  double final_max = 0.0;
  for (int j = 0; j < kNumJoints; ++j) {
    final_max = std::max(final_max, static_cast<double>(std::fabs(cfg.target_q[static_cast<size_t>(j)] - cur_state.q[static_cast<size_t>(j)])));
  }
  m.final_max_err_rad = final_max;
  m.final_ee_err_m = kinematics::vec3_distance(goal_ee.pos, kinematics::compute_fk(cur_state.q).pos);
  m.final_state = fsm.state();

  const double hold_time_ms = ns_to_ms(max_hold_ns);
  const double goal_success_rate_pct = settled_within_20mm ? 100.0 : 0.0;

  std::cout << "\n================ EmbodiedCtrl-VLA Pro 闭环验收报告 ================\n"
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
            << "  Final Max / EE Error  : " << m.final_max_err_rad << " rad | "
            << std::setprecision(2) << (m.final_ee_err_m * 1000.0) << " mm\n"
            << "  Goal Reach (<=20mm)   : "
            << "settled_within_20mm=" << (settled_within_20mm ? "true" : "false")
            << " | success_rate=" << std::setprecision(1) << goal_success_rate_pct << "%"
            << " | hold_time_ms=" << hold_time_ms
            << " | settle_ms=";
  if (settled_within_20mm) {
    std::cout << settling_time_ms;
  } else {
    std::cout << "N/A";
  }
  std::cout << "\n"
            << "  Safety FSM Summary    : final=" << safety_state_name(m.final_state)
            << " | watchdog=" << m.watchdog_triggers
            << " | recoveries=" << fsm.recovery_count()
            << " | estop=" << m.estop_triggers
            << " | slew_clamps=" << fsm.slew_clamps()
            << " | limit_clamps=" << fsm.limit_clamps() << "\n"
            << "  Blackbox Dump         : " << cfg.blackbox_path
            << " (freezes=" << m.blackbox_freezes << ")\n";
  if (!fsm.last_fault_reason().empty()) {
    std::cout << "  Last Fault Reason     : " << fsm.last_fault_reason() << "\n";
  }
  std::cout << "===================================================================\n";

  bus.close();
  return 0;
}
```

---

## 2. 完整源码：可选 ROS 2 Jazzy 隔离桥接节点 `src/ros2_vla_bridge.cpp`

面向 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy Jalisco** 的桥接设计严格遵守实时隔离铁律：**绝不在 500 Hz 伺服线程内执行 DDS 序列化或 `rclcpp` 回调**，全部通过 Wait-Free `TripleBuffer<T>` 隔离（详见 [ROS 2 Jazzy 与 DDS 零拷贝](/embodied/tutorials/01-ros2-jazzy-dds-zerocopy)）。

::: info 与真实 `ros2_control` 插件的衔接说明
为了降低零外部依赖学习与单独调试成本，`ros2_vla_bridge.cpp` 采用独立 `rclcpp::Node` 直接承载 `SocketCanBus` 与双线程闭环。若后续需接入 **MoveIt 2 / `controller_manager` 生态**，可按 [ros2_control 与硬件抽象](/embodied/tutorials/03-ros2-control-and-hardware-abstraction) 的标准范式，将 `IRobotBus` / `SocketCanBus` 封装进 `hardware_interface::SystemInterface` 插件（在 `on_activate()` 打开总线、`read()` 非阻塞排空反馈、`write()` 下发 MIT 帧），并保持 `ros2_control` `controller_manager` 的实时周期与上层 VLA `ActionChunk` 异步隔离。
:::

请创建 `embodied-ctrl-vla-pro/src/ros2_vla_bridge.cpp`：

```cpp
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <time.h>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "action_chunk_buffer.hpp"
#include "blackbox_recorder.hpp"
#include "kinematics_ik.hpp"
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
  kinematics::Vec3 ee_pos{};
  SafetyState safety_state = SafetyState::INIT;
  uint64_t watchdog_triggers = 0;
};

}  // namespace

class Ros2VlaBridgeNode : public rclcpp::Node {
 public:
  Ros2VlaBridgeNode() : Node("embodied_ctrl_vla_pro_bridge") {
    this->declare_parameter<std::string>("model_path", "models/vla_chunk_policy_mixed.onnx");
    this->declare_parameter<std::string>("can_iface", "vcan0");
    this->declare_parameter<std::string>("blackbox_path", "blackbox_ros2.bin");
    this->declare_parameter<double>("ensemble_m", 0.45);
    this->declare_parameter<int>("intra_threads", 2);
    this->declare_parameter<bool>("gravity_comp", true);

    const std::string model_path = this->get_parameter("model_path").as_string();
    const std::string can_iface = this->get_parameter("can_iface").as_string();
    blackbox_path_ = this->get_parameter("blackbox_path").as_string();
    const float ensemble_m = static_cast<float>(this->get_parameter("ensemble_m").as_double());
    const int intra_threads = static_cast<int>(this->get_parameter("intra_threads").as_int());
    gravity_comp_ = this->get_parameter("gravity_comp").as_bool();

    if (!mit::self_test_mit_protocol()) {
      throw std::runtime_error("MIT protocol self-test failed");
    }
    std::string kin_err;
    if (!kinematics::self_test_kinematics(&kin_err)) {
      throw std::runtime_error("Kinematics self-test failed: " + kin_err);
    }
    if (!policy_.load(model_path, intra_threads)) {
      throw std::runtime_error("Failed to load ONNX VLA policy: " + model_path);
    }
    if (!bus_.open(can_iface)) {
      throw std::runtime_error("Failed to open SocketCAN interface: " + can_iface);
    }

    std::array<float, kNumJoints> init_goal{0.4f, -0.3f, 0.5f, -0.2f, 0.3f, -0.2f};
    target_mailbox_.publish(init_goal);

    joint_pub_ = this->create_publisher<sensor_msgs::msg::JointState>(
        "/joint_states", rclcpp::SensorDataQoS());

    ee_pub_ = this->create_publisher<std_msgs::msg::Float64MultiArray>(
        "/ee_xyz", rclcpp::SensorDataQoS());

    auto safety_qos = rclcpp::QoS(10).reliable().transient_local();
    safety_pub_ = this->create_publisher<std_msgs::msg::String>("/safety_state", safety_qos);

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

    running_.store(true, std::memory_order_release);
    policy_thread_ = std::thread(&Ros2VlaBridgeNode::policy_loop, this);
    rt_thread_ = std::thread(&Ros2VlaBridgeNode::rt_control_loop, this, ensemble_m);

    pub_timer_ = this->create_wall_timer(
        std::chrono::milliseconds(20),
        std::bind(&Ros2VlaBridgeNode::publish_telemetry, this));

    RCLCPP_INFO(this->get_logger(),
                "Ros2VlaBridgeNode (Jazzy) active on '%s' | gravity_comp=%s",
                can_iface.c_str(), gravity_comp_ ? "ON" : "OFF");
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
    TemporalEnsembler ensembler(ensemble_m, InterpMode::CUBIC_HERMITE);
    SafetyLimits limits{};
    SafetyFSM fsm(limits, /*auto_recover=*/true);
    BlackboxRecorder blackbox(2048);

    JointState cur_state{};
    std::vector<JointFeedback> rx_fbks;
    rx_fbks.reserve(64);
    uint32_t tick = 0;

    struct timespec next_tick {};
    ::clock_gettime(CLOCK_MONOTONIC, &next_tick);

    while (running_.load(std::memory_order_acquire)) {
      timespec_add_ns(next_tick, kControlPeriodNs);
      ::clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next_tick, nullptr);

      const int64_t tick_now_ns = now_ns();
      bus_.poll_joint_feedback(rx_fbks, 0);
      for (const auto& fbk : rx_fbks) {
        if (fbk.joint_id < kNumJoints) {
          const size_t idx = static_cast<size_t>(fbk.joint_id);
          cur_state.q[idx] = fbk.pos;
          cur_state.dq[idx] = fbk.vel;
          cur_state.tau[idx] = fbk.torque;
          cur_state.fault_code[idx] = fbk.fault_code;
          cur_state.last_rx_ns[idx] = fbk.rx_ts_ns;
        }
      }
      bool all_seen = true;
      for (int j = 0; j < kNumJoints; ++j) {
        if (cur_state.last_rx_ns[static_cast<size_t>(j)] == 0) {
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
      if (gravity_comp_ && cur_state.valid) {
        raw_tau = kinematics::gravity_torque(cur_state.q);
      }

      const int64_t latest_pub_ns = ensembler.latest_publish_ns();
      const JointCommand cmd = fsm.filter_command(
          tick_now_ns, cur_state, has_policy, latest_pub_ns, raw_q, raw_dq, raw_tau);

      const uint16_t age_ms = (latest_pub_ns > 0 && tick_now_ns > latest_pub_ns)
                                  ? static_cast<uint16_t>(std::min<int64_t>(65535, (tick_now_ns - latest_pub_ns) / 1'000'000LL))
                                  : 65535;
      blackbox.record(tick_now_ns, tick++, fsm.state(), fsm.last_fault_flags(), age_ms, cur_state, cmd);

      FaultReason reason = FaultReason::NONE;
      if (fsm.consume_fault_trigger(reason)) {
        blackbox.freeze_and_dump(blackbox_path_, reason, tick_now_ns);
      }

      bus_.send_all_cmds(cmd);

      BridgeTelemetrySnapshot snap{};
      snap.joint_state = cur_state;
      snap.ee_pos = kinematics::compute_fk(cur_state.q).pos;
      snap.safety_state = fsm.state();
      snap.watchdog_triggers = fsm.watchdog_triggers();
      telemetry_mailbox_.publish(snap);
    }

    JointCommand damp{};
    for (int j = 0; j < kNumJoints; ++j) {
      damp.q_des[static_cast<size_t>(j)] = cur_state.q[static_cast<size_t>(j)];
      damp.kd[static_cast<size_t>(j)] = limits.damping_kd;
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
      const size_t idx = static_cast<size_t>(j);
      js_msg.position[idx] = cached_snap_.joint_state.q[idx];
      js_msg.velocity[idx] = cached_snap_.joint_state.dq[idx];
      js_msg.effort[idx] = cached_snap_.joint_state.tau[idx];
    }
    joint_pub_->publish(js_msg);

    std_msgs::msg::Float64MultiArray ee_msg;
    ee_msg.data = {cached_snap_.ee_pos.x, cached_snap_.ee_pos.y, cached_snap_.ee_pos.z};
    ee_pub_->publish(ee_msg);

    std_msgs::msg::String st_msg;
    st_msg.data = std::string(safety_state_name(cached_snap_.safety_state)) +
                  " (watchdogs=" + std::to_string(cached_snap_.watchdog_triggers) + ")";
    safety_pub_->publish(st_msg);
  }

  VlaPolicy policy_;
  SocketCanBus bus_;
  std::string blackbox_path_;
  bool gravity_comp_ = true;

  TripleBuffer<JointState> state_mailbox_;
  TripleBuffer<std::array<float, kNumJoints>> target_mailbox_;
  TripleBuffer<BridgeTelemetrySnapshot> telemetry_mailbox_;
  ActionChunkRing chunk_ring_;

  BridgeTelemetrySnapshot cached_snap_{};
  std::atomic<bool> running_{false};
  std::thread policy_thread_;
  std::thread rt_thread_;

  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joint_pub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr ee_pub_;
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

请创建 `embodied-ctrl-vla-pro/CMakeLists.txt`（支持 `-DORT_ROOT` / `-DUSE_MUJOCO` / `-DMUJOCO_ROOT` / `-DENABLE_ROS2` / `-DENABLE_ASAN`，针对 Ubuntu 24.04.5 LTS GCC 13 + CMake 3.28 优化）：

```cmake
cmake_minimum_required(VERSION 3.20)
project(embodied_ctrl_vla_pro LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ORT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime"
    CACHE PATH "Path to extracted ONNX Runtime C++ SDK root")
set(MUJOCO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/mujoco"
    CACHE PATH "Path to extracted MuJoCo C SDK root")

option(USE_MUJOCO "Link real MuJoCo C SDK in mujoco_can_plant" OFF)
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

# 编译选项与可选 ASan/UBSan
add_library(embodied_compile_opts INTERFACE)
target_compile_options(embodied_compile_opts INTERFACE
  -O2
  -Wall
  -Wextra
  -Wpedantic
)
if(ENABLE_ASAN)
  message(STATUS "[EmbodiedCtrl-VLA Pro] Enabling ASan + UBSan")
  target_compile_options(embodied_compile_opts INTERFACE
    -g -O1 -fno-omit-frame-pointer -fsanitize=address,undefined
  )
  target_link_options(embodied_compile_opts INTERFACE
    -fsanitize=address,undefined
  )
endif()

# 核心静态库：SocketCAN + 运动学/IK/重力补偿 + 6态安全FSM + CRC32黑匣子 + ORT策略引擎
add_library(embodied_core STATIC
  src/socketcan_bus.cpp
  src/kinematics_ik.cpp
  src/safety_fsm.cpp
  src/blackbox_recorder.cpp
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

# 可执行文件 1：1kHz 物理仿真伺服节点（零 ORT 依赖，可选真实 MuJoCo C SDK）
add_executable(mujoco_can_plant
  src/mujoco_can_plant.cpp
  src/kinematics_ik.cpp
)
target_include_directories(mujoco_can_plant PRIVATE
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(mujoco_can_plant PRIVATE
  Threads::Threads
  embodied_compile_opts
)

if(USE_MUJOCO)
  set(MUJOCO_INCLUDE_DIR "${MUJOCO_ROOT}/include")
  set(MUJOCO_LIB_DIR "${MUJOCO_ROOT}/lib")
  find_library(MUJOCO_LIBRARY
    NAMES mujoco
    HINTS "${MUJOCO_LIB_DIR}"
    REQUIRED
  )
  if(NOT EXISTS "${MUJOCO_INCLUDE_DIR}/mujoco/mujoco.h")
    message(FATAL_ERROR
      "Could not find mujoco/mujoco.h under MUJOCO_ROOT='${MUJOCO_ROOT}'.\n"
      "Pass -DMUJOCO_ROOT=/path/to/mujoco-4.2.0")
  endif()
  target_compile_definitions(mujoco_can_plant PRIVATE USE_MUJOCO)
  target_include_directories(mujoco_can_plant PRIVATE "${MUJOCO_INCLUDE_DIR}")
  target_link_libraries(mujoco_can_plant PRIVATE "${MUJOCO_LIBRARY}")
  set_target_properties(mujoco_can_plant PROPERTIES
    BUILD_RPATH "${MUJOCO_LIB_DIR}"
  )
  message(STATUS "[EmbodiedCtrl-VLA Pro] USE_MUJOCO=ON -> Linked ${MUJOCO_LIBRARY}")
else()
  message(STATUS "[EmbodiedCtrl-VLA Pro] USE_MUJOCO=OFF -> Analytical 6-DOF gravity dynamics backend")
endif()

# 可执行文件 2：500Hz 实时闭环 + 20Hz 异步 VLA 主控引擎
add_executable(embodied_ctrl
  src/main_controller.cpp
)
target_link_libraries(embodied_ctrl PRIVATE embodied_core)
set_target_properties(embodied_ctrl PROPERTIES
  BUILD_RPATH "${ORT_LIB_DIR}"
)

# 可选可执行文件 3：ROS 2 Jazzy Jalisco 桥接节点
if(ENABLE_ROS2)
  message(STATUS "[EmbodiedCtrl-VLA Pro] ENABLE_ROS2=ON -> Configuring ROS 2 Jazzy bridge")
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

## 4. VMware Ubuntu 24.04.5 LTS 一键构建

```bash
cd embodied-ctrl-vla-pro

# 1. 下载 ONNX Runtime C++ SDK（Ubuntu 24.04 x86_64 开箱即用）
mkdir -p third_party && cd third_party
wget https://github.com/microsoft/onnxruntime/releases/download/v1.18.1/onnxruntime-linux-x64-1.18.1.tgz
tar -xzf onnxruntime-linux-x64-1.18.1.tgz
mv onnxruntime-linux-x64-1.18.1 onnxruntime

# （可选）若要启用真实 MuJoCo 4.2.0 C SDK（2026-12-16 发布）物理步进，再解压到 third_party/mujoco：
#   - 4.0.0: MuJoCo Studio  |  4.1.0: portable SIMD (~1.4x CPU speedup)  |  4.2.0: mjENBL_PRIMALNOSLIP
# wget https://github.com/google-deepmind/mujoco/releases/download/4.2.0/mujoco-4.2.0-linux-x86_64.tar.gz
# tar -xzf mujoco-4.2.0-linux-x86_64.tar.gz && mv mujoco-4.2.0 mujoco
cd ..

# 2A. 零外部依赖核心构建（默认解析重力动力学）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$(pwd)/third_party/onnxruntime"
cmake --build build -j"$(nproc)"

# 2B. （可选）启用真实 MuJoCo C SDK 构建
cmake -S . -B build_mj -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$(pwd)/third_party/onnxruntime" \
  -DUSE_MUJOCO=ON -DMUJOCO_ROOT="$(pwd)/third_party/mujoco"
cmake --build build_mj -j"$(nproc)"

# 2C. （可选）ASan / UBSan 零泄漏审计构建
cmake -S . -B build_asan -DENABLE_ASAN=ON \
  -DORT_ROOT="$(pwd)/third_party/onnxruntime"
cmake --build build_asan -j"$(nproc)"
```

---

## 5. 3 终端 × 4 故障场景全链路验收命令

先确认已运行 `./tools/setup_vcan.sh vcan0`。同时打开 **终端 A / B / C**（用真实 MuJoCo 时把 `./build/mujoco_can_plant` 替换为 `./build_mj/mujoco_can_plant`）：

- **终端 A（实时 CAN 抓包观测）**：
  ```bash
  candump -tz vcan0
  ```

### 场景 1 · 正常 6-DOF 闭环追踪 + 重力前馈 A/B 对比

- **终端 B**：
  ```bash
  ./build/mujoco_can_plant --iface vcan0 --mjcf models/arm_6dof.xml
  ```
- **终端 C（开启重力前馈 + Cubic Hermite 上采样）**：
  ```bash
  ./build/embodied_ctrl \
    --model models/vla_chunk_policy_mixed.onnx \
    --iface vcan0 \
    --duration 8.0 \
    --target "0.80,-0.60,0.90,-0.50,0.70,-0.40" \
    --interp cubic \
    --blackbox-out bb_normal.bin
  ```
- **A/B 对照**：追加 `--no-gravity-comp --blackbox-out bb_nograv.bin` 与 `--interp linear`，直观对比末端笛卡尔误差 `ee_err` 与稳态追踪 RMSE！
- **预期状态机序列**：`INIT → CALIBRATING → READY → ACTIVE`（`final=ACTIVE, watchdog=0, estop=0`）。

### 场景 2 · CAN 反馈断联 80 ms 看门狗 + 自动阻尼卸荷 + 自恢复 + 黑匣子取证

- **终端 B**：
  ```bash
  ./build/mujoco_can_plant --iface vcan0 --mjcf models/arm_6dof.xml \
    --inject-at-sec 2.5 --inject-drop-ms 80
  ```
- **终端 C**：
  ```bash
  ./build/embodied_ctrl --model models/vla_chunk_policy_mixed.onnx \
    --iface vcan0 --duration 8.0 --blackbox-out bb_can_drop.bin
  python3 tools/decode_blackbox.py bb_can_drop.bin --around 10 --csv bb_can_drop.csv
  ```
- **预期结果**：`t=2.52s` 触发 `CAN_TIMEOUT` 进入 `DAMPING_SAFE` 并**立即冻结 `bb_can_drop.bin`**；`80 ms` 恢复且健康保持 `300 ms` 后自动回到 `ACTIVE`（`watchdog=1, recoveries=1`）；解码器校验 `HEADER=OK PAYLOAD=OK`。

### 场景 3 · VLA 推理卡顿 260 ms 看门狗 + 自动恢复

- **终端 B**：`./build/mujoco_can_plant --iface vcan0 --mjcf models/arm_6dof.xml`
- **终端 C**：
  ```bash
  ./build/embodied_ctrl --model models/vla_chunk_policy_mixed.onnx \
    --iface vcan0 --duration 8.0 --inject-policy-stall-sec 3.0 \
    --blackbox-out bb_vla_stall.bin
  python3 tools/decode_blackbox.py bb_vla_stall.bin --around 10
  ```
- **预期结果**：`t=3.15s` 精准触发 `POLICY_TIMEOUT` 并落盘 `bb_vla_stall.bin`，随后自动恢复 `ACTIVE`（`watchdog=1, recoveries=1`）。

### 场景 4 · 外部碰撞力矩 17.5 N·m 永久急停锁死（`ESTOP_LATCHED`）

- **终端 B**：
  ```bash
  ./build/mujoco_can_plant --iface vcan0 --mjcf models/arm_6dof.xml \
    --inject-spike-sec 3.5 --inject-spike-nm 17.5 --inject-spike-joint 2
  ```
- **终端 C**：
  ```bash
  ./build/embodied_ctrl --model models/vla_chunk_policy_mixed.onnx \
    --iface vcan0 --duration 8.0 --blackbox-out bb_collision.bin
  python3 tools/decode_blackbox.py bb_collision.bin --around 10
  ```
- **预期结果**：`t=3.50s` 毫秒级锁死 `ESTOP_LATCHED`（`final=ESTOP_LATCHED, estop=1`），即便碰撞力矩撤除也绝不自动恢复；黑匣子清晰记录 `j2` 力矩飙升至 `17.5 N·m` 瞬态波形！

### 可选验收：ROS 2 Jazzy Jalisco 桥接联调

```bash
source /opt/ros/jazzy/setup.bash
cmake -S . -B build_ros2 -DCMAKE_BUILD_TYPE=Release \
  -DORT_ROOT="$(pwd)/third_party/onnxruntime" \
  -DENABLE_ROS2=ON
cmake --build build_ros2 -j"$(nproc)"

# 终端 C 启动 ROS 2 Jazzy 隔离桥接节点（终端 B 保持 mujoco_can_plant 运行）
./build_ros2/ros2_vla_bridge --ros-args \
  -p model_path:=models/vla_chunk_policy_mixed.onnx \
  -p can_iface:=vcan0 \
  -p gravity_comp:=true

# 终端 D 订阅安全状态与末端坐标，并在线发布新目标姿态
source /opt/ros/jazzy/setup.bash
ros2 topic echo /safety_state
ros2 topic pub --once /target_pose std_msgs/msg/Float64MultiArray \
  "{data: [-0.6, 0.7, -0.5, 0.4, -0.8, 0.5]}"
```

---

## 6. 预期验收基准表（VMware Ubuntu 24.04.5 LTS · 4 vCPU 纯 CPU）

| 验收维度 | 正常闭环（重力前馈 ON） | CAN 断联 80 ms 注入 | VLA 卡顿 260 ms 注入 | 碰撞 17.5 N·m 注入 |
| :--- | :---: | :---: | :---: | :---: |
| **500 Hz 总拍数** | `~4,000` | `~4,000` | `~4,000` | `~4,000` |
| **RT 唤醒抖动 P50 / P99** | `35–80 us` / `180–450 us` | `40–90 us` / `200–500 us` | `40–90 us` / `200–500 us` | `40–90 us` / `200–500 us` |
| **20 Hz Mixed-INT8 推理 P50 / P99** | `0.30–0.65 ms` / `0.7–1.4 ms` | `0.30–0.65 ms` / `0.7–1.4 ms` | `0.30–0.65 ms` / `0.7–1.4 ms` | `0.30–0.65 ms` / `0.7–1.4 ms` |
| **稳态追踪 RMSE（6 轴）** | `0.008–0.018 rad` | `0.012–0.025 rad`（自恢复） | `0.012–0.025 rad`（自恢复） | `N/A`（锁死卸荷） |
| **任务级收敛（`settled_within_20mm`）** | `true`（`hold_time_ms >= 200`, `100%`） | 恢复后可收敛（视断联窗口而定） | 恢复后可收敛（视卡顿窗口而定） | `false`（安全急停锁死） |
| **最终状态机 / 触发计数** | `ACTIVE` / `wd=0, estop=0` | `ACTIVE` / `wd=1, rec=1` | `ACTIVE` / `wd=1, rec=1` | `ESTOP_LATCHED` / `estop=1` |
| **黑匣子 `ECVLA1` CRC32 校验** | `OK`（`NONE/EOT`） | `OK`（`CAN_TIMEOUT`） | `OK`（`POLICY_TIMEOUT`） | `OK`（`COLLISION_TORQUE`） |
| **ASan / UBSan 审计** | `0 leaks / 0 errors` | `0 leaks / 0 errors` | `0 leaks / 0 errors` | `0 leaks / 0 errors` |

---

## 7. 机器人 / 具身智能求职 STAR 简历模板（诚实防拷打版）

将以下内容按你本机实测数据替换后填入简历。**重要原则**：面试官最反感将轻量 MLP/代理模型包装成“本地跑通 7B VLA 大模型”，以下表述 100% 诚实、可验证、且突出真正高价值的系统/运控/部署深度（建议同时将 `candump` 截图、`verify_gravity_pinocchio.py` 校验输出与 `decode_blackbox.py` 导出的故障波形曲线放进 GitHub README）：

> **EmbodiedCtrl-VLA Pro：面向 Action-Chunking 策略部署的纯 CPU 实时控制闭环与安全验证平台（独立设计 · C++17 / `MuJoCo 4.2.0` / SocketCAN / ONNX Runtime / ROS 2 Jazzy）**
> - **背景与目标（S & T）**：针对端侧 Action-Chunking 策略（20 Hz）与底层伺服控制（500 Hz）跨频异步部署中的量化动作头掉点、推理抖动、重力静差与故障难追溯问题，在 Ubuntu 24.04.5 LTS 纯 CPU 虚拟机上设计并实现了一套 **24 文件 C++17 Virtual-HIL 闭环系统**；**明确采用轻量级 `VlaActionChunkPolicy` 代理策略（`~336K` 参数，`obs [1,24] -> action_chunk [1,16,6]`）** 以确定性压测部署与控制基础设施，并通过标准 JSON/UDP 适配器对接真实 `LeRobot`/`SmolVLA`（`<0.5B`）或远程 `π0.5` 服务。
> - **核心工程落地（A）**：
>   1. **物理仿真与位域总线**：构建 6-DOF MJCF 模型与 1 kHz 双后端 `mujoco_can_plant`（`MuJoCo 4.2.0` C SDK `mj_step` / 同源解析重力动力学无缝回退），手写逐位精确的 MIT 8 字节 SocketCAN 驱动（`0x101..0x106` / `0x201..0x206`）与内核态 `CAN_RAW_FILTER`；
>   2. **零依赖运控与动力学交叉校验**：独立实现 6-DOF 几何 FK、几何雅可比、DLS 抗奇异 IK（零 Eigen/零堆分配）与虚功法重力前馈补偿 $\tau_g(q)$，编写 `verify_gravity_pinocchio.py`（兼容 `Pinocchio v4.0–v4.2` 并内置纯 NumPy RNE 回退）验证水平伸展峰值 `-8.282 N·m`；
>   3. **混合精度量化、零分配 ORT 与真实模型适配**：复现并修复连续动作头 `action_head` 在全量 INT8 QDQ 下的掉点（Mixed-Precision 相对 FP32 误差降低 **5×+**）；通过预绑定 ORT C++17 引擎、Wait-Free `TripleBuffer<T>`、SPSC `ActionChunkRing` 与 **延迟补偿 Cubic Hermite `TemporalEnsembler`** 实现 20 Hz→500 Hz $C^1$ 平滑升频；提供 `tools/lerobot_smolvla_bridge.py` 对齐 `[H=16, D=6]` + `obs_ts_ns` 接口契约；
>   4. **6 状态主动阻尼 FSM、黑匣子与任务级验收**：实现 `INIT → CALIBRATING → READY → ACTIVE → DAMPING_SAFE → ESTOP_LATCHED` 状态机、2,048 拍零堆分配 **IEEE 802.3 CRC32 二进制黑匣子**（故障边沿自动冻结落盘 + Python 解码器）、`settled_within_20mm` / `hold_time_ms` / `settling_time_ms` 任务级收敛统计，以及隔离 DDS 抖动的 ROS 2 Jazzy 桥接节点（`-DENABLE_ROS2=ON`）。
> - **量化成果（R）**：在 VMware Ubuntu 24.04.5 纯 CPU 下完成 **500 Hz 闭环验证（P99 唤醒抖动低于 `0.5 ms`、代理策略 Mixed-INT8 P50 推理 `~0.4 ms`、稳态追踪 RMSE `< 0.015 rad`）**；100% 通过 CAN 断联 80 ms、策略卡顿 260 ms 与 17.5 N·m 碰撞三类故障注入压测、CRC32 黑匣子取证与 **ASan/UBSan 零泄漏审计**（注：所有指标均基于 Virtual-HIL 仿真环境，不冒充实机或 7B VLM 本地性能）。

::: tip 可选进阶：在简历中如何应答“为什么不直接上 `ros2_control`？”
可诚实回答：本项目为了把 `500 Hz` RT 控制环与 `DDS` 序列化彻底解耦并保持零 ROS 2 默认依赖，先用 `IRobotBus` 抽象 + 独立 `ros2_vla_bridge` 实现隔离验证；若进入多控制器/MoveIt 2 实机集成阶段，可直接将 `SocketCanBus` 封装进 `hardware_interface::SystemInterface` 插件接入 `ros2_control`（见 [教程 03](/embodied/tutorials/03-ros2-control-and-hardware-abstraction)）。
:::

恭喜完成 **`EmbodiedCtrl-VLA Pro`** 全部 5 个实战步骤！建议回看 **[旗舰项目总览](/embodied/project/)** 串联双域架构图与 15 章教程映射表，并在本机跑通 4 组黑匣子取证后沉淀为自己的代表作仓库。
