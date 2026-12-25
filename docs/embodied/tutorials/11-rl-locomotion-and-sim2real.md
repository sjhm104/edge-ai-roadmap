---
title: 第 11 章：强化学习运控部署（PPO）与 Sim-to-Real 工程
description: 面向 C++ 机器人工程师的足式/人形机器人 RL 运控部署全链路实战：非对称 Actor-Critic/PPO 部署架构、本体感知观测向量与环形历史帧缓冲、动作空间缩放与 500 Hz PD 执行器追踪、Domain Randomization 域随机化清单、训练到 ONNX 静态图导出与数值一致性校验，以及完整可编译纯 CPU C++17 50 Hz RL Policy（带环形历史缓冲与动作低通滤波）+ 500 Hz PD 闭环仿真实验。
---

# 第 11 章：强化学习运控部署（PPO）与 Sim-to-Real 工程

> **本章工程定位**：在宇树（Unitree Go2 / H1 / G1）、智元、ANYmal 与波士顿动力等新一代足式/人形机器人中，传统手写步态状态机（MPC + 摆动腿多项式）正全面升级为或融合 **深度强化学习（Deep RL / PPO）运动控制策略**。对于没有 RTX 显卡集群的 **VMware Workstation + Ubuntu 24.04.5 LTS（GCC 13，CMake 3.28）纯 CPU** 工程师而言，最务实、也最契合招聘刚需的切入点是：**GPU 端训练交给云卡或合作算法组，你死磕真正决定真机能不能站起来、摔不摔跤的“RL 策略 C++ 硬实时部署 + Sim-to-Sim（MuJoCo）校验 + Sim-to-Real 工程闭环”！**
>
> **前置与后续衔接**：[第 02 章：实时总线（SocketCAN / EtherCAT）与 500 Hz–1 kHz 控制环](/embodied/tutorials/02-socketcan-ethercat-rt-loop) · [第 10 章：MuJoCo 纯 CPU 高速物理仿真](/embodied/tutorials/10-mujoco-cpu-physics-simulation) · [端侧 AI 第 10 章：ONNX 与图手术](/edge-ai/tutorials/10-onnx-and-graph-surgery) · [端侧 AI 第 18 章：ORT / TensorRT 引擎](/edge-ai/tutorials/18-ort-ncnn-tensorrt) · [第 12 章：模仿学习（LeRobot、ACT 与 Flow Matching）](/embodied/tutorials/12-imitation-learning-act-diffusion)

---

## 11.1 为什么 RL 运控是“GPU 训练、CPU 极速部署”？

很多初学者看到 Isaac Lab / Legged Gym 论文动辄“4096 并发环境训练 20 分钟”，就误以为机器人机身里也必须塞一块耗电 350 W 的 RTX 4090 才能跑强化学习步态。

**真相恰好相反**：
- **训练阶段（离线，云端/工作站 RTX GPU）**：需要同时模拟 4096 台机器人 + 计算 PPO 反向传播梯度 + 地形碰撞，是典型的重度并行吞吐任务；
- **部署阶段（在线，板端纯 CPU 即可！）**：真正上机的只是 PPO 中的 **Actor 策略网络**——绝大多数足式/人形运控 Actor 只是一个 **3 层 MLP（例如 `obs_dim → 512 → 256 → 128 → act_dim`，总参数量仅 ~0.2M）** 或轻量 GRU/TCN！单次 FP32 前向在普通 x86-64 / ARM64 CPU 上耗时仅 **`15–80 us`**，在 **50 Hz（20 ms 周期）** 预算里连 `0.5%` 都占不到，**根本不需要占用宝贵的 NPU/GPU 算力**（把 GPU/NPU 留给第 13–14 章的视觉感知与 VLA 大脑！）。

```text
[离线训练域: 云 GPU / Isaac Lab]              [在线部署域: 机器人板端 / VMware 纯 CPU]
  ┌────────────────────────────┐               ┌────────────────────────────────────────┐
  │ Privileged Critic (含地形/ │ ── 训练完 ──▶ │ (丢弃 Critic！不随机器人出货)            │
  │ 摩擦系数/真实接触力特权信息)│    直接丢弃    └────────────────────────────────────────┘
  └────────────────────────────┘
  ┌────────────────────────────┐  导出静态 ONNX  ┌────────────────────────────────────────┐
  │ Actor Policy MLP / GRU     │ ─────────────▶ │ 50 Hz RL Policy 线程 (ORT / 纯 C++ SIMD)│
  │ (仅依赖真机可测本体感知 obs)│  parity <1e-5 │  • 环形历史观测缓冲 (H=5..15 帧)        │
  └────────────────────────────┘               │  • 观测缩放/裁剪 + 动作低通滤波         │
                                               └──────────────────┬─────────────────────┘
                                                                  │ 目标关节角 q_target (50 Hz)
                                                                  ▼
                                               ┌────────────────────────────────────────┐
                                               │ 500 Hz 硬实时 PD 执行环 (10× 内环步进)  │
                                               │ τ = Kp*(q_target - q) + Kd*(0 - qd)    │
                                               └──────────────────┬─────────────────────┘
                                                                  │ 第 02 章 SocketCAN/EtherCAT
                                                                  ▼
                                                         [真实电机 / MuJoCo 仿真]
```

这就是工业界标配的 **非对称 Actor-Critic（Asymmetric Actor-Critic）** 架构：训练时让 Critic 偷看上帝视角特权信息（地面摩擦、真实质心、脚底接触力），极大加速 PPO 收敛；部署时只把干净、极轻量的 Actor 导出成静态 ONNX 或 C++ 权重矩阵，配合 **50 Hz 外环策略 + 500 Hz 内环 PD** 双速率闭环跑上真机！

---

## 11.2 本体感知观测向量（Proprioception）与环形历史帧堆叠

把训练好的 PPO 策略从仿真搬到真机，**90% 的“一上电就炸机抽搐”Bug 都出在观测向量的定义、坐标系或通道顺序错了一位**！

### 11.2.1 足式/人形运控标准单帧观测布局（以 12-DOF 四足为例，共 48 维）

| 切片索引 | 物理量 | 维度 | 坐标系与关键预处理陷阱 | 典型缩放因子 |
| :---: | :--- | :---: | :--- | :---: |
| `0..2` | **`base_ang_vel`** $\boldsymbol{\omega}_b$ | 3 | 机身角速度（陀螺仪原始输出已在 **Body 系**，单位 rad/s） | `0.25` |
| `3..5` | **`projected_gravity`** $\mathbf{g}_b$ | 3 | 世界重力向量 $(0,0,-1)^T$ 通过机身姿态四元数的**逆旋转**投到 Body 系：$\mathbf{g}_b = \mathbf{R}_w^b (0,0,-1)^T$（站立水平时为 `(0, 0, -1)`！） | `1.0` |
| `6..8` | **`commands`** $(v_x^*, v_y^*, \omega_z^*)$ | 3 | 上层手柄 / Nav2 `/cmd_vel` 给出的速度指令 | `[2.0, 2.0, 0.25]` |
| `9..20` | **`dof_pos_rel`** $\mathbf{q} - \mathbf{q}_{\text{default}}$ | 12 | **必须减去训练时的默认站立角 $\mathbf{q}_{\text{default}}$**！同时严防 Isaac Lab（BFS 排序）与 MuJoCo/真机（DFS 树排序）的**关节索引顺序不一致！** | `1.0` |
| `21..32` | **`dof_vel`** $\dot{\mathbf{q}}$ | 12 | 关节角速度（rad/s），真机若由编码器差分得到需低通滤波 | `0.05` |
| `33..44` | **`last_action`** $\mathbf{a}_{t-1}$ | 12 | **上一拍策略原始输出（未乘缩放系数 `action_scale` 前的值！）**，提供隐式加速度与执行器延迟上下文 | `1.0` |

> **致命工程避坑（面试超高频）**：
> 1. **关节顺序重排表（Joint Remap LUT）**：Isaac Gym/Lab 默认常按字母序或广度优先排列关节（如 `[FL_hip, FR_hip, RL_hip, RR_hip, FL_thigh, ...]`），而 URDF/MJCF 常按腿分组排列（`[FL_hip, FL_thigh, FL_calf, ...]`）。**在 C++ 观测装配层与动作输出层必须显式维护 `isaac_to_hw_idx[]` 双向映射表，并在上电前写单元测试逐轴核对！**
> 2. **四元数实部位置**：MuJoCo 与 Unitree SDK 常用 **`[w, x, y, z]`**，而 ROS 2 / Eigen / SciPy `Rotation` 常用 **`[x, y, z, w]`**！写反一个下标就会把重力投影算成乱码，机器人原地疯狂后空翻。

### 11.2.2 为什么需要环形历史观测缓冲（History Frame Stacking）？

现实世界无法直接安装传感器测出“地板摩擦系数是多少”“电池掉电了多少导致电机没劲”“机身背了 2 kg 快递偏心了多少”。现代 RL 策略（RMA / HimLoco / Unitree 方案）普遍采用 **多帧历史观测堆叠（常见 $H = 5 \sim 15$ 帧，覆盖过去 `0.1–0.3 s`）**：

当网络同时看到过去 10 帧“我发了抬腿指令 → 关节角速度滞后了多少 → 机身倾角怎么变”，MLP 就能隐式辨识出当前地面打滑程度与负载质量，实现极强的**盲走抗扰动泛化能力**！

在 C++ 硬实时 50 Hz 线程中，绝不能用 `std::vector::erase(begin())` 挪动历史帧，而应使用**零堆分配固定容量环形缓冲（Ring Buffer）**：
- 启动/复位时用**当前第一帧观测复制填满整个 $H$ 槽位**（防止冷启动前 5 拍喂进全 0 虚假状态触发剧烈甩腿）；
- 每拍推进 `head_ = (head_ + 1) % H`，按训练约定的顺序（`newest → oldest` 或 `oldest → newest`）展平拷入预分配 `obs_flat[H * D]`；
- 对展平向量逐维执行严格裁剪（常见 `std::clamp(x, -100.0f, 100.0f)` 或 `[-10.0f, 10.0f]`）防传感器尖峰击穿激活函数。

---

## 11.3 动作空间缩放、低通滤波与 500 Hz PD 追踪

策略网络每 `20 ms`（50 Hz）输出归一化动作向量 $\mathbf{a}_t \in \mathbb{R}^{N_{\text{dof}}}$，在真正送给电机之前必须经过四道确定性处理：

1. **动作限幅（Action Clipping）**：`a_clip = clamp(a_raw, -clip_act, +clip_act)`（常见 `[-10.0, 10.0]` 或 `[-1.0, 1.0]`，与训练严格一致）；
2. **一阶指数低通滤波（EMA Low-Pass Filter，抑制高频抖动发烫）**：
   $$\mathbf{a}_{\text{filt}, t} = (1 - \alpha_{\text{lpf}})\,\mathbf{a}_{\text{filt}, t-1} + \alpha_{\text{lpf}}\,\mathbf{a}_{\text{clip}, t}, \qquad \alpha_{\text{lpf}} \in (0, 1]$$
   注意：`alpha_lpf` 太小（如 `0.1`）会引入过多相位滞后导致失稳，工程常用 `0.5 ~ 0.8`（或直接在训练奖励函数中加入 $\lVert \mathbf{a}_t - \mathbf{a}_{t-1} \rVert^2$ 动作平滑惩罚）；
3. **残差动作缩放映射为目标关节角**：
   $$\mathbf{q}_{\text{target}} = \mathbf{q}_{\text{default}} + s_{\text{act}} \cdot \mathbf{a}_{\text{filt}, t}$$
   其中缩放因子 $s_{\text{act}}$ 常见 `0.25 rad`（髋关节甚至缩小到 `0.125 rad`），相当于让网络只学相对于舒适站立姿的残差偏移；
4. **500 Hz 内环 PD 力矩追踪（每拍策略对应 10 次 PD 步进）**：
   $$\tau_i = \text{clamp}\!\left(K_{p,i}\,(q_{\text{target}, i} - q_i) + K_{d,i}\,(0 - \dot{q}_i),\; -\tau_{\max, i},\; +\tau_{\max, i}\right)$$
   > **与第 02 章无缝衔接**：在真机 MIT 协议帧中，直接把 `(q_target[i], v_des=0, Kp[i], Kd[i], t_ff=0)` 打包发往电机即可，让关节驱动器内部 20 kHz FOC 闭环本地执行 PD 计算！

---

## 11.4 Domain Randomization（域随机化）与 Sim-to-Sim 校验清单

为了让策略一次性跨过仿真与真实世界的鸿沟，训练阶段必须在合理物理包络内注入随机化，并在**完全不同的第二套物理引擎（如 Isaac Lab 训练 → [第 10 章](/embodied/tutorials/10-mujoco-cpu-physics-simulation) MuJoCo 验收！）**中做零改动 **Sim-to-Sim** 交叉验证：

| 随机化维度 | 典型工程范围（Training DR） | 对应的真机物理现象 |
| :--- | :--- | :--- |
| **地面静/动摩擦系数** | `[0.3, 1.25]` | 湿滑瓷砖、油污车间水泥地、地毯、防滑橡胶垫 |
| **机身与连杆附加质量 / COM 偏移** | `[-1.0, +3.0] kg` / `±3 cm` | 加装激光雷达/工控机、电池容量差异、背负物料 |
| **电机力矩强度 $K_t$ 缩放** | `[0.85, 1.15]` | 铜线温升衰减、不同批次减速器与磁钢离散度 |
| **PD 增益偏差** | `Kp/Kd × [0.85, 1.15]` | 驱动器电流环带宽差异与未建模柔顺性 |
| **观测与动作通信延迟** | `0 ~ 2` 个策略/控制周期（`0–40 ms`） | CAN/EtherCAT 打包、IMU 硬件低通与线程调度抖动 |
| **传感器噪声** | `ang_vel ±0.2 rad/s`, `gravity ±0.05`, `q ±0.01 rad`, `qd ±1.5 rad/s` | IMU 零偏漂移、低分辨率编码器与差分毛刺 |
| **随机外力推扰（Push Impulses）** | 每 `5–10 s` 施加 `0.5–1.5 m/s` 机身瞬时速度跳变 | 现场行人轻撞、线缆拉扯、上下台阶磕碰 |

---

## 11.5 训练 → ONNX 导出与数值一致性校验（Parity Check）

把训练好的 PyTorch PPO Actor 交付给 C++ 部署工程时，必须严格遵守四条导出铁律（更多图优化细节见 [端侧 AI 第 10 章](/edge-ai/tutorials/10-onnx-and-graph-surgery)）：

1. **剥离 Critic 与采样随机性**：只导出确定性均值分支 `mu = actor_mlp(obs)`（严禁把训练时的 `Normal(mu, std).sample()` 写进导出图！）；
2. **固化 Running Normalizer**：如果训练使用了 `EmpiricalNormalization`，务必将 `mean` / `std` 参数作为 `Const` 节点内嵌进 Actor `forward()`，避免 C++ 端手动维护易漂移的外部 `.json`；
3. **显式静态 `batch=1` + `dynamo=False`**：PyTorch 2.x 推荐显式指定 `dynamo=False` 走成熟稳定的 TorchScript ONNX Exporter，并固定静态输入形状 `[1, obs_flat_dim]` 便于后续 ORT / TensorRT 零动态分配；
4. **数值对齐硬断言（Parity Check）**：随机抽样 100 组观测输入，用 `onnxruntime` CPU 执行并强制断言 `np.max(np.abs(pt_out - ort_out)) < 1e-5`！

```python
import numpy as np
import torch
import onnxruntime as ort

# 假设 actor_deploy 已内嵌 obs 归一化且只输出确定性动作均值
actor_deploy.eval().cpu()
dummy_obs = torch.zeros(1, OBS_FLAT_DIM, dtype=torch.float32)

torch.onnx.export(
    actor_deploy,
    dummy_obs,
    "rl_locomotion_actor.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    dynamo=False,  # PyTorch 2.x 稳定导出静态推理图
    input_names=["obs"],
    output_names=["action"],
)

# 数值一致性校验 (Parity Check)
sess = ort.InferenceSession("rl_locomotion_actor.onnx", providers=["CPUExecutionProvider"])
test_obs = np.random.randn(16, OBS_FLAT_DIM).astype(np.float32)
with torch.no_grad():
    pt_out = np.concatenate([actor_deploy(torch.from_numpy(test_obs[i:i+1])).numpy() for i in range(16)], axis=0)
ort_out = np.concatenate([sess.run(None, {"obs": test_obs[i:i+1]})[0] for i in range(16)], axis=0)
max_diff = float(np.max(np.abs(pt_out - ort_out)))
print(f"ONNX Parity max_abs_diff = {max_diff:.3e}")
assert max_diff < 1e-5, f"Parity check failed: {max_diff}"
```

### 可选进阶：在 C++ 端用 `Ort::Session` 无缝替换手写 MLP

若你已将上述 `.onnx` 部署至 Ubuntu 24.04.5 LTS，可在下方实验程序中仅替换 `infer()` 函数（参考 [端侧 AI 第 18 章](/edge-ai/tutorials/18-ort-ncnn-tensorrt)）：

```cpp
// 伪代码示意：预分配输入/输出 Ort::Value，确保 50 Hz 推理热路径零 malloc！
auto mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
Ort::Value in_tensor = Ort::Value::CreateTensor<float>(
    mem_info, obs_flat.data(), obs_flat.size(), in_shape.data(), in_shape.size());
Ort::Value out_tensor = Ort::Value::CreateTensor<float>(
    mem_info, act_raw.data(), act_raw.size(), out_shape.data(), out_shape.size());
session.Run(Ort::RunOptions{nullptr}, in_names, &in_tensor, 1, out_names, &out_tensor, 1);
```

---

## 11.6 完整纯 CPU C++17 实战：50 Hz RL Policy + 500 Hz PD 执行器闭环仿真

下面是一份**零第三方依赖（纯标准库 C++17）**、在 **VMware Ubuntu 24.04.5 LTS（GCC 13）** 上一行命令即可编译运行的完整 RL 运控部署骨架 `rl_policy_pd_lab.cpp`！

实验亮点：
1. **双速率异步闭环架构**：**50 Hz（`20 ms`）RL 策略外环** × **500 Hz（`2 ms`）PD 物理内环**（严格 10:1 抽取节拍）；
2. **零堆分配环形历史观测缓冲（`ObsRingBuffer<kObsDim, kHistLen>`）**：冷启动自动用首帧观测填满全部 `H = 5` 历史槽位，运行期按 `newest → oldest` 零拷贝展平为 `60` 维输入向量并执行观测裁剪；
3. **部署级 MLP Actor 前向推理**：`60 → 64 → 32 → 3`（带 ELU 激活，模拟导出的 3-DOF 单腿 PPO 策略，构造了稳定且物理意义明确的确定性反馈权重用于闭环验证），实测单次纯 CPU 前向耗时（微秒级）；
4. **动作裁剪 + 指数低通滤波（EMA LPF）+ 残差缩放 + PD 力矩限幅**：同台对比 **理想闭环** 与 **Sim-to-Real 扰动工况（1 拍执行延迟 + 编码器噪声 + 关节阻力 +30% + 电机力矩衰减 -10%）**，验证热路径零动态分配并自动汇报延迟 P50/P99、跟踪 RMSE 与动作平滑度 RMS Δτ！

```cpp
// rl_policy_pd_lab.cpp
// Ubuntu 24.04.5 LTS 纯 CPU C++17：50 Hz RL Policy (环形历史缓冲 + MLP + EMA 低通) + 500 Hz PD 执行器闭环实验
// 编译：g++ -std=c++17 -O2 -Wall -Wextra rl_policy_pd_lab.cpp -o rl_policy_pd_lab
// 运行：./rl_policy_pd_lab

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr size_t kDof       = 3;       // 3-DOF 典型单腿/机械臂关节组 (Hip / Thigh / Knee)
constexpr size_t kObsDim    = 12;      // 单帧本体观测: q_rel(3) + qd(3) + cmd(3) + last_act(3)
constexpr size_t kHistLen   = 5;       // 堆叠历史帧数 (5 帧 @ 50Hz = 100 ms 历史上下文)
constexpr size_t kFlatDim   = kObsDim * kHistLen;  // 60 维展平观测
constexpr size_t kHidden1   = 64;
constexpr size_t kHidden2   = 32;
constexpr int    kDecim     = 10;      // 500 Hz PD / 50 Hz RL Policy = 10:1
constexpr double kPdDt      = 0.002;   // 500 Hz (2 ms)
constexpr double kPolicyDt  = kPdDt * kDecim;  // 50 Hz (20 ms)
constexpr double kPi        = 3.14159265358979323846;

using VecD = std::array<double, kDof>;

// ============================================================================
// 1. 零堆分配环形历史观测缓冲区（冷启动自动首帧填充，支持 newest->oldest 展平）
// ============================================================================
template <size_t ObsDim, size_t HistLen>
class ObsRingBuffer {
public:
    void reset(const std::array<float, ObsDim>& first_frame) noexcept {
        for (size_t i = 0; i < HistLen; ++i) {
            slots_[i] = first_frame;
        }
        head_ = HistLen - 1;
        initialized_ = true;
    }

    void push_and_flatten(const std::array<float, ObsDim>& frame,
                          std::array<float, ObsDim * HistLen>& out_flat,
                          float clip_val = 10.0f) noexcept {
        if (!initialized_) {
            reset(frame);
        } else {
            head_ = (head_ + 1) % HistLen;
            slots_[head_] = frame;
        }

        // 按 newest -> oldest 展平并严格裁剪，防传感器毛刺击穿激活函数
        size_t offset = 0;
        for (size_t age = 0; age < HistLen; ++age) {
            const size_t idx = (head_ + HistLen - age) % HistLen;
            const auto& f = slots_[idx];
            for (size_t d = 0; d < ObsDim; ++d) {
                out_flat[offset++] = std::clamp(f[d], -clip_val, clip_val);
            }
        }
    }

private:
    std::array<std::array<float, ObsDim>, HistLen> slots_{};
    size_t head_        = 0;
    bool   initialized_ = false;
};

// ============================================================================
// 2. 纯 CPU 零分配轻量 Actor MLP (60 -> 64 -> 32 -> 3, ELU 激活)
//    实际真机部署时可替换为 ORT Ort::Session::Run 或从导出权重文件直接加载
// ============================================================================
class ActorMlpPolicy {
public:
    ActorMlpPolicy() {
        // 构造确定性、带稳定关节阻尼与目标跟踪结构的演示权重，模拟训练收敛的 PPO Actor
        w1_.fill(0.0f); b1_.fill(0.0f);
        w2_.fill(0.0f); b2_.fill(0.0f);
        w3_.fill(0.0f); b3_.fill(0.0f);

        // 第一层提取当前帧 (age=0) 与上一帧 (age=1) 的 q_rel / qd / cmd / last_act 特征
        for (size_t j = 0; j < kDof; ++j) {
            const size_t h_base = j * 8;
            // 正/负线性通道近似保留带符号特征，经过 ELU 后依然保持光滑连续
            w1_[(h_base + 0) * kFlatDim + (0 + j)]             =  1.0f;   // +q_rel (now)
            w1_[(h_base + 1) * kFlatDim + (0 + j)]             = -1.0f;   // -q_rel (now)
            w1_[(h_base + 2) * kFlatDim + (3 + j)]             =  1.0f;   // +qd (now)
            w1_[(h_base + 3) * kFlatDim + (3 + j)]             = -1.0f;   // -qd (now)
            w1_[(h_base + 4) * kFlatDim + (6 + j)]             =  1.0f;   // +cmd (now)
            w1_[(h_base + 5) * kFlatDim + (6 + j)]             = -1.0f;   // -cmd (now)
            w1_[(h_base + 6) * kFlatDim + (kObsDim + 0 + j)]   =  0.25f;  // +q_rel (prev frame)
            w1_[(h_base + 7) * kFlatDim + (9 + j)]             =  0.20f;  // last_act damping context

            // 第二层汇总指令跟踪与速度阻尼特征
            const size_t g_base = j * 4;
            w2_[(g_base + 0) * kHidden1 + (h_base + 4)] =  2.2f;  // 朝目标指令推进
            w2_[(g_base + 0) * kHidden1 + (h_base + 5)] = -2.2f;
            w2_[(g_base + 1) * kHidden1 + (h_base + 0)] = -0.35f; // 适度位置反馈抑制超调
            w2_[(g_base + 1) * kHidden1 + (h_base + 1)] =  0.35f;
            w2_[(g_base + 2) * kHidden1 + (h_base + 2)] = -0.30f; // 速度阻尼项
            w2_[(g_base + 2) * kHidden1 + (h_base + 3)] =  0.30f;
            w2_[(g_base + 3) * kHidden1 + (h_base + 6)] = -0.15f; // 历史帧惯性补偿
            w2_[(g_base + 3) * kHidden1 + (h_base + 7)] =  0.10f;

            // 输出层映射为归一化残差动作 a_t (稍后乘以 action_scale = 0.25 rad)
            w3_[j * kHidden2 + (g_base + 0)] = 1.6f;
            w3_[j * kHidden2 + (g_base + 1)] = 1.0f;
            w3_[j * kHidden2 + (g_base + 2)] = 1.0f;
            w3_[j * kHidden2 + (g_base + 3)] = 1.0f;
        }
    }

    // 热路径零堆分配推理（使用预分配成员缓冲 h1_ / h2_）
    void infer(const std::array<float, kFlatDim>& obs,
               std::array<float, kDof>& act_out) noexcept {
        for (size_t i = 0; i < kHidden1; ++i) {
            float acc = b1_[i];
            const size_t row = i * kFlatDim;
            for (size_t k = 0; k < kFlatDim; ++k) {
                acc += w1_[row + k] * obs[k];
            }
            h1_[i] = elu(acc);
        }
        for (size_t i = 0; i < kHidden2; ++i) {
            float acc = b2_[i];
            const size_t row = i * kHidden1;
            for (size_t k = 0; k < kHidden1; ++k) {
                acc += w2_[row + k] * h1_[k];
            }
            h2_[i] = elu(acc);
        }
        for (size_t i = 0; i < kDof; ++i) {
            float acc = b3_[i];
            const size_t row = i * kHidden2;
            for (size_t k = 0; k < kHidden2; ++k) {
                acc += w3_[row + k] * h2_[k];
            }
            act_out[i] = acc;
        }
    }

private:
    static inline float elu(float x) noexcept {
        return (x >= 0.0f) ? x : (std::exp(x) - 1.0f);
    }

    std::array<float, kHidden1 * kFlatDim> w1_{};
    std::array<float, kHidden1>            b1_{};
    std::array<float, kHidden2 * kHidden1> w2_{};
    std::array<float, kHidden2>            b2_{};
    std::array<float, kDof * kHidden2>     w3_{};
    std::array<float, kDof>                b3_{};
    std::array<float, kHidden1>            h1_{};
    std::array<float, kHidden2>            h2_{};
};

// ============================================================================
// 3. 3-DOF 关节动力学植物模型 (含重力项、粘滞阻尼、库仑摩擦与力矩限幅)
// ============================================================================
struct SimConfig {
    std::string label;
    double duration_sec     = 4.0;
    float  action_scale     = 0.25f;   // 动作残差缩放 (rad)
    float  action_clip      = 6.0f;    // 动作安全裁剪
    float  lpf_alpha        = 0.65f;   // 动作低通滤波系数 (0=冻结, 1=直通)
    size_t delay_pd_steps   = 0;       // 总线延迟拍数 (1 拍 = 2 ms)
    double pos_noise_std    = 0.0;     // 编码器位置噪声 (rad)
    double vel_noise_std    = 0.0;     // 速度估计噪声 (rad/s)
    double friction_scale   = 1.0;     // 摩擦系数扰动
    double torque_gain      = 1.0;     // 电机温升 Kt 系数
};

struct SimReport {
    double rmse_deg         = 0.0;
    double max_err_deg      = 0.0;
    double rms_dtau_nm      = 0.0;     // 相邻 PD 拍力矩变化均方根 (衡量电机发热与齿面冲击)
    double infer_p50_us     = 0.0;
    double infer_p99_us     = 0.0;
    size_t policy_ticks     = 0;
    size_t pd_ticks         = 0;
};

VecD eval_cmd_pose(double t, const VecD& q_default) {
    VecD cmd{};
    cmd[0] = q_default[0] + 0.28 * std::sin(2.0 * kPi * 0.45 * t);
    cmd[1] = q_default[1] + 0.42 * std::sin(2.0 * kPi * 0.60 * t + 0.5);
    cmd[2] = q_default[2] - 0.55 * std::sin(2.0 * kPi * 0.60 * t + 0.5);
    return cmd;
}

double percentile_sorted(const std::vector<double>& v, double p) {
    if (v.empty()) return 0.0;
    const size_t idx = static_cast<size_t>(std::clamp(p, 0.0, 1.0) * static_cast<double>(v.size() - 1));
    return v[idx];
}

SimReport run_closed_loop(const SimConfig& cfg) {
    const VecD q_default{0.0, 0.70, -1.40};   // 典型四足/腿部舒适默认站立角 (rad)
    const VecD kp{45.0, 55.0, 55.0};
    const VecD kd{2.2, 2.8, 2.8};
    const VecD tau_limit{30.0, 35.0, 35.0};
    const VecD inertia{0.045, 0.085, 0.060};
    const VecD grav_gain{0.5, 4.2, 2.4};

    // 状态变量
    VecD q = q_default;
    VecD qd{0.0, 0.0, 0.0};
    VecD q_target = q_default;
    VecD prev_tau{0.0, 0.0, 0.0};

    std::array<float, kDof> last_act_raw{0.0f, 0.0f, 0.0f};
    std::array<float, kDof> act_filt{0.0f, 0.0f, 0.0f};
    std::array<float, kObsDim> obs_now{};
    std::array<float, kFlatDim> obs_flat{};
    std::array<float, kDof> act_out{};

    ObsRingBuffer<kObsDim, kHistLen> obs_ring;
    ActorMlpPolicy policy;

    // 预分配延迟队列与统计数组（500 Hz 物理环内零堆分配）
    std::deque<VecD> delay_buf(cfg.delay_pd_steps, VecD{0.0, 0.0, 0.0});
    const size_t total_pd_steps = static_cast<size_t>(std::round(cfg.duration_sec / kPdDt));
    std::vector<double> infer_times_us;
    infer_times_us.reserve(total_pd_steps / kDecim + 4);

    std::mt19937 rng(20261101);
    std::normal_distribution<double> n_pos(0.0, cfg.pos_noise_std);
    std::normal_distribution<double> n_vel(0.0, cfg.vel_noise_std);

    double sum_sq_err = 0.0;
    double max_err = 0.0;
    double sum_sq_dtau = 0.0;
    size_t policy_ticks = 0;

    for (size_t step = 0; step < total_pd_steps; ++step) {
        const double t = static_cast<double>(step) * kPdDt;
        const VecD cmd_pose = eval_cmd_pose(t, q_default);

        // 带传感器噪声的观测值
        VecD q_meas{}, qd_meas{};
        for (size_t j = 0; j < kDof; ++j) {
            q_meas[j]  = q[j]  + (cfg.pos_noise_std > 0.0 ? n_pos(rng) : 0.0);
            qd_meas[j] = qd[j] + (cfg.vel_noise_std > 0.0 ? n_vel(rng) : 0.0);
        }

        // ==================== 外环 50 Hz RL Policy 推理 ====================
        if (step % kDecim == 0) {
            // 装配单帧观测向量: [q_rel, qd*0.05, cmd_rel, last_act]
            for (size_t j = 0; j < kDof; ++j) {
                obs_now[0 + j] = static_cast<float>(q_meas[j] - q_default[j]);
                obs_now[3 + j] = static_cast<float>(qd_meas[j] * 0.15);
                obs_now[6 + j] = static_cast<float>(cmd_pose[j] - q_default[j]);
                obs_now[9 + j] = last_act_raw[j];
            }
            if (policy_ticks == 0) {
                obs_ring.reset(obs_now);
            }
            obs_ring.push_and_flatten(obs_now, obs_flat, 10.0f);

            const auto t0 = std::chrono::steady_clock::now();
            policy.infer(obs_flat, act_out);
            const auto t1 = std::chrono::steady_clock::now();
            infer_times_us.push_back(
                std::chrono::duration<double, std::micro>(t1 - t0).count());

            // 动作裁剪 + EMA 低通滤波 + 残差动作映射为目标关节角
            for (size_t j = 0; j < kDof; ++j) {
                const float a_clip = std::clamp(act_out[j], -cfg.action_clip, cfg.action_clip);
                last_act_raw[j] = a_clip;
                act_filt[j] = (1.0f - cfg.lpf_alpha) * act_filt[j] + cfg.lpf_alpha * a_clip;
                q_target[j] = q_default[j] + static_cast<double>(cfg.action_scale * act_filt[j]);
            }
            ++policy_ticks;
        }

        // ==================== 内环 500 Hz 硬实时 PD 执行 ====================
        VecD tau_cmd{};
        for (size_t j = 0; j < kDof; ++j) {
            const double tau = kp[j] * (q_target[j] - q_meas[j]) + kd[j] * (0.0 - qd_meas[j]);
            tau_cmd[j] = std::clamp(tau, -tau_limit[j], tau_limit[j]);
        }

        VecD tau_applied = tau_cmd;
        if (cfg.delay_pd_steps > 0) {
            delay_buf.push_back(tau_cmd);
            tau_applied = delay_buf.front();
            delay_buf.pop_front();
        }

        for (size_t j = 0; j < kDof; ++j) {
            const double tau_real = tau_applied[j] * cfg.torque_gain;
            const double grav_tau = grav_gain[j] * std::sin(q[j]);
            const double fric_tau = (0.35 * qd[j] + 0.12 * std::tanh(10.0 * qd[j])) * cfg.friction_scale;
            const double qdd = (tau_real - grav_tau - fric_tau) / inertia[j];

            // 半隐式欧拉积分（比显式欧拉在高刚度 PD 下更稳健）
            qd[j] += qdd * kPdDt;
            q[j]  += qd[j] * kPdDt;

            const double err = std::abs(cmd_pose[j] - q[j]);
            sum_sq_err += err * err;
            max_err = std::max(max_err, err);

            const double dtau = tau_applied[j] - prev_tau[j];
            sum_sq_dtau += dtau * dtau;
            prev_tau[j] = tau_applied[j];
        }
    }

    std::sort(infer_times_us.begin(), infer_times_us.end());
    SimReport rep;
    const double rad2deg = 180.0 / kPi;
    rep.rmse_deg     = std::sqrt(sum_sq_err / static_cast<double>(total_pd_steps * kDof)) * rad2deg;
    rep.max_err_deg  = max_err * rad2deg;
    rep.rms_dtau_nm  = std::sqrt(sum_sq_dtau / static_cast<double>(total_pd_steps * kDof));
    rep.infer_p50_us = percentile_sorted(infer_times_us, 0.50);
    rep.infer_p99_us = percentile_sorted(infer_times_us, 0.99);
    rep.policy_ticks = policy_ticks;
    rep.pd_ticks     = total_pd_steps;
    return rep;
}

void print_report(const SimConfig& cfg, const SimReport& r) {
    std::cout << "=== " << cfg.label << " ===\n"
              << std::fixed << std::setprecision(2)
              << "  Ticks (RL/PD)  : " << r.policy_ticks << " / " << r.pd_ticks << "\n"
              << "  Actor Latency  : P50=" << r.infer_p50_us << " us | P99=" << r.infer_p99_us << " us\n"
              << "  Tracking Error : RMSE=" << r.rmse_deg << " deg | Max=" << r.max_err_deg << " deg\n"
              << "  Smoothness     : RMS dTau=" << std::setprecision(3) << r.rms_dtau_nm << " Nm/tick\n\n";
}

}  // namespace

int main() {
    SimConfig nominal;
    nominal.label     = "Case 1: Nominal 50Hz RL + 500Hz PD (LPF alpha=0.65)";
    nominal.lpf_alpha = 0.65f;

    SimConfig sim2real;
    sim2real.label          = "Case 2: Sim-to-Real Stress (2ms Delay + Noise + Friction +30% + Kt -10%)";
    sim2real.lpf_alpha      = 0.65f;
    sim2real.delay_pd_steps = 1;
    sim2real.pos_noise_std  = 0.004;
    sim2real.vel_noise_std  = 0.05;
    sim2real.friction_scale = 1.30;
    sim2real.torque_gain    = 0.90;

    SimConfig no_lpf = sim2real;
    no_lpf.label     = "Case 3: Stress WITHOUT Action LPF (alpha=1.00 - Notice dTau Spike!)";
    no_lpf.lpf_alpha = 1.00f;

    const auto r1 = run_closed_loop(nominal);
    const auto r2 = run_closed_loop(sim2real);
    const auto r3 = run_closed_loop(no_lpf);

    print_report(nominal, r1);
    print_report(sim2real, r2);
    print_report(no_lpf, r3);

    assert(r1.infer_p99_us < 1000.0 && "50Hz CPU actor must stay well under 1 ms!");
    assert(std::isfinite(r2.rmse_deg) && r2.rmse_deg < 25.0);
    assert(r2.rms_dtau_nm < r3.rms_dtau_nm && "Action LPF must reduce torque jerk under sensor noise!");
    std::cout << "[PASS] RL 50Hz + PD 500Hz closed-loop & LPF smoothing assertions passed!\n";
    return 0;
}
```

### 一键编译与运行（VMware Ubuntu 24.04.5 LTS）

```bash
g++ -std=c++17 -O2 -Wall -Wextra rl_policy_pd_lab.cpp -o rl_policy_pd_lab
./rl_policy_pd_lab
```

通过对比 `Case 2 (LPF alpha=0.65)` 与 `Case 3 (alpha=1.00)`，你会直观看到：纯 CPU 下 50 Hz RL Actor 单次推理仅需**几微秒至十几微秒**，而在叠加真实编码器噪声与延迟后，**动作低通滤波显著削弱了每个控制拍的力矩毛刺 `RMS dTau`**，这在真机上直接决定电机发不发烫、减速器响不响！

---

## 11.7 本章工程验收清单

- [ ] 清晰理解非对称 Actor-Critic（PPO）训练与部署分离原则，知道为何 50 Hz Actor 只需纯 CPU 即可极速跑完。
- [ ] 能逐项核对本体观测向量 `[ang_vel, projected_gravity, cmd, q - q_default, qd, last_action]` 的坐标变换（`[w,x,y,z]` vs `[x,y,z,w]`）与关节重排表（Joint Remap LUT）。
- [ ] 掌握零分配环形历史帧缓冲、冷启动首帧填充、动作低通滤波与 500 Hz PD 闭环集成规范。
- [ ] 掌握 PyTorch `dynamo=False` 静态图 ONNX 导出与 `max_abs_diff < 1e-5` 数值一致性校验流程。
- [ ] 已编译运行 `rl_policy_pd_lab.cpp`，验证纯 CPU 50 Hz RL + 500 Hz PD 双速率闭环及 LPF 对噪声力矩毛刺的抑制效果。

👉 **下一章**：足式运动控制会走了，怎么让机械臂学会叠衣服、插拔线缆、端茶倒水这类极难手写奖励函数的灵巧操作？立即进入 [第 12 章：模仿学习（LeRobot、ACT 与 Diffusion / Flow Matching）](/embodied/tutorials/12-imitation-learning-act-diffusion)！
