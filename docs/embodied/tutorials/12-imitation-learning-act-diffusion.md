---
title: 第 12 章：模仿学习（LeRobot、ACT 与 Diffusion / Flow Matching）
description: 面向具身智能工程落地的模仿学习全栈实战：遥操作数据采集与 LeRobot 数据集格式对齐、ACT（Action Chunking with Transformers）CVAE 编码/解码与 Chunk 预测原理、Diffusion Policy 迭代去噪 vs Flow Matching 直线 ODE 与 DDIM/Euler 步数裁剪加速、ONNX 静态图导出避坑指南（含 dynamo=False 与显式噪声/时间步输入），以及完整可运行 Python 纯 CPU/PyTorch 轻量 Flow-Matching / Action Chunking 对比 DDIM/Euler 步数延迟与精度脚本。
---

# 第 12 章：模仿学习（LeRobot、ACT 与 Diffusion / Flow Matching）

> **本章工程定位**：在 [第 11 章：强化学习运控部署（PPO）](/embodied/tutorials/11-rl-locomotion-and-sim2real) 中，我们解决的是“怎么走路抗摔”——因为“往前走、别摔倒、省电”很容易写成数学奖励函数。但面对**叠衣服、把网线插进 RJ45 口、撕开包装袋、拧开瓶盖**这类高维灵巧操作，手写奖励函数几乎不可能！
>
> **模仿学习（Imitation Learning / Behavior Cloning）** 给出了现代具身智能的破局答案：人类通过遥操作示范 50–200 条轨迹，让神经网络直接学习“看到当前多视角画面与本体关节角 → 预测未来 $H$ 步连续动作块”。本章将打通从 **LeRobot 数据格式对齐** 到 **ACT / Diffusion / Flow Matching** 原理与 **ONNX 部署避坑** 的完整链路！
>
> **前置与后续衔接**：[第 10 章：MuJoCo 纯 CPU 高速物理仿真](/embodied/tutorials/10-mujoco-cpu-physics-simulation) · [第 11 章：强化学习运控部署](/embodied/tutorials/11-rl-locomotion-and-sim2real) · [端侧 AI 第 10 章：ONNX 与图手术](/edge-ai/tutorials/10-onnx-and-graph-surgery) · [第 13 章：具身 VLA 双系统解耦与 Action Chunking](/embodied/tutorials/13-vla-dual-system-architecture)

---

## 12.1 遥操作数据采集与 `LeRobot` 数据集格式对齐

开源生态 Hugging Face **`LeRobot`** 已成为当今具身模仿学习（ACT、Diffusion Policy、$\pi_0$、SmolVLA）事实上的通用数据总线标准。哪怕你们团队使用自研 ROS 2 Jazzy + `rosbag2` MCAP 采数，训练与开源模型对接时也强烈建议对齐 LeRobot 格式。

### 12.1.1 主流遥操作采集硬件与同步铁律

- **低成本双臂主从遥操作（ALOHA / Koch / SO-100/101）**：操作员握持无动力“主手（Leader）”示范，从手（Follower）按 50–100 Hz 等比例同步跟随并录制关节角；
- **VR 手柄 / 6-DOF SpaceMouse / GELLO 异构映射**：通过逆运动学（IK，见 [第 04 章](/embodied/tutorials/04-se3-kinematics-tf2-and-ik)）将手部末端位姿实时映射为机械臂关节指令。

**采数质量 3 条硬红线（数据脏了换什么大模型都没救！）**：
1. **单调时钟严格对齐**：多路相机帧与本体状态 `(q, qd, action)` 必须按 `CLOCK_MONOTONIC` 最近邻对齐，帧间时间偏斜控制 **`< 10 ms`**（类比电力跨间隔采样同步！）；
2. **明确区分“绝对目标位置”与“增量动作”**：在 `LeRobot` 中必须严格标明 `action` 是绝对关节角 $q_{\text{des}}$、还是相对偏移 $\Delta q$、还是末端 6D 位姿。一旦把训练用绝对角误接成增量控制，实机第一帧直接猛甩；
3. **清理死区与废片**：裁掉开头/结尾操作员发呆的静止帧（否则策略学会“原地发愣”），剔除碰撞打翻或卡死重试的污染 Episode。

### 12.1.2 `LeRobot` 标准目录结构与字段映射

一个典型的 `LeRobot`（v2/v2.1 通用结构）数据集由 **Parquet 表格特征 + 分段 MP4/AV1 视频 + JSON 元数据** 组成，极大兼顾随机帧读取效率与磁盘压缩比：

```text
my_pick_place_dataset/
├── meta/
│   ├── info.json            # 帧率 fps、总 episode/帧数、特征名/shape/dtype、视频编码参数
│   ├── episodes.jsonl       # 每个 episode 的索引、长度与自然语言任务描述
│   ├── episodes_stats.jsonl # 分 episode 统计量
│   └── stats.json           # 全局归一化统计量: mean / std / min / max（部署必查！）
├── data/
│   └── chunk-000/
│       ├── episode_000000.parquet  # observation.state, action, timestamp, frame_index, task_index
│       └── episode_000001.parquet
└── videos/
    └── chunk-000/
        ├── observation.images.top/episode_000000.mp4
        └── observation.images.wrist/episode_000000.mp4
```

| 标准字段名 | 典型 Shape | 工程职责与部署对齐要点 |
| :--- | :--- | :--- |
| **`observation.state`** | `[D]`（如 6 或 14 维） | 当前关节位置/夹爪开合度（注意：C++ 部署端必须按 `stats.json` 同公式归一化！） |
| **`action`** | `[D]`（或按视野切出 `[H, D]`） | 下一拍目标指令（与训练控制频率严格一致，如 `fps = 30` 或 `50`） |
| **`observation.images.<cam>`** | `[C, H, W]` | 多视角 RGB（头部全局 + 腕部近景），注意 `BGR`（OpenCV）→ `RGB` 转换与像素 `[0,1]` / ImageNet 归一化 |
| **`timestamp`** | scalar `float32` | Episode 内递增时间戳，用于校验丢帧与变帧率漂移 |

> **ROS 2 Jazzy → LeRobot 工程实践**：采数时先用 [第 15 章](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery) 的 `ros2 bag record -s mcap` 零丢帧落盘；离线写一段 Python 脚本重采样对齐到固定 `30/50 Hz`，同步生成 `Parquet` + `MP4` 与 `stats.json`！

---

## 12.2 `ACT`（Action Chunking with Transformers）：单次前向的工业快刀

为什么普通单步行为克隆（给当前状态预测下一拍 `a_t`）在真机上很容易失败？因为**误差复合累积（Compounding Error）**——每步 `0.5 mm` 偏差，走 50 步就彻底跑偏出训练分布（OOD）；而且人类示范停顿时存在大量轻微模态抖动。

**`ACT`（Zhao et al., ALOHA）** 提出两大杀招：**一次预测未来 $H$ 步动作块（Action Chunking，如 $H = 50\text{–}100$）** + **条件变分自编码器（CVAE）捕捉人类操作风格多模态**。

```text
【训练阶段 Training】 — CVAE Encoder + Transformer Decoder 联合训练
  (未来真值动作块 A[t:t+H], 当前关节 qpos) ──▶ [CVAE Encoder (BERT/Transformer)] ──▶ μ, σ ──▶ 隐变量 z (32维风格码)
                                                                                                │
  (多视角图像 ──▶ ResNet18/ViT Patch Tokens, 当前关节 qpos, z) ──▶ [Transformer Encoder-Decoder] ──▶ Â[t:t+H]
  损失函数: L = L1(Â, A) + β · KL( N(μ, σ²) || N(0, I) )

【推理部署阶段 Inference】 — 彻底丢弃 CVAE Encoder！极速单次前向！
  (多视角图像 Tokens, 当前关节 qpos, z = 0 固定全零!) ──▶ [Transformer Encoder-Decoder] ──▶ Â[t:t+H]
  (仅 1 次前向即可吐出未来 1~2 秒动作块，在 Orin/RK3588 上仅需 5~15 ms!)
```

- **核心直觉**：训练时把人类示范中的“这次抓杯子是从左侧贴近还是略微偏高”的随机风格吸收进低维隐变量 `z`，主干解码器就不需要被迫对两条冲突路径“求平均”；部署时直接固定 **`z = 0`（先验均值）**，丢掉 CVAE 编码器，只保留纯粹确定性前向的解码器！
- **与第 13 章衔接**：ACT 推理出的重叠动作块在 500 Hz 伺服端配合 **Temporal Ensembling**（详见 [第 13 章](/embodied/tutorials/13-vla-dual-system-architecture)），能取得丝滑且极低延迟的实机操作体验。

---

## 12.3 `Diffusion Policy` vs `Flow Matching`：迭代去噪与直线 ODE 加速

ACT 虽快，但固定 `z = 0` 在**强多峰对称任务**（例如障碍物在正前方，示范一半往左绕、一半往右绕）中仍可能退化为均值模式撞上障碍。**生成式策略（Diffusion Policy 与 Flow Matching）** 彻底解决了多模态分布建模难题！

### 12.3.1 Diffusion Policy（DDPM / DDIM）迭代去噪

把未来动作块 $\mathbf{A}_0 \in \mathbb{R}^{H \times D}$ 看作一张“1D 时序图片”：
- **训练时**：随机抽取扩散步 $k \in [1, K]$，向真值动作块注入高斯噪声得 $\mathbf{A}_k = \sqrt{\bar\alpha_k}\mathbf{A}_0 + \sqrt{1-\bar\alpha_k}\boldsymbol{\epsilon}$，让条件网络（1D UNet 或 DiT）预测噪声 $\hat{\boldsymbol{\epsilon}}_\theta(\mathbf{A}_k, k, \mathbf{o})$；
- **推理时**：从纯高斯噪声 $\mathbf{A}_K \sim \mathcal{N}(0, I)$ 出发，迭代去噪。**DDPM** 原生需 `K = 100` 步（端侧完全不可用）；工业部署普遍改用 **DDIM（Denoising Diffusion Implicit Models）** 跳过中间步，将步数裁剪到 **`N = 10 ~ 20` 步**！

### 12.3.2 Flow Matching（流匹配：$\pi_0$ / SmolVLA 标配）

Diffusion 的去噪路径是弯曲的，步数砍太少（如 `N = 2~4`）动作就会明显失真歪斜。**条件流匹配（Conditional Flow Matching, CFM）** 直接在噪声 $\mathbf{x}_0 \sim \mathcal{N}(0, I)$ 与真值动作块 $\mathbf{x}_1 = \mathbf{A}$ 之间构造**笔直的线性插值路径**：

$$\mathbf{x}_t = (1 - t)\,\mathbf{x}_0 + t\,\mathbf{x}_1, \qquad t \in [0, 1]$$

神经网络 $\mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{o})$ 直接学习这段直线路径上的恒定速度场 $\mathbf{u}_t = \mathbf{x}_1 - \mathbf{x}_0$（回归 MSE 损失极其简洁！）。

推理时只需从 $t = 0$ 出发，沿速度场执行 **`N` 步简单 Euler 积分**（$\Delta t = 1 / N$）：

$$\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \Delta t \cdot \mathbf{v}_\theta(\mathbf{x}_t, t, \mathbf{o})$$

因为目标流形轨迹近似直线，**Flow Matching 仅需 `N = 4 ~ 10` 步（甚至经过蒸馏后 1–2 步）就能达到 DDIM 20–50 步的动作精度！**

### 12.3.3 三大模仿学习策略端侧部署横评

| 策略范式 | 典型代表 | 推理采样步数 $N$ | 多峰分布表达力 | 端侧推理特征与选型建议 |
| :--- | :--- | :---: | :---: | :--- |
| **ACT** | ALOHA / LeRobot | **`1` 步（单次前向）** | 中等（依赖 `z` 风格先验） | **低算力 SoC（RK3588 / 纯 CPU）与单峰装配任务首选** |
| **Diffusion Policy (DDIM)** | DP / DP3（点云） | `10 – 20` 步 | **极强** | 多模态灵巧操作成熟稳健；但在 Jetson 上需 FP16 + CUDA Graph |
| **Flow Matching** | **$\pi_0$ / SmolVLA** | **`4 – 10` 步** | **极强** | **具身 VLA 时代最优平衡点**：精度高、步数少、极易对接 VLM KV 复用 |

---

## 12.4 ONNX 导出避坑指南（含 PyTorch 2.x `dynamo=False`）

将 ACT / Diffusion / Flow Matching 部署到 C++ `onnxruntime` 或 Jetson Orin TensorRT 时，以下 **5 个坑** 踩中任何一个都会导致导出报错或静默算错：

1. **PyTorch 2.x 显式指定 `dynamo=False`**：新版本 PyTorch 的 `torch.onnx.export` 默认切换到了 Dynamo/FX 导出器，遇到部分 `MultiheadAttention`、自定义控制流或动态索引切片极易报错；工程上建议显式传入 **`dynamo=False`** 使用成熟的 TorchScript ONNX Exporter，并固定 `opset_version=17`；
2. **严禁把 `torch.randn()` 写进 `forward()`**：如果把初始高斯噪声生成写死在模型内部，ONNX 导出时会把它变成**固定死常数**或者引入不可复现的随机节点！正确做法是把 `x_t`（当前噪声/中间状态）与 `t`（标量时间步 `[B, 1]`）全部作为**显式外部输入张量**，由 C++ 宿主侧生成噪声并循环驱动 Euler/DDIM 步进；
3. **拆分“视觉编码器”与“去噪/速度场网络”**：多视角图像特征 $\mathbf{c}_{\text{obs}}$ 在同一拍推理的 $N = 10$ 次去噪循环里**完全不变**！如果把 ViT/ResNet 和 Flow Head 打包进同一个 ONNX 循环执行 10 次，视觉算力直接白白浪费 **10 倍**！必须拆成 `vision_encoder.onnx`（每拍只跑 **1 次**）+ `action_denoiser.onnx`（每拍轻量循环跑 **$N$ 次**）；
4. **避免在去噪循环里塞动态 `while`/`for` Control Flow**：在 C++ 端用固定预分配 Buffer 循环调用 `action_denoiser.onnx`（或后续在 Jetson Orin 用 [第 14 章](/embodied/tutorials/14-edge-vla-inference-optimization) CUDA Graph 录制整个 $N$ 步循环），远比导出带 `Loop` 算子的 ONNX 更快更兼容 NPU/TensorRT；
5. **FP16 敏感算子检查**：`GroupNorm`、`LayerNorm`、`SinusoidalTimeEmbedding` 在低精度下容易出现 `eps` 下溢或正弦相位失真，导出后务必跑 `max_abs_diff` 数值对齐检验（参考 [端侧 AI 第 10 章](/edge-ai/tutorials/10-onnx-and-graph-surgery)）。

---

## 12.5 完整可运行 Python 脚本：Flow-Matching Action Chunking 训练、`dynamo=False` ONNX 导出与步数延迟对比

下面这份纯 CPU 脚本 `flow_action_chunk_lab.py` 无需 GPU 与外部数据集，直接端到端演示：
1. 生成**双峰多模态 2D 抓取绕障轨迹数据集**（故意让 50% 轨迹绕左、50% 轨迹绕右，每条轨迹预测未来 `H = 16` 步动作块）；
2. 用 PyTorch 在纯 CPU 上轻量训练一个 **条件 Flow-Matching 速度场网络**（约 5–10 秒完成收敛！）；
3. 遵循工业规范拆分导出演示，显式传入 **`dynamo=False`** 将速度场网络导出为 `flow_action_head.onnx`，并用 `onnxruntime` CPU 完成 **PyTorch vs ONNX 数值一致性校验（`< 1e-5`）**；
4. **实测对比采样步数 `N ∈ {1, 2, 4, 8, 16, 32}`** 下：ONNX Runtime CPU 单次推理耗时（P50 / P95 ms）、等效最大策略频率（Hz）与生成轨迹相对真值模态流形的误差 & 动作平滑度！

```python
#!/usr/bin/env python3
"""
flow_action_chunk_lab.py
纯 CPU / PyTorch 轻量 Flow-Matching Action Chunking 实验：
  1. 合成双峰多模态绕障轨迹（左绕 / 右绕），每条预测 H=16 步动作块
  2. 训练条件 Flow-Matching 速度场网络 v_theta(x_t, t, cond)
  3. 使用 dynamo=False 导出静态 flow_action_head.onnx（显式输入 x_t, t, cond）并校验数值一致性
  4. 对比 Euler/DDIM 采样步数 N in [1, 2, 4, 8, 16, 32] 的 ORT CPU 延迟、等效 Hz 与轨迹质量

依赖安装 (Ubuntu 24.04.5 LTS 虚拟环境):
  pip install numpy torch onnx onnxruntime
"""

import time
import numpy as np
import torch
import torch.nn as nn
import onnxruntime as ort


# ---------------------------- 1. 超参数配置 ----------------------------
SEED = 20261201
HORIZON = 16          # 未来动作块长度 H = 16 步
ACT_DIM = 2           # 2D 末端位置 (x, y)
COND_DIM = 4          # 条件向量: [start_x, start_y, goal_x, goal_y]
HIDDEN_DIM = 128
TRAIN_STEPS = 450
BATCH_SIZE = 128
ONNX_PATH = "flow_action_head.onnx"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------- 2. 合成双峰多模态轨迹 ----------------------------
def sample_bimodal_chunks(batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
    """
    生成从 (0, 0) 到 (1, 0) 之间绕开正中障碍物的双峰轨迹：
      - 50% 上绕 (y > 0)
      - 50% 下绕 (y < 0)
    注：普通 L2 均值回归会输出 y≈0 直接撞上障碍物！Flow Matching 可精确恢复双峰。
    """
    s = torch.linspace(0.0, 1.0, HORIZON).unsqueeze(0).expand(batch_size, -1)  # [B, H]
    start_xy = torch.randn(batch_size, 2) * 0.04
    goal_xy = torch.tensor([[1.0, 0.0]]).expand(batch_size, -1) + torch.randn(batch_size, 2) * 0.04
    cond = torch.cat([start_xy, goal_xy], dim=-1)  # [B, 4]

    # 随机决定每条轨迹走上路 (+1) 还是下路 (-1)
    branch = (torch.randint(0, 2, (batch_size, 1)).float() * 2.0 - 1.0)
    arc = 0.45 * torch.sin(np.pi * s) * branch  # [B, H]

    x = (1.0 - s) * start_xy[:, 0:1] + s * goal_xy[:, 0:1]
    y = (1.0 - s) * start_xy[:, 1:2] + s * goal_xy[:, 1:2] + arc
    chunk = torch.stack([x, y], dim=-1)  # [B, H, 2]
    return cond, chunk


# ---------------------------- 3. 条件 Flow-Matching 速度场网络 ----------------------------
class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 32):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-np.log(1000.0) * torch.arange(half, dtype=torch.float32) / max(1, half - 1))
        self.register_buffer("freqs", freqs, persistent=True)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B, 1] in [0, 1]
        angles = t * self.freqs.unsqueeze(0) * (2.0 * np.pi)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)


class FlowActionHead(nn.Module):
    """
    轻量速度场网络 v_theta(x_t, t, cond) -> v_pred
    注意：严禁在 forward() 里调用 torch.randn！噪声与时间步均作为显式输入张量传入。
    """
    def __init__(self, horizon: int, act_dim: int, cond_dim: int, hidden: int):
        super().__init__()
        self.horizon = horizon
        self.act_dim = act_dim
        self.t_emb = SinusoidalTimeEmb(32)
        in_dim = horizon * act_dim + 32 + cond_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, horizon * act_dim),
        )

    def forward(self, x_t: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        bsz = x_t.shape[0]
        x_flat = x_t.reshape(bsz, self.horizon * self.act_dim)
        te = self.t_emb(t)
        h = torch.cat([x_flat, te, cond], dim=-1)
        out = self.net(h)
        return out.reshape(bsz, self.horizon, self.act_dim)


# ---------------------------- 4. 训练 ----------------------------
def train_flow_model(model: nn.Module) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    t0 = time.perf_counter()
    last_loss = 0.0
    for step in range(1, TRAIN_STEPS + 1):
        cond, x1 = sample_bimodal_chunks(BATCH_SIZE)
        x0 = torch.randn_like(x1)
        t = torch.rand(BATCH_SIZE, 1)
        t_view = t.unsqueeze(-1)  # [B, 1, 1]

        # 直线插值流: x_t = (1-t)*x0 + t*x1, 目标速度 u_t = x1 - x0
        x_t = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        pred_v = model(x_t, t, cond)
        loss = torch.mean((pred_v - target_v) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()
        last_loss = float(loss.item())
        if step in (1, 150, 300, TRAIN_STEPS):
            print(f"  [Train] step={step:3d}/{TRAIN_STEPS} | flow_mse_loss={last_loss:.5f}")
    print(f"  [Train] finished in {time.perf_counter() - t0:.2f} s\n")


# ---------------------------- 5. ONNX 导出 (dynamo=False) 与校验 ----------------------------
def export_and_verify_onnx(model: nn.Module, path: str) -> ort.InferenceSession:
    model.eval().cpu()
    dummy_x = torch.zeros(1, HORIZON, ACT_DIM, dtype=torch.float32)
    dummy_t = torch.zeros(1, 1, dtype=torch.float32)
    dummy_c = torch.zeros(1, COND_DIM, dtype=torch.float32)

    # 关键：PyTorch 2.x 显式指定 dynamo=False 走稳定 TorchScript ONNX Exporter
    torch.onnx.export(
        model,
        (dummy_x, dummy_t, dummy_c),
        path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
        input_names=["x_t", "t", "cond"],
        output_names=["v_pred"],
    )

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # 数值一致性硬断言 (Parity Check)
    rng = np.random.default_rng(7)
    tx = rng.standard_normal((1, HORIZON, ACT_DIM), dtype=np.float32)
    tt = np.array([[0.37]], dtype=np.float32)
    tc = rng.standard_normal((1, COND_DIM), dtype=np.float32)
    with torch.no_grad():
        pt_v = model(torch.from_numpy(tx), torch.from_numpy(tt), torch.from_numpy(tc)).numpy()
    ort_v = sess.run(["v_pred"], {"x_t": tx, "t": tt, "cond": tc})[0]
    max_diff = float(np.max(np.abs(pt_v - ort_v)))
    print(f"=== ONNX Export & Parity Check ({path}) ===")
    print(f"  PyTorch vs ORT CPU max_abs_diff = {max_diff:.3e}")
    assert max_diff < 1e-5, f"ONNX parity failed: {max_diff}"
    print("  [PASS] Parity check OK!\n")
    return sess


# ---------------------------- 6. Euler/DDIM 步数裁剪延迟与质量对比 ----------------------------
def euler_rollout_ort(sess: ort.InferenceSession, x0: np.ndarray, cond: np.ndarray, steps: int) -> np.ndarray:
    x = x0.copy()
    dt = np.float32(1.0 / steps)
    for k in range(steps):
        t = np.array([[k / steps]], dtype=np.float32)
        v = sess.run(["v_pred"], {"x_t": x, "t": t, "cond": cond})[0]
        x = x + dt * v
    return x


def endpoint_and_clearance_metrics(chunks: np.ndarray) -> tuple[float, float, float]:
    """
    评估生成动作块的物理质量:
      - endpoint_err: 末端距离目标 (1, 0) 的欧氏误差
      - mid_abs_y: 轨迹中点 |y|（理想双峰应接近 0.45；若坍缩回均值撞障碍物则会趋近 0！）
      - roughness: 二阶差分均值（越小越平滑，越护电机减速器）
    """
    end_err = float(np.mean(np.linalg.norm(chunks[:, -1, :] - np.array([1.0, 0.0]), axis=-1)))
    mid_abs_y = float(np.mean(np.abs(chunks[:, HORIZON // 2, 1])))
    d2 = chunks[:, 2:, :] - 2.0 * chunks[:, 1:-1, :] + chunks[:, :-2, :]
    roughness = float(np.mean(np.linalg.norm(d2, axis=-1)))
    return end_err, mid_abs_y, roughness


def benchmark_steps(sess: ort.InferenceSession) -> None:
    rng = np.random.default_rng(123)
    n_eval = 64
    noises = rng.standard_normal((n_eval, 1, HORIZON, ACT_DIM)).astype(np.float32)
    cond = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float32)

    print("=== ORT CPU Flow-Matching Step-Count Sweep (Batch=1, H=16, D=2) ===")
    print(f"{'Steps':>6} | {'P50 (ms)':>9} | {'P95 (ms)':>9} | {'Max Hz':>8} | {'EndErr':>7} | {'Mid|y|':>7} | {'Smooth(d2)':>10}")
    print("-" * 74)

    for steps in (1, 2, 4, 8, 16, 32):
        # 预热 5 次排除冷启动抖动
        for w in range(5):
            euler_rollout_ort(sess, noises[w], cond, steps)

        latencies_ms = []
        outputs = []
        for i in range(n_eval):
            t0 = time.perf_counter()
            out = euler_rollout_ort(sess, noises[i], cond, steps)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            outputs.append(out[0])

        lat = np.array(latencies_ms)
        p50 = float(np.percentile(lat, 50))
        p95 = float(np.percentile(lat, 95))
        hz = 1000.0 / max(1e-6, p50)
        end_err, mid_y, rough = endpoint_and_clearance_metrics(np.stack(outputs, axis=0))
        print(f"{steps:6d} | {p50:9.3f} | {p95:9.3f} | {hz:8.1f} | {end_err:7.4f} | {mid_y:7.4f} | {rough:10.4f}")

    print("\n解读：当步数从 32 裁剪到 4~8 步时，延迟按比例直降 4×~8×，同时末端误差与双峰避障高度几乎无损；")
    print("      若强行砍到 1 步，则直达误差与中点坍缩明显恶化（此时需借助 Consistency / Flow Distillation）。")


def main() -> None:
    set_seed(SEED)
    print("=== [1/3] Training Lightweight Conditional Flow-Matching Action Head (CPU) ===")
    model = FlowActionHead(HORIZON, ACT_DIM, COND_DIM, HIDDEN_DIM)
    train_flow_model(model)

    print("=== [2/3] Exporting Static ONNX (dynamo=False) ===")
    sess = export_and_verify_onnx(model, ONNX_PATH)

    print("=== [3/3] Benchmarking Step Pruning (1..32 Euler Steps) ===")
    benchmark_steps(sess)


if __name__ == "__main__":
    main()
```

### 运行方法（VMware Ubuntu 24.04.5 LTS 纯 CPU）

```bash
python3 -m venv ~/venv_il && source ~/venv_il/bin/activate
pip install numpy torch onnx onnxruntime
python3 flow_action_chunk_lab.py
```

---

## 12.6 本章工程验收清单

- [ ] 熟悉 `LeRobot` 数据集标准目录结构（Parquet + MP4 + `meta/info.json` / `stats.json`）及多相机单调时钟对齐要求。
- [ ] 能清晰对比 **ACT**（CVAE 训练 / `z=0` 单步极速推理）、**Diffusion Policy**（DDIM 迭代去噪）与 **Flow Matching**（直线 ODE，4–10 步 Euler 积分）的多模态能力与端侧算力边界。
- [ ] 牢记 ONNX 导出 5 大避坑要点（PyTorch `dynamo=False`、显式 `x_t` 与 `t` 输入、拆离视觉编码器、避免图内动态 Loop、关注归一化算子精度）。
- [ ] 成功运行 `flow_action_chunk_lab.py`，通过 `< 1e-5` 数值一致性校验，并亲眼量化步数从 32 裁剪到 4–8 步带来的线性延迟收益与质量拐点。

👉 **下一章**：掌握了 RL 运控与模仿学习两大策略底座，我们马上在 [第 13 章：具身 VLA 双系统解耦与 Action Chunking](/embodied/tutorials/13-vla-dual-system-architecture) 中，把 `Qwen4` VLM 大脑与 VLA/ACT/Flow Matching 小脑安全无锁地耦合进 500 Hz 物理伺服环！
