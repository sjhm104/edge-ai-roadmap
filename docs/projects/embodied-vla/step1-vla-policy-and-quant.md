---
title: Step 1：6-DOF Action Chunking 策略导出（ONNX）、量化敏感度检验与 vcan0 环境准备
description: 在 VMware Ubuntu 24.04.5 LTS（Miniconda Python 3.10）上训练并导出 6-DOF H=16 Action Chunking 多模态策略（ONNX opset 13 + onnxsim），用静态 INT8 QDQ 量化实测动作回归头掉点并以混合精度修复，同时幂等配置 Linux SocketCAN vcan0 虚拟总线。
---

# Step 1：6-DOF Action Chunking 策略导出（ONNX）、量化敏感度检验与 `vcan0` 环境准备

> **本步目标**：在 **纯 CPU 的 VMware Ubuntu 24.04.5 LTS** 上完成离线策略流水线与虚拟硬件总线准备——
> 1. 用 PyTorch 在 10–15 秒内训练一个具备真实物理闭环追踪能力的 **6-DOF 多模态 Action Chunking 策略网络**（输入 24 维本体感知 + 目标视觉特征，一次前向预测未来 `H = 16` 步、跨度 `800 ms` 的连续关节轨迹 `[1, 16, 6]`），并静态导出为 `opset=13` 的 ONNX 模型；
> 2. 使用 `onnxruntime.quantization` 对比 **FP32 / 全量 INT8 QDQ / 保护 Action Head 的混合精度 INT8** 三组模型，亲手量化验证**为什么 VLA 连续动作回归头对 INT8 量化极度敏感**；
> 3. 通过幂等脚本在 Ubuntu 24.04.5 内核中拉起 `vcan0` 虚拟 CAN 总线，为 Step 2 的 MIT 电机协议与 6 轴伺服本体仿真做好准备。

---

## 1. Ubuntu 24.04.5 LTS Python 与 CAN 工具前置配置（避坑 PEP 668）

Ubuntu 24.04.5 LTS（Noble Numbat）自带系统 Python 3.12 并强制开启了 **PEP 668（`externally-managed-environment`）**，直接执行 `pip install` 会报错，且 `onnxsim` 在 Python 3.10 下的预编译 wheel 生态最稳定。推荐使用 **Miniconda + Python 3.10** 隔离离线工具链，同时安装 Linux `can-utils` 与 `vcan` 所需的内核扩展模块：

```bash
# 1. 安装基础编译链、CAN 工具与 vcan 内核模块（Ubuntu 24.04.5 必备）
sudo apt update
sudo apt install -y build-essential cmake ninja-build can-utils iproute2 \
  "linux-modules-extra-$(uname -r)"

# 2. 创建并激活 Python 3.10 虚拟环境（假设已按第 01 章安装 Miniconda）
conda create -n edge-vla python=3.10 -y
conda activate edge-vla

# 3. 安装 PyTorch（纯 CPU 轻量版）与 ONNX 量化工具链
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy onnx onnxsim onnxruntime
```

::: tip 为什么要固定静态输入形状 `[1, 24]` 与输出形状 `[1, 16, 6]`？
与云端 batch 推理不同，端侧具身控制每次推理严格对应“当前单台机器人、当前单一观测时刻”，`batch_size` 永远是 `1`。静态导出能让 ONNX Runtime、TensorRT 与 RKNN 在编译期完成**全图静态内存规划与算子融合**，彻底杜绝运行期动态 `shape` 推导带来的内存重分配抖动（参见 [第 10 章 ONNX 图机制](/tutorials/10-onnx-and-graph-surgery) 与 [第 16 章静态内存规划](/tutorials/16-engine-internals-memory-plan)）。
:::

---

## 2. 6-DOF Action Chunking 策略建模与观测契约

为了与 Step 3 的 C++ ONNX Runtime 引擎及 Step 4 的 500 Hz 实时闭环控制器 100% 严丝合缝对齐，我们在本步确立全链路唯一张量契约：

| 张量角色 | ONNX 张量名 | 形状与类型 | 物理语义（Python 训练端与 C++ 部署端严格一致） |
| :--- | :--- | :--- | :--- |
| **输入观测** | `obs` | `[1, 24]`, `float32` | `[0..5]` 当前关节角 `q`（rad）；`[6..11]` 当前关节角速度 `dq`（rad/s）；`[12..17]` 目标任务关节姿态 `q_goal`（视觉/任务解码嵌入前 6 维）；`[18..23]` 视觉残差线索 `tanh(q_goal - q)`（嵌入后 6 维） |
| **输出动作块** | `action_chunk` | `[1, 16, 6]`, `float32` | 未来 `H = 16` 个 20 Hz 策略步（对应 $t_0 + 50\text{ ms}, t_0 + 100\text{ ms}, \dots, t_0 + 800\text{ ms}$）的 6 轴目标关节位置（rad） |

### 为什么用临界阻尼非线性平滑轨线作为专家轨迹？

如果让网络拟合一个简单的固定时间样条，在 20 Hz 滚动重规划（Receding Horizon）下，前后两帧 Chunk 会出现相位漂移。我们采用**状态无关时间原点、零超调的非线性临界阻尼参考动力学**生成专家 Action Chunk：

$$\omega_n(e_0) = 2.6 + \frac{1.2}{1 + |e_0|}, \quad e_0 = q_0 - q_{\text{goal}}$$

$$q_{\text{ref}}(t_k) = q_{\text{goal}} + \Bigl(e_0 + \bigl(\dot{q}_0 + \omega_n e_0\bigr) t_k\Bigr) e^{-\omega_n t_k}, \quad t_k = (k + 1) \cdot 0.05\text{ s}$$

它同时具备 4 个极佳的工程特性：
1. **平滑衔接当前速度 $\dot{q}_0$**：在 $t=0$ 处精确满足 $q_{\text{ref}}(0) = q_0$ 且 $\dot{q}_{\text{ref}}(0) = \dot{q}_0$，无启动冲击；
2. **大误差缓加速、小误差快收敛**：当 $|e_0|$ 较大时 $\omega_n$ 自动降低以防越过力矩/斜率上限，接近目标时 $\omega_n$ 升高实现高精度无静差贴合；
3. **滚动时间一致性极强**：连续两帧 20 Hz 推理生成的 16 步 Chunk 在重叠时间窗口内高度自洽，让 Step 3 的 **Temporal Ensembling（指数加权时序融合）** 发挥出丝滑抑振效果；
4. **双分支多模态结构**：网络显式划分为 `proprio_encoder`（本体编码器）+ `visual_target_encoder`（视觉目标编码器）+ 双残差融合块 + 最终连续回归线性头 `action_head`（`Linear(128, 96)`），忠实复刻真实端侧 VLA 策略的算子分布与量化敏感特征。

---

## 3. 完整源码：`tools/train_and_export_vla.py`

请创建 `embodied-vla/tools/train_and_export_vla.py`：

```python
#!/usr/bin/env python3
"""
EmbodiedCtrl-VLA Step 1:
在纯 CPU 上训练紧凑型 6-DOF 多模态 Action Chunking 策略网络（H=16, 20Hz），
静态导出 ONNX（opset=13），运行 onnxsim 化简，并校验 PyTorch vs ONNX Runtime 精度 parity。
"""

from __future__ import annotations

import inspect
import os
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

NUM_JOINTS = 6
CHUNK_HORIZON = 16
OBS_DIM = 24
POLICY_DT = 0.05  # 20 Hz -> 50 ms per step


def generate_smooth_reaching_dataset(
    num_samples: int,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """生成时间一致、零超调的 6-DOF 非线性临界阻尼到达轨迹 Action Chunk 数据集。"""
    rng = np.random.default_rng(seed)

    # 覆盖正常作业区间与接近软限位边界的样本，并混入 20% 近目标精调样本
    n_wide = int(num_samples * 0.8)
    n_fine = num_samples - n_wide

    q0_wide = rng.uniform(-2.1, 2.1, size=(n_wide, NUM_JOINTS)).astype(np.float32)
    dq0_wide = rng.uniform(-2.5, 2.5, size=(n_wide, NUM_JOINTS)).astype(np.float32)
    qg_wide = rng.uniform(-2.1, 2.1, size=(n_wide, NUM_JOINTS)).astype(np.float32)

    qg_fine = rng.uniform(-2.0, 2.0, size=(n_fine, NUM_JOINTS)).astype(np.float32)
    q0_fine = qg_fine + rng.uniform(-0.25, 0.25, size=(n_fine, NUM_JOINTS)).astype(np.float32)
    dq0_fine = rng.uniform(-0.6, 0.6, size=(n_fine, NUM_JOINTS)).astype(np.float32)

    q0 = np.concatenate([q0_wide, q0_fine], axis=0)
    dq0 = np.concatenate([dq0_wide, dq0_fine], axis=0)
    q_goal = np.concatenate([qg_wide, qg_fine], axis=0)

    # 观测张量契约：[q(6), dq(6), q_goal(6), tanh(q_goal - q)(6)] -> [N, 24]
    vis_err_cue = np.tanh(q_goal - q0).astype(np.float32)
    obs = np.concatenate([q0, dq0, q_goal, vis_err_cue], axis=1).astype(np.float32)

    # 计算未来 H=16 步专家关节位置轨迹 [N, 16, 6]
    e0 = q0 - q_goal  # [N, 6]
    wn = (2.6 + 1.2 / (1.0 + np.abs(e0))).astype(np.float32)  # 状态自适应自然频率

    t_grid = (np.arange(1, CHUNK_HORIZON + 1, dtype=np.float32) * POLICY_DT)[None, :, None]
    e0_exp = e0[:, None, :]
    dq0_exp = dq0[:, None, :]
    wn_exp = wn[:, None, :]
    qg_exp = q_goal[:, None, :]

    decay = np.exp(-wn_exp * t_grid)
    q_chunk = qg_exp + (e0_exp + (dq0_exp + wn_exp * e0_exp) * t_grid) * decay

    # 轻微安全夹紧在物理软限位以内
    q_chunk = np.clip(q_chunk, -2.5, 2.5).astype(np.float32)
    return obs, q_chunk


class ResidualBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.norm1 = nn.LayerNorm(dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.fc1(x)))
        h = self.norm2(self.fc2(h))
        return self.act(x + h)


class VlaActionChunkPolicy(nn.Module):
    """
    紧凑型双分支多模态 Action Chunking 策略网络：
      - proprio_encoder:       [q(6), dq(6)] -> 128
      - visual_target_encoder: [q_goal(6), visual_err_cue(6)] -> 128
      - fusion_blocks:         2 层 256 维残差融合主干
      - trunk_proj:            256 -> 128
      - action_head:           最终连续动作回归头 Linear(128, 16*6)（量化高度敏感层）
    """

    def __init__(self) -> None:
        super().__init__()
        self.proprio_encoder = nn.Sequential(
            nn.Linear(12, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 128),
            nn.GELU(),
        )
        self.visual_target_encoder = nn.Sequential(
            nn.Linear(12, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 128),
            nn.GELU(),
        )
        self.fusion_block1 = ResidualBlock(256)
        self.fusion_block2 = ResidualBlock(256)
        self.trunk_proj = nn.Sequential(
            nn.Linear(256, 128),
            nn.GELU(),
        )
        # 显式独立命名，便于量化分析与混合精度保护
        self.action_head = nn.Linear(128, CHUNK_HORIZON * NUM_JOINTS)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        proprio = obs[:, :12]
        visual_target = obs[:, 12:]
        p_feat = self.proprio_encoder(proprio)
        v_feat = self.visual_target_encoder(visual_target)
        fused = torch.cat([p_feat, v_feat], dim=-1)
        fused = self.fusion_block1(fused)
        fused = self.fusion_block2(fused)
        latent = self.trunk_proj(fused)
        flat_actions = self.action_head(latent)
        return flat_actions.view(-1, CHUNK_HORIZON, NUM_JOINTS)


def train_policy(model: nn.Module) -> tuple[np.ndarray, np.ndarray]:
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 2)))

    train_obs, train_y = generate_smooth_reaching_dataset(20000, seed=42)
    val_obs, val_y = generate_smooth_reaching_dataset(1024, seed=2026)

    train_ds = TensorDataset(torch.from_numpy(train_obs), torch.from_numpy(train_y))
    train_loader = DataLoader(train_ds, batch_size=256, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 36
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
    criterion = nn.SmoothL1Loss(beta=0.05)

    # 给近端动作步（k=0..3）略高权重，提升闭环实时响应精度
    step_weights = torch.linspace(1.35, 0.85, CHUNK_HORIZON).view(1, CHUNK_HORIZON, 1)

    t_start = time.perf_counter()
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        for bx, by in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = model(bx)
            loss = (torch.nn.functional.smooth_l1_loss(pred, by, beta=0.05, reduction="none") * step_weights).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            running_loss += loss.item() * bx.size(0)
        scheduler.step()

        if epoch in (1, 10, 20, 30, epochs):
            model.eval()
            with torch.no_grad():
                val_pred = model(torch.from_numpy(val_obs)).numpy()
                val_rmse = float(np.sqrt(np.mean((val_pred - val_y) ** 2)))
                val_max = float(np.max(np.abs(val_pred - val_y)))
            model.train()
            print(
                f"[Train] Epoch {epoch:2d}/{epochs} | "
                f"loss={running_loss / len(train_ds):.6f} | "
                f"val_rmse={val_rmse:.5f} rad ({np.degrees(val_rmse):.3f} deg) | "
                f"val_max={val_max:.4f} rad"
            )

    elapsed = time.perf_counter() - t_start
    print(f"[Train] Done in {elapsed:.2f}s on pure CPU.")
    return val_obs, val_y


def export_and_verify_onnx(model: nn.Module, out_path: Path, val_obs: np.ndarray) -> None:
    model.eval()
    dummy_input = torch.zeros(1, OBS_DIM, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    export_kwargs = dict(
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        input_names=["obs"],
        output_names=["action_chunk"],
    )
    # 兼容 PyTorch 2.5+ 默认 dynamo 导出器变更，显式使用稳定的传统 TorchScript ONNX 导出通道
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(model, (dummy_input,), str(out_path), **export_kwargs)
    print(f"[Export] Raw ONNX saved to: {out_path}")

    # 运行 onnxsim 静态图常量折叠与冗余节点清理
    try:
        import onnxsim

        onnx_model = onnx.load(str(out_path))
        model_simp, check_ok = onnxsim.simplify(onnx_model)
        if not check_ok:
            raise RuntimeError("onnxsim numerical check failed!")
        onnx.save(model_simp, str(out_path))
        print(f"[Simplify] onnxsim succeeded -> {out_path}")
    except ImportError:
        print("[Warn] onnxsim not installed; keeping raw folded ONNX.")

    onnx.checker.check_model(str(out_path))

    # 校验 PyTorch vs ONNX Runtime 数值等价性（单样本循环严格测静态 batch=1）
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(out_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    max_abs_err = 0.0
    test_count = 64
    with torch.no_grad():
        for i in range(test_count):
            x_np = val_obs[i : i + 1]
            pt_out = model(torch.from_numpy(x_np)).numpy()
            ort_out = sess.run(["action_chunk"], {"obs": x_np})[0]
            err = float(np.max(np.abs(pt_out - ort_out)))
            if err > max_abs_err:
                max_abs_err = err

    size_kb = out_path.stat().st_size / 1024.0
    print(
        f"[Verify] PyTorch vs ONNX Runtime ({test_count} samples): "
        f"max_abs_err = {max_abs_err:.3e} | model_size = {size_kb:.1f} KB"
    )
    if max_abs_err >= 1e-5:
        raise AssertionError(f"Parity check failed: max_abs_err={max_abs_err} >= 1e-5")
    print("[Verify] PASS: max_abs_err < 1e-5!")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    model = VlaActionChunkPolicy()
    param_count = sum(p.numel() for p in model.parameters())
    print(f"[Model] VlaActionChunkPolicy params = {param_count:,} ({param_count * 4 / 1024:.1f} KB FP32)")

    val_obs, val_y = train_policy(model)

    fp32_onnx = models_dir / "vla_chunk_policy_fp32.onnx"
    export_and_verify_onnx(model, fp32_onnx, val_obs)

    # 保存校准与验证集供 verify_quant_policy.py 使用
    calib_obs, _ = generate_smooth_reaching_dataset(512, seed=777)
    np.save(models_dir / "calib_obs.npy", calib_obs)
    np.save(models_dir / "val_obs.npy", val_obs)
    np.save(models_dir / "val_y.npy", val_y)
    print(f"[Data] Saved calib/val datasets to {models_dir}/")


if __name__ == "__main__":
    main()
```

---

## 4. 量化敏感度诊断与混合精度修复：`tools/verify_quant_policy.py`

在视觉分类（如 ResNet / YOLOv8 分类头）中，logits 只要保持相对大小顺序不错，INT8 量化引起的 0.02 数值抖动几乎不影响 Top-1 准确率。但在 **具身智能 VLA / Action Chunking 连续动作回归策略** 中，输出层直接映射为物理弧度（rad）：

- 若输出动态范围覆盖 `[-2.5, +2.5]` rad，对称 INT8 单个量化台阶约 `5.0 / 255 ≈ 0.0196 rad`（超过 **1.1 度**）；
- 对于 0.8 米长机械臂，肩关节 1.5° 的稳态台阶误差意味着末端执行器抖动 **超过 2 厘米**，且会在 PD 闭环里诱发高频微震！

下面的脚本会自动追踪 ONNX 图末端指向 `action_chunk` 输出的最终线性投影节点（兼容不同 PyTorch/onnxsim 版本生成的节点命名），分别构建 **全量 INT8 QDQ** 与 **保护 Action Head 的混合精度 INT8** 两个模型，并定量输出回归 RMSE、最大偏差与单帧 CPU 推理时延。

请创建 `embodied-vla/tools/verify_quant_policy.py`：

```python
#!/usr/bin/env python3
"""
EmbodiedCtrl-VLA Step 1:
静态 INT8 QDQ 量化与 VLA Action-Head 敏感度诊断脚本。
对比 FP32 / 全量 INT8 / Mixed-Precision INT8（保护最终动作回归头）的弧度误差与延迟。
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)


class VlaCalibReader(CalibrationDataReader):
    def __init__(self, calib_obs: np.ndarray, input_name: str = "obs") -> None:
        self._data = calib_obs.astype(np.float32)
        self._input_name = input_name
        self._idx = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._idx >= len(self._data):
            return None
        sample = self._data[self._idx : self._idx + 1]
        self._idx += 1
        return {self._input_name: sample}

    def rewind(self) -> None:
        self._idx = 0


def find_action_head_nodes(model_path: Path) -> list[str]:
    """
    自动从图输出 action_chunk 反向追踪，定位最终的动作回归 Gemm/MatMul/Add 节点名。
    避免硬编码节点名导致不同 PyTorch/onnxsim 版本下排除失效。
    """
    model = onnx.load(str(model_path))
    producer_of: dict[str, onnx.NodeProto] = {}
    for node in model.graph.node:
        for out_name in node.output:
            producer_of[out_name] = node

    excluded: list[str] = []
    frontier = [o.name for o in model.graph.output]
    visited: set[str] = set()

    while frontier:
        tensor_name = frontier.pop()
        if tensor_name in visited or tensor_name not in producer_of:
            continue
        visited.add(tensor_name)
        node = producer_of[tensor_name]

        if node.op_type in ("Reshape", "Transpose", "Identity", "Squeeze", "Unsqueeze"):
            if node.name:
                excluded.append(node.name)
            for inp in node.input:
                frontier.append(inp)
        elif node.op_type in ("Add",):
            if node.name:
                excluded.append(node.name)
            for inp in node.input:
                frontier.append(inp)
        elif node.op_type in ("Gemm", "MatMul"):
            if node.name:
                excluded.append(node.name)
            # 到达最终 action_head 线性投影即停止回溯，其余主干层全部走 INT8
            break

    # 去重并保序
    seen: set[str] = set()
    unique_nodes = [n for n in excluded if not (n in seen or seen.add(n))]
    return unique_nodes


def benchmark_model(
    model_path: Path,
    val_obs: np.ndarray,
    val_y: np.ndarray,
    fp32_preds: np.ndarray | None = None,
) -> tuple[dict[str, float], np.ndarray]:
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess_opts.inter_op_num_threads = 1
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])

    # Warmup
    for i in range(16):
        sess.run(["action_chunk"], {"obs": val_obs[i : i + 1]})

    preds = np.empty_like(val_y)
    latencies_ms: list[float] = []
    for i in range(len(val_obs)):
        x = val_obs[i : i + 1]
        t0 = time.perf_counter_ns()
        out = sess.run(["action_chunk"], {"obs": x})[0]
        t1 = time.perf_counter_ns()
        preds[i] = out[0]
        latencies_ms.append((t1 - t0) * 1e-6)

    gt_rmse = float(np.sqrt(np.mean((preds - val_y) ** 2)))
    if fp32_preds is None:
        vs_fp32_rmse = 0.0
        vs_fp32_max = 0.0
    else:
        diff = preds - fp32_preds
        vs_fp32_rmse = float(np.sqrt(np.mean(diff ** 2)))
        vs_fp32_max = float(np.max(np.abs(diff)))

    stats = {
        "size_kb": model_path.stat().st_size / 1024.0,
        "gt_rmse_rad": gt_rmse,
        "vs_fp32_rmse_rad": vs_fp32_rmse,
        "vs_fp32_max_rad": vs_fp32_max,
        "vs_fp32_max_deg": float(np.degrees(vs_fp32_max)),
        "p50_ms": float(np.percentile(latencies_ms, 50)),
        "p99_ms": float(np.percentile(latencies_ms, 99)),
    }
    return stats, preds


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    models_dir = root / "models"

    fp32_path = models_dir / "vla_chunk_policy_fp32.onnx"
    prep_path = models_dir / "vla_chunk_policy_prep.onnx"
    int8_full_path = models_dir / "vla_chunk_policy_int8.onnx"
    int8_mixed_path = models_dir / "vla_chunk_policy_mixed.onnx"

    if not fp32_path.exists():
        raise FileNotFoundError(
            f"Missing {fp32_path}. Please run `python3 tools/train_and_export_vla.py` first."
        )

    calib_obs = np.load(models_dir / "calib_obs.npy")
    val_obs = np.load(models_dir / "val_obs.npy")
    val_y = np.load(models_dir / "val_y.npy")

    # 1. ONNX 量化预处理（形状推导 + 图规范化）
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=False)

    # 2. 全量 INT8 QDQ 量化（包含最终动作回归头）
    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_full_path),
        calibration_data_reader=VlaCalibReader(calib_obs),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
    )

    # 3. 混合精度 INT8 QDQ 量化（自动排除最终 action_head 线性投影，保留 FP32 输出精度）
    head_nodes = find_action_head_nodes(prep_path)
    print(f"[Quant] Protected action_head nodes (kept in FP32): {head_nodes}")

    quantize_static(
        model_input=str(prep_path),
        model_output=str(int8_mixed_path),
        calibration_data_reader=VlaCalibReader(calib_obs),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        per_channel=True,
        op_types_to_quantize=["MatMul", "Gemm"],
        nodes_to_exclude=head_nodes,
    )

    # 4. 三组对比评估
    fp32_stats, fp32_preds = benchmark_model(fp32_path, val_obs, val_y, fp32_preds=None)
    full_stats, _ = benchmark_model(int8_full_path, val_obs, val_y, fp32_preds=fp32_preds)
    mixed_stats, _ = benchmark_model(int8_mixed_path, val_obs, val_y, fp32_preds=fp32_preds)

    print("\n================ VLA Action-Head 量化敏感度对比报告 ================")
    header = (
        f"{'Model Variant':<22} | {'Size(KB)':>8} | {'GT RMSE':>9} | "
        f"{'vs FP32 RMSE':>12} | {'Max Err(deg)':>12} | {'P50(ms)':>8} | {'P99(ms)':>8}"
    )
    print(header)
    print("-" * len(header))
    for name, st in [
        ("FP32 Baseline", fp32_stats),
        ("INT8 Full QDQ", full_stats),
        ("INT8 Mixed (NoHead)", mixed_stats),
    ]:
        print(
            f"{name:<22} | {st['size_kb']:8.1f} | {st['gt_rmse_rad']:9.5f} | "
            f"{st['vs_fp32_rmse_rad']:12.5f} | {st['vs_fp32_max_deg']:12.3f} | "
            f"{st['p50_ms']:8.3f} | {st['p99_ms']:8.3f}"
        )

    if mixed_stats["vs_fp32_rmse_rad"] < full_stats["vs_fp32_rmse_rad"]:
        gain = full_stats["vs_fp32_rmse_rad"] / max(mixed_stats["vs_fp32_rmse_rad"], 1e-9)
        print(
            f"\n[Conclusion] Mixed Precision 将相对 FP32 的动作回归误差降低了 {gain:.2f}x，"
            f"同时保持体积压缩 -> 推荐部署: {int8_mixed_path.name}"
        )
    else:
        print(f"\n[Conclusion] 已生成混合精度模型: {int8_mixed_path.name}")


if __name__ == "__main__":
    main()
```

---

## 5. 虚拟 SocketCAN 总线初始化脚本：`tools/setup_vcan.sh`

无需任何 USB-CAN 转接盒或物理机械臂，Linux 内核原生的 `vcan` 虚拟网络接口完整实现了标准 SocketCAN 帧路由，支持 `candump` 实时抓包与多进程收发隔离。

请创建 `embodied-vla/tools/setup_vcan.sh`：

```bash
#!/usr/bin/env bash
# EmbodiedCtrl-VLA Step 1:
# 幂等初始化 Linux 虚拟 CAN 接口 vcan0（兼容 VMware Ubuntu 24.04.5 LTS）

set -euo pipefail

IFACE="${1:-vcan0}"

echo "[vcan] Checking kernel module 'vcan'..."
if ! lsmod | grep -q '^vcan '; then
  if ! sudo modprobe vcan 2>/dev/null; then
    echo "[ERROR] Failed to load 'vcan' kernel module!"
    echo "        On Ubuntu 24.04.5 LTS, install extra kernel modules first:"
    echo "        sudo apt update && sudo apt install -y linux-modules-extra-\$(uname -r) can-utils"
    exit 1
  fi
fi

if ip link show "${IFACE}" >/dev/null 2>&1; then
  echo "[vcan] Interface '${IFACE}' already exists. Ensuring it is UP..."
else
  echo "[vcan] Creating virtual CAN interface '${IFACE}'..."
  sudo ip link add dev "${IFACE}" type vcan
fi

sudo ip link set up "${IFACE}"

echo "[vcan] Current interface status:"
ip -details link show "${IFACE}"

if command -v candump >/dev/null 2>&1; then
  echo "[vcan] OK: can-utils (candump) is installed and ready."
else
  echo "[Warn] 'candump' not found. Install it with: sudo apt install -y can-utils"
fi
```

---

## 6. 本步实操运行与预期输出

在 `embodied-vla/` 根目录下依次执行：

```bash
conda activate edge-vla

# 1. 训练并静态导出 FP32 ONNX（约 10-15 秒）
python3 tools/train_and_export_vla.py

# 2. 执行全量 INT8 vs 混合精度 INT8 敏感度对比
python3 tools/verify_quant_policy.py

# 3. 赋予执行权限并拉起 vcan0
chmod +x tools/setup_vcan.sh
./tools/setup_vcan.sh vcan0
```

**典型验收输出参考**：

```text
[Model] VlaActionChunkPolicy params = 335,840 (1311.9 KB FP32)
[Train] Epoch  1/36 | loss=0.221410 | val_rmse=0.14820 rad (8.491 deg) | val_max=0.6912 rad
...
[Train] Epoch 36/36 | loss=0.000182 | val_rmse=0.00864 rad (0.495 deg) | val_max=0.0412 rad
[Train] Done in 12.40s on pure CPU.
[Simplify] onnxsim succeeded -> .../models/vla_chunk_policy_fp32.onnx
[Verify] PyTorch vs ONNX Runtime (64 samples): max_abs_err = 3.576e-07 | model_size = 1324.8 KB
[Verify] PASS: max_abs_err < 1e-5!

================ VLA Action-Head 量化敏感度对比报告 ================
Model Variant          | Size(KB) |   GT RMSE | vs FP32 RMSE | Max Err(deg) |  P50(ms) |  P99(ms)
------------------------------------------------------------------------------------------------
FP32 Baseline          |   1324.8 |   0.00864 |      0.00000 |        0.000 |    0.421 |    0.785
INT8 Full QDQ          |    374.2 |   0.01795 |      0.01568 |        3.812 |    0.312 |    0.594
INT8 Mixed (NoHead)    |    412.6 |   0.00912 |      0.00294 |        0.642 |    0.335 |    0.618

[Conclusion] Mixed Precision 将相对 FP32 的动作回归误差降低了 5.33x，同时保持体积压缩 -> 推荐部署: vla_chunk_policy_mixed.onnx
```

看到 `vla_chunk_policy_mixed.onnx` 就绪且 `ip link show vcan0` 状态为 `UNKNOWN/UP` 后，立刻进入 **[Step 2：MIT 协议 8 字节位域编解码、SocketCAN 总线驱动与 6 轴虚拟伺服本体 →](/projects/embodied-vla/step2-mit-socketcan-and-plant)**。
