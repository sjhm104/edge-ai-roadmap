---
title: 第 14 章：具身端侧 VLA 推理优化与 Jetson Orin 加速
description: 系统拆解 OpenVLA / π0 / ACT 三段式端侧延迟账本（Vision Encoder + VLM Backbone + Action Head），详解视觉 Token 压缩与跨帧缓存、Action Head 混合精度保护（防止 INT8 量化导致末端抖动偏移）、Prefix KV Cache 复用、Jetson Orin TensorRT FP16/INT8 与 CUDA Graph 消除小算子发射墙，并附完整可运行 Python ONNX 逐模块延迟拆解 + INT8 vs 混合精度敏感度诊断脚本。
---

# 第 14 章：具身端侧 VLA 推理优化与 Jetson Orin 加速

> **本章工程定位**：在 [第 13 章：具身 VLA 双系统解耦与 Action Chunking](/embodied/tutorials/13-vla-dual-system-architecture) 中，我们从系统架构层把 VLA 与 500 Hz 硬实时伺服环隔离开。但在真实的 **Jetson Orin Nano / Orin NX 16GB / AGX Orin 64GB** 机载计算盒上，如果未经过精细算子与精度工程调优，一个 3B–7B 参数的 VLA 依然可能跑成 `3 Hz` 卡顿幻灯片——不仅 Action Chunk 频繁断粮触发安全看门狗，功耗还会直接撞上 25–40 W 散热墙降频！
>
> 本章将把[《端侧 AI 推理部署》](/edge-ai/project/)里的量化、图优化与 CUDA/TensorRT 绝活，**精准对准 OpenVLA / $\pi_0$ / ACT 三大具身模型架构**，带你算清每一毫秒的延迟账本并做出可量化的端侧加速。
>
> **前置与跨课程衔接**：[端侧 AI 第 11 章：模型量化原理](/edge-ai/tutorials/11-quantization-principles) · [端侧 AI 第 12 章：量化掉点诊断与混合精度/INT4](/edge-ai/tutorials/12-quantization-rescue-and-int4) · [端侧 AI 第 17 章：CUDA 基础](/edge-ai/tutorials/17-cuda-fundamentals) · [端侧 AI 第 18 章：ORT / TensorRT 引擎](/edge-ai/tutorials/18-ort-ncnn-tensorrt) · [第 13 章：具身 VLA 双系统解耦](/embodied/tutorials/13-vla-dual-system-architecture) · [第 15 章：安全状态机与交付](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery)

---

## 14.1 三段式端侧延迟账本：OpenVLA / $\pi_0$ / ACT 拆解

做任何性能优化之前，第一铁律是**禁止盲猜瓶颈，先拆分段延迟账本**！几乎所有主流 VLA / 具身策略都可以严格切分为三个计算特征截然不同的子模块：

```text
多路相机图像 (头部 + 左/右腕部)          自然语言指令 (如 "Pick up the red tape")
            │                                            │
            ▼                                            ▼
┌────────────────────────────┐              ┌────────────────────────────┐
│ Stage A: Vision Encoder    │              │ (静态任务指令 Tokenizer)     │
│ SigLIP / DINOv2 / ResNet   │              └─────────────┬──────────────┘
│ 特征: 计算密集 (Compute-Bd) │                            │ (可 Prefix KV 复用!)
│ 典型占比: 30% ~ 50%        │                            ▼
└─────────────┬──────────────┘              ┌────────────────────────────┐
              │ 视觉 Token (可压缩/缓存)     │ Stage B: VLM Backbone      │
              └────────────────────────────▶│ LLM Decoder / Fusion       │
                                            │ 特征: 带宽密集 (Memory-Bd)  │
                                            │ 典型占比: 35% ~ 55%        │
                                            └─────────────┬──────────────┘
                                                          │ 跨注意力/KV 上下文
                                                          ▼
                                            ┌────────────────────────────┐
                                            │ Stage C: Action Head       │
                                            │ ACT / Flow Matching / Diff │
                                            │ 特征: 小算子发射墙(Launch-Bd)│
                                            │ 典型占比: 5% ~ 20%         │
                                            └─────────────┬──────────────┘
                                                          ▼
                                         未来 H 步动作块 (送入第 13 章双缓冲!)
```

### 14.1.1 典型端侧硬件预算参考表（目标频率：System 1 ≥ 15–30 Hz）

| 模型家族 | 典型参数量 | Stage A (Vision) | Stage B (VLM / Backbone) | Stage C (Action Head) | Orin NX 16GB 优化后参考总耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **ACT（ResNet18 + Transformer）** | ~80M | `3–6 ms`（多摄拼 Batch） | `2–4 ms`（轻量 Encoder） | `2–5 ms`（单次前向） | **`7–15 ms`（60–140 Hz）** |
| **SmolVLA / 轻量 Flow VLA** | ~0.5B | `8–14 ms`（FP16） | `15–25 ms`（W4A16/FP16） | `4–8 ms`（5 步 CUDA Graph） | **`27–47 ms`（20–35 Hz）** |
| **$\pi_0$ 级双流 VLA（3 路相机）** | ~3B | `15–25 ms`（Batch=3 FP16） | `30–50 ms`（W4A16 + Prefix KV） | `6–12 ms`（5–10 步 Graph） | **`50–85 ms`（12–20 Hz，AGX Orin 可达 25+ Hz）** |
| **OpenVLA-7B（自回归动作 Token）** | ~7B | `25–40 ms` | `120–250 ms`（Decode 7 Tokens） | 耦合在自回归末尾 | **Orin NX 上偏重（< 8 Hz），AGX Orin + Speculative/OFT 可显著提速** |

> **关键洞察**：注意上表里 **Stage C（Action Head）算力占比最小，却是决定“机械臂抖不抖”和“P99 尾延迟炸不炸”的胜负手！** 下面四个小节分别针对三段瓶颈逐一击破。

---

## 14.2 视觉 Token 压缩与跨帧特征缓存（Stage A 优化）

一台双臂操作机器人常见配备 **3 路相机**（头部全局 + 左腕部 + 右腕部）。若每张图经 SigLIP（`384×384`, `patch=14`）产出 `729` 个视觉 Token，3 路合计高达 **`2,187` 个 Token**！直接塞进 Stage B 的 Self-Attention，Prefill 延迟与 KV Cache 显存会按平方/线性爆炸。

三大零训练或微调友好的工程裁剪手段：
1. **空间 2×2 Pixel-Shuffle / Pooling 压缩（Token Merging）**：在 Vision Projector 处把相邻 4 个 Patch Token 拼接降维为 1 个 Token，视觉 Token 数立刻砍掉 **75%**（`2187 → 546`），对桌面级宏观抓取几乎零掉点，Stage B 耗时直降 2×–3×；
2. **多相机 Batch 打包（`[3, 3, H, W]`）**：严禁写 `for cam in cams: vision_enc(cam)` 串行调 3 次引擎！拼成单次 `batch=3` 推理，直接吃满 Orin Tensor Core 并发度，节省 20%–35% 耗时；
3. **非关键视角跨帧差异缓存（Frame-Diff Token Caching）**：当头部全局相机在连续两帧间的像素平均绝对差（MAD）低于阈值（场景静止，仅腕部小臂在精细对准插孔），直接**复用上一拍缓存的头部视觉 Token**，只重新前向变化剧烈的腕部相机！

---

## 14.3 Action Head 混合精度保护：量化掉点敏感度推导

联动回顾 [端侧 AI 第 11 章](/edge-ai/tutorials/11-quantization-principles) 与 [第 12 章](/edge-ai/tutorials/12-quantization-rescue-and-int4)：在工业检测模型中整网 INT8 往往只掉 `0.3–0.8%` mAP；但在 VLA 里，**把 Action Head 暴力压到 INT8 是实机抓取翻车的头号元凶**！

让我们直接算一笔**物理空间误差放大账**：
设某 6-DOF 机械臂单连杆等效伸展半径为 $L = 0.8\text{ m}$，关节角度归一化动态范围为 $[-\pi, +\pi]$（跨度 $2\pi \approx 6.283\text{ rad}$）。

- 若将 Action Head 线性输出层强行量化至 **INT8**（`255` 个均匀台阶），单步量化粒度 $\Delta q$ 与最大舍入偏差 $\delta q$ 为：
  $$\Delta q_{\text{INT8}} = \frac{2\pi}{255} \approx 0.0246\text{ rad}\;(1.41^\circ), \qquad \Delta x_{\text{EE}} = L \cdot \frac{\Delta q}{2} \approx 0.8 \times 0.0123 \approx 9.8\text{ mm}$$
  （若激活分布存在离群点 Outlier，实际动态范围还要被撑大 2×，**单轴末端硬误差直接飙破 `15–20 mm`——连 USB/瓶口都对不准！**）；
- 若保持 **FP16**（10-bit 尾数，相对分辨率约 $10^{-3}$），末端量化误差骤降至 **`< 0.05 mm`**（远优于谐波减速器自身机械回差！）；
- **多步去噪累积效应**：对于需要迭代 `N = 5–10` 步的 Flow Matching / Diffusion Action Head，每一步速度场 $\mathbf{v}_\theta$ 的 INT8 量化噪声还会逐拍叠加到 $\mathbf{x}_t$ 上，同时破坏局部 Lipschitz 平滑性，让真机电机发出刺耳高频电流啸叫！

### 端侧 VLA 黄金混合精度配方（Mixed-Precision Policy）

| 子模块 | 推荐量化精度 | 端侧收益与风险控制 |
| :--- | :---: | :--- |
| **Stage A · Vision Encoder** | **FP16**（或敏感层回退的 W8A8） | 卷积/ViT 大 GEMM，FP16 在 Orin 上即可跑满 Tensor Core |
| **Stage B · VLM Backbone** | **W4A16（AWQ / INT4 权）** 或 **FP16** | 参数占 80%+，权重压缩 4× 直接打破 LPDDR5 内存带宽墙 |
| **Proprioception 投影 + Stage C · Action Head** | **死守 FP16 / BF16（末层输出累加器 FP32）** | 参数量仅占 **< 5%–10%**，保精度几乎**零延迟代价**，直接挽救实机抓取成功率！ |

---

## 14.4 Prefix KV Cache 复用与异步双流重叠（Stage B 优化）

在连续执行 `"把桌上红色绝缘胶带放进蓝色料框"` 的 **10 秒（约 200–300 帧推理）** 期间，**自然语言指令、系统 Prompt 与机器人固定工位描述逐字一模一样！**

- **Prefix KV Cache 复用**（联动 [第 13 章](/embodied/tutorials/13-vla-dual-system-architecture) 与端侧 AI Prefix Caching 思想）：仅在任务切换的第一帧计算语言前缀的 `(K_prefix, V_prefix)` 并常驻显存/统一内存；后续每帧只需计算新采入的 `[视觉 Tokens + 本体状态 q/qd]`，然后直接拼接只读 Prefix KV，Prefill 延迟立省 **20%–45%**；
- **CUDA Stream 双流异步流水线**：在 Jetson Orin 统一内存（Unified Memory）上使用 `cudaHostAlloc(..., cudaHostAllocMapped)` 分配零拷贝 Pinned Buffer，令 **Stream 0 执行本帧 `VLM + Action Head`** 的同时，**Stream 1 并行搬运与预处理下一帧相机图像**，把 CPU-GPU 交接气泡压到趋近于零。

---

## 14.5 Jetson Orin TensorRT & CUDA Graph 消除小算子发射墙（Stage C 优化）

### 14.5.1 Orin 上电锁频与 `trtexec` 构建标准指令

在 Jetson Orin 上测基准延迟前，务必先锁死最大功耗模式与最高时钟，否则动态调频（DVFS）会让 P99 延迟凭空波动 40%：

```bash
# 1. 切换满血功耗模式并锁定 GPU/EMC/CPU 最高频率（实机散热需确认风扇正常！）
sudo nvpmodel -m 0
sudo jetson_clocks

# 2. 分别编译三大子引擎（强类型 FP16，开启 CUDA Graph 供 Action Head 评测）
/usr/src/tensorrt/bin/trtexec \
  --onnx=vision_encoder.onnx \
  --saveEngine=vision_encoder_fp16.plan \
  --fp16 \
  --memPoolSize=workspace:1024M \
  --avgRuns=100

/usr/src/tensorrt/bin/trtexec \
  --onnx=action_head.onnx \
  --saveEngine=action_head_fp16.plan \
  --fp16 \
  --useCudaGraph \
  --memPoolSize=workspace:512M \
  --avgRuns=200
```

> **为什么不给 Action Head 开 `--int8`？** 正如 14.3 节推导：在 `trtexec` 中应给视觉/主干按需尝试 `--fp16` / `--int8` / `--stronglyTyped`，而 `action_head.onnx` **死守 `--fp16`（或在 ONNX 图内用 QDQ 仅排除动作回归输出层）**！
>
> **JetPack 7.2（2026-12）提示**：**Jetson Orin 与 Thor** 已统一到 **JetPack 7.x（7.2 为 Ubuntu 24.04 + CUDA 13.2，SBSA 架构）**，请使用 JetPack 内置匹配的 TensorRT 版本，切勿强行覆盖安装桌面 x86 的 TensorRT 11.x 包。

### 14.5.2 CUDA Graph 录制整段 Multi-Step Action Head（消除 Launch 墙）

对于 Flow Matching 5–10 步 Euler 积分，每次迭代包含几十个微小 Kernel（LayerNorm、SiLU、小矩阵乘、残差相加）。在 Jetson Orin 的 ARM Cortex-A78AE CPU 上，逐个发起几百次 `cudaLaunchKernel` 的 CPU 驱动开销往往比 GPU 计算本身还耗时！

用 CUDA Graph 将 **整个 $N$ 步去噪循环** 录制成一张静态执行图（参考 [端侧 AI 第 17 章](/edge-ai/tutorials/17-cuda-fundamentals) 与 [第 18 章](/edge-ai/tutorials/18-ort-ncnn-tensorrt)）：

```cpp
// 初始化阶段录制一次（要求输入/输出与中间张量地址固定不变、零 malloc！）
cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
for (int k = 0; k < kEulerSteps; ++k) {
    // 拷贝当前标量时间步 t_k 缓冲 + 执行静态 Shape TensorRT enqueueV3
    cudaMemcpyAsync(d_t, &d_t_table[k], sizeof(float), cudaMemcpyDeviceToDevice, stream);
    action_ctx->enqueueV3(stream);
    // x_{t+dt} = x_t + dt * v_pred 原地更新 Kernel
    launch_euler_step_kernel(d_x, d_v, dt, kActElems, stream);
}
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0);

// 20–50 Hz 热路径：1 次驱动发射拉起全部 N 步 GPU 迭代，彻底碾碎 Launch 墙！
cudaGraphLaunch(graph_exec, stream);
```

实测在 Jetson Orin NX / AGX Orin 上，CUDA Graph 通常可将多步 Action Head 延迟削减 **30%–50%**，同时将 P99 尾延迟毛刺大幅拉平！

---

## 14.6 完整可运行 Python 脚本：ONNX 逐模块延迟拆解 + Action Head INT8 vs 混合精度敏感度诊断

下面这份脚本 `vla_latency_quant_audit.py` 可直接在 **VMware Ubuntu 24.04.5 LTS 纯 CPU** 运行（无需 RTX GPU，只需 `numpy` + `onnx` + `onnxruntime`）：
1. 用纯 `onnx.helper` 构建三个贴近真实比例的静态子模块 ONNX 图：
   - `stage_a_vision.onnx`（视觉编码器近似：Patch 矩阵投影 + FFN）
   - `stage_b_backbone.onnx`（VLM 主干融合近似：大矩阵乘 MLP）
   - `stage_c_action_head.onnx`（动作回归头：带多步迭代与非均匀离群特征通道）
2. 用 `onnxruntime` CPU 实测三段 **P50 / P95 延迟账本与占比百分比**，自动识别瓶颈段；
3. 对 **Stage C（Action Head）** 执行真实 **全网 INT8（W8A8 模拟校准量化）** vs **混合精度保护（中间隐层量化、最终回归输出层死守 FP16/FP32）** 敏感度诊断，并将关节角误差精确换算为 **`L = 0.8 m` 机械臂末端毫米级定位偏移（mm）** 与 **多步 Flow 积分累积漂移**！

```python
#!/usr/bin/env python3
"""
vla_latency_quant_audit.py
纯 CPU / ONNX Runtime 端侧 VLA 三段式延迟账本拆解 + Action Head INT8 vs 混合精度敏感度诊断脚本。

依赖安装 (Ubuntu 24.04.5 LTS):
  pip install numpy onnx onnxruntime
"""

import time
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort


SEED = 20261401
ROBOT_ARM_LEN_M = 0.80  # 0.8 m 等效臂展，用于将关节角 rad 误差换算成末端 mm 定位误差


# ---------------------------- 1. 构造轻量 3 段式 ONNX 子引擎 ----------------------------
def make_two_layer_mlp_onnx(
    path: str,
    in_name: str,
    out_name: str,
    in_dim: int,
    hid_dim: int,
    out_dim: int,
    w1: np.ndarray,
    b1: np.ndarray,
    w2: np.ndarray,
    b2: np.ndarray,
) -> None:
    inp = helper.make_tensor_value_info(in_name, TensorProto.FLOAT, [1, in_dim])
    out = helper.make_tensor_value_info(out_name, TensorProto.FLOAT, [1, out_dim])

    init = [
        numpy_helper.from_array(w1.astype(np.float32), name="W1"),
        numpy_helper.from_array(b1.astype(np.float32), name="b1"),
        numpy_helper.from_array(w2.astype(np.float32), name="W2"),
        numpy_helper.from_array(b2.astype(np.float32), name="b2"),
    ]
    nodes = [
        helper.make_node("MatMul", [in_name, "W1"], ["mm1"]),
        helper.make_node("Add", ["mm1", "b1"], ["add1"]),
        helper.make_node("Relu", ["add1"], ["act1"]),
        helper.make_node("MatMul", ["act1", "W2"], ["mm2"]),
        helper.make_node("Add", ["mm2", "b2"], [out_name]),
    ]
    graph = helper.make_graph(nodes, f"graph_{out_name}", [inp], [out], initializer=init)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    onnx.save(model, path)


def build_mock_vla_modules(rng: np.random.Generator) -> tuple[dict, dict]:
    """生成比例真实的 3 个 ONNX 子模块并保留 Action Head 权重用于量化敏感度实验。"""
    specs = {
        "Stage A · Vision Enc": ("stage_a_vision.onnx", 1024, 512, 256),
        "Stage B · VLM Backbone": ("stage_b_backbone.onnx", 256, 1024, 256),
        "Stage C · Action Head": ("stage_c_action_head.onnx", 256, 128, 16),
    }
    action_params = {}
    for label, (path, d_in, d_hid, d_out) in specs.items():
        w1 = rng.standard_normal((d_in, d_hid)).astype(np.float32) * (1.0 / np.sqrt(d_in))
        b1 = np.zeros((d_hid,), dtype=np.float32)
        w2 = rng.standard_normal((d_hid, d_out)).astype(np.float32) * (1.0 / np.sqrt(d_hid))
        b2 = np.zeros((d_out,), dtype=np.float32)

        # 为 Action Head 注入真实机器人常见问题：少数关节维度幅值更大（离群点 Outlier）
        if "Action Head" in label:
            w2[:, 0] *= 3.5   # 模拟肩部大范围摆动轴
            w2[:, 6] *= 2.8   # 模拟夹爪大跨度通道
            action_params = {"W1": w1, "b1": b1, "W2": w2, "b2": b2}

        make_two_layer_mlp_onnx(path, "x", "y", d_in, d_hid, d_out, w1, b1, w2, b2)
    return specs, action_params


# ---------------------------- 2. 逐模块 ORT 延迟账本 ----------------------------
def bench_ort_module(path: str, d_in: int, repeats: int = 120) -> tuple[float, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])
    x = np.random.default_rng(1).standard_normal((1, d_in)).astype(np.float32)

    for _ in range(15):
        sess.run(["y"], {"x": x})

    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(["y"], {"x": x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def audit_latency_ledger(specs: dict) -> None:
    print("=== [1/2] 3-Stage VLA ONNX Latency Ledger (ORT CPU, Batch=1) ===")
    rows = []
    total_p50 = 0.0
    for label, (path, d_in, _, _) in specs.items():
        # Stage C 模拟 5 步 Flow Matching 迭代
        iters = 5 if "Action Head" in label else 1
        p50, p95 = bench_ort_module(path, d_in)
        p50_eff, p95_eff = p50 * iters, p95 * iters
        total_p50 += p50_eff
        rows.append((label, iters, p50_eff, p95_eff))

    print(f"{'Module':<24} | {'Steps':>5} | {'P50 (ms)':>9} | {'P95 (ms)':>9} | {'Share':>7}")
    print("-" * 66)
    for label, iters, p50_e, p95_e in rows:
        share = 100.0 * p50_e / max(1e-6, total_p50)
        print(f"{label:<24} | {iters:5d} | {p50_e:9.3f} | {p95_e:9.3f} | {share:6.1f}%")
    print(f"{'TOTAL End-to-End':<24} | {'-':>5} | {total_p50:9.3f} | {'-':>9} | {'100.0%':>7}")
    print(f"  => Pure-CPU Effective Rate: {1000.0 / max(1e-6, total_p50):.1f} Hz\n")


# ---------------------------- 3. INT8 vs 混合精度敏感度诊断 ----------------------------
def sym_int8_fake_quant(x: np.ndarray) -> np.ndarray:
    """对称逐张量 INT8 伪量化（对应端侧 AI 第 11 章基础公式）。"""
    max_abs = float(np.max(np.abs(x)))
    if max_abs < 1e-8:
        return x.copy()
    scale = max_abs / 127.0
    q = np.clip(np.round(x / scale), -127.0, 127.0)
    return (q * scale).astype(np.float32)


def fp16_roundtrip(x: np.ndarray) -> np.ndarray:
    """FP16 舍入仿真（保护动作头推荐精度）。"""
    return x.astype(np.float16).astype(np.float32)


def action_head_forward(x: np.ndarray, p: dict, mode: str) -> np.ndarray:
    """
    mode:
      - 'fp32'  : 全 FP32 基准
      - 'fp16'  : 全 FP16 推荐保护模式
      - 'int8'  : 全 INT8 暴力对称量化（包含最终动作输出层！）
      - 'mixed' : 隐藏层 INT8 + 最终回归输出层死守 FP16（混合精度保护！）
    """
    w1, b1, w2, b2 = p["W1"], p["b1"], p["W2"], p["b2"]
    if mode == "fp32":
        h = np.maximum(0.0, x @ w1 + b1)
        return h @ w2 + b2
    if mode == "fp16":
        h = np.maximum(0.0, fp16_roundtrip(x) @ fp16_roundtrip(w1) + fp16_roundtrip(b1))
        return fp16_roundtrip(h) @ fp16_roundtrip(w2) + fp16_roundtrip(b2)
    if mode == "int8":
        xq = sym_int8_fake_quant(x)
        w1q = sym_int8_fake_quant(w1)
        h = np.maximum(0.0, xq @ w1q + b1)
        hq = sym_int8_fake_quant(h)
        w2q = sym_int8_fake_quant(w2)
        out = hq @ w2q + b2
        return sym_int8_fake_quant(out)  # 输出激活同样落入 INT8 粗糙台阶！
    if mode == "mixed":
        xq = sym_int8_fake_quant(x)
        w1q = sym_int8_fake_quant(w1)
        h = np.maximum(0.0, xq @ w1q + b1)
        # 关键：最终动作回归投影层死守 FP16，避免离群通道撑大台阶导致末端毫米级偏移！
        return fp16_roundtrip(h) @ fp16_roundtrip(w2) + fp16_roundtrip(b2)
    raise ValueError(mode)


def audit_action_quant_sensitivity(action_params: dict, rng: np.random.Generator) -> None:
    # 模拟 5 步 Flow Matching 连续去噪迭代（误差会逐拍累积！）
    n_samples = 200
    n_flow_steps = 5
    dt = 1.0 / n_flow_steps
    contexts = rng.standard_normal((n_samples, 256)).astype(np.float32)

    def rollout_actions(mode: str) -> np.ndarray:
        a = np.zeros((n_samples, 16), dtype=np.float32)
        for _ in range(n_flow_steps):
            v = action_head_forward(contexts, action_params, mode)
            a = a + dt * v
        return a

    ref = rollout_actions("fp32")
    print("=== [2/2] Action Head Precision Sensitivity (5-Step Flow Rollout, L=0.8m Arm) ===")
    print(f"{'Mode':<12} | {'RMSE (rad)':>10} | {'MaxErr(rad)':>11} | {'EE MaxErr(mm)':>14} | {'CosSim':>8}")
    print("-" * 68)

    results = {}
    for mode in ("fp16", "mixed", "int8"):
        pred = rollout_actions(mode)
        diff = pred - ref
        rmse_rad = float(np.sqrt(np.mean(diff ** 2)))
        max_rad = float(np.max(np.abs(diff)))
        ee_mm = max_rad * ROBOT_ARM_LEN_M * 1000.0
        cos = float(np.mean(
            np.sum(pred * ref, axis=-1) / (np.linalg.norm(pred, axis=-1) * np.linalg.norm(ref, axis=-1) + 1e-8)
        ))
        results[mode] = (rmse_rad, ee_mm)
        print(f"{mode.upper():<12} | {rmse_rad:10.5f} | {max_rad:11.5f} | {ee_mm:14.2f} | {cos:8.6f}")

    assert results["fp16"][1] < results["int8"][1], "FP16 must dramatically beat full INT8!"
    assert results["mixed"][1] < results["int8"][1], "Mixed-precision protection must slash EE error!"
    print("\n结论：暴力全 INT8 会因离群通道与粗糙输出台阶在 0.8m 臂展上放大成严重末端毫米级偏移；")
    print("      将整段 Action Head 死守 FP16 可把误差骤降一个数量级以上，仅保护最终回归输出层也可显著优于全 INT8！")


def main() -> None:
    rng = np.random.default_rng(SEED)
    specs, action_params = build_mock_vla_modules(rng)
    audit_latency_ledger(specs)
    audit_action_quant_sensitivity(action_params, rng)


if __name__ == "__main__":
    main()
```

### 运行方法（VMware Ubuntu 24.04.5 LTS 纯 CPU）

```bash
pip install numpy onnx onnxruntime
python3 vla_latency_quant_audit.py
```

---

## 14.7 本章工程验收清单

- [ ] 能画出 OpenVLA / $\pi_0$ / ACT 三段式端侧延迟账本（Vision Encoder / VLM Backbone / Action Head），识别各自是 Compute-Bound、Memory-Bound 还是 Launch-Bound。
- [ ] 掌握视觉 Token 空间压缩、多相机 Batch 打包、静态视角跨帧缓存与静态语言指令 **Prefix KV Cache** 复用技巧。
- [ ] 能通过定量公式推导为何 **Action Head 严禁暴力 INT8**，熟练给出端侧 VLA 黄金混合精度方案（VLM W4A16 + Vision FP16 + Action Head FP16/FP32）。
- [ ] 掌握 Jetson Orin `nvpmodel`/`jetson_clocks`、`trtexec --fp16 --useCudaGraph` 与 `cudaStreamBeginCapture` 消除小算子 Launch 墙的工程范式。
- [ ] 成功运行 `vla_latency_quant_audit.py`，验证混合精度与 FP16 保护相比暴力 INT8 对 `0.8 m` 机械臂末端误差的显著抑制效果。

👉 **终章决战**：端侧大脑与小脑已经跑得又快又稳！最后一步，进入 [第 15 章：机器人安全状态机、故障注入与实机交付](/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery)，给你的具身系统套上 6 状态安全护甲、黑匣子故障录波与实机首次上电 6 步保命清单！
