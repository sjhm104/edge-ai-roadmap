---
title: Step 1 · 模型选型、GGUF 量化准备与 Hybrid/MoE 内存带宽精算器
description: 完整可运行 Python 内存与 Decode TPS 精算器 mem_estimator.py（覆盖 Core 权重、PLE/Engram 静态查表、Full/Sparse KV Cache 与 Gated DeltaNet 固定递归状态），以及 Qwen3.5 下载量化与 Qwen4/Mistral-5-Nano 混合卸载启动脚本。
---

# Step 1：模型选型、GGUF 量化准备与 Hybrid/MoE 内存带宽精算器

在动手写第一行 C++ 代码之前，老练的端侧 AI 工程师会先做一件事：**在纸面/脚本里把内存占用与 Decode 吞吐理论天花板算到小数点后两位**。这一步能帮你直接避开“买错内存档位”、“盲目选大上下文导致 OOM”或“误判 MoE 速度瓶颈”。

---

## 1. 2026 年 Hybrid / MoE 模型内存与带宽精算公式

相比纯 Dense Transformer，新一代模型（`Qwen3.5`、`Qwen4-35B-A3B`、`Mistral-5-Nano`）的总内存必须拆成 **5 个独立项** 计算：

$$M_{\text{total}} = M_{\text{core}} + M_{\text{PLE}} + M_{\text{KV}} + M_{\text{state}} + M_{\text{act}}$$

1. **核心权重 $M_{\text{core}}$**：按有效平均位宽（含 GGML 量化块 scale/min 元数据）计算：
   - `FP16`: `16.0 bpw`；`Q8_0`: `8.5 bpw`（每 32 权重 1 个 FP16 scale）；`Q4_K_M`: 约 `4.85 bpw`；`IQ4_XS`: 约 `4.25 bpw`。
2. **PLE / Engram 静态查表 $M_{\text{PLE}}$**：如 `Qwen4-35B-A3B` 携带的约 `20B` n-gram 静态查表（按独立量化档位存放，可单独驻留主机 RAM）；`Mistral-5-Nano` 为 `0`！
3. **Full / Sparse 注意力 KV Cache $M_{\text{KV}}$**：只有全注意力层与稀疏注意力层随上下文长度 `ctx_len` 线性增长：
   $$M_{\text{KV}} = N_{\text{attn}} \times 2 \times H_{\text{kv}} \times d_{\text{head}} \times L_{\text{ctx}} \times b_{\text{kv}}$$
   其中稀疏注意力（如 `QSA` / `DSA`）虽然仍需容量保存全量 KV 缓冲（或滑窗），但**每步 Decode 实际从显存读取的 KV 字节数仅受限于 Top-K 选中长度**（如 `2,048` Token），显著降低长文本带宽压力。
4. **Gated DeltaNet / DeltaProduct 递归状态 $M_{\text{state}}$（与上下文长度无关！）**：
   每个线性注意力层仅维护固定大小的 FP32 状态矩阵 $S \in \mathbb{R}^{H_v \times d_k \times d_v}$ 与短卷积状态缓冲（通常 `conv_k = 4`）：
   $$M_{\text{state}} = N_{\text{linear}} \times \left(H_v \cdot d_k \cdot d_v + (2 H_{qk} d_k + H_v d_v)(k_{\text{conv}} - 1)\right) \times 4\text{ Bytes}$$
5. **理论 Decode TPS 上限（Roofline 带宽模型）**：
   **Dense 模型用总参数，MoE 模型必须用单 Token 激活参数！**
   $$\text{TPS}_{\text{ceiling}} = \frac{\text{BW}_{\text{eff}}}{B_{\text{active\_weights}} + B_{\text{PLE\_lookup}} + B_{\text{KV\_read}} + B_{\text{state\_rw}}}$$
   其中经验带宽利用率 $\eta$ 通常在 `0.65–0.85` 之间（CPU 取 `0.65`，独显 CUDA/Metal 取 `0.78`）。

---

## 2. 完整源码：`tools/mem_estimator.py`

新建 `edgellm-runtime/tools/mem_estimator.py`（纯 Python 3 标准库，零第三方依赖，直接可运行）：

```python
#!/usr/bin/env python3
"""
EdgeLLM-Runtime · Hybrid / MoE / PLE / Gated DeltaNet 内存与 Decode TPS 精算器

用法示例：
  python3 tools/mem_estimator.py --compare-all --ctx 8192 --quant Q4_K_M --bw 100
  python3 tools/mem_estimator.py --model qwen3.5-4b --quant Q4_K_M --kv-quant Q8_0 \
      --ctx 32768 --bw 273 --vram-gb 8
  python3 tools/mem_estimator.py --model qwen4-35b-a3b --quant Q4_K_M --ple-quant Q4_K_M \
      --ctx 65536 --bw 1000 --vram-gb 24 --cpu-bw 80
  python3 tools/mem_estimator.py --model mistral-5-nano --quant IQ4_XS --ctx 32768 \
      --bw 400 --vram-gb 64 --cpu-bw 90 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional


# GGML 常见量化档位的实际平均 bit/weight（含块级 scale/min 元数据开销）
QUANT_BPW: Dict[str, float] = {
    "FP16": 16.0,
    "Q8_0": 8.50,
    "Q4_K_M": 4.85,
    "IQ4_XS": 4.25,
}

# KV Cache 每元素字节数（含 Q8_0 / Q4_0 分组缩放因子）
KV_BYTES: Dict[str, float] = {
    "F16": 2.0,
    "Q8_0": 1.0625,
    "Q4_0": 0.5625,
}


@dataclass(frozen=True)
class ModelSpec:
    name: str
    arch_note: str
    is_moe: bool
    core_params_b: float           # 主干权重总参数量（十亿）
    active_params_b: float         # 单 Token 激活参数量（十亿，Dense == core_params_b）
    ple_params_b: float            # 独立 PLE / Engram n-gram 查表参数量（十亿）
    mtp_params_b: float            # 可选 Multi-Token Prediction 投机头参数量（十亿）
    hidden_size: int
    vocab_size: int
    n_full_attn_layers: int        # Full 或 Sparse 注意力层数（带 KV Cache）
    n_linear_layers: int           # Gated DeltaNet / DeltaProduct 线性注意力层数
    n_kv_heads: int
    attn_head_dim: int
    sparse_select_k: Optional[int] # Sparse Attention 单步读取上限（None 表示全量读取）
    dn_n_qk_heads: int             # 线性层 QK 头数
    dn_n_v_heads: int              # 线性层 V 头数
    dn_head_dim: int               # 线性层每头维度
    dn_conv_kernel: int            # 线性层短因果卷积核长度
    ple_active_read_kb: float      # 每 Token 从 PLE/Engram 查表随机读取估算（KB）
    spec_confidence: str           # 参数来源置信度标注


MODEL_PRESETS: Dict[str, ModelSpec] = {
    "qwen3.5-0.8b": ModelSpec(
        name="qwen3.5-0.8b",
        arch_note="Dense Hybrid 3:1 (18 Gated DeltaNet + 6 Full Gated Attn)",
        is_moe=False,
        core_params_b=0.80,
        active_params_b=0.80,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        hidden_size=1024,
        vocab_size=248320,
        n_full_attn_layers=6,
        n_linear_layers=18,
        n_kv_heads=2,
        attn_head_dim=256,
        sparse_select_k=None,
        dn_n_qk_heads=16,
        dn_n_v_heads=16,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=0.0,
        spec_confidence="verified",
    ),
    "qwen3.5-2b": ModelSpec(
        name="qwen3.5-2b",
        arch_note="Dense Hybrid 3:1 (18 Gated DeltaNet + 6 Full Gated Attn)",
        is_moe=False,
        core_params_b=2.00,
        active_params_b=2.00,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        hidden_size=2048,
        vocab_size=248320,
        n_full_attn_layers=6,
        n_linear_layers=18,
        n_kv_heads=2,
        attn_head_dim=256,
        sparse_select_k=None,
        dn_n_qk_heads=16,
        dn_n_v_heads=16,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=0.0,
        spec_confidence="dn_heads_approx",
    ),
    "qwen3.5-4b": ModelSpec(
        name="qwen3.5-4b",
        arch_note="Dense Hybrid 3:1 (24 Gated DeltaNet + 8 Full Gated Attn)",
        is_moe=False,
        core_params_b=4.00,
        active_params_b=4.00,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        hidden_size=2560,
        vocab_size=248320,
        n_full_attn_layers=8,
        n_linear_layers=24,
        n_kv_heads=4,
        attn_head_dim=256,
        sparse_select_k=None,
        dn_n_qk_heads=16,
        dn_n_v_heads=24,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=0.0,
        spec_confidence="dn_heads_approx",
    ),
    "qwen3.5-9b": ModelSpec(
        name="qwen3.5-9b",
        arch_note="Dense Hybrid 3:1 (24 Gated DeltaNet + 8 Full Gated Attn)",
        is_moe=False,
        core_params_b=9.00,
        active_params_b=9.00,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        hidden_size=4096,
        vocab_size=248320,
        n_full_attn_layers=8,
        n_linear_layers=24,
        n_kv_heads=4,
        attn_head_dim=256,
        sparse_select_k=None,
        dn_n_qk_heads=16,
        dn_n_v_heads=32,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=0.0,
        spec_confidence="verified",
    ),
    "qwen4-35b-a3b": ModelSpec(
        name="qwen4-35b-a3b",
        arch_note="MoE 256E-Top8+1S | 30 DeltaNet + 10 QSA + ~20B n-gram/Engram + ~2B MTP",
        is_moe=True,
        core_params_b=35.0,
        active_params_b=3.0,
        ple_params_b=20.0,
        mtp_params_b=2.0,
        hidden_size=2048,
        vocab_size=248320,
        n_full_attn_layers=10,
        n_linear_layers=30,
        n_kv_heads=2,
        attn_head_dim=256,
        sparse_select_k=2048,  # QSA 仅选中关键块读取
        dn_n_qk_heads=16,
        dn_n_v_heads=32,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=64.0,  # 每次 Token 随机查表若干 n-gram 行（工程估测）
        spec_confidence="verified_core_ple_est",
    ),
    "mistral-5-nano": ModelSpec(
        name="mistral-5-nano",
        arch_note="Shortcut Latent MoE 512E-Top10 | 32 DeltaProduct + 8 Sparse MQA (NO PLE/Engram)",
        is_moe=True,
        core_params_b=95.2,
        active_params_b=6.7,
        ple_params_b=0.0,
        mtp_params_b=0.0,
        hidden_size=4096,
        vocab_size=262144,
        n_full_attn_layers=8,
        n_linear_layers=32,
        n_kv_heads=1,
        attn_head_dim=256,
        sparse_select_k=2048,  # DSA indexer 选择最多 2048 位置
        dn_n_qk_heads=16,
        dn_n_v_heads=32,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=0.0,
        spec_confidence="dn_heads_approx",
    ),
}


@dataclass
class EstimateResult:
    model: str
    quant: str
    kv_quant: str
    ple_quant: str
    ctx_len: int
    n_batch: int
    core_weights_gb: float
    ple_table_gb: float
    mtp_head_gb: float
    kv_cache_gb: float
    deltanet_state_gb: float
    activation_scratch_gb: float
    total_gb: float
    baseline_full_attn_kv_gb: float
    kv_saving_pct: float
    active_read_mb_per_tok: float
    decode_tps_ceiling: float
    offload_mode: str
    vram_used_gb: float
    ram_offload_gb: float
    blended_tps_ceiling: float
    spec_confidence: str


def bytes_to_gb(n_bytes: float) -> float:
    return n_bytes / (1024.0 ** 3)


def estimate_memory_and_tps(
    spec: ModelSpec,
    quant: str,
    kv_quant: str,
    ple_quant: str,
    ctx_len: int,
    n_batch: int,
    bw_gb_s: float,
    efficiency: float,
    include_mtp: bool,
    vram_gb: Optional[float],
    cpu_bw_gb_s: float,
    cpu_efficiency: float,
) -> EstimateResult:
    bpw = QUANT_BPW[quant]
    ple_bpw = QUANT_BPW[ple_quant]
    kv_bpe = KV_BYTES[kv_quant]

    # 1. 核心权重字节数（GB，按 GiB 计算与 OS / 显卡监控口径一致）
    core_weights_bytes = spec.core_params_b * 1e9 * (bpw / 8.0)

    # 2. 独立 PLE / Engram 查表（可选）与可选 MTP 投机头
    ple_table_bytes = spec.ple_params_b * 1e9 * (ple_bpw / 8.0)
    mtp_bytes = (spec.mtp_params_b * 1e9 * (bpw / 8.0)) if include_mtp else 0.0

    # 3. Full / Sparse KV Cache 容量（即使稀疏读取，完整上下文仍需缓冲存放历史 KV）
    kv_per_tok_per_layer = 2.0 * spec.n_kv_heads * spec.attn_head_dim * kv_bpe
    kv_cache_bytes = spec.n_full_attn_layers * kv_per_tok_per_layer * ctx_len

    # 对照组：同总层数若全部为 Full Attention 时的 KV 内存占用
    total_attn_equiv_layers = spec.n_full_attn_layers + spec.n_linear_layers
    baseline_full_attn_kv_bytes = total_attn_equiv_layers * kv_per_tok_per_layer * ctx_len
    kv_saving_pct = 0.0
    if baseline_full_attn_kv_bytes > 0:
        kv_saving_pct = (1.0 - kv_cache_bytes / baseline_full_attn_kv_bytes) * 100.0

    # 4. Gated DeltaNet / DeltaProduct 固定大小递归状态（FP32，与 ctx_len 无关！）
    recurrent_elems_per_layer = spec.dn_n_v_heads * spec.dn_head_dim * spec.dn_head_dim
    conv_elems_per_layer = (
        (2 * spec.dn_n_qk_heads * spec.dn_head_dim + spec.dn_n_v_heads * spec.dn_head_dim)
        * max(0, spec.dn_conv_kernel - 1)
    )
    deltanet_state_bytes = (
        spec.n_linear_layers * (recurrent_elems_per_layer + conv_elems_per_layer) * 4.0
    )

    # 5. 计算图与批处理激活缓冲经验估算（logits + hidden + FFN scratch）
    # 现代 llama.cpp 默认仅对末位 Token（logits[i]=1）物化词表输出，而非整个 n_batch
    logits_buf = 1.0 * spec.vocab_size * 4.0
    hidden_buf = n_batch * spec.hidden_size * 16.0 * 4.0
    base_runtime = 256.0 * 1024.0 * 1024.0  # GGML/backend 固定开销约 256 MiB
    activation_scratch_bytes = base_runtime + logits_buf + hidden_buf

    total_bytes = (
        core_weights_bytes
        + ple_table_bytes
        + mtp_bytes
        + kv_cache_bytes
        + deltanet_state_bytes
        + activation_scratch_bytes
    )

    # 6. 单 Token Decode 实际访存带宽估算（MoE 使用 active_params_b！）
    active_weights_read = spec.active_params_b * 1e9 * (bpw / 8.0)
    ple_read = spec.ple_active_read_kb * 1024.0
    eff_read_ctx = ctx_len if spec.sparse_select_k is None else min(ctx_len, spec.sparse_select_k)
    kv_read = spec.n_full_attn_layers * kv_per_tok_per_layer * eff_read_ctx
    state_rw = 2.0 * deltanet_state_bytes  # 读旧状态 + 写新状态

    total_read_bytes_per_tok = active_weights_read + ple_read + kv_read + state_rw
    eff_bw_bytes_s = bw_gb_s * efficiency * 1e9
    decode_tps_ceiling = eff_bw_bytes_s / total_read_bytes_per_tok if total_read_bytes_per_tok > 0 else 0.0

    # 7. 混合 VRAM / 主机 RAM 卸载估算
    offload_mode = "full-device"
    vram_used_bytes = total_bytes
    ram_offload_bytes = 0.0
    blended_tps = decode_tps_ceiling

    if vram_gb is not None:
        vram_budget = vram_gb * (1024.0 ** 3)
        # 优先驻留 VRAM：激活 scratch + KV Cache + DeltaNet 状态 + 核心权重
        fixed_hot = activation_scratch_bytes + kv_cache_bytes + deltanet_state_bytes
        if total_bytes <= vram_budget:
            offload_mode = "all-in-vram"
            vram_used_bytes = total_bytes
            ram_offload_bytes = 0.0
            blended_tps = decode_tps_ceiling
        elif fixed_hot >= vram_budget:
            offload_mode = "oom-even-kv"
            vram_used_bytes = vram_budget
            ram_offload_bytes = total_bytes - vram_budget
            blended_tps = (cpu_bw_gb_s * cpu_efficiency * 1e9) / total_read_bytes_per_tok
        else:
            # 优先将大体积 PLE 静态查表放到主机 RAM；若仍超显存，再按比例卸载 Core/MoE 专家
            core_fit_budget = vram_budget - fixed_hot
            if core_weights_bytes + mtp_bytes <= core_fit_budget:
                offload_mode = "ple-on-cpu"
                vram_used_bytes = fixed_hot + core_weights_bytes + mtp_bytes
                ram_offload_bytes = ple_table_bytes
                # PLE 每步随机查表开销小，主要由主干显存带宽主导
                t_gpu = (active_weights_read + kv_read + state_rw) / (bw_gb_s * efficiency * 1e9)
                t_cpu = ple_read / (cpu_bw_gb_s * cpu_efficiency * 1e9)
                blended_tps = 1.0 / max(t_gpu + t_cpu, 1e-9)
            else:
                offload_mode = "hybrid-moe-cpu" if spec.is_moe else "partial-layer-cpu"
                gpu_core_ratio = max(0.0, min(1.0, core_fit_budget / (core_weights_bytes + mtp_bytes)))
                vram_used_bytes = fixed_hot + (core_weights_bytes + mtp_bytes) * gpu_core_ratio
                ram_offload_bytes = ple_table_bytes + (core_weights_bytes + mtp_bytes) * (1.0 - gpu_core_ratio)
                # 注意力/共享层优先留 VRAM，假设激活权重按略优于均摊的比率分布
                gpu_active_frac = min(1.0, gpu_core_ratio + 0.12) if spec.is_moe else gpu_core_ratio
                gpu_bytes = active_weights_read * gpu_active_frac + kv_read + state_rw
                cpu_bytes = active_weights_read * (1.0 - gpu_active_frac) + ple_read
                t_gpu = gpu_bytes / (bw_gb_s * efficiency * 1e9)
                t_cpu = cpu_bytes / (cpu_bw_gb_s * cpu_efficiency * 1e9)
                blended_tps = 1.0 / max(t_gpu + t_cpu, 1e-9)

    return EstimateResult(
        model=spec.name,
        quant=quant,
        kv_quant=kv_quant,
        ple_quant=ple_quant if spec.ple_params_b > 0 else "N/A",
        ctx_len=ctx_len,
        n_batch=n_batch,
        core_weights_gb=round(bytes_to_gb(core_weights_bytes), 3),
        ple_table_gb=round(bytes_to_gb(ple_table_bytes), 3),
        mtp_head_gb=round(bytes_to_gb(mtp_bytes), 3),
        kv_cache_gb=round(bytes_to_gb(kv_cache_bytes), 3),
        deltanet_state_gb=round(bytes_to_gb(deltanet_state_bytes), 3),
        activation_scratch_gb=round(bytes_to_gb(activation_scratch_bytes), 3),
        total_gb=round(bytes_to_gb(total_bytes), 3),
        baseline_full_attn_kv_gb=round(bytes_to_gb(baseline_full_attn_kv_bytes), 3),
        kv_saving_pct=round(kv_saving_pct, 1),
        active_read_mb_per_tok=round(total_read_bytes_per_tok / (1024.0 ** 2), 2),
        decode_tps_ceiling=round(decode_tps_ceiling, 1),
        offload_mode=offload_mode,
        vram_used_gb=round(bytes_to_gb(vram_used_bytes), 3),
        ram_offload_gb=round(bytes_to_gb(ram_offload_bytes), 3),
        blended_tps_ceiling=round(blended_tps, 1),
        spec_confidence=spec.spec_confidence,
    )


def print_table(results: List[EstimateResult], has_vram_split: bool) -> None:
    if has_vram_split:
        header = (
            f"{'Model':<16} {'Quant':<7} {'Core':>6} {'PLE':>6} {'KV':>6} "
            f"{'State':>6} {'Total':>6} {'KV省':>6} {'Mode':<16} {'VRAM':>6} {'RAM':>6} {'TPS*':>6}"
        )
    else:
        header = (
            f"{'Model':<16} {'Quant':<7} {'Core':>6} {'PLE':>6} {'KV':>6} "
            f"{'State':>6} {'Act':>5} {'Total':>6} {'KV省':>6} {'Rd/Tok':>8} {'TPS上限':>7}"
        )
    print(header)
    print("-" * len(header))
    for r in results:
        if has_vram_split:
            print(
                f"{r.model:<16} {r.quant:<7} {r.core_weights_gb:>5.2f}G {r.ple_table_gb:>5.2f}G "
                f"{r.kv_cache_gb:>5.2f}G {r.deltanet_state_gb:>5.2f}G {r.total_gb:>5.2f}G "
                f"{r.kv_saving_pct:>5.1f}% {r.offload_mode:<16} {r.vram_used_gb:>5.2f}G "
                f"{r.ram_offload_gb:>5.2f}G {r.blended_tps_ceiling:>6.1f}"
            )
        else:
            print(
                f"{r.model:<16} {r.quant:<7} {r.core_weights_gb:>5.2f}G {r.ple_table_gb:>5.2f}G "
                f"{r.kv_cache_gb:>5.2f}G {r.deltanet_state_gb:>5.2f}G {r.activation_scratch_gb:>4.2f}G "
                f"{r.total_gb:>5.2f}G {r.kv_saving_pct:>5.1f}% {r.active_read_mb_per_tok:>6.0f}MB "
                f"{r.decode_tps_ceiling:>7.1f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid/MoE/PLE/DeltaNet 端侧内存与 TPS 精算器")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="qwen3.5-4b")
    parser.add_argument("--compare-all", action="store_true", help="对比全部内置模型预设")
    parser.add_argument("--compare-quants", action="store_true", help="对比 FP16/Q8_0/Q4_K_M/IQ4_XS")
    parser.add_argument("--quant", choices=list(QUANT_BPW.keys()), default="Q4_K_M")
    parser.add_argument("--kv-quant", choices=list(KV_BYTES.keys()), default="F16")
    parser.add_argument("--ple-quant", choices=list(QUANT_BPW.keys()), default="Q4_K_M")
    parser.add_argument("--ctx", type=int, default=8192, help="上下文长度 Token 数")
    parser.add_argument("--batch", type=int, default=512, help="Prefill batch 大小")
    parser.add_argument("--bw", type=float, default=100.0, help="主设备内存带宽 GB/s (例: RK3588≈34, M4≈120, RTX4090≈1008)")
    parser.add_argument("--eff", type=float, default=0.72, help="主设备有效带宽利用率 (CPU≈0.65, GPU/Metal≈0.78)")
    parser.add_argument("--vram-gb", type=float, default=None, help="可用显存 GiB（指定后估算 CPU/RAM 混合卸载）")
    parser.add_argument("--cpu-bw", type=float, default=65.0, help="主机内存带宽 GB/s (用于混合卸载估算)")
    parser.add_argument("--cpu-eff", type=float, default=0.60, help="主机内存有效带宽利用率")
    parser.add_argument("--include-mtp", action="store_true", help="计入可选 MTP 投机解码头权重")
    parser.add_argument("--json", action="store_true", help="输出结构化 JSON")
    args = parser.parse_args()

    if args.ctx <= 0 or args.bw <= 0 or not (0.05 <= args.eff <= 1.0):
        print("错误: --ctx / --bw 必须为正数，且 --eff 应在 [0.05, 1.0] 范围内", file=sys.stderr)
        return 2

    targets = list(MODEL_PRESETS.values()) if args.compare_all else [MODEL_PRESETS[args.model]]
    quants = list(QUANT_BPW.keys()) if args.compare_quants else [args.quant]

    results: List[EstimateResult] = []
    for spec in targets:
        for q in quants:
            results.append(
                estimate_memory_and_tps(
                    spec=spec,
                    quant=q,
                    kv_quant=args.kv_quant,
                    ple_quant=args.ple_quant,
                    ctx_len=args.ctx,
                    n_batch=args.batch,
                    bw_gb_s=args.bw,
                    efficiency=args.eff,
                    include_mtp=args.include_mtp,
                    vram_gb=args.vram_gb,
                    cpu_bw_gb_s=args.cpu_bw,
                    cpu_efficiency=args.cpu_eff,
                )
            )

    if args.json:
        print(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2))
        return 0

    print(
        f"\n[EdgeLLM MemEstimator] ctx={args.ctx}, kv={args.kv_quant}, "
        f"bw={args.bw:.1f} GB/s (eff={args.eff:.2f})"
        + (f", vram={args.vram_gb:.1f}G, cpu_bw={args.cpu_bw:.1f} GB/s" if args.vram_gb is not None else "")
    )
    print_table(results, has_vram_split=args.vram_gb is not None)
    print("\n说明：")
    print("  1. Core/PLE/KV/State/Total 均为 GiB (1024^3 字节)；State 为 Gated DeltaNet FP32 固定递归状态，不随 ctx 膨胀。")
    print("  2. KV省 = 对比同总层数纯 Full Attention 模型的 KV Cache 节省比例。")
    print("  3. TPS上限 为带宽受限理论天花板（MoE 按激活参数计算，Dense 按总参数计算）。")
    if not args.compare_all and len(results) == 1:
        spec = MODEL_PRESETS[args.model]
        print(f"  4. 架构备注: {spec.arch_note} | 置信度标记: {spec.spec_confidence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### 快速试跑示例

```bash
# 1. 横向对比全部 6 个模型在 8K 上下文、Q4_K_M、100 GB/s 带宽下的内存与 TPS 天花板
python3 tools/mem_estimator.py --compare-all --ctx 8192 --quant Q4_K_M --bw 100

# 2. 评估 Qwen3.5-4B 在 273 GB/s（如 RTX 4060 级 / Apple M3 Pro）与 32K 长上下文下的 4 档量化对比
python3 tools/mem_estimator.py --model qwen3.5-4b --compare-quants --kv-quant Q8_0 --ctx 32768 --bw 273

# 3. 评估 Qwen4-35B-A3B 在 24GB 显存 + DDR5 80GB/s 主机内存上的 MoE/PLE 混合卸载
python3 tools/mem_estimator.py --model qwen4-35b-a3b --quant Q4_K_M --ple-quant Q4_K_M \
  --ctx 65536 --bw 1000 --vram-gb 24 --cpu-bw 80
```

::: tip 关键工程洞察：为什么 `Qwen3.5-4B` 的 DeltaNet 状态必须纳入 Prefix Cache？
以 `Qwen3.5-4B`（24 层 DeltaNet，`head_dim=128`）为例，即便上下文为 `0`，它的固定 FP32 递归状态仍占数十 MiB（随层数与 V 头数线性确定）。一旦在 C++ 端做前缀缓存，若只存 KV Cache 而丢弃 DeltaNet 状态矩阵，**恢复后的首字输出会彻底乱码**！这正是 Step 2 采用 `llama_state_seq_get_data` 整体二进制快照的原因。
:::

---

## 3. 完整脚本：`tools/download_and_quant.sh`

新建 `edgellm-runtime/tools/download_and_quant.sh` 并赋予执行权限（`chmod +x tools/download_and_quant.sh`）。该脚本覆盖三件事：
1. 从 **ModelScope**（国内高速镜像）或 **Hugging Face** 下载 `Qwen3.5` GGUF；
2. 基于 `llama-imatrix` + `llama-quantize` 对 FP16/BF16 基座生成高质量重要性矩阵自定义 `Q4_K_M` / `Q8_0` 量化文件；
3. 打印可直接执行的 `llama-server` 混合卸载启动预设（含 `Qwen4-35B-A3B` 的 `-ot` 专家卸载与 `Mistral-5-Nano` 的高内存部署参数）。

```bash
#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# EdgeLLM-Runtime · 模型下载、imatrix 自定义量化与 MoE 混合卸载启动工具
#
# 常用子命令：
#   ./tools/download_and_quant.sh pull   qwen3.5-2b Q4_K_M modelscope
#   ./tools/download_and_quant.sh pull   qwen3.5-4b Q4_K_M hf
#   ./tools/download_and_quant.sh quant  models/qwen3.5-2b-f16.gguf data/calib_zh.txt Q4_K_M
#   ./tools/download_and_quant.sh serve-qwen4   models/qwen4-35b-a3b-q4_k_m.gguf
#   ./tools/download_and_quant.sh serve-mistral models/mistral-5-nano-iq4_xs.gguf
# ==============================================================================

CMD="${1:-help}"
MODEL_DIR="models"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-third_party/llama.cpp/build/bin}"

mkdir -p "${MODEL_DIR}"

# 可按实际仓库 Release 名称覆盖（ModelScope / HuggingFace 的 GGUF 仓名随量化作者不同可能略有差异）
resolve_repo() {
  local alias_name="$1"
  local source_site="$2"
  case "${source_site}:${alias_name}" in
    modelscope:qwen3.5-0.8b) echo "Qwen/Qwen3.5-0.8B-GGUF" ;;
    modelscope:qwen3.5-2b)   echo "Qwen/Qwen3.5-2B-GGUF" ;;
    modelscope:qwen3.5-4b)   echo "Qwen/Qwen3.5-4B-GGUF" ;;
    modelscope:qwen3.5-9b)   echo "Qwen/Qwen3.5-9B-GGUF" ;;
    hf:qwen3.5-0.8b)         echo "unsloth/Qwen3.5-0.8B-GGUF" ;;
    hf:qwen3.5-2b)           echo "unsloth/Qwen3.5-2B-GGUF" ;;
    hf:qwen3.5-4b)           echo "unsloth/Qwen3.5-4B-GGUF" ;;
    hf:qwen3.5-9b)           echo "unsloth/Qwen3.5-9B-GGUF" ;;
    *)
      echo "未知映射: ${source_site}:${alias_name}，请手动指定 REPO 环境变量" >&2
      exit 2
      ;;
  esac
}

cmd_pull() {
  local alias_name="${1:-qwen3.5-2b}"
  local quant="${2:-Q4_K_M}"
  local source_site="${3:-modelscope}"
  local repo="${REPO:-$(resolve_repo "${alias_name}" "${source_site}")}"

  echo "[pull] source=${source_site} repo=${repo} quant=${quant} -> ${MODEL_DIR}/"
  if [[ "${source_site}" == "modelscope" ]]; then
    if ! command -v modelscope >/dev/null 2>&1; then
      echo "提示: 请先执行 pip install -U modelscope" >&2
      exit 1
    fi
    modelscope download --model "${repo}" \
      --include "*${quant}*.gguf" \
      --local_dir "${MODEL_DIR}/${alias_name}"
  else
    if ! command -v huggingface-cli >/dev/null 2>&1; then
      echo "提示: 请先执行 pip install -U huggingface_hub[cli]" >&2
      exit 1
    fi
    huggingface-cli download "${repo}" \
      --include "*${quant}*.gguf" \
      --local-dir "${MODEL_DIR}/${alias_name}"
  fi
  echo "[pull] 下载完成。请查看目录:"
  ls -lh "${MODEL_DIR}/${alias_name}"/*.gguf || true
}

cmd_quant() {
  local src_f16="${1:?缺少 FP16/BF16 GGUF 输入路径}"
  local calib_txt="${2:?缺少校准文本路径（建议含中文与代码/工业规约语料 200~500 行）}"
  local target_quant="${3:-Q4_K_M}"
  local base_name
  base_name="$(basename "${src_f16}" .gguf)"
  local imatrix_out="${MODEL_DIR}/${base_name}.imatrix"
  local quant_out="${MODEL_DIR}/${base_name}-${target_quant}.gguf"

  local imatrix_bin="${LLAMA_BIN_DIR}/llama-imatrix"
  local quant_bin="${LLAMA_BIN_DIR}/llama-quantize"

  if [[ ! -x "${imatrix_bin}" || ! -x "${quant_bin}" ]]; then
    echo "未找到 llama-imatrix / llama-quantize，请先编译 llama.cpp 工具目标:" >&2
    echo "  cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release" >&2
    echo "  cmake --build third_party/llama.cpp/build --target llama-imatrix llama-quantize llama-server -j" >&2
    exit 1
  fi

  echo "[1/2] 计算重要性矩阵 (imatrix) -> ${imatrix_out}"
  "${imatrix_bin}" \
    -m "${src_f16}" \
    -f "${calib_txt}" \
    -o "${imatrix_out}" \
    --chunks 64 \
    -c 512 \
    -ngl 99

  echo "[2/2] 执行加权量化 (${target_quant}) -> ${quant_out}"
  "${quant_bin}" \
    --imatrix "${imatrix_out}" \
    "${src_f16}" \
    "${quant_out}" \
    "${target_quant}"

  ls -lh "${quant_out}"
}

cmd_serve_qwen4() {
  local model_path="${1:?缺少 Qwen4-35B-A3B GGUF 路径}"
  local server_bin="${LLAMA_BIN_DIR}/llama-server"
  local host="${HOST:-127.0.0.1}"
  local port="${PORT:-8080}"
  local ctx="${CTX:-32768}"
  local threads="${THREADS:-8}"

  echo "[serve-qwen4] 24GB 显存 + 64GB RAM 推荐 MoE 专家混合卸载预设"
  echo "  - 策略: 注意力/共享专家/DeltaNet 状态与 KV Cache 常驻 GPU (-ngl 99)"
  echo "  - 策略: 路由专家权重 ffn_.*_exps 卸载到主机 RAM (-ot)"
  echo "  - 备注: 若显存富余，可改为 --n-cpu-moe 20 保留前 20 层专家在显存以提速"
  echo ""
  echo "执行命令："
  cat <<EOF
${server_bin} \\
  -m "${model_path}" \\
  --host "${host}" --port "${port}" \\
  -c "${ctx}" -b 1024 -ub 512 \\
  -ngl 99 \\
  -ot "ffn_.*_exps=CPU" \\
  --flash-attn on \\
  -ctk q8_0 -ctv q8_0 \\
  -t "${threads}" \\
  --chat-template-kwargs '{"enable_thinking":true}'
EOF
  echo "提示: 若需 API 层将 <think> 分离到 reasoning_content 字段，可按你的 llama.cpp 版本附加 --reasoning-format deepseek"
  if [[ "${DRY_RUN:-1}" == "0" ]]; then
    exec "${server_bin}" \
      -m "${model_path}" \
      --host "${host}" --port "${port}" \
      -c "${ctx}" -b 1024 -ub 512 \
      -ngl 99 \
      -ot "ffn_.*_exps=CPU" \
      --flash-attn on \
      -ctk q8_0 -ctv q8_0 \
      -t "${threads}" \
      --chat-template-kwargs '{"enable_thinking":true}'
  fi
}

cmd_serve_mistral() {
  local model_path="${1:?缺少 Mistral-5-Nano GGUF 路径}"
  local server_bin="${LLAMA_BIN_DIR}/llama-server"
  local host="${HOST:-127.0.0.1}"
  local port="${PORT:-8081}"
  local ctx="${CTX:-32768}"
  local threads="${THREADS:-12}"

  echo "[serve-mistral] Mistral-5-Nano (95.2B total / 6.7B active) 高内存工作站预设"
  echo "  - 架构特点: 无 PLE/Engram 查表，全部体积位于 Shortcut Latent MoE 权重中"
  echo "  - 96-128GB 统一内存 (Mac Studio / DGX Spark): 直接 -ngl 99 全载 GPU"
  echo "  - 24-32GB 独显 + 96GB DDR5: 使用 -ot 仅卸载路由专家，保持 Sparse MQA/DeltaProduct 在 GPU"
  echo ""
  echo "执行命令："
  cat <<EOF
${server_bin} \\
  -m "${model_path}" \\
  --host "${host}" --port "${port}" \\
  -c "${ctx}" -b 1024 -ub 512 \\
  -ngl 99 \\
  -ot "ffn_.*_exps=CPU" \\
  --flash-attn on \\
  -ctk q8_0 -ctv q8_0 \\
  -t "${threads}"
EOF
  if [[ "${DRY_RUN:-1}" == "0" ]]; then
    exec "${server_bin}" \
      -m "${model_path}" \
      --host "${host}" --port "${port}" \
      -c "${ctx}" -b 1024 -ub 512 \
      -ngl 99 \
      -ot "ffn_.*_exps=CPU" \
      --flash-attn on \
      -ctk q8_0 -ctv q8_0 \
      -t "${threads}"
  fi
}

case "${CMD}" in
  pull)          shift; cmd_pull "$@" ;;
  quant)         shift; cmd_quant "$@" ;;
  serve-qwen4)   shift; cmd_serve_qwen4 "$@" ;;
  serve-mistral) shift; cmd_serve_mistral "$@" ;;
  *)
    cat <<'USAGE'
EdgeLLM-Runtime download_and_quant.sh 用法:
  ./tools/download_and_quant.sh pull <qwen3.5-0.8b|2b|4b|9b> [Q4_K_M|Q8_0] [modelscope|hf]
  ./tools/download_and_quant.sh quant <src_f16.gguf> <calib.txt> [Q4_K_M|Q8_0]
  ./tools/download_and_quant.sh serve-qwen4 <qwen4_35b_a3b.gguf>     (设 DRY_RUN=0 直接拉起)
  ./tools/download_and_quant.sh serve-mistral <mistral_5_nano.gguf>  (设 DRY_RUN=0 直接拉起)
USAGE
    ;;
esac
```

::: warning 量化校准语料质量陷阱
使用 `llama-imatrix` 生成 `Q4_K_M` 时，如果只用纯英文维基文本做校准，中文电力规约术语（如“断路器分闸闭锁”、“主变油温越限”）和 JSON 键名的量化精度会显著下降。建议在 `data/calib_zh.txt` 中混入 **50% 中文技术文档 + 30% JSON 工具调用样例 + 20% 英文代码/日志**。
:::

模型准备好之后，立刻进入核心 C++17 引擎篇：**[Step 2：现代 C++17 `libllama` RAII 封装、大核绑核与混合状态前缀缓存 →](/projects/edgellm-runtime/step2-cpp-engine-and-state)**。
