---
title: Step 1 · Qwen4 架构账本、GGUF 准备与 Hybrid/MoE/PLE 内存精算器
description: 以 Qwen4-35B-A3B 为默认核心的 mem_estimator.py（支持 --lazy-ple 模拟 SSD mmap、qwen4-compact-est 前瞻模型与 mistral-5-nano 对照），以及含 --lazy-mode auto、--spec-type draft-mtp 与 --mmproj 的 prepare_qwen4_gguf.sh。
---

# Step 1：Qwen4 架构账本、GGUF 准备与 Hybrid/MoE/PLE 内存精算器

写任何一行 C++ 之前，先用数学账本把 **`Qwen4-35B-A3B`** 及其同代模型的**内存构成、SSD `mmap` 省下的常驻内存、以及单 Token Decode 理论 TPS 天花板**算清楚。

---

## 1. Qwen4 架构拆解与 5 项精确内存账本

**`Qwen4-35B-A3B`**（2026 年 12 月 Apache 2.0 开源旗舰）与传统纯 Dense Transformer 完全不同，总内存必须拆为 **5 项独立核算**：

$$M_{\text{total}} = M_{\text{core}} + M_{\text{PLE,resident}} + M_{\text{KV}} + M_{\text{state}} + M_{\text{act}}$$

| 组件 | `Qwen4-35B-A3B` 真实规格 | 端侧工程意义 |
| :--- | :--- | :--- |
| **MoE 主干 `M_core`** | ~`35B` 总参（256 路由专家 Top-8 + 1 共享专家），单 Token 激活 **~`3.0B–3.8B`** | 决定 **Decode 吞吐瓶颈**的是激活参数量，不是总参数量 |
| **PLE / Engram 查表 `M_PLE`** | 约 **`20.5B`** Per-Layer N-gram Embedding（bigram/trigram 哈希查找 + 扩张深度可分离卷积） | 开启 `llama.cpp` **`--lazy-mode auto`** 后可停放在 SSD/NVMe 页缓存（按需 `mmap`），不挤占宝贵 VRAM/常驻 RAM |
| **Vision Tower + MTP 头** | ~`0.45B–2B` 视觉塔（`--mmproj`）+ **Multi-Token Prediction** 投机头（`--spec-type draft-mtp`） | 按需加载：纯文本场景不挂 `--mmproj`；高吞吐场景开 `draft-mtp` 提升输出速度 |
| **10 层 `QSA` 稀疏注意力 KV** | 40 层中的 10 层（每 3 层线性插 1 层 `QSA` 块级索引稀疏注意力），原生 **`1,048,576`（1M）** 上下文 | 历史 KV 缓冲容量仍按 `n_qsa_layers × ctx` 计；**但 Decode 每步读取量受块级 Top-K 索引限制** |
| **30 层 Gated DeltaNet 递归状态** | 40 层中的 30 层 + **Gated Residuals (GR)**；固定 FP32 状态矩阵 + 短卷积缓冲 | **体积不随上下文长度增长！** 但做 Prefix Cache 时**必须**连同 KV 一起快照 |
| **MXFP4 / NVFP4 块浮点（参考）** | 行业 4-bit 块浮点格式，典型有效位宽约 **`4.25–4.5 bpw`**（对比 `Q4_0` `4.5 bpw` / `Q4_K_M` `4.85 bpw`） | 适合支持 FP4 Tensor Core 的下一代 GPU/NPU，细节见 [教程 13 · GGUF / AWQ / KV 量化](/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache) |

::: warning 诚实说明：社区衍生小权重 `AGofficial/Qwen4-9b`（非官方第一方）
截至 2026 年 12 月，阿里官方首波开源权重仍以 **`Qwen/Qwen4-35B-A3B`** 为核心，尚未发布官方 Dense 9B。社区仓库 **`AGofficial/Qwen4-9b`**（主权重约 **`3.86 GiB`** GGUF，可选视觉塔 `mmproj-F16.gguf` 约 **`0.84 GiB`**）是通过**零训练结构化权重裁剪（weight surgery）**由 `Qwen/Qwen4-35B-A3B` 衍生而来的实验性精简模型：
- **保留特性**：仍保留 40 层混合拓扑与 `<think>` 思维链能力；
- **边界声明**：属于**社区衍生权重，非阿里官方第一方权重**，不可直接等价于官方完整精度指标；
- **工程用途**：适合在受限本地内存做流程联调，也可在 `35B-A3B` 主模型推理时作为 **`--model-draft`** 投机草稿模型对照实验。
:::

Decode 理论吞吐天花板（Memory-Bound Roofline）：

$$\text{TPS}_{\text{ceiling}} = \frac{\text{BW}_{\text{eff}}}{B_{\text{active\_weights}} + B_{\text{PLE\_lookup}} + B_{\text{KV\_read}} + B_{\text{state\_rw}}}$$

其中 `--lazy-ple` 模式下，PLE 随机查表会少量触达 NVMe/页缓存带宽，因此脚本会把**常驻内存**与 **SSD 按需 `mmap` 体积**分开列报，避免误判 OOM！

---

## 2. 完整源码：`tools/mem_estimator.py`

新建 `edgellm-runtime-pro/tools/mem_estimator.py`（纯 Python 3.10+ 标准库，零第三方依赖，在 **8 GB VMware** 上直接运行）：

```python
#!/usr/bin/env python3
"""
EdgeLLM-Runtime Pro · Qwen4-First Hybrid / MoE / PLE / Gated DeltaNet 内存与 TPS 精算器

默认核心模型: qwen4-35b-a3b (支持 --lazy-ple 模拟 llama.cpp --lazy-mode auto SSD mmap)
同时内置前瞻估算模型 qwen4-compact-est 与对照组 mistral-5-nano。

用法示例：
  python3 tools/mem_estimator.py --compare-all --ctx 32768 --quant Q4_K_M --lazy-ple
  python3 tools/mem_estimator.py --model qwen4-35b-a3b --quant UD-IQ4_XS --kv-quant Q8_0 \
      --ctx 65536 --bw 1008 --vram-gb 24 --cpu-bw 80 --lazy-ple --include-mtp
  python3 tools/mem_estimator.py --model qwen4-compact-est --compare-quants --ctx 16384 --bw 65
  python3 tools/mem_estimator.py --model mistral-5-nano --quant UD-IQ4_XS --ctx 32768 \
      --bw 400 --vram-gb 64 --cpu-bw 90 --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional


# GGML / Unsloth 动态量化档位平均 bit/weight（含块级 scale/min 元数据开销）
QUANT_BPW: Dict[str, float] = {
    "FP16": 16.0,
    "Q8_0": 8.50,
    "Q4_K_M": 4.85,
    "UD-IQ4_XS": 4.25,
    "Q4_0": 4.50,
}

# KV Cache 每元素字节数（含分组缩放因子）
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
    core_params_b: float            # 主干权重总参数量（十亿）
    active_params_b: float          # 单 Token 激活参数量（十亿）
    ple_params_b: float             # 独立 PLE / Engram n-gram 静态查表参数量（十亿）
    vision_params_b: float          # 可选 Vision Tower 参数量（--mmproj，十亿）
    mtp_params_b: float             # 可选 MTP 投机头参数量（--spec-type draft-mtp，十亿）
    hidden_size: int
    vocab_size: int
    n_attn_layers: int              # Full / Sparse (QSA/DSA) 注意力层数（带 KV Cache）
    n_linear_layers: int            # Gated DeltaNet / DeltaProduct 线性注意力层数
    n_kv_heads: int
    attn_head_dim: int
    sparse_select_k: Optional[int]  # 稀疏注意力单步实际读取的 Token 预算
    dn_n_qk_heads: int
    dn_n_v_heads: int
    dn_head_dim: int
    dn_conv_kernel: int
    ple_active_read_kb: float       # 单 Token 从 PLE/Engram 查表随机读取估算（KB）
    spec_confidence: str


MODEL_PRESETS: Dict[str, ModelSpec] = {
    "qwen4-35b-a3b": ModelSpec(
        name="qwen4-35b-a3b",
        arch_note=(
            "Qwen4 旗舰 MoE 256E-Top8+1S | 40L=10x(3 DeltaNet + 1 QSA) + Gated Residuals "
            "| ~20.5B PLE/Engram | 1M ctx | Vision + MTP"
        ),
        is_moe=True,
        core_params_b=35.0,
        active_params_b=3.3,        # 约 3.0B–3.8B 激活区间中值
        ple_params_b=20.5,
        vision_params_b=0.9,        # 约 0.45B–2B 区间代表值，按 --include-vision 计入
        mtp_params_b=1.1,           # 按 --include-mtp 计入
        hidden_size=2048,
        vocab_size=248320,
        n_attn_layers=10,           # QSA 块级索引稀疏注意力
        n_linear_layers=30,         # Gated DeltaNet
        n_kv_heads=2,
        attn_head_dim=256,
        sparse_select_k=2048,
        dn_n_qk_heads=16,
        dn_n_v_heads=32,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=64.0,
        spec_confidence="qwen4_dec2026_verified",
    ),
    "qwen4-compact-est": ModelSpec(
        name="qwen4-compact-est",
        arch_note=(
            "前瞻估算（非官方已发布权重）| 紧凑型 Qwen4 稀疏 MoE 变体参考 "
            "(~7B core / ~1.5B active + ~4B 可懒加载 PLE | 24L=6x(3 DeltaNet + 1 QSA))"
        ),
        is_moe=True,
        core_params_b=7.0,
        active_params_b=1.5,
        ple_params_b=4.0,
        vision_params_b=0.45,
        mtp_params_b=0.4,
        hidden_size=1536,
        vocab_size=248320,
        n_attn_layers=6,
        n_linear_layers=18,
        n_kv_heads=2,
        attn_head_dim=256,
        sparse_select_k=2048,
        dn_n_qk_heads=12,
        dn_n_v_heads=16,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=32.0,
        spec_confidence="forward_estimate_unreleased",
    ),
    "mistral-5-nano": ModelSpec(
        name="mistral-5-nano",
        arch_note=(
            "对照组 · Shortcut Latent MoE 512E-Top10 | 72L 级稀疏结构 | "
            "32 DeltaProduct + 8 Sparse MQA (无 PLE/Engram 查表)"
        ),
        is_moe=True,
        core_params_b=95.2,
        active_params_b=6.7,
        ple_params_b=0.0,
        vision_params_b=0.0,
        mtp_params_b=0.0,
        hidden_size=4096,
        vocab_size=262144,
        n_attn_layers=8,
        n_linear_layers=32,
        n_kv_heads=1,
        attn_head_dim=256,
        sparse_select_k=2048,
        dn_n_qk_heads=16,
        dn_n_v_heads=32,
        dn_head_dim=128,
        dn_conv_kernel=4,
        ple_active_read_kb=0.0,
        spec_confidence="reference_comparison",
    ),
}


@dataclass
class EstimateResult:
    model: str
    quant: str
    kv_quant: str
    ple_quant: str
    lazy_ple: bool
    ctx_len: int
    n_batch: int
    core_weights_gb: float
    ple_total_gb: float
    ple_resident_gb: float
    ple_ssd_mmap_gb: float
    vision_gb: float
    mtp_head_gb: float
    kv_cache_gb: float
    deltanet_state_gb: float
    activation_scratch_gb: float
    resident_total_gb: float
    disk_footprint_gb: float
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
    lazy_ple: bool,
    ple_hot_cache_pct: float,
    include_vision: bool,
    include_mtp: bool,
    vram_gb: Optional[float],
    cpu_bw_gb_s: float,
    cpu_efficiency: float,
    ssd_bw_gb_s: float,
) -> EstimateResult:
    bpw = QUANT_BPW[quant]
    ple_bpw = QUANT_BPW[ple_quant]
    kv_bpe = KV_BYTES[kv_quant]

    core_weights_bytes = spec.core_params_b * 1e9 * (bpw / 8.0)
    ple_total_bytes = spec.ple_params_b * 1e9 * (ple_bpw / 8.0)

    # --lazy-ple 模拟 llama.cpp --lazy-mode auto：绝大部分 PLE 静态查表驻留 SSD 页缓存，
    # 仅留小比例高频热页 (默认 8%) 驻留常驻 RAM
    hot_frac = max(0.0, min(1.0, ple_hot_cache_pct / 100.0)) if lazy_ple else 1.0
    ple_resident_bytes = ple_total_bytes * hot_frac
    ple_ssd_mmap_bytes = ple_total_bytes - ple_resident_bytes

    vision_bytes = (spec.vision_params_b * 1e9 * (8.5 / 8.0)) if include_vision else 0.0
    mtp_bytes = (spec.mtp_params_b * 1e9 * (bpw / 8.0)) if include_mtp else 0.0

    # QSA / Sparse KV Cache 容量（历史上下文仍需存放，但 Decode 仅按 Top-K 读取）
    kv_per_tok_per_layer = 2.0 * spec.n_kv_heads * spec.attn_head_dim * kv_bpe
    kv_cache_bytes = spec.n_attn_layers * kv_per_tok_per_layer * ctx_len

    total_equiv_layers = spec.n_attn_layers + spec.n_linear_layers
    baseline_full_attn_kv_bytes = total_equiv_layers * kv_per_tok_per_layer * ctx_len
    kv_saving_pct = (
        (1.0 - kv_cache_bytes / baseline_full_attn_kv_bytes) * 100.0
        if baseline_full_attn_kv_bytes > 0 else 0.0
    )

    # Gated DeltaNet 固定 FP32 递归状态（与 ctx_len 无关！）
    recurrent_elems = spec.dn_n_v_heads * spec.dn_head_dim * spec.dn_head_dim
    conv_elems = (
        (2 * spec.dn_n_qk_heads * spec.dn_head_dim + spec.dn_n_v_heads * spec.dn_head_dim)
        * max(0, spec.dn_conv_kernel - 1)
    )
    deltanet_state_bytes = spec.n_linear_layers * (recurrent_elems + conv_elems) * 4.0

    # 激活缓冲（GGML 运行时 + 末位 logits + batch hidden scratch）
    logits_buf = 1.0 * spec.vocab_size * 4.0
    hidden_buf = n_batch * spec.hidden_size * 16.0 * 4.0
    base_runtime = 256.0 * 1024.0 * 1024.0
    activation_scratch_bytes = base_runtime + logits_buf + hidden_buf

    resident_total_bytes = (
        core_weights_bytes
        + ple_resident_bytes
        + vision_bytes
        + mtp_bytes
        + kv_cache_bytes
        + deltanet_state_bytes
        + activation_scratch_bytes
    )
    disk_footprint_bytes = core_weights_bytes + ple_total_bytes + vision_bytes + mtp_bytes

    # 单 Token Decode 实际访存字节（MoE 按激活参数计算！）
    active_weights_read = spec.active_params_b * 1e9 * (bpw / 8.0)
    ple_read = spec.ple_active_read_kb * 1024.0
    eff_read_ctx = ctx_len if spec.sparse_select_k is None else min(ctx_len, spec.sparse_select_k)
    kv_read = spec.n_attn_layers * kv_per_tok_per_layer * eff_read_ctx
    state_rw = 2.0 * deltanet_state_bytes

    total_read_bytes = active_weights_read + ple_read + kv_read + state_rw
    eff_bw = bw_gb_s * efficiency * 1e9

    if lazy_ple and ple_read > 0.0:
        t_mem = (active_weights_read + kv_read + state_rw + ple_read * hot_frac) / eff_bw
        # 假设约 20% 哈希命中冷页触发 NVMe 读，其余走页缓存命中
        t_ssd = (ple_read * (1.0 - hot_frac) * 0.20) / max(ssd_bw_gb_s * 1e9, 1e6)
        decode_tps_ceiling = 1.0 / max(t_mem + t_ssd, 1e-9)
    else:
        decode_tps_ceiling = eff_bw / total_read_bytes if total_read_bytes > 0 else 0.0

    # VRAM + RAM + SSD 三级卸载估算
    offload_mode = "lazy-ple-mmap" if (lazy_ple and ple_ssd_mmap_bytes > 0) else "full-device"
    vram_used_bytes = resident_total_bytes
    ram_offload_bytes = 0.0
    blended_tps = decode_tps_ceiling

    if vram_gb is not None:
        vram_budget = vram_gb * (1024.0 ** 3)
        fixed_hot = activation_scratch_bytes + kv_cache_bytes + deltanet_state_bytes + vision_bytes
        if resident_total_bytes <= vram_budget:
            offload_mode = "vram+lazy-ple" if (lazy_ple and ple_ssd_mmap_bytes > 0) else "all-in-vram"
            vram_used_bytes = resident_total_bytes
            ram_offload_bytes = 0.0
        elif fixed_hot >= vram_budget:
            offload_mode = "oom-even-kv"
            vram_used_bytes = vram_budget
            ram_offload_bytes = resident_total_bytes - vram_budget
            blended_tps = (cpu_bw_gb_s * cpu_efficiency * 1e9) / total_read_bytes
        else:
            core_budget = vram_budget - fixed_hot
            if core_weights_bytes + mtp_bytes <= core_budget:
                offload_mode = "core-vram+ple-host"
                vram_used_bytes = fixed_hot + core_weights_bytes + mtp_bytes
                ram_offload_bytes = ple_resident_bytes
                t_gpu = (active_weights_read + kv_read + state_rw) / eff_bw
                t_cpu = (ple_read * hot_frac) / (cpu_bw_gb_s * cpu_efficiency * 1e9)
                t_ssd = (
                    (ple_read * (1.0 - hot_frac) * 0.20) / max(ssd_bw_gb_s * 1e9, 1e6)
                    if lazy_ple else 0.0
                )
                blended_tps = 1.0 / max(t_gpu + t_cpu + t_ssd, 1e-9)
            else:
                offload_mode = "hybrid-moe-cpu"
                gpu_ratio = max(0.0, min(1.0, core_budget / (core_weights_bytes + mtp_bytes)))
                vram_used_bytes = fixed_hot + (core_weights_bytes + mtp_bytes) * gpu_ratio
                ram_offload_bytes = (
                    ple_resident_bytes + (core_weights_bytes + mtp_bytes) * (1.0 - gpu_ratio)
                )
                # 注意力与共享专家优先留 VRAM
                gpu_active_frac = min(1.0, gpu_ratio + 0.14)
                gpu_bytes = active_weights_read * gpu_active_frac + kv_read + state_rw
                cpu_bytes = active_weights_read * (1.0 - gpu_active_frac) + ple_read * hot_frac
                t_gpu = gpu_bytes / eff_bw
                t_cpu = cpu_bytes / (cpu_bw_gb_s * cpu_efficiency * 1e9)
                t_ssd = (
                    (ple_read * (1.0 - hot_frac) * 0.20) / max(ssd_bw_gb_s * 1e9, 1e6)
                    if lazy_ple else 0.0
                )
                blended_tps = 1.0 / max(t_gpu + t_cpu + t_ssd, 1e-9)

    return EstimateResult(
        model=spec.name,
        quant=quant,
        kv_quant=kv_quant,
        ple_quant=ple_quant if spec.ple_params_b > 0 else "N/A",
        lazy_ple=lazy_ple,
        ctx_len=ctx_len,
        n_batch=n_batch,
        core_weights_gb=round(bytes_to_gb(core_weights_bytes), 3),
        ple_total_gb=round(bytes_to_gb(ple_total_bytes), 3),
        ple_resident_gb=round(bytes_to_gb(ple_resident_bytes), 3),
        ple_ssd_mmap_gb=round(bytes_to_gb(ple_ssd_mmap_bytes), 3),
        vision_gb=round(bytes_to_gb(vision_bytes), 3),
        mtp_head_gb=round(bytes_to_gb(mtp_bytes), 3),
        kv_cache_gb=round(bytes_to_gb(kv_cache_bytes), 3),
        deltanet_state_gb=round(bytes_to_gb(deltanet_state_bytes), 3),
        activation_scratch_gb=round(bytes_to_gb(activation_scratch_bytes), 3),
        resident_total_gb=round(bytes_to_gb(resident_total_bytes), 3),
        disk_footprint_gb=round(bytes_to_gb(disk_footprint_bytes), 3),
        baseline_full_attn_kv_gb=round(bytes_to_gb(baseline_full_attn_kv_bytes), 3),
        kv_saving_pct=round(kv_saving_pct, 1),
        active_read_mb_per_tok=round(total_read_bytes / (1024.0 ** 2), 2),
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
            f"{'Model':<18} {'Quant':<9} {'Core':>6} {'PLE常驻':>7} {'PLE_SSD':>7} "
            f"{'KV':>6} {'State':>6} {'常驻总':>6} {'Mode':<18} {'VRAM':>6} {'RAM':>6} {'TPS*':>6}"
        )
    else:
        header = (
            f"{'Model':<18} {'Quant':<9} {'Core':>6} {'PLE常驻':>7} {'PLE_SSD':>7} "
            f"{'KV':>6} {'State':>6} {'常驻总':>6} {'KV省':>6} {'Rd/Tok':>8} {'TPS上限':>7}"
        )
    print(header)
    print("-" * len(header))
    for r in results:
        if has_vram_split:
            print(
                f"{r.model:<18} {r.quant:<9} {r.core_weights_gb:>5.2f}G {r.ple_resident_gb:>6.2f}G "
                f"{r.ple_ssd_mmap_gb:>6.2f}G {r.kv_cache_gb:>5.2f}G {r.deltanet_state_gb:>5.2f}G "
                f"{r.resident_total_gb:>5.2f}G {r.offload_mode:<18} {r.vram_used_gb:>5.2f}G "
                f"{r.ram_offload_gb:>5.2f}G {r.blended_tps_ceiling:>6.1f}"
            )
        else:
            print(
                f"{r.model:<18} {r.quant:<9} {r.core_weights_gb:>5.2f}G {r.ple_resident_gb:>6.2f}G "
                f"{r.ple_ssd_mmap_gb:>6.2f}G {r.kv_cache_gb:>5.2f}G {r.deltanet_state_gb:>5.2f}G "
                f"{r.resident_total_gb:>5.2f}G {r.kv_saving_pct:>5.1f}% {r.active_read_mb_per_tok:>6.0f}MB "
                f"{r.decode_tps_ceiling:>7.1f}"
            )


def main() -> int:
    parser = argparse.ArgumentParser(description="Qwen4-First 端侧内存与 Decode TPS 精算器")
    parser.add_argument("--model", choices=sorted(MODEL_PRESETS.keys()), default="qwen4-35b-a3b")
    parser.add_argument("--compare-all", action="store_true", help="对比全部内置预设")
    parser.add_argument("--compare-quants", action="store_true", help="对比全部量化档位")
    parser.add_argument("--quant", choices=list(QUANT_BPW.keys()), default="Q4_K_M")
    parser.add_argument("--kv-quant", choices=list(KV_BYTES.keys()), default="Q8_0")
    parser.add_argument("--ple-quant", choices=list(QUANT_BPW.keys()), default="UD-IQ4_XS")
    parser.add_argument("--lazy-ple", action="store_true",
                        help="模拟 llama.cpp --lazy-mode auto（将冷 PLE 停放在 SSD mmap）")
    parser.add_argument("--ple-hot-pct", type=float, default=8.0,
                        help="--lazy-ple 模式下驻留常驻 RAM 的热页比例百分比（默认 8%%）")
    parser.add_argument("--include-vision", action="store_true", help="计入 Vision Tower (--mmproj)")
    parser.add_argument("--include-mtp", action="store_true", help="计入 MTP 投机解码头")
    parser.add_argument("--ctx", type=int, default=32768, help="上下文长度 Token 数")
    parser.add_argument("--batch", type=int, default=512, help="Prefill batch 大小")
    parser.add_argument("--bw", type=float, default=1008.0, help="主设备带宽 GB/s (RTX4090≈1008, M4Pro≈273)")
    parser.add_argument("--eff", type=float, default=0.76, help="主设备带宽利用率")
    parser.add_argument("--vram-gb", type=float, default=None, help="可用显存 GiB（启用三级卸载估算）")
    parser.add_argument("--cpu-bw", type=float, default=80.0, help="主机 DDR5/DDR4 带宽 GB/s")
    parser.add_argument("--cpu-eff", type=float, default=0.62, help="主机内存带宽利用率")
    parser.add_argument("--ssd-bw", type=float, default=3.5, help="NVMe SSD 有效吞吐 GB/s（估算冷 PLE 读）")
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
                    lazy_ple=args.lazy_ple,
                    ple_hot_cache_pct=args.ple_hot_pct,
                    include_vision=args.include_vision,
                    include_mtp=args.include_mtp,
                    vram_gb=args.vram_gb,
                    cpu_bw_gb_s=args.cpu_bw,
                    cpu_efficiency=args.cpu_eff,
                    ssd_bw_gb_s=args.ssd_bw,
                )
            )

    if args.json:
        print(json.dumps([asdict(r) for r in results], ensure_ascii=False, indent=2))
        return 0

    print(
        f"\n[EdgeLLM-Pro MemEstimator] ctx={args.ctx}, kv={args.kv_quant}, "
        f"lazy_ple={args.lazy_ple}, bw={args.bw:.1f} GB/s (eff={args.eff:.2f})"
        + (f", vram={args.vram_gb:.1f}G, cpu_bw={args.cpu_bw:.1f} GB/s" if args.vram_gb is not None else "")
    )
    print_table(results, has_vram_split=args.vram_gb is not None)
    print("\n说明：")
    print("  1. 全部容量单位为 GiB (1024^3 B)；State 为 Gated DeltaNet FP32 固定状态，不随 ctx 增长。")
    print("  2. --lazy-ple 模拟 llama.cpp --lazy-mode auto：冷 PLE 驻留 SSD mmap，不占满常驻 RAM/VRAM。")
    print("  3. qwen4-compact-est 为前瞻参考规格（官方紧凑型 Qwen4 变体尚未在首波发布）。")
    if not args.compare_all and len(results) == 1:
        spec = MODEL_PRESETS[args.model]
        print(f"  4. 架构备注: {spec.arch_note} | 置信度: {spec.spec_confidence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

### 在 8 GB VMware 里立刻试跑

```bash
python3 tools/mem_estimator.py --compare-all --ctx 32768 --quant Q4_K_M --lazy-ple
python3 tools/mem_estimator.py --model qwen4-35b-a3b --quant UD-IQ4_XS --kv-quant Q8_0 \
  --ctx 65536 --bw 1008 --vram-gb 24 --cpu-bw 80 --lazy-ple --include-mtp
```

---

## 3. 完整脚本：`tools/prepare_qwen4_gguf.sh`

新建 `edgellm-runtime-pro/tools/prepare_qwen4_gguf.sh` 并赋予执行权限（`chmod +x tools/prepare_qwen4_gguf.sh`）。该脚本提供：
- 从 ModelScope / Hugging Face 下载 `Qwen4-35B-A3B` GGUF 与可选 `--mmproj` 视觉塔；
- 基于 `llama-imatrix` + `llama-quantize` 对中文电力规约语料做加权量化；
- 一键生成或直接启动 `llama-server`，默认集成 **`--lazy-mode auto`（PLE SSD `mmap`）+ `--spec-type draft-mtp`（MTP 投机解码）+ `--mmproj`（可选多模态）**。

```bash
#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# EdgeLLM-Runtime Pro · Qwen4-35B-A3B GGUF 准备、量化与懒加载/MTP 启动脚本
#
# 子命令示例：
#   ./tools/prepare_qwen4_gguf.sh pull          UD-IQ4_XS modelscope
#   ./tools/prepare_qwen4_gguf.sh pull-mmproj   modelscope
#   ./tools/prepare_qwen4_gguf.sh quant         models/qwen4-35b-a3b-bf16.gguf data/calib_zh.txt Q4_K_M
#   ./tools/prepare_qwen4_gguf.sh serve-qwen4   models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-IQ4_XS.gguf
#   ./tools/prepare_qwen4_gguf.sh serve-qwen4-9b models/qwen4-9b-community/Qwen4-9b-Q4_K_M.gguf
#   DRY_RUN=0 MMPROJ=models/qwen4-35b-a3b/mmproj-F16.gguf \
#     ./tools/prepare_qwen4_gguf.sh serve-qwen4 models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf
# ==============================================================================

CMD="${1:-help}"
MODEL_DIR="${MODEL_DIR:-models/qwen4-35b-a3b}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-third_party/llama.cpp/build/bin}"

mkdir -p "${MODEL_DIR}"

resolve_qwen4_repo() {
  local source_site="$1"
  case "${source_site}" in
    modelscope) echo "${REPO:-unsloth/Qwen4-35B-A3B-GGUF}" ;;
    hf)         echo "${REPO:-unsloth/Qwen4-35B-A3B-GGUF}" ;;
    *)
      echo "未知源站: ${source_site}（仅支持 modelscope 或 hf）" >&2
      exit 2
      ;;
  esac
}

cmd_pull() {
  local quant="${1:-UD-IQ4_XS}"
  local source_site="${2:-modelscope}"
  local repo
  repo="$(resolve_qwen4_repo "${source_site}")"

  echo "[pull] source=${source_site} repo=${repo} pattern=*${quant}*.gguf -> ${MODEL_DIR}/"
  if [[ "${source_site}" == "modelscope" ]]; then
    if ! command -v modelscope >/dev/null 2>&1; then
      echo "提示: 请先执行 pip install -U modelscope" >&2
      exit 1
    fi
    modelscope download --model "${repo}" \
      --include "*${quant}*.gguf" \
      --local_dir "${MODEL_DIR}"
  else
    if ! command -v huggingface-cli >/dev/null 2>&1; then
      echo "提示: 请先执行 pip install -U 'huggingface_hub[cli]'" >&2
      exit 1
    fi
    huggingface-cli download "${repo}" \
      --include "*${quant}*.gguf" \
      --local_dir "${MODEL_DIR}"
  fi
  ls -lh "${MODEL_DIR}"/*.gguf || true
}

cmd_pull_mmproj() {
  local source_site="${1:-modelscope}"
  local repo
  repo="$(resolve_qwen4_repo "${source_site}")"

  echo "[pull-mmproj] 拉取 Qwen4 Vision Tower (--mmproj) -> ${MODEL_DIR}/"
  if [[ "${source_site}" == "modelscope" ]]; then
    modelscope download --model "${repo}" \
      --include "*mmproj*.gguf" \
      --local_dir "${MODEL_DIR}"
  else
    huggingface-cli download "${repo}" \
      --include "*mmproj*.gguf" \
      --local_dir "${MODEL_DIR}"
  fi
  ls -lh "${MODEL_DIR}"/*mmproj*.gguf || true
}

cmd_quant() {
  local src_fp="${1:?缺少 BF16/FP16 GGUF 输入路径}"
  local calib_txt="${2:?缺少中文/规约/JSON 校准语料路径}"
  local target_quant="${3:-Q4_K_M}"
  local base_name
  base_name="$(basename "${src_fp}" .gguf)"
  local imatrix_out="${MODEL_DIR}/${base_name}.imatrix"
  local quant_out="${MODEL_DIR}/${base_name}-${target_quant}.gguf"

  local imatrix_bin="${LLAMA_BIN_DIR}/llama-imatrix"
  local quant_bin="${LLAMA_BIN_DIR}/llama-quantize"

  if [[ ! -x "${imatrix_bin}" || ! -x "${quant_bin}" ]]; then
    echo "未找到 llama-imatrix / llama-quantize，请先编译:" >&2
    echo "  cmake -S third_party/llama.cpp -B third_party/llama.cpp/build -DCMAKE_BUILD_TYPE=Release" >&2
    echo "  cmake --build third_party/llama.cpp/build --target llama-imatrix llama-quantize llama-server -j" >&2
    exit 1
  fi

  echo "[1/2] 计算重要性矩阵 -> ${imatrix_out}"
  "${imatrix_bin}" \
    -m "${src_fp}" \
    -f "${calib_txt}" \
    -o "${imatrix_out}" \
    --chunks 64 \
    -c 512 \
    -ngl 99

  echo "[2/2] 执行加权量化 (${target_quant}) -> ${quant_out}"
  "${quant_bin}" \
    --imatrix "${imatrix_out}" \
    "${src_fp}" \
    "${quant_out}" \
    "${target_quant}"

  ls -lh "${quant_out}"
}

cmd_serve_qwen4() {
  local model_path="${1:?缺少 Qwen4-35B-A3B GGUF 路径}"
  local server_bin="${LLAMA_BIN_DIR}/llama-server"
  local host="${HOST:-127.0.0.1}"
  local port="${PORT:-8080}"
  local ctx="${CTX:-65536}"
  local threads="${THREADS:-8}"
  local mmproj="${MMPROJ:-}"
  local lazy_mode="${LAZY_MODE:-auto}"
  local spec_type="${SPEC_TYPE:-draft-mtp}"

  local args=(
    -m "${model_path}"
    --host "${host}" --port "${port}"
    -c "${ctx}" -b 1024 -ub 512
    -ngl 99
    -ot "ffn_.*_exps=CPU"
    --lazy-mode "${lazy_mode}"
    --spec-type "${spec_type}"
    --flash-attn on
    -ctk q8_0 -ctv q8_0
    -t "${threads}"
    --chat-template-kwargs '{"enable_thinking":true}'
  )
  if [[ -n "${mmproj}" ]]; then
    args+=(--mmproj "${mmproj}")
  fi

  echo "[serve-qwen4] 推荐 24GB VRAM + 32~64GB RAM + NVMe SSD 部署预设"
  echo "  • --lazy-mode ${lazy_mode}     : 将 ~20.5B PLE/Engram 查表停放在 SSD mmap，节省常驻内存"
  echo "  • --spec-type ${spec_type} : 启用 Qwen4 原生 MTP 多 Token 投机解码"
  echo "  • -ot \"ffn_.*_exps=CPU\"       : 路由专家放 CPU 内存，QSA/DeltaNet/共享专家驻留 GPU"
  if [[ -n "${mmproj}" ]]; then
    echo "  • --mmproj ${mmproj}          : 已挂载 Vision Tower 多模态编码器"
  fi
  echo ""
  echo "执行命令："
  printf '%q ' "${server_bin}" "${args[@]}"
  echo ""

  if [[ "${DRY_RUN:-1}" == "0" ]]; then
    exec "${server_bin}" "${args[@]}"
  else
    echo "提示: 当前为 DRY_RUN=1（仅打印）。确认权重就绪后附加 DRY_RUN=0 直接拉起。"
  fi
}

cmd_serve_qwen4_9b() {
  local model_path="${1:?缺少社区衍生 AGofficial/Qwen4-9b GGUF 路径}"
  local server_bin="${LLAMA_BIN_DIR}/llama-server"
  local host="${HOST:-127.0.0.1}"
  local port="${PORT:-8080}"
  local ctx="${CTX:-32768}"
  local threads="${THREADS:-8}"
  local mmproj="${MMPROJ:-}"
  local draft_max="${DRAFT_MAX:-2}"

  local args=(
    -m "${model_path}"
    --host "${host}" --port "${port}"
    -c "${ctx}" -b 1024 -ub 512
    -ngl 99
    --load-mode mmap
    --lazy-mode on
    -ot "per_layer_token_embd=CPU"
    --spec-type draft-mtp
    --spec-draft-n-max "${draft_max}"
    --flash-attn on
    -ctk q8_0 -ctv q8_0
    -t "${threads}"
    --chat-template-kwargs '{"enable_thinking":true}'
  )
  if [[ -n "${mmproj}" ]]; then
    args+=(--mmproj "${mmproj}")
  fi

  echo "[serve-qwen4-9b] 注意：AGofficial/Qwen4-9b 为社区零训练裁剪衍生权重，非阿里官方第一方权重"
  echo "  • 主权重约 ~3.86 GiB GGUF（可选 mmproj-F16.gguf ~0.84 GiB），亦可用于 35B-A3B 的 --model-draft"
  echo "  • --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU : 查表层按需 CPU/mmap"
  echo "  • --spec-type draft-mtp --spec-draft-n-max ${draft_max}           : 启用轻量 MTP 投机步数"
  echo ""
  echo "执行命令："
  printf '%q ' "${server_bin}" "${args[@]}"
  echo ""

  if [[ "${DRY_RUN:-1}" == "0" ]]; then
    exec "${server_bin}" "${args[@]}"
  else
    echo "提示: 当前为 DRY_RUN=1（仅打印）。确认权重就绪后附加 DRY_RUN=0 直接拉起。"
  fi
}

case "${CMD}" in
  pull)           shift; cmd_pull "$@" ;;
  pull-mmproj)    shift; cmd_pull_mmproj "$@" ;;
  quant)          shift; cmd_quant "$@" ;;
  serve-qwen4)    shift; cmd_serve_qwen4 "$@" ;;
  serve-qwen4-9b) shift; cmd_serve_qwen4_9b "$@" ;;
  *)
    cat <<'USAGE'
EdgeLLM-Runtime Pro prepare_qwen4_gguf.sh 用法:
  ./tools/prepare_qwen4_gguf.sh pull [UD-IQ4_XS|Q4_K_M] [modelscope|hf]
  ./tools/prepare_qwen4_gguf.sh pull-mmproj [modelscope|hf]
  ./tools/prepare_qwen4_gguf.sh quant <src_bf16.gguf> <calib_zh.txt> [Q4_K_M|UD-IQ4_XS]
  ./tools/prepare_qwen4_gguf.sh serve-qwen4 <qwen4_35b_a3b.gguf>    (设 DRY_RUN=0 直接拉起)
  ./tools/prepare_qwen4_gguf.sh serve-qwen4-9b <qwen4_9b_comm.gguf>  (可选社区衍生权重，非官方第一方)
USAGE
    ;;
esac
```

::: tip 关于 8 GB VMware 的磁盘与内存提示
`Qwen4-35B-A3B` 的 `UD-IQ4_XS` / `Q4_K_M` 权重文件体积约 **20–32 GB**（含 `~20.5B` PLE 表）。请**不要**强行把它下载塞进 8 GB VMware 虚拟机，而是在 **24 GB VRAM 显卡 / 大内存 Mac / 云 GPU** 上运行 `prepare_qwen4_gguf.sh`。在本地 VMware 里，我们接下来直接进入**零模型硬核核心**：**[Step 2：零依赖 C++17 `Q4_0`/`Q4_K` 反量化、AVX2/NEON 微内核与 Arena 内存池 →](/edge-ai/project/step2-simd-int4-microkernel)**！
:::
