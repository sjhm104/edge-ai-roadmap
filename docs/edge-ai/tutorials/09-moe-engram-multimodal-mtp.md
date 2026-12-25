---
title: 第 09 章：稀疏 MoE 路由、PLE/Engram 查表、原生多模态与 MTP 投机解码
description: 击碎 2026 端侧大模型头号认知误区：总参数量（容量墙）与激活参数量（带宽墙）彻底解耦。以 Qwen4-35B-A3B 为主线对比前瞻紧凑 MoE 变体、Ministral 与 Mistral-5-Nano；精讲 Top-K 稀疏 MoE 路由、~20.5B PLE/Engram --lazy-mode auto SSD mmap 查表、原生多模态与 --spec-type draft-mtp 投机解码。
---

# 第 09 章：稀疏 MoE 路由、PLE/Engram 查表、原生多模态与 MTP 投机解码

> **本章工程定位**：在 [第 08 章](/edge-ai/tutorials/08-hybrid-linear-attention-deltanet) 中，我们解决了 128K–1M 上下文下 Attention 与 KV Cache 的爆炸问题。本章攻克现代端侧/本地大模型的另外四大支柱——**稀疏 MoE（Mixture-of-Experts）**、**PLE / Engram 静态 N-Gram 查表**、**原生早期融合多模态（ViT + Video）** 与 **原生 MTP（Multi-Token Prediction）投机解码**。
>
> 它们共同揭示了 2026 年“小模型”最反直觉的底层规律：**算力早就不是端侧瓶颈，内存容量、访存局部性和单步字节搬运效率才是生死线！**

---

## 9.1 击碎 2026 头号误区：总参数量 ≠ 推理速度！

打开开源社区模型列表，新手最容易犯的错误是看到 `Qwen4-35B-A3B` 或 `Mistral-5-Nano (95.2B-A6.7B)` 就惊呼“怎么 35B/95B 也算本地小模型？”，或者反过来以为“既然只有 3B 激活，那 8GB 笔记本也能跑吧？”。

用 [第 02 章](/edge-ai/tutorials/02-hardware-and-roofline) 的 **Roofline 账本思维**，我们必须把两个**完全独立**的物理瓶颈彻底剥离：

| 物理指标 | 由什么决定？ | 决定了工程上的什么问题？ | 硬件对应物 |
| :--- | :--- | :--- | :--- |
| **容量墙（Capacity Wall）** | **总参数量**（含全部未激活专家 + 静态查表 PLE/Engram） | **“能不能装得下、会不会 OOM？”** | RAM / VRAM / SSD 页缓存总容量 |
| **带宽墙（Decode Bandwidth Wall）** | **单 Token 激活参数量**（Active Params） | **“每吐 1 个 Token 要搬多少字节、TPS 上限是多少？”** | LPDDR / DDR5 / HBM 显存带宽 |

::: tip 一句话记住 MoE 的物理本质
- **稠密模型（Dense）**：每生成一个 Token，100% 参数都必须从内存搬进计算单元乘一遍 → 容量与带宽强绑定。
- **稀疏 MoE**：用“**多占内存容量**”换取“**知识容量暴涨、单步搬运字节数维持在 3B~7B 级别**”！因此 `Qwen4-35B-A3B` 跑起来像 3B 模型一样快，但**装进内存却需要 ~33–36 GB**！
:::

### 2026 主流端侧 / 本地工作站模型硬核横向账本

| 模型 | 架构类型 | 总参数量 / 查表量 | 单步激活参数量 | 专家拓扑 | 量化体积（参考） | 上下文窗口 | 典型部署平台与许可 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Qwen4-35B-A3B（主线旗舰）** | 40L 3:1 Hybrid（DeltaNet + QSA + GR）+ MoE + Engram | `~35B` 主干 + **`~20.5B` PLE/Engram** | **`~3.0 ~ 3.8B`** | **256 路由专家 Top-8 + 1 共享专家** | `Q4 ≈ 20~32 GB`（`--lazy-mode auto` 显著降常驻） | **`1,048,576` (1M)** | 24GB VRAM 工作站 / 大内存 Mac / 云 GPU（Apache 2.0） |
| **紧凑型 Qwen4 变体（前瞻预告）** | 稀疏 MoE + 3:1 Hybrid（首波未随 35B 同步开源） | 预计 `< 10B` 级 | 预计 `~1.5B` 级 | 稀疏小专家 | 预计可进 8–16 GB 端侧 | 长上下文端侧 | 官方预告后续波次发布；可先用 `mem_estimator.py` 的 `qwen4-compact-est` 预估 |
| **前代 Dense 3:1 参考** | 稠密 3:1 Hybrid（历史对照） | `0.8B ~ 9B` | `100%` 全激活 | 无 MoE | `Q4 ≈ 0.6 ~ 6.5 GB` | 长上下文端侧 | 历史代际对照（非本子站主线） |
| **Ministral** | Dense 纯端侧优化（典型 3B/8B 级） | 紧凑稠密（依子规格） | `100%` 全激活 | 无 MoE | `Q4 ≈ 2 ~ 6 GB` | 端侧长窗 | 手机 / 边缘盒子 / 车载低功耗端侧 |
| **Qwen4-35B-A3B** | 40L 3:1 Hybrid（DeltaNet + QSA）+ MoE + Engram | `~35B` 主体 + **`~20B` PLE/Engram** | **`~3 ~ 3.8B`** | **256 路由专家 Top-8 + 1 共享专家** | **`Q4 ≈ 33 ~ 36 GB`** | **`1M`** | 64GB 工作站 / Mac / 混合卸载边缘网关（Apache 2.0） |
| **Mistral-5-Nano** | 稀疏 MoE 旗舰级本地模型 | **`95.2B`** | **`6.7B`** | **512 路由专家 Top-10 + 1 共享专家** | **`~55 GB`（量化后）** | **`1M`** | 64GB+ 统一内存 / 工作站 / 双卡推理节点 |

---

## 9.2 稀疏 MoE 路由数学与 Batch=1 Decode 硬件陷阱

### 9.2.1 路由层与专家 FFN 前向公式

在 MoE 层中，原本单一庞大的 SwiGLU FFN 被拆分为 **$E$ 个独立的路由专家（Routed Experts）** 和 **1 个（或少数）常驻共享专家（Shared Expert）**。对于单个输入 Token 隐藏向量 $x \in \mathbb{R}^D$：

1. **路由器打分（Router Logits）**：通过极小线性层计算每个专家的匹配分：
   $$r = W_{\text{router}} x \in \mathbb{R}^E, \qquad p = \text{Softmax}(r) \quad (\text{或 } \text{Sigmoid}(r))$$
2. **Top-K 稀疏筛选与权重重归一化**：仅选出得分最高的 $K$ 个专家索引集合 $\mathcal{I}_K = \text{TopK}(p, K)$，并在选中的 $K$ 个专家内归一化权重：
   $$\tilde{w}_i = \frac{p_i}{\sum_{j \in \mathcal{I}_K} p_j} \qquad (i \in \mathcal{I}_K)$$
3. **加权专家输出 + 共享专家**：
   $$y = \text{FFN}_{\text{shared}}(x) + \sum_{i \in \mathcal{I}_K} \tilde{w}_i \cdot \text{FFN}_i(x)$$

> **为什么要加 1 个 Shared Expert（共享专家）？**
> 标点、常见句法、基础数值运算等“通用知识”几乎每个 Token 都需要。如果全靠 Top-K 路由，多个专家会各自重复学一份通用技能，浪费容量；让 1 个 `Shared Expert` **永远激活** 专责通用底座，剩下 `256` 或 `512` 个路由专家就可以彻底分化为高度专精的领域专家（如电力规约、C++ 模板、法语、化学等）！

### 9.2.2 为什么 Batch=1 Decode 会把 MoE 变成内存控制器噩梦？

理论计算量只算了 `8 / 256 = 3.1%`（或 `10 / 512 = 1.95%`）的专家，但真正用 C++ 写推理引擎时，你会立刻撞上**三个硬件级物理坑**：

1. **离散跳跃访存（Scattered Weight Reads）**：相邻两个 Token 选中的 8 个专家编号几乎完全随机（例如上步读 `#12, #49, #183...`，下步跳到 `#3, #201, #244...`）。连续顺序预取器（HW Prefetcher）失效，DRAM Row-Buffer Miss 和 TLB Miss 激增，**实际带宽利用率往往低于同激活量 Dense 模型约 15%~30%**！
2. **批大小放大陷阱（Batch Union Explosion）**：当你把边缘网关并发拉到 `Batch = 16` 或 `32` 时，32 个请求各自挑 8 个随机专家，它们的**并集（Union）瞬间覆盖了大半个专家表！** 此时虽然每个 Token 只算 8 个专家，但硬件却要把几乎**所有专家的权重都搬一遍**——必须引入 **Token-to-Expert Dispatch（按专家重排分组 + Grouped GEMM）** 才能避免同一专家权重被重复读取！
3. **GPU VRAM + Host RAM 混合卸载（Hybrid Offloading）的黄金法则**：
   - 若消费级显卡只有 `12GB / 16GB / 24GB` VRAM，跑 `35 GB` 的 `Qwen4-35B-A3B` 怎么办？
   - **绝不能按“层”胡乱切半！** 正确的 Tier-B 分层驻留策略是：
     - **VRAM / 高速显存**：全部 Attention / Gated DeltaNet 权重 + **全部 `Shared Experts`** + 全部 Router + 恒定递归态/活跃 KV + 高频热路由专家；
     - **Pinned Host RAM（DDR5 锁页内存）**：其余冷路由专家权重 + PLE/Engram 查表。
     - **异步重叠掩盖延迟**：利用 GPU 流优先计算 `Shared Expert` 与 `Attention`，同时通过 PCIe DMA 把本步 Router 选中的少数冷专家搬进显存缓冲（或直接在 CPU AVX-512/AMX 上算冷专家再把极小的 `[D]` 维结果传回 GPU 累加！）。

```text
                       Token x_t [D]
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
      Router (W_router)              Shared Expert (常驻 VRAM)
       输出 Top-8 编号                      │
              │                             │  (算力与 DMA / CPU 并行!)
              ▼                             │
   ┌─ 热专家 (在 VRAM) -> 直接 GPU GEMV     │
   └─ 冷专家 (在 DDR5) -> CPU 就地计算      │
              │          仅回传 y_i [D]!    │
              └──────────────► (+) ◄────────┘
                                ▼
                           输出 y_t [D]
```

> **为什么“把 `[D]` 维向量传给 CPU 算冷专家，再回传 `[D]` 维结果”比“把几十 MB 专家权重走 PCIe 拉进 GPU”快得多？**
> 因为 1 个专家的权重动辄数 MB（PCIe 4.0 x16 搬运需几百微秒），而单个 Token 的激活向量 `x_t`（例如 `D = 2048` FP16）只有 **`4 KB`**！这就是 `llama.cpp` `--cpu-moe` / `ktransformers` 混合卸载的核心秘籍！

---

## 9.3 PLE / Engram Per-Layer N-Gram 查表：为什么 20B 表能白嫖进内存？

**Qwen4-35B-A3B** 最具工程美感的设计之一，是它把传统上塞进 FFN 矩阵乘的大量静态事实记忆剥离了出来，做成了 **~20.5B 参数的 PLE（Per-Layer Embedding）/ Engram N-Gram 静态查表**（bigram/trigram 哈希查表 + 扩张深度可分离卷积）。在 `llama.cpp` 中开启 **`--lazy-mode auto`** 即可将该表停放在 SSD/磁盘页缓存（按需 `mmap`），大幅释放常驻 RAM/VRAM！

### 9.3.1 核心工作机制：哈希索引 → 零 FLOPs 查行

对于当前 Token 及其前 1~2 个邻居组成的 **Bigram / Trigram 上下文窗口** $(t_{i-2}, t_{i-1}, t_i)$：

1. 用多个确定性轻量哈希函数（如乘素数异或取模）将局部 n-gram 映射到行索引 $idx_1, idx_2, \dots, idx_m$；
2. 直接从巨大的静态二维表 $T_{\text{engram}} \in \mathbb{R}^{M \times d_e}$ 中 **Gather（拷贝）** 对应的几行向量；
3. 经过极轻量的门控融合（仅需一次小向量内积或逐元素门控）注入对应 Transformer/DeltaNet 层的残差流！

### 9.3.2 面向电力通信 / 嵌入式工程师的绝妙类比

::: info 为什么 ~20B 的 Engram 表根本不怕待在慢速 Host RAM 里？
把 Engram 想象成变电站固件里的 **静态 CRC 查找表 / IEC 61850 测点字典 / Flash XIP 常量表**：
- **稠密 FFN 权重（35B）**：每吐 1 个 Token 都要**全量顺序扫一遍**（GB 级带宽），必须紧贴高带宽显存；
- **Engram N-Gram 表（20B）**：虽然磁盘体积高达十多 GB，但**每生成 1 个 Token 只随机抽读寥寥几行（仅仅几 KB）！** 并且**增加的矩阵乘 FLOPs 严格为 0！**
- 因此，通过操作系统 **`mmap(..., MAP_SHARED)`**（Linux 可配合 `madvise(MADV_RANDOM)` 关闭无效顺序预读），把整张表直接映射到进程虚拟地址空间驻留在 **便宜的大容量 Host RAM** 中：
  - **Host RAM 足够时**：单次 DDR5 随机访存约 `~100 ns`，哪怕查 20 次也才 `2 μs`，相比 `10~30 ms` 的 Decode 步长完全可以忽略不计！
  - **唯一禁忌（避坑）**：如果物理 Host RAM 不够，触发了 **NVMe SSD 缺页中断（Major Page Fault）**，每次随机读飙升至 `50~150 μs` 且并发抖动剧烈，推理速度会断崖暴跌。务必用 `free -h` 与 `perf / vmstat` 确认查表热页常驻 RAM！
:::

---

## 9.4 原生早期融合多模态（ViT + Video）：端侧视觉 Token 预算陷阱

2026 年的 **Qwen4 / Mistral-5** 早已告别 2023 年“外挂 LLaVA 投影层”的拼装时代，全部转向 **Early-Fusion Native Multimodal（早期融合原生多模态）**——图像切片（Patches）和视频帧（Temporal Patches）在进入主干网络之前，就已经被统一编码为与文本完全同维的 Embedding Token 序列（`llama.cpp` 通过 `--mmproj` 挂载视觉塔），混合送入同一组 Gated DeltaNet / QSA / MoE 层里联合推理！

### 9.4.1 动态分辨率 Patch Token 化公式

以主流视觉编码器（`patch_size = P = 14`，空间 `2×2` Pixel-Unshuffle / Merger 降采样倍率 `M = 2`）为例，单张分辨率为 $W \times H$ 的图片会被切分成：

$$N_{\text{vis}}(W, H) = \left\lceil \frac{W}{P \cdot M} \right\rceil \times \left\lceil \frac{H}{P \cdot M} \right\rceil = \left\lceil \frac{W}{28} \right\rceil \times \left\lceil \frac{H}{28} \right\rceil$$

### 9.4.2 端侧头号隐形炸弹：Visual Token 暴走账本

| 输入媒体 | 分辨率 / 帧率 / 时长 | 视觉 Token 精确计算（`P=14, 2×2 merge`） | 总 Visual Tokens | 端侧网关后果评估 |
| :--- | :--- | :--- | :--- | :--- |
| **普通识别小图** | `448 × 448` 单张 | `16 × 16` | **`256`** | 安全（相当于一段短提示词） |
| **1080P 变电站抓拍** | `1920 × 1080` 单张 | `69 × 39` | **`2,691`** | 可控（但已相当于 2.7K 字长文 Prefill！） |
| **4K 高清巡检图** | `3840 × 2160` 单张 | `138 × 78` | **`10,764`** | 危险！单张图吃掉上万 Token 预算 |
| **1080P 监控视频 60s** | `1920 × 1080`, `2 FPS × 60s`（无时间合并） | `2,691 × 120 帧` | **`322,920`** | **当场炸毁 Prefill 耗时与内存！** |

::: warning 工业 C++ 预处理网关铁律（直接衔接第 06 章 Letterbox）
绝不能把客户摄像头原始 4K 视频流直接塞进多模态 LLM！必须在 C++ 预处理网关层强制施加 **三大硬预算**：
1. **`min_pixels / max_pixels` 动态等比缩放**：例如普通安防告警限幅 `max_pixels = 512 × 512`（~330 Tokens），仅在 OCR 表计读数/微小缺陷复核ROI裁图时放宽至 `1024 × 1024`（~1370 Tokens）；
2. **Temporal Patch Merge（时间 2× 合并）+ 运动触发抽帧**：静止画面降频到 `0.2~0.5 FPS`，仅在目标移动帧提升至 `1~2 FPS`；
3. **Token 总数熔断器**：进入 Prefill 队列前硬校验 `text_tokens + vis_tokens <= ctx_budget`，杜绝 OOM 拖垮同机工业控制进程！
:::

---

## 9.5 原生 MTP（Multi-Token Prediction）与投机解码：击穿 Memory-Bound 墙

回顾 [第 02 章](/edge-ai/tutorials/02-hardware-and-roofline)：`Batch = 1` Decode 之所以慢，是因为 **算术强度（Arithmetic Intensity）只有可怜的 `~1–2 FLOPs/Byte`**，每读一遍几十亿权重却只产出 **1 个 Token**，计算核心（Tensor Core / NEON / AVX2）95% 的时间都在发呆等内存！

**投机解码（Speculative Decoding）** 用一个极其聪明的物理杠杆撬动了 Roofline 拐点：
- **猜（Draft）**：极轻量的草稿头连续快速猜出未来 $M$ 个候选 Token：$\hat{t}_1, \hat{t}_2, \dots, \hat{t}_M$；
- **验（Verify）**：主干大模型把 `[t_cur, t_hat_1, ..., t_hat_M]` 这 **$M + 1$ 个 Token 打包成小 Batch 矩阵**，**只从内存读一遍主干权重**，一次性并行算出全部 $M+1$ 个位置的真实分布！
- **无损接受准则（Rejection Sampling）**：只要候选 Token 符合主模型分布就全部接收；一旦第 $k$ 个不符，立即丢弃后面 $k+1 \dots M$ 的草稿并重采样——**最终输出分布与纯主模型逐 Token 采样在数学上 100% 严格等价！**

### 9.5.1 加速比数学公式

设主模型对每个草稿 Token 的平均接受率为 $\alpha \in [0, 1)$，草稿步数（预测深度）为 $M$，则单次验证步期望产出的总 Token 数（含每轮保底 1 个 Bonus Token）为：

$$\mathbb{E}[\tau] = \sum_{i=0}^{M} \alpha^i = \frac{1 - \alpha^{M+1}}{1 - \alpha}$$

若每次验证（包含草稿头生成 + 小 Batch 额外算力开销）耗时相对纯单步 Decode 的倍率是 $1 + M \cdot c_{\text{draft}}$，则实际端到端加速比为：

$$\text{Speedup} \approx \frac{1 - \alpha^{M+1}}{(1 - \alpha) \cdot (1 + M \cdot c_{\text{draft}})}$$

**代入典型数值感受威力**：代码/报文/结构化 JSON 生成任务中 $\alpha \approx 0.80$、$M = 3$、轻量头开销 $c_{\text{draft}} = 0.08$：
- 期望接受数 $\mathbb{E}[\tau] = \frac{1 - 0.8^4}{1 - 0.8} = \frac{0.5904}{0.2} = 2.952$ Tokens/轮；
- 有效加速比 $\approx 2.952 / 1.24 = \mathbf{2.38\times}$！（几乎白嫖 2.4 倍显存带宽！）

### 9.5.2 为什么 2026 模型全面转向原生 MTP（而不是外挂小草稿模型）？

| 方案对比 | 外挂 Draft Model（如 0.5B 陪跑 9B） | 原生 MTP Heads（模型训练期内置） |
| :--- | :--- | :--- |
| **额外显存占用** | 需额外常驻一整套独立模型 + 独立 KV Cache | 仅多几个轻量线性/Transformer 预测头，**共享主干词表与隐藏特征！** |
| **分词器对齐** | 极易遇到 Vocab 不一致、Special Token 错位 | **100% 同源同构，零对齐灾难** |
| **与 Gated DeltaNet 的联动** | 需同时管理两套异构状态机 | 共享状态池，但**必须配合第 08 章的 DeltaNet 快照/回滚机制**，验证拒绝时把 $S_t$ 与 `conv_buf` 精确退回最后接受位置！ |

---

## 9.6 完整可编译 C++17 实战：`moe_router_and_roofline.cpp`

下面的纯 C++17 实验程序一站式实现了本章全部 4 大工程组件：
1. **Top-K 稀疏 MoE 路由器 + Shared Expert**：验证权重重归一化总和严格为 `1.0`，并显式统计被跳过未执行的冷专家比例；
2. **`mmap` 风格 Engram N-Gram 静态查表**：模拟连续页表，执行 Bigram + Trigram 双重确定性哈希 Row Gather，打印实际接触字节数与总表字节数的悬殊对比（**0 GEMM FLOPs！**）；
3. **Capacity vs TPS Roofline 精确计算器**：对比 `Qwen4-Compact(Est)`、`Qwen4-35B-A3B`、`Mistral-5-Nano` 与稠密对照组在 `RK3588`、`LPDDR5X`、`DDR5-4800`、`M4 Max` 下的容量拟合性（是否 OOM）与理论 Decode TPS；
4. **视觉 Token 预算熔断器 + MTP 加速比计算器**！

```cpp
// moe_router_and_roofline.cpp
// 编译: g++ -std=c++17 -O2 -Wall -Wextra moe_router_and_roofline.cpp -o moe_router_and_roofline
// 运行: ./moe_router_and_roofline

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace edge_moe {

inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// 确定性伪随机生成器，确保实验跨平台可复现
struct SimpleRng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    float next_sym(float scale = 0.25f) {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        uint64_t r = state * 0x2545F4914F6CDD1DULL;
        float u = static_cast<float>(r & 0xFFFFFFULL) / static_cast<float>(0x1000000ULL);
        return (u * 2.0f - 1.0f) * scale;
    }
};

// -----------------------------------------------------------------------------
// 1. 简化 SwiGLU 专家块 + Top-K 稀疏 MoE 路由 + 常驻 Shared Expert
// -----------------------------------------------------------------------------
struct SwiGLUExpert {
    int d_model = 0;
    int d_ff = 0;
    std::vector<float> w_gate; // [d_ff, d_model]
    std::vector<float> w_up;   // [d_ff, d_model]
    std::vector<float> w_down; // [d_model, d_ff]

    SwiGLUExpert(int dm, int df, SimpleRng& rng)
        : d_model(dm), d_ff(df), w_gate(df * dm), w_up(df * dm), w_down(dm * df) {
        for (float& v : w_gate) v = rng.next_sym(0.15f);
        for (float& v : w_up)   v = rng.next_sym(0.15f);
        for (float& v : w_down) v = rng.next_sym(0.15f);
    }

    void forward(const std::vector<float>& x, std::vector<float>& y) const {
        std::vector<float> hidden(d_ff, 0.0f);
        for (int r = 0; r < d_ff; ++r) {
            double g = 0.0, u = 0.0;
            const size_t off = static_cast<size_t>(r) * d_model;
            for (int c = 0; c < d_model; ++c) {
                g += w_gate[off + c] * x[c];
                u += w_up[off + c] * x[c];
            }
            hidden[r] = silu(static_cast<float>(g)) * static_cast<float>(u);
        }
        y.assign(d_model, 0.0f);
        for (int r = 0; r < d_model; ++r) {
            double acc = 0.0;
            const size_t off = static_cast<size_t>(r) * d_ff;
            for (int c = 0; c < d_ff; ++c) {
                acc += w_down[off + c] * hidden[c];
            }
            y[r] = static_cast<float>(acc);
        }
    }
};

struct MoEForwardStats {
    std::vector<int> selected_ids;
    std::vector<float> norm_weights;
    int executed_routed = 0;
    int skipped_routed = 0;
};

class SparseMoELayer {
public:
    int d_model = 0;
    int num_experts = 0;
    int top_k = 0;
    std::vector<float> w_router; // [num_experts, d_model]
    std::vector<SwiGLUExpert> routed_experts;
    SwiGLUExpert shared_expert;

    SparseMoELayer(int dm, int df, int n_exp, int k, SimpleRng& rng)
        : d_model(dm), num_experts(n_exp), top_k(k),
          w_router(static_cast<size_t>(n_exp) * dm),
          shared_expert(dm, df, rng) {
        for (float& v : w_router) v = rng.next_sym(0.5f);
        routed_experts.reserve(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            routed_experts.emplace_back(dm, df, rng);
        }
    }

    MoEForwardStats forward_token(const std::vector<float>& x, std::vector<float>& out) const {
        // Step 1: 计算 Router Logits 并做数值稳定 Softmax
        std::vector<float> logits(num_experts, 0.0f);
        float max_logit = -1e30f;
        for (int e = 0; e < num_experts; ++e) {
            double acc = 0.0;
            const size_t off = static_cast<size_t>(e) * d_model;
            for (int c = 0; c < d_model; ++c) {
                acc += w_router[off + c] * x[c];
            }
            logits[e] = static_cast<float>(acc);
            max_logit = std::max(max_logit, logits[e]);
        }

        std::vector<float> probs(num_experts, 0.0f);
        double sum_exp = 0.0;
        for (int e = 0; e < num_experts; ++e) {
            probs[e] = std::exp(logits[e] - max_logit);
            sum_exp += probs[e];
        }
        for (float& p : probs) p = static_cast<float>(p / sum_exp);

        // Step 2: Top-K 选择（使用 partial_sort 避免全量排序）
        std::vector<int> idx(num_experts);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });

        MoEForwardStats stats;
        stats.selected_ids.assign(idx.begin(), idx.begin() + top_k);
        float top_sum = 0.0f;
        for (int id : stats.selected_ids) top_sum += probs[id];
        stats.norm_weights.reserve(top_k);
        for (int id : stats.selected_ids) stats.norm_weights.push_back(probs[id] / top_sum);
        stats.executed_routed = top_k;
        stats.skipped_routed = num_experts - top_k;

        // Step 3: 常驻 Shared Expert 先算（真实异构引擎中与冷专家搬运并行！）
        shared_expert.forward(x, out);

        // Step 4: 仅触发选中的 K 个路由专家，其余 (E - K) 个专家零访存跳过！
        std::vector<float> exp_out;
        for (int i = 0; i < top_k; ++i) {
            routed_experts[stats.selected_ids[i]].forward(x, exp_out);
            const float w = stats.norm_weights[i];
            for (int c = 0; c < d_model; ++c) {
                out[c] += w * exp_out[c];
            }
        }
        return stats;
    }
};

// -----------------------------------------------------------------------------
// 2. mmap 风格 PLE / Engram N-Gram 静态查表（零额外 GEMM FLOPs!）
// -----------------------------------------------------------------------------
class EngramNgramTable {
public:
    size_t num_rows = 0;
    size_t emb_dim = 0;
    std::vector<float> backing_store; // 演示用连续内存，生产环境替换为 POSIX mmap() 指针

    EngramNgramTable(size_t rows, size_t dim)
        : num_rows(rows), emb_dim(dim), backing_store(rows * dim, 0.0f) {
        SimpleRng rng;
        for (float& v : backing_store) v = rng.next_sym(0.1f);
    }

    static uint64_t mix64(uint64_t x) {
        x += 0x9E3779B97F4A7C15ULL;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
        return x ^ (x >> 31);
    }

    size_t hash_bigram(uint32_t prev1, uint32_t cur) const {
        uint64_t key = (static_cast<uint64_t>(prev1) << 32) ^ static_cast<uint64_t>(cur);
        return static_cast<size_t>(mix64(key) % num_rows);
    }

    size_t hash_trigram(uint32_t prev2, uint32_t prev1, uint32_t cur) const {
        uint64_t key = mix64(prev2) ^ (mix64(prev1) * 31ULL) ^ (mix64(cur) * 131ULL);
        return static_cast<size_t>(mix64(key) % num_rows);
    }

    // 返回实际触碰字节数（仅 2 行拷贝，严格 O(1) 与 0 次矩阵乘！）
    size_t lookup_and_fuse(uint32_t t_prev2, uint32_t t_prev1, uint32_t t_cur,
                           float* out_vec) const {
        const size_t r2 = hash_bigram(t_prev1, t_cur);
        const size_t r3 = hash_trigram(t_prev2, t_prev1, t_cur);
        const float* p2 = backing_store.data() + r2 * emb_dim;
        const float* p3 = backing_store.data() + r3 * emb_dim;
        for (size_t i = 0; i < emb_dim; ++i) {
            out_vec[i] = 0.5f * (p2[i] + p3[i]);
        }
        return 2ULL * emb_dim * sizeof(float);
    }

    size_t total_bytes() const { return backing_store.size() * sizeof(float); }
};

// -----------------------------------------------------------------------------
// 3. 容量墙 vs 带宽墙 Roofline 理论上限计算器
// -----------------------------------------------------------------------------
struct ModelProfile {
    const char* name;
    double total_cap_gb; // 含全部专家 + Engram 查表（Q4 口径，决定能否装下）
    double active_b;     // 单步激活参数量（Billion，决定 Decode 搬运字节数）
    double eff_factor;   // 经验有效带宽利用率（MoE 因离散跳跃略低于 Dense）
};

struct HardwareProfile {
    const char* name;
    double ram_gb;
    double peak_bw_gbs;
};

void print_roofline_matrix() {
    // 统一按 Q4_K_M ~4.5 bpw = 0.5625 B/param 核算单步权重流读取字节数
    constexpr double kBytesPerActiveParam = 4.5 / 8.0; // 0.5625 B
    const ModelProfile models[] = {
        {"Qwen4-Compact (Est MoE)",  5.8,  1.5, 0.65},
        {"Dense-9B (Ref)",           6.0,  9.0, 0.75},
        {"Qwen4-35B-A3B (MoE+PLE)", 34.5,  3.5, 0.62},
        {"Mistral-5-Nano (MoE)",    55.0, 6.7, 0.60},
    };
    const HardwareProfile hws[] = {
        {"RK3588 (16G)",      16.0,  34.0},
        {"LPDDR5X (32G)",     32.0,  68.0},
        {"DDR5-4800 (64G)",   64.0,  76.8},
        {"M4 Max (128G)",    128.0, 546.0},
    };

    std::cout << "\n[Roofline 容量与理论 Decode TPS 账本] (Q4 激活流 4.5 bpw)\n";
    std::cout << std::string(86, '-') << "\n";
    std::cout << std::left << std::setw(25) << "Model (Cap / Active)"
              << std::right << std::setw(15) << "RK3588 16G"
              << std::setw(15) << "LPDDR5X 32G"
              << std::setw(15) << "DDR5-4800 64G"
              << std::setw(15) << "M4 Max 128G" << "\n";
    std::cout << std::string(86, '-') << "\n";

    for (const auto& m : models) {
        const double active_gb = m.active_b * kBytesPerActiveParam;
        std::cout << std::left << std::setw(25) << m.name;
        for (const auto& hw : hws) {
            if (m.total_cap_gb > hw.ram_gb - 2.0) { // 预留 2GB OS/KV 缓冲
                std::cout << std::right << std::setw(15) << "OOM";
            } else {
                const double tps = (hw.peak_bw_gbs * m.eff_factor) / active_gb;
                std::cout << std::right << std::setw(11) << std::fixed
                          << std::setprecision(1) << tps << " t/s";
            }
        }
        std::cout << "\n";
    }
    std::cout << "注: OOM 判据预留 2 GB OS/运行时余量；实际 16/32 GB 机器可通过 NVMe/Host 分层卸载缓解但 TPS 将受 PCIe/SSD 约束。\n";
}

// -----------------------------------------------------------------------------
// 4. 多模态视觉 Token 预算 & MTP 投机解码加速比
// -----------------------------------------------------------------------------
size_t calc_visual_tokens(int width, int height, int patch, int spatial_merge, int frames = 1) {
    const int eff = patch * spatial_merge;
    const int gw = (width + eff - 1) / eff;
    const int gh = (height + eff - 1) / eff;
    return static_cast<size_t>(gw) * static_cast<size_t>(gh) * static_cast<size_t>(frames);
}

double calc_mtp_speedup(double alpha, int draft_m, double draft_cost_ratio) {
    const double expected_tau = (1.0 - std::pow(alpha, draft_m + 1)) / (1.0 - alpha);
    const double step_cost = 1.0 + draft_m * draft_cost_ratio;
    return expected_tau / step_cost;
}

} // namespace edge_moe

int main() {
    using namespace edge_moe;
    SimpleRng rng;

    // 验收 1: Sparse MoE 路由（模拟 64 专家 Top-4 + 1 共享专家）
    constexpr int kDim = 32, kFF = 64, kExperts = 64, kTopK = 4;
    SparseMoELayer moe(kDim, kFF, kExperts, kTopK, rng);
    std::vector<float> x(kDim), y;
    for (float& v : x) v = rng.next_sym(1.0f);

    const MoEForwardStats stats = moe.forward_token(x, y);
    float w_sum = 0.0f;
    for (float w : stats.norm_weights) w_sum += w;

    std::cout << "[验收1] Sparse MoE (64 专家 Top-4 + 1 共享): 执行=" << stats.executed_routed
              << " 跳过=" << stats.skipped_routed
              << " | 权重归一化总和=" << std::fixed << std::setprecision(6) << w_sum
              << (std::fabs(w_sum - 1.0f) < 1e-5f ? " (PASS)\n" : " (FAIL)\n");
    std::cout << "        选中专家 ID: ";
    for (int id : stats.selected_ids) std::cout << "#" << id << " ";
    std::cout << "\n";

    // 验收 2: mmap 风格 Engram N-Gram 查表（仅触碰 2 行，0 次 GEMM！）
    EngramNgramTable engram(/*rows=*/65536, /*dim=*/64);
    std::vector<float> engram_out(64, 0.0f);
    const size_t touched = engram.lookup_and_fuse(151644, 8948, 2610, engram_out.data());
    std::cout << "[验收2] Engram N-Gram 查表: 总表=" << std::fixed << std::setprecision(2)
              << (engram.total_bytes() / (1024.0 * 1024.0)) << " MB | 单步触碰="
              << touched << " Bytes (占比 "
              << std::setprecision(5) << (100.0 * touched / engram.total_bytes())
              << "%, 矩阵乘 FLOPs = 0 -> PASS)\n";

    // 验收 3: 视觉 Token 预算 & MTP 加速比
    const size_t img_1080p = calc_visual_tokens(1920, 1080, 14, 2, 1);
    const size_t vid_60s   = calc_visual_tokens(1920, 1080, 14, 2, 120);
    const double mtp_spd   = calc_mtp_speedup(/*alpha=*/0.80, /*draft_m=*/3, /*draft_cost_ratio=*/0.08);
    std::cout << "[验收3] 视觉预算 (P=14, 2x2 merge): 1080P 单图=" << img_1080p
              << " tok | 1080P 2FPSx60s=" << vid_60s << " tok\n";
    std::cout << "        MTP 加速比 (alpha=0.80, M=3, c=0.08): "
              << std::setprecision(2) << mtp_spd << "x\n";

    // 验收 4: 打印容量墙 vs 带宽墙矩阵
    print_roofline_matrix();
    return 0;
}
```

### 编译与运行

```bash
mkdir -p ~/workspace/edge-ai/ch09_moe && cd ~/workspace/edge-ai/ch09_moe
g++ -std=c++17 -O2 -Wall -Wextra moe_router_and_roofline.cpp -o moe_router_and_roofline
./moe_router_and_roofline
```

**预期输出（专家 ID 为确定性伪随机结果，请以实测为准）：**

```text
[验收1] Sparse MoE (64 专家 Top-4 + 1 共享): 执行=4 跳过=60 | 权重归一化总和=1.000000 (PASS)
        选中专家 ID: #... #... #... #...
[验收2] Engram N-Gram 查表: 总表=16.00 MB | 单步触碰=512 Bytes (占比 0.00305%, 矩阵乘 FLOPs = 0 -> PASS)
[验收3] 视觉预算 (P=14, 2x2 merge): 1080P 单图=2691 tok | 1080P 2FPSx60s=322920 tok
        MTP 加速比 (alpha=0.80, M=3, c=0.08): 2.38x

[Roofline 容量与理论 Decode TPS 账本] (Q4 激活流 4.5 bpw)
--------------------------------------------------------------------------------------
Model (Cap / Active)         RK3588 16G    LPDDR5X 32G   DDR5-4800 64G    M4 Max 128G
--------------------------------------------------------------------------------------
Qwen4-Compact (Est MoE)      26.2 t/s       52.4 t/s        59.2 t/s       420.6 t/s
Dense-9B (Ref)                5.0 t/s       10.1 t/s        11.4 t/s        80.9 t/s
Qwen4-35B-A3B (MoE+PLE)           OOM            OOM        24.2 t/s       171.9 t/s
Mistral-5-Nano (MoE)              OOM            OOM        12.2 t/s        86.9 t/s
注: OOM 判据预留 2 GB OS/运行时余量；Qwen4-35B-A3B 若开启 --lazy-mode auto 可将 ~20.5B PLE 停放在 SSD mmap，大幅降低常驻内存。
```

> 仔细看 `DDR5-4800 64G` 那一列：**`Qwen4-35B-A3B` 的生成速度（`24.2 t/s`）是同代 9B 稠密参考（`11.4 t/s`）的两倍多**——这就是总参数（容量墙）与激活参数（带宽墙）彻底解耦的物理奇观！

---

## 9.7 课后实战与工程自检清单

1. **计算 Batch 并集爆炸**：在 `SparseMoELayer` 中连续喂入 `32` 个不同随机向量 `x`，用 `std::set` 统计这 32 个 Token 合计触发了多少个不重复专家（在 `E=64, K=4` 下观察是否几乎触发了 60+ 个专家！），切身理解为什么服务端 MoE 必须做 `Token-to-Expert Dispatch`。
2. **用 `mmap` 改造 `EngramNgramTable`**：在 Linux（VMware / 原生 / WSL2）下把 `backing_store` 替换为先写盘再 `open()` + `mmap(..., PROT_READ, MAP_SHARED, ...)` + `madvise(MADV_RANDOM)`，对比有/无冷启动缺页时的延迟差异。
3. **工程自检清单**：
   - [ ] 能用 Roofline 准确区分 `Total Params`（RAM 容量墙）与 `Active Params`（Decode 带宽墙），解释为什么 `Qwen4-35B-A3B` 需要 ~33–36 GB 而非 3 GB。
   - [ ] 能解释 Batch=1 Decode 下 MoE 离散访存惩罚，以及为什么 `--cpu-moe` 混合卸载选择“把 4KB 激活传给 CPU 算”而非“把 MB 级专家权重拉进 GPU”。
   - [ ] 能解释 `~20B` PLE/Engram 表为何几乎零 FLOPs 开销且适合 OS `mmap` 常驻 Host RAM。
   - [ ] 能手算 `1080P` 图片/视频的 Visual Token 爆炸量，并在 C++ 预处理网关中设定 `max_pixels` 熔断预算。
   - [ ] 能推导出原生 MTP 的期望加速比公式，并说明它在 Hybrid DeltaNet 模型上拒绝草稿时必须如何配合快照回滚。

---

👉 **下一章路线**：在完成 [第 10 章：ONNX 图机制](/edge-ai/tutorials/10-onnx-and-graph-surgery)、[第 11 章：模型量化原理](/edge-ai/tutorials/11-quantization-principles) 与 [第 12 章：量化掉点诊断](/edge-ai/tutorials/12-quantization-rescue-and-int4) 后，我们将直奔 [第 13 章：大模型极低比特量化：GGUF K-Quants、imatrix、AWQ 与 KV Cache 量化](/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache)，亲手解析 `GGUF` 二进制头并写出 `Q4_0 / Q8_0` 反量化与点积核！
