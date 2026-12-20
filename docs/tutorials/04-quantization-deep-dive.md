# 第 04 章：模型量化核心原理与掉点急救 SOP

> **本章核心目标**：模型量化（Quantization）是端侧部署含金量最高的分水岭。本章带你从定点算术的硬件实现讲到 **KL 散度校准**、**Per-Channel 量化**，以及生产环境中百试百灵的 **“INT8 掉点五步急救 SOP”**。

---

## 一、 为什么端侧芯片离开量化就寸步难行？

将 `FP32`（32 位单精度浮点）压缩为 `INT8`（8 位有符号定点整数）甚至 `INT4`，会同时触发三重指数级红利：
1. **内存占用与带宽直降 4 ~ 8 倍**：原本 100 MB 的模型变成 25 MB（INT8），突破第 01 章讲的 DRAM 访存墙。
2. **NPU 算力吞吐翻 4 ~ 8 倍**：绝大多数端侧 NPU（如 RK3588 的 6 TOPS）标称的峰值算力**专指 `INT8` 算力**！如果跑 `FP16`，算力直接腰斩甚至只剩四分之一；如果跑 `FP32`，更是只能退回 CPU 慢慢磨。
3. **芯片发热与功耗骤降**：8-bit 整数加法器硅片面积与功耗不到 32-bit 浮点加法器的 **1/20**。

---

## 二、 线性量化的数学本质与定点移位硬件技巧

你做过电力通信遥测报文（如把浮点数电压 `220.5V` 按比例因子编码进 `int16_t` 寄存器传输），其实你早就懂量化了！

线性仿射量化在实数 $r \in [r_{\min}, r_{\max}]$ 与整数 $q \in [q_{\min}, q_{\max}]$（对于有符号 INT8 为 $[-128, 127]$）之间建立线性映射：

$$q = \text{clip}\left(\left\lfloor \frac{r}{S} \right\rceil + Z, \; q_{\min}, \; q_{\max}\right), \qquad \hat{r} = S \cdot (q - Z)$$

其中：
- **$S$（Scale，缩放步长，正浮点数）**：代表相邻两个整数刻度对应的物理实数跨度；
- **$Z$（Zero-Point，零点，整数）**：代表实数 **`0.0` 精确映射到的整数刻度**（为什么 `0.0` 必须无误差映射？因为卷积四周 Zero-Padding 补的 `0` 以及 ReLU 截断出的大量 `0`，如果有哪怕 1 个刻度的偏差，全图累加后就会产生灾难性的背景偏置噪声！）。

### 硬件内幕：NPU 内部没有浮点乘法器，怎么乘以浮点数 $S$？

在卷积层 $Y = W \cdot X$ 中，输入激活量化步长为 $S_x$，权重量化步长为 $S_w$，输出激活步长为 $S_y$。经过 `INT8 × INT8` 乘累加得到 `INT32` 累加器值 $A_{\text{int32}}$ 后，需要重缩放（Rescale）回输出的 `INT8`：

$$q_y = \text{clip}\left(\left\lfloor \frac{S_w S_x}{S_y} \cdot A_{\text{int32}} \right\rceil + Z_y\right)$$

注意组合系数 $M = \frac{S_w S_x}{S_y}$ 是一个通常在 $(0, 1)$ 之间的实数。NPU 编译器在离线编译模型时，会把 $M$ 分解为一个 **32 位定点整数乘数 $M_0$** 与一个 **右移位数 $n$**：

$$M \approx M_0 \cdot 2^{-n}$$

于是运行时硬件只需执行**一次整数乘法 + 一次算术右移指令（`>> n`）**，全程零浮点运算！

---

## 三、 校准算法实战：手写 MinMax vs KL 散度（相对熵）量化器

当激活值中存在少量极端离群点（例如 99.9% 的值都在 `[-3, 3]`，偏偏有几个噪点飙到了 `45.0`）：
- 如果傻傻地用 **`MinMax`**：刻度 $S = 45.0 / 127 \approx 0.354$，导致真正干活的 `[-3, 3]` 主体数据只分到了区区十几个整数刻度，分辨率全毁！
- **TensorRT 与各大 NPU SDK 默认的杀手锏 —— `KL 散度（Kullback-Leibler Divergence）` 截断校准**：尝试不同的截断阈值 $T$，把超过 $T$ 的长尾离群值饱和截断，寻找让量化前后概率分布信息损失（KL 散度）最小的黄金阈值 $T^*$！

```python
import numpy as np
from scipy.stats import entropy

def calibrate_kl_threshold(activations: np.ndarray, num_bins: int = 2048, target_bins: int = 128) -> float:
    """
    手写 TensorRT 同款对称 INT8 KL 散度阈值搜索算法
    activations: 收集自校准集某一层激活输出的浮点数组
    """
    abs_act = np.abs(activations).ravel()
    max_val = float(np.max(abs_act))
    if max_val == 0.0:
        return 1.0

    # 1. 构建高精度 2048 桶原始直方图
    hist, bin_edges = np.histogram(abs_act, bins=num_bins, range=(0.0, max_val))
    bin_width = max_val / num_bins

    best_kl = float("inf")
    best_threshold = max_val

    # 2. 从第 128 桶遍历至 2048 桶，寻找最优截断边界 i
    for i in range(target_bins, num_bins + 1):
        # 截断并将 > i 桶的所有离群样本累加到边界最后一桶（模拟 clip 饱和）
        ref_dist = hist[:i].astype(np.float64).copy()
        outliers_count = np.sum(hist[i:])
        ref_dist[-1] += outliers_count

        # 3. 将 i 个细桶均匀合并量化为 128 个 INT8 粗桶，再展开回 i 个桶以计算相对熵
        num_merged = i // target_bins
        if num_merged == 0:
            continue
        usable = num_merged * target_bins
        sliced = ref_dist[:usable].reshape(target_bins, num_merged)
        quant_bins = np.sum(sliced, axis=1)

        # 按原始非零桶比例还原展开分布 Q
        non_zero_mask = (sliced != 0)
        non_zero_counts = np.sum(non_zero_mask, axis=1, keepdims=True)
        expanded = np.where(
            non_zero_mask,
            quant_bins[:, None] / np.maximum(non_zero_counts, 1),
            0.0,
        ).ravel()

        candidate_Q = np.zeros_like(ref_dist)
        candidate_Q[:usable] = expanded
        if usable < i:
            rem_mask = ref_dist[usable:] != 0
            rem_cnt = np.sum(rem_mask)
            if rem_cnt > 0:
                candidate_Q[usable:] = np.where(rem_mask, np.sum(ref_dist[usable:]) / rem_cnt, 0.0)

        # 防止零概率除零并归一化计算 KL(P || Q)
        P = ref_dist + 1e-12
        Q = candidate_Q + 1e-12
        P /= np.sum(P)
        Q /= np.sum(Q)
        kl = float(entropy(P, Q))

        if kl < best_kl:
            best_kl = kl
            best_threshold = (i + 0.5) * bin_width

    return best_threshold

if __name__ == "__main__":
    # 模拟带少量极端离群点的偏态激活分布
    np.random.seed(42)
    normal_part = np.random.normal(loc=0.0, scale=1.2, size=200000)
    outliers = np.array([38.5, -42.0, 29.3])
    sample_act = np.concatenate([normal_part, outliers])

    t_minmax = np.max(np.abs(sample_act))
    t_kl = calibrate_kl_threshold(sample_act)
    print(f"MinMax 阈值: {t_minmax:.3f} (Scale={t_minmax/127:.4f})")
    print(f"KL最优 阈值: {t_kl:.3f} (Scale={t_kl/127:.4f} -> 主体分辨率提升 {t_minmax/t_kl:.1f} 倍!)")
```

---

## 四、 生产环境“INT8 掉点五步急救 SOP”速查表

当你在板端发现 INT8 模型框不准或乱输出时，**严格按以下顺序逐项打勾排查**（切忌盲目重训模型）：

1. **Step 1 · 排查前后处理通道与归一化对齐**：确认板端 C++ 喂进去的是 `RGB` 还是 `BGR`？均值方差是不是在芯片工具链 `config` 里配了一次，你在 C++ 代码里又重复除了一次 `255.0`？（实务中占掉点原因的 **60% 以上**！）
2. **Step 2 · 检查权重 Per-Channel 与校准方法**：确保权重开启 `Per-Channel` 量化；校准集图片不少于 200 张真实场景图，校准策略从 `minmax` 切换为 `kl_divergence` 或 `mse`。
3. **Step 3 · 截断后处理子图**：把模型尾部的 `Sigmoid` / `Softmax` / `DFL` / 坐标解码指数运算移出 NPU，改在 C++ 后处理对高置信度候选框用 `FP32` 计算。
4. **Step 4 · 逐层余弦相似度扫描 + 混合精度（详见 [实战项目 P2](/projects/p2-quantization-rescue)）**：找出余弦相似度跌破 `0.98` 的那 2~4 个罪魁祸首层，单独指定为 `FP16`。
5. **Step 5 · QAT 量化感知微调**：针对 `INT4` 或结构极紧凑的轻量网，加载预训练权重开启 `torch.ao.quantization` / `pytorch-quantization` 插入 QDQ 伪量化节点微调 5~10 个 Epoch。
