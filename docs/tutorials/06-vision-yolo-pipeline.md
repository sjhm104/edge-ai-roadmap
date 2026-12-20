---
title: 第 06 章：目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS
description: 面向 EdgeVision-GW 的视觉工程全链路指南：深入解析 RGB/BGR/NV12 图像格式、Letterbox 等比缩放与精确逆映射、YOLOv8 Anchor-Free 多尺度检测头、DFL 16-bin 分布期望解码、Pre-DFL 剪枝与完整 C++17 Class-Aware NMS 实现。
---

# 第 06 章：目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS

> **本章与旗舰项目直连**：很多初学者以为调用 `session.Run()` 跑完模型就结束了，但真实工业项目（如 **`EdgeVision-GW`**）里，**70% 的线上 Bug 和 40% 的 CPU 延迟都藏在模型之外的“前处理（Preprocess）”与“后处理（Postprocess）”中**——框偏了 5 个像素、颜色通道颠倒导致漏检、量化后 DFL 崩框、安全帽和人框互相误杀……本章把这套全链路彻底讲透写透。

```text
 摄像头/VPU (NV12 / BGR)
       │
       ▼  1. 色彩转换 (NV12/BGR -> RGB) + Letterbox 等比缩放补灰边 + /255.0 + HWC->NCHW
 ┌───────────────────────────┐
 │  YOLOv8 NPU / ORT 推理主体 │  (输入: [1, 3, 640, 640])
 └─────────────┬─────────────┘
               │ 输出 3 个尺度特征图: P3(80×80), P4(40×40), P5(20×20)
               ▼  2. Pre-DFL Logit 阈值快速剪枝 + DFL 16-bin Softmax 期望解码
               ▼  3. Class-Aware NMS（类别感知非极大值抑制）
               ▼  4. Letterbox 精确逆映射 + 边界 Clamp -> 原图像素坐标 (x1, y1, x2, y2)
```

---

## 6.1 端侧图像内存格式：`RGB`、`BGR` 与 `NV12 (YUV420SP)`

在端侧视觉网关里，像素数据在不同模块间流转时，经常在三种内存格式间切换：

### 1. `BGR` vs `RGB`（`HWC` 交错，3 Bytes/像素）
- **OpenCV `cv::imread` / `cv::VideoCapture`** 历史遗留默认输出 **`BGR` 顺序**（`[B, G, R, B, G, R, ...]`）。
- **YOLOv8 / PyTorch** 训练时使用的是 **`RGB` 顺序**，且数值归一化到 `[0.0, 1.0]`（即 `pixel / 255.0f`），排布为 **`NCHW`**。
- **常见惨案**：忘记做 `BGR -> RGB` 直接喂给模型，模型不会报错，但红色消防栓/红色安全帽会变成蓝色，mAP 莫名其妙掉 5~15 个点！

### 2. `NV12 (YUV420SP)`（视频硬解 VPU / 摄像头 ISP 工业标准，1.5 Bytes/像素）

工业摄像头与 RTSP 流经 VPU（如 RK3588 MPP / Jetson NVDEC）硬解后，输出的**不是 RGB，而是 `NV12`**。原因很简单：人眼对亮度（Y）敏感、对色度（U/V）迟钝，4 个相邻像素（2×2 块）共享一对 `(U, V)`，**总内存带宽直接比 RGB 省掉一半**！

```text
NV12 内存布局（总大小 = H * W * 3 / 2 字节）：
┌────────────────────────────────────────────────────────┐
│ Y 亮度平面（H 行 × W 列 = H*W 字节，每像素 1 字节）       │
│ Y00 Y01 Y02 Y03 ...                                    │
│ Y10 Y11 Y12 Y13 ...                                    │
├────────────────────────────────────────────────────────┤
│ UV 交错色度平面（H/2 行 × W 列 = H*W/2 字节）            │
│ U00 V00  U01 V01  ...  ← (U00,V00) 被 Y00,Y01,Y10,Y11 共享 │
└────────────────────────────────────────────────────────┘
```

由 `NV12` 像素 $(Y, U, V)$ 还原为 `RGB` 的标准 **BT.601 Full-Range** 浮点与定点公式：

$$R = \text{clamp}\big(Y + 1.402 \cdot (V - 128),\; 0,\; 255\big)$$
$$G = \text{clamp}\big(Y - 0.344136 \cdot (U - 128) - 0.714136 \cdot (V - 128),\; 0,\; 255\big)$$
$$B = \text{clamp}\big(Y + 1.772 \cdot (U - 128),\; 0,\; 255\big)$$

在 ARM/x86 CPU 上没有 RGA 硬件时，通常将其放大 $2^8 = 256$ 倍做纯整数移位加速（配合第 12 章 SIMD 向量化）。

---

## 6.2 Letterbox 等比缩放与精确逆映射

工业监控相机画面多为 `1920×1080`（16:9），而 YOLOv8 标准输入是 `640×640`（1:1）。如果粗暴地直接 `cv::resize(img, (640, 640))`，画面会被纵向拉长近 1.8 倍，导致检测框变形与召回率骤降。

### 6.2.1 正向 Letterbox 数学公式

设原图尺寸为 $(W_{\text{src}}, H_{\text{src}})$，模型目标输入为 $(W_{\text{dst}}, H_{\text{dst}})$（通常为 $640 \times 640$）：

1. **计算等比缩放因子 $r$**（取宽、高缩放比的较小值，确保完整装入画布）：
   $$r = \min\left(\frac{W_{\text{dst}}}{W_{\text{src}}},\; \frac{H_{\text{dst}}}{H_{\text{src}}}\right)$$
2. **计算缩放后有效图像尺寸**：
   $$W_{\text{new}} = \text{round}(W_{\text{src}} \cdot r), \qquad H_{\text{new}} = \text{round}(H_{\text{src}} \cdot r)$$
3. **计算四周对称填充量（Padding）**：
   $$\Delta w = W_{\text{dst}} - W_{\text{new}}, \qquad \Delta h = H_{\text{dst}} - H_{\text{new}}$$
   $$\text{pad}_{\text{left}} = \left\lfloor \frac{\Delta w}{2} \right\rfloor, \quad \text{pad}_{\text{right}} = \Delta w - \text{pad}_{\text{left}}$$
   $$\text{pad}_{\text{top}} = \left\lfloor \frac{\Delta h}{2} \right\rfloor, \quad \text{pad}_{\text{bottom}} = \Delta h - \text{pad}_{\text{top}}$$
4. **填充颜色**：YOLO 训练期标准灰边为 **`(114, 114, 114)`**（对应归一化后的 `~0.447`，对网络最中性）。

> **实例**：对于 `1920×1080` → `640×640`：
> $r = \min(640/1920, 640/1080) = 1/3 \approx 0.333333$
> $W_{\text{new}} = 640,\; H_{\text{new}} = 360$
> $\text{pad}_{\text{left}} = 0,\; \text{pad}_{\text{top}} = (640 - 360) / 2 = 140$（上下各填 140 行灰色像素）。

### 6.2.2 精确逆映射回原图坐标（避开三大常见陷阱！）

模型输出并在 640×640 空间解码后的检测框为 $(x_1, y_1, x_2, y_2)$，必须严格逆向还原到原图坐标系：

$$x_{\text{orig}} = \text{clamp}\left(\frac{x_{\text{model}} - \text{pad}_{\text{left}}}{r},\; 0.0,\; W_{\text{src}} - 1\right)$$

$$y_{\text{orig}} = \text{clamp}\left(\frac{y_{\text{model}} - \text{pad}_{\text{top}}}{r},\; 0.0,\; H_{\text{src}} - 1\right)$$

::: warning 工程三大高频陷阱
1. **奇数 Padding 造成的 1 像素偏移**：若 $\Delta w = 15$，则左填 `7`、右填 `8`；逆映射时必须减去**实际左/上填充的整数 `pad_left` 与 `pad_top`**，而不是减去 `7.5f`！
2. **忘记除以精确的浮点 `scale`**：不要用 `new_w / src_w` 和 `new_h / src_h` 混用，保持与正向缩放完全一致的 `r`（或分别记录 `scale_x = new_w / src_w` 与 `scale_y = new_h / src_h`）。
3. **未做边界 `clamp`**：目标紧贴画面边缘时，网络预测的 `x1` 可能略小于 `pad_left`（还原后为负数），或 `x2` 略大于 `W_src`。不 `clamp` 到 `[0, W_src - 1]` / `[0, H_src - 1]`，一旦下游对框做 `cv::Mat roi = img(rect)` 截图上传告警平台，**程序直接异常崩溃**！
:::

---

## 6.3 YOLOv8 Anchor-Free 多尺度检测头全景

与老一代 YOLOv5 不同，**YOLOv8 彻底抛弃了先验锚框（Anchor Boxes）和 Objectness 分支**，采用 **Anchor-Free + Decoupled Head（解耦头）** 架构：

对于 `640×640` 输入，网络通过 FPN+PAN 特征金字塔在 **3 个尺度**上并行预测：

| 检测头分支 | 下采样步长 `stride` | 网格尺寸 `H × W` | 网格点数量 | 擅长目标尺度 |
| :--- | :--- | :--- | :--- | :--- |
| **P3 (大特征图)** | `8` | `80 × 80` | `6,400` | 小目标（远景安全帽、绝缘子裂纹） |
| **P4 (中特征图)** | `16` | `40 × 40` | `1,600` | 中等目标（巡检人员、仪表盘） |
| **P5 (小特征图)** | `32` | `20 × 20` | `400` | 大目标（变压器、近景车辆） |
| **合计** | — | — | **`8,400`** | 全尺度覆盖 |

### 工业部署中必须分清的两种 ONNX 输出形态

1. **官方默认单输出 `[1, 4 + num_classes, 8400]`**（COCO 80 类即 `[1, 84, 8400]`）：
   - Ultralytics 默认导出时，把 DFL 解码、Sigmoid 和 3 尺度拼接（Concat）全打包进了 ONNX 图内部。
   - **优点**：PC/CPU 上 FP32 推理写后处理很简单。
   - **致命缺点**：在 RK3588 等 INT8 NPU 上，把值域 `[0, 640]` 的坐标和值域 `[0, 1]` 的置信度 `Concat` 到同一个 INT8 张量里，会导致量化比例因子彻底崩坏，**精度暴跌甚至满屏乱框**！
2. **工业手术后 6 输出（3 尺度解耦 Raw Logits，瑞芯微官方 & `EdgeVision-GW` 标准方案）**：
   - 第 08 章和 `EdgeVision-GW Step 1` 会通过 ONNX 图手术切掉尾部后处理，让 NPU 只输出 6 个纯卷积结果：
     - P3：`reg_p3 [1, 64, 80, 80]` + `cls_p3 [1, C, 80, 80]`
     - P4：`reg_p4 [1, 64, 40, 40]` + `cls_p4 [1, C, 40, 40]`
     - P5：`reg_p5 [1, 64, 20, 20]` + `cls_p5 [1, C, 20, 20]`
   - 然后在 **C++ 端用纯 FP32 高速完成 DFL 解码与 NMS**！

---

## 6.4 DFL（Distribution Focal Loss）16-bin 分布期望解码

为什么每个尺度的回归分支 `reg` 有 **`64` 个通道**？因为 $64 = 4 \times 16$！

- `4` 代表检测框四条边到当前网格中心 `(gx + 0.5, gy + 0.5)` 的距离：**左 (`l`)、上 (`t`)、右 (`r`)、下 (`b`)**（单位为网格步长 `stride`）；
- `16`（超参数 `reg_max = 16`）代表每条边不再回归一个孤立的浮点数，而是预测一个 **0~15 离散区间上的 16 维概率分布**！

### 6.4.1 精确解码公式

对某条边（如左边 `l`）对应的 16 个原始 logits $z_0, z_1, \dots, z_{15}$：

1. 先做数值稳定的 **16 维 Softmax**（第 05 章公式）：
   $$m = \max_{0 \le k \le 15} z_k, \qquad p_k = \frac{e^{z_k - m}}{\sum_{j=0}^{15} e^{z_j - m}}$$
2. 求离散分布的**数学期望**，得到该边的预测距离（单位：格子数）：
   $$d = \sum_{k=0}^{15} k \cdot p_k \in [0, 15]$$
3. 依次求出 $(d_l, d_t, d_r, d_b)$ 后，结合当前网格坐标 $(g_x, g_y)$ 与步长 $s \in \{8, 16, 32\}$，还原到模型输入坐标系（如 640×640）：
   $$x_1 = (g_x + 0.5 - d_l) \cdot s, \qquad y_1 = (g_y + 0.5 - d_t) \cdot s$$
   $$x_2 = (g_x + 0.5 + d_r) \cdot s, \qquad y_2 = (g_y + 0.5 + d_b) \cdot s$$

### 6.4.2 工业界必用的“100 倍加速”剪枝技巧：Pre-DFL Logit 阈值过滤

`8,400` 个网格点，如果每个点都老老实实算一遍 `80` 次 Sigmoid 和 `4 × 16 = 64` 次 `expf()`，仅指数运算就要执行 **120 万次**！

利用 **Sigmoid 函数 $\sigma(z) = \frac{1}{1+e^{-z}}$ 严格单调递增** 的数学性质，我们可以把置信度阈值 $\tau \in (0, 1)$（如 `0.25`）离线求逆（Logit 变换）：

$$z_{\text{thresh}} = \sigma^{-1}(\tau) = \ln\left(\frac{\tau}{1 - \tau}\right)$$

例如 $\tau = 0.25$ 时，$z_{\text{thresh}} \approx -1.0986$。遍历每个网格时：
1. 先用极快的纯浮点比较扫描该网格所有类别的 raw logit，找出最大类别 `best_cls` 及其 `max_logit`；
2. **如果 `max_logit < z_thresh`，直接 `continue` 跳过该网格！**
3. 一帧图像通常只有 20~100 个前景网格能通过筛选，**99% 的背景网格连一次 `expf()` 和 DFL 都不用算**，后处理耗时直接从 `8 ms` 压到 **`0.1 ms` 以内**！

---

## 6.5 IoU 几何与 Class-Aware NMS（类别感知非极大值抑制）

同一个目标往往会被相邻的多个网格同时检出（例如一个变电站巡检员身上叠了 8 个高度重合的框）。**NMS（Non-Maximum Suppression）** 负责只保留置信度最高的那一个，剔除冗余重叠框。

### 6.5.1 交并比（IoU）精确公式

对于两个框 $A=(x_{1a}, y_{1a}, x_{2a}, y_{2a})$ 与 $B=(x_{1b}, y_{1b}, x_{2b}, y_{2b})$：

$$w_{\text{inter}} = \max\big(0,\; \min(x_{2a}, x_{2b}) - \max(x_{1a}, x_{1b})\big)$$
$$h_{\text{inter}} = \max\big(0,\; \min(y_{2a}, y_{2b}) - \max(y_{1a}, y_{1b})\big)$$
$$\text{Area}_{\text{inter}} = w_{\text{inter}} \cdot h_{\text{inter}}$$
$$\text{IoU}(A, B) = \frac{\text{Area}_{\text{inter}}}{\text{Area}_A + \text{Area}_B - \text{Area}_{\text{inter}} + 10^{-7}}$$

### 6.5.2 为什么工业场景必须用 Class-Aware NMS？

- **Class-Agnostic NMS（类别无关）**：只要两个框 IoU 超过阈值（如 `0.45`）就抑制低分框，不管它们是不是同一类。
  - ❌ **事故场景**：工人头戴安全帽，或者电力开关柜里“合闸指示灯”紧贴在“开关手柄”上——两个不同类别的目标框重叠度极高，Class-Agnostic 会把其中一个直接删掉！
- **Class-Aware NMS（类别感知，推荐默认）**：**只有当 `box_a.class_id == box_b.class_id` 且 `IoU > iou_thresh` 时才抑制**；或者采用 Ultralytics 的等价技巧：按 `class_id * 4096` 给每个框加一个虚拟坐标偏移再统一跑 NMS。

---

## 6.6 完整可编译 C++17 YOLOv8 全链路后处理实验室

下面给出完整、零外部依赖的 C++17 单文件程序 `yolo_postprocess_lab.cpp`，完整实现了：
1. **Letterbox 参数计算 + 精确逆映射 + 原图边界 Clamp**；
2. **Pre-DFL Logit 快速剪枝 + DFL 16-bin 离散分布期望解码**；
3. **IoU 计算 + Class-Aware NMS**；
4. 用合成的 1920×1080 场景及 3 尺度 YOLOv8 特征图（模拟重叠同类框 + 重叠异类框如“人 + 安全帽”）完成全链路数值验收！

在 `~/workspace/edge-ai/ch06_yolo_pipeline/` 创建 `yolo_postprocess_lab.cpp`：

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

// ============================================================
// 1. 数据结构定义（与 EdgeVision-GW Step 2 完全同源）
// ============================================================
struct LetterboxInfo {
    int src_w = 0, src_h = 0;
    int dst_w = 640, dst_h = 640;
    float scale = 1.0f;
    int new_w = 0, new_h = 0;
    int pad_left = 0, pad_top = 0;
    int pad_right = 0, pad_bottom = 0;
};

struct Detection {
    float x1, y1, x2, y2;  // 像素坐标 [x1, y1, x2, y2]
    float score;           // 置信度 [0, 1]
    int class_id;
};

// 计算正向 Letterbox 参数
LetterboxInfo compute_letterbox(int src_w, int src_h, int dst_w = 640, int dst_h = 640) {
    LetterboxInfo info;
    info.src_w = src_w;
    info.src_h = src_h;
    info.dst_w = dst_w;
    info.dst_h = dst_h;
    info.scale = std::min(static_cast<float>(dst_w) / src_w,
                          static_cast<float>(dst_h) / src_h);
    info.new_w = static_cast<int>(std::round(src_w * info.scale));
    info.new_h = static_cast<int>(std::round(src_h * info.scale));
    int dw = dst_w - info.new_w;
    int dh = dst_h - info.new_h;
    info.pad_left   = dw / 2;
    info.pad_right  = dw - info.pad_left;
    info.pad_top    = dh / 2;
    info.pad_bottom = dh - info.pad_top;
    return info;
}

// 精确逆映射：模型坐标 -> 原图坐标 + 边界 Clamp
inline void map_box_to_orig(Detection& det, const LetterboxInfo& lb) {
    auto clamp_f = [](float v, float lo, float hi) {
        return std::max(lo, std::min(v, hi));
    };
    det.x1 = clamp_f((det.x1 - lb.pad_left) / lb.scale, 0.0f, static_cast<float>(lb.src_w - 1));
    det.y1 = clamp_f((det.y1 - lb.pad_top)  / lb.scale, 0.0f, static_cast<float>(lb.src_h - 1));
    det.x2 = clamp_f((det.x2 - lb.pad_left) / lb.scale, 0.0f, static_cast<float>(lb.src_w - 1));
    det.y2 = clamp_f((det.y2 - lb.pad_top)  / lb.scale, 0.0f, static_cast<float>(lb.src_h - 1));
}

// ============================================================
// 2. DFL 16-bin 离散分布期望解码
//    logits 位于非连续通道维（NCHW 布局下相邻 bin 步长为 stride_hw = H * W）
// ============================================================
inline float decode_dfl_16(const float* base_ptr, int stride_hw, int reg_max = 16) {
    float max_val = -1e30f;
    for (int k = 0; k < reg_max; ++k) {
        max_val = std::max(max_val, base_ptr[k * stride_hw]);
    }
    float exp_sum = 0.0f;
    float weighted_sum = 0.0f;
    for (int k = 0; k < reg_max; ++k) {
        float e = std::exp(base_ptr[k * stride_hw] - max_val);
        exp_sum += e;
        weighted_sum += static_cast<float>(k) * e;
    }
    return weighted_sum / exp_sum;
}

inline float sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// 解码单个尺度的解耦头输出:
//   reg_feat: [1, 4 * reg_max, grid_h, grid_w] (NCHW)
//   cls_feat: [1, num_classes, grid_h, grid_w] (NCHW, raw logits)
void decode_yolo_head(const float* reg_feat,
                      const float* cls_feat,
                      int grid_h, int grid_w,
                      int stride, int num_classes,
                      float conf_thresh,
                      std::vector<Detection>& out_candidates,
                      int reg_max = 16) {
    const int hw = grid_h * grid_w;
    // 关键优化：反算 logit 阈值，99% 背景点跳过 expf 与 DFL！
    const float logit_thresh = std::log(conf_thresh / (1.0f - conf_thresh));

    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            const int cell_idx = gy * grid_w + gx;

            // 1. 扫描所有类别，找出最高 raw logit
            int best_cls = -1;
            float best_logit = logit_thresh;
            for (int c = 0; c < num_classes; ++c) {
                float v = cls_feat[c * hw + cell_idx];
                if (v > best_logit) {
                    best_logit = v;
                    best_cls = c;
                }
            }
            if (best_cls < 0) continue;  // Pre-DFL 快速剪枝！

            // 2. 仅对高置信度候选网格执行 4 边 DFL 16-bin 期望解码
            float dl = decode_dfl_16(reg_feat + (0 * reg_max) * hw + cell_idx, hw, reg_max);
            float dt = decode_dfl_16(reg_feat + (1 * reg_max) * hw + cell_idx, hw, reg_max);
            float dr = decode_dfl_16(reg_feat + (2 * reg_max) * hw + cell_idx, hw, reg_max);
            float db = decode_dfl_16(reg_feat + (3 * reg_max) * hw + cell_idx, hw, reg_max);

            float cx = static_cast<float>(gx) + 0.5f;
            float cy = static_cast<float>(gy) + 0.5f;

            Detection det;
            det.x1 = (cx - dl) * stride;
            det.y1 = (cy - dt) * stride;
            det.x2 = (cx + dr) * stride;
            det.y2 = (cy + db) * stride;
            det.score = sigmoid(best_logit);
            det.class_id = best_cls;
            out_candidates.push_back(det);
        }
    }
}

// ============================================================
// 3. IoU 几何计算与 Class-Aware NMS
// ============================================================
inline float compute_iou(const Detection& a, const Detection& b) {
    float inter_x1 = std::max(a.x1, b.x1);
    float inter_y1 = std::max(a.y1, b.y1);
    float inter_x2 = std::min(a.x2, b.x2);
    float inter_y2 = std::min(a.y2, b.y2);

    float inter_w = std::max(0.0f, inter_x2 - inter_x1);
    float inter_h = std::max(0.0f, inter_y2 - inter_y1);
    float inter_area = inter_w * inter_h;

    float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter_area / (area_a + area_b - inter_area + 1e-7f);
}

std::vector<Detection> nms_class_aware(std::vector<Detection> candidates,
                                       float iou_thresh = 0.45f,
                                       int max_det = 300) {
    // 按置信度降序排列
    std::sort(candidates.begin(), candidates.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });

    std::vector<uint8_t> suppressed(candidates.size(), 0);
    std::vector<Detection> kept;
    kept.reserve(std::min<size_t>(candidates.size(), max_det));

    for (size_t i = 0; i < candidates.size(); ++i) {
        if (suppressed[i]) continue;
        kept.push_back(candidates[i]);
        if (static_cast<int>(kept.size()) >= max_det) break;

        for (size_t j = i + 1; j < candidates.size(); ++j) {
            if (suppressed[j]) continue;
            // 类别感知核心：仅抑制同一类别的重叠框！
            if (candidates[i].class_id != candidates[j].class_id) continue;
            if (compute_iou(candidates[i], candidates[j]) > iou_thresh) {
                suppressed[j] = 1;
            }
        }
    }
    return kept;
}

// ============================================================
// 4. 端到端合成验收实验（模拟 1920x1080 场景下的 P4 特征图）
// ============================================================
int main() {
    // 1. 计算 1920x1080 -> 640x640 的 Letterbox 参数
    LetterboxInfo lb = compute_letterbox(1920, 1080, 640, 640);
    std::cout << "[Letterbox] 1920x1080 -> 640x640 | scale=" << std::fixed << std::setprecision(4)
              << lb.scale << " | new=" << lb.new_w << "x" << lb.new_h
              << " | pad(L,T,R,B)=(" << lb.pad_left << "," << lb.pad_top
              << "," << lb.pad_right << "," << lb.pad_bottom << ")\n\n";

    // 2. 构造 P4 尺度 (stride=16, 40x40, 2类: 0=person, 1=helmet) 合成输出
    constexpr int H = 40, W = 40, S = 16, C = 2, REG = 16;
    const int hw = H * W;
    std::vector<float> reg(4 * REG * hw, 0.0f);
    std::vector<float> cls(C * hw, -10.0f);  // 默认全为极低背景 logit

    // 辅助函数：向指定网格 (gx, gy) 注入一个峰值在 bin_l/t/r/b 的检测目标
    auto inject_target = [&](int gx, int gy, int cid, float logit,
                             int bl, int bt, int br, int bb) {
        int idx = gy * W + gx;
        cls[cid * hw + idx] = logit;
        // 给指定 bin 赋高权重 (+20)，使 Softmax 期望精确收敛到该 bin 整数值
        reg[(0 * REG + bl) * hw + idx] = 20.0f;
        reg[(1 * REG + bt) * hw + idx] = 20.0f;
        reg[(2 * REG + br) * hw + idx] = 20.0f;
        reg[(3 * REG + bb) * hw + idx] = 20.0f;
    };

    // 目标 A1（网格 20,20，person，高分 0.95）：模型框中心在 (328, 328)，宽高 128x128
    inject_target(20, 20, /*cls=*/0, /*logit=*/3.0f, 4, 4, 4, 4);
    // 目标 A2（相邻网格 21,20，同为 person，较低分 0.73，与 A1 高度重叠 -> 应被 NMS 抑制！）
    inject_target(21, 20, /*cls=*/0, /*logit=*/1.0f, 5, 4, 3, 4);
    // 目标 B （同一网格 20,20，不同类别 helmet，高分 0.88，与 A1 高度重叠 -> Class-Aware 必须保留！）
    // 为演示单网格多类或邻近网格异类重叠，放在 (20,21)
    inject_target(20, 21, /*cls=*/1, /*logit=*/2.0f, 4, 5, 4, 3);

    // 3. 运行 DFL 解码 + Class-Aware NMS + 逆映射
    std::vector<Detection> candidates;
    decode_yolo_head(reg.data(), cls.data(), H, W, S, C, /*conf=*/0.25f, candidates, REG);
    std::cout << "[DFL 解码] 1600 个网格经 Pre-DFL 剪枝后剩余候选框: " << candidates.size() << "\n";

    auto final_dets = nms_class_aware(candidates, /*iou=*/0.45f);
    std::cout << "[Class-Aware NMS] 抑制同类冗余、保留异类重叠后剩余框: " << final_dets.size() << "\n\n";

    for (auto& d : final_dets) {
        std::cout << "  模型空间(640x640) cls=" << d.class_id
                  << " score=" << std::setprecision(3) << d.score
                  << " box=[" << std::setprecision(1) << d.x1 << ", " << d.y1
                  << ", " << d.x2 << ", " << d.y2 << "]";
        map_box_to_orig(d, lb);
        std::cout << "  ==>  原图(1920x1080) [" << d.x1 << ", " << d.y1
                  << ", " << d.x2 << ", " << d.y2 << "]\n";
    }
    return 0;
}
```

### 编译与运行

```bash
mkdir -p ~/workspace/edge-ai/ch06_yolo_pipeline && cd ~/workspace/edge-ai/ch06_yolo_pipeline
g++ -std=c++17 -O2 yolo_postprocess_lab.cpp -o yolo_postprocess_lab
./yolo_postprocess_lab
```

**预期输出：**

```text
[Letterbox] 1920x1080 -> 640x640 | scale=0.3333 | new=640x360 | pad(L,T,R,B)=(0,140,0,140)

[DFL 解码] 1600 个网格经 Pre-DFL 剪枝后剩余候选框: 3
[Class-Aware NMS] 抑制同类冗余、保留异类重叠后剩余框: 2

  模型空间(640x640) cls=0 score=0.953 box=[264.0, 264.0, 392.0, 392.0]  ==>  原图(1920x1080) [792.0, 372.0, 1176.0, 756.0]
  模型空间(640x640) cls=1 score=0.881 box=[264.0, 264.0, 392.0, 392.0]  ==>  原图(1920x1080) [792.0, 372.0, 1176.0, 756.0]
```

完美验证！
- 模型空间 `[264, 264, 392, 392]` 减去 `pad_top=140` 再除以 `scale=1/3`：
  `x1 = 264 * 3 = 792.0`，`y1 = (264 - 140) * 3 = 372.0`——精确到小数点后一位！
- 同类别的冗余框 A2 被干净抑制，而完全重合但类别不同的 `cls=1 (helmet)` 被 Class-Aware NMS 精准保留！

---

## 6.7 课后实战练习（直通 `EdgeVision-GW Step 2`）

1. **支持单网格多类别（Multi-Label）检测**：在上面 `decode_yolo_head` 中，我们每个网格只取了最高分的 `best_cls`。如果同一个网格点同时被预测为“人”和“安全帽”（置信度均 `> 0.25`），如何修改内层循环以支持单网格输出多个高分类别？
2. **手写 `NV12 -> RGB + Letterbox` 融合函数**：写一个纯 C++ 函数，直接从 `NV12` 字节缓冲区按最近邻或双线性采样直接写入 `640×640` 的 `NCHW FP32` 张量，避免中间产生一张完整的 `1920×1080 RGB` 大图（内存流量直接砍掉 6 MB/帧！）。

---

## 本章小结

本章打通了端侧视觉目标检测从像素到业务告警框的每一个数学齿轮：
- 牢记 **`NV12 -> RGB`、`BGR -> RGB`、`/255.0`、`HWC -> NCHW`** 四大预处理核对项；
- 牢记 **Letterbox `pad_left`/`pad_top` 精确逆映射 + 原图边界 `clamp`**；
- 掌握 **Pre-DFL Logit 剪枝 + 16-bin DFL 期望解码 + Class-Aware NMS**，这套代码将直接成为 `EdgeVision-GW` 的后处理核心！

下一章，我们将把视野拓展到 2025–2026 年最炙手可热的领域——**端侧大模型（SLM / Qwen2.5 / Qwen3 / Llama）的 Transformer 核心算子全景**，为 `MiniInfer Step 4` 做好全套数学与内存架构准备！
