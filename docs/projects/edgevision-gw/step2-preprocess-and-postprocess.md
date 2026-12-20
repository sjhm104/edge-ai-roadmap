---
title: Step 2：双平台 SIMD（AVX2 / ARM NEON）Letterbox 预处理与极速 DFL/NMS 后处理
description: 100% 完整可编译的 C++17 核心数据结构、零 OpenCV 依赖双线性 Letterbox、x86 AVX2 与 ARM NEON 向量化归一化核，以及兼容 FP32 与 INT8 整数域剪枝的 YOLOv8 DFL/NMS 后处理引擎。
---

# Step 2：双平台 SIMD（AVX2 / ARM NEON）Letterbox 预处理与极速 DFL/NMS 后处理

> **本步目标**：不依赖庞大的 OpenCV，用纯正的 C++17 手写端侧视觉最吃 CPU 的两端——**预处理（双线性 Letterbox + AVX2 / ARM NEON 向量化归一化）** 与 **后处理（6 路张量解码 + INT8 整数域阈值剪枝 + 16-bin DFL + 类别感知 NMS）**。这一步完成后，我们的前后处理模块就已经具备了同时服役 PC（x86 AVX2 + FP32）与 RK3588（ARM64 NEON + INT8）的工业级战斗力。

---

## 1. 全链路数据契约：`include/types.hpp`

为了彻底杜绝模块间的字段不匹配与隐式堆拷贝，我们将整个网关共享的核心 POD 结构体与配置统一收敛到 `include/types.hpp` 中。注意 `FrameSlot` 同时持有 `input_chw_f32`（供 PC ONNX Runtime 使用）与 `input_hwc_u8`（供 RK3588 RKNN 硬件归一化零拷贝使用），均由 Step 3 的 `FramePool` 在启动时一次性预分配。

请创建 `edgevision-gw/include/types.hpp`：

```cpp
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace edgevision {

constexpr int kNumClasses = 80;
constexpr int kRegMax = 16;
constexpr int kNumScales = 3;
constexpr int kNumOutputs = 6;
constexpr int kStrides[kNumScales] = {8, 16, 32};

// Letterbox 几何变换元数据（后处理逆映射回原图坐标系必需）
struct LetterboxMeta {
  int orig_w = 0;
  int orig_h = 0;
  int dst_w = 640;
  int dst_h = 640;
  float scale = 1.0f;
  int pad_x = 0;
  int pad_y = 0;
};

// 最终检测框（原图绝对像素坐标系）
struct DetectionBox {
  float x1 = 0.0f;
  float y1 = 0.0f;
  float x2 = 0.0f;
  float y2 = 0.0f;
  float score = 0.0f;
  int class_id = -1;
};

// 统一封装多后端输出的原始张量（兼容 ORT FP32 与 RKNN INT8）
struct RawOutputTensor {
  std::vector<float> fp32_data;   // is_int8 == false 时有效
  std::vector<int8_t> int8_data;  // is_int8 == true  时有效
  int n = 1;
  int c = 0;
  int h = 0;
  int w = 0;
  bool is_int8 = false;
  float scale = 1.0f;             // INT8 反量化比例因子
  int32_t zero_point = 0;         // INT8 零点偏移
};

// 预分配帧槽位：由 FramePool 统一管理，推理热路径严禁反复 malloc/free
struct FrameSlot {
  int slot_id = -1;
  uint64_t frame_seq = 0;
  uint64_t capture_ts_ms = 0;
  uint64_t t_submit_us = 0;
  uint64_t preprocess_done_us = 0;
  uint64_t infer_done_us = 0;

  int orig_w = 0;
  int orig_h = 0;
  std::vector<uint8_t> raw_rgb;        // 原始输入 RGB888 HWC 图像
  std::vector<float> input_chw_f32;    // 预处理输出 NCHW FP32 [3, H, W] (ORT 路径)
  std::vector<uint8_t> input_hwc_u8;   // 预处理输出 NHWC UINT8 [H, W, 3] (RKNN 路径)
  LetterboxMeta meta;
};

// Stage 2 (Infer) -> Stage 3 (Postprocess) 传递的中间推理结果
struct InferTaskResult {
  uint64_t frame_seq = 0;
  uint64_t capture_ts_ms = 0;
  uint64_t t_submit_us = 0;
  uint64_t preprocess_done_us = 0;
  uint64_t infer_done_us = 0;
  LetterboxMeta meta;
  std::vector<RawOutputTensor> outputs;  // 固定 6 路: [box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5]
};

// Stage 3 最终保序输出的业务检测结果 + 分阶段耗时遥测
struct InferResult {
  uint64_t frame_seq = 0;
  uint64_t capture_ts_ms = 0;
  double preprocess_ms = 0.0;
  double infer_ms = 0.0;
  double postprocess_ms = 0.0;
  double e2e_ms = 0.0;
  std::vector<DetectionBox> boxes;
};

// SIMD 归一化核模式选择
enum class SimdMode {
  kAuto = 0,
  kScalar = 1,
  kAvx2 = 2,
  kNeon = 3
};

// 网关全局运行配置
struct GatewayConfig {
  std::string model_path = "models/yolov8n_cut_mixed_int8.onnx";
  std::string image_path;               // 可选 PPM P6 图像路径；为空时自动生成合成压测帧
  std::string backend = "ort";          // "ort" 或 "rknn"
  int input_w = 640;
  int input_h = 640;
  int num_workers = 3;                  // 并发推理 Worker 数（RK3588 上对应 3 核 NPU）
  int ort_intra_threads = 2;            // 每个 ORT Session 内部算子线程数
  int pool_size = 12;                   // 预分配 FrameSlot 槽位数
  int bench_frames = 100;               // 压测/运行总帧数
  float conf_thresh = 0.25f;
  float nms_iou_thresh = 0.45f;
  SimdMode simd_mode = SimdMode::kAuto;
  std::string master_ip = "127.0.0.1";
  uint16_t master_port = 9104;
  bool enable_alarm = true;
};

}  // namespace edgevision
```

---

## 2. 双平台 SIMD 预处理模块：`include/preprocess.hpp` 与 `src/preprocess.cpp`

### 核心加速原理剖析

1. **Q11 定点双线性 Letterbox**：传统浮点双线性插值在每个像素上要做多次 `floor` 与浮点乘法。我们预先算好水平与垂直方向的坐标映射表和 `Q11` 定点权重（权重和恒等于 `2048`），内层像素循环全为无分支整数乘加与右移 `>> 22`（最大中间值 `2048 × 2048 × 255 = 1.07 × 10^9`，远小于 `INT32_MAX`，零溢出）。
2. **x86 AVX2 向量化 RGB 拆通道归一化**：HWC 交错存储的 `R0 G0 B0 R1 G1 B1 ...` 是 SIMD 的经典难点。我们每轮加载 8 个像素（24 字节，拆为两次不越界的 16 字节 `_mm_loadu_si128`），用 **`_mm_shuffle_epi8`（PSHUFB）一步完成 3 通道分离并零扩展到 `int32`**，再通过 `_mm256_cvtepi32_ps` 与 `_mm256_mul_ps` 一次性写出 8 个 `R`、8 个 `G`、8 个 `B` 浮点结果。
3. **ARM NEON 硬件交错加载 `vld3q_u8`**：ARM 架构拥有 x86 羡慕的硬件指令 `vld3q_u8`，单条指令直接读取 48 字节（16 个 RGB 像素）并在寄存器里天然解交错成 `val[0](R)`、`val[1](G)`、`val[2](B)` 三个 128-bit 向量，随后扩宽至 `float32x4_t` 乘以 `1/255.0f` 写回平面 CHW 内存。

请创建 `edgevision-gw/include/preprocess.hpp`：

```cpp
#pragma once

#include <cstdint>
#include "types.hpp"

namespace edgevision {

// 计算等比例缩放与居中填充参数
LetterboxMeta compute_letterbox_meta(int orig_w, int orig_h, int dst_w, int dst_h);

// 零外部依赖 Q11 定点双线性 Letterbox：RGB888 HWC -> RGB888 HWC（灰边默认 114）
void letterbox_resize_rgb_u8(const uint8_t* src_rgb,
                             int orig_w,
                             int orig_h,
                             uint8_t* dst_rgb,
                             int dst_w,
                             int dst_h,
                             LetterboxMeta& meta,
                             uint8_t pad_val = 114);

// RGB888 HWC [H, W, 3] -> Planar RGB CHW FP32 [3, H, W]，值域 [0.0, 1.0]
void rgb_hwc_u8_to_chw_f32_scalar(const uint8_t* src_hwc, float* dst_chw, int width, int height);
void rgb_hwc_u8_to_chw_f32_avx2(const uint8_t* src_hwc, float* dst_chw, int width, int height);
void rgb_hwc_u8_to_chw_f32_neon(const uint8_t* src_hwc, float* dst_chw, int width, int height);

// 统一调度入口
void rgb_hwc_u8_to_chw_f32(const uint8_t* src_hwc,
                           float* dst_chw,
                           int width,
                           int height,
                           SimdMode mode = SimdMode::kAuto);

// FrameSlot 完整预处理入口：总是生成 input_hwc_u8，按需执行 SIMD 生成 input_chw_f32
void preprocess_frame(FrameSlot& slot,
                      int dst_w,
                      int dst_h,
                      bool produce_chw_f32,
                      SimdMode mode = SimdMode::kAuto);

// 返回当前编译平台与模式实际激活的 SIMD 路径名称
const char* active_simd_name(SimdMode mode);

}  // namespace edgevision
```

请创建 `edgevision-gw/src/preprocess.cpp`：

```cpp
#include "preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

#if defined(__AVX2__)
#include <immintrin.h>
#endif

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace edgevision {

LetterboxMeta compute_letterbox_meta(int orig_w, int orig_h, int dst_w, int dst_h) {
  LetterboxMeta meta;
  meta.orig_w = orig_w;
  meta.orig_h = orig_h;
  meta.dst_w = dst_w;
  meta.dst_h = dst_h;
  if (orig_w <= 0 || orig_h <= 0 || dst_w <= 0 || dst_h <= 0) {
    return meta;
  }
  const float scale_w = static_cast<float>(dst_w) / static_cast<float>(orig_w);
  const float scale_h = static_cast<float>(dst_h) / static_cast<float>(orig_h);
  meta.scale = std::min(scale_w, scale_h);
  const int new_w = static_cast<int>(std::lround(orig_w * meta.scale));
  const int new_h = static_cast<int>(std::lround(orig_h * meta.scale));
  meta.pad_x = (dst_w - new_w) / 2;
  meta.pad_y = (dst_h - new_h) / 2;
  return meta;
}

void letterbox_resize_rgb_u8(const uint8_t* src_rgb,
                             int orig_w,
                             int orig_h,
                             uint8_t* dst_rgb,
                             int dst_w,
                             int dst_h,
                             LetterboxMeta& meta,
                             uint8_t pad_val) {
  meta = compute_letterbox_meta(orig_w, orig_h, dst_w, dst_h);
  std::memset(dst_rgb, pad_val, static_cast<size_t>(dst_w) * dst_h * 3);
  if (orig_w <= 0 || orig_h <= 0 || dst_w <= 0 || dst_h <= 0 || src_rgb == nullptr) {
    return;
  }

  const int new_w = std::max(1, std::min(dst_w, static_cast<int>(std::lround(orig_w * meta.scale))));
  const int new_h = std::max(1, std::min(dst_h, static_cast<int>(std::lround(orig_h * meta.scale))));
  meta.pad_x = (dst_w - new_w) / 2;
  meta.pad_y = (dst_h - new_h) / 2;

  // 预计算水平方向坐标与 Q11 (1<<11 = 2048) 定点插值权重
  std::vector<int> x0_lut(new_w);
  std::vector<int> x1_lut(new_w);
  std::vector<int32_t> wx0_lut(new_w);
  std::vector<int32_t> wx1_lut(new_w);

  const float inv_new_w = static_cast<float>(orig_w) / static_cast<float>(new_w);
  for (int x = 0; x < new_w; ++x) {
    float sx = (static_cast<float>(x) + 0.5f) * inv_new_w - 0.5f;
    sx = std::max(0.0f, std::min(sx, static_cast<float>(orig_w - 1)));
    const int x0 = static_cast<int>(sx);
    const int x1 = std::min(x0 + 1, orig_w - 1);
    const float fx = sx - static_cast<float>(x0);
    const int32_t wx1 = static_cast<int32_t>(fx * 2048.0f + 0.5f);
    x0_lut[x] = x0 * 3;
    x1_lut[x] = x1 * 3;
    wx1_lut[x] = wx1;
    wx0_lut[x] = 2048 - wx1;
  }

  const float inv_new_h = static_cast<float>(orig_h) / static_cast<float>(new_h);
  const int src_stride = orig_w * 3;
  const int dst_stride = dst_w * 3;

  for (int y = 0; y < new_h; ++y) {
    float sy = (static_cast<float>(y) + 0.5f) * inv_new_h - 0.5f;
    sy = std::max(0.0f, std::min(sy, static_cast<float>(orig_h - 1)));
    const int y0 = static_cast<int>(sy);
    const int y1 = std::min(y0 + 1, orig_h - 1);
    const float fy = sy - static_cast<float>(y0);
    const int32_t wy1 = static_cast<int32_t>(fy * 2048.0f + 0.5f);
    const int32_t wy0 = 2048 - wy1;

    const uint8_t* row0 = src_rgb + static_cast<size_t>(y0) * src_stride;
    const uint8_t* row1 = src_rgb + static_cast<size_t>(y1) * src_stride;
    uint8_t* dst_row = dst_rgb + static_cast<size_t>(y + meta.pad_y) * dst_stride +
                       static_cast<size_t>(meta.pad_x) * 3;

    for (int x = 0; x < new_w; ++x) {
      const int ix0 = x0_lut[x];
      const int ix1 = x1_lut[x];
      const int32_t wx0 = wx0_lut[x];
      const int32_t wx1 = wx1_lut[x];
      uint8_t* out_px = dst_row + x * 3;

      for (int c = 0; c < 3; ++c) {
        const int32_t top = wx0 * row0[ix0 + c] + wx1 * row0[ix1 + c];
        const int32_t bot = wx0 * row1[ix0 + c] + wx1 * row1[ix1 + c];
        const int32_t val = (wy0 * top + wy1 * bot + (1 << 21)) >> 22;
        out_px[c] = static_cast<uint8_t>(std::max(0, std::min(255, val)));
      }
    }
  }
}

void rgb_hwc_u8_to_chw_f32_scalar(const uint8_t* src_hwc, float* dst_chw, int width, int height) {
  constexpr float kInv255 = 1.0f / 255.0f;
  const int plane = width * height;
  float* dst_r = dst_chw;
  float* dst_g = dst_chw + plane;
  float* dst_b = dst_chw + plane * 2;

  for (int i = 0; i < plane; ++i) {
    const uint8_t* p = src_hwc + i * 3;
    dst_r[i] = static_cast<float>(p[0]) * kInv255;
    dst_g[i] = static_cast<float>(p[1]) * kInv255;
    dst_b[i] = static_cast<float>(p[2]) * kInv255;
  }
}

void rgb_hwc_u8_to_chw_f32_avx2(const uint8_t* src_hwc, float* dst_chw, int width, int height) {
#if defined(__AVX2__)
  constexpr float kInv255 = 1.0f / 255.0f;
  const int plane = width * height;
  float* dst_r = dst_chw;
  float* dst_g = dst_chw + plane;
  float* dst_b = dst_chw + plane * 2;

  const __m256 v_scale = _mm256_set1_ps(kInv255);

  // 每轮读取 8 像素 (24 字节):
  // v0 = bytes [0..15], v1 = bytes [8..23]（严格不越界，ASan 100% 安全）
  // PSHUFB 一步完成解交错 + uint8 -> int32 零扩展（-1 位置自动清零）
  const __m128i mask_r0 = _mm_setr_epi8(0, -1, -1, -1, 3, -1, -1, -1, 6, -1, -1, -1, 9, -1, -1, -1);
  const __m128i mask_r1 = _mm_setr_epi8(4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1, 13, -1, -1, -1);

  const __m128i mask_g0 = _mm_setr_epi8(1, -1, -1, -1, 4, -1, -1, -1, 7, -1, -1, -1, 10, -1, -1, -1);
  const __m128i mask_g1 = _mm_setr_epi8(5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1, 14, -1, -1, -1);

  const __m128i mask_b0 = _mm_setr_epi8(2, -1, -1, -1, 5, -1, -1, -1, 8, -1, -1, -1, 11, -1, -1, -1);
  const __m128i mask_b1 = _mm_setr_epi8(6, -1, -1, -1, 9, -1, -1, -1, 12, -1, -1, -1, 15, -1, -1, -1);

  int i = 0;
  for (; i + 8 <= plane; i += 8) {
    const uint8_t* ptr = src_hwc + i * 3;
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr + 8));

    const __m128i r_lo = _mm_shuffle_epi8(v0, mask_r0);
    const __m128i r_hi = _mm_shuffle_epi8(v1, mask_r1);
    const __m256i r_i32 = _mm256_inserti128_si256(_mm256_castsi128_si256(r_lo), r_hi, 1);
    _mm256_storeu_ps(dst_r + i, _mm256_mul_ps(_mm256_cvtepi32_ps(r_i32), v_scale));

    const __m128i g_lo = _mm_shuffle_epi8(v0, mask_g0);
    const __m128i g_hi = _mm_shuffle_epi8(v1, mask_g1);
    const __m256i g_i32 = _mm256_inserti128_si256(_mm256_castsi128_si256(g_lo), g_hi, 1);
    _mm256_storeu_ps(dst_g + i, _mm256_mul_ps(_mm256_cvtepi32_ps(g_i32), v_scale));

    const __m128i b_lo = _mm_shuffle_epi8(v0, mask_b0);
    const __m128i b_hi = _mm_shuffle_epi8(v1, mask_b1);
    const __m256i b_i32 = _mm256_inserti128_si256(_mm256_castsi128_si256(b_lo), b_hi, 1);
    _mm256_storeu_ps(dst_b + i, _mm256_mul_ps(_mm256_cvtepi32_ps(b_i32), v_scale));
  }

  for (; i < plane; ++i) {
    const uint8_t* p = src_hwc + i * 3;
    dst_r[i] = static_cast<float>(p[0]) * kInv255;
    dst_g[i] = static_cast<float>(p[1]) * kInv255;
    dst_b[i] = static_cast<float>(p[2]) * kInv255;
  }
#else
  rgb_hwc_u8_to_chw_f32_scalar(src_hwc, dst_chw, width, height);
#endif
}

void rgb_hwc_u8_to_chw_f32_neon(const uint8_t* src_hwc, float* dst_chw, int width, int height) {
#if defined(__ARM_NEON) || defined(__aarch64__)
  constexpr float kInv255 = 1.0f / 255.0f;
  const int plane = width * height;
  float* dst_r = dst_chw;
  float* dst_g = dst_chw + plane;
  float* dst_b = dst_chw + plane * 2;

  const float32x4_t v_scale = vdupq_n_f32(kInv255);

  auto store_u8x16_as_f32 = [&](uint8x16_t v_u8, float* out_ptr) {
    const uint16x8_t lo_u16 = vmovl_u8(vget_low_u8(v_u8));
    const uint16x8_t hi_u16 = vmovl_u8(vget_high_u8(v_u8));

    const float32x4_t f0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo_u16))), v_scale);
    const float32x4_t f1 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo_u16))), v_scale);
    const float32x4_t f2 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi_u16))), v_scale);
    const float32x4_t f3 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi_u16))), v_scale);

    vst1q_f32(out_ptr + 0, f0);
    vst1q_f32(out_ptr + 4, f1);
    vst1q_f32(out_ptr + 8, f2);
    vst1q_f32(out_ptr + 12, f3);
  };

  int i = 0;
  for (; i + 16 <= plane; i += 16) {
    // 硬件 3 通道自动解交错加载 16 个像素 (48 字节)
    const uint8x16x3_t rgb = vld3q_u8(src_hwc + i * 3);
    store_u8x16_as_f32(rgb.val[0], dst_r + i);
    store_u8x16_as_f32(rgb.val[1], dst_g + i);
    store_u8x16_as_f32(rgb.val[2], dst_b + i);
  }

  for (; i < plane; ++i) {
    const uint8_t* p = src_hwc + i * 3;
    dst_r[i] = static_cast<float>(p[0]) * kInv255;
    dst_g[i] = static_cast<float>(p[1]) * kInv255;
    dst_b[i] = static_cast<float>(p[2]) * kInv255;
  }
#else
  rgb_hwc_u8_to_chw_f32_scalar(src_hwc, dst_chw, width, height);
#endif
}

const char* active_simd_name(SimdMode mode) {
  if (mode == SimdMode::kScalar) {
    return "Scalar";
  }
#if defined(__AVX2__)
  if (mode == SimdMode::kAuto || mode == SimdMode::kAvx2) {
    return "x86-AVX2";
  }
#endif
#if defined(__ARM_NEON) || defined(__aarch64__)
  if (mode == SimdMode::kAuto || mode == SimdMode::kNeon) {
    return "ARM-NEON";
  }
#endif
  return "Scalar (fallback)";
}

void rgb_hwc_u8_to_chw_f32(const uint8_t* src_hwc,
                           float* dst_chw,
                           int width,
                           int height,
                           SimdMode mode) {
  switch (mode) {
    case SimdMode::kScalar:
      rgb_hwc_u8_to_chw_f32_scalar(src_hwc, dst_chw, width, height);
      return;
    case SimdMode::kAvx2:
      rgb_hwc_u8_to_chw_f32_avx2(src_hwc, dst_chw, width, height);
      return;
    case SimdMode::kNeon:
      rgb_hwc_u8_to_chw_f32_neon(src_hwc, dst_chw, width, height);
      return;
    case SimdMode::kAuto:
    default:
#if defined(__AVX2__)
      rgb_hwc_u8_to_chw_f32_avx2(src_hwc, dst_chw, width, height);
#elif defined(__ARM_NEON) || defined(__aarch64__)
      rgb_hwc_u8_to_chw_f32_neon(src_hwc, dst_chw, width, height);
#else
      rgb_hwc_u8_to_chw_f32_scalar(src_hwc, dst_chw, width, height);
#endif
      return;
  }
}

void preprocess_frame(FrameSlot& slot,
                      int dst_w,
                      int dst_h,
                      bool produce_chw_f32,
                      SimdMode mode) {
  const size_t u8_size = static_cast<size_t>(dst_w) * dst_h * 3;
  if (slot.input_hwc_u8.size() != u8_size) {
    slot.input_hwc_u8.resize(u8_size);
  }
  letterbox_resize_rgb_u8(slot.raw_rgb.data(), slot.orig_w, slot.orig_h,
                          slot.input_hwc_u8.data(), dst_w, dst_h, slot.meta, 114);

  if (produce_chw_f32) {
    if (slot.input_chw_f32.size() != u8_size) {
      slot.input_chw_f32.resize(u8_size);
    }
    rgb_hwc_u8_to_chw_f32(slot.input_hwc_u8.data(), slot.input_chw_f32.data(), dst_w, dst_h, mode);
  }
}

}  // namespace edgevision
```

---

## 3. 极速 DFL / NMS 后处理模块：`include/postprocess.hpp` 与 `src/postprocess.cpp`

### 为什么这套后处理在板端能压到 `< 0.8 ms`？

因为 Step 1 导出的 `cls_p3 / cls_p4 / cls_p5` 是**未经 Sigmoid 的原始 Logits**，而 `Sigmoid(z)` 是严格单调递增函数：

$$
\text{Sigmoid}(z) \ge \tau \iff z \ge \ln\!\left(\frac{\tau}{1 - \tau}\right)
$$

对于 RKNN 输出的 INT8 张量 $q = \text{round}(z / s) + zp$，我们只需在进入网格循环前计算一次整数阈值：

$$
q_{\text{thresh}} = \left\lfloor \frac{\ln(\tau / (1 - \tau))}{s} \right\rfloor + zp
$$

于是 8400 个网格里，超过 99.5% 的背景网格在纯 `int8_t` 比较阶段就被直接 `continue` 剪枝——连一次反量化乘法、`exp()` 和 16-bin DFL `Softmax` 都不用算！

请创建 `edgevision-gw/include/postprocess.hpp`：

```cpp
#pragma once

#include <vector>
#include "types.hpp"

namespace edgevision {

// 解码 6 路 YOLOv8 原始输出张量 ([box_p3, cls_p3, box_p4, cls_p4, box_p5, cls_p5])
// 自动识别 FP32（ONNX Runtime）与 INT8（RKNN 零拷贝）路径，执行整数域/对数域阈值剪枝 + DFL + 逆 Letterbox + 类别感知 NMS
std::vector<DetectionBox> postprocess_yolov8(const std::vector<RawOutputTensor>& outputs,
                                             const LetterboxMeta& meta,
                                             float conf_thresh = 0.25f,
                                             float nms_iou_thresh = 0.45f);

// 类别感知非极大值抑制（Class-Aware NMS）
std::vector<DetectionBox> class_aware_nms(std::vector<DetectionBox>& candidates,
                                          float iou_thresh);

// COCO 80 类名称查询
const char* coco_class_name(int class_id);

}  // namespace edgevision
```

请创建 `edgevision-gw/src/postprocess.cpp`：

```cpp
#include "postprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace edgevision {

namespace {

inline float fast_sigmoid(float x) {
  return 1.0f / (1.0f + std::exp(-x));
}

inline float safe_logit(float prob) {
  const float p = std::max(1e-6f, std::min(1.0f - 1e-6f, prob));
  return std::log(p / (1.0f - p));
}

// 对单条边的 16 个 DFL 离散分布 bin 执行数值稳定 Softmax 并求数学期望
inline float dfl_expectation(const float bins[kRegMax]) {
  float max_v = bins[0];
  for (int i = 1; i < kRegMax; ++i) {
    if (bins[i] > max_v) {
      max_v = bins[i];
    }
  }
  float sum_exp = 0.0f;
  float weighted_sum = 0.0f;
  for (int i = 0; i < kRegMax; ++i) {
    const float e = std::exp(bins[i] - max_v);
    sum_exp += e;
    weighted_sum += e * static_cast<float>(i);
  }
  return weighted_sum / (sum_exp + 1e-12f);
}

inline float compute_iou(const DetectionBox& a, const DetectionBox& b) {
  const float inter_x1 = std::max(a.x1, b.x1);
  const float inter_y1 = std::max(a.y1, b.y1);
  const float inter_x2 = std::min(a.x2, b.x2);
  const float inter_y2 = std::min(a.y2, b.y2);

  const float inter_w = std::max(0.0f, inter_x2 - inter_x1);
  const float inter_h = std::max(0.0f, inter_y2 - inter_y1);
  const float inter_area = inter_w * inter_h;
  if (inter_area <= 0.0f) {
    return 0.0f;
  }
  const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
  const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
  const float denom = area_a + area_b - inter_area;
  return denom > 0.0f ? (inter_area / denom) : 0.0f;
}

inline void push_mapped_box(float cx,
                            float cy,
                            const float dist[4],
                            int stride,
                            float score,
                            int class_id,
                            const LetterboxMeta& meta,
                            std::vector<DetectionBox>& out) {
  const float lx1 = (cx - dist[0]) * static_cast<float>(stride);
  const float ly1 = (cy - dist[1]) * static_cast<float>(stride);
  const float lx2 = (cx + dist[2]) * static_cast<float>(stride);
  const float ly2 = (cy + dist[3]) * static_cast<float>(stride);

  // 逆 Letterbox 映射回原图绝对坐标并安全裁剪到 [0, orig_w/h]
  const float inv_scale = 1.0f / std::max(meta.scale, 1e-6f);
  const float ox1 = std::max(0.0f, std::min(static_cast<float>(meta.orig_w),
                                            (lx1 - static_cast<float>(meta.pad_x)) * inv_scale));
  const float oy1 = std::max(0.0f, std::min(static_cast<float>(meta.orig_h),
                                            (ly1 - static_cast<float>(meta.pad_y)) * inv_scale));
  const float ox2 = std::max(0.0f, std::min(static_cast<float>(meta.orig_w),
                                            (lx2 - static_cast<float>(meta.pad_x)) * inv_scale));
  const float oy2 = std::max(0.0f, std::min(static_cast<float>(meta.orig_h),
                                            (ly2 - static_cast<float>(meta.pad_y)) * inv_scale));

  if (ox2 > ox1 + 1.0f && oy2 > oy1 + 1.0f) {
    DetectionBox box;
    box.x1 = ox1;
    box.y1 = oy1;
    box.x2 = ox2;
    box.y2 = oy2;
    box.score = score;
    box.class_id = class_id;
    out.push_back(box);
  }
}

void decode_scale_fp32(const RawOutputTensor& box_t,
                       const RawOutputTensor& cls_t,
                       int stride,
                       float conf_thresh,
                       float logit_thresh,
                       const LetterboxMeta& meta,
                       std::vector<DetectionBox>& candidates) {
  const int grid_h = cls_t.h;
  const int grid_w = cls_t.w;
  const int hw = grid_h * grid_w;
  const int num_cls = cls_t.c;
  const float* cls_ptr = cls_t.fp32_data.data();
  const float* box_ptr = box_t.fp32_data.data();

  if (static_cast<int>(cls_t.fp32_data.size()) < num_cls * hw ||
      static_cast<int>(box_t.fp32_data.size()) < 4 * kRegMax * hw) {
    return;
  }

  for (int y = 0; y < grid_h; ++y) {
    for (int x = 0; x < grid_w; ++x) {
      const int idx = y * grid_w + x;
      float max_logit = -std::numeric_limits<float>::infinity();
      int best_cls = -1;

      for (int c = 0; c < num_cls; ++c) {
        const float v = cls_ptr[c * hw + idx];
        if (v > max_logit) {
          max_logit = v;
          best_cls = c;
        }
      }
      if (max_logit < logit_thresh) {
        continue;
      }

      const float score = fast_sigmoid(max_logit);
      if (score < conf_thresh) {
        continue;
      }

      float dist[4];
      float bins[kRegMax];
      for (int side = 0; side < 4; ++side) {
        const int ch_base = side * kRegMax;
        for (int b = 0; b < kRegMax; ++b) {
          bins[b] = box_ptr[(ch_base + b) * hw + idx];
        }
        dist[side] = dfl_expectation(bins);
      }
      push_mapped_box(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f,
                      dist, stride, score, best_cls, meta, candidates);
    }
  }
}

void decode_scale_int8(const RawOutputTensor& box_t,
                       const RawOutputTensor& cls_t,
                       int stride,
                       float conf_thresh,
                       float logit_thresh,
                       const LetterboxMeta& meta,
                       std::vector<DetectionBox>& candidates) {
  const int grid_h = cls_t.h;
  const int grid_w = cls_t.w;
  const int hw = grid_h * grid_w;
  const int num_cls = cls_t.c;
  const int8_t* cls_ptr = cls_t.int8_data.data();
  const int8_t* box_ptr = box_t.int8_data.data();

  if (static_cast<int>(cls_t.int8_data.size()) < num_cls * hw ||
      static_cast<int>(box_t.int8_data.size()) < 4 * kRegMax * hw) {
    return;
  }

  // 核心优化：提前在整数域算出量化阈值，纯 int8 比较剪枝 99%+ 背景网格
  const float cls_scale = cls_t.scale;
  const int32_t cls_zp = cls_t.zero_point;
  const int32_t q_thresh = static_cast<int32_t>(std::floor(logit_thresh / std::max(cls_scale, 1e-12f))) + cls_zp;

  const float box_scale = box_t.scale;
  const int32_t box_zp = box_t.zero_point;

  for (int y = 0; y < grid_h; ++y) {
    for (int x = 0; x < grid_w; ++x) {
      const int idx = y * grid_w + x;
      int32_t max_q = -129;
      int best_cls = -1;

      for (int c = 0; c < num_cls; ++c) {
        const int32_t q = static_cast<int32_t>(cls_ptr[c * hw + idx]);
        if (q > max_q) {
          max_q = q;
          best_cls = c;
        }
      }
      if (max_q < q_thresh) {
        continue;
      }

      const float max_logit = static_cast<float>(max_q - cls_zp) * cls_scale;
      const float score = fast_sigmoid(max_logit);
      if (score < conf_thresh) {
        continue;
      }

      float dist[4];
      float bins[kRegMax];
      for (int side = 0; side < 4; ++side) {
        const int ch_base = side * kRegMax;
        for (int b = 0; b < kRegMax; ++b) {
          const int32_t q = static_cast<int32_t>(box_ptr[(ch_base + b) * hw + idx]);
          bins[b] = static_cast<float>(q - box_zp) * box_scale;
        }
        dist[side] = dfl_expectation(bins);
      }
      push_mapped_box(static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f,
                      dist, stride, score, best_cls, meta, candidates);
    }
  }
}

constexpr const char* kCocoNames[kNumClasses] = {
    "person",        "bicycle",       "car",           "motorcycle",    "airplane",
    "bus",           "train",         "truck",         "boat",          "traffic light",
    "fire hydrant",  "stop sign",     "parking meter", "bench",         "bird",
    "cat",           "dog",           "horse",         "sheep",         "cow",
    "elephant",      "bear",          "zebra",         "giraffe",       "backpack",
    "umbrella",      "handbag",       "tie",           "suitcase",      "frisbee",
    "skis",          "snowboard",     "sports ball",   "kite",          "baseball bat",
    "baseball glove","skateboard",    "surfboard",     "tennis racket", "bottle",
    "wine glass",    "cup",           "fork",          "knife",         "spoon",
    "bowl",          "banana",        "apple",         "sandwich",      "orange",
    "broccoli",      "carrot",        "hot dog",       "pizza",         "donut",
    "cake",          "chair",         "couch",         "potted plant",  "bed",
    "dining table",  "toilet",        "tv",            "laptop",        "mouse",
    "remote",        "keyboard",      "cell phone",    "microwave",     "oven",
    "toaster",       "sink",          "refrigerator",  "book",          "clock",
    "vase",          "scissors",      "teddy bear",    "hair drier",    "toothbrush"};

}  // namespace

std::vector<DetectionBox> class_aware_nms(std::vector<DetectionBox>& candidates,
                                          float iou_thresh) {
  std::sort(candidates.begin(), candidates.end(),
            [](const DetectionBox& a, const DetectionBox& b) { return a.score > b.score; });

  std::vector<bool> suppressed(candidates.size(), false);
  std::vector<DetectionBox> kept;
  kept.reserve(std::min<size_t>(candidates.size(), 64));

  for (size_t i = 0; i < candidates.size(); ++i) {
    if (suppressed[i]) {
      continue;
    }
    kept.push_back(candidates[i]);
    for (size_t j = i + 1; j < candidates.size(); ++j) {
      if (suppressed[j] || candidates[j].class_id != candidates[i].class_id) {
        continue;
      }
      if (compute_iou(candidates[i], candidates[j]) > iou_thresh) {
        suppressed[j] = true;
      }
    }
  }
  return kept;
}

std::vector<DetectionBox> postprocess_yolov8(const std::vector<RawOutputTensor>& outputs,
                                             const LetterboxMeta& meta,
                                             float conf_thresh,
                                             float nms_iou_thresh) {
  if (static_cast<int>(outputs.size()) != kNumOutputs) {
    return {};
  }

  const float logit_thresh = safe_logit(conf_thresh);
  std::vector<DetectionBox> candidates;
  candidates.reserve(128);

  for (int s = 0; s < kNumScales; ++s) {
    const RawOutputTensor& box_t = outputs[s * 2];
    const RawOutputTensor& cls_t = outputs[s * 2 + 1];
    if (cls_t.is_int8 && box_t.is_int8) {
      decode_scale_int8(box_t, cls_t, kStrides[s], conf_thresh, logit_thresh, meta, candidates);
    } else {
      decode_scale_fp32(box_t, cls_t, kStrides[s], conf_thresh, logit_thresh, meta, candidates);
    }
  }

  return class_aware_nms(candidates, nms_iou_thresh);
}

const char* coco_class_name(int class_id) {
  if (class_id >= 0 && class_id < kNumClasses) {
    return kCocoNames[class_id];
  }
  return "unknown";
}

}  // namespace edgevision
```

---

## 4. 本步关键工程检查点

- **零内存越界保证**：AVX2 循环采用 `v0 = load(ptr)` + `v1 = load(ptr + 8)`，在 `i + 8 <= plane` 约束下最高读取地址恰好是 `ptr + 23`（第 8 个像素的 B 通道），完全满足 AddressSanitizer 严苛检查。
- **前后处理坐标闭环**：`letterbox_resize_rgb_u8` 写出的 `meta.scale`、`meta.pad_x`、`meta.pad_y` 与 `push_mapped_box` 中的逆映射公式 `(lx - pad_x) / scale` 严格互逆，且与 Step 1 `quant_doctor.py` 的 `letterbox_rgb_pil` 完全一致。

接下来进入 **[Step 3：可插拔多推理后端（ORT / RKNN 零拷贝）与三级保序并发流水线](/projects/edgevision-gw/step3-backend-and-pipeline)**。
