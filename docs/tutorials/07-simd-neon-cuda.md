# 第 07 章：底层算子加速 —— ARM NEON 指令集与 CUDA 入门

> **本章核心目标**：当 NPU 不支持某个自定义算子，或者图像前后处理把 CPU 卡成瓶颈时，能亲手写出 **ARM NEON SIMD 向量化代码** 或 **CUDA 核函数** 的工程师，在面试市场上直接拥有议价权。

---

## 一、 为什么你的 NPU 推理只要 3 ms，前后处理却花了 15 ms？

新手最容易踩的坑是在 ARM 开发板上写一段朴素的双重 `for` 循环做图像归一化 + `HWC -> CHW` 通道拆分：

```cpp
// 反面教材：标量逐像素转换 + 交错跨步写内存（Cache Miss 灾难！）
for (int i = 0; i < H * W; ++i) {
    dst_r[i] = (src_rgb[3 * i + 0] - mean[0]) * scale[0];
    dst_g[i] = (src_rgb[3 * i + 1] - mean[1]) * scale[1];
    dst_b[i] = (src_rgb[3 * i + 2] - mean[2]) * scale[2];
}
```

对于一张 `1920 × 1080` 的图像（约 207 万像素，622 万次浮点减法与乘法），单核 Cortex-A55/A76 标量跑下来往往要 **12 ~ 20 ms**，直接把 300 FPS 的 NPU 拖垮成 50 FPS！

---

## 二、 ARM NEON SIMD 实战：一条指令解交织并加速 6 倍以上

ARM64（AArch64）架构内置了 **32 个 128-bit 宽度的 NEON 向量寄存器（`v0 ~ v31`）**：
- 一个寄存器可以同时装下 **16 个 `uint8_t`**，或者 **8 个 `int16_t` / `float16_t`**，或者 **4 个 `float32_t`**。
- 更绝的是，ARM 专门针对图像 RGB 交错格式设计了硬件级解交织加载指令 **`vld3q_u8`**：一条指令从内存连续读入 48 字节（16 个 RGB 像素），硬件自动帮你把 16 个 R、16 个 G、16 个 B 分拣进三个独立的 128-bit 寄存器！

### 完整可编译 ARM NEON 图像解交织 + 归一化代码

```cpp
// neon_image_preprocess.cpp
// 在 ARM64 Linux (或交叉编译 aarch64-linux-gnu-g++ -O3) 下直接编译运行
#include <cstdint>
#include <cstddef>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

void rgb_hwc_to_chw_norm_neon(
    const uint8_t* __restrict src_rgb,
    float* __restrict dst_chw,
    int num_pixels,
    const float mean[3],
    const float inv_std[3]
) {
    float* dst_r = dst_chw;
    float* dst_g = dst_chw + num_pixels;
    float* dst_b = dst_chw + num_pixels * 2;

    int i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    float32x4_t v_mean_r = vdupq_n_f32(mean[0]);
    float32x4_t v_mean_g = vdupq_n_f32(mean[1]);
    float32x4_t v_mean_b = vdupq_n_f32(mean[2]);

    float32x4_t v_scale_r = vdupq_n_f32(inv_std[0]);
    float32x4_t v_scale_g = vdupq_n_f32(inv_std[1]);
    float32x4_t v_scale_b = vdupq_n_f32(inv_std[2]);

    // 每次循环一次性吞吐 16 个 RGB 像素（48 字节读入，192 字节连续写出）
    for (; i <= num_pixels - 16; i += 16) {
        // 预取后续 Cache Line，隐藏 DRAM 延迟
        __builtin_prefetch(src_rgb + (i + 64) * 3, 0, 1);

        // 硬件自动解交织：rgb.val[0]=16个R, rgb.val[1]=16个G, rgb.val[2]=16个B
        uint8x16x3_t rgb = vld3q_u8(src_rgb + i * 3);

        auto process_channel = [](uint8x16_t u8_vec, float* out_ptr,
                                  float32x4_t v_mean, float32x4_t v_scale) {
            // uint8x16 -> 拆成高低两个 uint16x8
            uint16x8_t u16_low  = vmovl_u8(vget_low_u8(u8_vec));
            uint16x8_t u16_high = vmovl_u8(vget_high_u8(u8_vec));

            // uint16x8 -> 拆成四个 uint32x4 -> 转 float32x4 -> (x - mean) * scale
            float32x4_t f0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_low)));
            float32x4_t f1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_low)));
            float32x4_t f2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(u16_high)));
            float32x4_t f3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(u16_high)));

            vst1q_f32(out_ptr + 0,  vmulq_f32(vsubq_f32(f0, v_mean), v_scale));
            vst1q_f32(out_ptr + 4,  vmulq_f32(vsubq_f32(f1, v_mean), v_scale));
            vst1q_f32(out_ptr + 8,  vmulq_f32(vsubq_f32(f2, v_mean), v_scale));
            vst1q_f32(out_ptr + 12, vmulq_f32(vsubq_f32(f3, v_mean), v_scale));
        };

        process_channel(rgb.val[0], dst_r + i, v_mean_r, v_scale_r);
        process_channel(rgb.val[1], dst_g + i, v_mean_g, v_scale_g);
        process_channel(rgb.val[2], dst_b + i, v_mean_b, v_scale_b);
    }
#endif

    // 尾部不足 16 个像素的标量收尾（Tail Loop 必不可少！）
    for (; i < num_pixels; ++i) {
        dst_r[i] = (static_cast<float>(src_rgb[3 * i + 0]) - mean[0]) * inv_std[0];
        dst_g[i] = (static_cast<float>(src_rgb[3 * i + 1]) - mean[1]) * inv_std[1];
        dst_b[i] = (static_cast<float>(src_rgb[3 * i + 2]) - mean[2]) * inv_std[2];
    }
}
```

### ARM NEON 常用 Intrinsics 命名规律（十秒破译）

无需死记硬背几百个函数名，ARM Intrinsics 全部按词根拼装：`v<操作>[q]_<类型>`：
- `q` 后缀代表 **Quadword（128-bit 满宽寄存器）**；不带 `q` 代表 64-bit 半宽；
- `vld1q_f32` / `vst1q_f32`：连续加载 / 存储 4 个 `float`；
- `vfmaq_f32(acc, a, b)`：**融合乘加（Fused Multiply-Add）** `acc += a * b`，单周期完成 4 次乘和 4 次加（共 8 FLOPs）！
- `vdotq_s32(acc_i32, a_i8, b_i8)`：**ARMv8.2 DotProd 点积神器**，一条指令完成 16 对 `INT8` 乘法并按每 4 个累加进 4 个 `INT32` 通道，`llama.cpp` 与 `ncnn` 在 ARM CPU 上飞快的核心秘密就在于此！

---

## 三、 NVIDIA Jetson / Orin 平台必备：CUDA 核函数加速入门

在车载智驾域控（NVIDIA Orin）或 Jetson 边缘盒上，我们同样用 GPU 的 **CUDA Kernel** 彻底消灭 CPU 图像预处理与自定义激活算子开销。只需牢记三层网格坐标：`Grid -> Block -> Thread`（每 32 个相邻线程组成一个硬件同步锁步执行的 **Warp**）：

```cpp
// cuda_preprocess_kernel.cu
#include <cuda_runtime.h>
#include <cstdint>

__global__ void rgb_to_chw_norm_kernel(
    const uint8_t* __restrict__ src_rgb,
    float* __restrict__ dst_chw,
    int width,
    int height,
    float mean_r, float mean_g, float mean_b,
    float scale_r, float scale_g, float scale_b
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int area = width * height;
    int pix_idx = y * width + x;
    int rgb_idx = pix_idx * 3;

    // Coalesced Memory Write: 相邻 threadIdx.x 写入连续相邻的 float 地址，打满显存带宽！
    dst_chw[pix_idx]            = (static_cast<float>(src_rgb[rgb_idx + 0]) - mean_r) * scale_r;
    dst_chw[area + pix_idx]     = (static_cast<float>(src_rgb[rgb_idx + 1]) - mean_g) * scale_g;
    dst_chw[area * 2 + pix_idx] = (static_cast<float>(src_rgb[rgb_idx + 2]) - mean_b) * scale_b;
}

void launch_rgb_preprocess(
    const uint8_t* d_src, float* d_dst, int w, int h, cudaStream_t stream
) {
    dim3 block(32, 8); // 256 threads per block (8 Warps)
    dim3 grid((w + block.x - 1) / block.x, (h + block.y - 1) / block.y);
    rgb_to_chw_norm_kernel<<<grid, block, 0, stream>>>(
        d_src, d_dst, w, h, 0.f, 0.f, 0.f, 1.f / 255.f, 1.f / 255.f, 1.f / 255.f
    );
}
```

---

## 四、 本章动手实验清单

1. 用向量点积（Dot Product：计算两个长度为 `1,048,576` 的 `float` 数组内积）做一次对比基准测试：分别写标量循环、开启 `-O3` 自动向量化、以及手写 4 路循环展开的 `vfmaq_f32`（或 x86 PC 上的 AVX2 `_mm256_fmadd_ps`），对比实测微秒耗时。
2. 查阅 [Arm Intrinsics 官方交互手册](https://developer.arm.com/architectures/instruction-sets/intrinsics)，搜索 `vdotq_s32`，理解为什么编译 `llama.cpp` 时开启 `-march=armv8.2-a+dotprod+fp16` 能让端侧大模型提速数倍。
