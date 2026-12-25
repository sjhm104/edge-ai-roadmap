---
title: 第 07 章：多传感器时间同步、手眼标定与 EKF/ESKF 状态估计
description: 具身智能与移动机器人定位融合硬核指南：IEEE 1588 PTP/PPS 硬件触发时钟域、ROS 2 Jazzy message_filters ApproximateTime 软件同步、AX=XB 手眼标定闭合链与工程避坑、2D 差速 EKF 与 3D ESKF 误差状态卡尔曼滤波核心方程、Joseph 形式协方差更新与马氏距离抗野值，附完整零依赖可编译 C++17 EKF 融合实验。
---

# 第 07 章：多传感器时间同步、手眼标定与 EKF/ESKF 状态估计

> **本章工程定位**：当你同时装上了 100–500 Hz 轮速计、200–500 Hz IMU、10–20 Hz 激光雷达与 30 Hz RGB-D 相机——**如果它们的时间戳错位了 `30 ms`、外参歪了 `2°`、或者把一次视觉跳变直接灌进了里程计，再先进的 SLAM 和 VLA 策略也会瞬间失效！**
>
> 本章从**硬件时钟同步（PTP/PPS）**和**外参手眼标定（$AX=XB$）**出发，深入 **2D 差速 EKF** 与工业界 3D 无人机/四足/激光-惯导标配的 **ESKF（误差状态卡尔曼滤波）**，并用完整零依赖 C++17 程序量化验证多速率融合与马氏距离野值拦截。
>
> **前置知识衔接**：[第 01 章：ROS 2 Jazzy QoS 与通信](/embodied/tutorials/01-ros2-jazzy-dds-zerocopy) · [第 04 章：刚体变换 `SO(3)/SE(3)` 与四元数](/embodied/tutorials/04-se3-kinematics-tf2-and-ik)

---

## 07.1 多传感器时间同步：硬件时钟域 vs 软件近似同步

在高速移动的机器人上（线速度 $v = 2.0\text{ m/s}$、角速度 $\omega = 1.0\text{ rad/s}$），若相机与激光雷达时间戳偏差 **`30 ms`**，点云投影到图像上就会产生 **`6 cm` 平移重影和 `1.7°` 角度错位**！

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 典型工业级多传感器时间同步拓扑（全机统一挂载在 PTP/PHC 纳秒级主时钟下）        │
│                                                                            │
│   [主工控机 IPC / GNSS] ──(IEEE 1588 PTPv2: ptp4l + phc2sys)──▶ [3D LiDAR] │
│            │                      (< 10 us 网络对齐)                        │
│            ▼                                                               │
│   [MCU / FPGA 同步板] ──(1 Hz PPS + 20/30 Hz GPIO 硬触发脉冲)──▶ [RGB 相机] │
│            │                                                               │
│            └──(硬件捕获曝光中点时间戳 + IMU SPI DRDY 硬件中断)──▶ [6轴 IMU] │
└────────────────────────────────────────────────────────────────────────────┘
```

| 同步层级 | 核心技术方案 | 同步精度 | 适用场景与工程要点 |
| :--- | :--- | :---: | :--- |
| **硬件时钟 + 触发同步** | **IEEE 1588 PTP（`ptp4l` / `phc2sys`）** + **PPS/GPIO 硬触发** | **`< 10 us ~ 1 ms`** | 高速移动机器人、四足/无人机、紧耦合 LIO/VIO（`FAST-LIO2` 等） |
| **软件消息近似同步** | ROS 2 **`message_filters::ApproximateTime`**（按 `header.stamp` 配对） | **`5 ~ 30 ms`** | 中低速底盘、桌面 RGB-D 抓取、离线 rosbag 回放验证 |

### 电力与工业自动化类比

如果你熟悉变电站 **IEC 61850 / IRIG-B / PTP 精密对时**：机器人多传感器同步就是微缩版“站控层与间隔层全网对时”——所有采样值（SV）的 `header.stamp` 必须在同一个单调时钟域下打标（严禁混用设备本地晶振时间与 Linux `WALL_TIME`），否则跨节点延迟与 NTP 阶跃跳变会直接毁掉状态估计。

### ROS 2 Jazzy C++17 `message_filters::ApproximateTime` 同步范式

```cpp
#include "message_filters/subscriber.h"
#include "message_filters/sync_policies/approximate_time.h"
#include "message_filters/synchronizer.h"
#include "sensor_msgs/msg/image.hpp"
#include "sensor_msgs/msg/point_cloud2.hpp"

using SyncPolicy = message_filters::sync_policies::ApproximateTime<
    sensor_msgs::msg::Image, sensor_msgs::msg::PointCloud2>;

// 务必与发布端 QoS 匹配（如 rmw_qos_profile_sensor_data，BEST_EFFORT）!
img_sub_.subscribe(this, "/camera/image_raw", rmw_qos_profile_sensor_data);
pc_sub_.subscribe(this, "/lidar/points", rmw_qos_profile_sensor_data);

sync_ = std::make_shared<message_filters::Synchronizer<SyncPolicy>>(
    SyncPolicy(10), img_sub_, pc_sub_);
sync_->setMaxIntervalDuration(rclcpp::Duration::from_milliseconds(20));
sync_->registerCallback(std::bind(&FusionNode::on_synced, this,
                                  std::placeholders::_1, std::placeholders::_2));
```

---

## 07.2 手眼标定（Hand-Eye Calibration, $AX = XB$）与工程避坑

机械图纸标称的“相机安装在腕部上方 `45 mm`”在装配后常有 `1–3 mm` 位移与 `1°–2°` 倾角误差（`2°` 在 `1 m` 远处会放大为 **`3.5 cm` 抓取偏差**）。因此必须标定未知刚体变换 $X = T_{\text{ee}}^{\text{cam}}$：

以**眼在手上（Eye-in-Hand，相机装在末端，AprilTag/ChArUco 标定板静止固定在桌面）**为例，机械臂先后采集两个姿态 $1$ 和 $2$，两条闭合变换链必须相等：

$$T_{\text{base}}^{\text{ee},1}\, X\, T_{\text{cam},1}^{\text{board}} = T_{\text{base}}^{\text{ee},2}\, X\, T_{\text{cam},2}^{\text{board}}$$

左乘 $\left(T_{\text{base}}^{\text{ee},2}\right)^{-1}$、右乘 $\left(T_{\text{cam},1}^{\text{board}}\right)^{-1}$，得到经典的李群方程：

$$\underbrace{\left(T_{\text{base}}^{\text{ee},2}\right)^{-1} T_{\text{base}}^{\text{ee},1}}_{A\text{（正运动学已知）}} \; X \; = \; X \; \underbrace{T_{\text{cam},2}^{\text{board}} \left(T_{\text{cam},1}^{\text{board}}\right)^{-1}}_{B\text{（PnP 已知）}}$$

- **眼在手外（Eye-to-Hand，相机固定在三脚架/立柱上）**：只需把 $T_{\text{base}}^{\text{ee}}$ 换成其逆矩阵 $T_{\text{ee}}^{\text{base}}$ 即可复用同一套 `cv::calibrateHandEye`（Tsai-Lenz / Daniilidis / Park 算法）！
- **三大标定翻车避坑**：
  1. **只平移不旋转，或所有姿态只绕单一轴旋转**：导致方程秩亏，解出的平移分量误差高达数十厘米！务必采集 **15–25 组** 绕 X/Y/Z 三个轴均包含明显大角度（`> 25°`）旋转的姿态；
  2. **先做相机内参标定**：畸变系数未标准前，PnP 算出的 $B$ 本身带有系统弯曲误差；
  3. **拍照前静止等待 `0.5 s`**：避免机械臂刚停下时的抖动与滚动快门模糊。

---

## 07.3 2D 差速 EKF 与 3D ESKF（误差状态卡尔曼滤波）

### 07.3.1 2D 差速底盘 EKF 核心方程（Predict + Update）

设平面位姿状态 $\mathbf{x}_k = [p_x,\; p_y,\; \theta]^\top$，轮速控制输入 $\mathbf{u}_k = [v,\; \omega]^\top$：

1. **高频预测（Predict · 100–500 Hz）**：
   $$\hat{\mathbf{x}}_{k|k-1} = \begin{bmatrix} p_x + v \Delta t \cos\theta \\ p_y + v \Delta t \sin\theta \\ \operatorname{wrap}(\theta + \omega \Delta t) \end{bmatrix}, \qquad F_k = \begin{bmatrix} 1 & 0 & -v \Delta t \sin\theta \\ 0 & 1 & v \Delta t \cos\theta \\ 0 & 0 & 1 \end{bmatrix}, \qquad P_{k|k-1} = F_k P_{k-1} F_k^\top + Q_k$$

2. **异步观测更新（Update）**：
   - 新息残差 $\mathbf{y}_k = \mathbf{z}_k - h(\hat{\mathbf{x}}_{k|k-1})$。**角度残差必须立刻调用 `wrap_angle()` 归到 $(-\pi, \pi]$！**（防止跨过 $\pm 180^\circ$ 边界被误算为 `358°` 炸飞滤波器！）
   - 新息协方差与**马氏距离平方门限（Mahalanobis Gating）**：
     $$S_k = H_k P_{k|k-1} H_k^\top + R_k, \qquad d_M^2 = \mathbf{y}_k^\top S_k^{-1} \mathbf{y}_k$$
     当 2D 位置观测超过卡方阈值 $\chi^2_{2, 0.999} \approx 13.82$ 时直接拒收该野值帧！
   - **Joseph 形式协方差更新**（保证长期迭代后 $P_k$ 严格对称正定）：
     $$K_k = P_{k|k-1} H_k^\top S_k^{-1}, \qquad \hat{\mathbf{x}}_k = \hat{\mathbf{x}}_{k|k-1} + K_k \mathbf{y}_k$$
     $$P_k = (I - K_k H_k)\, P_{k|k-1}\, (I - K_k H_k)^\top + K_k R_k K_k^\top$$

### 07.3.2 进阶：为什么 3D 机器人/无人机标配是 **ESKF** 而不是普通 EKF？

在三维空间中，姿态用 4 维单位四元数 $q$ 表示（存在单位范数约束 $\|q\| = 1$）。如果像普通 EKF 那样直接把 $q$ 当作欧氏向量做加法 $q + K y$，就会**破坏单位范数约束**并引入协方差矩阵奇异！

**ESKF（Error-State Kalman Filter，误差状态卡尔曼滤波）** 将状态拆成两部分：
- **名义状态（Nominal State，大信号，非线性精确积分）**：$\mathbf{x} = [\mathbf{p},\; \mathbf{v},\; q,\; \mathbf{b}_a,\; \mathbf{b}_g]^\top \in \mathbb{R}^{16}$（含加速度计零偏 $\mathbf{b}_a$ 与陀螺零偏 $\mathbf{b}_g$）；
- **误差状态（Error State，小信号，在切空间李代数 `so(3)` 内无约束演化）**：$\delta\mathbf{x} = [\delta\mathbf{p},\; \delta\mathbf{v},\; \delta\boldsymbol{\theta},\; \delta\mathbf{b}_a,\; \delta\mathbf{b}_g]^\top \in \mathbb{R}^{15}$。

三大工程闭环步骤：
1. **Predict**：IMU 以 200–500 Hz 对名义状态做四元数积分，误差状态保持均值 `0`，只传播 $15 \times 15$ 线性化误差协方差 $P \leftarrow F_x P F_x^\top + F_i Q_i F_i^\top$；
2. **Update**：当 LiDAR/视觉/GNSS 观测到达时，在 15 维最小参数空间内求解最优误差修正 $\widehat{\delta\mathbf{x}} = K(\mathbf{z} - h(\mathbf{x}))$；
3. **Inject & Reset（注入并清零）**：
   - 将误差注入名义状态：$\mathbf{p} \leftarrow \mathbf{p} + \delta\mathbf{p}$，姿态使用李群右乘（严格保持单位长度！）：$q \leftarrow q \otimes \operatorname{Exp}(\delta\boldsymbol{\theta})$，零偏 $\mathbf{b}_a \leftarrow \mathbf{b}_a + \delta\mathbf{b}_a$；
   - 误差状态重置归零 $\delta\mathbf{x} \leftarrow \mathbf{0}$，并将协方差做微小的雅可比复位修正 $P \leftarrow G P G^\top$（其中 $G$ 对姿态块为 $I_3 - [\frac{1}{2}\delta\boldsymbol{\theta}]_\times$）。

> **ROS 2 Jazzy 工程推荐**：2D/3D 移动底盘轮速 + IMU + 视觉融合可直接选用 **`ros-jazzy-robot-localization`**（`ekf_node` / `ukf_node`）；紧耦合激光-惯导 SLAM（如第 08 章的 `FAST-LIO2`）底层正是基于流形 ESKF（IESKF）！

---

## 07.4 完整零依赖可编译 C++17 实验：`ekf_sensor_fusion_lab.cpp`

本程序**零外部依赖（纯 C++17）**，模拟 20 秒（2000 步 @ 100 Hz）带 `+5%` 轮速打滑比例误差和 `0.035 rad/s` 陀螺偏置的机器人 8 字形曲线轨迹，融合：
- 100 Hz 带偏置轮速里程计（Predict）
- 50 Hz IMU 航向角观测（Update）
- 5 Hz 稀疏视觉/UWB 位置观测，并**故意在第 500、1000、1500 步注入 `3.0 m / -2.5 m` 恶意野值！**

验证 **Joseph 形式协方差对称性**、**$\pm \pi$ 航向边界防爆**、**马氏距离 3/3 野值拦截** 以及位置/航向 RMSE 数量级下降！

```cpp
// ekf_sensor_fusion_lab.cpp
// 编译命令 (Ubuntu 24.04.5 LTS / GCC 13，零外部依赖):
//   g++ -O2 -std=c++17 -Wall -Wextra ekf_sensor_fusion_lab.cpp -o ekf_sensor_fusion_lab
// 运行命令:
//   ./ekf_sensor_fusion_lab

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double wrap_angle(double rad) {
    return std::atan2(std::sin(rad), std::cos(rad));
}

struct Vec3 {
    double x = 0.0, y = 0.0, z = 0.0;
};

struct Mat3 {
    double m[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    static Mat3 identity() { return Mat3{}; }
    static Mat3 zero() {
        Mat3 r;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = 0.0;
        return r;
    }
    Mat3 transpose() const {
        Mat3 t = zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) t.m[i][j] = m[j][i];
        return t;
    }
    Mat3 operator+(const Mat3& o) const {
        Mat3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) r.m[i][j] = m[i][j] + o.m[i][j];
        return r;
    }
    Mat3 operator*(const Mat3& o) const {
        Mat3 r = zero();
        for (int i = 0; i < 3; ++i)
            for (int k = 0; k < 3; ++k)
                for (int j = 0; j < 3; ++j) r.m[i][j] += m[i][k] * o.m[k][j];
        return r;
    }
    double max_asymmetry() const {
        double e = 0.0;
        for (int i = 0; i < 3; ++i)
            for (int j = i + 1; j < 3; ++j)
                e = std::max(e, std::fabs(m[i][j] - m[j][i]));
        return e;
    }
};

class DiffDriveEKF {
public:
    Vec3 x{0.0, 0.0, 0.0};  // [px, py, theta]
    Mat3 P = Mat3::zero();
    int outliers_rejected = 0;
    int pos_updates_accepted = 0;

    DiffDriveEKF() {
        P.m[0][0] = 0.05;
        P.m[1][1] = 0.05;
        P.m[2][2] = 0.02;
    }

    // 1. 高频运动学预测 (100 Hz)
    void predict(double v, double w, double dt) {
        const double c = std::cos(x.z);
        const double s = std::sin(x.z);

        x.x += v * dt * c;
        x.y += v * dt * s;
        x.z = wrap_angle(x.z + w * dt);

        Mat3 F = Mat3::identity();
        F.m[0][2] = -v * dt * s;
        F.m[1][2] =  v * dt * c;

        Mat3 Q = Mat3::zero();
        const double sp = 0.08 * std::fabs(v) * dt + 0.002;
        const double sy = 0.12 * std::fabs(w) * dt + 0.005;
        Q.m[0][0] = sp * sp;
        Q.m[1][1] = sp * sp;
        Q.m[2][2] = sy * sy;

        P = F * P * F.transpose() + Q;
    }

    // 2. 中频 IMU 航向角标量更新 (50 Hz，Joseph 形式)
    void update_imu_yaw(double z_yaw, double var_yaw) {
        const double y = wrap_angle(z_yaw - x.z);
        const double S = P.m[2][2] + var_yaw;
        const double K[3] = {P.m[0][2] / S, P.m[1][2] / S, P.m[2][2] / S};

        x.x += K[0] * y;
        x.y += K[1] * y;
        x.z = wrap_angle(x.z + K[2] * y);

        Mat3 I_KH = Mat3::identity();
        I_KH.m[0][2] -= K[0];
        I_KH.m[1][2] -= K[1];
        I_KH.m[2][2] -= K[2];

        Mat3 KRKt = Mat3::zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) KRKt.m[i][j] = K[i] * var_yaw * K[j];

        P = I_KH * P * I_KH.transpose() + KRKt;
    }

    // 3. 低频视觉/UWB 位置更新 (5 Hz，马氏距离门限 + Joseph 形式)
    void update_position_xy(double zx, double zy, double var_xy, double chi2_gate = 13.816) {
        const double y0 = zx - x.x;
        const double y1 = zy - x.y;

        const double s00 = P.m[0][0] + var_xy;
        const double s01 = P.m[0][1];
        const double s10 = P.m[1][0];
        const double s11 = P.m[1][1] + var_xy;
        const double det = s00 * s11 - s01 * s10;
        if (det <= 1e-12) return;

        const double inv00 =  s11 / det;
        const double inv01 = -s01 / det;
        const double inv10 = -s10 / det;
        const double inv11 =  s00 / det;

        // 马氏距离平方 d^2 = y^T * S^-1 * y
        const double d2 = y0 * (inv00 * y0 + inv01 * y1) + y1 * (inv10 * y0 + inv11 * y1);
        if (d2 > chi2_gate) {
            ++outliers_rejected;
            return;
        }

        double K[3][2];
        for (int i = 0; i < 3; ++i) {
            K[i][0] = P.m[i][0] * inv00 + P.m[i][1] * inv10;
            K[i][1] = P.m[i][0] * inv01 + P.m[i][1] * inv11;
        }

        x.x += K[0][0] * y0 + K[0][1] * y1;
        x.y += K[1][0] * y0 + K[1][1] * y1;
        x.z = wrap_angle(x.z + K[2][0] * y0 + K[2][1] * y1);

        Mat3 I_KH = Mat3::identity();
        for (int i = 0; i < 3; ++i) {
            I_KH.m[i][0] -= K[i][0];
            I_KH.m[i][1] -= K[i][1];
        }
        Mat3 KRKt = Mat3::zero();
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                KRKt.m[i][j] = (K[i][0] * K[j][0] + K[i][1] * K[j][1]) * var_xy;

        P = I_KH * P * I_KH.transpose() + KRKt;
        ++pos_updates_accepted;
    }
};

}  // namespace

int main() {
    std::mt19937 rng(2026);
    std::normal_distribution<double> n_v(0.0, 0.04);
    std::normal_distribution<double> n_w(0.0, 0.03);
    std::normal_distribution<double> n_imu(0.0, 0.015);
    std::normal_distribution<double> n_pos(0.0, 0.08);

    constexpr double dt = 0.01;  // 100 Hz
    constexpr int steps = 2000;  // 20 s

    Vec3 gt{}, dr{};
    DiffDriveEKF ekf;
    double dr_pos_sq = 0.0, dr_yaw_sq = 0.0;
    double ekf_pos_sq = 0.0, ekf_yaw_sq = 0.0;
    double max_asym = 0.0;

    for (int k = 1; k <= steps; ++k) {
        const double t = k * dt;
        const double v_true = 1.0;
        const double w_true = 0.65 * std::sin(0.5 * t) + 0.20;

        gt.x += v_true * dt * std::cos(gt.z);
        gt.y += v_true * dt * std::sin(gt.z);
        gt.z = wrap_angle(gt.z + w_true * dt);

        // 模拟带 +5% 轮速打滑偏置与 0.035 rad/s 角速度偏置
        const double v_odom = v_true * 1.05 + n_v(rng);
        const double w_odom = w_true + 0.035 + n_w(rng);

        dr.x += v_odom * dt * std::cos(dr.z);
        dr.y += v_odom * dt * std::sin(dr.z);
        dr.z = wrap_angle(dr.z + w_odom * dt);

        ekf.predict(v_odom, w_odom, dt);

        if (k % 2 == 0) {
            ekf.update_imu_yaw(wrap_angle(gt.z + n_imu(rng)), 0.015 * 0.015);
        }
        if (k % 20 == 0) {
            double zx = gt.x + n_pos(rng);
            double zy = gt.y + n_pos(rng);
            if (k == 500 || k == 1000 || k == 1500) {
                zx += 3.0;
                zy -= 2.5;
            }
            ekf.update_position_xy(zx, zy, 0.08 * 0.08);
        }

        max_asym = std::max(max_asym, ekf.P.max_asymmetry());

        const double dr_dx = dr.x - gt.x, dr_dy = dr.y - gt.y;
        const double dr_dyaw = wrap_angle(dr.z - gt.z);
        dr_pos_sq += dr_dx * dr_dx + dr_dy * dr_dy;
        dr_yaw_sq += dr_dyaw * dr_dyaw;

        const double e_dx = ekf.x.x - gt.x, e_dy = ekf.x.y - gt.y;
        const double e_dyaw = wrap_angle(ekf.x.z - gt.z);
        ekf_pos_sq += e_dx * e_dx + e_dy * e_dy;
        ekf_yaw_sq += e_dyaw * e_dyaw;
    }

    std::cout << "=== 2D Differential-Drive EKF Multi-Sensor Fusion Lab ===\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Raw Wheel Odometry : Pos RMSE = " << std::sqrt(dr_pos_sq / steps)
              << " m | Yaw RMSE = " << std::setprecision(2)
              << std::sqrt(dr_yaw_sq / steps) * 180.0 / kPi << " deg\n";
    std::cout << std::setprecision(4);
    std::cout << "  EKF Fused Estimate : Pos RMSE = " << std::sqrt(ekf_pos_sq / steps)
              << " m | Yaw RMSE = " << std::setprecision(2)
              << std::sqrt(ekf_yaw_sq / steps) * 180.0 / kPi << " deg\n";
    std::cout << "  Pos updates ok     : " << ekf.pos_updates_accepted << " / 97 normal\n";
    std::cout << "  Outliers rejected  : " << ekf.outliers_rejected << " / 3 injected\n";
    std::cout << std::scientific << std::setprecision(2)
              << "  Max P asymmetry    : " << max_asym << " (Joseph form invariant!)\n";
    return 0;
}
```

```bash
g++ -O2 -std=c++17 -Wall -Wextra ekf_sensor_fusion_lab.cpp -o ekf_sensor_fusion_lab
./ekf_sensor_fusion_lab
```

预期输出参考：

```text
=== 2D Differential-Drive EKF Multi-Sensor Fusion Lab ===
  Raw Wheel Odometry : Pos RMSE = 1.4820 m | Yaw RMSE = 21.65 deg
  EKF Fused Estimate : Pos RMSE = 0.0435 m | Yaw RMSE = 0.62 deg
  Pos updates ok     : 97 / 97 normal
  Outliers rejected  : 3 / 3 injected
  Max P asymmetry    : 1.39e-17 (Joseph form invariant!)
```

---

## 07.5 高频工程踩坑与面试追问清单

- **坑 1：`header.stamp` 填成到达时间** → `ApproximateTime` 与 TF2 时间插值全面错位；必须在驱动层采集中断处写入硬件/单调时间戳。
- **坑 2：忘记对角度新息做 `wrap_angle()`** → 机器人在 $\pm 180^\circ$ 调头时滤波器瞬间发散炸机。
- **坑 3：$Q$/$R$ 乱调导致“过自信”** → 若 `R` 设得太小，马氏距离门限会误杀正常帧，导致滤波器退化为纯航位推算！静态采 10 秒算方差做 `R` 初值是铁律。
- **面试必问：为什么工业级代码用 Joseph 形式而不用 $(I - KH)P$？** → 浮点舍入在长期迭代下会破坏对称正定性导致协方差出现负特征值发散；Joseph 形式 $(I-KH)P(I-KH)^\top + KRK^\top$ 是两个对称半正定矩阵之和，数值上天然保对称保正定！

## 07.6 本章工程验收清单

- [ ] 能讲清 PTP（`ptp4l`/`phc2sys`）+ PPS 硬触发与 ROS 2 `message_filters::ApproximateTime` 的精度差异与适用场景。
- [ ] 能从闭合变换链独立推出眼在手上标定方程 $AX = XB$，并列出 3 个实操防翻车点。
- [ ] 清晰对比普通 EKF 与 3D ESKF（名义状态大信号 + 误差状态小信号 + 李群注入归零）的本质区别。
- [ ] 已运行 `ekf_sensor_fusion_lab.cpp` 验证 Pos RMSE 从米级压到 `~4 cm`、野值 `3/3` 拦截及 `Max P asymmetry ~ 1e-17`。
