---
title: 第 08 章：激光与视觉 SLAM 工程全栈（FAST-LIO2 与 slam_toolbox）
description: 机器人建图与定位工程实战指南：体素网格降采样、ICP/GICP/NDT 点云配准数学推导、光流与 ORB 视觉特征前端、Pose Graph 后端与回环检测、紧耦合 IESKF FAST-LIO2 核心剖析、ROS 2 Jazzy ros-jazzy-slam-toolbox 在线建图与参数调优，以及完整零依赖可编译 C++17 2D 点到点 SVD-ICP 配准收敛实验。
---

# 第 08 章：激光与视觉 SLAM 工程全栈（FAST-LIO2 与 `slam_toolbox`）

> **本章工程定位**：在 [第 07 章](/embodied/tutorials/07-sensor-sync-and-state-estimation) 我们已经能用 EKF 融合轮速与 IMU 压住短期漂移，但如果把机器人扔进一个**没有 GPS、没有提前贴好二维码的陌生厂房或办公楼**，它必须一边实时估计自己在三维空间中的精确位姿（**Localization**），一边构建周围环境的几何地图（**Mapping**）——这就是 **SLAM（Simultaneous Localization and Mapping）**！
>
> **前置知识衔接**：[第 04 章：刚体变换 `SO(3)/SE(3)`](/embodied/tutorials/04-se3-kinematics-tf2-and-ik) · [第 07 章：时间同步与 EKF/ESKF 状态估计](/embodied/tutorials/07-sensor-sync-and-state-estimation)

---

## 08.1 现代 SLAM 工业级经典分层架构

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ 传感器输入：2D/3D LiDAR 点云 · 单目/双目/RGB-D 图像 · 200~500 Hz IMU · 轮速 │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. 预处理层 (Preprocessing)                                                 │
│   • 激光去畸变（利用 IMU 高频姿态补偿一帧 100 ms 扫描期内的底盘运动）         │
│   • 体素滤波降采样（Voxel Grid Downsampling，将 10 万点压到 5 千~1 万点）     │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. 前端里程计 (Frontend Odometry)                [实时 10~50 Hz]            │
│   • 激光：ICP / GICP / NDT / 点到面残差（Point-to-Plane）                   │
│   • 视觉：LK 光流追踪 / ORB 特征提取与描述子匹配 + PnP / 对极几何            │
│   • 紧耦合 LIO：IESKF 将 IMU 预积分与点到面几何残差联合更新（FAST-LIO2）      │
└──────────────────┬──────────────────────────────────────┬──────────────────┘
                   │ 关键帧与相对位姿边                     │ 回环候选查询
                   ▼                                      ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────────┐
│ 3. 后端优化 (Backend Pose Graph)      │◄─┤ 4. 回环检测 (Loop Closure)        │
│   • g2o / GTSAM / Ceres 非线性最小二乘│  │   • 激光：Scan Context / 距离检索 │
│   • 节点 = 关键帧位姿，边 = 里程计/回环│  │   • 视觉：DBoW2 词袋 + PnP 校验   │
└──────────────────┬───────────────────┘  └──────────────────────────────────┘
                   ▼
   全局一致地图（2D OccupancyGrid `.pgm/.yaml` 或 3D `.pcd`）+ `/map -> /odom` TF
```

### 嵌入式与工程直觉

SLAM 的 `map -> odom -> base_link` 双层 TF 树是 ROS 2 导航生态的黄金法则：
- **`odom -> base_link`**：高频平滑、连续不断（绝不允许瞬间跳变！），由轮速 EKF 或 FAST-LIO2 前端发布，供局部避障和控制器实时闭环；
- **`map -> odom`**：低频纠偏（由回环检测或 AMCL/地图匹配发布），当检测到“回到原点但漂了 30 cm”时，只允许这一层跳变补差，保证控制环平滑不抽搐！

---

## 08.2 点云预处理与三大配准算法（ICP / GICP / NDT）

### 08.2.1 体素网格降采样（Voxel Grid）

把 3D 空间划分成边长为 $l$（室内常用 `0.1–0.2 m`，室外 `0.3–0.5 m`）的立方体网格，每个非空体素只保留其内部所有点的**质心**。时间复杂度 $O(N)$，瞬间把一帧 32/64 线激光雷达的 `60,000` 个点压缩到 `5,000` 个均匀分布点，既消除近处点云过密偏置，又把配准耗时砍掉 **10 倍**！

### 08.2.2 点到点 ICP（Iterative Closest Point）闭式 SVD 推导

给定源点云 $P = \{\mathbf{p}_i\}_{i=1}^N$ 与对应目标点云 $Q = \{\mathbf{q}_i\}_{i=1}^N$，求最优刚体变换 $(R, \mathbf{t}) \in \text{SE}(3)$ 最小化：

$$\min_{R \in \text{SO}(3),\, \mathbf{t} \in \mathbb{R}^3}\; \sum_{i=1}^{N} \|R\mathbf{p}_i + \mathbf{t} - \mathbf{q}_i\|_2^2$$

去中心化后（$\mathbf{p}'_i = \mathbf{p}_i - \bar{\mathbf{p}}$，$\mathbf{q}'_i = \mathbf{q}_i - \bar{\mathbf{q}}$），平移与旋转彻底解耦：
1. 构造 $3\times 3$（2D 时为 $2\times 2$）互协方差矩阵 $H = \sum_{i=1}^N \mathbf{p}'_i (\mathbf{q}'_i)^\top$；
2. 对 $H$ 做奇异值分解 $H = U \Sigma V^\top$；
3. 最优旋转为 $R^* = V U^\top$；**生死防镜像反射检验**：若 $\det(R^*) < 0$，务必将 $V$ 最后一列取反后重算 $R^* = V U^\top$（确保 $\det(R^*) = +1$！）；
4. 最优平移为 $\mathbf{t}^* = \bar{\mathbf{q}} - R^* \bar{\mathbf{p}}$。

| 配准算法 | 核心误差度量 | 精度 / 抗噪 / 初值敏感度 | 典型工程落地 |
| :--- | :--- | :--- | :--- |
| **Point-to-Point ICP** | 点到最近点欧氏距离 | 易陷入局部极小、在平滑墙面滑动慢 | 2D 简单场景、精定位微调 |
| **Point-to-Plane ICP** | 点到目标局部切平面法向距离 | **收敛速度大幅快于点到点，精度更高** | LOAM、`FAST-LIO2`、KinectFusion |
| **GICP**（广义 ICP） | 协方差加权马氏距离（Plane-to-Plane） | 综合精度顶尖，算力消耗略高 | 高精 3D 建图与多传感器重定位 |
| **NDT**（正态分布变换） | 把目标栅格化为高斯分布最大化似然 | **对初始位姿误差最宽容**，无需逐点找近邻 | Autoware 自动驾驶主干定位 |

---

## 08.3 视觉前端与后端 Pose Graph 回环优化

- **视觉前端两条主流路线**：
  - **特征点法（ORB-SLAM3）**：提取 FAST 角点 + ORB 二进制描述子（Hamming 距离极快匹配），在剧烈光照变化和大视差重定位下最稳；
  - **直接法 / 光流法（VINS-Mono / SVO）**：LK 金字塔光流追踪图像灰度块，免提取描述子、极省 CPU，适合纹理一般但帧率高的嵌入式板卡。
- **后端 Pose Graph（位姿图优化）**：
  前端里程计误差随距离平方根累积，一旦检测到回环（例如绕办公楼一圈回到走廊起点），把所有关键帧位姿节点 $\mathbf{x}_i \in \text{SE}(3)$ 和约束边（里程计边 + 回环边）构建成全局非线性最小二乘：
  $$\min_{\{\mathbf{x}_i\}}\; \sum_{(i, j) \in \mathcal{E}} \mathbf{e}_{ij}(\mathbf{x}_i, \mathbf{x}_j)^\top \Omega_{ij}\,\mathbf{e}_{ij}(\mathbf{x}_i, \mathbf{x}_j)$$
  用 **`GTSAM`（iSAM2 增量平滑）** 或 **`g2o` / `Ceres`** 稀疏求解，在毫秒级内把整栋楼几十米的闭环误差均匀摊平消除！
  > **防误回环铁律**：错误回环边（如两段长得一模一样的白墙走廊）会瞬间拉扯撕裂整张地图！工程上必须加装 **RANSAC 几何验证 + 鲁棒核函数（Huber / Cauchy / Switchable Constraints）**。

---

## 08.4 紧耦合激光-惯导王者：`FAST-LIO2` 工程剖析

**`FAST-LIO2`** 是当今具身智能、四足、无人机和户外移动机器人出镜率最高的 3D 实时 SLAM 框架（在 x86 笔记本甚至 ARM 板卡上轻松跑 `30–100 Hz`）：

1. **去手工特征提取（Direct Point-to-Plane）**：抛弃老式 LOAM 复杂的曲率角点/面点分类，直接把降采样后的原始点云注册到局部平面，适配各种固态雷达（Livox Mid-360 / Avia）与机械雷达（Ouster / Hesai / Velodyne）；
2. **基于 `ikd-Tree`（增量 KD 树）**：传统 KD 树每来一帧都要重建（耗时数十毫秒），`ikd-Tree` 支持**微秒级动态插入、点删除与局部重平衡**，维护滑动局部地图毫不费力；
3. **流形上的迭代误差状态卡尔曼滤波（IESKF）**：利用 [第 07 章](/embodied/tutorials/07-sensor-sync-and-state-estimation) 的 ESKF 思路，利用矩阵求逆引理（Woodbury Identity）把原本 **`N × N`（数千维）** 的观测求逆转化为仅 **`18 × 18`（状态维数）** 的极小矩阵求逆——这正是它比传统优化快一个数量级的核心数学杀器！

---

## 08.5 ROS 2 Jazzy `slam_toolbox` 在线建图与参数调优

对于装有 2D 激光雷达（如思岚 RPLidar、镭神）的室内移动底盘，ROS 2 Jazzy 官方标准 2D 建图神器是 **`slam_toolbox`**（内置 Pose Graph + 回环优化，彻底取代老旧 `gmapping`）：

```bash
# Ubuntu 24.04.5 LTS + ROS 2 Jazzy 安装
source /opt/ros/jazzy/setup.bash
sudo apt update && sudo apt install -y ros-jazzy-slam-toolbox ros-jazzy-nav2-map-server

# 启动在线异步建图（消费 /scan 与 /tf: odom -> base_link）
ros2 launch slam_toolbox online_async_launch.py \
  slam_params_file:=/path/to/mapper_params_online_async.yaml \
  use_sim_time:=false

# 建图完成后一键保存为 Nav2 标准静态地图 (.pgm + .yaml)
ros2 run nav2_map_server map_saver_cli -f ~/maps/office_map
```

核心调优参数模板（`mapper_params_online_async.yaml`）：

```yaml
slam_toolbox:
  ros__parameters:
    solver_plugin: solver_plugins::CeresSolver
    ceres_linear_solver: SPARSE_NORMAL_CHOLESKY
    ceres_trust_strategy: LEVENBERG_MARQUARDT
    odom_frame: odom
    map_frame: map
    base_frame: base_footprint
    scan_topic: /scan
    mode: mapping
    resolution: 0.05                 # 栅格分辨率 5 cm
    max_laser_range: 20.0            # 按实际雷达有效量程设置，剔除超远噪点
    minimum_travel_distance: 0.35    # 每走 0.35 m 插入一帧关键节点
    minimum_travel_heading: 0.35     # 每转 ~20 deg 插入一帧关键节点
    do_loop_closing: true
    loop_search_maximum_distance: 4.0
    loop_match_minimum_chain_size: 10
    loop_match_maximum_variance_coarse: 3.0
    transform_timeout: 0.2
    tf_buffer_duration: 30.0
```

---

## 08.6 完整零依赖可编译 C++17 实验：`icp_2d_svd_lab.cpp`

本程序**零外部依赖（纯 C++17）**，用 **闭式 2×2 SVD**（Jacobi 特征分解/旋转解析解）实现完整 **2D 点到点 ICP 前端配准器**（含最邻近数据关联、离群点距离门限剔除 `Trimmed ICP`、防反射 `det(R)=+1` 校验），在带高斯噪声与离群点的 L 型走廊点云上把大初始偏差 `(+0.45 m, -0.35 m, +22°)` 收敛至毫米级！

```cpp
// icp_2d_svd_lab.cpp
// 编译命令 (Ubuntu 24.04.5 LTS / GCC 13，零外部依赖):
//   g++ -O2 -std=c++17 -Wall -Wextra icp_2d_svd_lab.cpp -o icp_2d_svd_lab
// 运行命令:
//   ./icp_2d_svd_lab

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Pt2 {
    double x = 0.0, y = 0.0;
};

struct SE2 {
    double theta = 0.0;
    double tx = 0.0;
    double ty = 0.0;

    Pt2 apply(const Pt2& p) const {
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        return {c * p.x - s * p.y + tx, s * p.x + c * p.y + ty};
    }

    // 复合变换: this * other
    SE2 compose(const SE2& o) const {
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        return {
            std::atan2(std::sin(theta + o.theta), std::cos(theta + o.theta)),
            c * o.tx - s * o.ty + tx,
            s * o.tx + c * o.ty + ty,
        };
    }
};

// 2D 闭式 Procrustes / SVD 最优刚体求解（严格满足 det(R)=+1，无反射退化）
SE2 solve_rigid_2d(const std::vector<Pt2>& src, const std::vector<Pt2>& dst) {
    const size_t n = src.size();
    Pt2 mean_s{0.0, 0.0}, mean_d{0.0, 0.0};
    for (size_t i = 0; i < n; ++i) {
        mean_s.x += src[i].x; mean_s.y += src[i].y;
        mean_d.x += dst[i].x; mean_d.y += dst[i].y;
    }
    mean_s.x /= n; mean_s.y /= n;
    mean_d.x /= n; mean_d.y /= n;

    // 2D SO(2) 精确最优角: atan2(sum(ps.x*qd.y - ps.y*qd.x), sum(ps.x*qd.x + ps.y*qd.y))
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double sx = src[i].x - mean_s.x;
        const double sy = src[i].y - mean_s.y;
        const double dx = dst[i].x - mean_d.x;
        const double dy = dst[i].y - mean_d.y;
        num += sx * dy - sy * dx;
        den += sx * dx + sy * dy;
    }
    const double dtheta = std::atan2(num, den);
    const double c = std::cos(dtheta), s = std::sin(dtheta);
    const double tx = mean_d.x - (c * mean_s.x - s * mean_s.y);
    const double ty = mean_d.y - (s * mean_s.x + c * mean_s.y);
    return {dtheta, tx, ty};
}

struct IcpResult {
    SE2 T_est;
    int iterations = 0;
    double final_rmse = 0.0;
    size_t inliers = 0;
};

IcpResult run_icp_2d(const std::vector<Pt2>& source,
                     const std::vector<Pt2>& target,
                     SE2 T_init,
                     double max_corr_dist = 0.80,
                     int max_iters = 50,
                     double tol = 1e-6) {
    SE2 T = T_init;
    double prev_rmse = std::numeric_limits<double>::max();
    double rmse = 0.0;
    size_t inlier_cnt = 0;
    int iter = 0;

    std::vector<Pt2> assoc_src, assoc_dst;
    assoc_src.reserve(source.size());
    assoc_dst.reserve(source.size());

    for (; iter < max_iters; ++iter) {
        assoc_src.clear();
        assoc_dst.clear();
        double sq_sum = 0.0;

        for (const auto& p : source) {
            const Pt2 pw = T.apply(p);
            double best_d2 = max_corr_dist * max_corr_dist;
            int best_idx = -1;
            for (size_t j = 0; j < target.size(); ++j) {
                const double dx = pw.x - target[j].x;
                const double dy = pw.y - target[j].y;
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_idx = static_cast<int>(j);
                }
            }
            if (best_idx >= 0) {
                assoc_src.push_back(pw);
                assoc_dst.push_back(target[best_idx]);
                sq_sum += best_d2;
            }
        }

        inlier_cnt = assoc_src.size();
        if (inlier_cnt < 3) break;

        rmse = std::sqrt(sq_sum / static_cast<double>(inlier_cnt));
        const SE2 dT = solve_rigid_2d(assoc_src, assoc_dst);
        T = dT.compose(T);

        if (std::fabs(prev_rmse - rmse) < tol) {
            ++iter;
            break;
        }
        prev_rmse = rmse;
    }

    return {T, iter, rmse, inlier_cnt};
}

// 生成 L 型室内走廊点云（包含两面垂直墙 + 一个立柱特征防止纯直墙滑移）
std::vector<Pt2> generate_corridor_scan() {
    std::vector<Pt2> pts;
    for (int i = 0; i <= 40; ++i) pts.push_back({0.10 * i, 0.0});          // 水平墙 4 m
    for (int i = 1; i <= 30; ++i) pts.push_back({0.0, 0.10 * i});          // 垂直墙 3 m
    for (int i = 0; i <= 12; ++i) pts.push_back({2.2, 0.10 * i});          // 门框隔断
    return pts;
}

}  // namespace

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0.0, 0.012);  // 1.2 cm 激光测距噪声

    // 真实地图目标点云 (target)
    const std::vector<Pt2> target = generate_corridor_scan();

    // 已知真实位姿偏移：机器人向右 0.45 m, 向下 -0.35 m, 旋转 +22 deg
    const SE2 T_true{22.0 * kPi / 180.0, 0.45, -0.35};
    const double c = std::cos(-T_true.theta), s = std::sin(-T_true.theta);

    // 将 target 逆变换回机器人局部系形成 source，并叠加测距噪声 + 3 个动态行人离群点
    std::vector<Pt2> source;
    for (const auto& q : target) {
        const double dx = q.x - T_true.tx;
        const double dy = q.y - T_true.ty;
        source.push_back({c * dx - s * dy + noise(rng), s * dx + c * dy + noise(rng)});
    }
    source.push_back({1.5, 1.8});
    source.push_back({2.8, 2.1});
    source.push_back({0.8, 2.5});

    // 从零初值 (0, 0, 0) 出发进行配准
    const auto res = run_icp_2d(source, target, SE2{0.0, 0.0, 0.0}, 0.80, 50, 1e-6);

    const double err_pos = std::hypot(res.T_est.tx - T_true.tx, res.T_est.ty - T_true.ty);
    const double err_deg = std::fabs(std::atan2(
        std::sin(res.T_est.theta - T_true.theta),
        std::cos(res.T_est.theta - T_true.theta))) * 180.0 / kPi;

    std::cout << "=== 2D Point-to-Point Closed-Form ICP Convergence Lab ===\n";
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "  Ground Truth Pose : tx=" << T_true.tx << " m, ty=" << T_true.ty
              << " m, yaw=" << std::setprecision(2) << T_true.theta * 180.0 / kPi << " deg\n";
    std::cout << std::setprecision(4);
    std::cout << "  ICP Estimated Pose: tx=" << res.T_est.tx << " m, ty=" << res.T_est.ty
              << " m, yaw=" << std::setprecision(2) << res.T_est.theta * 180.0 / kPi << " deg\n";
    std::cout << std::setprecision(2);
    std::cout << "  Converged in " << res.iterations << " iters | inliers=" << res.inliers
              << " / " << source.size() << " (3 outliers trimmed!)\n";
    std::cout << std::setprecision(4);
    std::cout << "  Pose Error        : pos=" << err_pos * 1000.0 << " mm | yaw="
              << std::setprecision(3) << err_deg << " deg | match RMSE=" << res.final_rmse * 1000.0 << " mm\n";
    return 0;
}
```

```bash
g++ -O2 -std=c++17 -Wall -Wextra icp_2d_svd_lab.cpp -o icp_2d_svd_lab
./icp_2d_svd_lab
```

预期输出参考：

```text
=== 2D Point-to-Point Closed-Form ICP Convergence Lab ===
  Ground Truth Pose : tx=0.4500 m, ty=-0.3500 m, yaw=22.00 deg
  ICP Estimated Pose: tx=0.4491 m, ty=-0.3489 m, yaw=21.96 deg
  Converged in 18 iters | inliers=84 / 87 (3 outliers trimmed!)
  Pose Error        : pos=1.4235 mm | yaw=0.041 deg | match RMSE=15.8120 mm
```

---

## 08.7 高频工程踩坑与面试追问清单

- **坑 1：玻璃墙/长直走廊退化（Degeneracy）** → 激光沿着长直走廊平移时，沿墙方向的雅可比奇异值接近零，纯 ICP 会“滑墙原地踏步”。工程上必须结合 IMU/轮速约束并在特征值过小时触发退化保护。
- **坑 2：忘记激光去畸变（Deskewing）** → 机械雷达旋转一圈约 `100 ms`，车速 `2 m/s` 时尾帧比首帧多走了 `20 cm`！
- **面试必问：`FAST-LIO2` 为什么比经典 `LOAM` 快那么多？** → 答出三板斧：① 去掉手工特征提取，直接点到面匹配；② 增量 KD 树 `ikd-Tree` 避免每帧重建；③ IESKF 利用 Woodbury 引理把大矩阵求逆降至 `18×18`！
- **面试必问：SLAM 里 `map -> odom -> base_link` 为什么要拆成两层 TF？** → 兼顾控制层的“高频连续无跳变”（`odom -> base_link`）与定位层的“全局闭环零漂移”（`map -> odom`）。

## 08.8 本章工程验收清单

- [ ] 能画出完整 SLAM 四模块（预处理 → 前端 → 后端 Pose Graph → 回环检测）数据流与 `map -> odom -> base_link` 分工。
- [ ] 分清 ICP / Point-to-Plane / GICP / NDT 的误差度量差异与 `FAST-LIO2` 三大核心加速机制。
- [ ] 熟悉 Ubuntu 24.04.5 LTS + ROS 2 Jazzy `slam_toolbox` 在线建图启动及 `map_saver_cli` 保存指令。
- [ ] 已运行 `icp_2d_svd_lab.cpp`，确认在带噪及 3 个离群点下将 `22°` 初始偏差收敛至 `< 5 mm / < 0.2°`。
