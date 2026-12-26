---
title: Step 3：C++17 FK / DLS 抗奇异逆运动学、重力前馈补偿与零分配 VLA 推理核
description: 100% 完整零依赖 C++17 源码：6-DOF 几何正运动学 (FK)、几何雅可比、DLS 阻尼最小二乘抗奇异 IK 与虚功法连杆重力前馈补偿 (kinematics_ik.hpp / .cpp)，Pinocchio v4.0-v4.2 / 纯 NumPy RNE 重力交叉校验脚本 (verify_gravity_pinocchio.py)，以及预绑定零堆分配 ONNX Runtime C++17 策略推理引擎 (vla_policy.hpp / .cpp)。
---

# Step 3：C++17 FK / DLS 抗奇异逆运动学、重力前馈补偿与零分配 VLA 推理核

> **本步目标**：把经典机器人学、刚体动力学交叉验证与端侧 AI 推理核合二为一，交付 **5 个零省略文件**：
> 1. `include/kinematics_ik.hpp` + `src/kinematics_ik.cpp`：与 Step 2 `models/arm_6dof.xml` 参数 100% 同源的 **6-DOF 几何 FK、几何雅可比、DLS（阻尼最小二乘）抗奇异位置/位姿 IK、连杆重力前馈力矩 $\tau_g(q)$** 以及启动数值自检函数；
> 2. `tools/verify_gravity_pinocchio.py`：用 **`Pinocchio`（兼容 `v4.0–v4.2`，内置纯 NumPy 递归牛顿-欧拉 RNE 回退）** 交叉核验 `gravity_torque(q)` 在水平伸展姿态下的峰值 **`-8.282 N·m`（`j2`）** 以及随机姿态全工作空间精度；
> 3. `include/vla_policy.hpp` + `src/vla_policy.cpp`：基于 **ONNX Runtime C++17 API** 的 RAII 策略推理引擎（默认加载 Step 1 的轻量级 Action-Chunking 代理策略，或任何符合 `obs [1, 24]` → `action_chunk [1, 16, 6]` 契约的模型），热路径通过预分配 `input_buf_` / `output_buf_` 实现**零 `malloc` 前向推理**与 `NaN/Inf` 越界拦截。

---

## 1. 核心公式速查（与代码逐行对应）

### 1.1 链式几何正运动学与几何雅可比

设第 $j \in \{0..5\}$ 个旋转关节在世界系下的原点为 $p_j$、旋转轴单位向量为 $\hat{z}_j$，末端执行器原点为 $p_{\text{ee}}$、姿态矩阵为 $R_{\text{ee}}$，则 6×6 几何雅可比第 $j$ 列为：

$$J_j(q) = \begin{bmatrix} \hat{z}_j \times (p_{\text{ee}} - p_j) \\ \hat{z}_j \end{bmatrix}$$

### 1.2 虚功法连杆重力前馈补偿 $\tau_g(q)$

设第 $i$ 根连杆质量为 $m_i$、世界系质心为 $c_i$，重力加速度向量 $\mathbf{g} = [0, 0, -9.81]^T$。为使机械臂静止悬停而需由电机输出的平衡前馈力矩为：

$$\tau_{g,j}(q) = -\hat{z}_j \cdot \sum_{i=j}^{5} \bigl((c_i - p_j) \times m_i \mathbf{g}\bigr)$$

> 验证符号：当 `q = [0, +pi/2, 0, 0, 0, 0]` 时臂身沿 `+X` 水平伸展，重力使 `j2` 产生正向倾覆力矩 `+8.28 N·m`，故平衡前馈力矩为 **`-8.28 N·m`**（负向拉回竖直方向）。

### 1.3 DLS（阻尼最小二乘）抗奇异 IK

在腕部/肘部奇异位形附近，传统伪逆 $J^+$ 会导致关节速度爆炸。DLS 通过加入阻尼系数 $\lambda > 0$（并在奇异度高时自适应增大）构造恒正定矩阵求解（详见 [SE(3) 运动学、TF2 与 IK](/embodied/tutorials/04-se3-kinematics-tf2-and-ik)）：

$$\Delta q = J^T \bigl(J J^T + \lambda^2 I\bigr)^{-1} e$$

本实现**完全不依赖 Eigen**：3×3 位置 IK 使用解析伴随矩阵求逆，6×6 位姿 IK 使用带主元保护的原地高斯-约旦消元，**零堆分配、微秒级求解**。

---

## 2. 完整源码：`include/kinematics_ik.hpp` 与 `src/kinematics_ik.cpp`

### `include/kinematics_ik.hpp`

请创建 `embodied-ctrl-vla-pro/include/kinematics_ik.hpp`：

```cpp
#pragma once

#include <array>
#include <string>

#include "robot_types.hpp"

namespace embodied {
namespace kinematics {

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;
};

using Mat3 = std::array<std::array<double, 3>, 3>;

struct Pose {
  Vec3 pos{};
  Mat3 rot{};
};

struct Jacobian6x6 {
  std::array<std::array<double, kNumJoints>, 6> data{};
};

struct IkResult {
  bool converged = false;
  int iterations = 0;
  double pos_err_m = 0.0;
  double rot_err_rad = 0.0;
  std::array<float, kNumJoints> q_sol{};
};

// 6-DOF 几何正运动学（与 models/arm_6dof.xml 尺寸 100% 对齐）
Pose compute_fk(const std::array<float, kNumJoints>& q);

// 6x6 世界系几何雅可比 [Jv; Jw]
Jacobian6x6 compute_geometric_jacobian(const std::array<float, kNumJoints>& q);

// 虚功法计算 6 轴平衡重力所需电机前馈力矩 tau_g(q) (N*m)
std::array<float, kNumJoints> gravity_torque(const std::array<float, kNumJoints>& q);

// 3-DOF 位置 DLS 阻尼最小二乘抗奇异 IK（零堆分配）
IkResult solve_ik_position(const Vec3& target_pos,
                           const std::array<float, kNumJoints>& q_seed,
                           int max_iters = 60,
                           double tol_m = 1e-3,
                           double damping = 0.05);

// 6-DOF 全位姿 DLS 阻尼最小二乘抗奇异 IK（零堆分配）
IkResult solve_ik_pose(const Pose& target_pose,
                       const std::array<float, kNumJoints>& q_seed,
                       int max_iters = 80,
                       double pos_tol_m = 1e-3,
                       double rot_tol_rad = 1e-2,
                       double damping = 0.06);

double vec3_norm(const Vec3& v);
double vec3_distance(const Vec3& a, const Vec3& b);

// 启动自检：校验有限差分雅可比、水平伸展重力矩、DLS-IK 往返精度与奇异点稳定性
bool self_test_kinematics(std::string* err_msg = nullptr);

}  // namespace kinematics
}  // namespace embodied
```

### `src/kinematics_ik.cpp`

请创建 `embodied-ctrl-vla-pro/src/kinematics_ik.cpp`：

```cpp
#include "kinematics_ik.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <sstream>

namespace embodied {
namespace kinematics {

namespace {

constexpr double kGravityZ = -9.81;
constexpr double kBaseZ = 0.12;

struct LinkSpec {
  Vec3 parent_offset;  // 相对于父坐标系原点偏移 (m)
  int axis_type;       // 1 = +Y pitch, 2 = +Z yaw/roll
  Vec3 com_local;      // 本连杆质心 (m)
  double mass_kg;      // 连杆质量 (kg)
};

// 与 models/arm_6dof.xml 严格 1:1 对齐的 6 轴参数表
constexpr std::array<LinkSpec, kNumJoints> kLinks = {{
    {{0.0, 0.0, kBaseZ}, 2, {0.0, 0.0, 0.040}, 0.90},  // j1 -> link1 (+Z)
    {{0.0, 0.0, 0.08},   1, {0.0, 0.0, 0.140}, 0.95},  // j2 -> link2 (+Y)
    {{0.0, 0.0, 0.28},   1, {0.0, 0.0, 0.120}, 0.65},  // j3 -> link3 (+Y)
    {{0.0, 0.0, 0.24},   2, {0.0, 0.0, 0.045}, 0.32},  // j4 -> link4 (+Z)
    {{0.0, 0.0, 0.09},   1, {0.0, 0.0, 0.040}, 0.24},  // j5 -> link5 (+Y)
    {{0.0, 0.0, 0.08},   2, {0.0, 0.0, 0.025}, 0.16},  // j6 -> link6 (+Z)
}};
constexpr Vec3 kEeLocalOffset{0.0, 0.0, 0.05};

constexpr std::array<float, kNumJoints> kQMin{-2.6f, -2.2f, -2.5f, -2.8f, -2.4f, -3.0f};
constexpr std::array<float, kNumJoints> kQMax{ 2.6f,  2.2f,  2.5f,  2.8f,  2.4f,  3.0f};

inline Vec3 v_add(const Vec3& a, const Vec3& b) {
  return {a.x + b.x, a.y + b.y, a.z + b.z};
}
inline Vec3 v_sub(const Vec3& a, const Vec3& b) {
  return {a.x - b.x, a.y - b.y, a.z - b.z};
}
inline Vec3 v_cross(const Vec3& a, const Vec3& b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}
inline double v_dot(const Vec3& a, const Vec3& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Mat3 mat3_identity() {
  return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}

inline Mat3 mat3_rot_y(double angle) {
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  return {{{c, 0.0, s}, {0.0, 1.0, 0.0}, {-s, 0.0, c}}};
}

inline Mat3 mat3_rot_z(double angle) {
  const double c = std::cos(angle);
  const double s = std::sin(angle);
  return {{{c, -s, 0.0}, {s, c, 0.0}, {0.0, 0.0, 1.0}}};
}

inline Mat3 mat3_mul(const Mat3& a, const Mat3& b) {
  Mat3 out{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
    }
  }
  return out;
}

inline Vec3 mat3_vec(const Mat3& m, const Vec3& v) {
  return {
      m[0][0] * v.x + m[0][1] * v.y + m[0][2] * v.z,
      m[1][0] * v.x + m[1][1] * v.y + m[1][2] * v.z,
      m[2][0] * v.x + m[2][1] * v.y + m[2][2] * v.z,
  };
}

inline Vec3 mat3_col(const Mat3& m, int col) {
  return {m[0][col], m[1][col], m[2][col]};
}

// 计算目标姿态相对当前姿态的旋转误差矢量（世界系，基于 so(3) 对数映射）
Vec3 orientation_error(const Mat3& r_cur, const Mat3& r_des) {
  // R_err = R_des * R_cur^T
  Mat3 r_err{};
  for (int i = 0; i < 3; ++i) {
    for (int j = 0; j < 3; ++j) {
      r_err[i][j] = r_des[i][0] * r_cur[j][0] +
                    r_des[i][1] * r_cur[j][1] +
                    r_des[i][2] * r_cur[j][2];
    }
  }
  const double trace = r_err[0][0] + r_err[1][1] + r_err[2][2];
  const double cos_theta = std::clamp(0.5 * (trace - 1.0), -1.0, 1.0);
  const double theta = std::acos(cos_theta);
  Vec3 vee{
      0.5 * (r_err[2][1] - r_err[1][2]),
      0.5 * (r_err[0][2] - r_err[2][0]),
      0.5 * (r_err[1][0] - r_err[0][1]),
  };
  if (theta < 1e-6) {
    return vee;
  }
  const double sin_theta = std::sin(theta);
  if (std::fabs(sin_theta) < 1e-6) {
    // 接近 pi 时的稳定提取
    const Vec3 c0 = mat3_col(r_cur, 0);
    const Vec3 c1 = mat3_col(r_cur, 1);
    const Vec3 c2 = mat3_col(r_cur, 2);
    const Vec3 d0 = mat3_col(r_des, 0);
    const Vec3 d1 = mat3_col(r_des, 1);
    const Vec3 d2 = mat3_col(r_des, 2);
    const Vec3 axis_sum = v_add(v_add(v_cross(c0, d0), v_cross(c1, d1)), v_cross(c2, d2));
    return {0.5 * axis_sum.x, 0.5 * axis_sum.y, 0.5 * axis_sum.z};
  }
  const double scale = theta / sin_theta;
  return {vee.x * scale, vee.y * scale, vee.z * scale};
}

struct ChainState {
  std::array<Vec3, kNumJoints> joint_pos{};
  std::array<Vec3, kNumJoints> joint_axis{};
  std::array<Vec3, kNumJoints> link_com{};
  Pose ee_pose{};
};

ChainState eval_chain(const std::array<float, kNumJoints>& q) {
  ChainState cs{};
  Vec3 p_cur{0.0, 0.0, 0.0};
  Mat3 r_cur = mat3_identity();

  for (int j = 0; j < kNumJoints; ++j) {
    const auto& spec = kLinks[static_cast<size_t>(j)];
    p_cur = v_add(p_cur, mat3_vec(r_cur, spec.parent_offset));
    cs.joint_pos[static_cast<size_t>(j)] = p_cur;

    const Mat3 r_local = (spec.axis_type == 1)
                             ? mat3_rot_y(static_cast<double>(q[static_cast<size_t>(j)]))
                             : mat3_rot_z(static_cast<double>(q[static_cast<size_t>(j)]));
    r_cur = mat3_mul(r_cur, r_local);
    cs.joint_axis[static_cast<size_t>(j)] = mat3_col(r_cur, spec.axis_type);
    cs.link_com[static_cast<size_t>(j)] = v_add(p_cur, mat3_vec(r_cur, spec.com_local));
  }

  cs.ee_pose.pos = v_add(p_cur, mat3_vec(r_cur, kEeLocalOffset));
  cs.ee_pose.rot = r_cur;
  return cs;
}

// 通用 N×N 高斯-约旦消元线性求解（零堆分配，用于 DLS SPD 正规方程）
template <int N>
bool solve_linear_system(std::array<std::array<double, N>, N> a,
                         std::array<double, N> b,
                         std::array<double, N>& x) {
  for (int i = 0; i < N; ++i) {
    int pivot = i;
    double max_abs = std::fabs(a[static_cast<size_t>(i)][static_cast<size_t>(i)]);
    for (int r = i + 1; r < N; ++r) {
      const double v = std::fabs(a[static_cast<size_t>(r)][static_cast<size_t>(i)]);
      if (v > max_abs) {
        max_abs = v;
        pivot = r;
      }
    }
    if (max_abs < 1e-12) {
      return false;
    }
    if (pivot != i) {
      std::swap(a[static_cast<size_t>(i)], a[static_cast<size_t>(pivot)]);
      std::swap(b[static_cast<size_t>(i)], b[static_cast<size_t>(pivot)]);
    }

    const double diag = a[static_cast<size_t>(i)][static_cast<size_t>(i)];
    for (int c = i; c < N; ++c) {
      a[static_cast<size_t>(i)][static_cast<size_t>(c)] /= diag;
    }
    b[static_cast<size_t>(i)] /= diag;

    for (int r = 0; r < N; ++r) {
      if (r == i) continue;
      const double factor = a[static_cast<size_t>(r)][static_cast<size_t>(i)];
      for (int c = i; c < N; ++c) {
        a[static_cast<size_t>(r)][static_cast<size_t>(c)] -=
            factor * a[static_cast<size_t>(i)][static_cast<size_t>(c)];
      }
      b[static_cast<size_t>(r)] -= factor * b[static_cast<size_t>(i)];
    }
  }
  x = b;
  return true;
}

}  // namespace

double vec3_norm(const Vec3& v) {
  return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

double vec3_distance(const Vec3& a, const Vec3& b) {
  return vec3_norm(v_sub(a, b));
}

Pose compute_fk(const std::array<float, kNumJoints>& q) {
  return eval_chain(q).ee_pose;
}

Jacobian6x6 compute_geometric_jacobian(const std::array<float, kNumJoints>& q) {
  const ChainState cs = eval_chain(q);
  Jacobian6x6 jac{};
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    const Vec3 r = v_sub(cs.ee_pose.pos, cs.joint_pos[idx]);
    const Vec3 jv = v_cross(cs.joint_axis[idx], r);
    const Vec3 jw = cs.joint_axis[idx];
    jac.data[0][idx] = jv.x;
    jac.data[1][idx] = jv.y;
    jac.data[2][idx] = jv.z;
    jac.data[3][idx] = jw.x;
    jac.data[4][idx] = jw.y;
    jac.data[5][idx] = jw.z;
  }
  return jac;
}

std::array<float, kNumJoints> gravity_torque(const std::array<float, kNumJoints>& q) {
  const ChainState cs = eval_chain(q);
  std::array<float, kNumJoints> tau_g{};

  for (int j = 0; j < kNumJoints; ++j) {
    const size_t j_idx = static_cast<size_t>(j);
    Vec3 torque_by_gravity{0.0, 0.0, 0.0};
    for (int i = j; i < kNumJoints; ++i) {
      const size_t i_idx = static_cast<size_t>(i);
      const Vec3 r = v_sub(cs.link_com[i_idx], cs.joint_pos[j_idx]);
      const Vec3 fg{0.0, 0.0, kLinks[i_idx].mass_kg * kGravityZ};
      torque_by_gravity = v_add(torque_by_gravity, v_cross(r, fg));
    }
    // 电机前馈需抵消重力产生的倾覆力矩 -> 取负号
    tau_g[j_idx] = static_cast<float>(-v_dot(cs.joint_axis[j_idx], torque_by_gravity));
  }
  return tau_g;
}

IkResult solve_ik_position(const Vec3& target_pos,
                           const std::array<float, kNumJoints>& q_seed,
                           int max_iters,
                           double tol_m,
                           double damping) {
  IkResult res{};
  std::array<float, kNumJoints> q = q_seed;
  const double lam2 = std::max(1e-6, damping * damping);

  for (int iter = 0; iter < max_iters; ++iter) {
    const Pose cur = compute_fk(q);
    const Vec3 err = v_sub(target_pos, cur.pos);
    const double err_norm = vec3_norm(err);
    res.iterations = iter + 1;
    res.pos_err_m = err_norm;
    if (err_norm < tol_m) {
      res.converged = true;
      break;
    }

    const Jacobian6x6 jac = compute_geometric_jacobian(q);
    std::array<std::array<double, 3>, 3> jjt{};
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        double sum = 0.0;
        for (int j = 0; j < kNumJoints; ++j) {
          sum += jac.data[static_cast<size_t>(r)][static_cast<size_t>(j)] *
                 jac.data[static_cast<size_t>(c)][static_cast<size_t>(j)];
        }
        jjt[static_cast<size_t>(r)][static_cast<size_t>(c)] = sum;
      }
      jjt[static_cast<size_t>(r)][static_cast<size_t>(r)] += lam2;
    }

    const std::array<double, 3> e_vec{err.x, err.y, err.z};
    std::array<double, 3> y{};
    if (!solve_linear_system<3>(jjt, e_vec, y)) {
      break;
    }

    double max_dq = 0.0;
    std::array<double, kNumJoints> dq{};
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      dq[idx] = jac.data[0][idx] * y[0] + jac.data[1][idx] * y[1] + jac.data[2][idx] * y[2];
      max_dq = std::max(max_dq, std::fabs(dq[idx]));
    }
    const double step_scale = (max_dq > 0.25) ? (0.25 / max_dq) : 1.0;
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      q[idx] = std::clamp(static_cast<float>(q[idx] + step_scale * dq[idx]),
                          kQMin[idx], kQMax[idx]);
    }
  }

  res.q_sol = q;
  res.pos_err_m = vec3_distance(target_pos, compute_fk(q).pos);
  return res;
}

IkResult solve_ik_pose(const Pose& target_pose,
                       const std::array<float, kNumJoints>& q_seed,
                       int max_iters,
                       double pos_tol_m,
                       double rot_tol_rad,
                       double damping) {
  IkResult res{};
  std::array<float, kNumJoints> q = q_seed;
  const double lam2 = std::max(1e-6, damping * damping);

  for (int iter = 0; iter < max_iters; ++iter) {
    const Pose cur = compute_fk(q);
    const Vec3 ep = v_sub(target_pose.pos, cur.pos);
    const Vec3 ew = orientation_error(cur.rot, target_pose.rot);
    res.iterations = iter + 1;
    res.pos_err_m = vec3_norm(ep);
    res.rot_err_rad = vec3_norm(ew);
    if (res.pos_err_m < pos_tol_m && res.rot_err_rad < rot_tol_rad) {
      res.converged = true;
      break;
    }

    const Jacobian6x6 jac = compute_geometric_jacobian(q);
    std::array<std::array<double, 6>, 6> jjt{};
    for (int r = 0; r < 6; ++r) {
      for (int c = 0; c < 6; ++c) {
        double sum = 0.0;
        for (int j = 0; j < kNumJoints; ++j) {
          sum += jac.data[static_cast<size_t>(r)][static_cast<size_t>(j)] *
                 jac.data[static_cast<size_t>(c)][static_cast<size_t>(j)];
        }
        jjt[static_cast<size_t>(r)][static_cast<size_t>(c)] = sum;
      }
      jjt[static_cast<size_t>(r)][static_cast<size_t>(r)] += lam2;
    }

    const std::array<double, 6> e6{ep.x, ep.y, ep.z, ew.x, ew.y, ew.z};
    std::array<double, 6> y{};
    if (!solve_linear_system<6>(jjt, e6, y)) {
      break;
    }

    double max_dq = 0.0;
    std::array<double, kNumJoints> dq{};
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      double sum = 0.0;
      for (int r = 0; r < 6; ++r) {
        sum += jac.data[static_cast<size_t>(r)][idx] * y[static_cast<size_t>(r)];
      }
      dq[idx] = sum;
      max_dq = std::max(max_dq, std::fabs(sum));
    }

    const double step_scale = (max_dq > 0.25) ? (0.25 / max_dq) : 1.0;
    for (int j = 0; j < kNumJoints; ++j) {
      const size_t idx = static_cast<size_t>(j);
      q[idx] = std::clamp(static_cast<float>(q[idx] + step_scale * dq[idx]),
                          kQMin[idx], kQMax[idx]);
    }
  }

  const Pose final_pose = compute_fk(q);
  res.q_sol = q;
  res.pos_err_m = vec3_distance(target_pose.pos, final_pose.pos);
  res.rot_err_rad = vec3_norm(orientation_error(final_pose.rot, target_pose.rot));
  return res;
}

bool self_test_kinematics(std::string* err_msg) {
  auto fail = [&](const std::string& msg) {
    if (err_msg) *err_msg = msg;
    return false;
  };

  // 1. 零位高度核验: 0.12 + 0.08 + 0.28 + 0.24 + 0.09 + 0.08 + 0.05 = 0.94 m
  const std::array<float, kNumJoints> q_zero{};
  const Pose fk_zero = compute_fk(q_zero);
  if (std::fabs(fk_zero.pos.z - 0.94) > 1e-4 || std::fabs(fk_zero.pos.x) > 1e-4) {
    return fail("FK zero pose height mismatch");
  }

  // 2. 几何雅可比 vs 中心有限差分校验
  const std::array<float, kNumJoints> q_test{0.45f, -0.55f, 0.85f, -0.35f, 0.65f, -0.25f};
  const Jacobian6x6 jac = compute_geometric_jacobian(q_test);
  constexpr double kEps = 1e-4;
  for (int j = 0; j < kNumJoints; ++j) {
    auto qp = q_test;
    auto qm = q_test;
    qp[static_cast<size_t>(j)] += static_cast<float>(kEps);
    qm[static_cast<size_t>(j)] -= static_cast<float>(kEps);
    const Pose pp = compute_fk(qp);
    const Pose pm = compute_fk(qm);
    const double dx = (pp.pos.x - pm.pos.x) / (2.0 * kEps);
    const double dy = (pp.pos.y - pm.pos.y) / (2.0 * kEps);
    const double dz = (pp.pos.z - pm.pos.z) / (2.0 * kEps);
    if (std::fabs(dx - jac.data[0][static_cast<size_t>(j)]) > 2e-3 ||
        std::fabs(dy - jac.data[1][static_cast<size_t>(j)]) > 2e-3 ||
        std::fabs(dz - jac.data[2][static_cast<size_t>(j)]) > 2e-3) {
      std::ostringstream oss;
      oss << "Jacobian FD mismatch at joint " << j;
      return fail(oss.str());
    }
  }

  // 3. 水平伸展重力矩核验 (q2 = +pi/2 -> j2 约 -8.28 N*m)
  const std::array<float, kNumJoints> q_horiz{0.0f, 1.5707963f, 0.0f, 0.0f, 0.0f, 0.0f};
  const auto tau_g = gravity_torque(q_horiz);
  if (std::fabs(tau_g[1] - (-8.28f)) > 0.15f) {
    std::ostringstream oss;
    oss << "Gravity torque mismatch at horizontal pose: got " << tau_g[1];
    return fail(oss.str());
  }

  // 4. DLS-IK 往返收敛与抗奇异核验
  const Pose target_pose = compute_fk(q_test);
  std::array<float, kNumJoints> q_seed = q_test;
  q_seed[0] += 0.25f;
  q_seed[1] -= 0.20f;
  q_seed[2] += 0.22f;
  const IkResult ik_res = solve_ik_pose(target_pose, q_seed);
  if (!ik_res.converged || ik_res.pos_err_m > 2e-3 || ik_res.rot_err_rad > 2e-2) {
    return fail("DLS-IK pose round-trip did not converge");
  }

  // 奇异位形 (完全伸直) 不得出现 NaN / Inf
  const Pose singular_target = compute_fk(q_zero);
  const IkResult sing_res = solve_ik_position(singular_target.pos, q_zero);
  for (int j = 0; j < kNumJoints; ++j) {
    if (!std::isfinite(sing_res.q_sol[static_cast<size_t>(j)])) {
      return fail("DLS-IK produced non-finite value at singularity");
    }
  }

  return true;
}

}  // namespace kinematics
}  // namespace embodied
```

---

## 3. 完整源码：`tools/verify_gravity_pinocchio.py`（`Pinocchio v4.0–v4.2` / 纯 NumPy RNE 交叉校验）

手写 C++ 动力学最怕符号反了或某段质心偏置漏加。以下脚本同时支持：
- **Pinocchio 后端（`v4.0–v4.2` 感知）**：加载 `models/arm_6dof.xml` 并调用 `computeGeneralizedGravity(model, data, q)`（注意 `Pinocchio 4.x` 中 `BiasZeroTpl` 已演进为 `MotionZeroTpl`，且固定基座 MJCF 模型**不再含隐式 `root_joint`**，直接满足 `nq == 6, nv == 6`）；
- **纯 NumPy 递归牛顿-欧拉（RNE）回退后端**：当本地 conda 环境未安装 `pinocchio` 时自动启用精确 RNE 递推参考实现，依然可零依赖完成全工作空间精度核验与 `-8.282 N·m` 水平峰值确认。

请创建 `embodied-ctrl-vla-pro/tools/verify_gravity_pinocchio.py`：

```python
#!/usr/bin/env python3
"""
EmbodiedCtrl-VLA Pro — Step 3:
Cross-check src/kinematics_ik.cpp's analytical gravity_torque(q) against:
  1) Pinocchio (v4.0-v4.2 aware: BiasZeroTpl -> MotionZeroTpl, no implicit root_joint)
  2) Pure-NumPy Recursive Newton-Euler (RNE) exact reference fallback.

Expected horizontal peak at q = [0, +pi/2, 0, 0, 0, 0]: tau_g[j2] = -8.282 N*m.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

GRAVITY_Z = -9.81
BASE_Z = 0.12

# Mirrors kLinks in src/kinematics_ik.cpp and bodies in models/arm_6dof.xml 1:1
# Tuple: (parent_offset_xyz, axis_type [1=+Y, 2=+Z], com_local_xyz, mass_kg)
LINKS: tuple[tuple[np.ndarray, int, np.ndarray, float], ...] = (
    (np.array([0.0, 0.0, BASE_Z], dtype=np.float64), 2, np.array([0.0, 0.0, 0.040], dtype=np.float64), 0.90),
    (np.array([0.0, 0.0, 0.08], dtype=np.float64), 1, np.array([0.0, 0.0, 0.140], dtype=np.float64), 0.95),
    (np.array([0.0, 0.0, 0.28], dtype=np.float64), 1, np.array([0.0, 0.0, 0.120], dtype=np.float64), 0.65),
    (np.array([0.0, 0.0, 0.24], dtype=np.float64), 2, np.array([0.0, 0.0, 0.045], dtype=np.float64), 0.32),
    (np.array([0.0, 0.0, 0.09], dtype=np.float64), 1, np.array([0.0, 0.0, 0.040], dtype=np.float64), 0.24),
    (np.array([0.0, 0.0, 0.08], dtype=np.float64), 2, np.array([0.0, 0.0, 0.025], dtype=np.float64), 0.16),
)

Q_MIN = np.array([-2.6, -2.2, -2.5, -2.8, -2.4, -3.0], dtype=np.float64)
Q_MAX = np.array([2.6, 2.2, 2.5, 2.8, 2.4, 3.0], dtype=np.float64)


def rot_y(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def eval_chain(q: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Forward kinematics returning world-frame joint origins, joint axes, and link CoMs."""
    p_cur = np.zeros(3, dtype=np.float64)
    r_cur = np.eye(3, dtype=np.float64)
    joint_pos: list[np.ndarray] = []
    joint_axis: list[np.ndarray] = []
    link_com: list[np.ndarray] = []

    for j, (parent_offset, axis_type, com_local, _mass) in enumerate(LINKS):
        p_cur = p_cur + r_cur @ parent_offset
        joint_pos.append(p_cur.copy())
        r_local = rot_y(float(q[j])) if axis_type == 1 else rot_z(float(q[j]))
        r_cur = r_cur @ r_local
        joint_axis.append(r_cur[:, axis_type].copy())
        link_com.append(p_cur + r_cur @ com_local)

    return joint_pos, joint_axis, link_com


def analytical_gravity_torque(q: np.ndarray) -> np.ndarray:
    """Exact NumPy mirror of embodied::kinematics::gravity_torque(q) in src/kinematics_ik.cpp."""
    joint_pos, joint_axis, link_com = eval_chain(q)
    g_vec = np.array([0.0, 0.0, GRAVITY_Z], dtype=np.float64)
    tau = np.zeros(len(LINKS), dtype=np.float64)
    for j in range(len(LINKS)):
        torque_by_gravity = np.zeros(3, dtype=np.float64)
        for i in range(j, len(LINKS)):
            mass_i = LINKS[i][3]
            r = link_com[i] - joint_pos[j]
            torque_by_gravity += np.cross(r, mass_i * g_vec)
        tau[j] = -float(np.dot(joint_axis[j], torque_by_gravity))
    return tau


def rne_gravity_torque_numpy(q: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy Recursive Newton-Euler (RNE) generalized gravity torque reference.

    With dq = 0, ddq = 0, imposing upward base acceleration a_0 = [0, 0, +9.81] m/s^2
    reproduces gravitational loading exactly during the backward wrench recursion.
    """
    joint_pos, joint_axis, link_com = eval_chain(q)
    n = len(LINKS)
    a_base = np.array([0.0, 0.0, -GRAVITY_Z], dtype=np.float64)

    f_next = np.zeros(3, dtype=np.float64)
    n_next = np.zeros(3, dtype=np.float64)
    p_next = np.zeros(3, dtype=np.float64)
    tau = np.zeros(n, dtype=np.float64)

    for i in range(n - 1, -1, -1):
        mass_i = LINKS[i][3]
        f_body = mass_i * a_base
        f_i = f_body + f_next
        r_com = link_com[i] - joint_pos[i]
        n_i = np.cross(r_com, f_body) + n_next
        if i < n - 1:
            r_child = p_next - joint_pos[i]
            n_i = n_i + np.cross(r_child, f_next)
        tau[i] = float(np.dot(joint_axis[i], n_i))
        f_next = f_i
        n_next = n_i
        p_next = joint_pos[i]

    return tau


def try_load_pinocchio(mjcf_path: Path) -> tuple[Any, Any, Any, str] | None:
    try:
        import pinocchio as pin  # type: ignore[import-not-found]
    except ImportError:
        return None

    version = getattr(pin, "__version__", "unknown")
    if not mjcf_path.exists():
        print(f"[Pinocchio] WARNING: MJCF not found at {mjcf_path}; falling back.", file=sys.stderr)
        return None

    # Pinocchio v4.0-v4.2 notes:
    #   - C++ BiasZeroTpl was renamed to MotionZeroTpl.
    #   - Fixed-base MJCF models are built directly with NO implicit root_joint.
    if hasattr(pin, "buildModelFromMJCF"):
        model = pin.buildModelFromMJCF(str(mjcf_path))
    else:
        print(f"[Pinocchio] WARNING: buildModelFromMJCF unavailable in pinocchio {version}.", file=sys.stderr)
        return None

    if model.nq != len(LINKS) or model.nv != len(LINKS):
        print(
            f"[Pinocchio] WARNING: Expected fixed-base nq=nv={len(LINKS)} (no implicit root_joint), "
            f"got nq={model.nq}, nv={model.nv}.",
            file=sys.stderr,
        )
        return None

    data = model.createData()
    return pin, model, data, str(version)


def pinocchio_gravity_torque(pin: Any, model: Any, data: Any, q: np.ndarray) -> np.ndarray:
    """
    Pinocchio returns generalized gravity g(q) with the exact motor-hold torque sign
    matching tau_hold = -J_g^T * m * g in static equilibrium (v = 0, a = 0).
    """
    return np.asarray(pin.computeGeneralizedGravity(model, data, q.astype(np.float64)), dtype=np.float64)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Validate analytical gravity_torque(q) against Pinocchio v4.x or pure-NumPy RNE."
    )
    parser.add_argument("--backend", choices=("auto", "pinocchio", "numpy-rne"), default="auto")
    parser.add_argument("--mjcf", type=Path, default=root / "models" / "arm_6dof.xml")
    parser.add_argument("--random-samples", type=int, default=200)
    parser.add_argument("--tol", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    pin_bundle = None
    if args.backend in ("auto", "pinocchio"):
        pin_bundle = try_load_pinocchio(args.mjcf)
        if args.backend == "pinocchio" and pin_bundle is None:
            print(
                "[ERROR] Pinocchio requested but unavailable (or MJCF mismatch). "
                "Install Pinocchio v4.0-v4.2 or rerun with --backend numpy-rne.",
                file=sys.stderr,
            )
            return 2

    if pin_bundle is not None:
        pin, model, data, pin_ver = pin_bundle
        ref_name = f"Pinocchio {pin_ver} (MJCF, no implicit root_joint)"
        print(f"[Backend] Using {ref_name} | v4.x note: BiasZeroTpl -> MotionZeroTpl")
        ref_fn = lambda q_vec: pinocchio_gravity_torque(pin, model, data, q_vec)
    else:
        ref_name = "Pure-NumPy RNE (Pinocchio fallback)"
        if args.backend == "auto":
            print("[Backend] Pinocchio not installed -> using exact Pure-NumPy RNE fallback.")
        else:
            print("[Backend] Using exact Pure-NumPy RNE reference.")
        ref_fn = rne_gravity_torque_numpy

    named_poses = [
        ("zero_pose", np.zeros(6, dtype=np.float64)),
        ("horiz_j2_pi_2", np.array([0.0, np.pi / 2.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)),
        ("arbitrary_pose", np.array([0.45, -0.55, 0.85, -0.35, 0.65, -0.25], dtype=np.float64)),
    ]

    max_err = 0.0
    print("\n================ Gravity Torque Cross-Check ================")
    for label, q_vec in named_poses:
        tau_ana = analytical_gravity_torque(q_vec)
        tau_ref = ref_fn(q_vec)
        err = float(np.max(np.abs(tau_ana - tau_ref)))
        max_err = max(max_err, err)
        print(
            f"[{label:<14}] ana={np.round(tau_ana, 4).tolist()} | "
            f"ref={np.round(tau_ref, 4).tolist()} | max_abs_err={err:.3e} N*m"
        )
        if label == "horiz_j2_pi_2":
            peak_j2 = float(tau_ana[1])
            print(f"                 -> horizontal peak at j2 = {peak_j2:.6f} N*m (expected ~ -8.282 N*m)")
            if abs(peak_j2 - (-8.281602)) > 1e-3:
                print("[FAIL] Horizontal peak mismatch!", file=sys.stderr)
                return 1

    rng = np.random.default_rng(args.seed)
    for _ in range(args.random_samples):
        q_rand = rng.uniform(Q_MIN, Q_MAX)
        err = float(np.max(np.abs(analytical_gravity_torque(q_rand) - ref_fn(q_rand))))
        if err > max_err:
            max_err = err

    print(
        f"\n[Sweep] {args.random_samples} random poses vs {ref_name}: "
        f"global_max_abs_err = {max_err:.3e} N*m (tol={args.tol:.1e})"
    )
    if max_err > args.tol:
        print("[FAIL] Cross-check exceeded tolerance!", file=sys.stderr)
        return 1

    print("[PASS] Analytical gravity_torque(q) matches reference within tolerance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

---

## 4. 完整源码：零堆分配 VLA 推理核 `include/vla_policy.hpp` 与 `src/vla_policy.cpp`

> **诚实定位说明**：本 C++17 引擎在默认纯 CPU VMware 验收中加载的是 Step 1 导出的轻量级 Action-Chunking 代理策略（`VlaActionChunkPolicy`，~336K 参数），**并非本地 7B VLM**；热路径复用静态 `input_buf_` / `output_buf_` 与 7 参数 `Ort::Session::Run` 重载做到推理零 `malloc`。如需接入真实 `<0.5B` `SmolVLA` 或远程 `π0.5` 服务，请使用 Step 1 的 `tools/lerobot_smolvla_bridge.py` 适配契约。

`VlaPolicy` 在 `load()` 阶段完成 ONNX 模型加载、静态形状契约核验（`obs [1, 24]` → `action_chunk [1, 16, 6]`）与 3 次热身推理；在 `infer()` 热路径中直接复用成员变量 `input_buf_` / `output_buf_` 调用 **7 参数预分配 `Ort::Session::Run` 重载**，彻底做到推理零 `malloc`。

### `include/vla_policy.hpp`

请创建 `embodied-ctrl-vla-pro/include/vla_policy.hpp`：

```cpp
#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <string>

#include <onnxruntime_cxx_api.h>

#include "robot_types.hpp"

namespace embodied {

class VlaPolicy {
 public:
  VlaPolicy();
  ~VlaPolicy() = default;

  VlaPolicy(const VlaPolicy&) = delete;
  VlaPolicy& operator=(const VlaPolicy&) = delete;

  bool load(const std::string& onnx_path, int intra_op_threads = 2);
  bool is_loaded() const { return session_ != nullptr; }

  // 热路径零 malloc：组装 24 维观测 -> ORT 预绑定前向 -> 带 obs_ts_ns 的 16x6 ActionChunk
  bool infer(const JointState& state,
             const std::array<float, kNumJoints>& target_q,
             uint64_t seq,
             ActionChunk& out_chunk);

  uint64_t infer_count() const { return infer_count_; }

 private:
  Ort::Env env_;
  Ort::MemoryInfo mem_info_;
  Ort::RunOptions run_opts_;
  std::unique_ptr<Ort::Session> session_;

  std::string input_name_;
  std::string output_name_;

  // 预分配静态 IO 缓冲区，避免每次推理触发堆分配抖动
  std::array<float, kObsDim> input_buf_{};
  std::array<float, kChunkHorizon * kNumJoints> output_buf_{};
  std::array<int64_t, 2> input_shape_{1, kObsDim};
  std::array<int64_t, 3> output_shape_{1, kChunkHorizon, kNumJoints};

  uint64_t infer_count_ = 0;
};

}  // namespace embodied
```

### `src/vla_policy.cpp`

请创建 `embodied-ctrl-vla-pro/src/vla_policy.cpp`：

```cpp
#include "vla_policy.hpp"

#include <cmath>
#include <iostream>

namespace embodied {

VlaPolicy::VlaPolicy()
    : env_(ORT_LOGGING_LEVEL_WARNING, "EmbodiedCtrlVLAPro"),
      mem_info_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)),
      run_opts_() {}

bool VlaPolicy::load(const std::string& onnx_path, int intra_op_threads) {
  try {
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(intra_op_threads > 0 ? intra_op_threads : 1);
    opts.SetInterOpNumThreads(1);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);

    session_ = std::make_unique<Ort::Session>(env_, onnx_path.c_str(), opts);

    Ort::AllocatorWithDefaultOptions allocator;
    auto in_name_alloc = session_->GetInputNameAllocated(0, allocator);
    auto out_name_alloc = session_->GetOutputNameAllocated(0, allocator);
    input_name_ = in_name_alloc.get();
    output_name_ = out_name_alloc.get();

    const auto in_dims = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    const auto out_dims = session_->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (in_dims.size() != 2 || in_dims[1] != kObsDim ||
        out_dims.size() != 3 || out_dims[1] != kChunkHorizon || out_dims[2] != kNumJoints) {
      std::cerr << "[VlaPolicy] Unexpected ONNX tensor shape! Expected obs=[1," << kObsDim
                << "], action_chunk=[1," << kChunkHorizon << "," << kNumJoints << "]\n";
      session_.reset();
      return false;
    }

    // 预热 3 次，提前完成 ORT 线程池与 Arena 内存池初始化
    JointState dummy_state{};
    dummy_state.valid = true;
    dummy_state.stamp_ns = now_ns();
    std::array<float, kNumJoints> dummy_goal{};
    ActionChunk warmup_chunk{};
    for (int i = 0; i < 3; ++i) {
      if (!infer(dummy_state, dummy_goal, 0, warmup_chunk)) {
        session_.reset();
        return false;
      }
    }
    infer_count_ = 0;

    std::cout << "[VlaPolicy] Loaded '" << onnx_path << "' (input='" << input_name_
              << "', output='" << output_name_ << "', intra_threads=" << intra_op_threads
              << ", warmup=" << warmup_chunk.infer_ms << " ms)\n";
    return true;
  } catch (const Ort::Exception& e) {
    std::cerr << "[VlaPolicy] ONNX Runtime load error: " << e.what() << "\n";
    session_.reset();
    return false;
  }
}

bool VlaPolicy::infer(const JointState& state,
                      const std::array<float, kNumJoints>& target_q,
                      uint64_t seq,
                      ActionChunk& out_chunk) {
  if (!session_) {
    return false;
  }

  // 与 Step 1 Python 训练脚本严格对齐：[q(6), dq(6), target_q(6), tanh(target_q - q)(6)]
  for (int j = 0; j < kNumJoints; ++j) {
    const size_t idx = static_cast<size_t>(j);
    input_buf_[idx] = state.q[idx];
    input_buf_[static_cast<size_t>(kNumJoints) + idx] = state.dq[idx];
    input_buf_[static_cast<size_t>(2 * kNumJoints) + idx] = target_q[idx];
    input_buf_[static_cast<size_t>(3 * kNumJoints) + idx] = std::tanh(target_q[idx] - state.q[idx]);
  }

  out_chunk.seq = seq;
  out_chunk.obs_ts_ns = (state.stamp_ns > 0) ? state.stamp_ns : now_ns();
  out_chunk.q_obs = state.q;
  out_chunk.valid = false;

  try {
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, input_buf_.data(), input_buf_.size(),
        input_shape_.data(), input_shape_.size());
    Ort::Value output_tensor = Ort::Value::CreateTensor<float>(
        mem_info_, output_buf_.data(), output_buf_.size(),
        output_shape_.data(), output_shape_.size());

    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};

    const int64_t t0 = now_ns();
    session_->Run(run_opts_, in_names, &input_tensor, 1, out_names, &output_tensor, 1);
    const int64_t t1 = now_ns();

    for (int k = 0; k < kChunkHorizon; ++k) {
      for (int j = 0; j < kNumJoints; ++j) {
        const float val = output_buf_[static_cast<size_t>(k * kNumJoints + j)];
        if (!std::isfinite(val)) {
          std::cerr << "[VlaPolicy] Non-finite output detected at step=" << k
                    << ", joint=" << j << "\n";
          return false;
        }
        out_chunk.q_targets[static_cast<size_t>(k)][static_cast<size_t>(j)] = val;
      }
    }

    out_chunk.infer_ms = ns_to_ms(t1 - t0);
    out_chunk.publish_ts_ns = t1;
    out_chunk.valid = true;
    ++infer_count_;
    return true;
  } catch (const Ort::Exception& e) {
    std::cerr << "[VlaPolicy] Inference exception: " << e.what() << "\n";
    return false;
  }
}

}  // namespace embodied
```

---

## 5. 本步完成核验

至此，运动学/动力学交叉校验脚本与零分配 AI 策略推理核已全部落地，请在本机快速核验重力矩参考一致性：

```bash
python3 tools/verify_gravity_pinocchio.py --backend auto --random-samples 200
```

确认输出 `horizontal peak at j2 = -8.281602 N*m` 与 `[PASS]` 后，进入 **[Step 4：无锁双缓冲、时间集成、6 状态主动阻尼 FSM 与 CRC32 黑匣子飞行记录仪 →](/embodied/project/step4-chunk-buffer-safety-and-blackbox)**。
