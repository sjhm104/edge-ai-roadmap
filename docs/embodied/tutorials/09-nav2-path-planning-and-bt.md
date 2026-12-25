---
title: 第 09 章：Nav2 自主导航、代价地图与 BehaviorTree.CPP 行为树
description: ROS 2 Jazzy Nav2 自主导航工程全栈实战指南：Costmap2D 静态/障碍/膨胀层机制、NavFn 与 Smac Planner 全局路径规划、DWB 与 MPPI 局部轨迹跟踪控制、Recovery Behaviors 脱困机制、完整 Nav2 参数 YAML 配置，以及可编译 ROS 2 Jazzy C++17 自定义 BehaviorTree.CPP 行为树节点与 XML 恢复流实战。
---

# 第 09 章：Nav2 自主导航、代价地图与 `BehaviorTree.CPP` 行为树

> **本章工程定位**：在 [第 08 章](/embodied/tutorials/08-lidar-visual-slam-engineering) 我们拿到了全局一致的地图（`/map`）与精准实时位姿。下一步，当你对机器人说“去客厅茶几旁边”，它需要自己绕开椅子和突然走过的行人、规划出一条光滑无碰路线、在卡住时自动倒车或旋转脱困——这就是 ROS 2 官方自主导航框架 **`Nav2`**（ROS 2 Jazzy 原生栈）的使命！
>
> **前置知识衔接**：[第 01 章：ROS 2 Jazzy Lifecycle 与 Action](/embodied/tutorials/01-ros2-jazzy-dds-zerocopy) · [第 08 章：SLAM 建图与 `map->odom->base_link`](/embodied/tutorials/08-lidar-visual-slam-engineering)

---

## 09.1 ROS 2 Jazzy `Nav2` 全栈架构与生命周期调度

```text
                ┌──────────────────────────────────────┐
                │   任务层 / VLA / 上位机 (Action 目标) │
                │   NavigateToPose (x, y, yaw)         │
                └──────────────────┬───────────────────┘
                                   ▼
┌────────────────────────────────────────────────────────────────────────────┐
│  bt_navigator（核心调度大脑：运行 BehaviorTree.CPP XML 状态/恢复行为树！）   │
└──┬───────────────────────┬──────────────────────────┬──────────────────────┘
   │ ComputePathToPose     │ FollowPath               │ Spin / Backup / Wait
   ▼                       ▼                          ▼
┌──────────────────┐  ┌──────────────────┐  ┌────────────────────────────────┐
│ planner_server   │  │ controller_server│  │ behavior_server (脱困恢复动作)  │
│ • NavFn (A*/Dij) │  │ • DWB (局部采样)  │  │ • ClearCostmap / Spin / Backup │
│ • Smac Planner   │  │ • MPPI (GPU/SIMD │  └────────────────────────────────┘
│   (Hybrid-A*)    │  │   随机模型预测!)  │
└────────┬─────────┘  └────────┬─────────┘
         ▼                     ▼
┌──────────────────┐  ┌──────────────────┐
│ global_costmap   │  │ local_costmap    │  ← 静态层 + 障碍层 + 膨胀层(Inflation)
└──────────────────┘  └────────┬─────────┘
                               ▼  geometry_msgs/TwistStamped (/cmd_vel)
                     collision_monitor / velocity_smoother
                               ▼
                      底盘 ros2_control / SocketCAN
```

> **ROS 2 Jazzy 重要变化**：在 Jazzy 的 Nav2 中，许多速度链路默认支持并推荐 **`TwistStamped`**（带时间戳防陈旧指令，与旧版纯 `Twist` 区分），通过 `enable_stamped_cmd_vel: true` 开关控制，与安全看门狗无缝配合！

### 电力与自动化类比

如果把 `ros2_control` 比作间隔层保护装置，那么 **`bt_navigator` + `BehaviorTree.CPP`** 就是变电站里的**顺控逻辑引擎 / 程序化操作票**：它不再把“规划失败 → 清图 → 原地旋转 → 后退 → 报警人工接管”写死成一堆难以维护的 `if-else` 或意大利面状态机（FSM），而是以**可视化可热加载的 XML 树**灵活编排！

---

## 09.2 Costmap2D 三层叠加机制与通胀避坑

Nav2 把导航环境表示为 `0–255` 的单字节栅格代价图（Costmap2D），按从下到上叠加三类核心图层：

| 图层名称 | 数据来源 | 典型代价数值 | 工程作用 |
| :--- | :--- | :---: | :--- |
| **Static Layer（静态层）** | `map_server` 发布的 `.pgm/.yaml` | `0`（空闲）/ `254`（墙） | 固定建筑轮廓与禁行区 |
| **Obstacle / Voxel Layer（障碍层）** | 实时 `/scan` 或 `/depth/points` | `254`（致命障碍） | 标记桌椅、行人等临时障碍（支持 `clearing` 清除已离开物体） |
| **Inflation Layer（膨胀层）** | 距离障碍物最近距离 $d$ 的指数衰减 | `253`（内切圆）→ `1~252` → `0` | 为机器人机身半径留出安全余量，并引导路径尽量走走廊中央！ |

膨胀层代价指数衰减公式（其中 $r_{\text{in}}$ 为机身内切半径，$\alpha$ 为 `cost_scaling_factor`）：

$$C(d) = \begin{cases} 254, & d = 0 \\ 253, & 0 < d \le r_{\text{in}} \\ \lfloor 252 \cdot \exp\left(-\alpha (d - r_{\text{in}})\right) \rfloor, & r_{\text{in}} < d \le r_{\text{inf}} \\ 0, & d > r_{\text{inf}} \end{cases}$$

> **调参黄金法则**：`inflation_radius` 必须 **大于** 机器人外接圆半径（`robot_radius`），否则规划器会算出“刚好贴墙擦过去”的撞墙路径；`cost_scaling_factor` 越大，代价衰减越陡，机器人越敢贴近狭窄门框通行（但太陡容易让路径贴墙）。

---

## 09.3 全局规划器（`NavFn` / `Smac`）与局部控制器（`DWB` / `MPPI`）

### 09.3.1 全局规划器选型

| 规划器 | 核心算法 | 适用底盘 | 优缺点 |
| :--- | :--- | :--- | :--- |
| **`NavFn`** | Dijkstra / 2D 网格 A* | 圆形全向/差速底盘 | 极快、配置简单，但**不考虑车辆最小转弯半径** |
| **`SmacPlanner2D`** | 增强 2D A* + 代价平滑 | 差速底盘室内巡检 | 路径比 NavFn 更居中光滑 |
| **`SmacPlannerHybrid`** | **Hybrid-A*（Reeds-Shepp 曲线）** | **阿克曼转向 / 矩形长宽比大车** | 严格满足最小转弯半径与倒车约束！ |

### 09.3.2 局部轨迹跟踪控制器选型

- **`DWB`（Dynamic Window Approach 升级版）**：在速度空间 $(v, \omega)$ 采样未来轨迹，用一组 Critics（`PathDist`、`GoalDist`、`BaseObstacle` 等）加权打分。轻量省 CPU，适合算力吃紧的嵌入式板卡。
- **`MPPI`（Model Predictive Path Integral，Jazzy 主力推荐！）**：并行采样 **1000–2000 条带高斯噪声的控制序列**，利用 **CPU AVX2/NEON SIMD** 批量滚动仿真，按指数加权期望 $\mathbf{u}^* = \sum w_k \mathbf{u}_k$ 直接融合最优控制！**无局部极小死锁、丝滑绕障、支持阿克曼与差速全车型！**

---

## 09.4 安装 ROS 2 Jazzy Nav2 与生产级核心 `nav2_params.yaml`

```bash
source /opt/ros/jazzy/setup.bash
sudo apt update && sudo apt install -y \
  ros-jazzy-navigation2 \
  ros-jazzy-nav2-bringup \
  ros-jazzy-behaviortree-cpp \
  ros-jazzy-nav2-mppi-controller
```

一份精简清晰的 **ROS 2 Jazzy `nav2_params.yaml`** 关键片段：

```yaml
bt_navigator:
  ros__parameters:
    global_frame: map
    robot_base_frame: base_footprint
    odom_topic: /odom
    bt_loop_duration: 10
    default_server_timeout: 20

planner_server:
  ros__parameters:
    expected_planner_frequency: 10.0
    planner_plugins: ["GridBased"]
    GridBased:
      plugin: "nav2_smac_planner::SmacPlanner2D"
      tolerance: 0.25
      allow_unknown: false

controller_server:
  ros__parameters:
    controller_frequency: 20.0
    enable_stamped_cmd_vel: true
    controller_plugins: ["FollowPath"]
    FollowPath:
      plugin: "nav2_mppi_controller::MPPIController"
      time_steps: 56
      model_dt: 0.05               # 56 * 0.05 = 2.8 s 预测时域
      batch_size: 1000             # AVX2 并行采样 1000 条轨迹
      vx_std: 0.2
      wz_std: 0.4
      vx_max: 0.8
      vx_min: -0.25
      wz_max: 1.5
      motion_model: "DiffDrive"

local_costmap:
  local_costmap:
    ros__parameters:
      update_frequency: 5.0
      publish_frequency: 2.0
      global_frame: odom
      robot_base_frame: base_footprint
      rolling_window: true
      width: 4
      height: 4
      resolution: 0.05
      robot_radius: 0.25
      plugins: ["obstacle_layer", "inflation_layer"]
      obstacle_layer:
        plugin: "nav2_costmap_2d::ObstacleLayer"
        observation_sources: scan
        scan:
          topic: /scan
          max_obstacle_height: 2.0
          clearing: true
          marking: true
          data_type: "LaserScan"
          raytrace_max_range: 4.0
          obstacle_max_range: 3.5
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        cost_scaling_factor: 4.0
        inflation_radius: 0.45
```

---

## 09.5 `BehaviorTree.CPP` 完整可编译 C++17 自定义导航恢复行为树实战

BehaviorTree（行为树）有四大核心返回状态：`SUCCESS`、`FAILURE`、`RUNNING`、`IDLE`，以及三大控制节点：
- **`Sequence`（顺序节点）**：从左到右执行，全部成功才成功，任一失败立刻返回 `FAILURE`（类似 `&&`）；
- **`Fallback`（回退/选择节点）**：从左到右尝试，任一成功即停止并返回 `SUCCESS`（类似 `||`，**Nav2 脱困恢复的核心！**）；
- **`RetryUntilSuccessful`（重试装饰器）**：反复执行子节点直到成功或达到最大次数。

下面这份**零 ROS 运行时依赖、仅依赖 `ros-jazzy-behaviortree-cpp`（或独立 `behaviortree_cpp`）的完整可编译 C++17 程序**，完整演示：
1. 自定义 4 个强类型状态/动作节点（`CheckBatteryOK`、`ComputePathToPose`、`FollowPath`、`RecoveryBackupSpin`）；
2. 通过 **Blackboard（黑板键值表）** 在节点间安全传递目标点、重试次数与故障码；
3. **动态故障注入模拟**：第 1 次跟踪时遇到“通道临时堵死”（返回 `FAILURE`），行为树自动触发 **清图 → 后退 → 原地旋转脱困（`RecoveryBackupSpin`）**，随后在第 2 次重新规划并成功抵达目标点！

### 09.5.1 `CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.20)
project(nav_bt_recovery_lab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(behaviortree_cpp REQUIRED)

add_executable(nav_bt_lab src/nav_bt_lab.cpp)
target_link_libraries(nav_bt_lab PRIVATE behaviortree_cpp::behaviortree_cpp)
target_compile_options(nav_bt_lab PRIVATE -O2 -Wall -Wextra)
```

### 09.5.2 `src/nav_bt_lab.cpp`（含内嵌标准 BT.CPP v4 XML）

```cpp
// nav_bt_lab.cpp
// 编译运行 (Ubuntu 24.04.5 LTS + ros-jazzy-behaviortree-cpp):
//   source /opt/ros/jazzy/setup.bash
//   cmake -S . -B build && cmake --build build -j
//   ./build/nav_bt_lab

#include <iostream>
#include <string>

#include "behaviortree_cpp/bt_factory.h"

namespace {

// 模拟机器人共享状态（真实项目中通过 ROS 2 Topic/Action 客户端读写）
struct RobotSimContext {
    double battery_pct = 78.0;
    int follow_attempts = 0;
    bool obstacle_blocking = true;
    std::string goal_name = "charging_dock";
};

// 1. 条件节点：电量安全检查
class CheckBatteryOK : public BT::ConditionNode {
public:
    CheckBatteryOK(const std::string& name, const BT::NodeConfig& cfg, RobotSimContext* ctx)
        : BT::ConditionNode(name, cfg), ctx_(ctx) {}

    static BT::PortsList providedPorts() {
        return {BT::InputPort<double>("min_pct", 20.0, "Minimum safe battery percentage")};
    }

    BT::NodeStatus tick() override {
        double min_pct = 20.0;
        (void)getInput("min_pct", min_pct);
        const bool ok = (ctx_->battery_pct >= min_pct);
        std::cout << "[CheckBatteryOK] battery=" << ctx_->battery_pct
                  << "% >= " << min_pct << "% -> " << (ok ? "SUCCESS" : "FAILURE") << "\n";
        return ok ? BT::NodeStatus::SUCCESS : BT::NodeStatus::FAILURE;
    }

private:
    RobotSimContext* ctx_;
};

// 2. 动作节点：全局路径规划（输出 planned_path 到 Blackboard）
class ComputePathToPose : public BT::SyncActionNode {
public:
    ComputePathToPose(const std::string& name, const BT::NodeConfig& cfg, RobotSimContext* ctx)
        : BT::SyncActionNode(name, cfg), ctx_(ctx) {}

    static BT::PortsList providedPorts() {
        return {
            BT::InputPort<std::string>("goal"),
            BT::OutputPort<std::string>("path_id"),
        };
    }

    BT::NodeStatus tick() override {
        std::string goal = ctx_->goal_name;
        (void)getInput("goal", goal);
        const std::string path_id = "smac_path_to_" + goal + "_v" + std::to_string(ctx_->follow_attempts + 1);
        setOutput("path_id", path_id);
        std::cout << "[ComputePath] Planned " << path_id << " -> SUCCESS\n";
        return BT::NodeStatus::SUCCESS;
    }

private:
    RobotSimContext* ctx_;
};

// 3. 动作节点：局部轨迹跟踪（模拟第 1 次被临时障碍阻挡失败，脱困后第 2 次成功！）
class FollowPath : public BT::SyncActionNode {
public:
    FollowPath(const std::string& name, const BT::NodeConfig& cfg, RobotSimContext* ctx)
        : BT::SyncActionNode(name, cfg), ctx_(ctx) {}

    static BT::PortsList providedPorts() {
        return {BT::InputPort<std::string>("path_id")};
    }

    BT::NodeStatus tick() override {
        std::string path_id;
        (void)getInput("path_id", path_id);
        ++ctx_->follow_attempts;

        if (ctx_->obstacle_blocking) {
            std::cout << "[FollowPath] Attempt #" << ctx_->follow_attempts
                      << " on " << path_id << " blocked by dynamic obstacle -> FAILURE\n";
            return BT::NodeStatus::FAILURE;
        }
        std::cout << "[FollowPath] Attempt #" << ctx_->follow_attempts
                  << " on " << path_id << " reached target! -> SUCCESS\n";
        return BT::NodeStatus::SUCCESS;
    }

private:
    RobotSimContext* ctx_;
};

// 4. 恢复动作节点：清代价地图 + 后退 0.3m + 旋转脱困
class RecoveryBackupSpin : public BT::SyncActionNode {
public:
    RecoveryBackupSpin(const std::string& name, const BT::NodeConfig& cfg, RobotSimContext* ctx)
        : BT::SyncActionNode(name, cfg), ctx_(ctx) {}

    static BT::PortsList providedPorts() {
        return {BT::InputPort<double>("backup_dist_m", 0.30, "Backup distance in meters")};
    }

    BT::NodeStatus tick() override {
        double dist = 0.30;
        (void)getInput("backup_dist_m", dist);
        std::cout << "[Recovery] Clearing local costmap, backing up " << dist
                  << " m, spinning 90 deg...\n";
        // 脱困成功：模拟临时遮挡物被绕开/移走
        ctx_->obstacle_blocking = false;
        std::cout << "[Recovery] Area cleared -> SUCCESS\n";
        return BT::NodeStatus::SUCCESS;
    }

private:
    RobotSimContext* ctx_;
};

// BehaviorTree.CPP v4 XML 导航与故障恢复树（结构等价于 Nav2 navigate_to_pose_w_replanning_and_recovery）
constexpr const char* kNavBehaviorTreeXml = R"(
<root BTCPP_format="4" main_tree_to_execute="NavWithRecovery">
  <BehaviorTree ID="NavWithRecovery">
    <Sequence name="RootSafetyAndNav">
      <CheckBatteryOK min_pct="20.0"/>
      <RetryUntilSuccessful num_attempts="3" name="RetryNavLoop">
        <Fallback name="NavigateOrRecover">
          <Sequence name="PlanAndFollow">
            <ComputePathToPose goal="{target_goal}" path_id="{active_path}"/>
            <FollowPath path_id="{active_path}"/>
          </Sequence>
          <Sequence name="RunRecovery">
            <RecoveryBackupSpin backup_dist_m="0.30"/>
            <AlwaysFailure/>  <!-- 强制触发外层 Retry 重新执行 PlanAndFollow! -->
          </Sequence>
        </Fallback>
      </RetryUntilSuccessful>
    </Sequence>
  </BehaviorTree>
</root>
)";

}  // namespace

int main() {
    RobotSimContext ctx;

    BT::BehaviorTreeFactory factory;
    factory.registerNodeType<CheckBatteryOK>("CheckBatteryOK", &ctx);
    factory.registerNodeType<ComputePathToPose>("ComputePathToPose", &ctx);
    factory.registerNodeType<FollowPath>("FollowPath", &ctx);
    factory.registerNodeType<RecoveryBackupSpin>("RecoveryBackupSpin", &ctx);

    auto blackboard = BT::Blackboard::create();
    blackboard->set<std::string>("target_goal", ctx.goal_name);

    auto tree = factory.createTreeFromText(kNavBehaviorTreeXml, blackboard);
    std::cout << "=== Running Nav2-Style BehaviorTree.CPP Recovery Lab ===\n";
    const BT::NodeStatus status = tree.tickWhileRunning();

    std::cout << "=== Final Tree Status: " << BT::toStr(status)
              << " (total FollowPath attempts: " << ctx.follow_attempts << ") ===\n";
    return (status == BT::NodeStatus::SUCCESS) ? 0 : 1;
}
```

预期终端输出：

```text
=== Running Nav2-Style BehaviorTree.CPP Recovery Lab ===
[CheckBatteryOK] battery=78% >= 20% -> SUCCESS
[ComputePath] Planned smac_path_to_charging_dock_v1 -> SUCCESS
[FollowPath] Attempt #1 on smac_path_to_charging_dock_v1 blocked by dynamic obstacle -> FAILURE
[Recovery] Clearing local costmap, backing up 0.3 m, spinning 90 deg...
[Recovery] Area cleared -> SUCCESS
[ComputePath] Planned smac_path_to_charging_dock_v2 -> SUCCESS
[FollowPath] Attempt #2 on smac_path_to_charging_dock_v2 reached target! -> SUCCESS
=== Final Tree Status: SUCCESS (total FollowPath attempts: 2) ===
```

> **精妙设计点**：注意 XML 里 `<RecoveryBackupSpin>` 后面紧跟了一个 `<AlwaysFailure/>`！因为如果恢复分支返回 `SUCCESS`，外层 `<Fallback>` 会立刻误以为“整个导航任务完成了”。加上 `<AlwaysFailure/>` 才能迫使外层 `<RetryUntilSuccessful>` 带着最新清空的代价地图**重新规划并追踪路径**！这是工业级 Nav2 行为树最经典的模式之一。

---

## 09.6 高频工程踩坑与面试追问清单

- **坑 1：机器人原地转圈不敢过门** → `inflation_radius` 过大或 `robot_radius` 按对角线虚标太胖，导致门框两边膨胀区完全封死（代价 253）。
- **坑 2：Nav2 报错 `Timed out waiting for transform from base_link to map`** → 检查 [第 08 章](/embodied/tutorials/08-lidar-visual-slam-engineering) SLAM/AMCL 是否已正常发布 `map -> odom`，以及 `use_sim_time` 是否全节点一致。
- **坑 3：Jazzy 下底盘不动** → 检查 `enable_stamped_cmd_vel` 与底盘控制器期待的消息类型（`Twist` vs `TwistStamped`）是否一致！
- **面试必问：行为树（Behavior Tree）相比有限状态机（FSM）的核心优势？** → 模块化与反应性极强（增加新恢复策略只需在 XML 里插入分支，避免 FSM 状态边数 $O(N^2)$ 爆炸），且支持 `RUNNING` 异步中断与热加载。

## 09.7 本章工程验收清单

- [ ] 能画出 `bt_navigator` → `planner_server` / `controller_server` / `behavior_server` / `Costmap2D` 的完整协作图。
- [ ] 理解膨胀层代价指数公式，能说出 `inflation_radius` 与 `cost_scaling_factor` 调参方向。
- [ ] 能对比 `NavFn` vs `SmacPlannerHybrid` 与 `DWB` vs `MPPI` 的工程选型边界。
- [ ] 已在 Ubuntu 24.04.5 LTS + ROS 2 Jazzy 上编译运行 `nav_bt_lab`，确认动态故障拦截、脱困恢复与二次重试成功输出 `SUCCESS`。
