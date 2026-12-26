---
title: 第 01 章：ROS 2 Jazzy 与 DDS 分布式实时通信架构
description: 面向 C/C++ 与电力通信规约工程师的 ROS 2 Jazzy (Ubuntu 24.04.5 LTS) 深度实战指南：Tier-1 apt 安装与 colcon 验证、DDS/RTPS 发现机制与电力规约类比、CycloneDDS vs FastDDS vs Zenoh 选型、五大 QoS 策略与分布式心跳看门狗、rclcpp 多线程执行器与回调组隔离、Intra-Process 指针零拷贝与 Iceoryx 共享内存、ros2_control 仿真/真机统一抽象，以及完整可编译 C++17 零拷贝高频流水线实战。
---

# 第 01 章：ROS 2 Jazzy 与 DDS 分布式实时通信架构

> **本章工程定位**：本章是**机器人与具身智能（Embodied AI）15 章独立课程**的开篇第一章。如果说姐妹课程[《端侧 AI 推理部署》](/edge-ai/project/)让你掌握了“让视觉模型与端侧大模型跑得极快”的大脑算力工程，那么从本章起，我们将打通**机器人神经网络（通信中间件）→ 脊髓反射（500 Hz–1 kHz 实时总线）→ 空间几何与状态估计（运动学/动力学/EKF）→ 导航、仿真、RL/模仿学习与 VLA 真机安全闭环**的全栈链路。
>
> 对于具备 **C/C++ 与电力通信规约（IEC 104 / IEC 61850 / Modbus）** 背景的工程师，ROS 2 的核心中间件 **DDS（Data Distribution Service）** 根本不是什么神秘的“机器人黑盒”，它本质上就是一套**自带服务发现、QoS 契约与共享内存零拷贝的工业级发布/订阅实时通信协议栈**！
>
> **跨课程前置知识衔接**：[端侧 AI 第 01 章：开发环境与端侧工具链](/edge-ai/tutorials/01-env-and-toolchain) · [端侧 AI 第 03 章：面向 AI 推理的现代 C++17 核心内功](/edge-ai/tutorials/03-modern-cpp-for-ai) · [端侧 AI 第 23 章：高吞吐并发流水线、工业规约与 Profiling](/edge-ai/tutorials/23-pipeline-protocol-profiling) · [端侧 AI 第 24 章：现代 CMake、交叉编译、ASan 与工业交付](/edge-ai/tutorials/24-cmake-cross-compile-delivery)

---

## 1.1 为什么 VMware + Ubuntu 24.04.5 LTS 是 ROS 2 Jazzy 的 Tier-1 黄金搭档？

许多初学者在切入机器人领域时容易陷入两个误区：一是以为没有独立 GPU 直通（GPU Passthrough）和几万元真机就学不了机器人底层；二是在 Ubuntu 24.04 上强行源码编译旧版 Humble 导致依赖地狱。

在 2025–2029 的现代机器人工程周期中，**ROS 2 Jazzy Jalisco（LTS，官方长期支持至 2029 年 5 月）** 的唯一 **Tier-1 一等支持 Linux 发行版正是 Ubuntu 24.04 LTS（Noble Numbat）**。你的 **VMware Workstation + Ubuntu 24.04.5 LTS** 开箱即带 **GCC 13、CMake 3.28、Python 3.12 与 Linux 6.8+/HWE 内核**，与 Jazzy 构成现代 C++17/20 机器人开发的最佳基座：

| 维度 | Ubuntu 24.04.5 LTS + **ROS 2 Jazzy（本章主线）** | Ubuntu 26.04 LTS + ROS 2 **Lyrical Luth**（2026-05 新 LTS） | Ubuntu 24.04 / 22.04 历史存量 |
| :--- | :--- | :--- | :--- |
| **LTS 支持周期** | **2024.05 – 2029.05（Ubuntu 24.04 稳健主力）** | **2026.05 – 2031.05（新一代 LTS，需升级 Ubuntu 26.04）** | `Kilted Kaiju`（2025.05–**2026.12 EOL**）；`Humble`（2022.05–2027.05） |
| **系统编译器与工具链** | **GCC 13 · CMake 3.28 · Python 3.12** | 新一代 26.04 工具链 | Humble 为 GCC 11.4 / Python 3.10 |
| **ROS 2 核心架构演进** | `EventsExecutor`、进程内零拷贝支持 `TRANSIENT_LOCAL`、`rmw_zenoh_cpp` 可选、`ROS_AUTOMATIC_DISCOVERY_RANGE` | **Tier-1 Eclipse Zenoh RMW**、**`EventsCBGExecutor`**、原生 Python `asyncio` | Humble 沿用旧版 `ROS_LOCALHOST_ONLY` |
| **VMware Workstation 兼容性** | **100% 原生契合**：与你的当前虚拟机直接匹配，全部生态包（Nav2 / `ros2_control` / `slam_toolbox`）最稳定 | 新项目/重装系统可关注；面试建议主动了解其 Zenoh 与执行器演进 | 旧 Humble 二进制 SDK 可用 Docker `osrf/ros:humble-desktop` 隔离 |

### 1.1.1 Ubuntu 24.04.5 LTS 一步到位安装 ROS 2 Jazzy（`apt` 官方二进制源）

在你的 VMware Ubuntu 24.04.5 LTS 终端中，按以下标准流程安装（全程约 5–10 分钟，**严禁在同一系统混装两个 ROS 2 发行版**）：

```bash
# 1. 确认系统 Locale 为 UTF-8（DDS 与 colcon 依赖 UTF-8 编码）
locale
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8
export LANG=en_US.UTF-8

# 2. 启用 Ubuntu Universe 源并导入 ROS 2 官方 GPG 密钥
sudo apt install -y software-properties-common curl gnupg lsb-release
sudo add-apt-repository -y universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  -o /usr/share/keyrings/ros-archive-keyring.gpg

# 3. 写入 ROS 2 Jazzy 官方软件源（自动识别 Ubuntu 24.04 代号 noble）
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
  http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo "$UBUNTU_CODENAME") main" | \
  sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

# 4. 安装桌面完整版（含 RViz2、demos、TF2）+ colcon 编译工具 + CycloneDDS + ros2_control
sudo apt update
sudo apt install -y \
  ros-jazzy-desktop \
  ros-dev-tools \
  python3-colcon-common-extensions \
  ros-jazzy-rmw-cyclonedds-cpp \
  ros-jazzy-ros2-control \
  ros-jazzy-ros2-controllers
```

> **嵌入式板端裁剪提示**：若将来部署到无桌面的 ARM64 工控机、RK3588 或 Jetson Orin，将上述 `ros-jazzy-desktop` 替换为轻量级的 `ros-jazzy-ros-base` 即可，省去 Qt/RViz2 等数百 MB 图形库依赖。

### 1.1.2 环境变量配置与 VMware 网络防踩坑（Jazzy 新规范）

在 `~/.bashrc` 末尾追加以下配置。特别注意 **`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`**——这是 ROS 2 Jazzy 取代旧版 `ROS_LOCALHOST_ONLY=1` 的官方新变量，能在 VMware 虚拟网卡（NAT / Bridged）下彻底避免 DDS 多播风暴或跨机串台：

```bash
# 追加到 ~/.bashrc
source /opt/ros/jazzy/setup.bash
export ROS_DOMAIN_ID=42                            # 逻辑隔离域（0..101），避免与局域网他人机器人互串
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST     # Jazzy 新规范（替代已废弃的 ROS_LOCALHOST_ONLY=1）：仅走 lo 回环！
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp       # 切换为工业实时机器人首选 CycloneDDS
```

加载生效并验证最小通信闭环与 `colcon` 工作空间：

```bash
source ~/.bashrc

# 终端 1：启动 C++ 发布者
ros2 run demo_nodes_cpp talker

# 终端 2：启动 C++ 订阅者（应每秒收到 "Hello World: N"）
ros2 run demo_nodes_cpp listener

# 终端 3：查看活跃节点、话题与 QoS 详情
ros2 node list
ros2 topic list -t
ros2 topic info /chatter --verbose
```

创建标准 `colcon` C++ 工作空间骨架（后续本章实战代码即放于此）：

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws
colcon build --symlink-install
source install/setup.bash
```

> **`--symlink-install` 的工程意义**：对配置文件、launch 脚本和 Python 模块建立符号链接而非反复拷贝，修改参数无需重编；对 C++ 二进制仍通过底层 CMake 3.28 增量编译，配合 `colcon build --packages-select my_pkg --cmake-args -DCMAKE_BUILD_TYPE=Release` 可精准编译单一功能包。

---

## 1.2 用电力通信规约视角拆解 DDS：RTPS 发现、多播/单播与 RMW 选型

ROS 1 时代最大的工业致命伤是存在中心化的 **`roscore`（XML-RPC Master）**——一旦 `roscore` 进程崩溃或工控机断网重连，整台机器人的所有节点发现链路全部瘫痪，且传输层强绑 TCPROS，极难满足硬实时与弱网抖动要求。

ROS 2 彻底抛弃了自研中心化协议，引入了久经航空航天、军工雷达与智能电网考验的 OMG 国际标准——**DDS（Data Distribution Service）**，其底层线路传输协议称为 **RTPS（Real-Time Publish-Subscribe，通常承载于 UDP/IP 或共享内存之上）**。

### 1.2.1 电力通信规约 ↔ ROS 2 DDS 架构精确映射表

如果你写过 **IEC 60870-5-104（IEC 104）**、**Modbus TCP** 或变电站自动化 **IEC 61850（GOOSE / SV）**，下面这张映射表能让你在 60 秒内彻底吃透 DDS 的底层灵魂：

| 通信机制维度 | 传统电力主站规约（IEC 104 / Modbus TCP） | 变电站过程层（IEC 61850 GOOSE / SV） | ROS 2 DDS（RTPS over UDP / SHM） |
| :--- | :--- | :--- | :--- |
| **拓扑模型** | 强主从（Master-Slave），依赖中心网关/前置机 | 去中心化点对多点组播发布/订阅 | **彻底去中心化 Peer-to-Peer 数据总线**（无 `roscore` 单点故障） |
| **数据获取方式** | 定时轮询 / 总召唤 + 突发上送 | 周期高速发布（SV）+ 变位急发（GOOSE） | 话题驱动 Pub/Sub + Service 请求响应 + Action 长任务反馈 |
| **地址配置与发现** | 静态点表（IP + 端口 + 公共地址 + 信息体地址） | 静态 SCD/CID 工程配置组播 MAC | **动态自动发现（SPDP + SEDP）**：节点上线自动广播元数据并匹配 Topic 与 QoS |
| **数据序列化** | 手工位域/小端定长字节流（ASDU） | ASN.1 BER 编码 | **CDR（Common Data Representation）** 紧凑二进制对齐序列化（由 `.msg`/IDL 编译期代码生成） |
| **链路保活看门狗** | IEC 104 `TESTFR act/con` 心跳帧 + `t1/t2/t3` 超时 | `TAL`（Time Allowed to Live）报文生存时间 | **QoS `Liveliness` + `Deadline` 策略**：底层自动维护租约心跳与超时回调 |
| **零拷贝通道** | 同机一般走本地回环或自定义共享内存 | 物理以太网帧直通 FPGA/网卡 | **同进程指针移交（Intra-Process）** + **跨进程 POSIX 共享内存（Iceoryx）** |

### 1.2.2 RTPS 两阶段动态发现（SPDP & SEDP）与网络端口计算

当你运行两个 ROS 2 节点时，底层 RTPS 在毫秒级内悄悄完成了两阶段握手：

```text
节点 A (DomainParticipant)                         节点 B (DomainParticipant)
         │                                                   │
         ├─── 1. SPDP: UDP 多播 239.255.0.1:7400+250*D ─────▶│  "我是节点 A，我的单播定位符是 192.168.1.10:17911"
         │◀── 1. SPDP: UDP 多播 / 单播回应 ───────────────────┤  "我是节点 B，我的单播定位符是 192.168.1.11:17913"
         │                                                   │
         ├─── 2. SEDP: 单播交换 Endpoint 元数据 ─────────────▶│  "我发布 /cmd_vel，类型 Twist，QoS=RELIABLE/VOLATILE"
         │◀── 2. SEDP: 单播校验 QoS 兼容性 ───────────────────┤  "我订阅 /cmd_vel，QoS=RELIABLE -> 匹配成功！"
         │                                                   │
         ══════ 3. 用户数据平面直连（UDP 单播 / 多播 / 共享内存）══════
```

- **端口计算公式（排查防火墙/抓包必备）**：RTPS 发现多播端口为：
  $$P_{\text{discovery\_multicast}} = 7400 + 250 \times \text{ROS\_DOMAIN\_ID}$$
  例如当 `ROS_DOMAIN_ID=42` 时，发现多播端口为 `7400 + 250 * 42 = 17900`（UDP）。如果现场工控机开启了 `ufw` 防火墙却未放行该 UDP 端口段，节点就会陷入“进程都活着但彼此看不见”的静默孤岛。
- **工厂 Wi-Fi 与多机多播风暴治理**：在 10 台以上移动机器人共用企业 Wi-Fi 的现场，Wi-Fi 路由器往往会限速或丢弃 UDP 多播包，导致 SPDP 发现丢包甚至卡死信道。生产解法有三种：
  1. 在 Jazzy 中配合 `ROS_STATIC_PEERS="192.168.1.10;192.168.1.11"` 精确指定单播对端；
  2. 使用 **FastDDS Discovery Server**（将发现流量收敛为轻量单播注册中心，数据面依然直连）；
  3. 使用 **CycloneDDS 静态单播 Peer XML**（显式关闭多播，指定对端 IP 列表）。

### 1.2.3 RMW 中间件选型：FastDDS vs CycloneDDS vs Zenoh

ROS 2 通过 **RMW（ROS Middleware Interface）** 抽象层解耦了上层 `rclcpp` 代码与底层 DDS 实现——**无需重新编译任何一行 C++ 业务代码，仅修改环境变量 `RMW_IMPLEMENTATION` 即可热切换通信底座**！

| RMW 实现 | 环境变量值 | 底层特点与工程优势 | 典型适用场景与注意事项 |
| :--- | :--- | :--- | :--- |
| **eProsima FastDDS** | `rmw_fastrtps_cpp` | ROS 2 Jazzy **默认实现**；功能最全，原生支持 Discovery Server 与内置 SHM 传输 | 通用研发；但在高频大包偶发崩溃重启场景需留意 `/dev/shm/fastrtps_*` 共享内存锁文件清理 |
| **Eclipse CycloneDDS** | `rmw_cyclonedds_cpp` | **纯 C 内核，代码精简，实时抖动极低、内存占用稳定**；原生对接 Iceoryx 零拷贝共享内存 | **宇树机器人（Unitree SDK2）、Autoware、多数硬实时具身团队首选！** |
| **Eclipse Zenoh** | `rmw_zenoh_cpp` | 非传统 DDS，面向跨广域网/弱网/NAT 与极简协议栈的新一代中间件（Jazzy 已提供官方 `apt` 二进制包 `ros-jazzy-rmw-zenoh-cpp`） | 多机跨网段云边协同、低带宽无线图传与远程遥操作 |

#### 生产级 `cyclonedds.xml` 调优模板（抑制大帧丢包与 VMware 网卡漂移）

```xml
<!-- 保存为 ~/cyclonedds.xml，使用前 export CYCLONEDDS_URI=file://$HOME/cyclonedds.xml -->
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain id="any">
    <General>
      <!-- 指定精确网卡名（VMware 单机用 lo；真机直连工控机网口填 eth0 / enp3s0） -->
      <Interfaces>
        <NetworkInterface name="lo" priority="default" multicast="default" />
      </Interfaces>
      <AllowMulticast>default</AllowMulticast>
      <!-- 提高单帧最大分片阈值，减少 1080P 图像/点云 IP 层碎片 -->
      <MaxMessageSize>65500B</MaxMessageSize>
    </General>
    <Internal>
      <!-- 配合 Linux sysctl 扩大 UDP 接收缓冲，防止高频点云突发导致内核丢包 -->
      <SocketReceiveBufferSize min="10MB"/>
    </Internal>
  </Domain>
</CycloneDDS>
```

> **Linux 内核 UDP 缓冲区配套调优**：若发现 30 FPS 图像或 20 Hz 激光雷达在高负载下偶发丢帧，务必执行 `sudo sysctl -w net.core.rmem_max=26214400 net.core.rmem_default=26214400` 将操作系统 UDP 接收队列上限提升至 25 MB（类比高并发电力采集网关调大 Socket Buffer）。

---

## 1.3 DDS QoS 策略深度剖析：杜绝“订阅静默”与构建分布式心跳看门狗

ROS 2 新手最常踩的坑是：“发布者在疯狂发数据，订阅者也连上了同名 Topic，为什么回调一次都不触发？”——90% 的根因都是 **QoS 不兼容（RxO: Request vs Offered 原则）**！

**RxO 核心铁律**：发布者“提供（Offered）”的服务质量必须 **大于等于** 订阅者“请求（Requested）”的服务质量，否则 DDS SEDP 匹配静默失败（不报错崩溃，只报一次警告并拒收数据）：

- Publisher `RELIABLE` + Subscriber `BEST_EFFORT` → **兼容**（按 `BEST_EFFORT` 传输）
- Publisher `BEST_EFFORT` + Subscriber `RELIABLE` → **不兼容！静默零消息！**
- Publisher `TRANSIENT_LOCAL` + Subscriber `VOLATILE` → **兼容**
- Publisher `VOLATILE` + Subscriber `TRANSIENT_LOCAL` → **不兼容！静默零消息！**

### 1.3.1 五大核心 QoS 策略工程选型表

| QoS 维度 | 常用枚举值 | 底层行为与性能代价 | 机器人工程黄金法则（绝不乱用！） |
| :--- | :--- | :--- | :--- |
| **Reliability（可靠性）** | `BEST_EFFORT` vs `RELIABLE` | `BEST_EFFORT` 类似纯 UDP，丢包直接跳过绝不卡顿；`RELIABLE` 通过 RTPS `HEARTBEAT` + `ACKNACK` 选择性重传 | **高频传感器流（相机、点云、500 Hz IMU）一律 `BEST_EFFORT`**（旧帧重传只会加剧延迟雪崩！）；**急停 E-Stop、模式切换、目标位姿、关节轨迹指令一律 `RELIABLE`** |
| **Durability（持久性）** | `VOLATILE` vs `TRANSIENT_LOCAL` | `TRANSIENT_LOCAL` 由发布者缓存最近历史样本，后启动的订阅者上线立刻收到最新一份（类比 IEC 104 总召唤） | 实时数据流用 `VOLATILE`；**静态 URDF（`/robot_description`）、静态外参（`/tf_static`）、栅格地图（`/map`）、相机内参一律 `TRANSIENT_LOCAL`** |
| **History & Depth（队列深度）** | `KEEP_LAST(N)` vs `KEEP_ALL` | 控制 DDS 内部缓存队列长度；`KEEP_ALL` 在消费慢时会无限涨内存或阻塞发布者 | **实时控制与感知一律 `KEEP_LAST(1)`**（永远消费最新一帧，丢弃过时陈旧帧！）；日志/离线录制才考虑 `KEEP_LAST(10..100)`；**生产控制环严禁 `KEEP_ALL`** |
| **Deadline（截止期限）** | 周期上限 `Duration`（如 `10 ms`） | 若连续两帧间隔超过 `Deadline`，DDS 立即回调双方注册的 `deadline_callback` | 监测 100 Hz 里程计或 50 Hz 视觉策略是否卡顿降频，超时即降速告警 |
| **Liveliness（存活性/看门狗）** | `AUTOMATIC` / `MANUAL_BY_TOPIC` + `lease_duration` | **DDS 原生分布式心跳看门狗！** 发布节点一旦段错误崩溃或死锁，超过租约时间（如 `200 ms`）立刻触发订阅侧 `liveliness_callback` | **上层 AI 规划节点与底层运控节点之间必配！** 一旦视觉/VLA 推理进程 OOM 挂掉，运控节点在 `200 ms` 内自动捕获失活事件并切入零力矩阻尼安全模式 |

### 1.3.2 现代 C++17 `rclcpp::QoS` 典型配置代码片段

```cpp
// 1. 高频传感器流（相机 / 点云 / 原始 IMU）：官方内置 SensorDataQoS()
// 等价于 KeepLast(5) + BEST_EFFORT + VOLATILE；若追求极限低延迟可进一步收紧为 KeepLast(1)
auto sensor_qos = rclcpp::QoS(rclcpp::KeepLast(1))
                      .best_effort()
                      .durability_volatile();

// 2. 静态配置与外参（URDF / Map / 标定参数）：晚到订阅者必收
auto latched_qos = rclcpp::QoS(rclcpp::KeepLast(1))
                       .reliable()
                       .transient_local();

// 3. 安全关键控制指令（带 50ms 截止期限 + 200ms 分布式看门狗）
auto safety_cmd_qos = rclcpp::QoS(rclcpp::KeepLast(1))
                          .reliable()
                          .durability_volatile()
                          .deadline(std::chrono::milliseconds(50))
                          .liveliness(RMW_QOS_POLICY_LIVELINESS_AUTOMATIC)
                          .liveliness_lease_duration(std::chrono::milliseconds(200));
```

---

## 1.4 `rclcpp` 现代 C++17 执行器模型与零拷贝（Intra-Process & Iceoryx）

写通 ROS 2 通信只是入门；**消除回调饿死（Callback Starvation）与消灭 1080P 图像内存拷贝风暴**，才是把 C++ 机器人节点从“玩具 Demo”拉升到“工业级低抖动架构”的分水岭。

### 1.4.1 `SingleThreadedExecutor` 回调饿死 vs `MultiThreadedExecutor` + `CallbackGroup`

在 ROS 2 中，节点只负责声明订阅者和定时器，真正驱动回调运行的是 **Executor（执行器）**。

如果你把一个 **25 ms 耗时的 YOLO 推理回调** 和一个 **5 ms（200 Hz）的关节看门狗/控制定时器** 放在同一个节点里，然后交给默认的 `rclcpp::spin(node)`（底层即 `SingleThreadedExecutor`）：

```text
SingleThreadedExecutor（单线程灾难）：
时间轴 ──▶ [25ms 视觉推理回调阻塞整个线程..........] [迟到 20ms 的控制定时器!] [丢拍!]

MultiThreadedExecutor + 两个独立 MutuallyExclusive CallbackGroup（隔离并行）：
Thread 1 (Group A: 视觉组) ──▶ [25ms 视觉推理回调..........] [25ms 视觉推理回调..........]
Thread 2 (Group B: 运控组) ──▶ [5ms 控制] [5ms 控制] [5ms 控制] [5ms 控制] [5ms 控制]
                                ▲ 零阻塞！两类回调互不干扰，同时各组内部依然串行免锁！
```

`rclcpp` 提供两种 **`CallbackGroup`** 语义：

1. **`CallbackGroupType::MutuallyExclusive`（组内互斥，默认推荐）**：同一组内的多个回调绝不会并发执行（保护组内共享成员变量无需额外加 `std::mutex`），但**不同组之间可以在 `MultiThreadedExecutor` 的线程池中完全并行**！
2. **`CallbackGroupType::Reentrant`（组内可重入）**：允许同一组甚至同一个回调被多个线程同时重入执行（适合无状态并发推理或高并发 Service 请求，但访问任何共享成员必须自加锁或使用原子变量）。

> **ROS 2 Jazzy 进阶提示**：Jazzy 新增了事件驱动的 **`rclcpp::experimental::executors::EventsExecutor`**，相比传统每次唤醒都要重建 WaitSet 的 `SingleThreadedExecutor`，CPU 开销与调度抖动显著降低。而对于 1 kHz 硬实时控制回路，工业界最佳实践是将其运行在独立线程的 `SingleThreadedExecutor` / `EventsExecutor` 中，并对该线程施加 `SCHED_FIFO` 与 CPU 绑核（详见 [第 02 章](/embodied/tutorials/02-socketcan-ethercat-rt-loop)）。

### 1.4.2 进程内零拷贝（Intra-Process Zero-Copy）：`std::unique_ptr` 指针直传

考虑一条标准的 1080P RGB 相机流水线：每帧 `1920 * 1080 * 3 = 6.22 MB`，30 FPS 带宽高达 **`186.6 MB/s`**。在传统多进程 DDS 路径下，一帧图像从相机节点到感知节点需要经历：

`写入 Image 对象` → `CDR 序列化拷贝` → `内核 Socket/UDP 分片拷贝` → `接收重组拷贝` → `CDR 反序列化拷贝` → `感知回调读取`（高达 **4–5 次全量内存拷贝** + 巨量 L3 Cache 污染！）。

当发布者与订阅者同属一个进程（例如组合进同一个 `rclcpp_components::ComponentContainer` 或同一 `main()` 进程）并开启 **`use_intra_process_comms(true)`** 时，ROS 2 会直接走进程内无锁环形缓冲区，通过 **`std::unique_ptr` 所有权转移**把堆内存地址原封不动交给下游：

```text
Publisher:                                    Subscriber:
auto msg = std::make_unique<Image>();         void on_image(Image::UniquePtr msg) {
// addr = 0x7f8a4c001010 (6.22 MB 图像)          // 收到完全相同的 addr = 0x7f8a4c001010!
pub_->publish(std::move(msg));  ── 仅传 8 字节指针 ──▶  // 0 次序列化，0 次 memcpy！
                                              }
```

**必须牢记的三条 `rclcpp` 进程内零拷贝铁律（踩坑率 99%）**：

1. **必须使用 `std::unique_ptr<Msg>` 发布并 `std::move`**：如果你写了 `pub_->publish(msg)`（传 `const Msg&` 左值引用），ROS 2 不得不深拷贝一份消息，零拷贝被**静默降级**！
2. **单订阅者 `UniquePtr` 独占，多订阅者自动退化为只读 `SharedPtr` 零拷贝**：如果某 Topic 有 1 个订阅者且回调签名接受 `Msg::UniquePtr`，则全程 0 拷贝且下游可直接原地修改（in-place 预处理！）；若有多个订阅者，建议回调签名接 `Msg::ConstSharedPtr`，ROS 2 会把同一份不可变内存共享给所有订阅者，依然 0 拷贝！
3. **跨版本兼容性提示**：ROS 2 Jazzy 已补齐进程内通信对 `TRANSIENT_LOCAL` 持久性的支持，但为了代码能同时无缝向后兼容存量 Humble 机器，实时流媒体 Topic 仍应保持 `Durability::VOLATILE`。

### 1.4.3 跨进程零拷贝：`Iceoryx` 共享内存与 Loaned Messages

在真实机器人系统中，我们有时**必须把 AI 视觉进程与安全运控进程隔离在两个独立 OS 进程中**（防止视觉模型推理 OOM 或第三方库段错误连累底层电机急停）。此时若仍要避免 1080P 图像拷贝，就轮到 **CycloneDDS + Eclipse Iceoryx（`iox-roudi` 共享内存守护进程） + ROS 2 Loaned Messages** 出场：

```text
[相机进程]                             [POSIX /dev/shm 共享内存池]                 [AI 感知进程]
1. auto loaned = pub->borrow_loaned_message();  ──向 RouDi 借出固定槽位──▶ [Slot #3]
2. 直接把图像写入 loaned.get().data                                         [Slot #3 已填满]
3. pub->publish(std::move(loaned));    ──仅通过 Iceoryx 无锁队列递交句柄──▶   4. 回调零拷贝直读 [Slot #3]
```

```cpp
// Iceoryx Loaned Message 零拷贝发布标准范式（需底层 RMW 开启共享内存支持）
if (pub_->can_loan_messages()) {
    auto loaned_msg = pub_->borrow_loaned_message();
    // 直接在共享内存段原地写入数据，零堆分配、零中间拷贝！
    loaned_msg.get().timestamp_ns = now_ns;
    std::memcpy(loaned_msg.get().pixels.data(), cam_dma_ptr, kFrameBytes);
    pub_->publish(std::move(loaned_msg));
}
```

> **核心工程约束（面试高频考点）**：`borrow_loaned_message()` **仅支持定长 POD（Plain Old Data）消息类型**！标准 `sensor_msgs::msg::Image` 内部的 `uint8[] data` 是动态变长 `std::vector`，在共享内存中无法直接映射裸指针。因此在工程落地时，通常采用两种方案之一：
> 1. 定义**定长数组 IDL 消息**（如 `uint8[6220800] data` 专供 1080P RGB，配合 `iceoryx` 原生零拷贝）；
> 2. 在共享内存/DMA-BUF 中分配图像环形池（类似 [端侧 AI 第 19 章 RKNN DMA-BUF 零拷贝](/edge-ai/tutorials/19-npu-rknn-zero-copy)），DDS Topic 只发一个 **64 字节的元数据描述符（`shm_fd` / `slot_id` / `timestamp`）**。

---

## 1.5 `ros2_control` 架构总览：一套控制代码横跨 MuJoCo 仿真与真机

在具身智能与腿足/机械臂开发中，最宝贵的架构原则是 **Sim-to-Real 同构代码**：绝不能仿真时写一套调 MuJoCo API 的代码，上真机时把控制算法全重写一遍！

ROS 2 官方工业标准框架 **`ros2_control`** 正是为此而生。它将**控制算法（Controllers）**与**物理/仿真硬件驱动（HardwareInterface）**彻底解耦：

```text
          上层规划 / AI 策略节点（Nav2 / MoveIt 2 / VLA 20~50Hz）
                                │  (ROS 2 Topic / Action)
                                ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                    ControllerManager（硬实时 500Hz~1kHz 环）              │
│  ┌──────────────────────┐  ┌──────────────────────┐  ┌───────────────┐  │
│  │ JointStateBroadcaster│  │ JointTrajectoryCtrl  │  │ MITImpedance  │  │
│  │ （发布 /joint_states）│  │ （轨迹插补控制器）     │  │ （自定义控制器）│  │
│  └──────────┬───────────┘  └──────────┬───────────┘  └───────┬───────┘  │
│             └─────────────────────────┼──────────────────────┘          │
│                      借用裸 double* State / Command Interfaces（零 malloc）│
│                                       ▼                                 │
│                            ResourceManager                              │
└───────────────────────────────────────┬─────────────────────────────────┘
                                        │  read(time, period) / write(time, period)
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
    [仿真插件: MuJoCo / Gazebo]                     [真机插件: SocketCAN / EtherCAT]
    读写仿真引擎 d->qpos / d->ctrl                   收发第 02 章 MIT 8 字节 CAN 帧！
```

### 1.5.1 `ros2_control` 的硬实时核心设计

1. **生命周期状态机（`rclcpp_lifecycle`）**：所有硬件驱动继承 `hardware_interface::SystemInterface`，严格经历 `on_init` → `on_configure`（打开 CAN/EtherCAT 句柄、预分配内存）→ `on_activate`（使能电机）→ 周期循环 → `on_deactivate`（电机下电切阻尼）。
2. **零动态分配的 `StateInterface` / `CommandInterface` 绑定**：在初始化阶段，硬件插件把每个关节的状态变量地址（`&hw_positions_[i]`, `&hw_velocities_[i]`, `&hw_efforts_[i]`）和指令变量地址（`&hw_commands_[i]`）导出给 `ResourceManager`。进入 1 kHz 硬实时控制环后，每个周期仅严格执行三步：
   - `hardware->read(time, period)`：从 SocketCAN / EtherCAT 或 MuJoCo 读取最新关节反馈写入 `hw_states_`；
   - `controller_manager->update(time, period)`：控制器读取状态并计算新指令写入 `hw_commands_`；
   - `hardware->write(time, period)`：将 `hw_commands_` 打包发往物理电机或写入 MuJoCo 仿真步进。
3. **无痛切换仿真与真机**：只需在 URDF 的 `<ros2_control>` 标签中更换 `<plugin>` 名称（从 `mujoco_ros2_control/MujocoSystem` 换成 `my_robot_hw/MitCanHardware`），上层全部控制器、TF2 树、视觉与策略节点**一行代码不改**！

---

## 1.6 完整可编译 C++17 实战：`rclcpp` 零拷贝进程内高频流水线

下面我们在 **Ubuntu 24.04.5 LTS + ROS 2 Jazzy（GCC 13）** 环境下手写一个**完整、可直接编译运行**的现代 C++17 功能包 `edge_ros2_zerocopy`，一次性验证本章全部核心工程机制：

1. **1080P（6.22 MB）大帧进程内零拷贝**：发布端分配 `std::unique_ptr<sensor_msgs::msg::Image>`，将指针地址写入 `frame_id` 并移交；订阅端直接校验接收到的 `UniquePtr` 地址是否与发布端**逐位一致**，并统计端到端微秒级（`us`）传输延迟！
2. **多线程执行器 + `CallbackGroup` 严格防饿死验证**：订阅端把模拟耗时 `25 ms` 的视觉推理回调与 `5 ms`（200 Hz）的快周期控制心跳定时器隔离在两个独立的 `MutuallyExclusive` 回调组中，实测控制定时器在重推理负载下是否仍稳定在 `5.0 ms` 节拍！
3. **QoS `Deadline` 与 `Liveliness` 看门狗事件挂载**：演示如何在 C++17 中为订阅端挂载截止期限超时与发布者失活回调。

### 1.6.1 创建功能包目录

```bash
mkdir -p ~/ros2_ws/src/edge_ros2_zerocopy/src
```

### 1.6.2 `~/ros2_ws/src/edge_ros2_zerocopy/package.xml`

```xml
<?xml version="1.0"?>
<?xml-model href="http://download.ros.org/schema/package_format3.xsd" schematypens="http://www.w3.org/2001/XMLSchema"?>
<package format="3">
  <name>edge_ros2_zerocopy</name>
  <version>1.0.0</version>
  <description>ROS 2 Jazzy C++17 Intra-Process Zero-Copy &amp; CallbackGroup Isolation Lab</description>
  <maintainer email="engineer@edgeai.studio">Edge AI Studio</maintainer>
  <license>MIT</license>

  <buildtool_depend>ament_cmake</buildtool_depend>

  <depend>rclcpp</depend>
  <depend>sensor_msgs</depend>

  <export>
    <build_type>ament_cmake</build_type>
  </export>
</package>
```

### 1.6.3 `~/ros2_ws/src/edge_ros2_zerocopy/CMakeLists.txt`

```cmake
cmake_minimum_required(VERSION 3.16)
project(edge_ros2_zerocopy LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)

add_executable(ros2_zerocopy_node src/ros2_zerocopy_node.cpp)
target_link_libraries(ros2_zerocopy_node PRIVATE
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
)

install(TARGETS ros2_zerocopy_node
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()
```

> **现代 CMake 细节**：这里采用 ROS 2 Jazzy 推荐的 `target_link_libraries(... rclcpp::rclcpp ${sensor_msgs_TARGETS})` 现代 Target 链接写法（与 [端侧 AI 第 24 章](/edge-ai/tutorials/24-cmake-cross-compile-delivery) 完全一脉相承），既避免全局污染，又面向未来 ROS 2 版本零废弃警告。

### 1.6.4 `~/ros2_ws/src/edge_ros2_zerocopy/src/ros2_zerocopy_node.cpp`

```cpp
// ros2_zerocopy_node.cpp
// 演示 ROS 2 Jazzy (Ubuntu 24.04.5 LTS / GCC 13)：
//   1. 1080P (6.22 MB) Image 进程内 std::unique_ptr 真零拷贝（校验收发地址完全一致）
//   2. MultiThreadedExecutor + 双 MutuallyExclusive CallbackGroup 隔离慢推理与快控制定时器
//   3. QoS Deadline + Liveliness 分布式看门狗事件回调注册

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <thread>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/image.hpp"

using namespace std::chrono_literals;

namespace {

constexpr uint32_t kImageWidth  = 1920;
constexpr uint32_t kImageHeight = 1080;
constexpr uint32_t kChannels    = 3;
constexpr size_t   kPayloadSize = static_cast<size_t>(kImageWidth) * kImageHeight * kChannels;

int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// 构建高频图像流 QoS：KeepLast(1) + BEST_EFFORT + VOLATILE
// 同时附加 Deadline (100ms) 与 Liveliness (500ms) 看门狗契约
rclcpp::QoS make_realtime_stream_qos() {
    return rclcpp::QoS(rclcpp::KeepLast(1))
        .best_effort()
        .durability_volatile()
        .deadline(100ms)
        .liveliness(RMW_QOS_POLICY_LIVELINESS_AUTOMATIC)
        .liveliness_lease_duration(500ms);
}

}  // namespace

// ============================================================================
// 1. 模拟高频 1080P 相机生产节点（30 Hz）
// ============================================================================
class CameraSimProducer : public rclcpp::Node {
public:
    explicit CameraSimProducer(const rclcpp::NodeOptions& options)
        : Node("camera_sim_producer", options) {
        rclcpp::PublisherOptions pub_opts;
        pub_opts.event_callbacks.deadline_callback =
            [this](rclcpp::QOSDeadlineOfferedInfo& info) {
                RCLCPP_WARN(this->get_logger(),
                            "[QoS Watchdog] Publisher missed deadline! total=%d",
                            info.total_count);
            };

        pub_ = this->create_publisher<sensor_msgs::msg::Image>(
            "/camera/image_raw", make_realtime_stream_qos(), pub_opts);

        // 30 Hz (约 33 ms) 发布一帧 6.22 MB 的 1080P RGB 图像
        timer_ = this->create_wall_timer(33ms, [this]() { this->publish_frame(); });

        RCLCPP_INFO(this->get_logger(),
                    "CameraSimProducer started (1920x1080x3 = %.2f MB/frame, intra_process=%s)",
                    static_cast<double>(kPayloadSize) / (1024.0 * 1024.0),
                    options.use_intra_process_comms() ? "ON" : "OFF");
    }

private:
    void publish_frame() {
        auto msg = std::make_unique<sensor_msgs::msg::Image>();
        msg->width = kImageWidth;
        msg->height = kImageHeight;
        msg->encoding = "rgb8";
        msg->step = kImageWidth * kChannels;
        msg->data.resize(kPayloadSize);

        // 写入轻量测试特征字节，避免全帧 memset 掩盖真实 IPC 传输耗时
        const uint8_t tag = static_cast<uint8_t>(seq_ & 0xFF);
        msg->data.front() = tag;
        msg->data.back() = static_cast<uint8_t>(tag ^ 0xA5);

        // 将原始指针地址与单调时间戳写入 header，供订阅端精确校验零拷贝与微秒级传输延迟
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(msg.get());
        const int64_t t_pub_ns = steady_now_ns();
        msg->header.stamp.sec = static_cast<int32_t>(t_pub_ns / 1000000000LL);
        msg->header.stamp.nanosec = static_cast<uint32_t>(t_pub_ns % 1000000000LL);

        std::ostringstream oss;
        oss << "seq=" << seq_ << "|addr=0x" << std::hex << raw_addr;
        msg->header.frame_id = oss.str();

        ++seq_;
        // 关键：必须 std::move(msg) 移交 unique_ptr 所有权，否则退化为深拷贝！
        pub_->publish(std::move(msg));
    }

    rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_;
    rclcpp::TimerBase::SharedPtr timer_;
    uint64_t seq_{0};
};

// ============================================================================
// 2. 感知 + 快周期控制混合节点（演示零拷贝校验与回调组隔离）
// ============================================================================
class PerceptionControlConsumer : public rclcpp::Node {
public:
    explicit PerceptionControlConsumer(const rclcpp::NodeOptions& options)
        : Node("perception_control_consumer", options) {
        // 创建两个相互独立的 MutuallyExclusive 回调组：
        // - vision_group_  专门运行耗时的 25 ms 视觉推理回调
        // - control_group_ 专门运行 5 ms (200 Hz) 高频控制心跳定时器
        vision_group_  = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);
        control_group_ = this->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive);

        rclcpp::SubscriptionOptions sub_opts;
        sub_opts.callback_group = vision_group_;
        sub_opts.event_callbacks.deadline_callback =
            [this](rclcpp::QOSDeadlineRequestedInfo& info) {
                RCLCPP_WARN(this->get_logger(),
                            "[QoS Watchdog] Vision frame deadline missed! delta=%d",
                            info.total_count_change);
            };
        sub_opts.event_callbacks.liveliness_callback =
            [this](rclcpp::QOSLivelinessChangedInfo& info) {
                RCLCPP_WARN(this->get_logger(),
                            "[QoS Watchdog] Liveliness changed: alive=%d, not_alive=%d",
                            info.alive_count, info.not_alive_count);
            };

        sub_ = this->create_subscription<sensor_msgs::msg::Image>(
            "/camera/image_raw",
            make_realtime_stream_qos(),
            [this](sensor_msgs::msg::Image::UniquePtr msg) {
                this->on_image(std::move(msg));
            },
            sub_opts);

        last_ctrl_ns_ = steady_now_ns();
        ctrl_timer_ = this->create_wall_timer(
            5ms, [this]() { this->on_control_tick(); }, control_group_);

        RCLCPP_INFO(this->get_logger(),
                    "PerceptionControlConsumer ready (2 isolated CallbackGroups active)");
    }

private:
    void on_image(sensor_msgs::msg::Image::UniquePtr msg) {
        const int64_t t_rx_ns = steady_now_ns();
        const int64_t t_pub_ns =
            static_cast<int64_t>(msg->header.stamp.sec) * 1000000000LL +
            static_cast<int64_t>(msg->header.stamp.nanosec);
        const double ipc_latency_us = static_cast<double>(t_rx_ns - t_pub_ns) / 1000.0;

        // 校验发布端指针地址与本端收到的 msg.get() 地址是否严格一致
        const uintptr_t rx_addr = reinterpret_cast<uintptr_t>(msg.get());
        uintptr_t tx_addr = 0;
        const auto pos = msg->header.frame_id.find("addr=0x");
        if (pos != std::string::npos) {
            tx_addr = std::stoull(msg->header.frame_id.substr(pos + 7), nullptr, 16);
        }
        const bool is_zero_copy = (tx_addr != 0 && tx_addr == rx_addr);

        ++vision_frames_;
        if (vision_frames_ % 15 == 1) {
            RCLCPP_INFO(this->get_logger(),
                        "[Vision] %s | rx_addr=0x%lx | %s | IPC=%.1f us | payload=%.2f MB",
                        msg->header.frame_id.c_str(),
                        static_cast<unsigned long>(rx_addr),
                        is_zero_copy ? "ZERO-COPY CONFIRMED" : "COPIED!",
                        ipc_latency_us,
                        static_cast<double>(msg->data.size()) / (1024.0 * 1024.0));
        }

        // 模拟 25 ms 的端侧目标检测/VLA 推理重计算：
        // 若没有独立 CallbackGroup + MultiThreadedExecutor，这 25 ms 会直接卡死下方的 5 ms 控制环！
        std::this_thread::sleep_for(25ms);
    }

    void on_control_tick() {
        const int64_t now_ns = steady_now_ns();
        const double dt_ms = static_cast<double>(now_ns - last_ctrl_ns_) / 1e6;
        last_ctrl_ns_ = now_ns;

        if (dt_ms > max_ctrl_dt_ms_) {
            max_ctrl_dt_ms_ = dt_ms;
        }
        sum_ctrl_dt_ms_ += dt_ms;
        ++ctrl_ticks_;

        // 每 200 次控制拍（约 1 秒）汇报一次控制定时器健康度
        if (ctrl_ticks_ % 200 == 0) {
            const double avg_ms = sum_ctrl_dt_ms_ / 200.0;
            RCLCPP_INFO(this->get_logger(),
                        "[Control 200Hz] 200 ticks ok | avg_dt=%.2f ms | max_dt=%.2f ms "
                        "(unblocked by 25ms vision callback!)",
                        avg_ms, max_ctrl_dt_ms_);
            sum_ctrl_dt_ms_ = 0.0;
            max_ctrl_dt_ms_ = 0.0;
        }
    }

    rclcpp::CallbackGroup::SharedPtr vision_group_;
    rclcpp::CallbackGroup::SharedPtr control_group_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_;
    rclcpp::TimerBase::SharedPtr ctrl_timer_;

    uint64_t vision_frames_{0};
    uint64_t ctrl_ticks_{0};
    int64_t  last_ctrl_ns_{0};
    double   sum_ctrl_dt_ms_{0.0};
    double   max_ctrl_dt_ms_{0.0};
};

// ============================================================================
// 3. 主入口：同进程挂载双节点 + 4 线程 MultiThreadedExecutor
// ============================================================================
int main(int argc, char* argv[]) {
    rclcpp::init(argc, argv);

    // 显式启用 Intra-Process Zero-Copy
    rclcpp::NodeOptions opts;
    opts.use_intra_process_comms(true);

    auto producer = std::make_shared<CameraSimProducer>(opts);
    auto consumer = std::make_shared<PerceptionControlConsumer>(opts);

    rclcpp::executors::MultiThreadedExecutor executor(rclcpp::ExecutorOptions(), 4);
    executor.add_node(producer);
    executor.add_node(consumer);

    executor.spin();
    rclcpp::shutdown();
    return 0;
}
```

### 1.6.5 编译运行与实测对照实验

```bash
cd ~/ros2_ws
colcon build --packages-select edge_ros2_zerocopy --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 run edge_ros2_zerocopy ros2_zerocopy_node
```

预期终端输出（注意观察 `addr=0x...` 与 `rx_addr=0x...` **完全一致**，且 6.22 MB 的 1080P 图像传输延迟仅几十微秒，同时 200 Hz 控制环完全不受 25 ms 视觉推理阻塞）：

```text
[INFO] [camera_sim_producer]: CameraSimProducer started (1920x1080x3 = 6.22 MB/frame, intra_process=ON)
[INFO] [perception_control_consumer]: PerceptionControlConsumer ready (2 isolated CallbackGroups active)
[INFO] [perception_control_consumer]: [Vision] seq=0|addr=0x7f4a2c001380 | rx_addr=0x7f4a2c001380 | ZERO-COPY CONFIRMED | IPC=28.4 us | payload=6.22 MB
[INFO] [perception_control_consumer]: [Vision] seq=15|addr=0x7f4a2c001380 | rx_addr=0x7f4a2c001380 | ZERO-COPY CONFIRMED | IPC=19.7 us | payload=6.22 MB
[INFO] [perception_control_consumer]: [Control 200Hz] 200 ticks ok | avg_dt=5.01 ms | max_dt=5.64 ms (unblocked by 25ms vision callback!)
```

> **强烈建议动手做一次“反面对照实验”**：
> 1. 把 `opts.use_intra_process_comms(true)` 改为 `false` 重编运行——你会立刻看到 `COPIED!` 且 6.22 MB 图像的 `IPC` 延迟飙升至 `3,000–12,000 us`（暴涨 **100 倍以上**！）；
> 2. 把 `MultiThreadedExecutor` 换回 `SingleThreadedExecutor`——你会立刻看到 `[Control 200Hz]` 的 `max_dt` 暴涨到 **`25–35 ms`**，直观体会什么叫**回调饿死**！

---

## 1.7 本章工程验收清单

- [ ] 已在 VMware Ubuntu 24.04.5 LTS 完成 ROS 2 Jazzy、CycloneDDS 与 `colcon` 工作空间安装，并设置 `ROS_DOMAIN_ID` 与 `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`。
- [ ] 能向面试官清晰类比 IEC 104 / IEC 61850 与 DDS RTPS（SPDP/SEDP 发现、CDR 序列化、QoS 契约、分布式看门狗）的工程异同。
- [ ] 牢记 QoS RxO 兼容原则，能针对高频相机（`BEST_EFFORT` + `KEEP_LAST(1)`）、静态 URDF（`RELIABLE` + `TRANSIENT_LOCAL`）与安全控制指令（`RELIABLE` + `Deadline` + `Liveliness`）给出零失误配置。
- [ ] 已编译并运行 `ros2_zerocopy_node`，亲眼验证 6.22 MB 1080P 图像进程内 `UniquePtr` 地址完全一致（`< 50 us` IPC 延迟）及双 `CallbackGroup` 对 200 Hz 控制定时器的防饿死保护，并完成关闭零拷贝/单线程对照实验。
- [ ] 理解 `ros2_control` 的 `HardwareInterface` ↔ `ControllerManager` 解耦设计，明白如何把下一章的实时电机总线驱动无缝挂载到统一控制框架之下。

👉 **下一章**：[第 02 章：实时总线（SocketCAN / EtherCAT）与 500 Hz–1 kHz 控制环](/embodied/tutorials/02-socketcan-ethercat-rt-loop)
