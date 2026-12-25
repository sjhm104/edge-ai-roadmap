<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const STORAGE_KEY = 'embodied_track_progress_v1'
const totalMilestones = 15
const completedIds = ref<string[]>([])

onMounted(() => {
  try {
    const raw = localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (Array.isArray(parsed)) completedIds.value = parsed
    }
  } catch {}
})

const completedCount = computed(() => completedIds.value.length)
const progressPercent = computed(() =>
  Math.min(100, Math.round((completedCount.value / totalMilestones) * 100))
)

const stackStages = [
  { step: 'MODULE 01', title: '通信与硬件抽象', tech: 'ROS2 · CAN · Control', link: '/embodied/tutorials/01-ros2-jazzy-dds-zerocopy.html' },
  { step: 'MODULE 02', title: '运动学与动力学', tech: 'SE(3) · Pinocchio · WBC', link: '/embodied/tutorials/04-se3-kinematics-tf2-and-ik.html' },
  { step: 'MODULE 03', title: '感知同步与导航', tech: 'ESKF · SLAM · Nav2', link: '/embodied/tutorials/07-sensor-sync-and-state-estimation.html' },
  { step: 'MODULE 04', title: '仿真与运动学习', tech: 'MuJoCo · PPO · ACT', link: '/embodied/tutorials/10-mujoco-cpu-physics-simulation.html' },
  { step: 'MODULE 05', title: 'VLA 与安全交付', tech: '双系统 · 加速 · FSM', link: '/embodied/tutorials/13-vla-dual-system-architecture.html' }
]

const modules = [
  {
    name: '模块一 · 机器人实时中间件、总线与硬件抽象',
    subtitle: '把电力通信与嵌入式 C++ 底座直接平移为 ROS 2 Jazzy + SocketCAN/EtherCAT + ros2_control 工程能力',
    items: [
      { num: '01', title: 'ROS 2 Jazzy 与 DDS 分布式实时通信', desc: 'QoS 黄金组合、EventsExecutor、进程内零拷贝、iceoryx 共享内存与工业规约对照。', link: '/embodied/tutorials/01-ros2-jazzy-dds-zerocopy.html' },
      { num: '02', title: '实时总线（SocketCAN / EtherCAT）与控制环', desc: 'vcan0 虚拟总线、MIT 8B 力控位域帧、PREEMPT_RT、mlockall 与 500 Hz 抖动测量。', link: '/embodied/tutorials/02-socketcan-ethercat-rt-loop.html' },
      { num: '03', title: 'ros2_control 硬件抽象层与控制器架构', desc: 'SystemInterface 插件、ResourceManager、ControllerManager 与自定义 MIT CAN 驱动。', link: '/embodied/tutorials/03-ros2-control-and-hardware-abstraction.html' }
    ]
  },
  {
    name: '模块二 · 运动学、动力学与现代运控',
    subtitle: '掌握机械臂、四足与人形机器人共用的数学语言和 C++17 微秒级求解库',
    items: [
      { num: '04', title: '刚体变换 SO(3)/SE(3)、TF2 与阻尼逆运动学', desc: '四元数 SLERP、URDF/TF2 树、几何雅可比与 DLS 抗奇异 6-DOF IK 求解器。', link: '/embodied/tutorials/04-se3-kinematics-tf2-and-ik.html' },
      { num: '05', title: '刚体动力学与 Pinocchio C++17 微秒级求解', desc: '拉格朗日/牛顿-欧拉方程、RNEA 重力补偿、CRBA 惯量矩阵与 Pinocchio 实战。', link: '/embodied/tutorials/05-rigid-body-dynamics-and-pinocchio.html' },
      { num: '06', title: '阻抗控制、轨迹规划、MPC 与全身控制 WBC', desc: '笛卡尔阻抗柔顺控制、五次多项式/S-Curve 规划、SRBD 线性化 MPC 与分层 QP 思路。', link: '/embodied/tutorials/06-impedance-mpc-and-wbc.html' }
    ]
  },
  {
    name: '模块三 · 多传感器同步、SLAM 与自主导航',
    subtitle: '打通移动机器人与巡检狗/AMR 岗位高频追问的感知融合与导航工程全栈',
    items: [
      { num: '07', title: '多传感器时间同步、手眼标定与 EKF/ESKF', desc: 'PTP/PPS 硬件触发、ApproximateTime、AX=XB 手眼标定与马氏距离野值剔除融合。', link: '/embodied/tutorials/07-sensor-sync-and-state-estimation.html' },
      { num: '08', title: '激光与视觉 SLAM 工程全栈（FAST-LIO2 / slam_toolbox）', desc: 'ICP/NDT 配准、视觉前端、位姿图回环、IESKF 剖析与纯 C++17 2D ICP 收敛实验。', link: '/embodied/tutorials/08-lidar-visual-slam-engineering.html' },
      { num: '09', title: 'Nav2 自主导航、代价地图与 BehaviorTree.CPP', desc: 'Costmap2D 膨胀层、Smac/NavFn 全局规划、DWB/MPPI 局部控制与自定义恢复行为树。', link: '/embodied/tutorials/09-nav2-path-planning-and-bt.html' }
    ]
  },
  {
    name: '模块四 · 物理仿真、强化学习与模仿学习',
    subtitle: '零 GPU 在 VMware Ubuntu 24.04.5 跑通 MuJoCo 仿真、RL 运控部署与 ACT/Flow Matching',
    items: [
      { num: '10', title: 'MuJoCo 纯 CPU 高速物理仿真与 mujoco_ros2_control', desc: '官方 C SDK、MJCF 接触/求解器参数、PD+重力补偿仿真与 5 点 Sim-to-Real 清单。', link: '/embodied/tutorials/10-mujoco-cpu-physics-simulation.html' },
      { num: '11', title: '强化学习运控部署（PPO）与 Sim-to-Real 工程', desc: '本体观测历史堆叠、域随机化、ONNX 导出与纯 C++17 50 Hz RL + 500 Hz PD 闭环。', link: '/embodied/tutorials/11-rl-locomotion-and-sim2real.html' },
      { num: '12', title: '模仿学习：LeRobot、ACT 与 Diffusion / Flow Matching', desc: '遥操作数据管线、Action Chunk CVAE、DDIM/Euler 采样裁剪加速与 ONNX 导出实测。', link: '/embodied/tutorials/12-imitation-learning-act-diffusion.html' }
    ]
  },
  {
    name: '模块五 · 具身 VLA 双系统部署与安全交付',
    subtitle: '把端侧 AI 推理优化焊进 500 Hz 确定性伺服安全闭环，直接支撑 EmbodiedCtrl-VLA Pro',
    items: [
      { num: '13', title: '具身 VLA 双系统解耦与 Action Chunking', desc: 'OpenVLA / π0 双域异步架构、时延补偿、Temporal Ensembling 与无锁双缓冲实验。', link: '/embodied/tutorials/13-vla-dual-system-architecture.html' },
      { num: '14', title: '具身端侧 VLA 推理优化与 Jetson Orin 加速', desc: '三段式延迟账本、Action Head 混合精度保护、Token 压缩与 CUDA Graph 尾延迟优化。', link: '/embodied/tutorials/14-edge-vla-inference-optimization.html' },
      { num: '15', title: '机器人安全状态机、故障注入与实机交付', desc: '6 状态主动阻尼 FSM、5 层防御护栏、多源看门狗、CRC32 黑匣子与上电验收清单。', link: '/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery.html' }
    ]
  }
]
</script>

<template>
  <div class="subsite-home">
    <section class="hero-section">
      <div class="hero-eyebrow">
        <span class="pulse-dot"></span>
        <span>Embodied AI Sub-Site · 15 章精炼进阶 × 1 个全栈旗舰项目</span>
      </div>

      <h1 class="hero-title">
        打通 ROS 2 实时运控与 VLA，<br />
        <span class="gradient-headline">用 C++ 掌控每一毫秒力矩。</span>
      </h1>

      <p class="hero-subtitle">
        复用端侧 AI 的 C++17 / ONNX / 量化底座，在 <strong>VMware Ubuntu 24.04.5 LTS + ROS 2 Jazzy + 纯 CPU MuJoCo + <code>vcan0</code></strong> 零 GPU 环境下，系统补齐从总线驱动、运动学动力学、导航仿真到 <strong>EmbodiedCtrl-VLA Pro</strong> 的全部硬核能力。
      </p>

      <div class="hero-actions">
        <a :href="withBase('/embodied/project/')" class="btn-emb-primary">
          进入 EmbodiedCtrl-VLA Pro →
        </a>
        <a :href="withBase('/embodied/roadmap/')" class="btn-emb-secondary">
          查看 15 周路线与打卡
        </a>
      </div>

      <div class="pipeline-strip">
        <a
          v-for="item in stackStages"
          :key="item.step"
          :href="withBase(item.link)"
          class="pipeline-node"
        >
          <span class="node-step">{{ item.step }}</span>
          <strong class="node-title">{{ item.title }}</strong>
          <span class="node-tech">{{ item.tech }}</span>
        </a>
      </div>
    </section>

    <!-- Bento -->
    <section class="bento-section">
      <div class="bento-grid">
        <div class="bento-card">
          <div>
            <span class="bento-tag">15-WEEK ROADMAP · 独立本地进度</span>
            <h3>机器人与具身智能 15 周追踪</h3>
            <p>
              按周拆解 15 个硬核里程碑，完整覆盖 ROS 2 Jazzy、SocketCAN、<code>ros2_control</code>、Pinocchio、SLAM/Nav2、MuJoCo、RL/ACT 与 VLA 双系统交付。
            </p>
          </div>
          <div class="progress-widget">
            <div class="progress-meta">
              <span>当前分站完成度</span>
              <strong>{{ completedCount }} / {{ totalMilestones }} ({{ progressPercent }}%)</strong>
            </div>
            <div class="progress-track">
              <div class="progress-fill" :style="{ width: progressPercent + '%' }"></div>
            </div>
            <div class="bento-links">
              <a :href="withBase('/embodied/roadmap/')">打开 15 周打卡清单 →</a>
              <a :href="withBase('/embodied/roadmap/interview-guide.html')">机器人求职与 R1–R15 真题 →</a>
            </div>
          </div>
        </div>

        <div class="bento-card bento-titanium">
          <span class="bento-tag">WHY COMMUNICATION + C++ WINS</span>
          <h3>为什么你的现有背景是具身稀缺壁垒？</h3>
          <ul class="migration-list">
            <li>
              <span>IEC 104 / Modbus 位域帧与 CRC 校验</span>
              <strong>→ MIT 8B SocketCAN 与 EtherCAT PDO/SDO</strong>
            </li>
            <li>
              <span>定点标度换算与量纲边界钳位</span>
              <strong>→ 关节位置 / 速度 / 力矩安全编解码</strong>
            </li>
            <li>
              <span>无锁环形缓冲与零堆分配内存池</span>
              <strong>→ 20 Hz VLA × 500 Hz 伺服 TripleBuffer 解耦</strong>
            </li>
            <li>
              <span>断链看门狗与 Fail-Safe 继电保护</span>
              <strong>→ 超时主动阻尼（Kp=0, Kd&gt;0）安全状态机</strong>
            </li>
          </ul>
        </div>
      </div>
    </section>

    <!-- Single Flagship Project Spotlight -->
    <section class="flagship-spotlight">
      <a :href="withBase('/embodied/project/')" class="spotlight-card">
        <span class="project-badge">SOLE FLAGSHIP PROJECT · 6 篇零省略全源码</span>
        <h2>EmbodiedCtrl-VLA Pro</h2>
        <p class="spotlight-sub">真实 MuJoCo 6-DOF 仿真 × MIT SocketCAN × FK/DLS-IK/重力补偿 × 混合精度 VLA × 黑匣子</p>
        <p class="spotlight-desc">
          把 15 章机器人与具身智能精炼精华全部压进 1 个真正有面试统治力的 20 文件全源码工程：在纯 CPU 的 Ubuntu 24.04.5 虚拟机里跑通 1 kHz MuJoCo 刚体仿真（附解析动力学零依赖回退）、MIT 8B <code>vcan0</code> 通信、DLS 抗奇异逆解与重力前馈、ONNX 混合精度 VLA 策略、Wait-Free 三缓冲时间集成、6 状态主动阻尼 FSM、CRC32 黑匣子飞行记录仪与可选 ROS 2 Jazzy 桥接。
        </p>
        <div class="metric-pills">
          <span class="metric-pill">MuJoCo 6-DOF MJCF 仿真</span>
          <span class="metric-pill">MIT 8B vcan0 驱动</span>
          <span class="metric-pill">DLS-IK + 重力前馈补偿</span>
          <span class="metric-pill">CRC32 黑匣子故障冻结</span>
        </div>
        <span class="project-enter">进入 6 篇完整工程手册 →</span>
      </a>
    </section>

    <!-- 15 Chapters -->
    <section class="curriculum-section">
      <div class="section-header">
        <span class="section-eyebrow">15-Chapter Focused Curriculum</span>
        <h2>五大模块 · 15 章机器人与具身智能进阶教程</h2>
        <p>假定你已具备基础 C++17 / ONNX / 量化概念（可按需查阅<a :href="withBase('/edge-ai/')">端侧 AI 分站</a>），直奔机器人与具身硬核核心。</p>
      </div>

      <div v-for="mod in modules" :key="mod.name" class="module-block">
        <div class="module-head">
          <h3>{{ mod.name }}</h3>
          <p>{{ mod.subtitle }}</p>
        </div>
        <div class="chapter-grid">
          <a
            v-for="ch in mod.items"
            :key="ch.num"
            :href="withBase(ch.link)"
            class="chapter-card"
          >
            <span class="chapter-num">CH {{ ch.num }}</span>
            <h4>{{ ch.title }}</h4>
            <p>{{ ch.desc }}</p>
          </a>
        </div>
      </div>
    </section>

    <!-- Bottom Banner -->
    <section class="resource-banner">
      <div class="resource-banner-inner">
        <div>
          <span class="bento-tag">EMBODIED &amp; ROBOTICS DIRECTORY</span>
          <h3>机器人中间件、控制仿真、SLAM/Nav2 与具身 VLA 权威生态</h3>
          <p>一站式检索 ROS 2 Jazzy / ros2_control / Pinocchio / MuJoCo / LeRobot / openpi / FAST-LIO2 / Foxglove 等 24 项精选资源。</p>
        </div>
        <a :href="withBase('/embodied/resources/')" class="btn-emb-primary">打开具身智能资源库 →</a>
      </div>
    </section>
  </div>
</template>

<style scoped>
.subsite-home { max-width: 1180px; margin: 0 auto; padding: 24px 24px 88px; }
.hero-section { text-align: center; padding: 48px 0 42px; }
.hero-eyebrow { display: inline-flex; align-items: center; gap: 8px; padding: 6px 16px; border-radius: 980px; background: var(--apple-surface-secondary); border: 1px solid var(--apple-border); font-size: 13px; font-weight: 500; color: var(--apple-ink-secondary); margin-bottom: 22px; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: #00a896; box-shadow: 0 0 0 4px rgba(0, 168, 150, 0.16); }
.hero-title { font-size: clamp(2.2rem, 5vw, 3.9rem); font-weight: 700; letter-spacing: -0.036em; line-height: 1.12; color: var(--apple-ink); margin: 0 auto 20px; }
.gradient-headline { background: linear-gradient(135deg, #00897b 0%, #30d158 100%); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.dark .gradient-headline { background: linear-gradient(135deg, #2ee6a6 0%, #30d158 100%); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.hero-subtitle { max-width: 760px; margin: 0 auto 30px; font-size: clamp(0.98rem, 1.4vw, 1.12rem); line-height: 1.68; color: var(--apple-ink-secondary); }
.hero-actions { display: flex; justify-content: center; flex-wrap: wrap; gap: 14px; margin-bottom: 44px; }
.btn-emb-primary { display: inline-flex; align-items: center; justify-content: center; padding: 13px 28px; border-radius: 980px; background: #00897b; color: #fff !important; font-size: 15px; font-weight: 600; text-decoration: none !important; box-shadow: 0 8px 22px rgba(0, 137, 123, 0.24); transition: transform 0.2s ease, background-color 0.2s ease; white-space: nowrap; }
.btn-emb-primary:hover { background: #00796b; transform: translateY(-1px); }
.btn-emb-secondary { display: inline-flex; align-items: center; justify-content: center; padding: 13px 26px; border-radius: 980px; background: var(--apple-surface); color: var(--apple-ink) !important; border: 1px solid var(--apple-border-strong); font-size: 15px; font-weight: 500; text-decoration: none !important; transition: all 0.2s ease; }
.btn-emb-secondary:hover { border-color: #00a896; color: #00897b !important; transform: translateY(-1px); }
.pipeline-strip { display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; text-align: left; }
.pipeline-node { display: flex; flex-direction: column; gap: 4px; padding: 15px 16px; border-radius: 16px; background: var(--apple-surface); border: 1px solid var(--apple-border); text-decoration: none !important; box-shadow: var(--apple-shadow-sm); transition: transform 0.2s ease, border-color 0.2s ease; }
.pipeline-node:hover { transform: translateY(-2px); border-color: #00a896; }
.node-step { font-size: 10px; font-weight: 700; letter-spacing: 0.06em; color: #00897b; }
.dark .node-step { color: #30d158; }
.node-title { font-size: 13.5px; font-weight: 600; color: var(--apple-ink); }
.node-tech { font-size: 11.2px; color: var(--apple-ink-tertiary); }
.bento-section { padding: 16px 0 32px; }
.bento-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
.bento-card { background: var(--apple-surface); border: 1px solid var(--apple-border); border-radius: 24px; padding: 28px 30px; box-shadow: var(--apple-shadow-sm); display: flex; flex-direction: column; justify-content: space-between; }
.bento-titanium { background: linear-gradient(160deg, #13211e 0%, #0d1211 100%); color: #f5f5f7; border-color: rgba(48, 209, 88, 0.22); }
.bento-titanium h3 { color: #f5f5f7 !important; }
.bento-titanium .bento-tag { color: #30d158; }
.bento-tag { font-size: 11.5px; font-weight: 700; letter-spacing: 0.06em; color: #00897b; margin-bottom: 10px; display: inline-block; }
.dark .bento-tag { color: #30d158; }
.bento-card h3 { font-size: 20px; font-weight: 700; color: var(--apple-ink); margin: 0 0 10px; }
.bento-card p { font-size: 14px; line-height: 1.65; color: var(--apple-ink-secondary); margin: 0 0 18px; }
.progress-widget { background: var(--apple-surface-secondary); border-radius: 16px; padding: 18px 20px; }
.progress-meta { display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 10px; color: var(--apple-ink-secondary); }
.progress-meta strong { color: var(--apple-ink); }
.progress-track { height: 8px; border-radius: 99px; background: var(--apple-surface-tertiary); overflow: hidden; margin-bottom: 14px; }
.progress-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #00a896, #30d158); transition: width 0.4s ease; }
.bento-links { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13.5px; font-weight: 600; }
.bento-links a { color: #00897b !important; text-decoration: none !important; }
.dark .bento-links a { color: #30d158 !important; }
.migration-list { list-style: none; padding: 0; margin: 10px 0 0; display: flex; flex-direction: column; gap: 11px; }
.migration-list li { display: flex; flex-direction: column; gap: 2px; padding-bottom: 9px; border-bottom: 1px solid rgba(255, 255, 255, 0.1); }
.migration-list li:last-child { border-bottom: none; padding-bottom: 0; }
.migration-list span { font-size: 12px; color: #a1a1a6; }
.migration-list strong { font-size: 13.5px; color: #f5f5f7; font-weight: 600; }
.flagship-spotlight { padding: 12px 0 46px; }
.spotlight-card { display: block; padding: 34px 36px; border-radius: 26px; background: var(--apple-surface); border: 1.5px solid rgba(0, 168, 150, 0.35); box-shadow: var(--apple-shadow-md); text-decoration: none !important; transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease; }
.spotlight-card:hover { transform: translateY(-4px); border-color: #00a896; box-shadow: var(--apple-shadow-lg); }
.project-badge { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.06em; color: #00897b; background: rgba(0, 168, 150, 0.12); padding: 4px 12px; border-radius: 99px; margin-bottom: 12px; }
.dark .project-badge { color: #30d158; background: rgba(48, 209, 88, 0.15); }
.spotlight-card h2 { font-size: clamp(1.6rem, 2.8vw, 2.2rem); font-weight: 700; color: var(--apple-ink); margin: 0 0 6px; border: none; padding: 0; }
.spotlight-sub { font-size: 14.5px; font-weight: 600; color: #00897b; margin: 0 0 12px; }
.dark .spotlight-sub { color: #30d158; }
.spotlight-desc { font-size: 14.5px; line-height: 1.7; color: var(--apple-ink-secondary); margin: 0 0 18px; max-width: 900px; }
.metric-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
.metric-pill { font-size: 12px; font-weight: 600; color: var(--apple-ink); background: var(--apple-surface-secondary); border: 1px solid var(--apple-border); padding: 4px 12px; border-radius: 99px; }
.project-enter { font-size: 14.5px; font-weight: 600; color: #00897b; }
.dark .project-enter { color: #30d158; }
.section-header { margin-bottom: 24px; }
.section-eyebrow { display: block; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #00897b; margin-bottom: 8px; }
.dark .section-eyebrow { color: #30d158; }
.section-header h2 { font-size: clamp(1.5rem, 2.8vw, 2.05rem); font-weight: 700; color: var(--apple-ink); margin: 0 0 8px; border: none; padding: 0; }
.section-header p { font-size: 15px; color: var(--apple-ink-secondary); margin: 0; }
.section-header p a { color: #00897b; text-decoration: none; font-weight: 600; }
.module-block { margin-bottom: 30px; }
.module-head { margin-bottom: 14px; }
.module-head h3 { font-size: 17.5px; font-weight: 700; color: var(--apple-ink); margin: 0 0 4px; }
.module-head p { font-size: 13.5px; color: var(--apple-ink-secondary); margin: 0; }
.chapter-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
.chapter-card { background: var(--apple-surface); border: 1px solid var(--apple-border); border-radius: 18px; padding: 18px 22px; text-decoration: none !important; box-shadow: var(--apple-shadow-sm); transition: transform 0.2s ease, border-color 0.2s ease; }
.chapter-card:hover { transform: translateY(-2px); border-color: #00a896; }
.chapter-num { display: inline-block; font-family: var(--vp-font-family-mono); font-size: 11px; font-weight: 700; color: #00897b; background: rgba(0, 168, 150, 0.12); padding: 2px 9px; border-radius: 99px; margin-bottom: 8px; }
.dark .chapter-num { color: #30d158; background: rgba(48, 209, 88, 0.15); }
.chapter-card h4 { font-size: 15px; font-weight: 600; color: var(--apple-ink); margin: 0 0 6px; }
.chapter-card p { font-size: 13px; line-height: 1.56; color: var(--apple-ink-secondary); margin: 0; }
.resource-banner-inner { display: flex; align-items: center; justify-content: space-between; gap: 24px; flex-wrap: wrap; padding: 28px 32px; border-radius: 24px; background: var(--apple-surface-secondary); border: 1px solid var(--apple-border); }
.resource-banner-inner h3 { font-size: 19px; font-weight: 700; color: var(--apple-ink); margin: 0 0 6px; }
.resource-banner-inner p { font-size: 14px; color: var(--apple-ink-secondary); margin: 0; }
@media (max-width: 1020px) { .pipeline-strip { grid-template-columns: repeat(2, 1fr); } }
@media (max-width: 820px) { .bento-grid, .chapter-grid { grid-template-columns: 1fr; } }
@media (max-width: 560px) { .pipeline-strip { grid-template-columns: 1fr; } .spotlight-card { padding: 24px; } }
</style>
