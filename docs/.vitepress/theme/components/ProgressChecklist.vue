<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const props = withDefaults(defineProps<{
  track?: 'edge-ai' | 'embodied'
}>(), {
  track: 'edge-ai'
})

interface MilestoneItem {
  id: string
  week: string
  phase: string
  title: string
  deliverable: string
  link?: string
}

const STORAGE_KEY = computed(() =>
  props.track === 'embodied' ? 'embodied_track_progress_v1' : 'edge_ai_track_progress_v1'
)

const heading = computed(() =>
  props.track === 'embodied'
    ? '15 周机器人与具身智能通关打卡清单'
    : '24 周端侧 AI 部署通关打卡清单'
)

const edgeAiMilestones: MilestoneItem[] = [
  { id: 'e01', week: 'Week 01', phase: '模块一 · 底座', title: 'CH01：VMware Ubuntu 24.04.5 LTS 环境与工具链验收', deliverable: '配齐 GCC 13 / CMake / Conda 3.10 / ORT SDK，拍 clean-base 快照', link: '/edge-ai/tutorials/01-env-and-toolchain.html' },
  { id: 'e02', week: 'Week 02', phase: '模块一 · 底座', title: 'CH02：端侧异构硬件与 Roofline 带宽账本', deliverable: '算清卷积与 Qwen4 Prefill/Decode 算术强度拐点', link: '/edge-ai/tutorials/02-hardware-and-roofline.html' },
  { id: 'e03', week: 'Week 03', phase: '模块一 · 底座', title: 'CH03：面向 AI 推理的现代 C++17 核心内功', deliverable: '掌握 RAII、64B 对齐防伪共享与大核绑核', link: '/edge-ai/tutorials/03-modern-cpp-for-ai.html' },
  { id: 'e04', week: 'Week 04', phase: '模块二 · 视觉链路', title: 'CH04：张量内存布局与 C++ Tensor 实现', deliverable: '实现 Stride 视图与 NCHW/NHWC/NC4HW4 互转基准', link: '/edge-ai/tutorials/04-tensor-and-memory-layout.html' },
  { id: 'e05', week: 'Week 05', phase: '模块二 · 视觉链路', title: 'CH05：CNN 经典算子逐层拆解', deliverable: '手写标准/Depthwise 卷积与数值稳定 Softmax', link: '/edge-ai/tutorials/05-cnn-operators-math.html' },
  { id: 'e06', week: 'Week 06', phase: '模块二 · 视觉链路', title: 'CH06：YOLOv8、Letterbox、DFL 与 NMS 全链路', deliverable: '实现保比例逆映射与 Class-Aware NMS', link: '/edge-ai/tutorials/06-vision-yolo-pipeline.html' },
  { id: 'e07', week: 'Week 07', phase: '模块三 · Qwen4 架构', title: 'CH07：Transformer 与端侧大模型算子全景', deliverable: '手推 RMSNorm / RoPE / GQA 与 KV Cache 显存账本', link: '/edge-ai/tutorials/07-transformer-and-slm-math.html' },
  { id: 'e08', week: 'Week 08', phase: '模块三 · Qwen4 架构', title: 'CH08：混合线性注意力（Gated DeltaNet 与 QSA）', deliverable: '跑通固定循环状态 vs 块级稀疏 KV 双轨模拟', link: '/edge-ai/tutorials/08-hybrid-linear-attention-deltanet.html' },
  { id: 'e09', week: 'Week 09', phase: '模块三 · Qwen4 架构', title: 'CH09：稀疏 MoE、20.5B PLE 查表、多模态与 MTP', deliverable: '分清 Qwen4-35B-A3B 总参/激活参/懒加载边界', link: '/edge-ai/tutorials/09-moe-engram-multimodal-mtp.html' },
  { id: 'e10', week: 'Week 10', phase: '模块四 · 图与量化', title: 'CH10：ONNX 图机制、Conv+BN 融合与手术改图', deliverable: '在 Netron 验收融合与尾部截断前后拓扑变化', link: '/edge-ai/tutorials/10-onnx-and-graph-surgery.html' },
  { id: 'e11', week: 'Week 11', phase: '模块四 · 图与量化', title: 'CH11：定点量化原理、移位重缩放与 KL 校准', deliverable: '手写 Per-Channel 对称量化与 KL 阈值校准脚本', link: '/edge-ai/tutorials/11-quantization-principles.html' },
  { id: 'e12', week: 'Week 12', phase: '模块四 · 图与量化', title: 'CH12：量化掉点诊断、混合精度与 INT4 分组', deliverable: '掌握逐层余弦/SQNR 定位敏感层与混合精度急救', link: '/edge-ai/tutorials/12-quantization-rescue-and-int4.html' },
  { id: 'e13', week: 'Week 13', phase: '模块四 · 图与量化', title: 'CH13：GGUF、imatrix、AWQ 与 KV Cache 量化', deliverable: '理解 Q4_K 超块结构与 MoE 敏感层保护策略', link: '/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache.html' },
  { id: 'e14', week: 'Week 14', phase: '模块五 · 底层内核', title: 'CH14：Im2Col 与四代 Cache 分块 GEMM 优化', deliverable: '实测分块 GEMM 较朴素循环显著提速', link: '/edge-ai/tutorials/14-im2col-and-gemm-opt.html' },
  { id: 'e15', week: 'Week 15', phase: '模块五 · 底层内核', title: 'CH15：ARM NEON 与 x86 AVX2 双平台 SIMD', deliverable: '手写 FMA 点积并上 Godbolt 核验汇编指令', link: '/edge-ai/tutorials/15-simd-neon-and-avx2.html' },
  { id: 'e16', week: 'Week 16', phase: '模块五 · 底层内核', title: 'CH16：DAG 拓扑调度与 Arena 静态内存复用', deliverable: '完成活跃区间染色内存规划，零运行期 malloc', link: '/edge-ai/tutorials/16-engine-internals-memory-plan.html' },
  { id: 'e17', week: 'Week 17', phase: '模块五 · 底层内核', title: 'CH17：CUDA GPU 异构编程入门', deliverable: '掌握 Shared Memory 分块与异步流概念（云端/宿主机）', link: '/edge-ai/tutorials/17-cuda-fundamentals.html' },
  { id: 'e18', week: 'Week 18', phase: '模块六 · 引擎交付', title: 'CH18-19：ORT/NCNN/TRT 与 RK3588 RKNN 零拷贝', deliverable: '理解多后端抽象与 DMA-BUF 零拷贝排障', link: '/edge-ai/tutorials/18-ort-ncnn-tensorrt.html' },
  { id: 'e19', week: 'Week 19', phase: '模块六 · 引擎交付', title: 'CH20-21：llama.cpp 原生 API、Qwen4 懒加载与横评', deliverable: '掌握 --lazy-mode auto、draft-mtp 与跨端引擎选型', link: '/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload.html' },
  { id: 'e20', week: 'Week 20', phase: '模块六 · 引擎交付', title: 'CH22-24：Prefix Cache/Thinking/GBNF、规约与 CMake', deliverable: '打通流式状态机、ASan 与交叉编译构建', link: '/edge-ai/tutorials/22-llm-runtime-opt-and-tooling.html' },
  { id: 'e21', week: 'Week 21', phase: '旗舰项目', title: 'EdgeLLM-Runtime Pro Step 1-2：Qwen4 精算与手写 Q4 微内核', deliverable: '跑通 mem_estimator.py 与 AVX2/NEON Q4 精度/加速比基准', link: '/edge-ai/project/step2-simd-int4-microkernel.html' },
  { id: 'e22', week: 'Week 22', phase: '旗舰项目', title: 'EdgeLLM-Runtime Pro Step 3：libllama RAII 与双轨状态缓存', deliverable: '完成大核绑核、Qwen4 懒加载配置与 DeltaNet/QSA 快照', link: '/edge-ai/project/step3-libllama-engine-and-state.html' },
  { id: 'e23', week: 'Week 23', phase: '旗舰项目', title: 'EdgeLLM-Runtime Pro Step 4-5：GBNF + 0x68 网关与 5 模式 CLI', deliverable: '联调 mock_scada_station.py 并输出 kernel/bench 成绩单', link: '/edge-ai/project/step5-cli-bench-cmake-and-resume.html' },
  { id: 'e24', week: 'Week 24', phase: '求职收官', title: '打磨 GitHub 仓库、STAR 简历与 Q1–Q20 面试模拟', deliverable: '主投 AI PC / 座舱 LLM / 芯片 SDK / 工业边缘计算岗', link: '/edge-ai/roadmap/interview-guide.html' }
]

const embodiedMilestones: MilestoneItem[] = [
  { id: 'r01', week: 'Week 01', phase: '模块一 · 中间件与总线', title: 'CH01：ROS 2 Jazzy 与 DDS 分布式实时通信', deliverable: '配齐 Jazzy，跑通进程内零拷贝与 QoS Deadline 监听', link: '/embodied/tutorials/01-ros2-jazzy-dds-zerocopy.html' },
  { id: 'r02', week: 'Week 02', phase: '模块一 · 中间件与总线', title: 'CH02：SocketCAN / EtherCAT 与 500 Hz 实时环', deliverable: '在 vcan0 跑通 MIT 8B 帧与绝对定时抖动测量', link: '/embodied/tutorials/02-socketcan-ethercat-rt-loop.html' },
  { id: 'r03', week: 'Week 03', phase: '模块一 · 中间件与总线', title: 'CH03：ros2_control 硬件抽象层与插件开发', deliverable: '写出自定义 SystemInterface 与 URDF ros2_control 插件配置', link: '/embodied/tutorials/03-ros2-control-and-hardware-abstraction.html' },
  { id: 'r04', week: 'Week 04', phase: '模块二 · 运动学与动力学', title: 'CH04：SO(3)/SE(3)、TF2 与 DLS 抗奇异逆运动学', deliverable: '通过 6-DOF FK/Jacobian/DLS-IK C++17 自检实验', link: '/embodied/tutorials/04-se3-kinematics-tf2-and-ik.html' },
  { id: 'r05', week: 'Week 05', phase: '模块二 · 运动学与动力学', title: 'CH05：刚体动力学与 Pinocchio C++17 求解', deliverable: '用 Pinocchio 跑出 RNEA 重力补偿与 CRBA 耗时基准', link: '/embodied/tutorials/05-rigid-body-dynamics-and-pinocchio.html' },
  { id: 'r06', week: 'Week 06', phase: '模块二 · 运动学与动力学', title: 'CH06：阻抗控制、轨迹规划、MPC 与 WBC', deliverable: '跑通五次多项式跟踪与笛卡尔阻抗柔顺退让仿真', link: '/embodied/tutorials/06-impedance-mpc-and-wbc.html' },
  { id: 'r07', week: 'Week 07', phase: '模块三 · 感知与导航', title: 'CH07：多传感器时间同步、手眼标定与 EKF/ESKF', deliverable: '完成 ApproximateTime、AX=XB 理解与野值剔除 EKF', link: '/embodied/tutorials/07-sensor-sync-and-state-estimation.html' },
  { id: 'r08', week: 'Week 08', phase: '模块三 · 感知与导航', title: 'CH08：激光与视觉 SLAM 工程全栈', deliverable: '理解 FAST-LIO2 与 slam_toolbox，跑通 2D ICP 实验', link: '/embodied/tutorials/08-lidar-visual-slam-engineering.html' },
  { id: 'r09', week: 'Week 09', phase: '模块三 · 感知与导航', title: 'CH09：Nav2 自主导航、Costmap 与 BehaviorTree.CPP', deliverable: '掌握 MPPI/Smac 调参与自定义行为树恢复节点', link: '/embodied/tutorials/09-nav2-path-planning-and-bt.html' },
  { id: 'r10', week: 'Week 10', phase: '模块四 · 仿真与学习', title: 'CH10：MuJoCo 纯 CPU 高速物理仿真', deliverable: '在 VMware 纯 CPU 跑通 500 Hz 机械臂 PD+重力补偿', link: '/embodied/tutorials/10-mujoco-cpu-physics-simulation.html' },
  { id: 'r11', week: 'Week 11', phase: '模块四 · 仿真与学习', title: 'CH11：强化学习运控部署（PPO）与 Sim-to-Real', deliverable: '跑通 50 Hz RL Policy + 500 Hz PD 双频闭环实验', link: '/embodied/tutorials/11-rl-locomotion-and-sim2real.html' },
  { id: 'r12', week: 'Week 12', phase: '模块四 · 仿真与学习', title: 'CH12：模仿学习（LeRobot / ACT / Flow Matching）', deliverable: '完成 DDIM/Euler 步数裁剪加速与 ONNX 导出实验', link: '/embodied/tutorials/12-imitation-learning-act-diffusion.html' },
  { id: 'r13', week: 'Week 13', phase: '模块五 · VLA 与安全', title: 'CH13-15：VLA 双系统、端侧优化与安全 FSM', deliverable: '掌握 Action Chunk、混合精度保护与主动阻尼状态机', link: '/embodied/tutorials/13-vla-dual-system-architecture.html' },
  { id: 'r14', week: 'Week 14', phase: '旗舰项目', title: 'EmbodiedCtrl-VLA Pro 全流程闭环与黑匣子验收', deliverable: '跑通 MuJoCo 6-DOF + vcan0 + DLS-IK + 4 场景故障注入', link: '/embodied/project/' },
  { id: 'r15', week: 'Week 15', phase: '求职收官', title: '打磨 GitHub 仓库、STAR 简历与 R1–R15 面试模拟', deliverable: '投递 ROS 2 中间件、实时运控与具身 VLA 部署岗', link: '/embodied/roadmap/interview-guide.html' }
]

const milestones = computed(() =>
  props.track === 'embodied' ? embodiedMilestones : edgeAiMilestones
)

const completed = ref<string[]>([])

function loadProgress() {
  try {
    const saved = localStorage.getItem(STORAGE_KEY.value)
    if (saved) {
      const arr = JSON.parse(saved)
      completed.value = Array.isArray(arr) ? arr : []
    } else {
      completed.value = []
    }
  } catch {
    completed.value = []
  }
}

onMounted(loadProgress)

function toggle(id: string) {
  const idx = completed.value.indexOf(id)
  if (idx >= 0) completed.value.splice(idx, 1)
  else completed.value.push(id)
  try {
    localStorage.setItem(STORAGE_KEY.value, JSON.stringify(completed.value))
  } catch {}
}

function resetProgress() {
  completed.value = []
  try {
    localStorage.removeItem(STORAGE_KEY.value)
  } catch {}
}

const percent = computed(() =>
  Math.round((completed.value.length / milestones.value.length) * 100)
)
</script>

<template>
  <div class="checklist-card" :class="{ 'is-embodied': track === 'embodied' }">
    <div class="checklist-header">
      <div>
        <span class="checklist-badge">INTERACTIVE TRACKER · 分站独立本地保存</span>
        <h4>{{ heading }}</h4>
      </div>
      <div class="checklist-stats">
        <strong>{{ completed.length }} / {{ milestones.length }} ({{ percent }}%)</strong>
        <button v-if="completed.length > 0" class="reset-btn" @click="resetProgress">
          重置
        </button>
      </div>
    </div>

    <div class="bar-bg">
      <div class="bar-fill" :style="{ width: percent + '%' }"></div>
    </div>

    <div class="milestone-list">
      <div
        v-for="item in milestones"
        :key="item.id"
        class="milestone-row"
        :class="{ 'is-done': completed.includes(item.id) }"
        @click="toggle(item.id)"
      >
        <div class="checkbox-circle">
          <span v-if="completed.includes(item.id)">✓</span>
        </div>
        <div class="milestone-body">
          <div class="milestone-meta">
            <span class="week-pill">{{ item.week }}</span>
            <span class="phase-text">{{ item.phase }}</span>
          </div>
          <div class="milestone-title">{{ item.title }}</div>
          <div class="milestone-deliv">验收产出：{{ item.deliverable }}</div>
        </div>
        <a
          v-if="item.link"
          :href="withBase(item.link)"
          class="milestone-go"
          @click.stop
        >
          进入 →
        </a>
      </div>
    </div>
  </div>
</template>

<style scoped>
.checklist-card { background: var(--apple-surface); border: 1px solid var(--apple-border); border-radius: 22px; padding: 24px; margin: 24px 0; box-shadow: var(--apple-shadow-sm); }
.checklist-header { display: flex; justify-content: space-between; align-items: flex-end; flex-wrap: wrap; gap: 12px; margin-bottom: 14px; }
.checklist-badge { font-size: 11px; font-weight: 700; letter-spacing: 0.06em; color: var(--apple-blue); }
.is-embodied .checklist-badge { color: #00897b; }
.dark .is-embodied .checklist-badge { color: #30d158; }
.checklist-header h4 { margin: 4px 0 0; font-size: 19px; font-weight: 700; color: var(--apple-ink); }
.checklist-stats { display: flex; align-items: center; gap: 12px; font-size: 14px; }
.reset-btn { font-size: 12px; padding: 3px 10px; border-radius: 99px; border: 1px solid var(--apple-border-strong); background: var(--apple-surface-secondary); color: var(--apple-ink-secondary); cursor: pointer; }
.bar-bg { height: 8px; border-radius: 99px; background: var(--apple-surface-secondary); overflow: hidden; margin-bottom: 20px; }
.bar-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #0071e3, #5e5ce6); transition: width 0.35s ease; }
.is-embodied .bar-fill { background: linear-gradient(90deg, #00a896, #30d158); }
.milestone-list { display: flex; flex-direction: column; gap: 10px; }
.milestone-row { display: flex; align-items: center; gap: 14px; padding: 14px 16px; border-radius: 14px; background: var(--apple-surface-secondary); border: 1px solid transparent; cursor: pointer; transition: all 0.18s ease; }
.milestone-row:hover { border-color: var(--apple-blue); }
.is-embodied .milestone-row:hover { border-color: #00a896; }
.milestone-row.is-done { opacity: 0.72; }
.milestone-row.is-done .milestone-title { text-decoration: line-through; }
.checkbox-circle { width: 24px; height: 24px; border-radius: 50%; border: 2px solid var(--apple-border-strong); display: flex; align-items: center; justify-content: center; font-size: 13px; font-weight: 700; flex-shrink: 0; color: #fff; background: var(--apple-surface); }
.milestone-row.is-done .checkbox-circle { background: var(--apple-blue); border-color: var(--apple-blue); }
.is-embodied .milestone-row.is-done .checkbox-circle { background: #00897b; border-color: #00897b; }
.milestone-body { flex: 1; min-width: 0; }
.milestone-meta { display: flex; align-items: center; gap: 8px; margin-bottom: 3px; }
.week-pill { font-family: var(--vp-font-family-mono); font-size: 11.5px; font-weight: 700; color: var(--apple-blue); }
.is-embodied .week-pill { color: #00897b; }
.dark .is-embodied .week-pill { color: #30d158; }
.phase-text { font-size: 12px; color: var(--apple-ink-tertiary); }
.milestone-title { font-size: 14.5px; font-weight: 600; color: var(--apple-ink); }
.milestone-deliv { font-size: 12.5px; color: var(--apple-ink-secondary); margin-top: 2px; }
.milestone-go { font-size: 13px; font-weight: 600; color: var(--apple-blue) !important; text-decoration: none !important; flex-shrink: 0; padding: 6px 10px; border-radius: 8px; background: var(--apple-surface); }
.is-embodied .milestone-go { color: #00897b !important; }
.dark .is-embodied .milestone-go { color: #30d158 !important; }
.milestone-go:hover { background: var(--apple-blue-soft); }
</style>
