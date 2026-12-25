<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const STORAGE_KEY = 'edge_ai_studio_progress_v4'
const totalMilestones = 30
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
  {
    step: 'MODULE 01–02',
    title: '底座与视觉链路',
    tech: 'Roofline · C++17 · YOLO',
    link: '/tutorials/01-env-and-toolchain.html'
  },
  {
    step: 'MODULE 03',
    title: '2026 现代小模型架构',
    tech: 'DeltaNet · QSA · MoE · PLE',
    link: '/tutorials/08-hybrid-linear-attention-deltanet.html'
  },
  {
    step: 'MODULE 04',
    title: '全栈量化深水区',
    tech: 'INT8/KL · GGUF · imatrix · AWQ',
    link: '/tutorials/13-llm-quant-gguf-awq-kvcache.html'
  },
  {
    step: 'MODULE 05',
    title: '算子与推理内核',
    tech: 'GEMM · NEON/AVX2 · Arena',
    link: '/tutorials/14-im2col-and-gemm-opt.html'
  },
  {
    step: 'MODULE 06',
    title: '层级 B 引擎与交付',
    tech: 'llama.cpp · RKNN · 流水线',
    link: '/tutorials/20-llamacpp-cpp-api-and-offload.html'
  },
  {
    step: 'MODULE 07',
    title: '机器人与具身智能',
    tech: 'ROS2 · CAN · MuJoCo · VLA',
    link: '/tutorials/25-ros2-dds-realtime-comms.html'
  }
]

const modules = [
  {
    name: '模块一 · 工程底座与硬件体系（双主线共用）',
    subtitle: '配齐 VMware Ubuntu / WSL2 交叉编译环境，建立 Dense 与 MoE 统一带宽瓶颈直觉，夯实 C++17 推理内功',
    items: [
      { num: '01', title: '开发环境搭建与端侧工具链全景', desc: 'VMware Ubuntu / WSL2 / Conda / PyTorch / ONNX / CMake / llama.cpp 零坑配齐，直通板端 SSH。', link: '/tutorials/01-env-and-toolchain.html' },
      { num: '02', title: '端侧异构硬件架构与 Roofline 模型', desc: 'CPU/GPU/NPU 分工与 DRAM 带宽墙，手算卷积与大模型 Prefill/Decode 性能天花板。', link: '/tutorials/02-hardware-and-roofline.html' },
      { num: '03', title: '面向 AI 推理的现代 C++17 核心内功', desc: 'RAII 句柄管理、零拷贝 Move、64B 对齐防伪共享、多线程同步与大核绑定。', link: '/tutorials/03-modern-cpp-for-ai.html' }
    ]
  },
  {
    name: '模块二 · 视觉算子与检测链路（CV/NPU 主线支撑）',
    subtitle: '完整支撑 EdgeVision-GW 与 MiniInfer 的 CNN/YOLOv8 数学与图像工程细节',
    items: [
      { num: '04', title: '张量内存布局与 C++ Tensor 底层实现', desc: 'Stride 寻址、NCHW/NHWC/NC4HW4 缓存局部性实测与零拷贝视图类实现。', link: '/tutorials/04-tensor-and-memory-layout.html' },
      { num: '05', title: 'CNN 经典算子逐层拆解（Conv / BN / Pool）', desc: '标准与 Depthwise 卷积公式、残差 Add、推理态 BN 与数值稳定 Softmax。', link: '/tutorials/05-cnn-operators-math.html' },
      { num: '06', title: '目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS', desc: 'NV12/RGB 色彩格式、保比例 Letterbox 逆映射、16-bin DFL 解码与 Class-Aware NMS。', link: '/tutorials/06-vision-yolo-pipeline.html' }
    ]
  },
  {
    name: '模块三 · 现代小模型架构演进（2026 LLM/VLM/MoE 核心）',
    subtitle: '直击 Qwen3.5、Qwen4-35B-A3B、Mistral-5-Nano 新架构，告别过时的纯 Dense Transformer 认知',
    items: [
      { num: '07', title: 'Transformer 与端侧大模型算子全景', desc: 'RMSNorm、RoPE 旋转编码、GQA 注意力、SwiGLU 与经典 KV Cache 显存账本。', link: '/tutorials/07-transformer-and-slm-math.html' },
      { num: '08', title: '混合线性注意力：Gated DeltaNet 与 QSA', desc: '拆解 Qwen3.5 与 Qwen4 3:1 混合层、固定大小循环状态 vs 稀疏 KV Cache 及 C++ 模拟。', link: '/tutorials/08-hybrid-linear-attention-deltanet.html' },
      { num: '09', title: '稀疏 MoE、PLE/Engram 查表、多模态与 MTP', desc: '总参定容量 vs 激活参定速度、20B n-gram 表 Host mmap 卸载、原生多模态与投机解码。', link: '/tutorials/09-moe-engram-multimodal-mtp.html' }
    ]
  },
  {
    name: '模块四 · 计算图与全栈量化深水区（双主线核心壁垒）',
    subtitle: '打通从视觉 W8A8 定点移位到端侧大模型 GGUF K-Quants / imatrix / AWQ / KV 量化',
    items: [
      { num: '10', title: 'ONNX 图机制、导出排坑与手工手术', desc: 'Protobuf 结构、Conv+BN 离线融合数学推导与 YOLOv8 尾部无损截断。', link: '/tutorials/10-onnx-and-graph-surgery.html' },
      { num: '11', title: '模型量化原理：定点算术与校准算法', desc: '对称/非对称量化、NPU 定点移位重缩放、Per-Channel 与手写 KL 散度校准。', link: '/tutorials/11-quantization-principles.html' },
      { num: '12', title: '量化掉点诊断、混合精度与 INT4 分组量化', desc: '掉点五步急救 SOP、逐层余弦/SQNR 定位源头雪崩层与 QAT 微调流程。', link: '/tutorials/12-quantization-rescue-and-int4.html' },
      { num: '13', title: '大模型极低比特量化：GGUF、imatrix、AWQ 与 KV', desc: '剖析 GGUF 二进制头、Q4_K 超块结构、MoE 敏感层 imatrix 保护与 KV Cache 量化。', link: '/tutorials/13-llm-quant-gguf-awq-kvcache.html' }
    ]
  },
  {
    name: '模块五 · 底层算子与推理引擎内核（MiniInfer 支撑）',
    subtitle: '所有推理引擎共用的硬核内功：矩阵乘分块、双平台 SIMD、DAG 调度与静态内存池',
    items: [
      { num: '14', title: '矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM', desc: '从朴素 IJK 到 IKJ、L1/L2 Cache Tiling、PackB 与寄存器微核演进。', link: '/tutorials/14-im2col-and-gemm-opt.html' },
      { num: '15', title: 'SIMD 向量化：ARM NEON 与 x86 AVX2 双平台', desc: '双平台条件编译实战：6 倍图像归一化、FMA 点积与 ARMv8.2 INT8 DotProd。', link: '/tutorials/15-simd-neon-and-avx2.html' },
      { num: '16', title: '推理引擎内核：DAG 调度与静态内存规划', desc: '算子注册工厂、Kahn 拓扑排序与生灭区间染色 Arena 内存池（省 70%+）。', link: '/tutorials/16-engine-internals-memory-plan.html' },
      { num: '17', title: 'CUDA GPU 异构编程入门（车载 Orin 必备）', desc: 'Grid/Block/Warp、全局内存合并访问、Shared Memory 分块 GEMM 与异步流。', link: '/tutorials/17-cuda-fundamentals.html' }
    ]
  },
  {
    name: '模块六 · 工业视觉引擎、层级 B LLM 部署与交付',
    subtitle: '双轨并行：左手 RKNN/ORT/NCNN 工业网关，右手 llama.cpp/ExecuTorch/MNN-LLM/RKLLM 工程化',
    items: [
      { num: '18', title: '视觉推理引擎：ORT、NCNN 与 TensorRT', desc: '共享权重 vs 线程独占 Context 铁律、IInferBackend 接口与 RAII 封装。', link: '/tutorials/18-ort-ncnn-tensorrt.html' },
      { num: '19', title: '国产 NPU 架构与 RK3588 RKNN 零拷贝', desc: '两段式编译范式、DMA-BUF 零拷贝 C++ API、RGA 硬件预处理与 CPU 回退排查。', link: '/tutorials/19-npu-rknn-zero-copy.html' },
      { num: '20', title: 'llama.cpp 原生 C/C++ API 与 MoE 卸载调优', desc: 'libllama 完整生命周期、大核绑核、冷专家/PLE Host RAM 卸载与 llama-bench。', link: '/tutorials/20-llamacpp-cpp-api-and-offload.html' },
      { num: '21', title: '跨端 LLM 引擎：ExecuTorch、MNN-LLM、LiteRT-LM 与 RKLLM', desc: '2026 六大端侧 LLM 运行时横评、混合架构兼容性清单与芯片选型决策树。', link: '/tutorials/21-cross-platform-llm-engines.html' },
      { num: '22', title: '端侧 LLM 工程优化：Prefix Cache、Thinking、MTP 与 GBNF', desc: '混合状态快照陷阱、动态思考强度流式分离、MTP 投机解码与 100% 合法 JSON 工具调用。', link: '/tutorials/22-llm-runtime-opt-and-tooling.html' },
      { num: '23', title: '高吞吐并发流水线、工业规约与 Profiling', desc: '预分配对象池、三级保序流水线、0x68/CRC16 TCP 规约栈、perf 与 Perfetto。', link: '/tutorials/23-pipeline-protocol-profiling.html' },
      { num: '24', title: '现代 CMake、交叉编译、ASan 与工业交付', desc: '多后端 Target 级 CMake、aarch64 工具链、RPATH 自包含、ASan 与热稳态守护。', link: '/tutorials/24-cmake-cross-compile-delivery.html' }
    ]
  },
  {
    name: '模块七 · 机器人与具身智能工程（VMware Ubuntu 24.04.5 + ROS 2 Jazzy）',
    subtitle: '零 GPU 依赖跑通 DDS 零拷贝、SocketCAN 实时闭环、运动学同步、MuJoCo 物理仿真与双系统 VLA 部署',
    items: [
      { num: '25', title: 'ROS 2 Jazzy 与 DDS 实时通信内核', desc: 'DDS QoS 组合、EventsExecutor、进程内零拷贝、iceoryx 与通信规约对照映射。', link: '/tutorials/25-ros2-dds-realtime-comms.html' },
      { num: '26', title: 'SocketCAN、EtherCAT 与 500 Hz 实时控制环', desc: 'Linux vcan0 虚拟总线、MIT 8B 力控位域帧、PREEMPT_RT、mlockall 与绝对定时抖动分析。', link: '/tutorials/26-socketcan-ethercat-realtime-loop.html' },
      { num: '27', title: '机器人运动学、TF2 与多传感器时间同步', desc: 'SO(3)/SE(3) 四元数、正逆运动学 DLS 抗奇异求解、TF2 广播与 IMU/相机硬件同步。', link: '/tutorials/27-kinematics-tf-sensor-sync.html' },
      { num: '28', title: 'SLAM/Nav2 工程地图与 MuJoCo 纯 CPU 仿真', desc: '移动机器人 SLAM/Nav2 全链路地图 + MuJoCo C/C++ 无头 500 Hz 刚体动力学仿真闭环。', link: '/tutorials/28-slam-nav2-and-mujoco-sim.html' },
      { num: '29', title: '具身 VLA 双系统解耦与 Action Chunking', desc: 'OpenVLA / π0 / ACT 异步双系统、Action Chunking、Temporal Ensembling 与无锁双缓冲。', link: '/tutorials/29-embodied-vla-dual-system.html' },
      { num: '30', title: '机器人安全状态机、故障注入与实机交付', desc: 'Watchdog 超时主动阻尼 FSM、软硬限位钳位、断链故障注入、Bag 回放与 Sim-to-Real 清单。', link: '/tutorials/30-robot-safety-fsm-and-delivery.html' }
    ]
  }
]

const flagshipProjects = [
  {
    badge: 'PROJECT 01 · 稳健跳板（视觉 / NPU）',
    title: 'EdgeVision-GW：边缘视觉推理与通信网关',
    subtitle: 'PC (ORT) 零成本跑通 · 一键切换 RK3588 三核 NPU 零拷贝',
    metrics: ['YOLOv8 截断 + INT8 混合精度', 'AVX2 / NEON 双平台 SIMD', '三级保序流水线 + 0x68 规约栈'],
    desc: '专门融合 C/C++ 与工业通信协议背景的稳妥上岸项目：覆盖图手术、SQNR 掉点诊断、双平台 SIMD、可插拔多后端与断网续传紧凑二进制告警主站联调。',
    link: '/projects/edgevision-gw/'
  },
  {
    badge: 'PROJECT 02 · 硬核内功（手写内核）',
    title: 'MiniInfer：从零手写 C++17 推理框架',
    subtitle: '零第三方 AI 依赖 · 真实跑通 PyTorch ResNet-18（误差 < 1e-5）',
    metrics: ['四代 SGEMM + INT8 定点核', 'Kahn 拓扑 + Arena 内存复用', 'Transformer KV-Cache 单测'],
    desc: '打破本科生学历偏见的终极护城河：纯 C++17 手写 64B 对齐 Tensor、mmap 权重加载、Cache 分块 + SIMD 矩阵乘、静态内存规划器与基础 LLM 解码块。',
    link: '/projects/mini-infer/'
  },
  {
    badge: 'PROJECT 03 · 层级 B 前沿核心（2026 LLM/MoE）',
    title: 'EdgeLLM-Runtime：端侧大模型 C++ 引擎',
    subtitle: 'libllama 原生 C API · 面向 Qwen3.5、Qwen4-35B-A3B 与 Mistral-5-Nano',
    metrics: ['Hybrid/MoE 内存精算器', '混合状态 Prefix Cache 快照', 'Thinking 分离 + GBNF 工具调用'],
    desc: '零 Python 套壳！亲手封装 C++17 端侧大模型运行时：含 Gated DeltaNet + MoE + PLE 内存/TPS 精算脚本、状态快照缓存、流式思考链分离、强类型设备控制 Tool Calling 与 TTFT/TPS 自动化压测。',
    link: '/projects/edgellm-runtime/'
  },
  {
    badge: 'PROJECT 04 · 高壁垒延伸（机器人 / 具身 VLA）',
    title: 'EmbodiedCtrl-VLA：双系统具身控制与 VLA 部署',
    subtitle: 'ROS 2 Jazzy · SocketCAN vcan0 · 纯 CPU MuJoCo 500 Hz 物理闭环',
    metrics: ['轻量 VLA ONNX/INT8 导出', 'MIT 8B CAN 力控协议', '双缓冲平滑 + 主动阻尼 FSM'],
    desc: '完美对接电力通信与 C++ 底座的具身智能压轴项目：从轻量 VLA 动作块策略量化、MIT 8B 位域编解码、MuJoCo 刚体仿真被控体，到 Temporal Ensembling 与超时主动阻尼安全状态机闭环。',
    link: '/projects/embodied-vla/'
  }
]
</script>

<template>
  <div class="apple-home">
    <!-- Hero Section -->
    <section class="hero-section">
      <div class="hero-eyebrow">
        <span class="pulse-dot"></span>
        <span>Edge AI × Robotics & Embodied AI · 30 章体系 × 4 大全源码项目</span>
      </div>

      <h1 class="hero-title">
        打通端侧 AI 与具身控制，<br />
        <span class="gradient-headline">用 C++ 掌控每一毫秒算力与力矩。</span>
      </h1>

      <p class="hero-subtitle">
        基于 <strong>VMware Ubuntu 24.04.5 LTS + ROS 2 Jazzy</strong> 零 GPU 跑通全部主线。从 YOLOv8/NPU 工业网关、从零手写推理内核、2026 LLM/MoE 层级 B 引擎，一路打通到 SocketCAN 实时环、MuJoCo 物理仿真与双系统 VLA 具身控制部署。
      </p>

      <div class="hero-actions">
        <a :href="withBase('/roadmap/')" class="btn-apple-primary">
          查看 30 周双方向路线
        </a>
        <a :href="withBase('/projects/embodied-vla/')" class="btn-apple-secondary">
          直达 EmbodiedCtrl-VLA →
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

    <!-- Bento Grid Section -->
    <section class="bento-section">
      <div class="section-header">
        <span class="section-eyebrow">Strategic Edge AI × Robotics</span>
        <h2>端侧部署稳健上岸，大模型与具身智能双线卡位未来。</h2>
      </div>

      <div class="bento-grid">
        <div class="bento-card">
          <div class="bento-top">
            <span class="bento-tag">30-WEEK ROADMAP · 本地进度同步</span>
            <h3>30 周双方向通关追踪</h3>
            <p>
              按周拆解 30 个验收里程碑，覆盖 CV/NPU、手写引擎内核、2026 混合架构/MoE 大模型与机器人/具身 VLA 实时控制。勾选记录自动保存在浏览器本地。
            </p>
          </div>
          <div class="progress-widget">
            <div class="progress-meta">
              <span>当前里程碑完成度</span>
              <strong>{{ completedCount }} / {{ totalMilestones }} ({{ progressPercent }}%)</strong>
            </div>
            <div class="progress-track">
              <div class="progress-fill" :style="{ width: progressPercent + '%' }"></div>
            </div>
            <div class="bento-links">
              <a :href="withBase('/roadmap/')">打开 30 周打卡清单 →</a>
              <a :href="withBase('/roadmap/interview-guide.html')">本科突围与 Q1–Q25 面试真题 →</a>
            </div>
          </div>
        </div>

        <div class="bento-card bento-titanium">
          <span class="bento-tag">2026 ARCHITECTURE & EMBODIED SHIFT</span>
          <h3>为什么新架构与具身控制需要重新构建知识栈？</h3>
          <ul class="migration-list">
            <li>
              <span>Qwen3.5 / Qwen4 3:1 Gated DeltaNet</span>
              <strong>→ 固定尺寸循环状态 + 稀疏 KV 双轨缓存</strong>
            </li>
            <li>
              <span>Qwen4-35B-A3B / Mistral-5-Nano 稀疏 MoE</span>
              <strong>→ 总参定内存容量，激活参定 Decode 速度</strong>
            </li>
            <li>
              <span>Qwen4 20B PLE/Engram N-Gram 静态查表</span>
              <strong>→ Host RAM mmap 卸载，极低算力开销</strong>
            </li>
            <li>
              <span>OpenVLA / π0 / ACT 具身双系统部署</span>
              <strong>→ 20–50 Hz VLA 推理 × 500 Hz CAN/安全 FSM 闭环</strong>
            </li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 4 Flagship Projects -->
    <section class="projects-section">
      <div class="section-header">
        <span class="section-eyebrow">4 Flagship Portfolio Projects · Zero TODO</span>
        <h2>四大旗舰级全源码实战项目</h2>
        <p>每个项目均由 5 篇完整分步工程手册组成，头文件、源码、Python 辅助工具、CMake 构建脚本与压测命令零省略。</p>
      </div>

      <div class="flagship-grid-4">
        <a
          v-for="proj in flagshipProjects"
          :key="proj.title"
          :href="withBase(proj.link)"
          class="flagship-card"
        >
          <span class="project-badge">{{ proj.badge }}</span>
          <h3>{{ proj.title }}</h3>
          <div class="flagship-sub">{{ proj.subtitle }}</div>
          <div class="metric-pills">
            <span v-for="m in proj.metrics" :key="m" class="metric-pill">{{ m }}</span>
          </div>
          <p>{{ proj.desc }}</p>
          <span class="project-enter">进入 5 篇完整手册 →</span>
        </a>
      </div>
    </section>

    <!-- 30 Tutorials Organized by 7 Modules -->
    <section class="curriculum-section">
      <div class="section-header">
        <span class="section-eyebrow">30-Chapter Systematic Curriculum</span>
        <h2>七大模块 · 30 章完整支撑教程体系</h2>
        <p>零跳跃、零过时——打通经典视觉量化部署、2026 混合线性注意力/稀疏 MoE 大模型与机器人/具身 VLA 实时控制。</p>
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

    <!-- Bottom Resource Banner -->
    <section class="resource-banner">
      <div class="resource-banner-inner">
        <div>
          <span class="bento-tag">OFFICIAL ECOSYSTEM DIRECTORY</span>
          <h3>端侧 AI 与机器人/具身权威开源仓库、原厂 SDK 与公开神课导航</h3>
          <p>一站式检索 llama.cpp / ExecuTorch / RKLLM / ROS 2 Jazzy / ros2_control / MuJoCo / LeRobot / openpi 与 Godbolt 等 78 项权威资源。</p>
        </div>
        <a :href="withBase('/resources/')" class="btn-apple-primary">打开资源全景 →</a>
      </div>
    </section>
  </div>
</template>

<style scoped>
.apple-home {
  max-width: 1180px;
  margin: 0 auto;
  padding: 24px 24px 88px;
}

.hero-section {
  text-align: center;
  padding: 58px 0 48px;
}

.hero-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  padding: 6px 16px;
  border-radius: 980px;
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
  font-size: 13px;
  font-weight: 500;
  color: var(--apple-ink-secondary);
  margin-bottom: 24px;
}

.pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--apple-blue);
  box-shadow: 0 0 0 4px var(--apple-blue-soft);
}

.hero-title {
  font-size: clamp(2.3rem, 5.1vw, 4.05rem);
  font-weight: 700;
  letter-spacing: -0.036em;
  line-height: 1.12;
  color: var(--apple-ink);
  margin: 0 auto 22px;
}

.gradient-headline {
  background: linear-gradient(135deg, #0071e3 0%, #5e5ce6 52%, #00c7be 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}

.dark .gradient-headline {
  background: linear-gradient(135deg, #2997ff 0%, #7d7aff 52%, #30d158 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}

.hero-subtitle {
  max-width: 780px;
  margin: 0 auto 34px;
  font-size: clamp(1rem, 1.5vw, 1.16rem);
  line-height: 1.68;
  color: var(--apple-ink-secondary);
}

.hero-actions {
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 14px;
  margin-bottom: 50px;
}

.btn-apple-primary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 13px 28px;
  border-radius: 980px;
  background: var(--apple-blue);
  color: #ffffff !important;
  font-size: 15px;
  font-weight: 600;
  text-decoration: none !important;
  transition: transform 0.2s ease, background-color 0.2s ease;
  box-shadow: 0 8px 22px rgba(0, 113, 227, 0.24);
  white-space: nowrap;
}

.btn-apple-primary:hover {
  background: var(--apple-blue-hover);
  transform: translateY(-1px);
}

.btn-apple-secondary {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  padding: 13px 26px;
  border-radius: 980px;
  background: var(--apple-surface);
  color: var(--apple-ink) !important;
  border: 1px solid var(--apple-border-strong);
  font-size: 15px;
  font-weight: 500;
  text-decoration: none !important;
  transition: all 0.2s ease;
}

.btn-apple-secondary:hover {
  border-color: var(--apple-blue);
  color: var(--apple-blue) !important;
  transform: translateY(-1px);
}

.pipeline-strip {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 10px;
  text-align: left;
}

.pipeline-node {
  display: flex;
  flex-direction: column;
  gap: 5px;
  padding: 16px 18px;
  border-radius: 18px;
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  text-decoration: none !important;
  box-shadow: var(--apple-shadow-sm);
  transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}

.pipeline-node:hover {
  transform: translateY(-3px);
  border-color: var(--apple-blue);
  box-shadow: var(--apple-shadow-md);
}

.node-step {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--apple-blue);
}

.node-title {
  font-size: 14px;
  font-weight: 600;
  color: var(--apple-ink);
}

.node-tech {
  font-size: 11.8px;
  color: var(--apple-ink-tertiary);
}

.section-header {
  margin-bottom: 26px;
}

.section-eyebrow {
  display: block;
  font-size: 12px;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--apple-blue);
  margin-bottom: 8px;
}

.section-header h2 {
  font-size: clamp(1.6rem, 3vw, 2.15rem);
  font-weight: 700;
  letter-spacing: -0.028em;
  line-height: 1.22;
  color: var(--apple-ink);
  margin: 0 0 10px;
  border: none;
  padding: 0;
}

.section-header p {
  font-size: 15.5px;
  line-height: 1.65;
  color: var(--apple-ink-secondary);
  margin: 0;
}

.bento-section {
  padding: 24px 0 44px;
}

.bento-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 20px;
}

.bento-card {
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  border-radius: 24px;
  padding: 28px 30px;
  box-shadow: var(--apple-shadow-sm);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

.bento-titanium {
  background: linear-gradient(160deg, #1d1d1f 0%, #121214 100%);
  color: #f5f5f7;
  border-color: rgba(255, 255, 255, 0.12);
}

.bento-titanium h3 {
  color: #f5f5f7 !important;
}

.bento-titanium .bento-tag {
  color: #2997ff;
}

.bento-tag {
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--apple-blue);
  margin-bottom: 10px;
  display: inline-block;
}

.bento-card h3 {
  font-size: 20.5px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--apple-ink);
  margin: 0 0 10px;
}

.bento-card p {
  font-size: 14.5px;
  line-height: 1.65;
  color: var(--apple-ink-secondary);
  margin: 0 0 18px;
}

.progress-widget {
  background: var(--apple-surface-secondary);
  border-radius: 16px;
  padding: 18px 20px;
}

.progress-meta {
  display: flex;
  justify-content: space-between;
  font-size: 13.5px;
  margin-bottom: 10px;
  color: var(--apple-ink-secondary);
}

.progress-meta strong {
  color: var(--apple-ink);
}

.progress-track {
  height: 8px;
  border-radius: 99px;
  background: var(--apple-surface-tertiary);
  overflow: hidden;
  margin-bottom: 14px;
}

.progress-fill {
  height: 100%;
  border-radius: 99px;
  background: linear-gradient(90deg, #0071e3, #30d158);
  transition: width 0.4s ease;
}

.bento-links {
  display: flex;
  flex-wrap: wrap;
  gap: 18px;
  font-size: 13.5px;
  font-weight: 600;
}

.bento-links a {
  color: var(--apple-blue) !important;
  text-decoration: none !important;
}

.migration-list {
  list-style: none;
  padding: 0;
  margin: 10px 0 0;
  display: flex;
  flex-direction: column;
  gap: 11px;
}

.migration-list li {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding-bottom: 9px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}

.migration-list li:last-child {
  border-bottom: none;
  padding-bottom: 0;
}

.migration-list span {
  font-size: 12.2px;
  color: #a1a1a6;
}

.migration-list strong {
  font-size: 13.8px;
  color: #f5f5f7;
  font-weight: 600;
}

/* 4 Flagship Projects */
.projects-section {
  padding: 20px 0 54px;
}

.flagship-grid-4 {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 18px;
}

.flagship-card {
  background: var(--apple-surface);
  border: 1px solid var(--apple-border-strong);
  border-radius: 24px;
  padding: 26px;
  text-decoration: none !important;
  display: flex;
  flex-direction: column;
  box-shadow: var(--apple-shadow-sm);
  transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
}

.flagship-card:hover {
  transform: translateY(-4px);
  border-color: var(--apple-blue);
  box-shadow: var(--apple-shadow-lg);
}

.project-badge {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.04em;
  color: var(--apple-blue);
  margin-bottom: 8px;
}

.flagship-card h3 {
  font-size: 18.5px;
  font-weight: 700;
  line-height: 1.32;
  color: var(--apple-ink);
  margin: 0 0 6px;
  letter-spacing: -0.02em;
}

.flagship-sub {
  font-size: 12.8px;
  font-weight: 600;
  color: var(--apple-ink-secondary);
  margin-bottom: 14px;
}

.metric-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-bottom: 14px;
}

.metric-pill {
  font-size: 11.5px;
  font-weight: 600;
  color: var(--apple-ink);
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
  padding: 3px 9px;
  border-radius: 99px;
}

.flagship-card p {
  font-size: 13.5px;
  line-height: 1.62;
  color: var(--apple-ink-secondary);
  margin: 0 0 18px;
  flex: 1;
}

.project-enter {
  font-size: 13.8px;
  font-weight: 600;
  color: var(--apple-blue);
}

/* Curriculum */
.curriculum-section {
  padding: 16px 0 40px;
}

.module-block {
  margin-bottom: 32px;
}

.module-head {
  margin-bottom: 14px;
}

.module-head h3 {
  font-size: 18px;
  font-weight: 700;
  color: var(--apple-ink);
  margin: 0 0 4px;
  letter-spacing: -0.015em;
}

.module-head p {
  font-size: 13.8px;
  color: var(--apple-ink-secondary);
  margin: 0;
}

.chapter-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 14px;
}

.chapter-card {
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  border-radius: 18px;
  padding: 19px 22px;
  text-decoration: none !important;
  box-shadow: var(--apple-shadow-sm);
  transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.chapter-card:hover {
  transform: translateY(-2px);
  border-color: var(--apple-blue);
  box-shadow: var(--apple-shadow-md);
}

.chapter-num {
  display: inline-block;
  font-family: var(--vp-font-family-mono);
  font-size: 11px;
  font-weight: 700;
  color: var(--apple-blue);
  background: var(--apple-blue-soft);
  padding: 2px 9px;
  border-radius: 99px;
  margin-bottom: 9px;
}

.chapter-card h4 {
  font-size: 15.5px;
  font-weight: 600;
  color: var(--apple-ink);
  margin: 0 0 6px;
  letter-spacing: -0.01em;
}

.chapter-card p {
  font-size: 13.2px;
  line-height: 1.56;
  color: var(--apple-ink-secondary);
  margin: 0;
}

.resource-banner {
  margin-top: 12px;
}

.resource-banner-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  flex-wrap: wrap;
  padding: 28px 32px;
  border-radius: 24px;
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
}

.resource-banner-inner h3 {
  font-size: 19px;
  font-weight: 700;
  color: var(--apple-ink);
  margin: 0 0 6px;
}

.resource-banner-inner p {
  font-size: 14px;
  color: var(--apple-ink-secondary);
  margin: 0;
}

@media (max-width: 1020px) {
  .flagship-grid-4 {
    grid-template-columns: 1fr;
  }
  .pipeline-strip {
    grid-template-columns: repeat(3, 1fr);
  }
}

@media (max-width: 860px) {
  .bento-grid,
  .chapter-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 560px) {
  .pipeline-strip {
    grid-template-columns: 1fr;
  }
  .hero-section {
    padding: 34px 0 28px;
  }
}
</style>
