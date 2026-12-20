<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const STORAGE_KEY = 'edge_ai_studio_progress_v1'
const totalMilestones = 16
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
    step: 'STAGE 01',
    title: '网络架构与图表示',
    tech: 'PyTorch · ONNX · Netron',
    link: '/tutorials/02-dl-and-model-arch.html'
  },
  {
    step: 'STAGE 02',
    title: '模型压缩与定点量化',
    tech: 'PTQ · QAT · INT8 / INT4',
    link: '/tutorials/04-quantization-deep-dive.html'
  },
  {
    step: 'STAGE 03',
    title: '异构推理引擎',
    tech: 'NCNN · TensorRT · RKNN',
    link: '/tutorials/05-inference-engines.html'
  },
  {
    step: 'STAGE 04',
    title: '底层指令集与算子加速',
    tech: 'ARM NEON · CUDA · Zero-Copy',
    link: '/tutorials/07-simd-neon-cuda.html'
  },
  {
    step: 'STAGE 05',
    title: 'C++ 高吞吐系统交付',
    tech: '内存池 · 无锁流水线 · CMake',
    link: '/tutorials/08-cpp-pipeline-engineering.html'
  }
]

const chapters = [
  { num: '01', tag: '体系底座', title: '端侧硬件体系与 Roofline 模型', desc: '拆解 CPU/GPU/NPU 异构分工、访存墙与算术强度，建立性能分析第一性原理。', link: '/tutorials/01-mindset-and-arch.html' },
  { num: '02', tag: '内存视角', title: '写给 C++ 工程师的网络与内存布局', desc: '跳过繁琐炼丹推导，从 NCHW/NHWC/NC4HW4 字节排布彻底看懂 CNN 与 Transformer。', link: '/tutorials/02-dl-and-model-arch.html' },
  { num: '03', tag: '计算图', title: 'ONNX 中间表示与计算图静态优化', desc: '掌握动态轴导出、onnx-simplifier、Conv+BN+ReLU 算子融合推导与手工改图实战。', link: '/tutorials/03-onnx-and-graph-opt.html' },
  { num: '04', tag: '核心壁垒', title: '模型量化核心原理与掉点急救 SOP', desc: '深入 Scale/ZeroPoint 定点算术、KL 散度校准、逐层余弦相似度诊断与混合精度修复。', link: '/tutorials/04-quantization-deep-dive.html' },
  { num: '05', tag: '推理引擎', title: '主流推理引擎与 C++17 封装实战', desc: '横向剖析 NCNN、MNN、ONNX Runtime 与 TensorRT，编写生产级 RAII 推理引擎封装。', link: '/tutorials/05-inference-engines.html' },
  { num: '06', tag: '国产 NPU', title: '国产 NPU 架构与 RKNN 板端零拷贝', desc: '基于 RK3588 实战 NPU 交叉编译、DMA 物理连续内存零拷贝与算子回退 CPU 排查。', link: '/tutorials/06-npu-toolchain-rknn.html' },
  { num: '07', tag: '算子加速', title: 'ARM NEON 指令集与 CUDA 算子开发', desc: '手写 ARM NEON Intrinsics 将图像预处理提速 6 倍，入门 CUDA Warp 级并行规约。', link: '/tutorials/07-simd-neon-cuda.html' },
  { num: '08', tag: '系统调优', title: '高吞吐 C++ 内存池与多线程流水线', desc: '复用通信协议栈经验，构建 Arena 内存池与三阶段异步流水线，打满多核 NPU 利用率。', link: '/tutorials/08-cpp-pipeline-engineering.html' },
  { num: '09', tag: '端侧大模型', title: '端侧大模型（SLM）部署与极致压缩', desc: '剖析 Prefill/Decode 瓶颈、KV Cache、GGUF/AWQ 量化，在板端流畅运行 Qwen 小模型。', link: '/tutorials/09-on-device-llm.html' },
  { num: '10', tag: '工程交付', title: '现代 CMake、交叉编译与稳定性守护', desc: '掌握 aarch64 工具链配置、库体积裁剪、ASAN 内存排障与工业级边缘守护进程设计。', link: '/tutorials/10-build-and-cross-compile.html' }
]

const projects = [
  {
    badge: 'PROJECT 01 · 视觉与通信融合',
    title: '工业边缘视觉巡检智能网关',
    metrics: '18 FPS → 86 FPS · INT8 量化 · 规约告警上报',
    desc: '基于 YOLOv8 + RK3588/NCNN + C++17 多线程双缓冲流水线，结合工业通信报文封装实时上报缺陷告警，无缝衔接通信研发履历。',
    link: '/projects/p1-edge-vision-gateway.html'
  },
  {
    badge: 'PROJECT 02 · 面试杀手锏',
    title: 'INT8 量化掉点诊断与混合精度工具',
    metrics: 'mAP 掉点从 -9.4% 修复至 -0.3% · 自动化敏感度分析',
    desc: '开发逐层 SQNR 与余弦相似度扫描工具，自动定位量化敏感算子并生成 FP16+INT8 混合精度配置，直击端侧面试最高频痛点。',
    link: '/projects/p2-quantization-rescue.html'
  },
  {
    badge: 'PROJECT 03 · 硬核造轮子',
    title: '从零手写 C++17 / NEON 轻量推理内核',
    metrics: '零第三方推理依赖 · Im2Col+GEMM · NEON SIMD',
    desc: '手写 Tensor 内存管理、计算图拓扑执行器与 ARM NEON 加速算子（Mini-Infer），附 Google Benchmark 压测对比，彻底打破学历偏见。',
    link: '/projects/p3-custom-simd-operators.html'
  },
  {
    badge: 'PROJECT 04 · 前沿大模型落地',
    title: '端侧离线大模型 C++ 流式推理终端',
    metrics: 'TTFT < 280ms · 内存占用 < 1.6GB · 离线零云端成本',
    desc: '基于 llama.cpp / RKLLM 封装 Qwen 1.5B/3B 本地 C++ 流式对话与指令解析引擎，支持 Prefix Cache 会话加速与低功耗长期驻留。',
    link: '/projects/p4-edge-llm-assistant.html'
  }
]
</script>

<template>
  <div class="apple-home">
    <!-- Hero Section -->
    <section class="hero-section">
      <div class="hero-eyebrow">
        <span class="pulse-dot"></span>
        <span>Edge AI Engineering · 专为 C/C++ 与底层通信工程师打造</span>
      </div>

      <h1 class="hero-title">
        把大模型与视觉感知，<br />
        <span class="gradient-headline">装进每一颗端侧芯片。</span>
      </h1>

      <p class="hero-subtitle">
        拒绝浮于表面的 Python 调包。从内存布局、计算图融合、INT8/INT4 定点量化，到 ARM NEON 指令集与高吞吐 C++17 异构流水线——构建真正不可替代的硬核工程壁垒。
      </p>

      <div class="hero-actions">
        <a :href="withBase('/roadmap/')" class="btn-apple-primary">
          开启 16 周转型路线
        </a>
        <a :href="withBase('/tutorials/01-mindset-and-arch.html')" class="btn-apple-secondary">
          进入第 1 章核心教程 →
        </a>
      </div>

      <!-- Architecture Pipeline Strip -->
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
        <span class="section-eyebrow">Designed for Transformation</span>
        <h2>四大核心模块，打通从入门到 Offer 的全链路。</h2>
      </div>

      <div class="bento-grid">
        <!-- Bento 1: Live Progress Card -->
        <div class="bento-card bento-wide">
          <div class="bento-top">
            <span class="bento-tag">16-WEEK ROADMAP · 本地进度同步</span>
            <h3>16 周系统化通关路径</h3>
            <p>
              按周拆解可落地的代码实验与验收标准。你的勾选进度实时保存在当前浏览器中，随时接着上一次的里程碑继续推进。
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
              <a :href="withBase('/roadmap/')">查看并打卡 16 周清单 →</a>
              <a :href="withBase('/roadmap/interview-guide.html')">本科突围与面试真题 →</a>
            </div>
          </div>
        </div>

        <!-- Bento 2: C++ & Protocol Advantage (Dark Titanium Card) -->
        <div class="bento-card bento-titanium">
          <span class="bento-tag">SKILL MIGRATION · 降维打击</span>
          <h3>为什么 C/C++ 与协议底座是天然护城河？</h3>
          <ul class="migration-list">
            <li>
              <span>通信规约字节流 / 大小端对齐</span>
              <strong>→ Tensor NCHW / NC4HW4 紧凑排布</strong>
            </li>
            <li>
              <span>串口 / 网口环形接收缓冲池</span>
              <strong>→ Arena 内存池与零拷贝 DMA</strong>
            </li>
            <li>
              <span>多路报文解析并发状态机</span>
              <strong>→ 采集·推理·后处理三阶异步流水线</strong>
            </li>
            <li>
              <span>板卡交叉编译与底层联调</span>
              <strong>→ 碎片化国产 NPU 工具链快速交付</strong>
            </li>
          </ul>
        </div>

        <!-- Bento 3: Complete Tutorials -->
        <div class="bento-card">
          <span class="bento-tag">10 DEEP-DIVE CHAPTERS</span>
          <h3>10 章全栈工程教程</h3>
          <p>
            每一章均配备架构拆解、数学直觉与可编译的现代 C++17 / Python 代码，覆盖视觉模型与端侧小大模型双主线。
          </p>
          <a :href="withBase('/tutorials/01-mindset-and-arch.html')" class="bento-cta">
            从第 01 章开始阅读 →
          </a>
        </div>

        <!-- Bento 4: Curated Resource Matrix -->
        <div class="bento-card">
          <span class="bento-tag">60+ VERIFIED LINKS</span>
          <h3>权威开源生态与资料矩阵</h3>
          <p>
            一站式聚合 NCNN / TensorRT / llama.cpp 源码、各家芯片原厂 NPU SDK、MIT 6.5940 与 MLC 公开神课及百元开发板选型。
          </p>
          <a :href="withBase('/resources/')" class="bento-cta">
            打开资源全景导航 →
          </a>
        </div>
      </div>
    </section>

    <!-- 10 Tutorials Grid -->
    <section class="curriculum-section">
      <div class="section-header">
        <span class="section-eyebrow">Core Curriculum</span>
        <h2>十章硬核工程教程体系</h2>
        <p>循序渐进，带你跨越“跑通 Demo”到“极致压榨芯片算力”的工程鸿沟。</p>
      </div>

      <div class="chapter-grid">
        <a
          v-for="ch in chapters"
          :key="ch.num"
          :href="withBase(ch.link)"
          class="chapter-card"
        >
          <div class="chapter-card-head">
            <span class="chapter-num">{{ ch.num }}</span>
            <span class="chapter-tag">{{ ch.tag }}</span>
          </div>
          <h3>{{ ch.title }}</h3>
          <p>{{ ch.desc }}</p>
        </a>
      </div>
    </section>

    <!-- 4 Portfolio Projects -->
    <section class="projects-section">
      <div class="section-header">
        <span class="section-eyebrow">Portfolio & Engineering</span>
        <h2>四大简历级板端实战项目</h2>
        <p>包含完整架构方案、核心 C++ 源码、CMake 构建脚本、量化压测指标对比与 STAR 简历描述模板。</p>
      </div>

      <div class="project-grid">
        <a
          v-for="proj in projects"
          :key="proj.title"
          :href="withBase(proj.link)"
          class="project-card"
        >
          <span class="project-badge">{{ proj.badge }}</span>
          <h3>{{ proj.title }}</h3>
          <div class="project-metrics">{{ proj.metrics }}</div>
          <p>{{ proj.desc }}</p>
          <span class="project-enter">查看完整实现方案 →</span>
        </a>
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

/* Hero */
.hero-section {
  text-align: center;
  padding: 64px 0 56px;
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
  font-size: clamp(2.35rem, 5.2vw, 4.15rem);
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
  max-width: 720px;
  margin: 0 auto 36px;
  font-size: clamp(1.02rem, 1.6vw, 1.2rem);
  line-height: 1.68;
  color: var(--apple-ink-secondary);
}

.hero-actions {
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 14px;
  margin-bottom: 56px;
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
  transition: transform 0.2s ease, background-color 0.2s ease, box-shadow 0.2s ease;
  box-shadow: 0 8px 22px rgba(0, 113, 227, 0.24);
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

/* Pipeline Strip */
.pipeline-strip {
  display: grid;
  grid-template-columns: repeat(5, 1fr);
  gap: 12px;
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
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--apple-blue);
}

.node-title {
  font-size: 14.5px;
  font-weight: 600;
  color: var(--apple-ink);
}

.node-tech {
  font-size: 12px;
  color: var(--apple-ink-tertiary);
}

/* Section Headers */
.section-header {
  margin-bottom: 32px;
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
  font-size: clamp(1.65rem, 3vw, 2.25rem);
  font-weight: 700;
  letter-spacing: -0.028em;
  line-height: 1.2;
  color: var(--apple-ink);
  margin: 0 0 10px;
  border: none;
  padding: 0;
}

.section-header p {
  font-size: 16px;
  color: var(--apple-ink-secondary);
  margin: 0;
}

/* Bento Grid */
.bento-section {
  padding: 36px 0 56px;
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
  padding: 30px;
  box-shadow: var(--apple-shadow-sm);
  display: flex;
  flex-direction: column;
  justify-content: space-between;
  transition: transform 0.25s ease, box-shadow 0.25s ease;
}

.bento-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--apple-shadow-md);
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
  font-size: 22px;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: var(--apple-ink);
  margin: 0 0 10px;
}

.bento-card p {
  font-size: 14.5px;
  line-height: 1.65;
  color: var(--apple-ink-secondary);
  margin: 0 0 20px;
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
  background: linear-gradient(90deg, #0071e3, #5e5ce6);
  transition: width 0.4s ease;
}

.bento-links {
  display: flex;
  flex-wrap: wrap;
  gap: 18px;
  font-size: 13.5px;
  font-weight: 600;
}

.bento-links a,
.bento-cta {
  color: var(--apple-blue) !important;
  text-decoration: none !important;
  font-weight: 600;
  font-size: 14.5px;
}

.bento-links a:hover,
.bento-cta:hover {
  text-decoration: underline !important;
}

.migration-list {
  list-style: none;
  padding: 0;
  margin: 12px 0 0;
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.migration-list li {
  display: flex;
  flex-direction: column;
  gap: 2px;
  padding-bottom: 10px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.1);
}

.migration-list li:last-child {
  border-bottom: none;
  padding-bottom: 0;
}

.migration-list span {
  font-size: 12.5px;
  color: #a1a1a6;
}

.migration-list strong {
  font-size: 14px;
  color: #f5f5f7;
  font-weight: 600;
}

/* 10 Tutorials Grid */
.curriculum-section {
  padding: 36px 0 56px;
}

.chapter-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 16px;
}

.chapter-card {
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  border-radius: 20px;
  padding: 24px 26px;
  text-decoration: none !important;
  box-shadow: var(--apple-shadow-sm);
  transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
}

.chapter-card:hover {
  transform: translateY(-3px);
  border-color: var(--apple-blue);
  box-shadow: var(--apple-shadow-md);
}

.chapter-card-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 12px;
}

.chapter-num {
  font-family: var(--vp-font-family-mono);
  font-size: 13px;
  font-weight: 700;
  color: var(--apple-blue);
  background: var(--apple-blue-soft);
  padding: 3px 10px;
  border-radius: 99px;
}

.chapter-tag {
  font-size: 12px;
  color: var(--apple-ink-tertiary);
  font-weight: 500;
}

.chapter-card h3 {
  font-size: 17.5px;
  font-weight: 600;
  color: var(--apple-ink);
  margin: 0 0 8px;
  letter-spacing: -0.015em;
}

.chapter-card p {
  font-size: 13.8px;
  line-height: 1.6;
  color: var(--apple-ink-secondary);
  margin: 0;
}

/* 4 Projects Grid */
.projects-section {
  padding: 36px 0 24px;
}

.project-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 20px;
}

.project-card {
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
  border-radius: 24px;
  padding: 28px 30px;
  text-decoration: none !important;
  display: flex;
  flex-direction: column;
  transition: transform 0.24s ease, border-color 0.24s ease, box-shadow 0.24s ease;
}

.project-card:hover {
  transform: translateY(-3px);
  border-color: var(--apple-blue);
  background: var(--apple-surface);
  box-shadow: var(--apple-shadow-md);
}

.project-badge {
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  color: var(--apple-blue);
  margin-bottom: 10px;
}

.project-card h3 {
  font-size: 20px;
  font-weight: 700;
  color: var(--apple-ink);
  margin: 0 0 10px;
  letter-spacing: -0.02em;
}

.project-metrics {
  display: inline-block;
  align-self: flex-start;
  font-size: 12.5px;
  font-weight: 600;
  color: var(--apple-ink);
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  padding: 4px 12px;
  border-radius: 99px;
  margin-bottom: 14px;
}

.project-card p {
  font-size: 14px;
  line-height: 1.65;
  color: var(--apple-ink-secondary);
  margin: 0 0 18px;
  flex: 1;
}

.project-enter {
  font-size: 14px;
  font-weight: 600;
  color: var(--apple-blue);
}

@media (max-width: 960px) {
  .pipeline-strip {
    grid-template-columns: repeat(2, 1fr);
  }
  .bento-grid,
  .chapter-grid,
  .project-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 560px) {
  .pipeline-strip {
    grid-template-columns: 1fr;
  }
  .hero-section {
    padding: 36px 0 36px;
  }
}
</style>
