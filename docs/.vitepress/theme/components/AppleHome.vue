<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const STORAGE_KEY = 'edge_ai_studio_progress_v2'
const totalMilestones = 18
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
    step: 'MODULE 01',
    title: '环境与硬件体系',
    tech: 'WSL2 · Roofline · C++17',
    link: '/tutorials/01-env-and-toolchain.html'
  },
  {
    step: 'MODULE 02',
    title: '算子数学与模型拆解',
    tech: 'Tensor · CNN · YOLO · SLM',
    link: '/tutorials/04-tensor-and-memory-layout.html'
  },
  {
    step: 'MODULE 03',
    title: '计算图与量化深水区',
    tech: 'ONNX · KL 校准 · 混合精度',
    link: '/tutorials/08-onnx-and-graph-surgery.html'
  },
  {
    step: 'MODULE 04',
    title: '底层算子与内核加速',
    tech: 'GEMM · NEON/AVX2 · Arena',
    link: '/tutorials/11-im2col-and-gemm-opt.html'
  },
  {
    step: 'MODULE 05',
    title: '工业引擎与系统交付',
    tech: 'ORT/RKNN · 流水线 · CMake',
    link: '/tutorials/15-ort-ncnn-tensorrt.html'
  }
]

const modules = [
  {
    name: '模块一 · 工程底座与计算机体系结构',
    subtitle: '配齐开发环境、建立 Roofline 访存直觉，夯实 AI 推理所需的现代 C++17 底层内功',
    items: [
      { num: '01', title: '开发环境搭建与端侧工具链全景', desc: 'WSL2 / Conda / PyTorch / ONNX / CMake / OpenCV 零坑配齐，支持纯 PC 起步与板卡 SSH 联调。', link: '/tutorials/01-env-and-toolchain.html' },
      { num: '02', title: '端侧异构硬件架构与 Roofline 模型', desc: '透视 CPU/GPU/NPU/RGA 分工与 DRAM 带宽墙，手算任意算子的算术强度与性能天花板。', link: '/tutorials/02-hardware-and-roofline.html' },
      { num: '03', title: '面向 AI 推理的现代 C++17 核心内功', desc: 'RAII 硬件句柄管理、零拷贝 Move 语义、64 字节缓存行对齐、多线程同步与大核绑定。', link: '/tutorials/03-modern-cpp-for-ai.html' }
    ]
  },
  {
    name: '模块二 · 神经网络算子与前向计算全拆解',
    subtitle: '把模型彻底当成确定性 C++ 数据流，逐行讲透两大实战项目依赖的全部数学与算法',
    items: [
      { num: '04', title: '张量内存布局与 C++ Tensor 底层实现', desc: '彻底掌握 Stride 寻址、NCHW/NHWC/NC4HW4 缓存局部性实测与零拷贝视图类实现。', link: '/tutorials/04-tensor-and-memory-layout.html' },
      { num: '05', title: 'CNN 经典算子逐层拆解（Conv / BN / Pool）', desc: '输出尺寸公式、标准卷积与 Depthwise 卷积计算细节、推理态 BN 与数值稳定 Softmax。', link: '/tutorials/05-cnn-operators-math.html' },
      { num: '06', title: '目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS', desc: '图像色彩排布、保比例 Letterbox 逆映射、Anchor-Free 三尺度特征与 DFL/NMS 完整推导。', link: '/tutorials/06-vision-yolo-pipeline.html' },
      { num: '07', title: 'Transformer 与端侧大模型算子全景', desc: '深入 RMSNorm、RoPE 旋转编码、GQA 注意力、SwiGLU 与 KV Cache 显存计算及环形缓存。', link: '/tutorials/07-transformer-and-slm-math.html' }
    ]
  },
  {
    name: '模块三 · 计算图表示与模型量化深水区',
    subtitle: '端侧部署薪资分水岭：掌握 ONNX 外科改图、定点移位乘法与 INT8 掉点自动修复',
    items: [
      { num: '08', title: 'ONNX 图机制、导出排坑与手工手术', desc: 'Protobuf 剖析、Opset 坑位、Conv+BN 权重离线融合数学推导与 YOLOv8 尾部无损截断。', link: '/tutorials/08-onnx-and-graph-surgery.html' },
      { num: '09', title: '模型量化原理：定点算术与校准算法', desc: '对称/非对称量化推导、NPU 定点重缩放移位乘法、Per-Channel 必要性与手写 KL 散度校准。', link: '/tutorials/09-quantization-principles.html' },
      { num: '10', title: '量化掉点诊断、混合精度与 INT4 分组量化', desc: '掉点五步急救 SOP、逐层余弦/SQNR 扫描定位源头雪崩层、QAT 微调及 GGUF/AWQ 布局。', link: '/tutorials/10-quantization-rescue-and-int4.html' }
    ]
  },
  {
    name: '模块四 · 底层高性能计算与推理引擎内核',
    subtitle: '完全支撑从零手写 MiniInfer 推理引擎：把纯 C++ 算子速度压榨提升 20 倍以上',
    items: [
      { num: '11', title: '矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM', desc: '从朴素 IJK 到 IKJ 访存重排、L1/L2 Cache Tiling 分块打包与寄存器级微内核演进。', link: '/tutorials/11-im2col-and-gemm-opt.html' },
      { num: '12', title: 'SIMD 向量化：ARM NEON 与 x86 AVX2 双平台', desc: '双平台完整代码！本地 PC 跑 AVX2、上板编译 ARM NEON，实现 6 倍预处理与 INT8 点积加速。', link: '/tutorials/12-simd-neon-and-avx2.html' },
      { num: '13', title: '推理引擎内核：DAG 调度与静态内存规划', desc: '算子注册工厂、Kahn 拓扑排序与基于生灭区间分析的 Arena 内存池复用（内存省 75%+）。', link: '/tutorials/13-engine-internals-memory-plan.html' },
      { num: '14', title: 'CUDA GPU 异构编程入门（车载 Orin 必备）', desc: 'Grid/Block/Warp 架构、全局内存合并访问、Shared Memory 分块矩阵乘与异步 CUDA Stream。', link: '/tutorials/14-cuda-fundamentals.html' }
    ]
  },
  {
    name: '模块五 · 工业推理引擎、国产 NPU 与系统交付',
    subtitle: '完全支撑 EdgeVision-GW 工业网关：多后端封装、零拷贝流水线、规约通信与构建交付',
    items: [
      { num: '15', title: '主流引擎：ONNX Runtime、NCNN 与 TensorRT', desc: '共享权重 vs 线程独占 Context 铁律，设计可插拔统一推理接口 IInferBackend 与 RAII 封装。', link: '/tutorials/15-ort-ncnn-tensorrt.html' },
      { num: '16', title: '国产 NPU 架构与 RK3588 RKNN 零拷贝', desc: '两段式编译范式、rknn-toolkit2 转换、DMA-BUF 零拷贝 C++ API、RGA 硬件加速与回退排查。', link: '/tutorials/16-npu-rknn-zero-copy.html' },
      { num: '17', title: '高吞吐并发流水线、工业规约与 Profiling', desc: '预分配帧缓冲池、三级异步保序流水线、0x68+CRC16 非阻塞 TCP 告警栈、perf 与 Perfetto。', link: '/tutorials/17-pipeline-protocol-profiling.html' },
      { num: '18', title: '现代 CMake、交叉编译、ASan 与工业交付', desc: 'Target 级多后端 CMake、aarch64 工具链、RPATH 自包含裁剪、ASan 内存清零与热稳态守护。', link: '/tutorials/18-cmake-cross-compile-delivery.html' }
    ]
  }
]

const flagshipProjects = [
  {
    badge: 'FLAGSHIP PROJECT 01 · 5 篇完整分步工程手册',
    title: 'EdgeVision-GW：高吞吐工业边缘视觉推理引擎与通信网关',
    subtitle: '零硬件成本可在 PC (ONNX Runtime) 100% 跑通 · 一键切换 RK3588 三核 NPU 零拷贝上板',
    metrics: ['完整 18 个源码文件逐行讲解', 'YOLOv8 截断 + INT8 混合精度救回', 'AVX2 / ARM NEON 双平台 SIMD', '三级保序流水线 + 0x68/CRC16 TCP 规约栈'],
    desc: '专门为你融合 C/C++ 与通信协议履历打造的工业级全栈项目：从 Python 模型手术与逐层 SQNR 量化诊断工具起步，逐文件编写双平台 SIMD 预处理、INT8 对数几率快筛后处理、可插拔多推理后端、无动态分配三级并发保序流水线与工业紧凑二进制告警服务端，附 Python 模拟主站与完整压测指南。',
    link: '/projects/edgevision-gw/'
  },
  {
    badge: 'FLAGSHIP PROJECT 02 · 5 篇完整分步工程手册',
    title: 'MiniInfer：从零手写现代 C++17 神经网络推理框架',
    subtitle: '零第三方 AI 框架依赖 · 真实加载 PyTorch ResNet-18 权重跑通图像分类（误差 < 1e-5）',
    metrics: ['纯 C++17 手写完整可执行框架', '四代进化 SGEMM + INT8 定点乘核', 'Kahn 拓扑 + Arena 内存复用省 75%', '扩展 Transformer RMSNorm/RoPE/KV-Cache'],
    desc: '本科生粉碎学历偏见的终极硬核代表作！不调用任何推理库，从 64 字节对齐 Tensor 和自定义二进制权重导出器开始，手写 Conv+BN 离线融合、Im2Col + Cache 分块 + SIMD 矩阵乘、生命周期内存规划器、真实 ResNet-18 端到端精度校验与 Transformer 解码算子，提供完整源码、CMake 与 Benchmark 基准套件。',
    link: '/projects/mini-infer/'
  }
]
</script>

<template>
  <div class="apple-home">
    <!-- Hero Section -->
    <section class="hero-section">
      <div class="hero-eyebrow">
        <span class="pulse-dot"></span>
        <span>Edge AI Engineering · 18 章严密体系 × 2 大全源码旗舰项目</span>
      </div>

      <h1 class="hero-title">
        把大模型与视觉感知，<br />
        <span class="gradient-headline">装进每一颗端侧芯片。</span>
      </h1>

      <p class="hero-subtitle">
        拒绝碎片化调包教程与“只给片段”的玩具 Demo。面向 C/C++ 与底层通信工程师，打造每一章都严丝合缝支撑工程落地的 18 章深度教程，带你亲手敲出两大可直接写进简历的完整开源级项目。
      </p>

      <div class="hero-actions">
        <a :href="withBase('/roadmap/')" class="btn-apple-primary">
          查看 18 周路线与课程依赖
        </a>
        <a :href="withBase('/projects/')" class="btn-apple-secondary">
          直达两大旗舰实战项目 →
        </a>
      </div>

      <!-- 5-Module Architecture Strip -->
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
        <span class="section-eyebrow">Built for Deep Mastery</span>
        <h2>学完每一章教程，直接拼出真实可运行的工程代码。</h2>
      </div>

      <div class="bento-grid">
        <!-- Bento 1: Live Progress Card -->
        <div class="bento-card">
          <div class="bento-top">
            <span class="bento-tag">18-WEEK ROADMAP · 本地进度同步</span>
            <h3>18 周完整通关追踪</h3>
            <p>
              每个里程碑都严格对应前置教程与项目验收标准。勾选记录保存在当前浏览器中，随时追踪你的转型推进百分比。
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
              <a :href="withBase('/roadmap/')">打开 18 周打卡清单 →</a>
              <a :href="withBase('/roadmap/interview-guide.html')">本科突围与 15 道面试母题 →</a>
            </div>
          </div>
        </div>

        <!-- Bento 2: Dark Titanium Skill Migration Card -->
        <div class="bento-card bento-titanium">
          <span class="bento-tag">SKILL MIGRATION · 降维打击</span>
          <h3>C/C++ 与通信协议底子如何直通端侧 AI？</h3>
          <ul class="migration-list">
            <li>
              <span>通信规约字节流 / 大小端对齐</span>
              <strong>→ Tensor NCHW / NC4HW4 步长与对齐访存</strong>
            </li>
            <li>
              <span>遥测原始码值定点数标度变换</span>
              <strong>→ INT8 对称/非对称量化与定点移位重缩放</strong>
            </li>
            <li>
              <span>串口/网口环形接收缓冲区</span>
              <strong>→ Arena 内存复用池与 DMA-BUF 零拷贝</strong>
            </li>
            <li>
              <span>多通道并发协议状态机</span>
              <strong>→ 采集·推理·后处理三级保序异步流水线</strong>
            </li>
          </ul>
        </div>
      </div>
    </section>

    <!-- 2 Flagship Projects (Prominent Spotlight) -->
    <section class="projects-section">
      <div class="section-header">
        <span class="section-eyebrow">Flagship Portfolio · Zero Placeholders</span>
        <h2>两大旗舰级全源码实战项目（宁缺毋滥）</h2>
        <p>砍掉一切浅尝辄止的小 Demo。每个项目均由 5 篇深度分步教程构成，提供从目录结构、每一个头文件/源码、CMake 构建到实测压测与简历写法的完整实现。</p>
      </div>

      <div class="flagship-grid">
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
          <span class="project-enter">进入 5 篇完整分步工程手册 →</span>
        </a>
      </div>
    </section>

    <!-- 18 Tutorials Organized by 5 Modules -->
    <section class="curriculum-section">
      <div class="section-header">
        <span class="section-eyebrow">18-Chapter Systematic Curriculum</span>
        <h2>五大模块 · 18 章完整支撑教程体系</h2>
        <p>零跳跃、零黑盒——实战项目中出现的每一个公式、算子、SIMD 指令与并发机制，都在这里提前彻底讲透。</p>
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
          <span class="bento-tag">62 VERIFIED OFFICIAL RESOURCES</span>
          <h3>端侧 AI 权威开源仓库、芯片原厂 SDK 与公开神课导航</h3>
          <p>按类别检索 NCNN / llama.cpp / TensorRT / RKNN / MIT 6.5940 / Godbolt / Netron 等 62 项一线工程资源。</p>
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
  padding: 60px 0 52px;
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
  max-width: 760px;
  margin: 0 auto 34px;
  font-size: clamp(1.02rem, 1.55vw, 1.18rem);
  line-height: 1.68;
  color: var(--apple-ink-secondary);
}

.hero-actions {
  display: flex;
  justify-content: center;
  flex-wrap: wrap;
  gap: 14px;
  margin-bottom: 52px;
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

.section-header {
  margin-bottom: 28px;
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
  font-size: clamp(1.65rem, 3vw, 2.2rem);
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
  padding: 28px 0 48px;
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
  font-size: 21px;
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
  margin: 12px 0 0;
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
  font-size: 12.5px;
  color: #a1a1a6;
}

.migration-list strong {
  font-size: 14px;
  color: #f5f5f7;
  font-weight: 600;
}

/* Flagship Projects */
.projects-section {
  padding: 20px 0 56px;
}

.flagship-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 22px;
}

.flagship-card {
  background: var(--apple-surface);
  border: 1px solid var(--apple-border-strong);
  border-radius: 26px;
  padding: 32px;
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
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  color: var(--apple-blue);
  margin-bottom: 10px;
}

.flagship-card h3 {
  font-size: 22px;
  font-weight: 700;
  line-height: 1.3;
  color: var(--apple-ink);
  margin: 0 0 8px;
  letter-spacing: -0.02em;
}

.flagship-sub {
  font-size: 13.5px;
  font-weight: 600;
  color: var(--apple-ink-secondary);
  margin-bottom: 16px;
}

.metric-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  margin-bottom: 16px;
}

.metric-pill {
  font-size: 12px;
  font-weight: 600;
  color: var(--apple-ink);
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
  padding: 4px 11px;
  border-radius: 99px;
}

.flagship-card p {
  font-size: 14px;
  line-height: 1.68;
  color: var(--apple-ink-secondary);
  margin: 0 0 22px;
  flex: 1;
}

.project-enter {
  font-size: 14.5px;
  font-weight: 600;
  color: var(--apple-blue);
}

/* 5-Module Curriculum */
.curriculum-section {
  padding: 20px 0 44px;
}

.module-block {
  margin-bottom: 34px;
}

.module-head {
  margin-bottom: 14px;
}

.module-head h3 {
  font-size: 18.5px;
  font-weight: 700;
  color: var(--apple-ink);
  margin: 0 0 4px;
  letter-spacing: -0.015em;
}

.module-head p {
  font-size: 14px;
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
  padding: 20px 22px;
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
  font-size: 11.5px;
  font-weight: 700;
  color: var(--apple-blue);
  background: var(--apple-blue-soft);
  padding: 2px 9px;
  border-radius: 99px;
  margin-bottom: 10px;
}

.chapter-card h4 {
  font-size: 16px;
  font-weight: 600;
  color: var(--apple-ink);
  margin: 0 0 6px;
  letter-spacing: -0.01em;
}

.chapter-card p {
  font-size: 13.5px;
  line-height: 1.58;
  color: var(--apple-ink-secondary);
  margin: 0;
}

/* Resource Banner */
.resource-banner {
  margin-top: 16px;
}

.resource-banner-inner {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
  flex-wrap: wrap;
  padding: 30px 34px;
  border-radius: 24px;
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
}

.resource-banner-inner h3 {
  font-size: 20px;
  font-weight: 700;
  color: var(--apple-ink);
  margin: 0 0 6px;
}

.resource-banner-inner p {
  font-size: 14.5px;
  color: var(--apple-ink-secondary);
  margin: 0;
}

@media (max-width: 960px) {
  .pipeline-strip {
    grid-template-columns: repeat(2, 1fr);
  }
  .bento-grid,
  .flagship-grid,
  .chapter-grid {
    grid-template-columns: 1fr;
  }
}

@media (max-width: 560px) {
  .pipeline-strip {
    grid-template-columns: 1fr;
  }
  .hero-section {
    padding: 36px 0 32px;
  }
}
</style>
