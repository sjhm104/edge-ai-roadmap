<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const STORAGE_KEY = 'edge_ai_track_progress_v1'
const totalMilestones = 24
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
  { step: 'MODULE 01', title: '底座与硬件', tech: 'Roofline · C++17', link: '/edge-ai/tutorials/01-env-and-toolchain.html' },
  { step: 'MODULE 02', title: '视觉与检测', tech: 'Tensor · CNN · YOLO', link: '/edge-ai/tutorials/04-tensor-and-memory-layout.html' },
  { step: 'MODULE 03', title: 'Qwen4 架构', tech: 'DeltaNet · QSA · MoE', link: '/edge-ai/tutorials/08-hybrid-linear-attention-deltanet.html' },
  { step: 'MODULE 04', title: '全栈量化', tech: 'INT8/KL · GGUF · AWQ', link: '/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache.html' },
  { step: 'MODULE 05', title: '算子与内核', tech: 'GEMM · AVX2/NEON · Arena', link: '/edge-ai/tutorials/14-im2col-and-gemm-opt.html' },
  { step: 'MODULE 06', title: '引擎与交付', tech: 'libllama · RKNN · 规约', link: '/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload.html' }
]

const modules = [
  {
    name: '模块一 · 工程底座与硬件体系',
    subtitle: '配齐 VMware Ubuntu 24.04.5 LTS 交叉编译环境，建立 Dense 与 MoE 统一带宽瓶颈直觉，夯实 C++17 推理内功',
    items: [
      { num: '01', title: '开发环境搭建与端侧工具链全景', desc: 'VMware Ubuntu 24.04.5 / Conda 3.10 / PyTorch / ONNX / CMake / llama.cpp 零坑配齐。', link: '/edge-ai/tutorials/01-env-and-toolchain.html' },
      { num: '02', title: '端侧异构硬件架构与 Roofline 模型', desc: 'CPU/GPU/NPU 分工与 DRAM 带宽墙，手算卷积与 Qwen4 Prefill/Decode 性能天花板。', link: '/edge-ai/tutorials/02-hardware-and-roofline.html' },
      { num: '03', title: '面向 AI 推理的现代 C++17 核心内功', desc: 'RAII 句柄管理、零拷贝 Move、64B 对齐防伪共享、多线程同步与大核绑定。', link: '/edge-ai/tutorials/03-modern-cpp-for-ai.html' }
    ]
  },
  {
    name: '模块二 · 视觉算子与检测链路',
    subtitle: '打通张量排布与 CNN/YOLOv8 全链路工程细节，为多模态端侧视觉编码与工业感知打底',
    items: [
      { num: '04', title: '张量内存布局与 C++ Tensor 底层实现', desc: 'Stride 寻址、NCHW/NHWC/NC4HW4 缓存局部性实测与零拷贝视图类实现。', link: '/edge-ai/tutorials/04-tensor-and-memory-layout.html' },
      { num: '05', title: 'CNN 经典算子逐层拆解（Conv / BN / Pool）', desc: '标准与 Depthwise 卷积公式、残差 Add、推理态 BN 与数值稳定 Softmax。', link: '/edge-ai/tutorials/05-cnn-operators-math.html' },
      { num: '06', title: '目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS', desc: 'NV12/RGB 色彩格式、保比例 Letterbox 逆映射、16-bin DFL 解码与 Class-Aware NMS。', link: '/edge-ai/tutorials/06-vision-yolo-pipeline.html' }
    ]
  },
  {
    name: '模块三 · Qwen4 与现代小模型架构演进',
    subtitle: '聚焦 2026 Qwen4-35B-A3B 混合线性注意力、稀疏 MoE、20.5B PLE 静态查表与 MTP 投机解码',
    items: [
      { num: '07', title: 'Transformer 与端侧大模型算子全景', desc: 'RMSNorm、RoPE 旋转编码、GQA 注意力、SwiGLU 与经典 KV Cache 显存账本。', link: '/edge-ai/tutorials/07-transformer-and-slm-math.html' },
      { num: '08', title: '混合线性注意力：Gated DeltaNet 与 QSA', desc: '拆解 Qwen4 3:1 混合层、固定大小循环状态 vs QSA 稀疏 KV Cache 及 C++ 模拟。', link: '/edge-ai/tutorials/08-hybrid-linear-attention-deltanet.html' },
      { num: '09', title: '稀疏 MoE、PLE/Engram 查表、多模态与 MTP', desc: '总参定容量 vs 激活参定速度、20.5B N-Gram 懒加载查表、Gated Residuals 与 MTP。', link: '/edge-ai/tutorials/09-moe-engram-multimodal-mtp.html' }
    ]
  },
  {
    name: '模块四 · 计算图与全栈量化深水区',
    subtitle: '打通从 W8A8 定点移位到端侧大模型 GGUF K-Quants / imatrix / AWQ / KV 量化',
    items: [
      { num: '10', title: 'ONNX 图机制、导出排坑与手工手术', desc: 'Protobuf 结构、Conv+BN 离线融合数学推导与算子尾部无损截断。', link: '/edge-ai/tutorials/10-onnx-and-graph-surgery.html' },
      { num: '11', title: '模型量化原理：定点算术与校准算法', desc: '对称/非对称量化、NPU 定点移位重缩放、Per-Channel 与手写 KL 散度校准。', link: '/edge-ai/tutorials/11-quantization-principles.html' },
      { num: '12', title: '量化掉点诊断、混合精度与 INT4 分组量化', desc: '掉点五步急救 SOP、逐层余弦/SQNR 定位源头雪崩层与 QAT 微调流程。', link: '/edge-ai/tutorials/12-quantization-rescue-and-int4.html' },
      { num: '13', title: '大模型极低比特量化：GGUF、imatrix、AWQ 与 KV', desc: '剖析 GGUF 二进制头、Q4_K 超块结构、MoE 敏感层 imatrix 保护与 KV Cache 量化。', link: '/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache.html' }
    ]
  },
  {
    name: '模块五 · 底层算子与推理引擎内核',
    subtitle: '所有推理引擎共用的硬核内功：直接赋能 EdgeLLM-Runtime Pro 手写 AVX2/NEON Q4 微内核',
    items: [
      { num: '14', title: '矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM', desc: '从朴素 IJK 到 IKJ、L1/L2 Cache Tiling、PackB 与寄存器微核演进。', link: '/edge-ai/tutorials/14-im2col-and-gemm-opt.html' },
      { num: '15', title: 'SIMD 向量化：ARM NEON 与 x86 AVX2 双平台', desc: '双平台条件编译实战：向量化图像归一化、FMA 点积与 ARMv8.2 INT8 DotProd。', link: '/edge-ai/tutorials/15-simd-neon-and-avx2.html' },
      { num: '16', title: '推理引擎内核：DAG 调度与静态内存规划', desc: '算子注册工厂、Kahn 拓扑排序与生灭区间染色 Arena 内存池（省 70%+）。', link: '/edge-ai/tutorials/16-engine-internals-memory-plan.html' },
      { num: '17', title: 'CUDA GPU 异构编程入门（车载 Orin 必备）', desc: 'Grid/Block/Warp、全局内存合并访问、Shared Memory 分块 GEMM 与异步流。', link: '/edge-ai/tutorials/17-cuda-fundamentals.html' }
    ]
  },
  {
    name: '模块六 · 工业引擎、Qwen4 部署与交付',
    subtitle: '将模型运行封装为低延迟、可审计、可压测的 C++17 工业服务与设备控制网关',
    items: [
      { num: '18', title: '视觉推理引擎：ORT、NCNN 与 TensorRT', desc: '共享权重 vs 线程独占 Context 铁律、IInferBackend 接口与 RAII 封装。', link: '/edge-ai/tutorials/18-ort-ncnn-tensorrt.html' },
      { num: '19', title: '国产 NPU 架构与 RK3588 RKNN 零拷贝', desc: '两段式编译范式、DMA-BUF 零拷贝 C++ API、RGA 硬件预处理与 CPU 回退排查。', link: '/edge-ai/tutorials/19-npu-rknn-zero-copy.html' },
      { num: '20', title: 'llama.cpp 原生 C/C++ API 与 MoE 卸载调优', desc: 'libllama 完整生命周期、大核绑核、Qwen4 --lazy-mode auto 懒加载与 llama-bench。', link: '/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload.html' },
      { num: '21', title: '跨端 LLM 引擎：ExecuTorch、MNN-LLM、LiteRT-LM 与 RKLLM', desc: '2026 六大端侧 LLM 运行时横评、混合架构兼容性清单与芯片选型决策树。', link: '/edge-ai/tutorials/21-cross-platform-llm-engines.html' },
      { num: '22', title: '端侧 LLM 工程优化：Prefix Cache、Thinking、MTP 与 GBNF', desc: '混合状态快照陷阱、动态思考强度流式分离、MTP 投机解码与 100% 合法 JSON 工具调用。', link: '/edge-ai/tutorials/22-llm-runtime-opt-and-tooling.html' },
      { num: '23', title: '高吞吐并发流水线、工业规约与 Profiling', desc: '预分配对象池、三级保序流水线、0x68/CRC16 TCP 规约栈、perf 与 Perfetto。', link: '/edge-ai/tutorials/23-pipeline-protocol-profiling.html' },
      { num: '24', title: '现代 CMake、交叉编译、ASan 与工业交付', desc: '多后端 Target 级 CMake、aarch64 工具链、RPATH 自包含、ASan 与热稳态守护。', link: '/edge-ai/tutorials/24-cmake-cross-compile-delivery.html' }
    ]
  }
]
</script>

<template>
  <div class="subsite-home">
    <section class="hero-section">
      <div class="hero-eyebrow">
        <span class="pulse-dot"></span>
        <span>Edge AI Sub-Site · 24 章严密体系 × 1 个融合旗舰项目</span>
      </div>

      <h1 class="hero-title">
        聚焦 Qwen4 混合架构，<br />
        <span class="gradient-headline">用 C++ 掌控每一字节算力。</span>
      </h1>

      <p class="hero-subtitle">
        拒绝碎片化凑项目。用 24 章硬核教程严丝合缝支撑唯一融合旗舰 <strong>EdgeLLM-Runtime Pro</strong>——集 <strong>Qwen4 精算与 <code>libllama</code> 引擎</strong>、<strong>纯手写 AVX2/NEON Q4 微内核与 Arena 内存池</strong>、<strong>Thinking/GBNF 工具调用</strong> 与 <strong><code>0x68</code>/CRC16 工业网关</strong>于一体。
      </p>

      <div class="hero-actions">
        <a :href="withBase('/edge-ai/project/')" class="btn-apple-primary">
          进入 EdgeLLM-Runtime Pro →
        </a>
        <a :href="withBase('/edge-ai/roadmap/')" class="btn-apple-secondary">
          查看 24 周路线与打卡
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
            <span class="bento-tag">24-WEEK ROADMAP · 独立本地进度</span>
            <h3>端侧 AI 24 周通关追踪</h3>
            <p>
              按周拆解 24 个验收里程碑，覆盖 Roofline、C++17、Qwen4 架构、全栈量化、手写 SIMD 微内核与层级 B 运行时交付。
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
              <a :href="withBase('/edge-ai/roadmap/')">打开 24 周打卡清单 →</a>
              <a :href="withBase('/edge-ai/roadmap/interview-guide.html')">本科突围与 Q1–Q20 真题 →</a>
            </div>
          </div>
        </div>

        <div class="bento-card bento-titanium">
          <span class="bento-tag">QWEN4 ARCHITECTURE (DEC 2026)</span>
          <h3>为什么以 Qwen4 作为新主线？</h3>
          <ul class="migration-list">
            <li>
              <span>10 × (3×Gated DeltaNet + 1×QSA)</span>
              <strong>→ 固定尺寸循环状态 + 块级稀疏 KV 双轨缓存</strong>
            </li>
            <li>
              <span>256 路由专家 Top-8 + 1 共享专家（~3.8B 激活）</span>
              <strong>→ 总参定容量，激活参定 Decode 速度</strong>
            </li>
            <li>
              <span>~20.5B PLE / Engram N-Gram 静态查表</span>
              <strong>→ <code>--lazy-mode auto</code> SSD <code>mmap</code> 懒加载省显存</strong>
            </li>
            <li>
              <span>原生多模态 + MTP 投机解码头</span>
              <strong>→ <code>--spec-type draft-mtp</code> 突破带宽墙</strong>
            </li>
          </ul>
        </div>
      </div>
    </section>

    <!-- Single Flagship Project Spotlight -->
    <section class="flagship-spotlight">
      <a :href="withBase('/edge-ai/project/')" class="spotlight-card">
        <div class="spotlight-left">
          <span class="project-badge">SOLE FLAGSHIP PROJECT · 6 篇零省略全源码</span>
          <h2>EdgeLLM-Runtime Pro</h2>
          <p class="spotlight-sub">Qwen4-First 端侧大模型 C++ 引擎 × 手写 SIMD INT4 微内核 × 0x68 工业控制网关</p>
          <p class="spotlight-desc">
            不再分散精力写三个浅项目！把「手写推理内核（<code>Q4_0/Q4_K</code> AVX2/NEON + Arena）」、「现代 <code>libllama</code> 层级 B 引擎（Qwen4 懒加载 + 混合状态快照 + Thinking + GBNF）」与「电力通信背景杀手锏（<code>0x68</code>/CRC16 网关）」融铸为 1 个简历王牌。8 GB VMware 虚拟机即可 100% 跑通微内核与协议闭环！
          </p>
          <div class="metric-pills">
            <span class="metric-pill">Qwen4 内存与 TPS 精算器</span>
            <span class="metric-pill">AVX2 / NEON Q4 微内核</span>
            <span class="metric-pill">DeltaNet + QSA 前缀快照</span>
            <span class="metric-pill">GBNF + 0x68/CRC16 网关</span>
          </div>
          <span class="project-enter">进入 6 篇完整工程手册 →</span>
        </div>
      </a>
    </section>

    <!-- 24 Chapters -->
    <section class="curriculum-section">
      <div class="section-header">
        <span class="section-eyebrow">24-Chapter Systematic Curriculum</span>
        <h2>六大模块 · 24 章端侧 AI 完整教程</h2>
        <p>每一章都精准服务于理解 2026 Qwen4 架构与完成 <code>EdgeLLM-Runtime Pro</code>。</p>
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
          <span class="bento-tag">EDGE AI ECOSYSTEM DIRECTORY</span>
          <h3>端侧 AI 权威开源仓库、芯片原厂 SDK 与公开神课</h3>
          <p>一站式检索 llama.cpp / ExecuTorch / MNN-LLM / LiteRT-LM / RKLLM / TensorRT / MIT 6.5940 与 Godbolt 等 65 项资源。</p>
        </div>
        <a :href="withBase('/edge-ai/resources/')" class="btn-apple-primary">打开端侧 AI 资源库 →</a>
      </div>
    </section>
  </div>
</template>

<style scoped>
.subsite-home { max-width: 1180px; margin: 0 auto; padding: 24px 24px 88px; }
.hero-section { text-align: center; padding: 48px 0 42px; }
.hero-eyebrow { display: inline-flex; align-items: center; gap: 8px; padding: 6px 16px; border-radius: 980px; background: var(--apple-surface-secondary); border: 1px solid var(--apple-border); font-size: 13px; font-weight: 500; color: var(--apple-ink-secondary); margin-bottom: 22px; }
.pulse-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--apple-blue); box-shadow: 0 0 0 4px var(--apple-blue-soft); }
.hero-title { font-size: clamp(2.2rem, 5vw, 3.9rem); font-weight: 700; letter-spacing: -0.036em; line-height: 1.12; color: var(--apple-ink); margin: 0 auto 20px; }
.gradient-headline { background: linear-gradient(135deg, #0071e3 0%, #5e5ce6 100%); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.dark .gradient-headline { background: linear-gradient(135deg, #2997ff 0%, #7d7aff 100%); -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }
.hero-subtitle { max-width: 760px; margin: 0 auto 30px; font-size: clamp(0.98rem, 1.4vw, 1.12rem); line-height: 1.68; color: var(--apple-ink-secondary); }
.hero-actions { display: flex; justify-content: center; flex-wrap: wrap; gap: 14px; margin-bottom: 44px; }
.btn-apple-primary { display: inline-flex; align-items: center; justify-content: center; padding: 13px 28px; border-radius: 980px; background: var(--apple-blue); color: #fff !important; font-size: 15px; font-weight: 600; text-decoration: none !important; box-shadow: 0 8px 22px rgba(0, 113, 227, 0.24); transition: transform 0.2s ease, background-color 0.2s ease; white-space: nowrap; }
.btn-apple-primary:hover { background: var(--apple-blue-hover); transform: translateY(-1px); }
.btn-apple-secondary { display: inline-flex; align-items: center; justify-content: center; padding: 13px 26px; border-radius: 980px; background: var(--apple-surface); color: var(--apple-ink) !important; border: 1px solid var(--apple-border-strong); font-size: 15px; font-weight: 500; text-decoration: none !important; transition: all 0.2s ease; }
.btn-apple-secondary:hover { border-color: var(--apple-blue); color: var(--apple-blue) !important; transform: translateY(-1px); }
.pipeline-strip { display: grid; grid-template-columns: repeat(6, 1fr); gap: 10px; text-align: left; }
.pipeline-node { display: flex; flex-direction: column; gap: 4px; padding: 15px 16px; border-radius: 16px; background: var(--apple-surface); border: 1px solid var(--apple-border); text-decoration: none !important; box-shadow: var(--apple-shadow-sm); transition: transform 0.2s ease, border-color 0.2s ease; }
.pipeline-node:hover { transform: translateY(-2px); border-color: var(--apple-blue); }
.node-step { font-size: 10px; font-weight: 700; letter-spacing: 0.06em; color: var(--apple-blue); }
.node-title { font-size: 13.5px; font-weight: 600; color: var(--apple-ink); }
.node-tech { font-size: 11.2px; color: var(--apple-ink-tertiary); }
.bento-section { padding: 16px 0 32px; }
.bento-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; }
.bento-card { background: var(--apple-surface); border: 1px solid var(--apple-border); border-radius: 24px; padding: 28px 30px; box-shadow: var(--apple-shadow-sm); display: flex; flex-direction: column; justify-content: space-between; }
.bento-titanium { background: linear-gradient(160deg, #1d1d1f 0%, #121214 100%); color: #f5f5f7; border-color: rgba(255, 255, 255, 0.12); }
.bento-titanium h3 { color: #f5f5f7 !important; }
.bento-titanium .bento-tag { color: #2997ff; }
.bento-tag { font-size: 11.5px; font-weight: 700; letter-spacing: 0.06em; color: var(--apple-blue); margin-bottom: 10px; display: inline-block; }
.bento-card h3 { font-size: 20px; font-weight: 700; color: var(--apple-ink); margin: 0 0 10px; }
.bento-card p { font-size: 14px; line-height: 1.65; color: var(--apple-ink-secondary); margin: 0 0 18px; }
.progress-widget { background: var(--apple-surface-secondary); border-radius: 16px; padding: 18px 20px; }
.progress-meta { display: flex; justify-content: space-between; font-size: 13.5px; margin-bottom: 10px; color: var(--apple-ink-secondary); }
.progress-meta strong { color: var(--apple-ink); }
.progress-track { height: 8px; border-radius: 99px; background: var(--apple-surface-tertiary); overflow: hidden; margin-bottom: 14px; }
.progress-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #0071e3, #5e5ce6); transition: width 0.4s ease; }
.bento-links { display: flex; flex-wrap: wrap; gap: 18px; font-size: 13.5px; font-weight: 600; }
.bento-links a { color: var(--apple-blue) !important; text-decoration: none !important; }
.migration-list { list-style: none; padding: 0; margin: 10px 0 0; display: flex; flex-direction: column; gap: 11px; }
.migration-list li { display: flex; flex-direction: column; gap: 2px; padding-bottom: 9px; border-bottom: 1px solid rgba(255, 255, 255, 0.1); }
.migration-list li:last-child { border-bottom: none; padding-bottom: 0; }
.migration-list span { font-size: 12px; color: #a1a1a6; }
.migration-list strong { font-size: 13.5px; color: #f5f5f7; font-weight: 600; }
.migration-list code { background: rgba(255, 255, 255, 0.12); color: #fff; border: none; }
.flagship-spotlight { padding: 12px 0 46px; }
.spotlight-card { display: block; padding: 34px 36px; border-radius: 26px; background: var(--apple-surface); border: 1.5px solid rgba(0, 113, 227, 0.35); box-shadow: var(--apple-shadow-md); text-decoration: none !important; transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease; }
.spotlight-card:hover { transform: translateY(-4px); border-color: var(--apple-blue); box-shadow: var(--apple-shadow-lg); }
.project-badge { display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.06em; color: var(--apple-blue); background: var(--apple-blue-soft); padding: 4px 12px; border-radius: 99px; margin-bottom: 12px; }
.spotlight-card h2 { font-size: clamp(1.6rem, 2.8vw, 2.2rem); font-weight: 700; color: var(--apple-ink); margin: 0 0 6px; border: none; padding: 0; }
.spotlight-sub { font-size: 14.5px; font-weight: 600; color: var(--apple-blue); margin: 0 0 12px; }
.spotlight-desc { font-size: 14.5px; line-height: 1.7; color: var(--apple-ink-secondary); margin: 0 0 18px; max-width: 900px; }
.metric-pills { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 18px; }
.metric-pill { font-size: 12px; font-weight: 600; color: var(--apple-ink); background: var(--apple-surface-secondary); border: 1px solid var(--apple-border); padding: 4px 12px; border-radius: 99px; }
.project-enter { font-size: 14.5px; font-weight: 600; color: var(--apple-blue); }
.section-header { margin-bottom: 24px; }
.section-eyebrow { display: block; font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: var(--apple-blue); margin-bottom: 8px; }
.section-header h2 { font-size: clamp(1.5rem, 2.8vw, 2.05rem); font-weight: 700; color: var(--apple-ink); margin: 0 0 8px; border: none; padding: 0; }
.section-header p { font-size: 15px; color: var(--apple-ink-secondary); margin: 0; }
.module-block { margin-bottom: 30px; }
.module-head { margin-bottom: 14px; }
.module-head h3 { font-size: 17.5px; font-weight: 700; color: var(--apple-ink); margin: 0 0 4px; }
.module-head p { font-size: 13.5px; color: var(--apple-ink-secondary); margin: 0; }
.chapter-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; }
.chapter-card { background: var(--apple-surface); border: 1px solid var(--apple-border); border-radius: 18px; padding: 18px 22px; text-decoration: none !important; box-shadow: var(--apple-shadow-sm); transition: transform 0.2s ease, border-color 0.2s ease; }
.chapter-card:hover { transform: translateY(-2px); border-color: var(--apple-blue); }
.chapter-num { display: inline-block; font-family: var(--vp-font-family-mono); font-size: 11px; font-weight: 700; color: var(--apple-blue); background: var(--apple-blue-soft); padding: 2px 9px; border-radius: 99px; margin-bottom: 8px; }
.chapter-card h4 { font-size: 15px; font-weight: 600; color: var(--apple-ink); margin: 0 0 6px; }
.chapter-card p { font-size: 13px; line-height: 1.56; color: var(--apple-ink-secondary); margin: 0; }
.resource-banner-inner { display: flex; align-items: center; justify-content: space-between; gap: 24px; flex-wrap: wrap; padding: 28px 32px; border-radius: 24px; background: var(--apple-surface-secondary); border: 1px solid var(--apple-border); }
.resource-banner-inner h3 { font-size: 19px; font-weight: 700; color: var(--apple-ink); margin: 0 0 6px; }
.resource-banner-inner p { font-size: 14px; color: var(--apple-ink-secondary); margin: 0; }
@media (max-width: 1020px) { .pipeline-strip { grid-template-columns: repeat(3, 1fr); } }
@media (max-width: 820px) { .bento-grid, .chapter-grid { grid-template-columns: 1fr; } }
@media (max-width: 560px) { .pipeline-strip { grid-template-columns: 1fr; } .spotlight-card { padding: 24px; } }
</style>
