<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

const EDGE_KEY = 'edge_ai_track_progress_v1'
const EMBODIED_KEY = 'embodied_track_progress_v1'
const edgeTotal = 24
const embodiedTotal = 15

const edgeDone = ref(0)
const embodiedDone = ref(0)

onMounted(() => {
  try {
    const rawEdge = localStorage.getItem(EDGE_KEY)
    if (rawEdge) {
      const arr = JSON.parse(rawEdge)
      if (Array.isArray(arr)) edgeDone.value = Math.min(edgeTotal, arr.length)
    }
    const rawEmb = localStorage.getItem(EMBODIED_KEY)
    if (rawEmb) {
      const arr = JSON.parse(rawEmb)
      if (Array.isArray(arr)) embodiedDone.value = Math.min(embodiedTotal, arr.length)
    }
  } catch {}
})

const edgePercent = computed(() => Math.round((edgeDone.value / edgeTotal) * 100))
const embodiedPercent = computed(() => Math.round((embodiedDone.value / embodiedTotal) * 100))
</script>

<template>
  <div class="portal-home">
    <!-- Hero -->
    <section class="portal-hero">
      <div class="portal-eyebrow">
        <span class="pulse-dot"></span>
        <span>VMware Ubuntu 24.04.5 LTS · ROS 2 Jazzy · Qwen4-First</span>
      </div>

      <h1 class="portal-title">
        选择你的技术分站，<br />
        <span class="gradient-headline">专注打透一条硬核主线。</span>
      </h1>

      <p class="portal-subtitle">
        两个完全独立的专业学习空间——各自拥有专属教程体系、独立路线与打卡进度、高频面试题库、权威资源库，以及<strong>唯一一个零省略、工业级全源码旗舰项目</strong>。
      </p>
    </section>

    <!-- Two Giant Track Entry Cards -->
    <section class="portal-cards">
      <!-- Track 1: Edge AI -->
      <a :href="withBase('/edge-ai/')" class="track-card track-edge">
        <div class="track-top">
          <span class="track-pill pill-edge">SUB-SITE 01 · 端侧 AI 部署</span>
          <span class="track-arrow">进入分站 →</span>
        </div>

        <h2>端侧 AI 部署分站</h2>
        <p class="track-lead">
          以 <strong>Qwen4</strong> 混合注意力 / 稀疏 MoE 架构为核心，打通量化压缩、手写 AVX2/NEON INT4 微内核、<code>libllama</code> 层级 B 引擎与工业设备控制规约网关。
        </p>

        <div class="track-specs">
          <div class="spec-item">
            <span class="spec-num">24</span>
            <span class="spec-label">章完整教程</span>
          </div>
          <div class="spec-item">
            <span class="spec-num">1</span>
            <span class="spec-label">个融合旗舰项目</span>
          </div>
          <div class="spec-item">
            <span class="spec-num">65</span>
            <span class="spec-label">项权威资源</span>
          </div>
        </div>

        <div class="flagship-preview">
          <span class="fp-tag">FLAGSHIP PROJECT</span>
          <strong>EdgeLLM-Runtime Pro</strong>
          <span>Qwen4-35B-A3B 精算 + 手写 Q4 微内核 + <code>0x68</code>/CRC16 网关</span>
        </div>

        <div class="mini-progress">
          <div class="mp-meta">
            <span>端侧 AI 学习进度</span>
            <strong>{{ edgeDone }} / {{ edgeTotal }} ({{ edgePercent }}%)</strong>
          </div>
          <div class="mp-track">
            <div class="mp-fill fill-edge" :style="{ width: edgePercent + '%' }"></div>
          </div>
        </div>
      </a>

      <!-- Track 2: Embodied AI -->
      <a :href="withBase('/embodied/')" class="track-card track-embodied">
        <div class="track-top">
          <span class="track-pill pill-embodied">SUB-SITE 02 · 机器人与具身智能</span>
          <span class="track-arrow">进入分站 →</span>
        </div>

        <h2>机器人与具身智能分站</h2>
        <p class="track-lead">
          复用 C++/ONNX/量化底座，专注 <strong>ROS 2 Jazzy</strong>、<code>SocketCAN</code> 实时闭环、<code>ros2_control</code>、Pinocchio 动力学、SLAM/Nav2、纯 CPU <code>MuJoCo</code> 与双系统 VLA 部署。
        </p>

        <div class="track-specs">
          <div class="spec-item">
            <span class="spec-num">15</span>
            <span class="spec-label">章精炼进阶教程</span>
          </div>
          <div class="spec-item">
            <span class="spec-num">1</span>
            <span class="spec-label">个全栈旗舰项目</span>
          </div>
          <div class="spec-item">
            <span class="spec-num">24</span>
            <span class="spec-label">项权威资源</span>
          </div>
        </div>

        <div class="flagship-preview fp-embodied">
          <span class="fp-tag tag-embodied">FLAGSHIP PROJECT</span>
          <strong>EmbodiedCtrl-VLA Pro</strong>
          <span>MuJoCo 6-DOF + MIT CAN + DLS-IK + 混合精度 VLA + 黑匣子</span>
        </div>

        <div class="mini-progress">
          <div class="mp-meta">
            <span>具身控制学习进度</span>
            <strong>{{ embodiedDone }} / {{ embodiedTotal }} ({{ embodiedPercent }}%)</strong>
          </div>
          <div class="mp-track">
            <div class="mp-fill fill-embodied" :style="{ width: embodiedPercent + '%' }"></div>
          </div>
        </div>
      </a>
    </section>

    <!-- Bottom Strip -->
    <section class="portal-footer-strip">
      <div class="strip-item">
        <span class="strip-tag">ENVIRONMENT</span>
        <strong>VMware Ubuntu 24.04.5 LTS</strong>
        <p>两套分站均以纯 CPU / AVX2 + <code>vcan0</code> + <code>MuJoCo</code> 零 GPU 门槛设计，配合 Conda Python 3.10 与 GCC 13。</p>
      </div>
      <div class="strip-item">
        <span class="strip-tag">AI TUTOR READY</span>
        <strong><code>AGENTS.md</code> + <code>PROGRESS.md</code></strong>
        <p>在仓库根目录启动任意编程 Agent，即可基于你的真实打卡记录在两个分站间无缝接力答疑与排障。</p>
      </div>
      <div class="strip-item">
        <span class="strip-tag">RECOMMENDED ORDER</span>
        <strong>先稳底座，再攻具身控制</strong>
        <p>推荐先完成端侧 AI 的 C++17 / ONNX / 量化核心章节，再切入机器人与具身智能分站，形成稀缺复合壁垒。</p>
      </div>
    </section>
  </div>
</template>

<style scoped>
.portal-home {
  max-width: 1160px;
  margin: 0 auto;
  padding: 40px 24px 96px;
}

.portal-hero {
  text-align: center;
  padding: 36px 0 44px;
}

.portal-eyebrow {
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
  margin-bottom: 22px;
}

.pulse-dot {
  width: 8px;
  height: 8px;
  border-radius: 50%;
  background: var(--apple-blue);
  box-shadow: 0 0 0 4px var(--apple-blue-soft);
}

.portal-title {
  font-size: clamp(2.4rem, 5.2vw, 4.1rem);
  font-weight: 700;
  letter-spacing: -0.036em;
  line-height: 1.12;
  color: var(--apple-ink);
  margin: 0 auto 20px;
}

.gradient-headline {
  background: linear-gradient(135deg, #0071e3 0%, #5e5ce6 50%, #00c7be 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}

.dark .gradient-headline {
  background: linear-gradient(135deg, #2997ff 0%, #7d7aff 50%, #30d158 100%);
  -webkit-background-clip: text;
  background-clip: text;
  -webkit-text-fill-color: transparent;
}

.portal-subtitle {
  max-width: 720px;
  margin: 0 auto;
  font-size: clamp(1rem, 1.45vw, 1.14rem);
  line-height: 1.68;
  color: var(--apple-ink-secondary);
}

.portal-cards {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 24px;
  margin-bottom: 36px;
}

.track-card {
  display: flex;
  flex-direction: column;
  padding: 34px 32px;
  border-radius: 28px;
  background: var(--apple-surface);
  border: 1px solid var(--apple-border-strong);
  box-shadow: var(--apple-shadow-md);
  text-decoration: none !important;
  transition: transform 0.26s ease, border-color 0.26s ease, box-shadow 0.26s ease;
  position: relative;
  overflow: hidden;
}

.track-card::before {
  content: '';
  position: absolute;
  inset: 0 0 auto 0;
  height: 4px;
  opacity: 0.9;
}

.track-edge::before {
  background: linear-gradient(90deg, #0071e3, #5e5ce6);
}

.track-embodied::before {
  background: linear-gradient(90deg, #00a896, #30d158);
}

.track-card:hover {
  transform: translateY(-5px);
  box-shadow: var(--apple-shadow-lg);
}

.track-edge:hover {
  border-color: var(--apple-blue);
}

.track-embodied:hover {
  border-color: #00a896;
}

.track-top {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
  margin-bottom: 18px;
}

.track-pill {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.05em;
  padding: 5px 12px;
  border-radius: 99px;
}

.pill-edge {
  color: var(--apple-blue);
  background: var(--apple-blue-soft);
}

.pill-embodied {
  color: #00897b;
  background: rgba(0, 168, 150, 0.12);
}

.dark .pill-embodied {
  color: #30d158;
  background: rgba(48, 209, 88, 0.15);
}

.track-arrow {
  font-size: 14px;
  font-weight: 600;
  color: var(--apple-ink-secondary);
  transition: transform 0.2s ease, color 0.2s ease;
}

.track-card:hover .track-arrow {
  transform: translateX(3px);
  color: var(--apple-ink);
}

.track-card h2 {
  font-size: clamp(1.55rem, 2.5vw, 2rem);
  font-weight: 700;
  letter-spacing: -0.028em;
  color: var(--apple-ink);
  margin: 0 0 12px;
  border: none;
  padding: 0;
}

.track-lead {
  font-size: 15px;
  line-height: 1.66;
  color: var(--apple-ink-secondary);
  margin: 0 0 24px;
  flex: 1;
}

.track-specs {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 12px;
  padding: 16px 0;
  border-top: 1px solid var(--apple-border);
  border-bottom: 1px solid var(--apple-border);
  margin-bottom: 20px;
}

.spec-item {
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.spec-num {
  font-size: 26px;
  font-weight: 700;
  letter-spacing: -0.03em;
  color: var(--apple-ink);
}

.spec-label {
  font-size: 12px;
  color: var(--apple-ink-tertiary);
}

.flagship-preview {
  display: flex;
  flex-direction: column;
  gap: 3px;
  padding: 14px 16px;
  border-radius: 16px;
  background: var(--apple-surface-secondary);
  margin-bottom: 18px;
}

.fp-tag {
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--apple-blue);
}

.tag-embodied {
  color: #00897b;
}

.dark .tag-embodied {
  color: #30d158;
}

.flagship-preview strong {
  font-size: 16px;
  color: var(--apple-ink);
}

.flagship-preview span:last-child {
  font-size: 12.5px;
  color: var(--apple-ink-secondary);
}

.mini-progress .mp-meta {
  display: flex;
  justify-content: space-between;
  font-size: 12.5px;
  color: var(--apple-ink-secondary);
  margin-bottom: 8px;
}

.mini-progress .mp-meta strong {
  color: var(--apple-ink);
}

.mp-track {
  height: 7px;
  border-radius: 99px;
  background: var(--apple-surface-tertiary);
  overflow: hidden;
}

.mp-fill {
  height: 100%;
  border-radius: 99px;
  transition: width 0.4s ease;
}

.fill-edge {
  background: linear-gradient(90deg, #0071e3, #5e5ce6);
}

.fill-embodied {
  background: linear-gradient(90deg, #00a896, #30d158);
}

.portal-footer-strip {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 16px;
}

.strip-item {
  padding: 20px 22px;
  border-radius: 20px;
  background: var(--apple-surface-secondary);
  border: 1px solid var(--apple-border);
}

.strip-tag {
  display: block;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--apple-ink-tertiary);
  margin-bottom: 6px;
}

.strip-item strong {
  display: block;
  font-size: 14.5px;
  color: var(--apple-ink);
  margin-bottom: 6px;
}

.strip-item p {
  font-size: 13px;
  line-height: 1.56;
  color: var(--apple-ink-secondary);
  margin: 0;
}

@media (max-width: 900px) {
  .portal-cards {
    grid-template-columns: 1fr;
  }
  .portal-footer-strip {
    grid-template-columns: 1fr;
  }
}
</style>
