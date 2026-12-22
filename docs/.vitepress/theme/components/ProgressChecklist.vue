<script setup lang="ts">
import { ref, computed, onMounted } from 'vue'
import { withBase } from 'vitepress'

interface MilestoneItem {
  id: string
  week: string
  phase: string
  title: string
  deliverable: string
  link?: string
}

const STORAGE_KEY = 'edge_ai_studio_progress_v3'

const milestones: MilestoneItem[] = [
  { id: 'w01', week: 'Week 01', phase: '模块一 · 共同底座', title: 'CH01-02：VMware Ubuntu/WSL2/CMake 环境与 Roofline 带宽账本', deliverable: '跑通算术强度计算器，算清 Dense 与 MoE 带宽拐点', link: '/tutorials/01-env-and-toolchain.html' },
  { id: 'w02', week: 'Week 02', phase: '模块一 · 共同底座', title: 'CH03：面向 AI 推理的现代 C++17 核心内功', deliverable: '掌握 RAII 句柄封装、64B 对齐防伪共享与大核绑核', link: '/tutorials/03-modern-cpp-for-ai.html' },
  { id: 'w03', week: 'Week 03', phase: '模块二 · 视觉链路', title: 'CH04-05：张量内存布局与 CNN 经典算子逐层拆解', deliverable: '手写对齐 Tensor 与 NCHW/NHWC/NC4HW4 互转基准', link: '/tutorials/04-tensor-and-memory-layout.html' },
  { id: 'w04', week: 'Week 04', phase: '模块二 · 视觉链路', title: 'CH06：目标检测全链路（YOLOv8 / Letterbox / DFL / NMS）', deliverable: '独立用 C++ 写出保比例逆映射与 Class-Aware NMS', link: '/tutorials/06-vision-yolo-pipeline.html' },
  { id: 'w05', week: 'Week 05', phase: '模块三 · 2026 小模型架构', title: 'CH07：Transformer 与端侧小模型经典算子全景', deliverable: '手写 RMSNorm / RoPE / GQA / KV Cache 显存账本', link: '/tutorials/07-transformer-and-slm-math.html' },
  { id: 'w06', week: 'Week 06', phase: '模块三 · 2026 小模型架构', title: 'CH08：混合线性注意力（Gated DeltaNet 与 QSA）', deliverable: '跑通循环状态与稀疏 KV 双轨内存计算及 C++ 模拟', link: '/tutorials/08-hybrid-linear-attention-deltanet.html' },
  { id: 'w07', week: 'Week 07', phase: '模块三 · 2026 小模型架构', title: 'CH09：稀疏 MoE、PLE/Engram 查表、原生多模态与 MTP', deliverable: '彻底分清 Qwen4-35B-A3B / Mistral-5-Nano 总参与激活参', link: '/tutorials/09-moe-engram-multimodal-mtp.html' },
  { id: 'w08', week: 'Week 08', phase: '模块四 · 图与全栈量化', title: 'CH10：ONNX 图机制、Conv+BN 融合与尾部截断手术', deliverable: '导出截断版 YOLOv8n ONNX 并在 Netron 验收 6 输出头', link: '/tutorials/10-onnx-and-graph-surgery.html' },
  { id: 'w09', week: 'Week 09', phase: '模块四 · 图与全栈量化', title: 'CH11-12：INT8 定点移位、KL 校准与逐层掉点急救 SOP', deliverable: '完成 EdgeVision-GW Step 1：自动化混合精度救回掉点', link: '/projects/edgevision-gw/step1-model-and-quant.html' },
  { id: 'w10', week: 'Week 10', phase: '模块四 · 图与全栈量化', title: 'CH13：大模型极低比特量化（GGUF / imatrix / AWQ / KV）', deliverable: '跑通 GGUF 头解析与 Q4_0/Q8_0 反量化点积误差校验', link: '/tutorials/13-llm-quant-gguf-awq-kvcache.html' },
  { id: 'w11', week: 'Week 11', phase: '模块五 · 底层加速内核', title: 'CH14：Im2Col 与四代进化 Cache 分块 SGEMM 优化', deliverable: '在本地 PC 实测分块 GEMM 较朴素循环提速 10 倍以上', link: '/tutorials/14-im2col-and-gemm-opt.html' },
  { id: 'w12', week: 'Week 12', phase: '模块五 · 底层加速内核', title: 'CH15：双平台 SIMD（x86 AVX2 & ARM NEON / DotProd）', deliverable: '手写 RGB 归一化与 4 路展开 FMA 点积并上 Godbolt 验汇编', link: '/tutorials/15-simd-neon-and-avx2.html' },
  { id: 'w13', week: 'Week 13', phase: '模块五 · 底层加速内核', title: 'CH16-17：DAG Kahn 拓扑、Arena 内存规划与 CUDA 入门', deliverable: '实现张量活跃区间染色复用，峰值内存压缩 70%+', link: '/tutorials/16-engine-internals-memory-plan.html' },
  { id: 'w14', week: 'Week 14', phase: '项目二 · MiniInfer', title: 'MiniInfer Step 1-2：权重融合导出、mmap 与四代 GEMM/INT8 核', deliverable: '导出 42 个 64B 对齐 ResNet-18 张量并通过算子单测', link: '/projects/mini-infer/step1-tensor-and-weights.html' },
  { id: 'w15', week: 'Week 15', phase: '项目二 · MiniInfer', title: 'MiniInfer Step 3-4：装配 ResNet-18 与 Transformer 校验', deliverable: '零框架依赖精确对齐 PyTorch（max_abs_err < 1e-5）', link: '/projects/mini-infer/step4-transformer-test-bench.html' },
  { id: 'w16', week: 'Week 16', phase: '模块六 · 视觉引擎与 NPU', title: 'CH18-19：ORT / NCNN / TensorRT 封装与 RK3588 RKNN 零拷贝', deliverable: '掌握统一接口 IInferBackend 与 DMA-BUF 零拷贝排障', link: '/tutorials/18-ort-ncnn-tensorrt.html' },
  { id: 'w17', week: 'Week 17', phase: '模块六 · 层级 B LLM 引擎', title: 'CH20-21：llama.cpp 原生 C API、MoE 卸载与跨端引擎横评', deliverable: '掌握 ExecuTorch / MNN-LLM / LiteRT-LM / RKLLM 选型', link: '/tutorials/20-llamacpp-cpp-api-and-offload.html' },
  { id: 'w18', week: 'Week 18', phase: '模块六 · LLM 优化与工具', title: 'CH22：Prefix Cache、Thinking 开关、MTP 与 GBNF 工具调用', deliverable: '理解混合状态快照陷阱并跑通流式 Thinking 分离器', link: '/tutorials/22-llm-runtime-opt-and-tooling.html' },
  { id: 'w19', week: 'Week 19', phase: '项目三 · EdgeLLM-Runtime', title: 'EdgeLLM Step 1-2：内存精算器、libllama RAII 与前缀缓存', deliverable: '完成 Qwen3.5/Qwen4 内存精算与混合状态快照封装', link: '/projects/edgellm-runtime/step1-model-quant-and-memory.html' },
  { id: 'w20', week: 'Week 20', phase: '项目三 · EdgeLLM-Runtime', title: 'EdgeLLM Step 3-4：GBNF 工具调用、流式 CLI 与 TTFT/TPS 压测', deliverable: '产出线程数/量化/缓存/Thinking 四维实测对比表', link: '/projects/edgellm-runtime/step4-bench-server-and-build.html' },
  { id: 'w21', week: 'Week 21', phase: '模块六 · 流水线与交付', title: 'CH23-24：三级保序流水线、工业规约、现代 CMake 与 ASan', deliverable: '打通 perf 火焰图、交叉编译与内存越界清零流程', link: '/tutorials/23-pipeline-protocol-profiling.html' },
  { id: 'w22', week: 'Week 22', phase: '项目一 · EdgeVision-GW', title: 'EdgeVision Step 2-3：SIMD 预处理、多后端与三级保序流水线', deliverable: '跑通 PC ORT 异步多 Worker（可选上 RK3588 三核 NPU）', link: '/projects/edgevision-gw/step2-preprocess-and-postprocess.html' },
  { id: 'w23', week: 'Week 23', phase: '项目一 · EdgeVision-GW', title: 'EdgeVision Step 4：0x68/CRC16 告警规约联调与全链路压测', deliverable: '联调 Python 模拟主站并输出四轮优化延迟成绩单', link: '/projects/edgevision-gw/step4-protocol-and-build.html' },
  { id: 'w24', week: 'Week 24', phase: '求职冲刺收官', title: '打磨三大 GitHub 仓库、重构简历与双轨面试真题演练', deliverable: '主投 CV/机器人/智驾稳健池 + 加投 AI 硬件/座舱 LLM 岗', link: '/roadmap/interview-guide.html' }
]

const completed = ref<string[]>([])

onMounted(() => {
  try {
    const saved = localStorage.getItem(STORAGE_KEY)
    if (saved) {
      const arr = JSON.parse(saved)
      if (Array.isArray(arr)) completed.value = arr
    }
  } catch {}
})

function toggle(id: string) {
  const idx = completed.value.indexOf(id)
  if (idx >= 0) {
    completed.value.splice(idx, 1)
  } else {
    completed.value.push(id)
  }
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(completed.value))
  } catch {}
}

function resetProgress() {
  completed.value = []
  try {
    localStorage.removeItem(STORAGE_KEY)
  } catch {}
}

const percent = computed(() =>
  Math.round((completed.value.length / milestones.length) * 100)
)
</script>

<template>
  <div class="checklist-card">
    <div class="checklist-header">
      <div>
        <span class="checklist-badge">INTERACTIVE TRACKER · 本地自动保存</span>
        <h4>24 周双主线端侧 AI 通关打卡清单</h4>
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
.checklist-card {
  background: var(--apple-surface);
  border: 1px solid var(--apple-border);
  border-radius: 22px;
  padding: 24px;
  margin: 24px 0;
  box-shadow: var(--apple-shadow-sm);
}

.checklist-header {
  display: flex;
  justify-content: space-between;
  align-items: flex-end;
  flex-wrap: wrap;
  gap: 12px;
  margin-bottom: 14px;
}

.checklist-badge {
  font-size: 11px;
  font-weight: 700;
  letter-spacing: 0.06em;
  color: var(--apple-blue);
}

.checklist-header h4 {
  margin: 4px 0 0;
  font-size: 19px;
  font-weight: 700;
  color: var(--apple-ink);
}

.checklist-stats {
  display: flex;
  align-items: center;
  gap: 12px;
  font-size: 14px;
}

.reset-btn {
  font-size: 12px;
  padding: 3px 10px;
  border-radius: 99px;
  border: 1px solid var(--apple-border-strong);
  background: var(--apple-surface-secondary);
  color: var(--apple-ink-secondary);
  cursor: pointer;
}

.bar-bg {
  height: 8px;
  border-radius: 99px;
  background: var(--apple-surface-secondary);
  overflow: hidden;
  margin-bottom: 20px;
}

.bar-fill {
  height: 100%;
  border-radius: 99px;
  background: linear-gradient(90deg, #0071e3, #30d158);
  transition: width 0.35s ease;
}

.milestone-list {
  display: flex;
  flex-direction: column;
  gap: 10px;
}

.milestone-row {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 14px 16px;
  border-radius: 14px;
  background: var(--apple-surface-secondary);
  border: 1px solid transparent;
  cursor: pointer;
  transition: all 0.18s ease;
}

.milestone-row:hover {
  border-color: var(--apple-blue);
}

.milestone-row.is-done {
  opacity: 0.72;
}

.milestone-row.is-done .milestone-title {
  text-decoration: line-through;
}

.checkbox-circle {
  width: 24px;
  height: 24px;
  border-radius: 50%;
  border: 2px solid var(--apple-border-strong);
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: 13px;
  font-weight: 700;
  flex-shrink: 0;
  color: #fff;
  background: var(--apple-surface);
}

.milestone-row.is-done .checkbox-circle {
  background: var(--apple-blue);
  border-color: var(--apple-blue);
}

.milestone-body {
  flex: 1;
  min-width: 0;
}

.milestone-meta {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 3px;
}

.week-pill {
  font-family: var(--vp-font-family-mono);
  font-size: 11.5px;
  font-weight: 700;
  color: var(--apple-blue);
}

.phase-text {
  font-size: 12px;
  color: var(--apple-ink-tertiary);
}

.milestone-title {
  font-size: 14.5px;
  font-weight: 600;
  color: var(--apple-ink);
}

.milestone-deliv {
  font-size: 12.5px;
  color: var(--apple-ink-secondary);
  margin-top: 2px;
}

.milestone-go {
  font-size: 13px;
  font-weight: 600;
  color: var(--apple-blue) !important;
  text-decoration: none !important;
  flex-shrink: 0;
  padding: 6px 10px;
  border-radius: 8px;
  background: var(--apple-surface);
}

.milestone-go:hover {
  background: var(--apple-blue-soft);
}
</style>
