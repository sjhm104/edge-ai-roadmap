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

const STORAGE_KEY = 'edge_ai_studio_progress_v2'

const milestones: MilestoneItem[] = [
  { id: 'm01', week: 'Week 01', phase: '模块一 · 底座与硬件', title: 'CH01-02：配齐 WSL2/Conda/CMake 环境并吃透 Roofline 访存模型', deliverable: '跑通 C++ 算术强度计算器，定位 CPU/NPU 瓶颈类型', link: '/tutorials/01-env-and-toolchain.html' },
  { id: 'm02', week: 'Week 02', phase: '模块一 · 底座与硬件', title: 'CH03：掌握现代 C++17 RAII、内存对齐与多线程并发内功', deliverable: '写出零裸指针 RAII 封装与大核绑定多线程测试', link: '/tutorials/03-modern-cpp-for-ai.html' },
  { id: 'm03', week: 'Week 03', phase: '模块二 · 算子与数学', title: 'CH04-05：张量内存布局与 CNN 经典算子逐层推导', deliverable: '手写 64 字节对齐 Tensor 类与数值稳定 Softmax/Conv 验证', link: '/tutorials/04-tensor-and-memory-layout.html' },
  { id: 'm04', week: 'Week 04', phase: '模块二 · 算子与数学', title: 'CH06：吃透目标检测全链路（Letterbox / YOLOv8 DFL / NMS）', deliverable: '独立用 C++ 写出保比例 Letterbox 逆映射与 Class-Aware NMS', link: '/tutorials/06-vision-yolo-pipeline.html' },
  { id: 'm05', week: 'Week 05', phase: '模块二 · 算子与数学', title: 'CH07：吃透 Transformer 与端侧小大模型（RMSNorm / RoPE / KV Cache）', deliverable: '算出 Qwen-1.5B KV Cache 显存并理解 Prefill/Decode 瓶颈差异', link: '/tutorials/07-transformer-and-slm-math.html' },
  { id: 'm06', week: 'Week 06', phase: '模块三 · 图与量化', title: 'CH08：ONNX 导出排坑、Conv+BN 离线融合与手工截断手术', deliverable: '导出截断尾部后的三尺度 YOLOv8n ONNX 并在 Netron 验收', link: '/tutorials/08-onnx-and-graph-surgery.html' },
  { id: 'm07', week: 'Week 07', phase: '模块三 · 图与量化', title: 'CH09-10：INT8 定点算术、KL 散度校准与逐层余弦/SQNR 掉点诊断', deliverable: '完成 EdgeVision-GW Step 1：自动化混合精度救回掉点精度', link: '/projects/edgevision-gw/step1-model-and-quant.html' },
  { id: 'm08', week: 'Week 08', phase: '模块四 · 底层加速', title: 'CH11：Im2Col 与四代进化 Cache 分块 SGEMM 矩阵乘优化', deliverable: '在本地 PC 实测分块矩阵乘较朴素三层循环提速 10 倍以上', link: '/tutorials/11-im2col-and-gemm-opt.html' },
  { id: 'm09', week: 'Week 09', phase: '模块四 · 底层加速', title: 'CH12：双平台 SIMD 向量化（x86 AVX2 & ARM NEON）', deliverable: '手写 RGB 归一化与 FMA 点积 SIMD 算子并通过误差校验', link: '/tutorials/12-simd-neon-and-avx2.html' },
  { id: 'm10', week: 'Week 10', phase: '模块四 · 底层加速', title: 'CH13：推理引擎内核（DAG Kahn 拓扑排序 + Arena 内存规划）', deliverable: '实现张量生灭区间染色算法，峰值内存占用压缩 75%+', link: '/tutorials/13-engine-internals-memory-plan.html' },
  { id: 'm11', week: 'Week 11', phase: '旗舰项目二 · MiniInfer', title: 'MiniInfer Step 1-2：对齐 Tensor、权重导出器与四代 SGEMM/INT8 核', deliverable: '离线折叠并导出真实 ResNet-18 权重，跑通所有基础与卷积算子单测', link: '/projects/mini-infer/step1-tensor-and-weights.html' },
  { id: 'm12', week: 'Week 12', phase: '旗舰项目二 · MiniInfer', title: 'MiniInfer Step 3-4：装配完整 ResNet-18 与 Transformer 算子验证', deliverable: '零第三方框架跑出真实图像 Top-1 分类（与 PyTorch 误差 < 1e-5）', link: '/projects/mini-infer/step4-transformer-test-bench.html' },
  { id: 'm13', week: 'Week 13', phase: '模块五 · 工业与板端', title: 'CH14-15：CUDA 基础与主流推理引擎（ORT / NCNN / TensorRT）封装', deliverable: '完成统一推理接口 IInferBackend 及 ONNX Runtime 生产级封装', link: '/tutorials/15-ort-ncnn-tensorrt.html' },
  { id: 'm14', week: 'Week 14', phase: '模块五 · 工业与板端', title: 'CH16：国产 NPU 架构与 RK3588 RKNN DMA-BUF 零拷贝全链路', deliverable: '理解并实现 RKNN 零拷贝输入输出与 CPU 算子回退排查', link: '/tutorials/16-npu-rknn-zero-copy.html' },
  { id: 'm15', week: 'Week 15', phase: '模块五 · 工业与板端', title: 'CH17-18：三级保序流水线、工业规约、现代 CMake 与 ASan 排障', deliverable: '掌握对象池并发架构、aarch64 交叉编译与 perf 火焰图定位', link: '/tutorials/17-pipeline-protocol-profiling.html' },
  { id: 'm16', week: 'Week 16', phase: '旗舰项目一 · EdgeVision-GW', title: 'EdgeVision-GW Step 2-3：SIMD 预处理、多后端与三级并发流水线', deliverable: '跑通单帧与多 Worker 异步推理，验证无锁/有界队列零 malloc', link: '/projects/edgevision-gw/step2-preprocess-and-postprocess.html' },
  { id: 'm17', week: 'Week 17', phase: '旗舰项目一 · EdgeVision-GW', title: 'EdgeVision-GW Step 4：紧凑二进制告警协议栈联调与全链路压测', deliverable: '联调 C++ 网关与 Python 模拟主站，输出四轮优化 FPS/延迟对比表', link: '/projects/edgevision-gw/step4-protocol-and-build.html' },
  { id: 'm18', week: 'Week 18', phase: '求职冲刺收官', title: '打磨两大 GitHub 开源仓库、重构简历与 15 道面试母题演练', deliverable: '锁定智驾 Tier1 / 机器人 / 国产芯片 SDK / 工业视觉岗位投递', link: '/roadmap/interview-guide.html' }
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
        <h4>18 周端侧 AI 体系化通关打卡清单</h4>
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
