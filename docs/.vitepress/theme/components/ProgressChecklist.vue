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

const STORAGE_KEY = 'edge_ai_studio_progress_v1'

const milestones: MilestoneItem[] = [
  { id: 'w1', week: 'Week 01', phase: 'Phase 1 · 图与算力基础', title: '理解端侧异构架构与 Roofline 算术强度计算', deliverable: '能手算常见卷积与矩阵乘究竟卡在算力还是 DRAM 带宽', link: '/tutorials/01-mindset-and-arch.html' },
  { id: 'w2', week: 'Week 02', phase: 'Phase 1 · 图与算力基础', title: '掌握 NCHW / NHWC / NC4HW4 内存排布与张量步长', deliverable: '用 C++17 手写一个支持连续/非连续切片与转置的轻量 Tensor 类', link: '/tutorials/02-dl-and-model-arch.html' },
  { id: 'w3', week: 'Week 03', phase: 'Phase 1 · 图与算力基础', title: 'PyTorch 模型导出 ONNX 与 Netron 计算图剖析', deliverable: '独立导出 YOLOv8 / ResNet 动态 Batch ONNX 并完成 onnxsim 化简', link: '/tutorials/03-onnx-and-graph-opt.html' },
  { id: 'w4', week: 'Week 04', phase: 'Phase 1 · 图与算力基础', title: '手写 Python 脚本改写 ONNX 图与 Conv+BN 权重融合', deliverable: '对比融合前后推理输出最大绝对误差 < 1e-5', link: '/tutorials/03-onnx-and-graph-opt.html' },
  { id: 'w5', week: 'Week 05', phase: 'Phase 2 · 量化与压缩深水区', title: '精通对称/非对称 INT8 量化数学推导与校准算法', deliverable: '自己用 NumPy/C++ 实现 MinMax 与 KL 散度校准量化器', link: '/tutorials/04-quantization-deep-dive.html' },
  { id: 'w6', week: 'Week 06', phase: 'Phase 2 · 量化与压缩深水区', title: '攻克 INT8 量化掉点：逐层敏感度分析与混合精度', deliverable: '完成实战项目 P2：将掉点模型的精度损失拉回 0.5% 以内', link: '/projects/p2-quantization-rescue.html' },
  { id: 'w7', week: 'Week 07', phase: 'Phase 2 · 量化与压缩深水区', title: '掌握 QAT（量化感知训练）伪量化节点微调流程', deliverable: '对轻量检测或分类模型跑通 5 个 Epoch QAT 并导出 QDQ ONNX', link: '/tutorials/04-quantization-deep-dive.html' },
  { id: 'w8', week: 'Week 08', phase: 'Phase 3 · 推理引擎与板端 NPU', title: 'NCNN / ONNX Runtime / TensorRT C++17 生产级封装', deliverable: '编写零内存泄漏的 RAII 推理接口并通过 Valgrind/ASAN 检查', link: '/tutorials/05-inference-engines.html' },
  { id: 'w9', week: 'Week 09', phase: 'Phase 3 · 推理引擎与板端 NPU', title: '交叉编译与国产 NPU（RK3588 RKNN）全链路上板', deliverable: '在开发板上跑通 INT8 NPU 推理，对比 CPU 与 NPU 延迟及功耗', link: '/tutorials/06-npu-toolchain-rknn.html' },
  { id: 'w10', week: 'Week 10', phase: 'Phase 3 · 推理引擎与板端 NPU', title: '板端 DMA Zero-Copy 零拷贝 API 与 RGA 硬件预处理', deliverable: '消除 CPU↔NPU 额外 memcpy，端到端单帧耗时再降 30%+', link: '/tutorials/06-npu-toolchain-rknn.html' },
  { id: 'w11', week: 'Week 11', phase: 'Phase 3 · 推理引擎与板端 NPU', title: '手写 ARM NEON SIMD 向量化指令与 CUDA 入门算子', deliverable: '完成 RGB 归一化与 SGEMM 的 NEON 加速并通过 Benchmark 验证', link: '/tutorials/07-simd-neon-cuda.html' },
  { id: 'w12', week: 'Week 12', phase: 'Phase 3 · 推理引擎与板端 NPU', title: '完成项目 P3：从零手写 C++17 轻量推理框架 Mini-Infer', deliverable: '实现计算图拓扑执行与卷积加速，形成 GitHub 高含金量代表作', link: '/projects/p3-custom-simd-operators.html' },
  { id: 'w13', week: 'Week 13', phase: 'Phase 4 · 高吞吐系统与端侧大模型', title: '构建 Arena 内存池与多线程无锁双缓冲推理流水线', deliverable: '打满 RK3588 三核 NPU，完成项目 P1 工业边缘视觉巡检网关', link: '/projects/p1-edge-vision-gateway.html' },
  { id: 'w14', week: 'Week 14', phase: 'Phase 4 · 高吞吐系统与端侧大模型', title: '端侧小大模型（Qwen 1.5B/3B）GGUF / RKLLM 本地部署', deliverable: '深入理解 KV Cache 与 Prefill/Decode，完成项目 P4 流式推理终端', link: '/projects/p4-edge-llm-assistant.html' },
  { id: 'w15', week: 'Week 15', phase: 'Phase 4 · 高吞吐系统与端侧大模型', title: 'Linux perf 火焰图与 NPU Profiler 性能瓶颈闭环调优', deliverable: '输出一份含延迟分解、带宽利用率与内存峰值的专业调优报告', link: '/tutorials/08-cpp-pipeline-engineering.html' },
  { id: 'w16', week: 'Week 16', phase: 'Phase 4 · 高吞吐系统与端侧大模型', title: '简历重构、GitHub 作品集打磨与高频面试真题模拟', deliverable: '锁定智驾 Tier1 / 机器人 / 芯片 SDK / AIoT 岗位开启精准投递', link: '/roadmap/interview-guide.html' }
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
        <h4>16 周端侧 AI 转型打卡清单</h4>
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
          精读 →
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
