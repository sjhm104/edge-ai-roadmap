# 第 08 章：高吞吐 C++ 推理服务 —— 内存池、多线程流水线与 Profiling

> **本章核心目标**：将你在通信协议栈研发中熟悉的 **环形队列、预分配内存池与多线程异步状态机** 全面注入端侧推理系统，把单线程“一帧等一帧”的低效串行程序改造成 **打满多核 NPU 的工业级高吞吐流水线**。

---

## 一、 为什么单线程串行跑满不了芯片算力？

假设单帧视觉处理包含三个阶段：
- **阶段 A（CPU/RGA 采集与预处理）**：耗时 `6 ms`
- **阶段 B（NPU 硬件推理）**：耗时 `10 ms`
- **阶段 C（CPU NMS 后处理与协议告警封包）**：耗时 `4 ms`

如果写成单线程 `while (true) { preprocess(); npu_infer(); postprocess(); }`：
- 单帧总耗时 = $6 + 10 + 4 = 20 \text{ ms}$，吞吐仅有 **50 FPS**；
- 更致命的是：**在长达 10 ms 的前后处理时间里，昂贵的 NPU 完全处于闲置空转（利用率仅 50%）**！如果在 RK3588 这种拥有 **3 颗独立 NPU 核心** 的芯片上单线程跑，另外两颗 NPU 核更是 100% 睡大觉！

### 三级异步流水线 + 多核 NPU 工人池架构

<div class="apple-arch-flow">
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 1 · CPU 大核 / RGA</div>
    <div class="step-title">帧采集与零拷贝预处理</div>
    <div class="step-desc">从空闲帧缓冲池取槽位写入 DMA 内存，推入有界任务队列 Q1。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 2 · 3× NPU Workers</div>
    <div class="step-title">三核 NPU 并行推理池</div>
    <div class="step-desc">3 个工作线程分别绑定 NPU Core 0/1/2，并发从 Q1 取帧推理，结果推入保序队列 Q2。</div>
  </div>
  <div class="apple-arch-step">
    <div class="step-tag">STAGE 3 · CPU 后处理与规约</div>
    <div class="step-title">NMS 解码与报文上报</div>
    <div class="step-desc">按帧序号 `seq_id` 重排保序，解码框并归还缓冲槽位回内存池，全程零 malloc！</div>
  </div>
</div>

改造为流水线后，系统吞吐不再取决于总和 `20 ms`，而是取决于最慢单级除以并行度（$\max(6, 10/3, 4) = 6 \text{ ms}$），系统吞吐瞬间从 **50 FPS 飙升至 160+ FPS**！

---

## 二、 现代 C++17 有界阻塞环形队列与帧缓冲对象池（零拷贝传指针）

工业边缘设备需要 7×24 小时不间断运行，**严禁在每帧循环里 `new uint8_t[1920*1080*3]` 或按值拷贝 `std::vector`**！下面是生产中直接可用的零动态分配有界队列与对象池模板：

```cpp
// bounded_ring_queue.hpp
#pragma once
#include <vector>
#include <mutex>
#include <condition_variable>
#include <optional>

template <typename T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t capacity)
        : buf_(capacity), cap_(capacity) {}

    bool push(T item) {
        std::unique_lock<std::mutex> lock(mtx_);
        not_full_.wait(lock, [this] { return count_ < cap_ || stopped_; });
        if (stopped_) return false;
        buf_[tail_] = std::move(item);
        tail_ = (tail_ + 1) % cap_;
        ++count_;
        not_empty_.notify_one();
        return true;
    }

    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mtx_);
        not_empty_.wait(lock, [this] { return count_ > 0 || stopped_; });
        if (count_ == 0 && stopped_) return std::nullopt;
        T item = std::move(buf_[head_]);
        head_ = (head_ + 1) % cap_;
        --count_;
        not_full_.notify_one();
        return item;
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx_);
            stopped_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

private:
    std::vector<T> buf_;
    const size_t cap_;
    size_t head_{0}, tail_{0}, count_{0};
    bool stopped_{false};
    std::mutex mtx_;
    std::condition_variable not_empty_, not_full_;
};
```

### Linux 大核亲和性绑定（消除大小核调度尾延迟）

像 RK3588（`CPU 0~3` 是低功耗小核 Cortex-A55，`CPU 4~7` 是高性能大核 Cortex-A76），如果 OS 调度器把你的关键预处理或 NMS 线程切到了小核上，单帧延迟会突然从 `2 ms` 跳变到 `9 ms`。用 10 行 POSIX 代码锁死大核：

```cpp
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>

inline void pin_thread_to_cores(const std::vector<int>& core_ids) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    for (int id : core_ids) CPU_SET(id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}
#endif
```

---

## 三、 推理引擎内部“静态内存规划（Memory Planning）”是怎么省内存的？

一个 50 层的网络，每层输出特征图如果都各自占一块独立内存，总内存可能高达 **200 MB**。但实际上，当第 5 层算完后，第 3 层的中间输出就已经没有任何后续节点需要读它了！

推理引擎（如 `MNN`、`TensorRT`、`TFLite`）在加载模型时会执行 **生命周期区间染色算法**：
1. 统计每个中间张量 `Tensor_i` 的首次写入节点序号 `birth` 和最后一次被读取的节点序号 `death`；
2. 凡是生命周期 `[birth, death]` 互不重叠的张量，直接分配到同一块 **Arena 大内存池** 的重叠字节偏移（Offset）上！
3. 通常只需要 **整网最大的那两三个相邻特征图之和**（约 **15 ~ 25 MB**），就能跑完原本需要 200 MB 的全部 50 层推理！

---

## 四、 性能剖析（Profiling）标准工具箱：拒绝凭感觉瞎猜优化

1. **CPU 热点定位 —— `perf` + 火焰图（FlameGraph）**：
   ```bash
   # 在开发板上采样 10 秒调用栈硬件计数器
   sudo perf record -F 999 -g -p $(pidof edge_gateway) -- sleep 10
   sudo perf report --stdio
   ```
   一眼就能看出 CPU 时间究竟花在 `memcpy`、OpenCV `cvtColor`、还是 `expf` 数学函数上。
2. **异构时间线追踪 —— Google Perfetto / NVIDIA Nsight Systems**：
   在多线程流水线的每个阶段打上微秒级时间戳导出 Chrome Trace JSON，拖进 `https://ui.perfetto.dev`，即可直观看到 CPU 线程与 NPU 核心之间是否存在气泡（Bubble）等待。
3. **芯片硬件带宽监控**：
   - RK3588 查看实时 NPU 各核负载：`cat /sys/kernel/debug/rknpu/load`
   - Jetson Orin 查看实时 GPU/EMC 内存控制器带宽与功耗：`tegrastats` 或 `jtop`。
