---
title: 第 13 章：推理引擎内核：DAG 调度与静态内存规划
description: 深入解析推理引擎算子抽象与宏注册工厂、DAG 图结构、Kahn 拓扑排序成环检测，以及基于活跃区间分析的 First-Fit 静态 Arena 内存规划器（峰值内存直降 75%+）
---

# 第 16 章：推理引擎内核：DAG 调度与静态内存规划

> **本章工程定位**：当你已经能写出跑满 CPU 的卷积与 GEMM 算子后，离一个真正意义上的推理框架（如 NCNN / MNN / TFLite Micro）只差最后一块核心拼图——**图调度与内存规划内核（Runtime Core）**。如果在执行 100 层网络时每层都 `new/malloc` 一个输出张量、推理结束再 `delete`，不仅会产生严重的堆内存碎片与系统调用抖动，还会让峰值 RAM 膨胀 4–10 倍，在只有几百 MB 可用内存的端侧嵌入式设备上直接触发 OOM Killer！本章将亲手打造 `MiniInfer` 的全静态执行器与 Arena 内存复用规划器。
>
> **旗舰项目衔接**：本章 64B 对齐 Arena 内存规划思路直接落地于 [EdgeLLM-Runtime Pro · Step 2 `aligned_arena.hpp` 零堆分配内存池](/edge-ai/project/step2-simd-int4-microkernel)。

---

## 13.1 算子抽象与宏注册工厂模式（Operator Registry）

推理引擎内核必须遵循**开闭原则**：新增一个算子（例如 `RMSNorm` 或 `SiLU`）时，绝不能去修改主调度器里几百行的 `if (op == "Conv") ... else if (op == "Relu") ...`！工业界（PyTorch / NCNN / ONNX Runtime / Caffe）清一色采用 **抽象基类 + 静态全局注册工厂 + 自动注册宏**：

```cpp
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

struct TensorView {
    void* data = nullptr;
    std::vector<int> shape;
    size_t num_bytes() const {
        size_t n = sizeof(float);
        for (int d : shape) n *= static_cast<size_t>(d);
        return n;
    }
};

// 1. 算子抽象基类：统一推导形状与执行接口
class Operator {
public:
    virtual ~Operator() = default;
    // 编译/准备阶段：根据输入形状推导输出形状（用于后续静态内存规划！）
    virtual std::vector<std::vector<int>> infer_shapes(
        const std::vector<std::vector<int>>& input_shapes) const = 0;

    // 推理阶段：零内存分配，严格读写 Arena 规划好的输入输出指针！
    virtual void forward(const std::vector<TensorView>& inputs,
                         const std::vector<TensorView>& outputs,
                         void* workspace = nullptr) = 0;
};

// 2. 单例注册工厂（使用 Meyers Singleton 规避静态初始化顺序灾难 SIOF！）
class OpRegistry {
public:
    using Creator = std::function<std::unique_ptr<Operator>()>;

    static OpRegistry& instance() {
        static OpRegistry reg;
        return reg;
    }

    bool register_op(const std::string& op_type, Creator creator) {
        creators_[op_type] = std::move(creator);
        return true;
    }

    std::unique_ptr<Operator> create(const std::string& op_type) const {
        auto it = creators_.find(op_type);
        if (it == creators_.end()) {
            throw std::runtime_error("Unsupported operator type: " + op_type);
        }
        return (it->second)();
    }

private:
    std::unordered_map<std::string, Creator> creators_;
};

// 3. 一行声明即自动注册的工业级宏
#define REGISTER_OP(OP_TYPE, OP_CLASS)                                    \
    static const bool g_reg_##OP_CLASS =                                  \
        OpRegistry::instance().register_op(                               \
            OP_TYPE, []() -> std::unique_ptr<Operator> {                  \
                return std::make_unique<OP_CLASS>();                      \
            })
```

::: warning 静态库链接时的一个经典暗坑（`--whole-archive`）
如果你把算子实现编译成静态库 `libminiinfer_ops.a` 链接进主程序，链接器默认会认为 `g_reg_ConvOp` 没有被外部符号显式引用，从而直接把整个 `.o` 裁剪丢弃导致运行时报错 `Unsupported operator`！
- **解法**：在 CMake 中对该静态库加 `-Wl,--whole-archive`（或提供显式 `register_all_builtin_ops()` 函数）。
:::

---

## 13.2 DAG 计算图表示与 Kahn 拓扑排序（含成环检测）

神经网络的本质是一张**有向无环图（DAG）**：算子是顶点（Node），中间特征张量是边（Tensor / Edge，单生产者、可多消费者，例如 ResNet 的残差跳连 `Residual Skip Connection`）。

虽然 ONNX 文件里的节点通常已经排好序，但自己解析自定义模型或经过手工图优化（算子融合/子图替换）后，执行顺序可能被打乱。推理引擎在 `compile()` / `prepare()` 阶段必须独立运行 **Kahn 拓扑排序算法**：

1. 统计每个算子节点 `u` 的**入度（`in_degree[u]`）**：即有多少前置算子向 `u` 生产输入张量。
2. 将所有 `in_degree == 0` 的就绪节点放入队列 `q`。
3. 循环弹出队首节点 `u` 加入拓扑执行序列 `exec_order`，遍历 `u` 的所有下游后继节点 `v`，将 `in_degree[v]` 减 1；若减至 0，则 `v` 入队。
4. **成环检测（Cycle Detection）**：若最终 `exec_order.size() < nodes.size()`，说明图中存在非法循环依赖，立即报错拒绝执行！

---

## 13.3 核心王牌：活跃区间分析（Liveness Analysis）与静态 Arena 内存规划

这是本章最值钱的底层工程技术，也是面试手写推理引擎必考的压轴题！

### 13.3.1 为什么非重叠激活张量可以共享同一块物理内存？

观察一个 5 层串联或带残差分支的网络：
- 第 0 步算出张量 `t0`（大小 4 MB），第 1 步消费 `t0` 算出 `t1`（4 MB），此后 `t0` 再也不被任何算子需要！
- 那么第 2 步计算 `t2`（4 MB）时，完全可以**直接覆盖写到 `t0` 原本占用的那 4 MB 偏移地址上**！

我们将这一直观洞察形式化为编译器寄存器分配级别的 **区间图染色 / 静态内存规划问题**：

1. **活跃区间分析（Liveness Analysis）**：
   沿着 Kahn 拓扑排序确定的执行步序号 `step = 0, 1, ..., N-1`，为每一个**中间激活张量 `t`**（排除常量权重与外部固定输入/输出）精确计算其生命周期 `[birth, death]`：
   - **`birth(t)`**：生产张量 `t` 的算子所在的拓扑步序号。
   - **`death(t)`**：所有消费张量 `t` 的下游算子中，**最后一个**消费者所在的拓扑步序号（注意：若 `t` 是图的最终输出，则 `death(t) = N`，持续存活到推理结束）。
   - **安全复用充要条件**：两个张量 `A` 和 `B` 能够共享重叠内存偏移，当且仅当它们的闭区间 `[birth_A, death_A]` 与 `[birth_B, death_B]` **严格不相交**：
     $$\text{death}_A < \text{birth}_B \quad \text{或} \quad \text{death}_B < \text{birth}_A$$
   （注意为什么是严格 `<` 而非 `<=`：在步序号 `step = death_A = birth_B` 的同一个算子内，该算子一边读输入 `A` 一边写输出 `B`，除非显式支持 In-Place 覆盖，否则不能重叠！）

2. **贪心尺寸降序 + First-Fit Arena 偏移分配**：
   - 将所有待分配的中间张量按**64 字节对齐后的字节数从大到小排序**（大块优先，避免大张量被碎片切碎，大幅压低峰值水位！）。
   - 依次为当前张量 `t` 寻找最小可用起始偏移 `offset`（要求 64B 对齐）：
     1. 收集所有**已分配且与 `t` 活跃区间相交**的张量，记下它们占据的字节区间 `[off_i, off_i + size_i)`，按起始地址升序排列。
     2. 沿着地址轴从 `candidate = 0` 开始扫描：如果 `[candidate, candidate + size_t)` 与某个冲突区间 `[s, e)` 重叠，就把 `candidate` 跳到 `align64(e)` 继续检查；一旦找到能塞下 `size_t` 的空洞，立即锁定 `offset(t) = candidate`！
   - 所有张量分配完毕后，记录最高水位 `arena_total_bytes = max(offset(t) + size(t))`。
   - **推理期**：在引擎初始化时一次性 `aligned_alloc(64, arena_total_bytes)` 申请**唯一一块连续物理内存**，此后执行 100 万帧推理，**全程 `0` 次 `malloc`、`0` 次 `free`、零碎片、极致 L2/L3 缓存热度！**

```text
Naive 逐层分配（总计 6 个张量，每个 4MB）：峰值 RAM = 24 MB
Arena 静态复用后的偏移布局（仅 2 个槽位轮转）：
  Offset 0 MB ~ 4 MB : [ t0 (step 0..1) ] [ t2 (step 2..3) ] [ t4 (step 4..5) ]
  Offset 4 MB ~ 8 MB :   [ t1 (step 1..2) ] [ t3 (step 3..4) ] [ t5 (step 5..6) ]
  --> 峰值 RAM 直接从 24 MB 暴降至 8 MB（节省 66.7%；在 50 层 ResNet 中常节省 75%~88%！）
```

---

## 13.4 完整可编译 C++17 源码：Kahn 拓扑调度 + Liveness + First-Fit Arena 规划器

把下面这段零第三方依赖的 C++17 代码直接编译运行（`g++ -O2 -std=c++17 arena_planner.cpp -o arena_planner`），它构造了一个含 **ResNet 残差跨层跳连（Skip Connection）** 的 8 节点计算图，完整展示拓扑排序、活跃区间计算、残差分支防覆盖保护以及最终内存压缩比：

```cpp
#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

static inline size_t align_up(size_t n, size_t alignment = 64) {
    return (n + alignment - 1) & ~(alignment - 1);
}

struct TensorInfo {
    std::string name;
    size_t size_bytes = 0;       // 对齐前原始字节数
    size_t aligned_bytes = 0;    // 64B 对齐后占用字节数
    bool is_graph_input = false;
    bool is_graph_output = false;

    // Liveness 分析结果
    int birth_step = -1;
    int death_step = -1;
    // Arena 分配结果
    size_t arena_offset = 0;
};

struct GraphNode {
    std::string name;
    std::string op_type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

class StaticGraphPlanner {
public:
    void add_tensor(const std::string& name, size_t bytes,
                    bool is_in = false, bool is_out = false) {
        TensorInfo t;
        t.name = name;
        t.size_bytes = bytes;
        t.aligned_bytes = align_up(bytes, 64);
        t.is_graph_input = is_in;
        t.is_graph_output = is_out;
        tensors_[name] = t;
    }

    void add_node(GraphNode node) {
        nodes_.push_back(std::move(node));
    }

    // 1. Kahn 拓扑排序 + 成环检测
    std::vector<int> topological_sort() const {
        const int n = static_cast<int>(nodes_.size());
        // 建立 张量名 -> 生产者节点索引 映射
        std::unordered_map<std::string, int> producer;
        for (int i = 0; i < n; ++i) {
            for (const auto& out : nodes_[i].outputs) {
                producer[out] = i;
            }
        }

        std::vector<std::vector<int>> adj(n);
        std::vector<int> in_degree(n, 0);

        for (int v = 0; v < n; ++v) {
            std::unordered_set<int> unique_parents;
            for (const auto& inp : nodes_[v].inputs) {
                auto it = producer.find(inp);
                if (it != producer.end() && unique_parents.insert(it->second).second) {
                    adj[it->second].push_back(v);
                    in_degree[v]++;
                }
            }
        }

        std::queue<int> q;
        for (int i = 0; i < n; ++i) {
            if (in_degree[i] == 0) q.push(i);
        }

        std::vector<int> order;
        order.reserve(n);
        while (!q.empty()) {
            int u = q.front();
            q.pop();
            order.push_back(u);
            for (int v : adj[u]) {
                if (--in_degree[v] == 0) {
                    q.push(v);
                }
            }
        }

        if (static_cast<int>(order.size()) != n) {
            throw std::runtime_error("Graph contains a cycle! Topological sort failed.");
        }
        return order;
    }

    // 2. Liveness 活跃区间分析 + 3. 尺寸降序 First-Fit Arena 内存偏移规划
    size_t compile_and_plan() {
        exec_order_ = topological_sort();
        const int total_steps = static_cast<int>(exec_order_.size());

        // 外部输入在 step -1 即已存活
        for (auto& kv : tensors_) {
            if (kv.second.is_graph_input) {
                kv.second.birth_step = -1;
                kv.second.death_step = -1;
            }
        }

        // 沿拓扑执行序扫描每个张量的 [birth, death]
        for (int step = 0; step < total_steps; ++step) {
            const auto& node = nodes_[exec_order_[step]];
            for (const auto& out_name : node.outputs) {
                auto& t = tensors_.at(out_name);
                t.birth_step = step;
                t.death_step = t.is_graph_output ? total_steps : step;
            }
            for (const auto& in_name : node.inputs) {
                auto& t = tensors_.at(in_name);
                t.death_step = std::max(t.death_step, step);
            }
        }

        // 筛选需要由内部 Arena 管理的中间激活张量（排除外部输入）
        std::vector<std::string> alloc_list;
        size_t naive_total_bytes = 0;
        for (const auto& kv : tensors_) {
            if (!kv.second.is_graph_input) {
                alloc_list.push_back(kv.first);
                naive_total_bytes += kv.second.aligned_bytes;
            }
        }

        // 按尺寸从大到小排序（Best-Size-First 策略，极大减少碎片）
        std::sort(alloc_list.begin(), alloc_list.end(), [&](const std::string& a, const std::string& b) {
            if (tensors_[a].aligned_bytes != tensors_[b].aligned_bytes) {
                return tensors_[a].aligned_bytes > tensors_[b].aligned_bytes;
            }
            return tensors_[a].birth_step < tensors_[b].birth_step;
        });

        struct PlacedBlock {
            std::string name;
            int birth, death;
            size_t start, end;
        };
        std::vector<PlacedBlock> placed;
        size_t arena_peak_bytes = 0;

        auto intervals_overlap = [](int b1, int d1, int b2, int d2) {
            return !(d1 < b2 || d2 < b1);
        };

        for (const auto& t_name : alloc_list) {
            auto& t = tensors_.at(t_name);
            // 收集所有与当前张量生命周期重叠的已分配块
            std::vector<std::pair<size_t, size_t>> busy_ranges;
            for (const auto& blk : placed) {
                if (intervals_overlap(t.birth_step, t.death_step, blk.birth, blk.death)) {
                    busy_ranges.emplace_back(blk.start, blk.end);
                }
            }
            std::sort(busy_ranges.begin(), busy_ranges.end());

            // First-Fit 扫描最小可容纳的 64B 对齐偏移
            size_t candidate = 0;
            for (const auto& r : busy_ranges) {
                if (candidate + t.aligned_bytes <= r.first) {
                    break;  // 当前空洞足够大，直接落位！
                }
                if (candidate < r.second) {
                    candidate = align_up(r.second, 64);
                }
            }

            t.arena_offset = candidate;
            size_t end_off = candidate + t.aligned_bytes;
            placed.push_back({t.name, t.birth_step, t.death_step, candidate, end_off});
            arena_peak_bytes = std::max(arena_peak_bytes, end_off);
        }

        print_report(naive_total_bytes, arena_peak_bytes);
        return arena_peak_bytes;
    }

private:
    void print_report(size_t naive_bytes, size_t arena_bytes) const {
        std::cout << "=== Kahn 拓扑执行序 ===\n";
        for (size_t step = 0; step < exec_order_.size(); ++step) {
            const auto& n = nodes_[exec_order_[step]];
            std::cout << "  Step " << step << ": " << n.name << " (" << n.op_type << ")\n";
        }

        std::cout << "\n=== 静态 Liveness & Arena 偏移规划表 ===\n";
        std::cout << std::left << std::setw(12) << "Tensor"
                  << std::setw(14) << "Liveness"
                  << std::setw(12) << "Size(KB)"
                  << std::setw(24) << "Arena Range [KB]" << "\n";
        for (const auto& kv : tensors_) {
            const auto& t = kv.second;
            if (t.is_graph_input) continue;
            std::string life = "[" + std::to_string(t.birth_step) + ", " + std::to_string(t.death_step) + "]";
            std::cout << std::left << std::setw(12) << t.name
                      << std::setw(14) << life
                      << std::setw(12) << (t.aligned_bytes / 1024)
                      << "[" << (t.arena_offset / 1024) << ", "
                      << ((t.arena_offset + t.aligned_bytes) / 1024) << ")\n";
        }

        double ratio = 100.0 * (1.0 - static_cast<double>(arena_bytes) / static_cast<double>(naive_bytes));
        std::cout << "\n[内存优化成果] Naive 累加=" << (naive_bytes / 1024) << " KB"
                  << "  -->  Arena 峰值=" << (arena_bytes / 1024) << " KB"
                  << "  (峰值 RAM 削减 " << std::fixed << std::setprecision(1) << ratio << "% !)\n";
    }

    std::vector<GraphNode> nodes_;
    std::unordered_map<std::string, TensorInfo> tensors_;
    std::vector<int> exec_order_;
};

int main() {
    StaticGraphPlanner planner;
    constexpr size_t MB = 1024 * 1024;

    // 模拟含双残差块（Skip Connection）的 8 节点 CNN（刻意乱序添加节点以验证 Kahn 排序！）
    planner.add_tensor("x",  1 * MB, true, false);
    planner.add_tensor("t0", 4 * MB);
    planner.add_tensor("t1", 4 * MB);
    planner.add_tensor("t2", 4 * MB);
    planner.add_tensor("t3", 4 * MB);  // Residual Add 1 (t0 + t2)
    planner.add_tensor("t4", 2 * MB);
    planner.add_tensor("t5", 2 * MB);
    planner.add_tensor("t6", 2 * MB);
    planner.add_tensor("y",  2 * MB, false, true);  // Final Output

    // 刻意乱序插入算子，交由 Kahn 拓扑排序恢复正确依赖链
    planner.add_node({"add1",  "Add",  {"t0", "t2"}, {"t3"}});
    planner.add_node({"conv2", "Conv", {"t1"},       {"t2"}});
    planner.add_node({"conv0", "Conv", {"x"},        {"t0"}});
    planner.add_node({"conv1", "Conv", {"t0"},       {"t1"}});
    planner.add_node({"add2",  "Add",  {"t4", "t6"}, {"y"}});
    planner.add_node({"conv4", "Conv", {"t4"},       {"t5"}});
    planner.add_node({"conv3", "Conv", {"t3"},       {"t4"}});
    planner.add_node({"conv5", "Conv", {"t5"},       {"t6"}});

    planner.compile_and_plan();
    return 0;
}
```

运行上述程序你会看到：原本 8 个中间激活张量总计需要 `24 MB`，尽管图中存在跨步存活的残差跳连 `t0`（存活区间 `[0, 3]`，被保护绝不被 `t1`/`t2` 覆盖！），Arena 静态规划器依然自动复用空洞，将整张图的峰值内存压低至仅 **`12 MB`**；而在真实的 50–100 层 ResNet / YOLOv8 深度网络中，这个静态复用算法可以稳定砍掉 **75%–88%** 的峰值运行内存！

---

## 本章小结与工程自检清单

- [ ] 掌握 `Operator` 抽象基类 + Meyers Singleton `OpRegistry` + `REGISTER_OP` 宏注册模式，知道静态库链接的 `--whole-archive` 坑点。
- [ ] 能不查资料手写 Kahn 拓扑排序，并说出如何用 `order.size() != nodes.size()` 做 $O(V+E)$ 成环检测。
- [ ] 彻底吃透 Liveness `[birth, death]` 分析与严格不等式防覆盖条件（`d1 < b2 || d2 < b1`），理解残差跳连如何自然延长分支张量的 `death_step`。
- [ ] 能够将这套 First-Fit 64B 对齐 Arena 规划器直接整合进 `MiniInfer Step 3`，实现零运行时 `malloc` 推理！

👉 **下一章**：我们已经征服了多核 CPU 与推理引擎内核。如果你的目标岗位是智能驾驶（NVIDIA Jetson Orin）或边缘计算盒子（RTX / L4），就必须补齐 GPU 并行编程的最后一块硬核拼图！进入 [第 14 章：CUDA GPU 异构编程入门（车载 Orin 必备）](/edge-ai/tutorials/17-cuda-fundamentals)！
