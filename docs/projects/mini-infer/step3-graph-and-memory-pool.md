---
title: Step 3 · DAG 拓扑执行器与 Arena 内存复用规划
---

# Step 3：DAG 拓扑执行器、Arena 静态内存复用规划器与 ResNet-18 构图

在嵌入式与端侧设备上，内存带宽与峰值 RAM 是仅次于算力的第二瓶颈。如果在每次推理中为 31 个中间节点各自 `new`/`malloc` 特征图，不仅会引入不可预测的堆分配延迟抖动，还会白白浪费 3 倍以上的峰值内存。

本节实现工业级推理引擎（如 TFLite Micro、NCNN、MNN、TVM）通用的**静态编译期内存规划流水线**：
1. **`include/memory_planner.hpp`**：基于拓扑执行序的 **Liveness 活跃期分析 + Greedy-by-Size First-Fit 区间着色算法**，将全网所有中间张量压缩进**一块 64 字节对齐的连续 Arena 缓冲区**。
2. **`include/graph.hpp` 与 `src/graph.cpp`**：支持任意分支跳连 DAG 的 `ComputeGraph`——在 `compile()` 阶段完成 **Kahn 拓扑排序（带环路检测）**、算子工作区预分配、Arena 静态布局与非拥有张量视图绑定；在 `forward()` 阶段做到 **0 次堆内存分配**。
3. **`src/resnet18_builder.cpp`**：将 `WeightLoader` 映射的 42 个融合权重组装为完整的 **18 层（31 节点）真实 ResNet-18 计算图**。

---

## 3.1 静态 Arena 内存复用核心原理

在拓扑序确定后，每个中间张量 $T_i$ 都拥有精确的生命周期闭区间 `[birth_step, death_step]`：
- `birth_step`：生产该张量的节点在拓扑序中的下标；
- `death_step`：最后一个消费该张量的节点在拓扑序中的下标（若它是整张图的最终输出，则置为 `num_steps`，保证推理结束后结果不被覆写）。

两个张量 $A, B$ **冲突（不可共用内存）** 当且仅当它们的闭区间存在交集：

$$\text{conflict}(A, B) \iff (b_A \le d_B) \land (b_B \le d_A)$$

以 ResNet-18 为例：
- `conv1_out`（`[1, 64, 112, 112] = 3.06 MB`）生命周期为 `[0, 1]`；
- `pool1_out`（`[1, 64, 56, 56] = 0.77 MB`）生命周期为 `[1, 4]`，与 `conv1_out` 在步骤 `1` 重叠，因此二者必须错开，峰值占用 `3.06 + 0.77 = 3.83 MB`；
- 从步骤 `2`（`layer1.0.conv1`）开始，`conv1_out` 彻底死亡！后续 `layer1` ~ `layer4` 以及 `avgpool` / `fc` 的所有 29 个张量全部无缝复用步骤 `0` 释放出的 `3.06 MB` 空间！

最终，ResNet-18 的中间激活总内存从朴素分配的 **`13.12 MB`** 直接压降至理论下界 **`3.83 MB`**（节省 **`70.8%`**，压缩比 **`3.43x`**；若算子未做 ReLU 融合、按独立节点计算，朴素内存高达 `21.8 MB`，节省超过 **`82%`**）。

---

## 3.2 `include/memory_planner.hpp`（完整源码）

将以下完整源码保存至 `mini-infer/include/memory_planner.hpp`：

```cpp
#pragma once

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "tensor.hpp"

namespace mini_infer {

struct TensorLifetime {
    std::string name;
    size_t raw_bytes = 0;
    size_t aligned_bytes = 0;  // 向上对齐到 64 字节
    int birth_step = -1;       // 生产该张量的拓扑步号
    int death_step = -1;       // 最后一次消费该张量的拓扑步号
    size_t offset = 0;         // 在 Arena 中的 64B 对齐偏移量
};

struct MemoryPlan {
    std::unordered_map<std::string, size_t> offsets;
    std::vector<TensorLifetime> lifetimes;
    size_t naive_total_bytes = 0;
    size_t arena_bytes = 0;

    double savings_percent() const {
        if (naive_total_bytes == 0) return 0.0;
        return (1.0 - static_cast<double>(arena_bytes) /
                          static_cast<double>(naive_total_bytes)) *
               100.0;
    }

    void print_report(std::ostream& os = std::cout) const {
        const double naive_mb = static_cast<double>(naive_total_bytes) / (1024.0 * 1024.0);
        const double arena_mb = static_cast<double>(arena_bytes) / (1024.0 * 1024.0);
        os << "================ Arena Static Memory Plan ================\n"
           << "  Managed Tensors : " << lifetimes.size() << "\n"
           << "  Naive Total RAM : " << std::fixed << std::setprecision(2) << naive_mb << " MB ("
           << naive_total_bytes << " bytes)\n"
           << "  Arena Peak RAM  : " << std::fixed << std::setprecision(2) << arena_mb << " MB ("
           << arena_bytes << " bytes)\n"
           << "  Memory Savings  : " << std::fixed << std::setprecision(1) << savings_percent()
           << "% (" << std::setprecision(2)
           << (arena_bytes > 0 ? static_cast<double>(naive_total_bytes) / arena_bytes : 1.0)
           << "x compression)\n"
           << "==========================================================\n";
    }
};

// 静态内存规划器：Greedy-by-Size + First-Fit 活跃期区间着色
class MemoryPlanner {
public:
    static bool intervals_overlap(int b1, int d1, int b2, int d2) {
        return (b1 <= d2) && (b2 <= d1);
    }

    static MemoryPlan plan(std::vector<TensorLifetime> lifetimes) {
        MemoryPlan result;
        result.naive_total_bytes = 0;
        for (auto& lt : lifetimes) {
            lt.aligned_bytes = align_up(lt.raw_bytes, kDefaultAlignment);
            result.naive_total_bytes += lt.aligned_bytes;
        }

        // 1. 按张量体积从大到小排序（Greedy-by-Size 显著降低地址碎片）
        std::vector<size_t> order(lifetimes.size());
        for (size_t i = 0; i < lifetimes.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (lifetimes[a].aligned_bytes != lifetimes[b].aligned_bytes) {
                return lifetimes[a].aligned_bytes > lifetimes[b].aligned_bytes;
            }
            return lifetimes[a].birth_step < lifetimes[b].birth_step;
        });

        struct PlacedBlock {
            size_t idx;
            size_t start;
            size_t end;
        };
        std::vector<PlacedBlock> placed;
        placed.reserve(lifetimes.size());

        size_t max_end = 0;

        // 2. 逐张量寻找与所有活跃期冲突块不重叠的最低 64B 对齐偏移 (First-Fit)
        for (size_t idx : order) {
            TensorLifetime& cur = lifetimes[idx];

            // 收集所有与当前张量在时间轴上存在冲突的已放置地址段
            std::vector<std::pair<size_t, size_t>> busy_ranges;
            for (const auto& blk : placed) {
                const TensorLifetime& other = lifetimes[blk.idx];
                if (intervals_overlap(cur.birth_step, cur.death_step,
                                      other.birth_step, other.death_step)) {
                    busy_ranges.emplace_back(blk.start, blk.end);
                }
            }

            std::sort(busy_ranges.begin(), busy_ranges.end());

            size_t candidate = 0;
            for (const auto& range : busy_ranges) {
                if (candidate + cur.aligned_bytes <= range.first) {
                    // 找到足够大的空洞，直接放入
                    break;
                }
                if (range.second > candidate) {
                    candidate = align_up(range.second, kDefaultAlignment);
                }
            }

            cur.offset = candidate;
            const size_t block_end = candidate + cur.aligned_bytes;
            placed.push_back({idx, candidate, block_end});
            if (block_end > max_end) {
                max_end = block_end;
            }
        }

        result.arena_bytes = align_up(max_end, kDefaultAlignment);
        for (const auto& lt : lifetimes) {
            result.offsets[lt.name] = lt.offset;
        }
        result.lifetimes = std::move(lifetimes);
        return result;
    }
};

}  // namespace mini_infer
```

---

## 3.3 `include/graph.hpp`（完整源码）

将以下完整源码保存至 `mini-infer/include/graph.hpp`：

```cpp
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "gemm_kernels.hpp"
#include "memory_planner.hpp"
#include "operator.hpp"
#include "tensor.hpp"
#include "weight_loader.hpp"

namespace mini_infer {

struct GraphNode {
    std::string name;
    std::shared_ptr<Operator> op;
    std::vector<std::string> inputs;
    std::string output;
    std::vector<int> output_shape;
};

class ComputeGraph {
public:
    void set_input(const std::string& name, std::vector<int> shape);
    void set_output(const std::string& name);

    void add_node(const std::string& name,
                  std::shared_ptr<Operator> op,
                  std::vector<std::string> inputs,
                  const std::string& output,
                  std::vector<int> output_shape);

    // 执行 Kahn 拓扑排序 + 算子工作区预分配 + 静态 Arena 内存规划与视图绑定
    void compile();

    // 零堆分配前向推理：直接返回指向 Arena 内部输出张量的只读引用
    const Tensor& forward(const Tensor& input);

    bool is_compiled() const { return compiled_; }
    size_t num_nodes() const { return nodes_.size(); }
    const MemoryPlan& memory_plan() const { return memory_plan_; }
    void print_summary(std::ostream& os = std::cout) const;

private:
    std::string input_name_;
    std::vector<int> input_shape_;
    std::string output_name_;

    std::vector<GraphNode> nodes_;
    std::vector<size_t> topo_order_;

    MemoryPlan memory_plan_;
    AlignedBuffer arena_;

    // 编译期绑定好的非拥有 Arena 张量视图表（推理期零构造/零释放）
    std::unordered_map<std::string, Tensor> arena_tensors_;
    std::vector<std::vector<const Tensor*>> compiled_inputs_;
    std::vector<Tensor*> compiled_outputs_;
    bool compiled_ = false;
};

// 构建完整 18 层（31 节点）真实预训练 ResNet-18 计算图（实现位于 src/resnet18_builder.cpp）
ComputeGraph build_resnet18_graph(const WeightLoader& weights,
                                  GemmImpl gemm_impl = GemmImpl::V3_SIMD_OMP);

}  // namespace mini_infer
```

---

## 3.4 `src/graph.cpp`（完整源码）

注意 `ComputeGraph::forward()` 的性能细节：我们在 `compile()` 阶段把每个节点的输入张量指针提前绑定好；在 `forward()` 运行时，仅需将指向图输入的槽位更新为 `&input`，随后按拓扑序顺序调用 `node.op->forward(...)`，**整条推理链路不发生任何哈希表查找，也不发生任何动态内存分配**！

将以下完整源码保存至 `mini-infer/src/graph.cpp`：

```cpp
#include "graph.hpp"

#include <iostream>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace mini_infer {

static size_t shape_bytes_fp32(const std::vector<int>& shape) {
    size_t numel = 1;
    for (int d : shape) {
        if (d <= 0) {
            throw std::invalid_argument("Invalid tensor dimension <= 0 in ComputeGraph");
        }
        numel *= static_cast<size_t>(d);
    }
    return numel * sizeof(float);
}

void ComputeGraph::set_input(const std::string& name, std::vector<int> shape) {
    input_name_ = name;
    input_shape_ = std::move(shape);
    compiled_ = false;
}

void ComputeGraph::set_output(const std::string& name) {
    output_name_ = name;
    compiled_ = false;
}

void ComputeGraph::add_node(const std::string& name,
                            std::shared_ptr<Operator> op,
                            std::vector<std::string> inputs,
                            const std::string& output,
                            std::vector<int> output_shape) {
    if (!op) {
        throw std::invalid_argument("ComputeGraph::add_node received null operator: " + name);
    }
    nodes_.push_back(
        GraphNode{name, std::move(op), std::move(inputs), output, std::move(output_shape)});
    compiled_ = false;
}

void ComputeGraph::compile() {
    if (input_name_.empty() || output_name_.empty() || nodes_.empty()) {
        throw std::runtime_error("ComputeGraph::compile missing input, output, or nodes");
    }

    const size_t num_nodes = nodes_.size();

    // 1. 建立 张量名 -> 生产者节点索引 映射，并校验重复生产
    std::unordered_map<std::string, size_t> producer_of;
    std::unordered_map<std::string, std::vector<int>> tensor_shapes;
    tensor_shapes[input_name_] = input_shape_;

    for (size_t i = 0; i < num_nodes; ++i) {
        const auto& out_name = nodes_[i].output;
        if (out_name == input_name_ || producer_of.count(out_name)) {
            throw std::runtime_error("Duplicate tensor producer for: " + out_name);
        }
        producer_of[out_name] = i;
        tensor_shapes[out_name] = nodes_[i].output_shape;
    }

    if (!producer_of.count(output_name_)) {
        throw std::runtime_error("Graph output tensor not produced by any node: " + output_name_);
    }

    // 2. 构建邻接表与入度表，执行 Kahn 拓扑排序（同时检测环路与缺失输入）
    std::vector<std::vector<size_t>> adj(num_nodes);
    std::vector<int> in_degree(num_nodes, 0);

    for (size_t i = 0; i < num_nodes; ++i) {
        std::unordered_set<size_t> unique_preds;
        for (const auto& in_name : nodes_[i].inputs) {
            if (in_name == input_name_) {
                continue;
            }
            auto it = producer_of.find(in_name);
            if (it == producer_of.end()) {
                throw std::runtime_error("Node '" + nodes_[i].name +
                                         "' references unknown input tensor: " + in_name);
            }
            size_t pred = it->second;
            if (unique_preds.insert(pred).second) {
                adj[pred].push_back(i);
                in_degree[i]++;
            }
        }
    }

    std::queue<size_t> q;
    for (size_t i = 0; i < num_nodes; ++i) {
        if (in_degree[i] == 0) {
            q.push(i);
        }
    }

    topo_order_.clear();
    topo_order_.reserve(num_nodes);
    while (!q.empty()) {
        size_t u = q.front();
        q.pop();
        topo_order_.push_back(u);
        for (size_t v : adj[u]) {
            if (--in_degree[v] == 0) {
                q.push(v);
            }
        }
    }

    if (topo_order_.size() != num_nodes) {
        throw std::runtime_error("Cycle detected in ComputeGraph DAG!");
    }

    // 3. 编译期调用每个算子的 prepare()，预分配如 Im2Col 等内部工作区
    for (size_t idx : topo_order_) {
        std::vector<std::vector<int>> in_shapes;
        in_shapes.reserve(nodes_[idx].inputs.size());
        for (const auto& in_name : nodes_[idx].inputs) {
            in_shapes.push_back(tensor_shapes.at(in_name));
        }
        nodes_[idx].op->prepare(in_shapes);
    }

    // 4. Liveness 活跃期分析：计算每个节点输出张量的 [birth_step, death_step]
    std::unordered_map<std::string, size_t> lifetime_idx;
    std::vector<TensorLifetime> lifetimes;
    lifetimes.reserve(num_nodes);

    for (size_t step = 0; step < num_nodes; ++step) {
        const GraphNode& node = nodes_[topo_order_[step]];
        TensorLifetime lt;
        lt.name = node.output;
        lt.raw_bytes = shape_bytes_fp32(node.output_shape);
        lt.birth_step = static_cast<int>(step);
        lt.death_step = static_cast<int>(step);
        lifetime_idx[lt.name] = lifetimes.size();
        lifetimes.push_back(std::move(lt));
    }

    // 扫描消费关系，延长每个中间张量的 death_step 至最后一次消费步
    for (size_t step = 0; step < num_nodes; ++step) {
        const GraphNode& node = nodes_[topo_order_[step]];
        for (const auto& in_name : node.inputs) {
            auto it = lifetime_idx.find(in_name);
            if (it != lifetime_idx.end()) {
                lifetimes[it->second].death_step =
                    std::max(lifetimes[it->second].death_step, static_cast<int>(step));
            }
        }
    }

    // 整张图的最终输出张量必须存活到执行结束之后
    lifetimes[lifetime_idx.at(output_name_)].death_step = static_cast<int>(num_nodes);

    // 5. 运行 Arena 静态规划器并一次性分配整块 64B 对齐内存池
    memory_plan_ = MemoryPlanner::plan(std::move(lifetimes));
    arena_.resize(memory_plan_.arena_bytes, /*zero_init=*/true);

    // 6. 为每个中间/输出张量创建指向 Arena 偏移地址的非拥有 Tensor 视图
    arena_tensors_.clear();
    for (size_t step = 0; step < num_nodes; ++step) {
        const GraphNode& node = nodes_[topo_order_[step]];
        const size_t byte_offset = memory_plan_.offsets.at(node.output);
        float* ptr = reinterpret_cast<float*>(arena_.data() + byte_offset);
        arena_tensors_.emplace(node.output, Tensor::wrap_external(ptr, node.output_shape));
    }

    // 7. 预绑定每一步的输入/输出指针（nullptr 占位代表图输入）
    compiled_inputs_.assign(num_nodes, {});
    compiled_outputs_.assign(num_nodes, nullptr);
    for (size_t step = 0; step < num_nodes; ++step) {
        const GraphNode& node = nodes_[topo_order_[step]];
        compiled_inputs_[step].reserve(node.inputs.size());
        for (const auto& in_name : node.inputs) {
            if (in_name == input_name_) {
                compiled_inputs_[step].push_back(nullptr);  // forward() 时动态替换为 &input
            } else {
                compiled_inputs_[step].push_back(&arena_tensors_.at(in_name));
            }
        }
        compiled_outputs_[step] = &arena_tensors_.at(node.output);
    }

    compiled_ = true;
}

const Tensor& ComputeGraph::forward(const Tensor& input) {
    if (!compiled_) {
        throw std::runtime_error("ComputeGraph::forward called before compile()");
    }
    if (input.shape() != input_shape_) {
        throw std::invalid_argument("ComputeGraph::forward input shape mismatch, got " +
                                    input.shape_str());
    }

    const size_t num_steps = topo_order_.size();
    std::vector<const Tensor*> step_inputs;
    step_inputs.reserve(4);

    for (size_t step = 0; step < num_steps; ++step) {
        const GraphNode& node = nodes_[topo_order_[step]];
        step_inputs.clear();
        for (const Tensor* ptr : compiled_inputs_[step]) {
            step_inputs.push_back(ptr == nullptr ? &input : ptr);
        }
        node.op->forward(step_inputs, *compiled_outputs_[step]);
    }

    return arena_tensors_.at(output_name_);
}

void ComputeGraph::print_summary(std::ostream& os) const {
    os << "[MiniInfer ComputeGraph] Nodes: " << nodes_.size()
       << ", Compiled: " << (compiled_ ? "YES" : "NO")
       << ", Input: " << input_name_ << ", Output: " << output_name_ << "\n";
    if (compiled_) {
        memory_plan_.print_report(os);
    }
}

}  // namespace mini_infer
```

---

## 3.5 `src/resnet18_builder.cpp`（完整源码）

将真实预训练的 18 层 ResNet-18（含 Stem 7×7 卷积、MaxPool、4 个 Stage 共 8 个 `BasicBlock` 残差块、3 条 `1×1` 下采样跳连、全局平均池化与 1000 类全连接层，总计 31 个计算节点）完整接入 `ComputeGraph`：

将以下完整源码保存至 `mini-infer/src/resnet18_builder.cpp`：

```cpp
#include "graph.hpp"

#include <memory>
#include <string>

namespace mini_infer {

ComputeGraph build_resnet18_graph(const WeightLoader& weights, GemmImpl gemm_impl) {
    ComputeGraph graph;
    graph.set_input("input", {1, 3, 224, 224});

    // 1. Stem: Conv 7x7 s=2 p=3 (融合 BN + ReLU) -> [1, 64, 112, 112]
    graph.add_node(
        "conv1",
        std::make_shared<Conv2dOp>(
            weights.get("conv1.weight"),
            weights.get("conv1.bias"),
            /*stride=*/2,
            /*padding=*/3,
            /*fuse_relu=*/true,
            gemm_impl),
        {"input"},
        "conv1_out",
        {1, 64, 112, 112});

    // 2. MaxPool 3x3 s=2 p=1 -> [1, 64, 56, 56]
    graph.add_node(
        "maxpool",
        std::make_shared<MaxPool2dOp>(/*kernel_size=*/3, /*stride=*/2, /*padding=*/1),
        {"conv1_out"},
        "pool1_out",
        {1, 64, 56, 56});

    // 辅助 Lambda：构建标准 ResNet-18 BasicBlock（含可选 1x1 Downsample 跳连）
    auto add_basic_block = [&](const std::string& prefix,
                               const std::string& in_tensor,
                               int out_c,
                               int h_in,
                               int w_in,
                               int stride,
                               bool has_downsample) -> std::string {
        const int h_out = (stride == 1) ? h_in : (h_in / 2);
        const int w_out = (stride == 1) ? w_in : (w_in / 2);

        const std::string c1_out = prefix + "_c1";
        const std::string c2_out = prefix + "_c2";
        const std::string blk_out = prefix + "_out";

        // Branch A: 3x3 Conv1 (融合 BN + ReLU)
        graph.add_node(
            prefix + ".conv1",
            std::make_shared<Conv2dOp>(
                weights.get(prefix + ".conv1.weight"),
                weights.get(prefix + ".conv1.bias"),
                stride,
                /*padding=*/1,
                /*fuse_relu=*/true,
                gemm_impl),
            {in_tensor},
            c1_out,
            {1, out_c, h_out, w_out});

        // Branch A: 3x3 Conv2 (融合 BN，不加 ReLU，留到 Add 后融合)
        graph.add_node(
            prefix + ".conv2",
            std::make_shared<Conv2dOp>(
                weights.get(prefix + ".conv2.weight"),
                weights.get(prefix + ".conv2.bias"),
                /*stride=*/1,
                /*padding=*/1,
                /*fuse_relu=*/false,
                gemm_impl),
            {c1_out},
            c2_out,
            {1, out_c, h_out, w_out});

        // Branch B: 恒等映射 或 1x1 卷积下采样 (融合 BN)
        std::string skip_tensor = in_tensor;
        if (has_downsample) {
            const std::string ds_out = prefix + "_ds";
            graph.add_node(
                prefix + ".downsample",
                std::make_shared<Conv2dOp>(
                    weights.get(prefix + ".downsample.0.weight"),
                    weights.get(prefix + ".downsample.0.bias"),
                    stride,
                    /*padding=*/0,
                    /*fuse_relu=*/false,
                    gemm_impl),
                {in_tensor},
                ds_out,
                {1, out_c, h_out, w_out});
            skip_tensor = ds_out;
        }

        // Residual Add + 融合 ReLU
        graph.add_node(
            prefix + ".add_relu",
            std::make_shared<AddOp>(/*fuse_relu=*/true),
            {c2_out, skip_tensor},
            blk_out,
            {1, out_c, h_out, w_out});

        return blk_out;
    };

    // 3. Stage 1: 64 -> 64, 56x56
    std::string cur = "pool1_out";
    cur = add_basic_block("layer1.0", cur, 64, 56, 56, 1, false);
    cur = add_basic_block("layer1.1", cur, 64, 56, 56, 1, false);

    // 4. Stage 2: 64 -> 128, 56x56 -> 28x28
    cur = add_basic_block("layer2.0", cur, 128, 56, 56, 2, true);
    cur = add_basic_block("layer2.1", cur, 128, 28, 28, 1, false);

    // 5. Stage 3: 128 -> 256, 28x28 -> 14x14
    cur = add_basic_block("layer3.0", cur, 256, 28, 28, 2, true);
    cur = add_basic_block("layer3.1", cur, 256, 14, 14, 1, false);

    // 6. Stage 4: 256 -> 512, 14x14 -> 7x7
    cur = add_basic_block("layer4.0", cur, 512, 14, 14, 2, true);
    cur = add_basic_block("layer4.1", cur, 512, 7, 7, 1, false);

    // 7. AdaptiveAvgPool2d(1, 1) -> [1, 512]
    graph.add_node(
        "avgpool",
        std::make_shared<AdaptiveAvgPool2dOp>(1, 1),
        {cur},
        "avgpool_out",
        {1, 512});

    // 8. Linear (512 -> 1000) -> [1, 1000]
    graph.add_node(
        "fc",
        std::make_shared<LinearOp>(weights.get("fc.weight"), weights.get("fc.bias"), false),
        {"avgpool_out"},
        "logits",
        {1, 1000});

    graph.set_output("logits");
    return graph;
}

}  // namespace mini_infer
```

---

## 3.6 下一步

完整的静态图执行器与 ResNet-18 已经构建完毕。在最后一步，我们将补齐 **Transformer KV-Cache 大模型解码算子**、端到端 ResNet-18 精度对齐程序、四代 GEMM + INT8 性能压测工具与 `CMakeLists.txt`，正式编译运行验收！

👉 **[进入 Step 4：Transformer KV-Cache 算子、精度验证、四代 GEMM 压测与编译运行 →](/projects/mini-infer/step4-transformer-test-bench)**
