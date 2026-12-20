# 第 09 章：端侧大模型（SLM / VLM）本地部署与极致压缩

> **本章核心目标**：2025—2026 年端侧最火热的增量岗位莫过于 **智能座舱、AI PC、手机与具身机器人的端侧小大模型（1B ~ 7B SLM / VLM）部署**。本章带你吃透大模型两阶段性能特征、`GGUF / AWQ / GPTQ` 极低比特量化，以及用纯 C/C++ 调用 `llama.cpp` 与芯片 NPU（`RKLLM` / `MNN-LLM`）实现毫秒级流式输出。

---

## 一、 视觉模型部署 vs 端侧大模型部署：思维必须切换的三个地方

| 维度 | 传统视觉模型（YOLO / ResNet） | 端侧小大模型（Qwen2.5/3 1.5B~7B / Llama） |
| :--- | :--- | :--- |
| **执行次数** | 单张图只跑 **1 次** 前向传播 | 生成一句话要循环跑 **几十到几百次** 自回归前向传播 |
| **性能核心指标** | 单帧总延迟（ms）与吞吐帧率（FPS） | **首字延迟 TTFT**（Time To First Token）+ **解码速度 TPS**（Tokens/s） |
| **两阶段瓶颈分裂** | 全程偏向混合或算力受限 | **Prefill 阶段极度吃算力**（并行算整段 Prompt）；**Decode 阶段极度卡内存带宽**（每次只算 1 个词却要搬运全部权重） |
| **量化主流方案** | `W8A8`（权重 INT8 + 激活 INT8） | **`W4A16` / `W4A8`**（权重 4-bit 分组量化省带宽，激活保留 FP16/INT8 保智商！） |

---

## 二、 为什么大模型必须用 `W4A16` 分组量化（Group-wise Quantization）？

以一个 **3B（30 亿参数）** 的端侧语言模型为例：
- 如果存成 `FP16`（2 Bytes/参数）：仅权重就要占 **$3 \times 2 = 6.0 \text{ GB}$**，4GB 内存的边缘板直接 OOM，且在 25 GB/s 带宽下每秒最多只能吐出 $25 / 6 \approx 4 \text{ tokens/s}$（卡顿到无法交互）。
- 采用 **4-bit 分组量化（如 `GGUF Q4_K_M` 或 `AWQ INT4`，每 32 或 128 个相邻权重共享一组 Scale/Min）**：
  - 平均每个参数仅占约 **0.56 Bytes**，3B 模型体积骤降至 **1.68 GB**！
  - 相同内存带宽下，Decode 生成速度直接跃升至 **13 ~ 18 tokens/s**（超过人类阅读语速），且智商保留率高达 **97%+**！

### 三大端侧大模型量化派系怎么选？
1. **`GGUF K-Quants`（`llama.cpp` 生态标准）**：无需校准集或结合 `imatrix`（重要性矩阵）对高敏感投影层分配 5/6-bit、普通层分配 4-bit（如最经典的黄金档位 **`Q4_K_M`**），在 ARM CPU（NEON DotProd / KleidiAI）、Apple Metal 与桌面 GPU 上开箱即跑。
2. **`AWQ`（Activation-aware Weight Quantization）**：观察到权重里只有 **1% 对应大幅值激活通道的显著权重**决定模型智商！通过按激活幅值对权重通道做等价缩放保护后再压 INT4，是车载 Orin（`TensorRT-LLM` / `TinyChat`）与手机 NPU 的最爱。
3. **芯片原厂端侧 LLM 引擎（`RKLLM` / 高通 `Genie` / `MNN-LLM`）**：针对 SoC 内部 NPU 专门做了 `W4A16` 或 `W8A8` 硬件解码核，能把 CPU 彻底解放出来给业务线程，同时功耗比纯 CPU 跑降低一半以上。

---

## 三、 纯 C/C++ 调用 `llama.cpp` 原生 API 实现流式推理引擎

很多初学者只会敲命令行 `./llama-cli -m qwen.gguf -p "你好"`，但真正的端侧产品（车载语音助手、工业离线问答终端、机器人任务规划器）需要你**把 `libllama` 静态/动态链接进 C++ 主程序，精细控制 KV Cache 与 Token 流式回调**。

下面给出基于现代 `llama.cpp` C API 的精简流式生成核心骨架：

```cpp
// edge_llm_runner.cpp
// 编译示例: g++ -std=c++17 -O3 edge_llm_runner.cpp -I/path/to/llama.cpp/include -L/path/to/build -lllama -lggml -o edge_llm
#include "llama.h"
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

class EdgeLlmEngine {
public:
    EdgeLlmEngine(const std::string& gguf_path, int n_ctx = 2048, int n_threads = 4) {
        llama_backend_init();

        llama_model_params mparams = llama_model_default_params();
        mparams.use_mmap = true; // 利用 OS mmap 按需零拷贝映射权重文件，秒级冷启动！
        model_ = llama_model_load_from_file(gguf_path.c_str(), mparams);
        if (!model_) throw std::runtime_error("Failed to load GGUF model: " + gguf_path);

        vocab_ = llama_model_get_vocab(model_);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = n_ctx;
        cparams.n_batch = 512;
        cparams.n_threads = n_threads;       // Decode 单步线程数（建议等于物理大核数！）
        cparams.n_threads_batch = n_threads; // Prefill 批处理线程数
        ctx_ = llama_init_from_model(model_, cparams);
        if (!ctx_) throw std::runtime_error("Failed to create llama_context");

        // 构建轻量级采样器链：Temperature -> Top-P -> Greedy/Dist
        auto sparams = llama_sampler_chain_default_params();
        sampler_ = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(sampler_, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(sampler_, llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(sampler_, llama_sampler_init_temp(0.6f));
        llama_sampler_chain_add(sampler_, llama_sampler_init_dist(42));
    }

    ~EdgeLlmEngine() {
        if (sampler_) llama_sampler_free(sampler_);
        if (ctx_) llama_free(ctx_);
        if (model_) llama_model_free(model_);
        llama_backend_free();
    }

    void generate_stream(
        const std::string& prompt,
        int max_new_tokens,
        const std::function<bool(const std::string&)>& on_token
    ) {
        // 1. Tokenize 输入 Prompt
        int n_prompt = -llama_tokenize(vocab_, prompt.c_str(), prompt.size(), nullptr, 0, true, true);
        std::vector<llama_token> tokens(n_prompt);
        llama_tokenize(vocab_, prompt.c_str(), prompt.size(), tokens.data(), tokens.size(), true, true);

        // 2. Prefill 阶段：一次性并行评估整段 Prompt，填充 KV Cache
        llama_batch batch = llama_batch_get_one(tokens.data(), tokens.size());
        if (llama_decode(ctx_, batch) != 0) {
            throw std::runtime_error("llama_decode prefill failed");
        }

        // 3. Decode 自回归循环：每次生成 1 个新 Token 并实时回调流式输出
        for (int step = 0; step < max_new_tokens; ++step) {
            llama_token new_id = llama_sampler_sample(sampler_, ctx_, -1);
            if (llama_vocab_is_eog(vocab_, new_id)) break; // 遇到 <|im_end|> 等结束符停止

            char piece[128];
            int n = llama_token_to_piece(vocab_, new_id, piece, sizeof(piece), 0, true);
            if (n > 0) {
                if (!on_token(std::string(piece, n))) break; // 支持外部随时打断生成！
            }

            batch = llama_batch_get_one(&new_id, 1);
            if (llama_decode(ctx_, batch) != 0) break;
        }
    }

private:
    llama_model* model_{nullptr};
    const llama_vocab* vocab_{nullptr};
    llama_context* ctx_{nullptr};
    llama_sampler* sampler_{nullptr};
};
```

---

## 四、 端侧大模型三大工程优化技巧（面试高分加分项）

1. **线程数绝不是越多越好**：在 4 大核 + 4 小核的 ARM SoC 上，把 `n_threads` 设为 **4（仅跑大核）** 往往比设为 8 快 **30%~50%**！因为 Decode 阶段卡在内存带宽，4 个大核早已把内存控制器打满，拉上 4 个慢速小核只会导致所有线程在同步屏障（Barrier）处干等最慢的小核！
2. **System Prompt 前缀缓存（Prefix Caching）**：智能终端往往有一段长达 500 字的固定人设或函数调用 JSON Schema。将这段固定前缀算出的 `KV Cache` 常驻内存（或 `llama_state_save_file` 落盘），用户每次提问只需 Prefill 新增的那十几字问题，**首字延迟（TTFT）直接从 1.5 秒压到 150 毫秒以内**！
3. **语法约束采样（GBNF Grammar / Structured JSON）**：让 1.5B 小模型控制硬件开关或生成工业指令时，开启 `llama_sampler_init_grammar` 强制约束状态机只允许采样合法 JSON Token，实现 **100% 零格式错误解析**。
