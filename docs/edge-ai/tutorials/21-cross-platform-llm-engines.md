---
title: 第 21 章：跨端 LLM 推理引擎横评：ExecuTorch、MNN-LLM、LiteRT-LM 与 RKLLM
description: 2026 端侧大模型引擎全面横评（llama.cpp、ExecuTorch、MNN-LLM、LiteRT-LM、RKLLM、MLC-LLM 与 vLLM/SGLang）、混合架构（Gated DeltaNet/QSA/MoE/PLE）兼容性核查清单、按目标硬件的选型决策树，以及 RKLLM、MNN-LLM、ExecuTorch、LiteRT-LM 端到端转换与 C++ 运行时调用实战走查。
---

# 第 21 章：跨端 LLM 推理引擎横评：`ExecuTorch`、`MNN-LLM`、`LiteRT-LM` 与 `RKLLM`

> **本章工程定位**：学会 `llama.cpp` 可以解决 70% 的本地部署问题，但当你面对**手机 App（Android Snapdragon / iOS Apple Silicon）、国产嵌入式 NPU 工控板（RK3588 / RK3576）、浏览器 WebGPU 或多卡边缘服务器**时，不同引擎在算子覆盖、NPU 调度、包体大小和约束解码上的差异会直接决定项目能否按期交付。本章帮你建立一套不盲从宣传、直击工程痛点的选型与集成框架。
>
> **前置知识衔接**：[第 18 章：通用与移动端推理引擎（ORT/ncnn/TensorRT）](/edge-ai/tutorials/18-ort-ncnn-tensorrt) · [第 19 章：国产 NPU 架构与 RK3588 RKNN 零拷贝](/edge-ai/tutorials/19-npu-rknn-zero-copy) · [第 20 章：llama.cpp 原生 C/C++ API](/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload)

---

## 21.1 2026 端侧大模型推理引擎全景横评矩阵

下表覆盖当前工业界最主流的 7 套本地 / 端侧 LLM 推理技术栈（附本地服务器对照基准 `vLLM` / `SGLang`）：

| 引擎 | 模型格式 | 主导生态 / 定位 | 核心硬件后端 | 典型量化路线 | 约束解码 / 工具调用 | 多模态与架构跟进 | 核心优势 | 常见短板 / 工程陷阱 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`llama.cpp`** | `.gguf` | `ggml-org` 开源社区，C/C++ 通用事实标准 | CPU (AVX/NEON/KleidiAI)、CUDA、Vulkan、Metal、ROCm | `Q4_K_M`、`Q8_0`、`IQ4_XS`、`MXFP4` 等全族系 | 原生 GBNF、JSON Schema 转文法（部分分支支持 `LLGuidance`） | **Day-0 跟进最快**（Hybrid DeltaNet / QSA / MoE / PLE / ViT 投影） | 单文件零依赖、交叉编译友好、混合架构与 MoE CPU/GPU 卸载最成熟 | 移动端 NPU（高通 QNN/联发科/瑞芯微 NPU）不是主战场；高并发批量吞吐弱于 `vLLM` |
| **`ExecuTorch`** | `.pte` | **Meta**，PyTorch 原生端侧栈（2026 已演进至 **`1.6 / 1.7`**） | XNNPACK (CPU/KleidiAI)、Apple CoreML/MLX、Qualcomm QNN、NXP Neutron、Ethos-U、Vulkan | PT2E / TorchAO（W8A8 / 亚字节量化） | 上层 Runner 组合（支持投机解码与 KV 框如 Muse Glimmer） | 新增**免 PyTorch Python 运行时**（NumPy/DLPack）与 Llama/VLM 支持 | `.pte` 静态内存规划、极致可控包体、直通 `PyTorch → 手机/MCU NPU` | 动态图/新混合算子导出较敏感，高通 QNN 离线版本耦合较严 |
| **`MNN-LLM`** | `.mnn` + weight | **阿里巴巴**，移动端轻量全栈框架 | ARM CPU (FP16/INT8/DotProd)、Metal、OpenCL、Vulkan、CUDA | INT4/INT8 Group-wise 权重量化 | 支持词表/JSON 基础约束（复杂工具调用多在应用层补充） | 对 Qwen / Llama / DeepSeek 蒸馏及常见多模态有良好国内落地支持 | 国内移动端与嵌入式 C++ 接入轻量、单机 CPU/OpenCL 性能口碑优异 | 对最新冷门混合架构（如大型 PLE / 复杂稀疏 MoE 卸载）支持滞后于 `llama.cpp` |
| **`LiteRT-LM`** | `.litertlm` | **Google AI Edge**（原 TFLite / MediaPipe 演进） | Android/iOS CPU、GPU (OpenCL/Metal/WebGPU)、Pixel TPU / 部分 NPU Delegate | INT4/INT8 块量化、混合精度 | **内置 `LLGuidance`** 高速结构化输出 / Tool Calling | 一体化容器打包模型+分词器+模板，覆盖 Gemma / Qwen 等与多模态 | 移动端、IoT、**WebGPU 浏览器**跨端统一，容器封装干净、`LLGuidance` 强悍 | 定制化低层张量放置（如类似 `llama.cpp -ot`）灵活度不如原生 `ggml` |
| **`RKLLM`** | `.rkllm` | **瑞芯微官方**（`rknn-llm v2.0.0+` 原生支持 Ubuntu 24.04 + Python 3.12） | **RK3588 / RK3576 / RK3562 等瑞芯微 NPU** | **W4A16 / W8A8**（组量化，如 `w4a16_g128`） | 主要依赖 prompt 模板与业务层解析（无内置复杂 GBNF） | 面向主流开源 Dense SLM（如 Qwen2.5/3 系列及部分 VLM；x86 建工具加 `BUILD_CUDA_EXT=0`） | **直接跑在 3–6 TOPS NPU 上**，释放 A76 大核供视觉/通信主控并发使用 | **离线转换严格受白名单架构限制**；不支持大 MoE；LPDDR 带宽是硬天花板 |
| **`MLC-LLM`** | TVM 编译库 + 分片 | TVM / OctoAI 开源编译器栈 | CUDA、Metal、Vulkan、WebGPU、Android OpenCL、ROCm | AWQ / Group INT4/INT3 | 内置 XGrammar 等高速 FSM 约束引擎 | 支持常见 Dense 与部分 MoE，依赖 TVM 图定义 | 算子融合编译器上限高，**WebGPU / 跨平台统一部署**能力出色 | 编译时间长、TVM 工具链调试门槛高，面对 Day-0 怪异算子改图成本大 |
| **`vLLM` / `SGLang`** | SafeTensors / FP8 / AWQ | 本地工作站 / 边缘服务器基准 | NVIDIA CUDA、ROCm（多卡 TP/EP） | FP8、AWQ/GPTQ INT4、NVFP4 / MXFP4 | 原生支持 `XGrammar` / `LLGuidance` / Tool Parser | **多并发 Continuous Batching**、PagedAttention / RadixAttention | 高并发吞吐、前缀缓存共享（Radix/APC）与 OpenAI API 生态无敌 | 强依赖 Python + 大体量 CUDA/Triton，无法嵌入无 GPU 嵌入式板卡 |

> **一句话定位**：**`llama.cpp`** 赢在架构兼容性、内存分层与 C++ 直嵌自由度；**`ExecuTorch`** 赢在 PyTorch/高通/苹果原生移动端闭环；**`MNN-LLM`** 赢在轻量级中文端侧/移动 CPU+GPU 工程效率；**`LiteRT-LM`** 赢在 `.litertlm` 一体化跨端（含 WebGPU）与内置 `LLGuidance`；**`RKLLM`** 赢在国产工业板 NPU 卸载；**`vLLM`/`SGLang`** 则是多并发工作站/机房基准。

---

## 21.2 混合架构与 MoE 兼容性核查清单（选型前必查！）

在 2026 年，拿一个新模型（比如 **`Qwen4-35B-A3B`** 的 `Gated DeltaNet + QSA + Gated Residuals + MoE + PLE + MTP`）直接砸给某个端侧引擎，最常见的翻车不是慢，而是**根本转不过去，或者隐式回退到 CPU 慢十倍**！

选型评审前，请逐项勾选以下 **7 项硬核核查清单**：

1. **线性注意力 / 循环状态算子覆盖（`Gated DeltaNet`）**：
   - 是否原生实现了分块并行 Prefill（Chunkwise Delta Rule）和单步递推 Decode（Recurrent Update）？
   - 是否包含因果短卷积（`Conv1d` 滑动状态缓冲）以及对应的 FP32 状态累加精度保护？
2. **稀疏注意力与动态索引（`QSA`）**：
   - 引擎是否支持按块打分选 Top-K 的动态稀疏注意力掩码？固定静态图编译器（如部分 NPU/AOT 栈）在动态索引上往往被迫退化回稠密 $O(L^2)$ 或直接报错。
3. **稀疏 MoE 路由与权重卸载**：
   - 是否支持 `Top-K` 动态专家路由、Group GEMM（合并小专家批次避免 launch 风暴）？
   - 当总权重超过 VRAM/NPU 专享内存时，是否支持把冷专家驻留 Host RAM 且保持 Attention/Router 在加速器上？
4. **超大辅助查表（`PLE` / `Engram` n-gram table）**：
   - 能否独立分片挂载、`mmap` 零拷贝查行（Gather），而不把 10–20 GB 查表硬塞进 NPU SRAM 或 GPU VRAM？
5. **多模态 Vision Encoder 与跨后端衔接**：
   - 动态分辨率 Patching + ViT + Projector 是否在同一容器/引擎中打通？还是需要自己用 `ONNX/RKNN` 跑 ViT 再把 embedding 数组喂给 LLM？
6. **KV Cache 与 Recurrent State 快照/回滚 API**：
   - 当用户撤销上一轮、或系统要复用固定工具说明书前缀时，能否**连同循环状态一起**序列化和恢复？（纯 KV 截断 API 对 Hybrid 模型会悄悄损坏状态！）
7. **CPU Fallback 透明性与真实算子剖析**：
   - 引擎是否提供逐算子后端归属日志（如 `llama.cpp` 的图分配日志、`ExecuTorch` 的 partition report、`RKLLM/RKNN` 的算子回退检查）？千万别只信宣传页上的“已支持模型列表”！

### 主流引擎面对 2026 新型架构的支持态势速览

| 核查项 | `llama.cpp` | `ExecuTorch` | `MNN-LLM` | `LiteRT-LM` | `RKLLM` | `vLLM` / `SGLang` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Dense Transformer (`Qwen2.5/3`, `Gemma`) | 原生完善 | 原生完善 | 原生完善 | 原生完善 | 原生完善（白名单版本） | 原生完善 |
| `Gated DeltaNet` 混合线性层 | 原生完善 | 需核对导出插件与目标 Delegate | 需核对目标版本 release note | 需核对目标版本模型支持表 | 多数旧版工具链受限 | 主流版本原生完善 |
| `QSA` 稀疏注意力 | 较快跟进 | 静态图 NPU 后端常受限 | 视版本而定 | 视版本而定 | 暂不适合动态稀疏图 | 较快跟进 |
| 大型 MoE + Host RAM 专家卸载 | **行业标杆**（`-ot` / `--n-cpu-moe`） | 偏向端侧小/中模型 | 移动端内存受限，非主打 | 偏向移动端小/中模型 | 不适合 | 侧重多卡 EP/GPU 全载 |
| `PLE` / `Engram` 外置查表分片 | **支持良好**（`--ple`） | 需自定义分片适配 | 需核对最新版本 | 视容器规格而定 | 不支持 | 主流版本陆续支持 |
| 显式 Hybrid 状态快照/恢复 | **支持**（`llama_state_seq_*`） | 需上层自研封装 | 有限支持 | 由 Session/Cache 层托管 | 受限于 SDK 黑盒接口 | Radix/APC 服务器端托管 |

> **工程提醒**：端侧引擎每季度都在迭代。上表给出的是**设计基因与架构取舍**；真正立项锁定版本时，务必用目标模型跑一遍 `convert → load → 1024-token prefill → 128-token decode → multi-turn reset` 最小冒烟验证。

---

## 21.3 按目标硬件的选型决策树

```mermaid
flowchart TD
    A["确定端侧 LLM 目标部署平台"] --> B{"目标硬件类型?"}
    B -->|"Android Snapdragon / 手机 App"| C{"是否强依赖 PyTorch 导出或 Google 生态?"}
    C -->|"PyTorch / 高通 QNN"| D["ExecuTorch (.pte + QNN/XNNPACK)"]
    C -->|"需要内置 LLGuidance 或跨 WebGPU"| E["LiteRT-LM (.litertlm)"]
    C -->|"轻量中文端侧 CPU/OpenCL"| F["MNN-LLM (.mnn)"]

    B -->|"iOS Apple Silicon"| G{"是否追求极致可控与混合架构?"}
    G -->|"是 (Metal 直跑 GGUF)"| H["llama.cpp (Metal)"]
    G -->|"PyTorch 闭环 / CoreML"| I["ExecuTorch (Metal/CoreML)"]

    B -->|"RK3588 / RK3576 工业板卡"| J{"模型是否为白名单 Dense SLM (0.5B~3B)?"}
    J -->|"是，且 CPU 大核需留给视觉/通信"| K["RKLLM (.rkllm, NPU W4A16)"]
    J -->|"否 (需混合架构 / 强 GBNF / 自定义量化)"| L["llama.cpp (ARM64 KleidiAI + A76 绑核)"]

    B -->|"Windows / Linux AI PC"| M{"主要运行模式?"}
    M -->|"C++ 桌面直嵌 / MoE 混部"| N["llama.cpp (Vulkan / CUDA / AVX)"]
    M -->|"浏览器内离线运行"| O["LiteRT-LM / MLC-LLM (WebGPU)"]

    B -->|"NVIDIA Jetson Orin"| P{"单路嵌入式 vs 多路并发?"}
    P -->|"单路低内存/直连 C++"| Q["llama.cpp (CUDA SM87)"]
    P -->|"多路并发/高吞吐服务"| R["vLLM / SGLang / TensorRT-LLM"]

    B -->|"本地工作站 / 边缘服务器"| S{"单用户大 MoE 混部 vs 多并发 API?"}
    S -->|"单卡+大 RAM 跑 Qwen4-35B / Mistral-5"| T["llama.cpp (-ot / --n-cpu-moe / --lazy-mode auto)"]
    S -->|"多卡高并发 API 服务"| U["vLLM / SGLang"]
```

---

## 21.4 四大跨端引擎端到端集成走查

下面按统一的“**离线转换命令 → C++ 运行时最小调用范式 → 关键坑点**”三段式，横向对比四大跨端引擎。

### 21.4.1 `RKLLM`（`.rkllm` on RK3588 NPU）

#### 1. x86 开发机离线转换（`rkllm-toolkit`）

```python
# convert_to_rkllm.py (x86_64 Linux 开发机运行，需匹配板端 librkllmrt.so 大版本！)
from rkllm.api import RKLLM

MODEL_DIR  = "./Qwen2.5-1.5B-Instruct"
OUTPUT_BIN = "./qwen2.5_1.5b_w8a8_rk3588.rkllm"

llm = RKLLM()
assert llm.load_huggingface(model=MODEL_DIR, device="cpu") == 0

# RK3588 常用 w8a8（精度稳）或 w4a16_g128（带宽省、更适合 3B~7B）
assert llm.build(
    do_quantization=True,
    optimization_level=1,
    quantized_dtype="w8a8",          # 可选: w8a8 / w4a16_g128 / w4a16_g64 等
    quantized_algorithm="normal",
    target_platform="rk3588",        # RK3576 请改为 "rk3576"
    num_npu_core=3,                  # RK3588 为 3 核 NPU；若要留 1 核给 RKNN 视觉可设为 2！
    extra_qparams=None,
    dataset=None,                    # 生产推荐传入 JSON 校准集降低掉点
) == 0

assert llm.export_rkllm(OUTPUT_BIN) == 0
llm.release()
```

#### 2. 板端 C++ 运行时调用范式（`librkllmrt.so`）

```cpp
#include "rkllm.h"
#include <cstring>
#include <iostream>

int on_rkllm_result(RKLLMResult* result, void* /*userdata*/, LLMCallState state) {
    if (state == RKLLM_RUN_NORMAL && result && result->text) {
        std::cout << result->text << std::flush;
    } else if (state == RKLLM_RUN_FINISH) {
        std::cout << "\n[RKLLM] Finish\n";
    } else if (state == RKLLM_RUN_ERROR) {
        std::cerr << "\n[RKLLM] Error\n";
    }
    return 0; // 返回非 0 可通知运行时中止本轮生成（视具体 SDK 版本而定）
}

int main() {
    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path       = "./qwen2.5_1.5b_w8a8_rk3588.rkllm";
    param.max_context_len  = 2048;
    param.max_new_tokens   = 512;
    param.top_k            = 1;     // 工控/确定性输出推荐低温度或 top_k=1
    param.temperature      = 0.2f;
    param.skip_special_token = true;

    LLMHandle handle = nullptr;
    if (rkllm_init(&handle, &param, on_rkllm_result) != 0) {
        std::cerr << "rkllm_init failed\n";
        return 1;
    }

    // 显式对齐模型训练时的 Chat Template
    rkllm_set_chat_template(
        handle,
        "<|im_start|>system\n你是电力网关本地诊断助手。<|im_end|>\n",
        "<|im_start|>user\n",
        "<|im_end|>\n<|im_start|>assistant\n");

    RKLLMInput input{};
    input.input_type   = RKLLM_INPUT_PROMPT;
    input.prompt_input = "说明 104 规约中总召唤命令的典型流程。";

    RKLLMInferParam infer{};
    infer.mode         = RKLLM_INFER_GENERATE;
    infer.keep_history = 0;

    rkllm_run(handle, &input, &infer, nullptr);
    rkllm_destroy(handle);
    return 0;
}
```

> **RK3588 实战坑点**：
> 1. **`librkllmrt.so` 与 `rkllm-toolkit` 版本强绑定**，升级 SDK 后往往需要重新导出 `.rkllm`。
> 2. **双管线核资源规划**：若同一块 RK3588 同时跑 `RKNN` YOLO 视觉检测（占 1 核或 2 核）和 `RKLLM` 对话，务必核对 `num_npu_core` 与驱动层 `rknpu` 版本（避免 NPU 调度饥饿拖死 30 FPS 视觉主链路）。
> 3. **带宽上限意识**：RK3588 的 LPDDR4X/5 实际有效带宽约 `25–35 GB/s`；哪怕 NPU 算力是 6 TOPS，跑 7B `W4A16`（约 `3.5–4 GB` 权重）理论 Decode 速度上限仍被带宽锁在个位数 TPS。工业板卡推荐优先选 **`0.8B / 1.5B / 2B`** 级模型！

---

### 21.4.2 `MNN-LLM`（`.mnn`）

#### 1. 导出转换命令（`llmexport.py`）

```bash
# 在 MNN 仓 transformers/llm/export 下执行
python3 llmexport.py \
  --path ./Qwen2.5-1.5B-Instruct \
  --export mnn \
  --dst_path ./qwen2.5_1.5b_mnn_4bit \
  --quant_bit 4 \
  --quant_block 64 \
  --lm_quant_bit 8
```

产出目录中通常包含 `llm.mnn`、`llm.mnn.weight`、`config.json`、`llm_config.json` 以及 `tokenizer.txt`。

#### 2. C++ 运行时调用范式

```cpp
#include "llm/llm.hpp"
#include <iostream>
#include <memory>

int main() {
    using MNN::Transformer::Llm;
    std::unique_ptr<Llm> llm(Llm::createLLM("./qwen2.5_1.5b_mnn_4bit/config.json"));
    if (!llm) return 1;

    // 可选：在 load() 前通过 set_config 覆盖线程数、后端与量化 KV 策略
    llm->set_config(R"({
        "backend_type": "cpu",
        "thread_num": 4,
        "precision": "low",
        "use_mmap": true
    })");

    llm->load();

    // 传入输出流即可自动流式吐字，并可在之后通过 getContext() 获取 TTFT/TPS 统计
    llm->response("列举 Modbus RTU 与 Modbus TCP 的帧头差异。", &std::cout, nullptr, 256);
    std::cout << "\n";
    llm->reset();
    return 0;
}
```

> **提示**：在移动端/嵌入式 ARM 平台，MNN 的 `config.json` 支持将 `"backend_type"` 切换为 `"opencl"` 或 `"metal"`；若为小模型（`<= 1.5B`）且 CPU 具 `DotProd`/`FP16`，`cpu` + `thread_num = P-cores` 往往比 OpenCL 首字延迟更低、功耗更稳。

---

### 21.4.3 `ExecuTorch`（`.pte`）

#### 1. PyTorch 原生 AOT 导出流程

```bash
# 以 Meta ExecuTorch LLM 导出工作流为例（具体参数名随 minor 版本演进，请对照目标 tag 文档）
python3 -m executorch.extension.llm.export.export_llm \
  --config path/to/model_xnnpack_int4.yaml \
  base.checkpoint=/models/model/consolidated.00.pth \
  base.params=/models/model/params.json \
  quantization.qmode=8da4w \
  backend.xnnpack.enabled=true \
  export.output_name=model_xnnpack_8da4w.pte
```

> 关键概念：`8da4w` 表示**动态 8-bit 激活 + 4-bit 权重量化**；若目标是高通骁龙 NPU，则切换为 `backend.qnn` Delegate 并在离线编译阶段指定目标 SoC 芯片型号（如 `SM8650`/`SM8750`）。

#### 2. C++ 运行时调用范式（`extension/llm/runner`）

```cpp
#include <executorch/extension/llm/runner/llm_runner_helper.h>
#include <executorch/extension/llm/runner/text_llm_runner.h>
#include <iostream>

int main() {
    auto runner = executorch::extension::llm::create_text_llm_runner(
        "./model_xnnpack_8da4w.pte",
        nullptr, /* tokenizer (如外部独立加载) */
        "./tokenizer.model");
    if (!runner) return 1;

    if (runner->load() != executorch::runtime::Error::Ok) {
        std::cerr << "Failed to load .pte runner\n";
        return 1;
    }

    executorch::extension::llm::GenerationConfig cfg;
    cfg.max_new_tokens = 256;
    cfg.temperature    = 0.2f;

    auto err = runner->generate(
        "用一句话概括零拷贝 DMA-BUF 的收益。",
        cfg,
        [](const std::string& token) { std::cout << token << std::flush; },
        [](const executorch::extension::llm::Stats& stats) {
            std::cout << "\n[Stats] prefill_end_ms=" << stats.prompt_eval_end_ms << "\n";
        });
    return (err == executorch::runtime::Error::Ok) ? 0 : 2;
}
```

> **工程提醒**：`ExecuTorch` 的优势在于**静态内存规划（Memory Planning）**与 PyTorch 端到端闭环；不同版本 `create_text_llm_runner` 重载签名略有微调（部分版本接收 `std::unique_ptr<tokenizers::Tokenizer>`），工程集成时务必锁定 git commit tag！

---

### 21.4.4 `LiteRT-LM`（`.litertlm`）

#### 1. `.litertlm` 一体化容器与构建

`.litertlm` 是 Google AI Edge 推出的自包含模型归档格式：单个文件内封装了 **LiteRT 编译计算图 + 分词器 + Chat Template 元数据 + 可选多模态子图**，大幅消除 App 发版时模型与分词器错配的事故。通常直接从官方发布通道获取，或使用 `ai-edge-torch` / `litert-lm` converter 打包：

```bash
# 使用 Google AI Edge 量化与打包工具链将模型导出为 .litertlm 容器（示例示意）
python3 -m ai_edge_torch.generative.tools.convert_to_litertlm \
  --model_dir ./Qwen_or_Gemma_ckpt \
  --quantization int4_block128 \
  --output_path ./model_int4.litertlm
```

#### 2. C++ 运行时调用范式（`litert::lm`）

```cpp
#include "runtime/engine/engine.h"
#include "runtime/engine/engine_settings.h"
#include "runtime/engine/io_types.h"
#include <iostream>

int main() {
    auto assets = litert::lm::ModelAssets::Create("./model_int4.litertlm");
    if (!assets.ok()) return 1;

    // 后端可无缝切换 CPU / GPU / NPU（具体取决于设备 Delegate）
    auto settings = litert::lm::EngineSettings::CreateDefault(
        *assets, litert::lm::Backend::CPU);
    if (!settings.ok()) return 1;

    auto engine = litert::lm::Engine::CreateEngine(*settings);
    if (!engine.ok()) return 1;

    auto session = (*engine)->CreateSession(litert::lm::SessionConfig::CreateDefault());
    if (!session.ok()) return 1;

    // 支持挂载内置 LLGuidance 约束解码（工具调用 JSON Schema 极速校验）
    auto responses = (*session)->GenerateContent({
        litert::lm::InputText("返回读取 3 号变压器温度传感器的 JSON 调用。")
    });
    if (!responses.ok()) return 1;

    std::cout << (*responses).GetResponseTextAt(0) << "\n";
    return 0;
}
```

> **LiteRT-LM 最大杀手锏**：内置 **`LLGuidance`**（Rust 编写的极速 FSM/CFG 掩码库），在 Android / 浏览器 WebGPU / IoT 上以极低 CPU 开销保证小模型严格输出合法 Tool Call JSON，直接与第 22 章的约束解码工程体系呼应！

---

## 21.5 给电力 / 工业网关工程师的务实选型建议

1. **如果你的板卡是 RK3588 / RK3576，且已经跑了 30 FPS 的 `RKNN` 视觉检测**：
   - 把 `1.5B` 级固定规约问答交给 **`RKLLM`（绑定 1–2 个空闲 NPU 核）**，保留 CPU 大核与 DMA 带宽给实时通信与控制；
   - 或者在需要复杂 `GBNF` 指令约束和最新混合架构（如 **Qwen4** 家族及后续紧凑变体）时，用 **`llama.cpp` + `KleidiAI` + `taskset` 绑定空闲大核 + 独立低优先级调度类（`SCHED_BATCH`）**，防止抢占 `IEC 61850 / GOOSE` 实时帧处理。
2. **如果你在做跨 Windows / Linux / macOS 的桌面离线诊断上位机**：
   - **`llama.cpp`（Vulkan + CPU）** 依然是维护成本最低、硬件覆盖面最广、升级新模型最快的首选。
3. **如果你在做面向大众用户的 Android / iOS / WebGPU 端侧 AI 应用**：
   - 优先评估 **`LiteRT-LM`（内置 `LLGuidance` + WebGPU）** 与 **`ExecuTorch`（PyTorch / 高通 QNN / Apple Metal）**，国内纯端侧 C++ App 亦可重点考察 **`MNN-LLM`**。
4. **切忌“一把锤子敲天下”**：在你的 C++ 架构中像第 18/19 章的视觉 `Backend` 接口一样，抽象一层轻薄的 **`ILlmRuntime` 接口**（`load` / `generate_stream` / `reset` / `save_prefix_state` / `set_grammar`），即可在业务无感的情况下平滑切换 `llama.cpp`、`RKLLM` 或 `MNN-LLM`！
