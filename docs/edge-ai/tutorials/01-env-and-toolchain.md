---
title: 第 01 章：开发环境搭建与端侧工具链全景
description: 从零构建 VMware Ubuntu（兼顾 WSL2 / 原生 Linux）双轨端侧 AI 工程环境，配齐 Python 导出链路、C++17 宿主机/ARM64 交叉编译链、OpenCV、ONNX Runtime C++ SDK 与可视化调试三件套。
---

# 第 01 章：开发环境搭建与端侧工具链全景

> **本章定位**：工欲善其事，必先利其器。在真正手写 C++ 张量、手写 SIMD INT4 微内核、部署 **`Qwen4`（如 `Qwen4-35B-A3B` 混合架构）** 端侧大模型，以及编译本站唯一旗舰项目 **`EdgeLLM-Runtime Pro`** 之前，你必须拥有一套**干净、可复现、与工业生产完全一致**的开发环境。

对于有 C/C++ 和嵌入式/工业通信规约背景的工程师来说，端侧 AI 部署的工作流与传统工业网关开发极其相似：

- **上游算法侧（Python 工具链）** 相当于“上位机配置与模型编译工具”：负责加载训练好的权重、导出标准中间表示（ONNX）、执行图简化与量化校准。
- **下游部署侧（C++17 + 交叉编译链）** 相当于“嵌入式终端/网关固件工程”：负责零依赖或低依赖地加载模型、编写 SIMD 预处理与后处理、对接推理引擎与工业协议栈（IEC 104 / Modbus / MQTT），并交叉编译到 ARM64 开发板运行。

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                     端侧 AI 部署双轨工具链全景                           │
├───────────────────────────────────┬─────────────────────────────────────┤
│   轨道 A：Python 算法与图工具侧    │      轨道 B：C++17 端侧工程与编译侧  │
│  ───────────────────────────────  │  ─────────────────────────────────  │
│  • Miniconda / venv (Python 3.10) │  • g++ / clang++ (C++17 / -O3)      │
│  • PyTorch (CPU / 云端 CUDA)       │  • CMake (>= 3.20) + Ninja          │
│  • Ultralytics (YOLOv8)           │  • aarch64-linux-gnu-g++ + QEMU     │
│  • onnx / onnxsim / onnxruntime   │  • OpenCV 4 C++ (libopencv-dev)     │
│  • ModelScope / HF (GGUF 下载)    │  • ORT C++ SDK / llama.cpp (libllama)│
│                                   │  • VS Code + clangd + Godbolt       │
└───────────────────────────────────┴─────────────────────────────────────┘
                      │                               ▲
                      └── 导出 .onnx / .bin 权重 ──────┘
```

---

## 1.1 操作系统基座：VMware Ubuntu（首选推荐）与备选方案

端侧 AI 的工业交付目标绝大多数是 **Linux（x86_64 服务器或 ARM64 嵌入式板卡，如 RK3588 / Jetson Orin / 地平线 RDK）**。在 Windows 主力机上，**VMware Workstation + Ubuntu 24.04.5 LTS (Noble Numbat)** 是兼顾端侧 AI 部署与机器人/具身智能（原生支持 **ROS 2 Jazzy Jalisco**、`SocketCAN vcan0` 与纯 CPU `MuJoCo`）的最佳底座：USB 串口直通、固定网段 SSH 联调开发板、完整 `systemd` 环境、装 SDK 前拍**快照**（Snapshot）随时回滚，都非常省心。

### 1.1.1 VMware Ubuntu 24.04.5 LTS 推荐配置与避坑

| 配置项 | 推荐值 | 工程原因 |
| :--- | :--- | :--- |
| **镜像版本** | **Ubuntu 24.04.5 LTS (Noble Numbat)** | 原生匹配 **ROS 2 Jazzy Jalisco**，默认 GCC 13.3 / CMake 3.28 / OpenCV 4.6；且 **`rknn-toolkit2 v2.5.0+` / `rknn-llm v2.0.0+` 已官方原生支持 Ubuntu 24.04 + Python 3.12**（不再强制要求 Docker 22.04） |
| **内存 (RAM)** | **8 GB（零模型验收）/ 16 GB+（本地推理）** | 在 8 GB VMware 内可完整编译运行 `EdgeLLM-Runtime Pro` 的手写 SIMD INT4 微内核、Arena 内存池与 `0x68` 协议网关；如需本地加载大模型或跑量化校准建议 16 GB+ |
| **处理器** | **4～8 核**（至少留 2 核给 Windows 宿主） | 留足宿主调度余量，跑 `OpenMP` 或多线程 TPS 压测时数据更稳定 |
| **虚拟磁盘** | **80 GB～100 GB**（精简/动态置备） | PyTorch + OpenCV + `llama.cpp` 编译产物 + GGUF 模型权重轻松占 30～50 GB |
| **网络模式** | **NAT**（或联调开发板时改用**桥接**） | NAT 省心联网；需要和局域网 RK3588 开发板互 Ping / SSH 时切桥接或加仅主机网卡 |

装好系统后，先在 Ubuntu 终端执行两条关键自检：

```bash
# 1. 确认 CPU 虚拟化透传了 AVX2 指令集（影响 EdgeLLM-Runtime Pro 手写微内核与 llama.cpp 速度）
grep -m1 -o avx2 /proc/cpuinfo

# 2. 确认内存与磁盘余量，并确认当前目录位于 Linux 原生 ext4 分区
free -h && df -h ~ && pwd
```

::: warning VMware 的三个头号性能与环境大坑（务必避开）
1. **绝对不要把代码仓库放在 `/mnt/hgfs/...` 共享文件夹下编译！**
   VMware 共享目录的跨系统 I/O 会让 `cmake` / `g++` 编译慢数倍，且容易触发软链接、文件权限位报错。所有代码和模型必须放在虚拟机原生 ext4 路径下，例如 `~/workspace/edge-ai/`。
2. **普通 VMware 无法直通 Windows 宿主机的 NVIDIA 独显（GPU 限制说明）**
   虚拟机内无法跑 `CUDA` / `TensorRT` / `llama.cpp -DGGML_CUDA=ON`，但**不影响本站 95%+ 章节及唯一旗舰项目 `EdgeLLM-Runtime Pro` 的零模型 CPU / 微内核 / 协议网关与 ARM64 交叉编译链路**。学到 **第 17 章（CUDA）** 或想在 24 GB VRAM 显卡上跑满血 **`Qwen4-35B-A3B`** 时，只需在 **Windows 本机**跑（`llama.cpp` 原生支持 Windows CUDA/Vulkan）或用按小时租用的云 GPU 即可，无需换掉 VMware。
3. **养成拍快照（Snapshot）的习惯 & 留意虚拟化压测口径**
   配完 1.1～1.4 节基础环境后立刻关机拍一张 `clean-base` 快照；以后装 `rknn-toolkit2` 等易冲突 SDK 前再拍一张，踩坑 10 秒回滚。另外，虚拟机里跑基准测试时绝对耗时受虚拟化层影响，**主要看优化前后的相对加速比**（如 `15x`），写报告时注明 `Ubuntu VMware CPU` 环境即可。
:::

::: info 备选方案：如果你使用的是 WSL2 或原生 Linux
- **WSL2 (Ubuntu 24.04 LTS)**：PowerShell 执行 `wsl --install -d Ubuntu-24.04` 即可，同样避开 `/mnt/c/...` 跨盘编译，并在 `C:\Users\<你的用户名>\.wslconfig` 配置 `memory=12GB` 与 `processors=8` 后执行 `wsl --shutdown` 生效；WSL2 唯一额外优势是可直接穿透宿主机 NVIDIA 驱动跑 CUDA。
- **原生双系统 Linux**：跳过虚拟化配置，直接从下方 1.1.2 节开始安装工程包。
:::

### 1.1.2 系统更新与基础工程包（含 SSH 服务）

进入 Ubuntu 终端后，先更新软件源并安装基础开发工具与 `openssh-server`（供 Windows 宿主机 VS Code Remote-SSH 直连）：

```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y \
  build-essential openssh-server \
  git curl wget unzip tar xz-utils \
  pkg-config ca-certificates software-properties-common \
  htop tree jq
sudo systemctl enable --now ssh
ip addr show | grep "inet "
```

---

## 1.2 C++17 宿主机与 ARM64 交叉编译工具链

端侧推理引擎开发需要同时掌握 **本机 x86_64 调试编译** 与 **目标板 ARM64 交叉编译**。即便你手头暂时没有 RK3588 或树莓派开发板，通过安装 `qemu-user-static`，也可以在 x86 虚拟机或笔记本上直接运行 ARM64 指令集的可执行文件（包括验证第 15 章的 ARM NEON 汇编与 Intrinsics！）。

### 1.2.1 安装编译器、构建系统与性能剖析工具

```bash
sudo apt install -y \
  g++ gcc clang clangd lldb gdb \
  cmake ninja-build ccache \
  valgrind linux-tools-common
```

::: tip 为什么推荐 CMake + Ninja + ccache？
- **CMake**：C++ 工业界事实标准构建描述语言，也是 `ONNX Runtime`、`NCNN`、`OpenCV`、`llama.cpp` 和本站旗舰项目 **`EdgeLLM-Runtime Pro`** 的统一构建工具。
- **Ninja**：比传统 GNU `make` 更快、默认并行度更高的底层构建引擎，配合 `cmake -G Ninja` 使用。
- **ccache**：编译缓存器，二次重编译提速数倍。
- **clangd**：基于 `compile_commands.json` 的现代 C++ 语言服务器，代码跳转、宏展开和模板类型推导远胜传统 IntelliSense。
:::

### 1.2.2 安装 ARM64 交叉编译器与 QEMU 用户态仿真器

```bash
sudo apt install -y \
  gcc-aarch64-linux-gnu \
  g++-aarch64-linux-gnu \
  binutils-aarch64-linux-gnu \
  qemu-user-static
```

安装完成后，检查工具版本：

```bash
g++ --version | head -n 1
clang++ --version | head -n 1
cmake --version | head -n 1
ninja --version
aarch64-linux-gnu-g++ --version | head -n 1
qemu-aarch64-static --version | head -n 1
```

**预期输出示例（版本号相近即可）：**

```text
g++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0
Ubuntu clang version 18.1.3 (1ubuntu1)
cmake version 3.28.3
1.11.1
aarch64-linux-gnu-g++ (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0
qemu-aarch64 version 8.2.2 (Debian 1:8.2.2+ds-0ubuntu1)
```

---

## 1.3 视觉库与推理 SDK：OpenCV 4 与 ONNX Runtime C++

本站教程中涉及的视觉算子验证与 ONNX Runtime 宿主机实验需要用 OpenCV 完成图像解码与画框渲染，并用 ONNX Runtime C++ SDK 作为对照后端；在旗舰项目 **`EdgeLLM-Runtime Pro`** 中，零依赖微内核与 `0x68` 协议网关不强制依赖 OpenCV/ORT，你可以按需安装。

### 1.3.1 安装 OpenCV 4 C++ 开发包

在 Ubuntu 24.04.5 LTS 上直接通过 `apt` 安装官方预编译包即可（省去 40 分钟源码编译时间；22.04 同样适用）：

```bash
sudo apt install -y libopencv-dev
```

验证 OpenCV 头文件和库路径能否被 `pkg-config` 正常检索：

```bash
pkg-config --modversion opencv4
pkg-config --cflags --libs opencv4
```

**预期输出示例：**

```text
4.5.4
-I/usr/include/opencv4 -lopencv_stitching ... -lopencv_imgcodecs -lopencv_imgproc -lopencv_core
```

### 1.3.2 下载并部署 ONNX Runtime C++ SDK

与 Python 里的 `pip install onnxruntime` 不同，C++ 工程必须链接官方发布的 **C/C++ Prebuilt SDK**（包含 `onnxruntime_cxx_api.h` 头文件与 `libonnxruntime.so` 动态库）。

我们遵循工业工程规范，将第三方预编译 SDK 统一存放在 `~/third_party/` 下（**切忌直接把第三方 `.so` 乱拷进 `/usr/lib`**，以免污染系统库导致版本冲突）：

```bash
mkdir -p ~/third_party && cd ~/third_party

# 以 v1.32.0 Linux x64 CPU 版本为例（截至 2026-12 最新；集成 ONNX 1.23.2 / Opset 28 与 QMoE 内核；旧项目用 1.19.2 同样兼容）
ORT_VER="1.32.0"
wget "https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VER}/onnxruntime-linux-x64-${ORT_VER}.tgz"

# 解压并建立稳定的软链接，便于 CMakeLists.txt 统一引用
tar -xzf "onnxruntime-linux-x64-${ORT_VER}.tgz"
ln -sfn "$HOME/third_party/onnxruntime-linux-x64-${ORT_VER}" "$HOME/third_party/onnxruntime"
```

查看解压后的核心目录结构：

```bash
ls -la ~/third_party/onnxruntime/include/
ls -la ~/third_party/onnxruntime/lib/
```

你应当看到以下关键文件：

| 路径 | 作用说明 |
| :--- | :--- |
| `include/onnxruntime_cxx_api.h` | 现代 C++ RAII 封装接口（`Ort::Env`、`Ort::Session`、`Ort::Value`） |
| `include/onnxruntime_c_api.h` | 底层稳定 ABI 的 C 接口 |
| `lib/libonnxruntime.so` | 运行时核心动态链接库（链接时加 `-lonnxruntime`） |

::: info 关于 `LD_LIBRARY_PATH` 与 `RPATH`
在构建 C++ 程序链接 `libonnxruntime.so` 时，如果在运行时看到 `error while loading shared libraries: libonnxruntime.so.1.x: cannot open shared object file`，有两种解决方式：
1. **临时运行**：`export LD_LIBRARY_PATH="$HOME/third_party/onnxruntime/lib:$LD_LIBRARY_PATH"`
2. **工业交付最佳实践（推荐）**：在链接参数或 CMake 中写入 `RPATH`（如 `-Wl,-rpath,$HOME/third_party/onnxruntime/lib` 或 `$ORIGIN/../lib`），让二进制文件自带动态库搜索路径，详见第 24 章。
:::

---

## 1.4 Python 算法侧工具链：环境隔离与导出全家桶

在 Ubuntu 系统中，**切勿直接使用系统自带的 `sudo pip install`**，否则极易破坏系统依赖（Ubuntu 24.04 甚至默认禁止全局 `pip`）。推荐使用 **Miniconda** 或标准库 `venv` 建立独立虚拟环境 `edgeai`（Python 3.10 是当前 AI 部署生态兼容性最稳的黄金版本）。

### 1.4.1 安装 Miniconda 并创建 `edgeai` 环境

```bash
# 下载并静默安装 Miniconda（Linux x86_64）
wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda.sh
bash /tmp/miniconda.sh -b -p "$HOME/miniconda3"
rm /tmp/miniconda.sh

# 初始化 bash 环境并重新加载
"$HOME/miniconda3/bin/conda" init bash
source ~/.bashrc

# 若使用新版 Miniconda (conda 25.5+)，首次创建环境前须先接受官方频道 Terms of Service：
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# 创建 Python 3.10 专用环境（避开 Ubuntu 24.04 系统 Python 3.12 的 PEP 668 限制）
conda create -n edgeai python=3.10 -y
conda activate edgeai
```

*(若你不喜欢 Conda，也可用系统 `python3.10 -m venv ~/venvs/edgeai && source ~/venvs/edgeai/bin/activate` 替代，后续 `pip` 命令完全一致。)*

### 1.4.2 安装 PyTorch（CPU 版 / CUDA 版二选一）

先确认当前环境是否有可用 NVIDIA GPU（**普通 VMware 虚拟机内无独显直通，直接走情况 A 即可**；仅原生 Linux 或 WSL2 直通宿主机 NVIDIA 驱动时可走情况 B，且 WSL2 下**不要重装 Linux 显卡驱动**）：

```bash
nvidia-smi
```

- **情况 A：VMware 虚拟机 / 无 NVIDIA 独显 / 仅使用 CPU 学习（完全够跑通全站 24 章和 `EdgeLLM-Runtime Pro` 的零模型验收链路）**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

- **情况 B：原生 Linux / WSL2 有 NVIDIA 独显且 `nvidia-smi` 显示 CUDA >= 12.1**

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

### 1.4.3 安装模型导出、图简化与视觉推理依赖

```bash
pip install \
  onnx==1.16.1 \
  onnxruntime==1.19.2 \
  onnxscript \
  onnxsim \
  ultralytics \
  numpy opencv-python-headless \
  matplotlib tqdm
```

::: tip 国内网络加速建议
如果下载 PyPI 包较慢，可临时或永久配置清华镜像源：
```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```
*(注意：安装 PyTorch 时指定 `--index-url https://download.pytorch.org/whl/...` 会覆盖默认镜像，确保下载到正确的 CPU/CUDA wheel。)*
:::

---

## 1.5 高效开发与调试工作流三件套

在真正的端侧 AI 岗位上，除了编译器，下面三个工具你几乎每天都会打开：

### 1. VS Code + Remote-SSH（VMware 黄金组合）+ `clangd`

在 Windows 宿主机安装 **VS Code**，安装以下 4 个核心扩展：
1. **Remote - SSH**（**主力推荐**：直接通过 `ssh <ubuntu用户名>@<VMware_IP>` 连进 VMware 虚拟机开发，比操作虚拟机桌面流畅得多，后续连 RK3588 / Jetson / 树莓派也用同一套！）
2. **clangd**（LLVM 官方，配合 CMake `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON` 提供毫秒级代码补全与跳转）
3. **CMake Tools**（一键配置、编译与单步调试 CMake 工程）
4. **WSL**（仅当你同时使用 WSL2 时按需安装）

连上 Remote-SSH 后，直接打开 `~/workspace/edge-ai/` 文件夹即可获得原生 Linux 编译与丝滑的桌面编辑体验（建议顺便配好 SSH 免密登录 `ssh-copy-id`）。

### 2. Netron：ONNX 计算图的“示波器”

做工业通信规约时我们用 Wireshark 抓包看每一帧字节；做 AI 部署时，我们用 **Netron** 打开 `.onnx` / `.rknn` / `.tflite` 文件，逐层检查：
- 输入输出的 Tensor 形状（是静态 `[1, 3, 640, 640]` 还是动态 `[batch, 3, -1, -1]`？）
- 算子属性（`Conv` 的 `strides`、`pads`、`dilations`、`group`）
- 是否残留了 `BatchNormalization` 未融合，或者后处理是否带进了 `NonMaxSuppression` 等 NPU 不支持的算子。

访问方式：浏览器直接打开 [https://netron.app](https://netron.app) 拖拽本地模型文件（纯前端解析，不上传模型数据），或在 `edgeai` 环境中执行 `pip install netron && netron model.onnx`。

### 3. Compiler Explorer (Godbolt)：汇编级性能显微镜

访问 [https://godbolt.org](https://godbolt.org)，左侧写 C++17 代码，右侧切换编译器：
- 选择 `x86-64 gcc 12` 加上 `-O3 -mavx2 -mfma`，查看是否成功生成 `vfmadd231ps`；
- 选择 `ARM64 gcc 12` 加上 `-O3 -march=armv8.2-a+dotprod`，查看是否成功生成 `fmla` 或 `sdot`。

我们在第 14 章（GEMM 分块）和第 15 章（SIMD 向量化）会频繁使用它来验证编译器自动向量化是否生效。

---

## 1.6 端到端全链路环境验收（Verification Lab）

在进入第 02 章之前，请务必跑通以下 **4 项冒烟验收实验**，确保你的环境没有任何暗坑。

创建我们的统一实验目录：

```bash
mkdir -p ~/workspace/edge-ai/ch01_verify && cd ~/workspace/edge-ai/ch01_verify
```

### 验收 1：Python 侧 PyTorch → ONNX 导出与推理闭环

保存为 `verify_py.py` 并运行：

```python
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import numpy as np

print(f"PyTorch: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
print(f"ONNX: {onnx.__version__} | ORT: {ort.__version__}")

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.relu = nn.ReLU()

    def forward(self, x):
        return self.relu(self.conv(x))

model = TinyNet().eval()
dummy = torch.randn(1, 3, 16, 16)

# 1. 导出 ONNX（PyTorch 2.6+ 默认走 dynamo 导出器，建议直接用 opset_version=18 或加 dynamo=False）
torch.onnx.export(
    model, dummy, "tiny.onnx",
    input_names=["input"], output_names=["output"],
    opset_version=18
)

# 2. 校验 ONNX 图合法性
onnx_model = onnx.load("tiny.onnx")
onnx.checker.check_model(onnx_model)

# 3. 对比 PyTorch 与 ORT 输出误差
with torch.no_grad():
    pt_out = model(dummy).numpy()

sess = ort.InferenceSession("tiny.onnx", providers=["CPUExecutionProvider"])
ort_out = sess.run(None, {"input": dummy.numpy()})[0]
max_diff = np.max(np.abs(pt_out - ort_out))
print(f"Max abs diff (PyTorch vs ORT): {max_diff:.2e}")
assert max_diff < 1e-5, "Precision mismatch!"
print("[PASS] Python PyTorch -> ONNX -> ORT pipeline verified!")
```

执行：

```bash
conda activate edgeai
python verify_py.py
```

**预期输出：**

```text
PyTorch: 2.x.x+cpu | CUDA available: False
ONNX: 1.16.1 | ORT: 1.19.2
Max abs diff (PyTorch vs ORT): 1.19e-07
[PASS] Python PyTorch -> ONNX -> ORT pipeline verified!
```

### 验收 2：C++17 + OpenCV 4 + ONNX Runtime C++ SDK 联合编译运行

保存为 `verify_cpp.cpp`：

```cpp
#include <iostream>
#include <vector>
#include <numeric>
#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>

int main() {
    std::cout << "[INFO] OpenCV version: " << CV_VERSION << "\n";

    // 1. 测试 OpenCV 基础矩阵操作
    cv::Mat img(16, 16, CV_8UC3, cv::Scalar(10, 20, 30));
    cv::Mat rgb;
    cv::cvtColor(img, rgb, cv::COLOR_BGR2RGB);
    std::cout << "[INFO] OpenCV Mat converted: " << rgb.cols << "x" << rgb.rows << "\n";

    // 2. 测试 ONNX Runtime C++ SDK 加载刚才导出的 tiny.onnx
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "ch01_verify");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(1);
    Ort::Session session(env, "tiny.onnx", opts);

    std::vector<int64_t> input_shape = {1, 3, 16, 16};
    std::vector<float> input_data(1 * 3 * 16 * 16, 1.0f);

    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        mem_info, input_data.data(), input_data.size(),
        input_shape.data(), input_shape.size());

    const char* input_names[] = {"input"};
    const char* output_names[] = {"output"};

    auto outputs = session.Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

    auto out_info = outputs[0].GetTensorTypeAndShapeInfo();
    auto out_shape = out_info.GetShape();
    std::cout << "[INFO] ORT C++ Output shape: [";
    for (size_t i = 0; i < out_shape.size(); ++i) {
        std::cout << out_shape[i] << (i + 1 < out_shape.size() ? ", " : "");
    }
    std::cout << "]\n";
    std::cout << "[PASS] C++17 + OpenCV + ONNX Runtime SDK verified!\n";
    return 0;
}
```

编译并运行：

```bash
ORT_ROOT="$HOME/third_party/onnxruntime"
g++ -std=c++17 -O2 verify_cpp.cpp -o verify_cpp \
  $(pkg-config --cflags --libs opencv4) \
  -I"${ORT_ROOT}/include" \
  -L"${ORT_ROOT}/lib" -lonnxruntime \
  -Wl,-rpath,"${ORT_ROOT}/lib"

./verify_cpp
```

**预期输出：**

```text
[INFO] OpenCV version: 4.5.4
[INFO] OpenCV Mat converted: 16x16
[INFO] ORT C++ Output shape: [1, 8, 16, 16]
[PASS] C++17 + OpenCV + ONNX Runtime SDK verified!
```

### 验收 3：ARM64 交叉编译 + QEMU 用户态执行（含 NEON 验证）

即便还没有硬件开发板，我们立刻验证 ARM64 交叉编译与 NEON 向量指令仿真是否就绪。保存 `verify_arm64.cpp`：

```cpp
#include <iostream>
#include <arm_neon.h>

int main() {
    float a[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float b[4] = {10.0f, 20.0f, 30.0f, 40.0f};
    float c[4] = {0.0f};

    float32x4_t va = vld1q_f32(a);
    float32x4_t vb = vld1q_f32(b);
    float32x4_t vc = vmulq_f32(va, vb);
    vst1q_f32(c, vc);

    std::cout << "[PASS] ARM64 NEON result: "
              << c[0] << ", " << c[1] << ", " << c[2] << ", " << c[3] << "\n";
    return 0;
}
```

静态交叉编译并在 x86 宿主机上通过 QEMU 运行：

```bash
aarch64-linux-gnu-g++ -std=c++17 -O2 -static verify_arm64.cpp -o verify_arm64
file verify_arm64
qemu-aarch64-static ./verify_arm64
```

**预期输出：**

```text
verify_arm64: ELF 64-bit LSB executable, ARM aarch64, version 1 (GNU/Linux), statically linked ...
[PASS] ARM64 NEON result: 10, 40, 90, 160
```

### 验收 4：总检查清单

请逐项打勾确认，全部通过后再进入下一章：

| 检查项 | 验收命令 | 达标标准 |
| :--- | :--- | :--- |
| Linux 原生文件系统 | `pwd` | 位于 `/home/<user>/...`，非 `/mnt/hgfs/...` 或 `/mnt/c/...` |
| CPU AVX2 透传（VMware 必查） | `grep -m1 -o avx2 /proc/cpuinfo` | 输出 `avx2` |
| C++17 宿主机编译 | `g++ --version` / `cmake --version` | GCC `>= 11`，CMake `>= 3.20` |
| ARM64 交叉编译 + QEMU | `qemu-aarch64-static ./verify_arm64` | 打印 `10, 40, 90, 160` |
| OpenCV 4 + ORT C++ SDK | `./verify_cpp` | 输出 `[1, 8, 16, 16]` 且无 `.so` 缺失报错 |
| Python 导出闭环 | `python verify_py.py` | 最大误差 `< 1e-5` 并生成 `tiny.onnx` |
| Netron 可视化 | 浏览器打开 `netron.app` 拖入 `tiny.onnx` | 清晰看到 `Conv -> Relu` 两节点图 |

---

## 1.7 常见排坑速查

1. **VMware 无法联网、`apt`/`wget` 下载 GitHub 超时或 VS Code SSH 连不上**
   - 检查虚拟网络编辑器是否处于 **NAT 模式**（宿主机开启代理时可在 Ubuntu 内设置 `http_proxy` / `https_proxy` 指向宿主机 IP，或在 NAT 下确认 DNS 正常）；
   - VS Code SSH 连不上时，先在 Ubuntu 执行 `sudo systemctl status ssh` 与 `ip addr show` 核对 IP，确认 22 端口已监听（WSL2 用户则可在 `.wslconfig` 启用 `networkingMode=mirrored`）。
2. **VMware 内运行 `perf` 提示权限不足或不支持硬件计数器**
   - 先执行 `sudo sysctl kernel.perf_event_paranoid=-1` 临时放宽权限；若虚拟机未透传硬件 PMU 计数器，在 VMware 虚拟机设置 → 处理器中勾选 **“虚拟化 CPU 性能计数器”**（Virtualize CPU performance counters），或改用软件采样事件 `perf record -e cpu-clock`。
3. **`onnxsim` 安装时报 `cmake` / `protobuf` 编译失败**
   - 请确认当前激活的确实是 **Python 3.10** 的 `edgeai` 环境（Python 3.12/3.13 有时缺少 `onnxsim` 预编译 wheel），并先升级 `pip install -U pip setuptools wheel`。
4. **运行 `./verify_cpp` 时报 `error while loading shared libraries: libonnxruntime.so`**
   - 检查编译命令是否漏掉了 `-Wl,-rpath,"${ORT_ROOT}/lib"`，或者用 `ldd ./verify_cpp | grep onnx` 查看动态库解析路径。
5. **新版 Miniconda 报 `CondaToSNonInteractiveError` 或 PyTorch 2.6+ 导 ONNX 报缺 `onnxscript` / `No Adapter From Version $14 for Relu`**
   - Miniconda 25.5+ 按 1.4.1 节先执行两条 `conda tos accept` 即可；PyTorch 2.6+ 默认启用 dynamo 导出器（只支持 opset `>= 18` 且依赖 `onnxscript`），执行 `pip install onnxscript` 并把 `opset_version` 设为 `18`（或显式传入 `dynamo=False`）即可消除警告。

---

## 本章小结与下章预告

至此，你的工作站已经具备了工业级端侧 AI 工程师的完整武装：上游可做 PyTorch 模型导出与 ONNX 校验，下游可编 x86/ARM64 双平台 C++17 高性能代码。

下一章，我们将摘下“只调库、不看硬件”的眼罩，深入端侧 SoC 芯片内部，用 **Roofline 性能模型** 量化每一颗 CPU、GPU、NPU 的算力与带宽极限。
