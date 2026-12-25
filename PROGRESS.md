# Edge AI × Embodied Studio 学习进度档案

> 本文件供你和导师 Agent 在不同聊天框之间无缝衔接进度。每完成一个章节/实验或踩完一个坑，直接让导师 Agent 更新对应条目即可。

---

## 一、 当前位置（每次新对话优先看这里）

- **当前分站**：分站一 · 端侧 AI 部署（`/edge-ai/`）
- **当前阶段**：环境准备阶段
- **当前章节 / 项目**：`CH01` 开发环境搭建与端侧工具链全景（`docs/edge-ai/tutorials/01-env-and-toolchain.md`）
- **下一步动作**：关机把 VMware 调到 8 GB RAM / 4 核 → 开机确认 `free -h` 与 `nproc`、`conda activate edgeai` → Netron 打开 `tiny.onnx` 确认 `Conv -> Relu` → 关机拍 `clean-base` 快照 → 进入 `CH02`
- **当前阻塞 / 待确认问题**：VM 资源低于教程下限——实测 Ubuntu 24.04.5 仅分到 2 核 / 3.8 GiB RAM（教程最低 8 GB、4–8 核）；宿主机为 Ryzen 7 6800H（8 核 16 线程）/ 15.2 GB RAM，建议关机调整为 8 GB RAM + 4 核后再拍快照。另 Netron 可视化结果待确认

---

## 二、 实验环境快照

| 项目 | 当前值（验完后填写） |
| :--- | :--- |
| 宿主机 CPU / RAM | AMD Ryzen 7 6800H（8 核 16 线程）/ 15.2 GB RAM / C 盘剩余 171.7 GB |
| VMware 配置 | Ubuntu 24.04.5 LTS（已对齐教程主线，CH01 验收已通过）/ 当前 2 核 / 3.8 GiB RAM + 3.8 GiB swap（待调至 8 GB / 4 核）/ 磁盘 69 GB（剩 43 GB） |
| AVX2 透传 (`grep -m1 -o avx2 /proc/cpuinfo`) | `avx2`（已确认） |
| 编译器 (`g++` / `cmake` / `aarch64-linux-gnu-g++`) | g++ 13.3.0 / clang 18.1.3 / cmake 3.28.3 / aarch64-linux-gnu-g++ 13.3.0 / qemu-aarch64 8.2.2；OpenCV 4.6.0；ORT SDK 1.19.2；验收 2/3 已通过 |
| Python `edgeai` 环境 (`torch` / `onnx` / `ort`) | 已装：Python 3.10.22 / `torch 2.14.1+cpu`（CUDA False）/ `onnx 1.23.2`（装 `onnxscript` 时由 1.16.1 升级）/ `ort 1.19.2`；1.6 验收 1 已通过（max diff 3.58e-07） |
| ROS 2 Jazzy (`/opt/ros/jazzy`) | 待安装（进入机器人与具身智能分站 `CH01` 前配齐） |
| SocketCAN `vcan0` & MuJoCo C++ SDK | 待验证（具身分站 `CH02` / `CH10`） |
| `clean-base` 虚拟机快照 | 未创建（待调 VM 资源至 8 GB / 4 核并完成 Netron 后拍摄） |
| 额外硬件（RK3588 / 云 GPU / USB-CAN） | 暂无（Tier 0 起步） |

---

## 三、 双分站进度打卡

### 分站一 · 端侧 AI 部署（24 章 + `EdgeLLM-Runtime Pro`）
- [ ] 模块一 · 底座与硬件：`CH01` / `CH02` / `CH03`
- [ ] 模块二 · 视觉链路：`CH04` / `CH05` / `CH06`
- [ ] 模块三 · Qwen4 与现代小模型架构：`CH07` / `CH08` / `CH09`
- [ ] 模块四 · 计算图与全栈量化：`CH10` / `CH11` / `CH12` / `CH13`
- [ ] 模块五 · 底层加速与内核：`CH14` / `CH15` / `CH16` / `CH17`
- [ ] 模块六 · 工业引擎与交付：`CH18` / `CH19` / `CH20` / `CH21` / `CH22` / `CH23` / `CH24`
- [ ] **旗舰项目 `EdgeLLM-Runtime Pro`**（Qwen4 + Q4 微内核 + `0x68` 网关）：Step 1 / Step 2 / Step 3 / Step 4 / Step 5

### 分站二 · 机器人与具身智能（15 章 + `EmbodiedCtrl-VLA Pro`）
- [ ] 模块一 · 中间件、总线与硬件抽象：`CH01` / `CH02` / `CH03`
- [ ] 模块二 · 运动学、动力学与现代运控：`CH04` / `CH05` / `CH06`
- [ ] 模块三 · 感知同步、SLAM 与导航：`CH07` / `CH08` / `CH09`
- [ ] 模块四 · 物理仿真、RL 与模仿学习：`CH10` / `CH11` / `CH12`
- [ ] 模块五 · 具身 VLA 双系统与安全交付：`CH13` / `CH14` / `CH15`
- [ ] **旗舰项目 `EmbodiedCtrl-VLA Pro`**（MuJoCo 6-DOF + MIT CAN + DLS-IK + 黑匣子）：Step 1 / Step 2 / Step 3 / Step 4 / Step 5

---

## 四、 实测基准数据记录（后续直接用来写简历和 README）

| 日期 | 分站 / 实验 | 运行环境 | 关键指标（如加速比 / 误差 / FPS / TTFT / TPS / 抖动） | 备注 |
| :--- | :--- | :--- | :--- | :--- |
| _示例_ | _EdgeLLM-Runtime Pro `kernel-bench`_ | _VMware CPU AVX2_ | _待实测填写_ | _记录相对加速比_ |

---

## 五、 踩坑与问题复盘日志

| 日期 | 所属章节/项目 | 报错或疑惑 | 根因与解决办法 |
| :--- | :--- | :--- | :--- |
| 2026-12-22 | CH01 1.4.1 | `conda create -n edgeai python=3.10 -y` 报 `CondaToSNonInteractiveError`；随后 `conda activate edgeai` 报 `EnvironmentNameNotFound` | 新版 Miniconda（conda 25.5+）首次使用 `repo.anaconda.com/pkgs/main` 与 `pkgs/r` 官方频道须先接受 Terms of Service，`-y` 非交互模式不会自动接受；先执行 `conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main` 和 `.../pkgs/r`，再重新 `conda create -n edgeai python=3.10 -y`；activate 失败只是上一步未创建的连带结果。2026-12-22 已解决：接受两条 ToS 后成功创建并激活 `edgeai`（Python 3.10.22） |
| 2026-12-22 | CH01 1.6 验收 1 | `python verify_py.py` 在 `torch.onnx.export(...)` 报 `ModuleNotFoundError: No module named 'onnxscript'` | PyTorch 2.6+（本机 2.14.1+cpu）的 `torch.onnx.export` 默认走 dynamo 导出器，依赖可选包 `onnxscript`，而教程 1.4.3 的 pip 清单按旧版 TorchScript 导出器编写未含它；在 `edgeai` 环境执行 `pip install onnxscript` 后重跑即可（若接着报 opset 13 不支持，则给 `torch.onnx.export` 加 `dynamo=False` 或改用 `opset_version=18`） |
| 2026-12-22 | CH01 1.6 验收 1 | 装 `onnxscript` 后重跑 `verify_py.py`：dynamo 导出器把 `opset_version=13` 自动改为 18，版本转换回退报 `No Adapter From Version $14 for Relu`，但脚本 `[PASS]`（max diff 3.58e-07） | PyTorch 2.14 的 dynamo 导出器只实现 opset ≥18，试图从 18 降到 13 时 C API 转换失败并被内部捕获，模型保留 opset 18；ORT 1.19.2 支持 opset 18，所以结果有效。把 `verify_py.py` 的 `opset_version=13` 改为 `18` 可消除警告与 traceback；`pip install onnxscript` 同时把 `onnx` 从 1.16.1 升到 1.23.2 |
| 2026-12-22 | CH01 1.6 验收 4 | 环境核对发现 VM 实际为 Ubuntu 24.04.5 LTS、2 核、3.8 GiB RAM（swap 3.8 GiB），低于教程最低 8 GB / 4–8 核；磁盘 69 GB（剩 43 GB）也略低于 80–100 GB 建议 | 宿主机 Ryzen 7 6800H 8 核 16 线程 / 15.2 GB RAM，可在关机状态把 VMware 内存调至 8 GB、处理器调至 4 核（无需重装，数据保留）；Ubuntu 24.04.5 虽非旧教程首推 22.04，现已全面升级为教程主线（匹配 ROS 2 Jazzy），CH01 验收已通过；Netron 与 `clean-base` 快照待完成 |
