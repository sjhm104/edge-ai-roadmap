import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Edge AI × Embodied Studio',
  description: '双分站独立学习平台：端侧 AI 部署（24 章 + Qwen4 EdgeLLM-Runtime Pro）× 机器人与具身智能（15 章 + EmbodiedCtrl-VLA Pro）',
  base: '/edge-ai-roadmap/',
  cleanUrls: false,
  lastUpdated: true,

  markdown: {
    math: true
  },

  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: '/edge-ai-roadmap/logo.svg' }],
    ['meta', { name: 'theme-color', content: '#fbfbfd' }],
    ['meta', { name: 'apple-mobile-web-app-capable', content: 'yes' }]
  ],

  themeConfig: {
    logo: '/logo.svg',
    siteTitle: 'Edge × Embodied',

    nav: [
      { text: '总入口', link: '/' },
      { text: '端侧 AI 部署', link: '/edge-ai/', activeMatch: '^/edge-ai/' },
      { text: '机器人与具身智能', link: '/embodied/', activeMatch: '^/embodied/' }
    ],

    sidebar: {
      '/edge-ai/': [
        {
          text: '端侧 AI 部署分站',
          collapsed: false,
          items: [
            { text: '分站主页', link: '/edge-ai/' },
            { text: '24 周路线与打卡清单', link: '/edge-ai/roadmap/' },
            { text: '本科突围与 Q1–Q20 面试真题', link: '/edge-ai/roadmap/interview-guide' },
            { text: '权威开源资源库（65 项）', link: '/edge-ai/resources/' }
          ]
        },
        {
          text: '旗舰项目 · EdgeLLM-Runtime Pro',
          collapsed: false,
          items: [
            { text: '总览 · Qwen4 架构与项目蓝图', link: '/edge-ai/project/' },
            { text: 'Step 1 · Qwen4 账本与内存精算器', link: '/edge-ai/project/step1-qwen4-arch-and-memory' },
            { text: 'Step 2 · 手写 AVX2/NEON Q4 微内核与 Arena', link: '/edge-ai/project/step2-simd-int4-microkernel' },
            { text: 'Step 3 · libllama RAII、懒加载与状态缓存', link: '/edge-ai/project/step3-libllama-engine-and-state' },
            { text: 'Step 4 · Thinking、GBNF 与 0x68 规约网关', link: '/edge-ai/project/step4-thinking-gbnf-and-protocol' },
            { text: 'Step 5 · 5 模式 CLI、压测与 CMake 交付', link: '/edge-ai/project/step5-cli-bench-cmake-and-resume' }
          ]
        },
        {
          text: '模块一 · 工程底座与硬件体系',
          collapsed: false,
          items: [
            { text: '01 · 开发环境搭建与端侧工具链全景', link: '/edge-ai/tutorials/01-env-and-toolchain' },
            { text: '02 · 端侧异构硬件架构与 Roofline 模型', link: '/edge-ai/tutorials/02-hardware-and-roofline' },
            { text: '03 · 面向 AI 推理的现代 C++17 核心内功', link: '/edge-ai/tutorials/03-modern-cpp-for-ai' }
          ]
        },
        {
          text: '模块二 · 视觉算子与检测链路',
          collapsed: true,
          items: [
            { text: '04 · 张量内存布局与 C++ Tensor 底层实现', link: '/edge-ai/tutorials/04-tensor-and-memory-layout' },
            { text: '05 · CNN 经典算子逐层拆解', link: '/edge-ai/tutorials/05-cnn-operators-math' },
            { text: '06 · 目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS', link: '/edge-ai/tutorials/06-vision-yolo-pipeline' }
          ]
        },
        {
          text: '模块三 · Qwen4 与现代小模型架构',
          collapsed: false,
          items: [
            { text: '07 · Transformer 与端侧大模型算子全景', link: '/edge-ai/tutorials/07-transformer-and-slm-math' },
            { text: '08 · 混合线性注意力：Gated DeltaNet 与 QSA', link: '/edge-ai/tutorials/08-hybrid-linear-attention-deltanet' },
            { text: '09 · 稀疏 MoE、PLE/Engram 查表、多模态与 MTP', link: '/edge-ai/tutorials/09-moe-engram-multimodal-mtp' }
          ]
        },
        {
          text: '模块四 · 计算图与全栈量化',
          collapsed: true,
          items: [
            { text: '10 · ONNX 图机制、导出排坑与手工手术', link: '/edge-ai/tutorials/10-onnx-and-graph-surgery' },
            { text: '11 · 模型量化原理：定点算术与校准算法', link: '/edge-ai/tutorials/11-quantization-principles' },
            { text: '12 · 量化掉点诊断、混合精度与 INT4 分组量化', link: '/edge-ai/tutorials/12-quantization-rescue-and-int4' },
            { text: '13 · 大模型极低比特量化：GGUF、imatrix、AWQ 与 KV', link: '/edge-ai/tutorials/13-llm-quant-gguf-awq-kvcache' }
          ]
        },
        {
          text: '模块五 · 底层算子与内核加速',
          collapsed: true,
          items: [
            { text: '14 · 矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM', link: '/edge-ai/tutorials/14-im2col-and-gemm-opt' },
            { text: '15 · SIMD 向量化：ARM NEON 与 x86 AVX2 双平台', link: '/edge-ai/tutorials/15-simd-neon-and-avx2' },
            { text: '16 · 推理引擎内核：DAG 调度与静态内存规划', link: '/edge-ai/tutorials/16-engine-internals-memory-plan' },
            { text: '17 · CUDA GPU 异构编程入门', link: '/edge-ai/tutorials/17-cuda-fundamentals' }
          ]
        },
        {
          text: '模块六 · 工业引擎与系统交付',
          collapsed: true,
          items: [
            { text: '18 · 视觉推理引擎：ORT、NCNN 与 TensorRT', link: '/edge-ai/tutorials/18-ort-ncnn-tensorrt' },
            { text: '19 · 国产 NPU 架构与 RK3588 RKNN 零拷贝', link: '/edge-ai/tutorials/19-npu-rknn-zero-copy' },
            { text: '20 · llama.cpp 原生 C/C++ API 与 MoE 卸载调优', link: '/edge-ai/tutorials/20-llamacpp-cpp-api-and-offload' },
            { text: '21 · 跨端 LLM 引擎横评与芯片选型决策', link: '/edge-ai/tutorials/21-cross-platform-llm-engines' },
            { text: '22 · Prefix Cache、Thinking、MTP 与 GBNF 工具调用', link: '/edge-ai/tutorials/22-llm-runtime-opt-and-tooling' },
            { text: '23 · 高吞吐并发流水线、工业规约与 Profiling', link: '/edge-ai/tutorials/23-pipeline-protocol-profiling' },
            { text: '24 · 现代 CMake、交叉编译、ASan 与工业交付', link: '/edge-ai/tutorials/24-cmake-cross-compile-delivery' }
          ]
        }
      ],

      '/embodied/': [
        {
          text: '机器人与具身智能分站',
          collapsed: false,
          items: [
            { text: '分站主页', link: '/embodied/' },
            { text: '15 周路线与打卡清单', link: '/embodied/roadmap/' },
            { text: '机器人求职与 R1–R15 面试真题', link: '/embodied/roadmap/interview-guide' },
            { text: '权威开源资源库（24 项）', link: '/embodied/resources/' }
          ]
        },
        {
          text: '旗舰项目 · EmbodiedCtrl-VLA Pro',
          collapsed: false,
          items: [
            { text: '总览 · 双系统与 MuJoCo 闭环蓝图', link: '/embodied/project/' },
            { text: 'Step 1 · VLA 策略导出、量化与 vcan0', link: '/embodied/project/step1-vla-policy-and-quant' },
            { text: 'Step 2 · MIT SocketCAN 与 MuJoCo 6-DOF 被控体', link: '/embodied/project/step2-mit-socketcan-and-mujoco-plant' },
            { text: 'Step 3 · FK/DLS-IK、重力补偿与 VLA 引擎', link: '/embodied/project/step3-kinematics-gravity-and-vla' },
            { text: 'Step 4 · 双缓冲、安全 FSM 与 CRC32 黑匣子', link: '/embodied/project/step4-chunk-buffer-safety-and-blackbox' },
            { text: 'Step 5 · 500 Hz 主程、ROS 2 桥接与构建', link: '/embodied/project/step5-rt-loop-ros2-build-and-resume' }
          ]
        },
        {
          text: '模块一 · 中间件、总线与硬件抽象',
          collapsed: false,
          items: [
            { text: '01 · ROS 2 Jazzy 与 DDS 实时通信架构', link: '/embodied/tutorials/01-ros2-jazzy-dds-zerocopy' },
            { text: '02 · SocketCAN、EtherCAT 与实时控制环', link: '/embodied/tutorials/02-socketcan-ethercat-rt-loop' },
            { text: '03 · ros2_control 硬件抽象层与控制器', link: '/embodied/tutorials/03-ros2-control-and-hardware-abstraction' }
          ]
        },
        {
          text: '模块二 · 运动学、动力学与现代运控',
          collapsed: false,
          items: [
            { text: '04 · 刚体变换 SO(3)/SE(3)、TF2 与 DLS-IK', link: '/embodied/tutorials/04-se3-kinematics-tf2-and-ik' },
            { text: '05 · 刚体动力学与 Pinocchio C++17 求解', link: '/embodied/tutorials/05-rigid-body-dynamics-and-pinocchio' },
            { text: '06 · 阻抗控制、轨迹规划、MPC 与 WBC', link: '/embodied/tutorials/06-impedance-mpc-and-wbc' }
          ]
        },
        {
          text: '模块三 · 感知同步、SLAM 与导航',
          collapsed: false,
          items: [
            { text: '07 · 多传感器时间同步、手眼标定与 EKF/ESKF', link: '/embodied/tutorials/07-sensor-sync-and-state-estimation' },
            { text: '08 · 激光与视觉 SLAM 工程全栈', link: '/embodied/tutorials/08-lidar-visual-slam-engineering' },
            { text: '09 · Nav2 自主导航、代价地图与行为树', link: '/embodied/tutorials/09-nav2-path-planning-and-bt' }
          ]
        },
        {
          text: '模块四 · 物理仿真、RL 与模仿学习',
          collapsed: false,
          items: [
            { text: '10 · MuJoCo 纯 CPU 仿真与 mujoco_ros2_control', link: '/embodied/tutorials/10-mujoco-cpu-physics-simulation' },
            { text: '11 · 强化学习运控部署（PPO）与 Sim-to-Real', link: '/embodied/tutorials/11-rl-locomotion-and-sim2real' },
            { text: '12 · 模仿学习：LeRobot、ACT 与 Flow Matching', link: '/embodied/tutorials/12-imitation-learning-act-diffusion' }
          ]
        },
        {
          text: '模块五 · 具身 VLA 部署与安全交付',
          collapsed: false,
          items: [
            { text: '13 · 具身 VLA 双系统解耦与 Action Chunking', link: '/embodied/tutorials/13-vla-dual-system-architecture' },
            { text: '14 · 具身端侧 VLA 推理优化与 Orin 加速', link: '/embodied/tutorials/14-edge-vla-inference-optimization' },
            { text: '15 · 安全状态机、故障注入与实机交付', link: '/embodied/tutorials/15-safety-fsm-fault-injection-and-delivery' }
          ]
        }
      ]
    },

    outline: {
      level: [2, 3],
      label: '本页导览'
    },

    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索 Qwen4、ROS2、MuJoCo、源码',
            buttonAriaLabel: '搜索文档'
          },
          modal: {
            noResultsText: '无法找到相关结果',
            resetButtonTitle: '清除查询条件',
            footer: {
              selectText: '选择',
              navigateText: '切换',
              closeText: '关闭'
            }
          }
        }
      }
    },

    docFooter: {
      prev: '上一篇',
      next: '下一篇'
    },

    lastUpdated: {
      text: '最后更新于'
    },

    darkModeSwitchLabel: '外观主题',
    sidebarMenuLabel: '章节目录',
    returnToTopLabel: '回到顶部',

    socialLinks: [
      { icon: 'github', link: 'https://github.com/sjhm104/edge-ai-roadmap' }
    ],

    footer: {
      message: 'Edge AI (Qwen4) × Robotics & Embodied AI · Dual Sub-Site Architecture',
      copyright: 'Copyright © 2026 sjhm104'
    }
  }
})
