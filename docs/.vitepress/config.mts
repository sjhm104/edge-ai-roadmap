import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Edge AI Studio',
  description: '双主线端侧 AI 部署全景体系：传统视觉/NPU + 2026 端侧大模型/混合架构/MoE（24 章教程 + 3 大全源码旗舰项目）',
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
    siteTitle: 'Edge AI Studio',

    nav: [
      { text: '首页', link: '/' },
      {
        text: '学习路径',
        items: [
          { text: '24 周双主线路线与课程依赖表', link: '/roadmap/' },
          { text: '本科突围与高频面试真题', link: '/roadmap/interview-guide' }
        ]
      },
      {
        text: '24 章核心教程',
        items: [
          {
            text: '模块一 · 工程底座与硬件体系',
            items: [
              { text: '01 · 开发环境搭建与端侧工具链全景', link: '/tutorials/01-env-and-toolchain' },
              { text: '02 · 端侧异构硬件架构与 Roofline 模型', link: '/tutorials/02-hardware-and-roofline' },
              { text: '03 · 面向 AI 推理的现代 C++17 核心内功', link: '/tutorials/03-modern-cpp-for-ai' }
            ]
          },
          {
            text: '模块二 · 视觉算子与检测链路',
            items: [
              { text: '04 · 张量内存布局与 C++ Tensor 底层实现', link: '/tutorials/04-tensor-and-memory-layout' },
              { text: '05 · CNN 经典算子逐层拆解', link: '/tutorials/05-cnn-operators-math' },
              { text: '06 · 目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS', link: '/tutorials/06-vision-yolo-pipeline' }
            ]
          },
          {
            text: '模块三 · 现代小模型架构（2026 核心）',
            items: [
              { text: '07 · Transformer 与端侧大模型算子全景', link: '/tutorials/07-transformer-and-slm-math' },
              { text: '08 · 混合线性注意力：Gated DeltaNet 与 QSA', link: '/tutorials/08-hybrid-linear-attention-deltanet' },
              { text: '09 · 稀疏 MoE、PLE/Engram 查表、多模态与 MTP', link: '/tutorials/09-moe-engram-multimodal-mtp' }
            ]
          },
          {
            text: '模块四 · 计算图与量化深水区',
            items: [
              { text: '10 · ONNX 图机制、导出排坑与手工手术', link: '/tutorials/10-onnx-and-graph-surgery' },
              { text: '11 · 模型量化原理：定点算术与校准算法', link: '/tutorials/11-quantization-principles' },
              { text: '12 · 量化掉点诊断、混合精度与 INT4 分组量化', link: '/tutorials/12-quantization-rescue-and-int4' },
              { text: '13 · 大模型极低比特量化：GGUF、imatrix、AWQ 与 KV', link: '/tutorials/13-llm-quant-gguf-awq-kvcache' }
            ]
          },
          {
            text: '模块五 · 底层算子与内核加速',
            items: [
              { text: '14 · 矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM', link: '/tutorials/14-im2col-and-gemm-opt' },
              { text: '15 · SIMD 向量化：ARM NEON 与 x86 AVX2 双平台', link: '/tutorials/15-simd-neon-and-avx2' },
              { text: '16 · 推理引擎内核：DAG 调度与静态内存规划', link: '/tutorials/16-engine-internals-memory-plan' },
              { text: '17 · CUDA GPU 异构编程入门', link: '/tutorials/17-cuda-fundamentals' }
            ]
          },
          {
            text: '模块六 · 工业引擎、层级 B LLM 部署与交付',
            items: [
              { text: '18 · 视觉推理引擎：ORT、NCNN 与 TensorRT', link: '/tutorials/18-ort-ncnn-tensorrt' },
              { text: '19 · 国产 NPU 架构与 RK3588 RKNN 零拷贝', link: '/tutorials/19-npu-rknn-zero-copy' },
              { text: '20 · llama.cpp 原生 C/C++ API 与 MoE 卸载调优', link: '/tutorials/20-llamacpp-cpp-api-and-offload' },
              { text: '21 · 跨端 LLM 引擎：ExecuTorch、MNN-LLM、LiteRT-LM 与 RKLLM', link: '/tutorials/21-cross-platform-llm-engines' },
              { text: '22 · 端侧 LLM 工程优化：Prefix Cache、Thinking、MTP 与 GBNF', link: '/tutorials/22-llm-runtime-opt-and-tooling' },
              { text: '23 · 高吞吐并发流水线、工业规约与 Profiling', link: '/tutorials/23-pipeline-protocol-profiling' },
              { text: '24 · 现代 CMake、交叉编译、ASan 与工业交付', link: '/tutorials/24-cmake-cross-compile-delivery' }
            ]
          }
        ]
      },
      {
        text: '三大旗舰项目',
        items: [
          { text: '项目总览与百元硬件实验室', link: '/projects/' },
          { text: '项目一 · EdgeVision-GW（视觉/NPU 工业网关）', link: '/projects/edgevision-gw/' },
          { text: '项目二 · MiniInfer（从零手写 C++17 推理内核）', link: '/projects/mini-infer/' },
          { text: '项目三 · EdgeLLM-Runtime（层级 B 端侧大模型引擎）', link: '/projects/edgellm-runtime/' }
        ]
      },
      { text: '资源全景', link: '/resources/' }
    ],

    sidebar: {
      '/roadmap/': [
        {
          text: '转型战略与路线规划',
          collapsed: false,
          items: [
            { text: '24 周双主线路线与课程依赖表', link: '/roadmap/' },
            { text: '本科突围与高频面试真题', link: '/roadmap/interview-guide' }
          ]
        },
        {
          text: '直达课程与三大项目',
          collapsed: false,
          items: [
            { text: '从第 01 章开始系统学习 →', link: '/tutorials/01-env-and-toolchain' },
            { text: '项目一 · EdgeVision-GW（视觉）→', link: '/projects/edgevision-gw/' },
            { text: '项目二 · MiniInfer（手写内核）→', link: '/projects/mini-infer/' },
            { text: '项目三 · EdgeLLM-Runtime（LLM）→', link: '/projects/edgellm-runtime/' }
          ]
        }
      ],

      '/tutorials/': [
        {
          text: '模块一 · 工程底座与硬件体系',
          collapsed: false,
          items: [
            { text: '01 · 开发环境搭建与端侧工具链全景', link: '/tutorials/01-env-and-toolchain' },
            { text: '02 · 端侧异构硬件架构与 Roofline 模型', link: '/tutorials/02-hardware-and-roofline' },
            { text: '03 · 面向 AI 推理的现代 C++17 核心内功', link: '/tutorials/03-modern-cpp-for-ai' }
          ]
        },
        {
          text: '模块二 · 视觉算子与检测链路',
          collapsed: false,
          items: [
            { text: '04 · 张量内存布局与 C++ Tensor 底层实现', link: '/tutorials/04-tensor-and-memory-layout' },
            { text: '05 · CNN 经典算子逐层拆解', link: '/tutorials/05-cnn-operators-math' },
            { text: '06 · 目标检测全链路：YOLOv8、Letterbox、DFL 与 NMS', link: '/tutorials/06-vision-yolo-pipeline' }
          ]
        },
        {
          text: '模块三 · 现代小模型架构（2026 核心）',
          collapsed: false,
          items: [
            { text: '07 · Transformer 与端侧大模型算子全景', link: '/tutorials/07-transformer-and-slm-math' },
            { text: '08 · 混合线性注意力：Gated DeltaNet 与 QSA', link: '/tutorials/08-hybrid-linear-attention-deltanet' },
            { text: '09 · 稀疏 MoE、PLE/Engram 查表、多模态与 MTP', link: '/tutorials/09-moe-engram-multimodal-mtp' }
          ]
        },
        {
          text: '模块四 · 计算图与量化深水区',
          collapsed: false,
          items: [
            { text: '10 · ONNX 图机制、导出排坑与手工手术', link: '/tutorials/10-onnx-and-graph-surgery' },
            { text: '11 · 模型量化原理：定点算术与校准算法', link: '/tutorials/11-quantization-principles' },
            { text: '12 · 量化掉点诊断、混合精度与 INT4 分组量化', link: '/tutorials/12-quantization-rescue-and-int4' },
            { text: '13 · 大模型极低比特量化：GGUF、imatrix、AWQ 与 KV', link: '/tutorials/13-llm-quant-gguf-awq-kvcache' }
          ]
        },
        {
          text: '模块五 · 底层算子与内核加速',
          collapsed: false,
          items: [
            { text: '14 · 矩阵乘优化圣经：Im2Col 与 Cache 分块 GEMM', link: '/tutorials/14-im2col-and-gemm-opt' },
            { text: '15 · SIMD 向量化：ARM NEON 与 x86 AVX2 双平台', link: '/tutorials/15-simd-neon-and-avx2' },
            { text: '16 · 推理引擎内核：DAG 调度与静态内存规划', link: '/tutorials/16-engine-internals-memory-plan' },
            { text: '17 · CUDA GPU 异构编程入门', link: '/tutorials/17-cuda-fundamentals' }
          ]
        },
        {
          text: '模块六 · 工业引擎、层级 B LLM 部署与交付',
          collapsed: false,
          items: [
            { text: '18 · 视觉推理引擎：ORT、NCNN 与 TensorRT', link: '/tutorials/18-ort-ncnn-tensorrt' },
            { text: '19 · 国产 NPU 架构与 RK3588 RKNN 零拷贝', link: '/tutorials/19-npu-rknn-zero-copy' },
            { text: '20 · llama.cpp 原生 C/C++ API 与 MoE 卸载调优', link: '/tutorials/20-llamacpp-cpp-api-and-offload' },
            { text: '21 · 跨端 LLM 引擎：ExecuTorch、MNN-LLM、LiteRT-LM 与 RKLLM', link: '/tutorials/21-cross-platform-llm-engines' },
            { text: '22 · 端侧 LLM 工程优化：Prefix Cache、Thinking、MTP 与 GBNF', link: '/tutorials/22-llm-runtime-opt-and-tooling' },
            { text: '23 · 高吞吐并发流水线、工业规约与 Profiling', link: '/tutorials/23-pipeline-protocol-profiling' },
            { text: '24 · 现代 CMake、交叉编译、ASan 与工业交付', link: '/tutorials/24-cmake-cross-compile-delivery' }
          ]
        }
      ],

      '/projects/': [
        {
          text: '实战总览',
          collapsed: false,
          items: [
            { text: '三大项目总览与百元硬件实验室', link: '/projects/' }
          ]
        },
        {
          text: '项目一 · EdgeVision-GW（视觉/NPU）',
          collapsed: false,
          items: [
            { text: '总览 · 架构蓝图与目录结构', link: '/projects/edgevision-gw/' },
            { text: 'Step 1 · YOLOv8 图手术与 INT8 量化诊断', link: '/projects/edgevision-gw/step1-model-and-quant' },
            { text: 'Step 2 · 双平台 SIMD 预处理与 DFL/NMS 后处理', link: '/projects/edgevision-gw/step2-preprocess-and-postprocess' },
            { text: 'Step 3 · 多后端推理引擎与三级保序流水线', link: '/projects/edgevision-gw/step3-backend-and-pipeline' },
            { text: 'Step 4 · 工业规约服务、CMake 构建与性能压测', link: '/projects/edgevision-gw/step4-protocol-and-build' }
          ]
        },
        {
          text: '项目二 · MiniInfer（手写推理内核）',
          collapsed: false,
          items: [
            { text: '总览 · 从零手写推理引擎蓝图', link: '/projects/mini-infer/' },
            { text: 'Step 1 · 对齐 Tensor、权重导出与 mmap 加载器', link: '/projects/mini-infer/step1-tensor-and-weights' },
            { text: 'Step 2 · 基础算子库与四代进化 SGEMM/INT8 核', link: '/projects/mini-infer/step2-ops-and-gemm' },
            { text: 'Step 3 · DAG 拓扑执行器与 Arena 内存复用规划', link: '/projects/mini-infer/step3-graph-and-memory-pool' },
            { text: 'Step 4 · Transformer 算子、精度验证与压测运行', link: '/projects/mini-infer/step4-transformer-test-bench' }
          ]
        },
        {
          text: '项目三 · EdgeLLM-Runtime（层级 B LLM）',
          collapsed: false,
          items: [
            { text: '总览 · 架构蓝图与 2026 模型账本', link: '/projects/edgellm-runtime/' },
            { text: 'Step 1 · 模型量化选型与 Hybrid/MoE 内存精算器', link: '/projects/edgellm-runtime/step1-model-quant-and-memory' },
            { text: 'Step 2 · libllama RAII 封装与混合状态前缀缓存', link: '/projects/edgellm-runtime/step2-cpp-engine-and-state' },
            { text: 'Step 3 · Thinking 流式分离、GBNF 与 Tool Calling', link: '/projects/edgellm-runtime/step3-thinking-grammar-and-tools' },
            { text: 'Step 4 · CLI 终端、TTFT/TPS 压测与 CMake 构建', link: '/projects/edgellm-runtime/step4-bench-server-and-build' }
          ]
        }
      ],

      '/resources/': [
        {
          text: '精选生态与资料库',
          collapsed: false,
          items: [
            { text: '权威开源仓库与学习资源全景', link: '/resources/' }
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
            buttonText: '搜索教程、Qwen/MoE、项目源码',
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
      message: 'Designed with Apple Minimalist Aesthetics · Dual-Track Edge AI (CV + LLM/MoE)',
      copyright: 'Copyright © 2026 sjhm104 · Edge AI Studio'
    }
  }
})
