import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Edge AI Studio',
  description: '面向 C/C++ 工程师的端侧 AI 部署与异构推理全景指南',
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
          { text: '16 周转型全景路线图', link: '/roadmap/' },
          { text: '本科突围与高频面试真题', link: '/roadmap/interview-guide' }
        ]
      },
      {
        text: '核心教程',
        items: [
          {
            text: '基础与图优化',
            items: [
              { text: '01 · 端侧硬件体系与 Roofline 模型', link: '/tutorials/01-mindset-and-arch' },
              { text: '02 · 写给 C++ 工程师的网络与内存布局', link: '/tutorials/02-dl-and-model-arch' },
              { text: '03 · ONNX 中间表示与计算图融合', link: '/tutorials/03-onnx-and-graph-opt' }
            ]
          },
          {
            text: '量化与推理引擎',
            items: [
              { text: '04 · 模型量化原理与掉点急救 SOP', link: '/tutorials/04-quantization-deep-dive' },
              { text: '05 · 主流推理引擎与 C++17 封装实战', link: '/tutorials/05-inference-engines' },
              { text: '06 · 国产 NPU 架构与 RKNN 板端零拷贝', link: '/tutorials/06-npu-toolchain-rknn' }
            ]
          },
          {
            text: '异构加速与端侧大模型',
            items: [
              { text: '07 · ARM NEON 指令集与 CUDA 算子加速', link: '/tutorials/07-simd-neon-cuda' },
              { text: '08 · 高吞吐 C++ 内存池与多线程流水线', link: '/tutorials/08-cpp-pipeline-engineering' },
              { text: '09 · 端侧大模型（SLM）部署与极致压缩', link: '/tutorials/09-on-device-llm' },
              { text: '10 · 现代 CMake、交叉编译与工程化交付', link: '/tutorials/10-build-and-cross-compile' }
            ]
          }
        ]
      },
      {
        text: '实战项目',
        items: [
          { text: '实战项目总览与开发板选型', link: '/projects/' },
          { text: 'P1 · 工业边缘视觉巡检智能网关', link: '/projects/p1-edge-vision-gateway' },
          { text: 'P2 · INT8 量化掉点诊断与混合精度工具', link: '/projects/p2-quantization-rescue' },
          { text: 'P3 · 从零手写 C++17 / NEON 推理内核', link: '/projects/p3-custom-simd-operators' },
          { text: 'P4 · 端侧离线大模型 C++ 流式推理终端', link: '/projects/p4-edge-llm-assistant' }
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
            { text: '16 周转型全景路线图', link: '/roadmap/' },
            { text: '本科突围与高频面试真题', link: '/roadmap/interview-guide' }
          ]
        },
        {
          text: '快速跳转',
          collapsed: false,
          items: [
            { text: '进入第 1 章核心教程 →', link: '/tutorials/01-mindset-and-arch' },
            { text: '浏览 4 大简历实战项目 →', link: '/projects/' }
          ]
        }
      ],

      '/tutorials/': [
        {
          text: '第一部分 · 体系认知与图表示',
          collapsed: false,
          items: [
            { text: '01 · 端侧硬件体系与 Roofline 模型', link: '/tutorials/01-mindset-and-arch' },
            { text: '02 · 写给 C++ 工程师的网络与内存布局', link: '/tutorials/02-dl-and-model-arch' },
            { text: '03 · ONNX 中间表示与计算图融合', link: '/tutorials/03-onnx-and-graph-opt' }
          ]
        },
        {
          text: '第二部分 · 模型压缩与推理框架',
          collapsed: false,
          items: [
            { text: '04 · 模型量化原理与掉点急救 SOP', link: '/tutorials/04-quantization-deep-dive' },
            { text: '05 · 主流推理引擎与 C++17 封装实战', link: '/tutorials/05-inference-engines' },
            { text: '06 · 国产 NPU 架构与 RKNN 板端零拷贝', link: '/tutorials/06-npu-toolchain-rknn' }
          ]
        },
        {
          text: '第三部分 · 底层加速与系统工程',
          collapsed: false,
          items: [
            { text: '07 · ARM NEON 指令集与 CUDA 算子加速', link: '/tutorials/07-simd-neon-cuda' },
            { text: '08 · 高吞吐 C++ 内存池与多线程流水线', link: '/tutorials/08-cpp-pipeline-engineering' },
            { text: '09 · 端侧大模型（SLM）部署与极致压缩', link: '/tutorials/09-on-device-llm' },
            { text: '10 · 现代 CMake、交叉编译与工程化交付', link: '/tutorials/10-build-and-cross-compile' }
          ]
        }
      ],

      '/projects/': [
        {
          text: '端到端板端实战项目',
          collapsed: false,
          items: [
            { text: '项目总览与百元实验室搭建', link: '/projects/' },
            { text: 'P1 · 工业边缘视觉巡检智能网关', link: '/projects/p1-edge-vision-gateway' },
            { text: 'P2 · INT8 量化掉点诊断与混合精度工具', link: '/projects/p2-quantization-rescue' },
            { text: 'P3 · 从零手写 C++17 / NEON 推理内核', link: '/projects/p3-custom-simd-operators' },
            { text: 'P4 · 端侧离线大模型 C++ 流式推理终端', link: '/projects/p4-edge-llm-assistant' }
          ]
        }
      ],

      '/resources/': [
        {
          text: '精选生态与资料库',
          collapsed: false,
          items: [
            { text: '60+ 权威开源仓库与学习资源', link: '/resources/' }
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
            buttonText: '搜索教程、算子、项目',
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
      message: 'Designed with Apple Minimalist Aesthetics · Built for C/C++ Edge AI Engineers',
      copyright: 'Copyright © 2026 sjhm104 · Edge AI Studio'
    }
  }
})
