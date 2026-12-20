import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import AppleHome from './components/AppleHome.vue'
import ProgressChecklist from './components/ProgressChecklist.vue'
import ResourceCardGrid from './components/ResourceCardGrid.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('AppleHome', AppleHome)
    app.component('ProgressChecklist', ProgressChecklist)
    app.component('ResourceCardGrid', ResourceCardGrid)
  }
} satisfies Theme
