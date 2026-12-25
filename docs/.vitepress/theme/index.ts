import DefaultTheme from 'vitepress/theme'
import type { Theme } from 'vitepress'
import PortalHome from './components/PortalHome.vue'
import EdgeAiHome from './components/EdgeAiHome.vue'
import EmbodiedHome from './components/EmbodiedHome.vue'
import ProgressChecklist from './components/ProgressChecklist.vue'
import ResourceCardGrid from './components/ResourceCardGrid.vue'
import './custom.css'

export default {
  extends: DefaultTheme,
  enhanceApp({ app }) {
    app.component('PortalHome', PortalHome)
    app.component('EdgeAiHome', EdgeAiHome)
    app.component('EmbodiedHome', EmbodiedHome)
    app.component('ProgressChecklist', ProgressChecklist)
    app.component('ResourceCardGrid', ResourceCardGrid)
  }
} satisfies Theme
