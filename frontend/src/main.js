import { createApp } from 'vue'
import ElementPlus from 'element-plus'
import zhCn from 'element-plus/es/locale/lang/zh-cn'
import 'element-plus/dist/index.css'
// Element Plus 暗色变量（挂在 html.dark 上生效）
import 'element-plus/theme-chalk/dark/css-vars.css'

import './styles/theme.css'
import App from './App.vue'

// 跟随系统主题。index.html 里已提前挂过一次，这里只是兜底。
const mq = window.matchMedia?.('(prefers-color-scheme: dark)')
if (mq) {
  mq.addEventListener('change', (e) => {
    document.documentElement.classList.toggle('dark', e.matches)
  })
}

// 必须显式指定中文语言包：不配的话 Element Plus 所有内置文案都是英文
// （「No matching data」「No data」这类），对中文用户是纯噪音。
createApp(App).use(ElementPlus, { locale: zhCn }).mount('#app')
