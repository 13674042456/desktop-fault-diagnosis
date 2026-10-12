<script setup>
/**
 * App.vue —— 台式机故障诊断专家系统（v2.0）
 *
 * 布局：单栏「诊断工作台」（选方向 + 搜现象 + 标注 + 动作按钮）。
 *
 * ## 为什么只剩一张卡
 * 用户定版：**推理只走思考流**。右栏那份「命中结论/其他方向/推理路径」
 * 一次性展示（ResultPanel）已整体移除；「当前判断」概率条挪进思考流底部，
 * 主页面卡头只保留一行「把握 X% · 最可能 …」作状态。
 *
 * 卡内三步：
 *   ① 选方向（阶段 / 类别，二选一，可折叠；选定后自动收起成一行）
 *   ② 搜现象（已经知道要填什么时用）
 *   ③ 已标注 / 待标注
 */
import { onMounted, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'

import AskPanel from './components/AskPanel.vue'
import SymptomWorkbench from './components/SymptomWorkbench.vue'
import ThoughtStream from './components/ThoughtStream.vue'
import TriageEntry from './components/TriageEntry.vue'
import {
  askResult,
  backendOnline,
  bootstrap,
  canSubmit,
  clearAll,
  closeAsk,
  direction,
  loading,
  observedList,
  openStream,
  stagedList,
  submit,
} from './stores/workspace'
import { useNextQuestion } from './composables/useNextQuestion'

onMounted(bootstrap)

const { verdict } = useNextQuestion()

/** 「① 选方向」的展开态：没选方向时展开，选定后自动收起，避免占满整屏 */
const dirOpen = ref(true)
watch(direction, (d) => {
  dirOpen.value = !d
})

function onClear() {
  clearAll()
  ElMessage.success('已清空全部标注与候选。')
}

/** 开始推理 = 进入思考流的问答模式（浮层滑出，先回放再在底部一问一答） */
async function onStart() {
  if (!canSubmit.value) {
    ElMessage.warning('请至少标注一项现象（成立或不成立）。')
    return
  }
  try {
    const d = await submit({ openStream: true })
    if (!d.fired_count && !(d.near_misses || []).length) {
      ElMessage.info('当前证据还不足以匹配任何规则。')
    } else if (!d.fired_count) {
      ElMessage.info('尚无完整规则成立 —— 在思考流里继续问答即可。')
    }
  } catch (e) {
    ElMessage.error(e?.message || '推理失败')
  }
}
</script>

<template>
  <div class="page">
    <header class="page-header">
      <h1 class="page-title">台式机故障诊断专家系统</h1>
      <div class="header-meta">
        <span class="dot" :class="backendOnline ? 'online' : 'offline'" />
        <span>{{ backendOnline ? '后端已连接' : '后端未连接' }}</span>
      </div>
    </header>

    <el-alert
      v-if="!backendOnline"
      class="offline"
      type="error"
      :closable="false"
      show-icon
      title="未能连接到后端服务"
    >
      <template #default>
        请在 <code>backend/</code> 下启动服务：
        <code>python run.py backend</code> 或
        <code>uvicorn main:app --reload --port 8000</code>。
      </template>
    </el-alert>

    <div class="workspace">
      <!-- 唯一一张卡：诊断工作台（推理在思考流浮层里进行） -->
      <section class="card workbench">
        <div class="card-head">
          <div class="card-title">
            诊断工作台
            <span class="card-hint">
              已标注 {{ observedList.length }} 项<template v-if="verdict">
                · 把握 {{ verdict.percent }}% · {{ verdict.fault }}</template
              >
            </span>
          </div>
          <div class="wb-actions">
            <button
              v-if="observedList.length || stagedList.length"
              type="button"
              class="link"
              @click="onClear"
            >
              清空
            </button>
            <button
              type="button"
              class="btn ghost"
              title="打开思考流 —— 一次问一项，答完自动续问"
              @click="openStream"
            >
              思考流
            </button>
            <button
              type="button"
              class="btn primary"
              :disabled="!canSubmit || loading"
              @click="onStart"
            >
              {{ loading ? '推理中…' : '开始推理' }}
            </button>
          </div>
        </div>

        <!-- 两栏：左「选方向」右「搜现象 + 标注」，把 1240px 的宽度用起来 -->
        <div class="wb-grid">
          <div class="wb-col">
            <button type="button" class="dir-toggle" @click="dirOpen = !dirOpen">
              <span class="dt-kicker">① 选方向</span>
              <span class="dt-hint">{{ direction ? direction.name : '选一个故障类别' }}</span>
              <span class="dt-arrow">{{ dirOpen ? '收起' : '展开' }}</span>
            </button>
            <TriageEntry v-show="dirOpen" />
          </div>

          <div class="wb-col">
            <div class="row-label">
              ② 搜现象
              <span class="faint">（已经知道要填什么）</span>
            </div>
            <SymptomWorkbench />
          </div>
        </div>
      </section>
    </div>

    <AskPanel v-if="askResult" @close="closeAsk" />

    <!-- 推理思考流（右侧滑出浮层） -->
    <ThoughtStream />
  </div>
</template>

<style scoped>
.offline {
  margin-bottom: 16px;
}

.offline code {
  background: var(--surface-2);
  border-radius: 6px;
  padding: 1px 6px;
  font-size: 12px;
}

/* 推理只走思考流 → 页面只有一张工作台卡，撑满 1240 的版心 */
.workspace {
  margin: 0;
}

/* 卡内两栏：左窄（选方向）右宽（搜现象 + 标注） */
.wb-grid {
  display: grid;
  grid-template-columns: minmax(0, 400px) minmax(0, 1fr);
  gap: 24px;
  align-items: start;
}

.wb-col {
  min-width: 0;
}

@media (max-width: 960px) {
  .wb-grid {
    grid-template-columns: 1fr;
  }
}

/* 卡头状态行：把握 + 结论名可能很长，截断防撑爆（悬停看不全就算了，浮层里有全称） */
.card-title .card-hint {
  display: inline-block;
  max-width: 420px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  vertical-align: bottom;
}

.wb-actions {
  display: flex;
  align-items: center;
  gap: 8px;
  flex: 0 0 auto;
}

.btn {
  appearance: none;
  font-family: inherit;
  font-size: 13px;
  border-radius: 999px;
  padding: 8px 20px;
  cursor: pointer;
  border: 1px solid transparent;
  flex: 0 0 auto;
  transition: background 0.15s ease, opacity 0.15s ease;
}

.btn.primary {
  background: var(--primary);
  color: #fff;
}

.btn.primary:hover:not(:disabled) {
  background: var(--primary-hover);
}

.btn.primary:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.btn.ghost {
  background: var(--surface-2);
  color: var(--text-2);
  border-color: var(--border);
}

.btn.ghost:hover {
  color: var(--primary);
  border-color: var(--primary);
}

/* ---------- 左栏「诊断工作台」 ---------- */
.workbench {
  display: flex;
  flex-direction: column;
}

/* 「① 选方向」折叠条：既是开关，也是当前方向的状态显示 */
.dir-toggle {
  appearance: none;
  display: flex;
  align-items: center;
  gap: 9px;
  width: 100%;
  font-family: inherit;
  cursor: pointer;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 9px 12px;
  margin-bottom: 10px;
  transition: border-color 0.15s ease;
}

.dir-toggle:hover {
  border-color: var(--primary);
}

.dt-kicker {
  flex: 0 0 auto;
  font-size: 12.5px;
  font-weight: 700;
  color: var(--text-2);
}

.dt-hint {
  flex: 1 1 auto;
  min-width: 0;
  font-size: 12.5px;
  color: var(--primary);
  text-align: left;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.dt-arrow {
  flex: 0 0 auto;
  font-size: 11.5px;
  color: var(--text-3);
}

.row-label {
  font-size: 12.5px;
  color: var(--text-2);
  margin: 0 0 9px;
}

.row-label .faint {
  margin-left: 6px;
}

.link {
  appearance: none;
  border: none;
  background: none;
  color: var(--text-3);
  font-family: inherit;
  font-size: 12px;
  cursor: pointer;
  padding: 2px 4px;
}

.link:hover {
  color: var(--danger);
}
</style>
