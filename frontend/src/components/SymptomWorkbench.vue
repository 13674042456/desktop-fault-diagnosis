<script setup>
/**
 * SymptomWorkbench —— 左栏：现象工作台
 *
 * 三块：搜索添加 / 已标注（三态）/ 待标注
 * 关键约束：这里没有「未观察」这个可选项 —— 没标注就是没标注，
 * 与「观察到了不成立(false)」是两件事。后端的三值语义靠这一点成立。
 */
import { computed, nextTick, ref, watch } from 'vue'
import { ElMessage } from 'element-plus'

import {
  localSearch,
  observedList,
  setState,
  stage,
  stagedList,
  unstage,
} from '../stores/workspace'
import { highlightSegments } from '../utils/fuzzy'
import { isHealthySymptom } from '../utils/symptomTrait'

const keyword = ref('')

/**
 * 命中项：额外切出高亮片段，模板直接循环渲染。
 * 同时打出「正常表现」标记 —— 用于把健康侧观测与故障现象分开排，
 * 见 utils/symptomTrait.js（只影响展示，不参与推理）。
 */
const hits = computed(() => {
  if (!keyword.value.trim()) return []
  return localSearch(keyword.value).map((h) =>
    Object.assign({}, h, {
      _segs: highlightSegments(h.label, h._marks),
      healthy: isHealthySymptom(h.label),
    })
  )
})

/* 故障现象排前面；「正常表现」单独一组沉下去，并给组标题。
   两组的内部顺序仍按搜索得分，不做二次排序。 */
const faultHits = computed(() => hits.value.filter((h) => !h.healthy))
const healthyHits = computed(() => hits.value.filter((h) => h.healthy))

function add(code) {
  const added = stage(code)
  if (!added) ElMessage.info('这一项已经标注过，或已在待标注里了。')
  keyword.value = ''
}

/**
 * 待标注区在左栏下方，而触发它的按钮多在右栏（部分命中 / 补采建议）或上方分诊入口。
 * 只弹一条 message 的话，用户很容易觉得「点了没反应」——所以数量增加时把它滚进视野。
 * 用 block:'nearest'，本来就在视野内则完全不滚动，不打扰。
 */
const stagedBlock = ref(null)
let lastStagedCount = 0
watch(
  () => stagedList.value.length,
  async (n) => {
    if (n > lastStagedCount) {
      await nextTick()
      stagedBlock.value?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
    }
    lastStagedCount = n
  }
)
</script>

<template>
  <!-- 只渲染内容，卡片外壳与标题（已标注 N 项 / 清空）由 App.vue 的「诊断工作台」提供 -->
  <div class="wb-body">
    <!-- 搜索 -->
    <div class="search-box">
      <input
        v-model="keyword"
        class="search-input"
        type="text"
        placeholder="搜索现象：风扇 / 黑屏 / E91"
      />
      <div v-if="hits.length" class="search-hits">
        <!-- ① 故障现象 -->
        <div v-if="faultHits.length" class="hit-group">
          <button
            v-for="h in faultHits"
            :key="h.code"
            type="button"
            class="hit"
            @click="add(h.code)"
          >
            <span class="chip">{{ h.code }}</span>
            <span class="hit-label">
              <template v-if="h._segs">
                <span v-for="(seg, i) in h._segs" :key="i" :class="{ hl: seg.on }">{{ seg.text }}</span>
              </template>
              <template v-else>{{ h.label }}</template>
            </span>
            <span v-if="h._fuzzy" class="tag-fuzzy" title="跳字 / 乱序 / 容错命中">模糊</span>
            <span v-if="h.source === 'overlay'" class="tag-new">补充</span>
            <span class="hit-add">+</span>
          </button>
        </div>

        <!-- ② 正常表现 —— 不是噪音，是排除证据（风扇转 ⇒ 供电正常 ⇒ 排除「不上电」） -->
        <div v-if="healthyHits.length" class="hit-group">
          <div class="hit-group-head">正常表现 · 用于排除</div>
          <button
            v-for="h in healthyHits"
            :key="h.code"
            type="button"
            class="hit healthy"
            @click="add(h.code)"
          >
            <span class="chip">{{ h.code }}</span>
            <span class="hit-label">
              <template v-if="h._segs">
                <span v-for="(seg, i) in h._segs" :key="i" :class="{ hl: seg.on }">{{ seg.text }}</span>
              </template>
              <template v-else>{{ h.label }}</template>
            </span>
            <span class="tag-healthy">正常表现</span>
            <span v-if="h.source === 'overlay'" class="tag-new">补充</span>
            <span class="hit-add">+</span>
          </button>
        </div>
      </div>
      <div v-else-if="keyword.trim()" class="faint no-hit">
        没有匹配。支持乱序、错字，也可直接输编码如 <code>E91</code>
      </div>
    </div>

    <!-- 已标注 -->
    <div class="block">
      <div class="block-title">
        已标注
        <span class="faint">（由你确认）</span>
      </div>
      <div v-if="observedList.length" class="obs-list">
        <div v-for="item in observedList" :key="item.code" class="obs-row">
          <span class="chip">{{ item.code }}</span>
          <span class="obs-label">
            {{ item.label }}
            <span v-if="item.isNew" class="tag-new">补充</span>
          </span>
          <div class="tri">
            <button
              type="button"
              :class="{ on: item.value === true }"
              @click="setState(item.code, true)"
            >
              成立
            </button>
            <button
              type="button"
              :class="{ on: item.value === false }"
              @click="setState(item.code, false)"
            >
              不成立
            </button>
            <button type="button" class="x" title="回到未观察" @click="setState(item.code, null)">
              ×
            </button>
          </div>
        </div>
      </div>
      <!-- 空态不是留白：顺手把用法讲清楚（新用户第一眼最需要的东西） -->
      <div v-if="!observedList.length" class="empty-guide">
        <div class="eg-title">还没有标注任何现象</div>
        <ol class="eg-steps">
          <li>左边<b>选一个故障类别</b>，或在上方搜索现象（支持乱序、错字、编码）</li>
          <li>在<b>思考流</b>里回答「成立 / 不成立」—— 一次只问一项，答完自动续问</li>
          <li>答几项后，浮层底部给出<b>当前判断</b>的概率排序</li>
        </ol>
        <div class="eg-note faint">
          「没标注」≠「不成立」—— 没观察到的现象请留空，这是三值语义的要求
        </div>
      </div>
    </div>

    <!-- 待标注 -->
    <div v-if="stagedList.length" ref="stagedBlock" class="block">
      <div class="block-title">
        待标注
        <span class="faint">（{{ stagedList.length }} 项）</span>
      </div>
      <div class="obs-list">
        <div v-for="item in stagedList" :key="item.code" class="obs-row staged">
          <span class="chip">{{ item.code }}</span>
          <span class="obs-label">
            {{ item.label }}
            <span v-if="item.isNew" class="tag-new">补充</span>
          </span>
          <div class="tri">
            <button type="button" @click="setState(item.code, true)">成立</button>
            <button type="button" @click="setState(item.code, false)">不成立</button>
            <button type="button" class="x" title="移出候选" @click="unstage(item.code)">×</button>
          </div>
        </div>
      </div>
    </div>
  </div>
</template>

<style scoped>
.search-box {
  position: relative;
  margin-bottom: 14px;
}

.search-input {
  width: 100%;
  font-family: inherit;
  font-size: 13.5px;
  color: var(--text);
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 11px 14px;
  outline: none;
  transition: border-color 0.15s ease;
}

.search-input:focus {
  border-color: var(--primary);
  background: var(--surface);
}

.search-hits {
  margin-top: 6px;
  max-height: 236px;
  overflow-y: auto;
  border: 1px solid var(--border);
  border-radius: var(--radius);
  background: var(--surface);
}

.hit {
  display: flex;
  align-items: center;
  gap: 8px;
  width: 100%;
  text-align: left;
  appearance: none;
  font-family: inherit;
  background: none;
  border: none;
  border-bottom: 1px solid var(--border);
  padding: 9px 12px;
  font-size: 13px;
  color: var(--text-2);
  cursor: pointer;
}

.hit-group:last-child .hit:last-child {
  border-bottom: none;
}

/* 第二组（正常表现）之前来一条分隔 —— 两组不是一个性质的东西 */
.hit-group + .hit-group {
  border-top: 6px solid var(--surface-2);
}

.hit-group-head {
  padding: 7px 10px 6px;
  font-size: 11.5px;
  font-weight: 700;
  letter-spacing: 0.2px;
  color: var(--success);
  background: var(--success-soft);
}

/* 正常表现行：左侧竖条 + 稍淡的字，
   与上方的故障现象一眼可分，但仍可点选（它也常常要标） */
.hit.healthy {
  padding-left: 8px;
  border-left: 3px solid var(--success);
}

.hit.healthy .chip {
  color: var(--text-3);
}

.tag-healthy {
  flex: 0 0 auto;
  font-size: 10.5px;
  font-weight: 600;
  color: var(--success);
  background: var(--success-soft);
  border-radius: 5px;
  padding: 1px 5px;
}

.hit:hover {
  background: var(--primary-soft);
  color: var(--text);
}

.hit-label {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.hit-label .hl {
  color: var(--primary);
  font-weight: 700;
}

.tag-fuzzy {
  flex: 0 0 auto;
  font-size: 10.5px;
  color: var(--text-3);
  background: var(--surface-3);
  border-radius: 5px;
  padding: 1px 5px;
}

.hit-add {
  color: var(--primary);
  font-weight: 700;
}

.no-hit {
  font-size: 12.5px;
  line-height: 1.7;
  margin-top: 6px;
}

.no-hit code {
  background: var(--surface-3);
  border-radius: 5px;
  padding: 1px 5px;
  font-size: 11.5px;
}

.block + .block {
  margin-top: 16px;
  padding-top: 14px;
  border-top: 1px solid var(--border);
}

.block-title {
  font-size: 12.5px;
  color: var(--text-2);
  margin-bottom: 8px;
}

.block-title .faint {
  font-size: 11.5px;
  margin-left: 5px;
}

.obs-list {
  display: flex;
  flex-direction: column;
  gap: 6px;
  max-height: 340px;
  overflow-y: auto;
  padding-right: 4px;
}

.obs-row {
  display: flex;
  align-items: center;
  gap: 9px;
  background: var(--surface-2);
  border: 1px solid var(--border);
  border-radius: var(--radius-sm);
  padding: 9px 11px;
  font-size: 13px;
}

.obs-row.staged {
  border-style: dashed;
}

.obs-label {
  flex: 1;
  min-width: 0;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  color: var(--text-2);
}

.tri {
  display: flex;
  flex: 0 0 auto;
  border: 1px solid var(--border-strong);
  border-radius: 999px;
  overflow: hidden;
}

.tri button {
  appearance: none;
  font-family: inherit;
  font-size: 11.5px;
  padding: 3px 10px;
  background: var(--surface);
  color: var(--text-3);
  border: none;
  cursor: pointer;
  transition: background 0.12s ease, color 0.12s ease;
}

.tri button + button {
  border-left: 1px solid var(--border-strong);
}

.tri button:hover {
  color: var(--text);
}

.tri button.on:first-child {
  background: var(--success);
  color: #fff;
}

.tri button.on:nth-child(2) {
  background: var(--danger);
  color: #fff;
}

.tri button.x {
  padding: 3px 9px;
}

.tri button.x:hover {
  background: var(--surface-3);
  color: var(--danger);
}

.tag-new {
  font-size: 10.5px;
  color: var(--warning);
  background: var(--warning-soft);
  border-radius: 5px;
  padding: 1px 5px;
  margin-left: 5px;
}

.empty-inline {
  font-size: 12.5px;
  line-height: 1.6;
}

/* 空态三步引导 —— 既是说明书，也把右栏的空白填起来 */
.empty-guide {
  border: 1px dashed var(--border-strong);
  border-radius: var(--radius);
  padding: 14px 16px;
  background: var(--surface-2);
}

.eg-title {
  font-size: 13px;
  font-weight: 500;
  color: var(--text-2);
  margin-bottom: 8px;
}

.eg-steps {
  margin: 0;
  padding-left: 20px;
  font-size: 12.5px;
  line-height: 1.9;
  color: var(--text-3);
}

.eg-steps b {
  color: var(--text-2);
  font-weight: 500;
}

.eg-note {
  margin-top: 9px;
  padding-top: 9px;
  border-top: 1px dashed var(--border);
  font-size: 11.5px;
  line-height: 1.6;
}
</style>
