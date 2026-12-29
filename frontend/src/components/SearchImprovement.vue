<script setup>
import { computed, ref } from 'vue'
import { searchLabArtifactUrl, searchLabRequest } from '../api/searchLab'
import { percent } from './searchPresentation'

const props = defineProps({ improvement: { type: Object, required: true } })
const data = computed(() => props.improvement)
const headline = computed(() => data.value.headline || {})
const audit = computed(() => data.value.replay_audit || {})
const paired = computed(() => data.value.paired_replay || {})
const fullTest = computed(() => data.value.full_test || {})
const calibration = computed(() => data.value.calibration || {})
const fullRows = computed(() => [
  ...(fullTest.value.conditions || []),
  ...(fullTest.value.frozen_baseline || []),
])
const calibrationRows = computed(() => {
  const value = calibration.value
  const rows = [{ key: 'raw', label: '原始 LLM 分数', features: 'score', ...(value.raw || {}) }]
  const labels = {
    platt_score_only: 'Platt · 仅 LLM 分数',
    platt_score_legality: 'Platt · LLM 分数 + 程序合法性（部署）',
    platt_score_legality_error: 'Platt · 分数 + 合法性 + 错误比例',
  }
  for (const [key, item] of Object.entries(value.models || {})) {
    rows.push({ key, label: labels[key] || key, features: (item.features || []).join(' + '), ...item })
  }
  return rows
})
const sample = computed(() => data.value.contrast_examples_sample || { examples: [] })
const pairedMax = computed(() => Math.max(1, ...(paired.value.conditions || []).map(r => r.mean_expanded)))
const fullMax = computed(() => Math.max(1, ...fullRows.value.map(r => r.mean_expanded || 0)))
const pathText = example => (example.path || []).map(edge => `${edge.head} —${edge.relation}→ ${edge.tail}`).join('；')
const fixed = (value, digits = 2) => value == null ? '—' : Number(value).toFixed(digits)

const demoLoading = ref(false)
const demoData = ref(null)
const demoError = ref('')
async function runReplayDemo() {
  demoLoading.value = true
  demoError.value = ''
  try {
    demoData.value = await searchLabRequest('/replay-demo')
  } catch (error) {
    demoError.value = error.message || '回放演示失败，请检查后端服务。'
  } finally {
    demoLoading.value = false
  }
}
</script>

<template>
  <section class="improvement">
    <header class="improvement-heading">
      <div>
        <span class="lab-section-number">PERSONAL IMPROVEMENT / BASELINE + MODULE</span>
        <h3>个人改进模块<span>.</span></h3>
        <p>以小组五次课堂报告的系统为基线，在保持答案只来自图谱核验路径的前提下，补上三项可对比验证的改进：程序化约束校验、对比式检索增强、小样本校准。</p>
      </div>
      <span class="lab-mini-tag">离线可复现</span>
    </header>

    <div class="replay-demo lab-panel">
      <div class="replay-demo-copy">
        <span class="lab-section-number">OFFLINE REPLAY DEMO</span>
        <h4>无 API 密钥回放演示</h4>
        <p>不需要 DeepSeek 密钥：用已记录的 72 条真实评分重新跑 18 题 B1 / M1 回放，现场验证约束校验把 64 条不合法前缀的 legal=true 改写为 false，并把结果与冻结实验 JSON 逐项核对。</p>
      </div>
      <button class="replay-demo-button" :disabled="demoLoading" @click="runReplayDemo">
        {{ demoLoading ? '正在回放…' : '运行 18 题回放演示' }}
      </button>
    </div>
    <p v-if="demoError" class="replay-demo-error">{{ demoError }}</p>
    <div v-if="demoData" class="replay-demo-result">
      <div class="replay-demo-stats">
        <span><small>模式</small><b>{{ demoData.mode === 'offline_replay' ? '离线回放' : demoData.mode }}</b></span>
        <span><small>B1 基线 → M1 约束校验</small><b>{{ fixed(demoData.baseline?.mean_expanded) }} → {{ fixed(demoData.guard?.mean_expanded) }}</b></span>
        <span><small>程序校验覆盖</small><b>{{ demoData.guard?.total_guard_overrides || 0 }} / {{ demoData.baseline?.total_llm_calls || 0 }}</b></span>
        <span><small>新增 API 调用</small><b>0 次</b></span>
        <span><small>与冻结实验 JSON</small><b :class="demoData.artifact_matches === true ? 'ok' : demoData.artifact_matches === false ? 'bad' : ''">{{ demoData.artifact_matches === true ? '逐项一致' : demoData.artifact_matches === false ? '存在差异' : '未核对' }}</b></span>
        <span><small>本次计算耗时</small><b>{{ fixed(demoData.elapsed_ms) }} ms</b></span>
      </div>
      <p v-if="demoData.sample_override" class="replay-demo-sample">
        样本覆盖记录：<code>{{ demoData.sample_override.question_id }}</code>
        前缀 <code>{{ (demoData.sample_override.path || []).join(' → ') }}</code>，
        模型给出 legal={{ demoData.sample_override.model_legal }}、score={{ fixed(demoData.sample_override.model_score) }}；
        程序按 <code>{{ (demoData.sample_override.program_reasons || []).join(', ') }}</code> 判为
        legal={{ demoData.sample_override.program_legal }}，覆盖为 legal=false，有效分 {{ fixed(demoData.sample_override.effective_score, 4) }}。
      </p>
      <p class="replay-demo-note">覆盖范围：回放复用真实模型评分，不重新调用 API，因此只检验校验与排序逻辑；题库与图谱为教学规则模板生成的同图转导评估，不代表实机诊断准确率。</p>
    </div>

    <dl class="improvement-highlights">
      <div><dt>非法前缀 legal=true 误判</dt><dd>{{ audit.guard_overrides || 0 }} → {{ audit.illegal_accepted_after_guard || 0 }}<small>程序校验覆盖</small></dd></div>
      <div><dt>18 题配对平均扩展</dt><dd>{{ fixed(headline.paired_llm_expanded) }} → {{ fixed(headline.paired_guard_expanded) }}<small>约束校验回放</small></dd></div>
      <div><dt>136 题留出测试平均扩展</dt><dd>{{ fixed(headline.test_manual_expanded) }} → {{ fixed(headline.test_rag_expanded) }}<small>对比检索替代 LLM</small></dd></div>
      <div><dt>小样本校准 Brier</dt><dd>{{ fixed(headline.calibration_raw_brier, 4) }} → {{ fixed(headline.calibration_brier, 4) }}<small>留一题交叉验证</small></dd></div>
    </dl>

    <div class="improvement-modules">
      <article class="lab-panel improvement-card">
        <span class="lab-section-number">01 / CONSTRAINT GUARD</span>
        <h4>程序化前缀合法性校验</h4>
        <p>按查询合同逐项检查关系序列、逐跳类别、来源审核、循环与跳数上限；模型返回后复核，若模型把不合法前缀判为 legal=true，则强制 legal=false 并用确定性启发值代替评分，仍保留节点评分参与排序。</p>
        <ul class="improvement-facts">
          <li><b>{{ audit.guard_overrides || 0 }} / {{ audit.evaluated_prefixes || 0 }}</b> 条记录的模型 legal=true 被程序改写</li>
          <li>复核后不合法前缀仍被接受：<b>{{ audit.illegal_accepted_after_guard || 0 }}</b></li>
          <li>8 条合法前缀平均模型分 <b>{{ fixed(audit.compatible_score_mean) }}</b>，64 条不合法前缀 <b>{{ fixed(audit.incompatible_score_mean) }}</b>，分数区分度有限</li>
        </ul>
      </article>
      <article class="lab-panel improvement-card">
        <span class="lab-section-number">02 / CONTRASTIVE RETRIEVAL</span>
        <h4>对比式检索增强</h4>
        <p>仅索引训练集路径前缀的五维特征，按剩余跳数分桶做距离加权 kNN：既作为搜索评估器给出路径价值，也为 LLM 提示词检索最近的正例/负例作对照示范；测试题不进入索引。</p>
        <ul class="improvement-facts">
          <li>136 题留出测试：A*_manual <b>{{ fixed(headline.test_manual_expanded) }}</b> → A*_manual_RAG <b>{{ fixed(headline.test_rag_expanded) }}</b> 平均扩展</li>
          <li>18 题配对：<b>{{ fixed(headline.paired_rag_expanded) }}</b> 平均扩展，命中率 100%</li>
          <li>无需 API 密钥；以毫秒级检索开销换取大幅减少节点扩展</li>
        </ul>
      </article>
      <article class="lab-panel improvement-card">
        <span class="lab-section-number">03 / SMALL-SAMPLE CALIBRATION</span>
        <h4>小样本分数校准</h4>
        <p>对 {{ calibration.samples || 72 }} 条真实 DeepSeek 评分（{{ calibration.questions || 18 }} 题、{{ calibration.positives || 8 }} 个合法前缀正例）做留一题逻辑回归校准，输出可直接写入审计记录的 calibrated_score。</p>
        <ul class="improvement-facts">
          <li>原始 Brier <b>{{ fixed(calibration.raw?.brier, 4) }}</b> / ECE <b>{{ fixed(calibration.raw?.ece, 4) }}</b></li>
          <li>部署特征（分数 + 程序合法性）Brier <b>{{ fixed(calibration.models?.platt_score_legality?.brier, 4) }}</b> / ECE <b>{{ fixed(calibration.models?.platt_score_legality?.ece, 4) }}</b></li>
          <li>样本量小，仅作可行性证据；校验特征占主导说明原始模型分区分度不足</li>
          <li v-if="calibration.ranking_ablation">折外校准接入 A* 排序回放：{{ fixed(calibration.ranking_ablation.raw_guard_mean_expanded) }} → {{ fixed(calibration.ranking_ablation.calibrated_ranking_mean_expanded) }}（{{ calibration.ranking_ablation.changed_questions }} 题变化），定位为审计 / 置信度分数</li>
        </ul>
      </article>
    </div>

    <div class="improvement-table-panel lab-panel">
      <div class="improvement-table-heading">
        <h4>18 题配对回放 · 约束校验消融</h4>
        <span>真实 DeepSeek 评分离线回放，不产生新 API 调用</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>编号</th><th>搜索配置</th><th>平均扩展节点数 ↓</th><th>答案命中率</th><th>平均耗时</th><th>平均校验覆盖 / 调用</th></tr></thead>
          <tbody>
            <tr v-for="r in paired.conditions || []" :key="r.key" :class="{ featured: r.key.startsWith('M') }">
              <td><b>{{ r.code }}</b></td>
              <td><span class="improvement-name">{{ r.label }}</span><small>{{ r.description }}</small></td>
              <td><div class="improvement-expansion"><span><i :style="{ width: (r.mean_expanded / pairedMax * 100) + '%' }" /></span><b>{{ fixed(r.mean_expanded) }}</b></div></td>
              <td>{{ percent(r.accuracy) }}</td>
              <td>{{ fixed(r.mean_elapsed_ms) }} ms</td>
              <td>{{ r.total_guard_overrides }} / {{ r.total_llm_calls }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="improvement-table-note">回放与原始记录逐题核对：{{ paired.validation?.compared_runs || 0 }} 次运行，{{ paired.validation?.mismatches || 0 }} 处不一致。B0/B1 复现原始 18 题 A*_manual 与 A*_manual_LLM 的扩展数和答案；M 开头为个人改进配置。</p>
    </div>

    <div class="improvement-table-panel lab-panel">
      <div class="improvement-table-heading">
        <h4>136 题留出测试 · 离线搜索配置</h4>
        <span>同题 / 同预算 / 固定随机种子</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>搜索配置</th><th>答案命中率</th><th>平均扩展节点数 ↓</th><th>冗余路径占比</th><th>平均耗时</th></tr></thead>
          <tbody>
            <tr v-for="r in fullRows" :key="r.variant" :class="{ featured: r.variant?.includes('RAG') }">
              <td><span class="improvement-name">{{ r.label || r.variant }}</span><small>{{ r.description }}</small></td>
              <td>{{ percent(r.accuracy) }}</td>
              <td><div class="improvement-expansion"><span><i :style="{ width: (r.mean_expanded / fullMax * 100) + '%' }" /></span><b>{{ fixed(r.mean_expanded) }}</b></div></td>
              <td>{{ percent(r.mean_redundancy_ratio) }}</td>
              <td>{{ fixed(r.mean_elapsed_ms) }} ms</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="improvement-table-note">检索评估器无需调用模型；表中其单题耗时高于 GA 配置，因为需要计算训练前缀近邻距离，但仍在毫秒级（&lt; 0.1 秒）。BFS、MCTS 使用原小组冻结结果，其余配置在同一环境重跑。</p>
    </div>

    <div class="improvement-table-panel lab-panel">
      <div class="improvement-table-heading">
        <h4>小样本校准 · 留一题交叉验证</h4>
        <span>{{ calibration.samples || 72 }} 条评分 / {{ calibration.questions || 18 }} 题，按题分组避免泄漏</span>
      </div>
      <div class="table-wrap">
        <table>
          <thead><tr><th>校准配置</th><th>特征</th><th>Brier ↓</th><th>ECE ↓</th><th>阈值 0.5 准确率</th></tr></thead>
          <tbody>
            <tr v-for="r in calibrationRows" :key="r.key" :class="{ featured: r.key === 'platt_score_legality' }">
              <td><span class="improvement-name">{{ r.label }}</span></td>
              <td><code>{{ r.features || 'score' }}</code></td>
              <td>{{ fixed(r.brier, 4) }}</td>
              <td>{{ fixed(r.ece, 4) }}</td>
              <td>{{ r.accuracy_at_0_5 == null ? '—' : percent(r.accuracy_at_0_5) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="improvement-table-note">标签定义：该前缀是否可扩展为 oracle 枚举的合法证明路径。部署校准器输出写入审计字段 calibrated_score；Brier 越低越好，ECE 越低越好。由于 8 个正例恰好与程序合法前缀重合，加入合法性特征后交叉验证误差很低，这不代表在更大样本上仍然如此。将折外 calibrated_score 接入 A* 排序的回放消融中，18 题平均扩展 {{ fixed(calibration.ranking_ablation?.raw_guard_mean_expanded) }} → {{ fixed(calibration.ranking_ablation?.calibrated_ranking_mean_expanded) }}（{{ calibration.ranking_ablation?.changed_questions ?? 0 }} 题变化）：校准分主要受程序合法性主导，更适合作为审计 / 置信度分数，而非额外排序信号。</p>
    </div>

    <details v-if="sample.examples?.length" class="improvement-details">
      <summary>对比检索注入 LLM 提示词的近邻样例 <span>{{ sample.question_id }} · {{ (sample.path || []).join(' → ') }}</span></summary>
      <p>当前前缀 {{ (sample.path || []).join(' → ') }} 的检索结果（训练集正/负例，不含答案字段）：</p>
      <ul class="improvement-examples">
        <li v-for="(ex, i) in sample.examples" :key="i">
          <b :class="ex.label">{{ ex.label === 'positive' ? '正例' : '负例' }}</b>
          <span>相似度 {{ fixed(ex.similarity, 3) }} · {{ ex.hops }} 跳 · 来自 {{ ex.question_id }}</span>
          <p>{{ pathText(ex) }}</p>
        </li>
      </ul>
    </details>

    <p class="improvement-caveat">实验边界：真实模型评分来自已记录的 deepseek-flash 响应离线回放；题库与图谱由教学规则模板生成，属于同图转导评估，不代表实机诊断准确率；小样本结论仅作可行性证据。详细字段见下方 JSON 下载。</p>

    <section class="downloads-panel">
      <div><span class="lab-section-number">EXPORT / IMPROVED</span><h4>改进实验数据</h4></div>
      <div class="downloads">
        <a :href="searchLabArtifactUrl('improved-paired-replay.json')" download><span>JSON</span>18 题配对回放与消融 <b>↓</b></a>
        <a :href="searchLabArtifactUrl('improved-full-test.json')" download><span>JSON</span>136 题留出测试结果 <b>↓</b></a>
        <a :href="searchLabArtifactUrl('improved-replay-audit.json')" download><span>JSON</span>72 条评分约束校验审计 <b>↓</b></a>
        <a :href="searchLabArtifactUrl('improved-calibration.json')" download><span>JSON</span>小样本校准与折外预测 <b>↓</b></a>
      </div>
    </section>
  </section>
</template>

<style scoped>
.improvement { margin: 36px 0 30px; padding-top: 28px; border-top: 1px solid var(--border); }
.improvement-heading { display: flex; align-items: flex-start; justify-content: space-between; gap: 20px; margin-bottom: 20px; }
.improvement-heading h3 { font: 500 26px var(--lab-display); margin: 8px 0; }
.improvement-heading h3 > span { color: var(--accent); }
.improvement-heading p { max-width: 780px; font-size: 12px; }
.replay-demo { display: flex; align-items: center; justify-content: space-between; gap: 20px; padding: 18px 20px; margin-bottom: 16px; border: 1px solid var(--accent); border-radius: 10px; background: var(--accent-soft); }
.replay-demo-copy h4 { margin: 8px 0 6px; font-size: 13px; }
.replay-demo-copy p { margin: 0; max-width: 760px; font-size: 11px; color: var(--text-2); line-height: 1.8; }
.replay-demo-button { flex: none; padding: 10px 16px; border: 1px solid var(--accent); border-radius: 6px; background: var(--accent); color: #fff; font-size: 12px; cursor: pointer; }
.replay-demo-button:disabled { opacity: .6; cursor: wait; }
.replay-demo-error { margin: 0 0 16px; padding: 10px 14px; border: 1px solid var(--accent); border-radius: 6px; font-size: 11px; color: var(--accent); }
.replay-demo-result { margin-bottom: 18px; padding: 16px 20px; border: 1px solid var(--border); border-radius: 10px; background: var(--lab-panel); }
.replay-demo-stats { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); gap: 12px; }
.replay-demo-stats span { display: flex; flex-direction: column; gap: 4px; }
.replay-demo-stats small { font-size: 10px; color: var(--text-2); }
.replay-demo-stats b { font-size: 13px; font-weight: 600; }
.replay-demo-stats b.ok { color: var(--success); }
.replay-demo-stats b.bad { color: var(--accent); }
.replay-demo-sample { margin: 14px 0 0; padding-top: 12px; border-top: 1px solid var(--border); font-size: 11px; color: var(--text-2); line-height: 1.8; }
.replay-demo-sample code { font-family: var(--font-mono); font-size: 10px; color: var(--text); }
.replay-demo-note { margin: 8px 0 0; font-size: 10px; color: var(--text-2); line-height: 1.75; }
.improvement-highlights { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); border-block: 1px solid var(--border); margin-bottom: 22px; padding: 20px 0; }
.improvement-highlights > div { padding: 0 20px; border-left: 1px solid var(--border); }
.improvement-highlights > div:first-child { padding-left: 0; border: 0; }
.improvement-highlights dt { font-size: 11px; color: var(--text-2); }
.improvement-highlights dd { font: 500 24px/1.5 var(--lab-display); margin: 4px 0 0; white-space: nowrap; }
.improvement-highlights small { display: block; font: 10px var(--font-sans); color: var(--text-2); margin-top: 4px; }
.improvement-modules { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 14px; margin-bottom: 22px; }
.improvement-card { padding: 20px; }
.improvement-card h4 { font-size: 13px; margin: 10px 0 8px; }
.improvement-card p { font-size: 11px; color: var(--text-2); line-height: 1.85; margin: 0 0 10px; }
.improvement-facts { margin: 0; padding-left: 16px; font-size: 11px; color: var(--text-2); line-height: 1.8; }
.improvement-facts b { color: var(--text); font-weight: 600; }
.improvement-table-panel { overflow: hidden; margin-bottom: 16px; }
.improvement-table-heading { display: flex; justify-content: space-between; align-items: center; gap: 12px; padding: 16px 20px; }
.improvement-table-heading h4 { font-size: 13px; font-weight: 600; }
.improvement-table-heading > span { font-size: 10px; color: var(--text-2); }
.improvement .table-wrap { overflow: auto; }
.improvement table { width: 100%; min-width: 720px; border-collapse: collapse; }
.improvement :is(th, td) { padding: 12px 18px; text-align: left; border-top: 1px solid var(--border); font-size: 11px; vertical-align: middle; }
.improvement th { color: var(--text-2); font-weight: 500; background: var(--lab-panel); }
.improvement tr.featured { background: var(--accent-soft); }
.improvement-name { display: block; font-size: 12px; }
.improvement td small { display: block; margin-top: 3px; font-size: 10px; color: var(--text-2); line-height: 1.5; }
.improvement-expansion { display: flex; gap: 10px; align-items: center; }
.improvement-expansion > span { width: 82px; height: 4px; background: var(--border); border-radius: 2px; overflow: hidden; }
.improvement-expansion i { display: block; height: 100%; min-width: 2px; background: var(--primary); }
.improvement tr.featured .improvement-expansion i { background: var(--accent); }
.improvement-expansion b { font-weight: 500; min-width: 36px; }
.improvement-table-note { padding: 12px 20px; border-top: 1px solid var(--border); font-size: 10px; color: var(--text-2); line-height: 1.75; margin: 0; }
.improvement-details { border: 1px solid var(--border); border-radius: 10px; background: var(--lab-panel); margin-top: 16px; padding: 0 20px; }
.improvement-details summary { cursor: pointer; padding: 16px 0; font-size: 12px; color: var(--text-2); }
.improvement-details summary span { margin-left: 8px; font-family: var(--font-mono); font-size: 10px; color: var(--accent); }
.improvement-details p { font-size: 11px; color: var(--text-2); line-height: 1.8; }
.improvement-examples { list-style: none; margin: 0 0 16px; padding: 0; display: grid; gap: 8px; }
.improvement-examples li { border: 1px solid var(--border); border-radius: 6px; padding: 10px 12px; font-size: 10px; color: var(--text-2); }
.improvement-examples b { display: inline-block; margin-right: 8px; padding: 1px 6px; border-radius: 3px; font-weight: 500; }
.improvement-examples b.positive { color: var(--success); background: var(--accent-soft); }
.improvement-examples b.negative { color: var(--accent); background: var(--lab-panel); border: 1px solid var(--border); }
.improvement-examples p { margin: 6px 0 0; line-height: 1.6; word-break: break-word; }
.improvement-caveat { font-size: 10px; color: var(--text-2); line-height: 1.8; margin: 14px 0 0; }
.downloads-panel { display: grid; grid-template-columns: 180px minmax(0, 1fr); gap: 24px; margin-top: 20px; padding: 20px 0; border-top: 1px solid var(--border); }
.downloads-panel h4 { margin-top: 6px; font-size: 13px; }
.downloads { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
.downloads a { color: var(--text-2); display: flex; align-items: center; gap: 10px; border: 1px solid var(--border); border-radius: 6px; padding: 11px 14px; font-size: 11px; background: var(--lab-panel); text-decoration: none; }
.downloads a:hover { border-color: var(--accent); color: var(--text); }
.downloads a > span { font: 9px var(--font-mono); color: var(--accent); }
.downloads a > b { font-size: 14px; font-weight: 400; margin-left: auto; }
@media (max-width: 1000px) { .improvement-highlights { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 0; } .improvement-modules { grid-template-columns: 1fr; } .replay-demo-stats { grid-template-columns: repeat(3, minmax(0, 1fr)); } }
@media (max-width: 640px) {
  .replay-demo { flex-direction: column; align-items: flex-start; }
  .replay-demo-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .improvement-heading { flex-direction: column; gap: 8px; }
  .improvement-heading h3 { font-size: 22px; }
  .improvement-highlights { grid-template-columns: 1fr; }
  .improvement-highlights > div { padding: 0; border: 0; display: flex; justify-content: space-between; align-items: center; gap: 12px; }
  .improvement-highlights dd { font-size: 22px; }
  .improvement-highlights small { display: inline; margin-left: 6px; }
  .improvement-table-heading { flex-wrap: wrap; padding: 14px; }
  .downloads-panel { grid-template-columns: 1fr; gap: 12px; }
  .downloads { grid-template-columns: 1fr; }
}
</style>