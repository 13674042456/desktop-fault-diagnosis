# 台式机故障诊断专家系统

基于**产生式规则**与**概率推理**的台式机整机故障诊断系统。前端 Vue 3 + Vite，后端 FastAPI，
知识库含 **283 条规则 / 630 个现象**，采用三值逻辑（true / false / unknown）与 Noisy-OR 贝叶斯网络。

## 功能

- **问答式诊断** —— 选一个故障类别 → 思考流里一次问一项（成立 / 不成立）→ 自动重新推理 → 收敛给判断
- **双推理引擎（并发取回）**
  - 规则引擎：三值正向链式推理，要求前提**全部满足**才触发结论
  - 概率引擎：Noisy-OR 贝叶斯网络，允许规则**部分满足**，输出各可能原因的置信度
  - 两套口径不同，界面上分别展示、互不冒充；概率条可点开看推导（哪几条规则、各差哪些前提、如何合并）
- **语义式展示** —— 规则以命题逻辑原形给出：`R45: IF E1 ∧ E91 ∧ E93 ⇒ F43`
- **收敛判据** —— 把握 ≥ 70%（判断已定），或连续 3 轮无实质提升（平台期，先到这里）；也可手动「先看结论」
- **模糊搜索** —— 630 个现象支持乱序、错字、直接输编码（如 `E91`）
- **反向问询** —— 给定目标结论，返回「要确认它还需观测哪些现象」
- **三值语义** —— 「没标注」≠「观察到不成立」，界面上不产生这个歧义

## 目录结构

```
frontend/          Vue 3 + Vite + Element Plus
  src/components/  界面组件（诊断工作台 / 思考流 / 反向问询）
  src/composables/ useNextQuestion —— 「下一问问什么」的模块级单例
  src/utils/       nextStep（问题排序）/ convergence（收敛判定）/ fuzzy（模糊搜索）
  scripts/         自检脚本（纯函数回测）
backend/           FastAPI
  main.py          接口入口
  kb_v2/           知识库与推理引擎（engine_v2 规则 / bayes_v2 概率）
  legacy_v1/       v1.0 旧版（已下线，保留以备对照）
docs/              文档与界面截图
```

## 快速启动

### 后端（默认 8000）

```bash
cd backend
pip install -r requirements.txt
python run.py backend          # 或 uvicorn main:app --reload --port 8000
```

健康检查：`curl http://127.0.0.1:8000/api/health`

### 前端（默认 5180）

```bash
cd frontend
npm install
npm run dev
```

打开 <http://localhost:5180/>。前端通过 Vite 代理访问后端 `/api`。

## 测试

纯函数自检（无需服务）：

```bash
cd frontend
node scripts/check-next-step.mjs    # 问题排序 67 项
node scripts/check-convergence.mjs  # 收敛判定 / 概率推导 41 项
node scripts/check-fuzzy.mjs        # 模糊搜索 21 项
```

后端测试：

```bash
cd backend
pytest kb_v2/test_kb.py kb_v2/test_bayes.py
```

## 设计说明

若干处取舍都写在代码注释里，附实测数据而非推测，例如：

- `frontend/src/utils/convergence.js` —— 为什么停止判据是「把握 70%」+「平台期」，
  以及为什么**不能**用「问够 N 项就收尾」（附 25 轮实测曲线）
- `frontend/src/utils/nextStep.js` —— 问题排序的五级判据与各自实测表现
- `frontend/src/composables/useNextQuestion.js` —— 为什么候选问题必须是模块级单例

## 界面

![诊断工作台](docs/screenshots/beauty-page.png)

![思考流](docs/screenshots/stream-qa-log.png)
