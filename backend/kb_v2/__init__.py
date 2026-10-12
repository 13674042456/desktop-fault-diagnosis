# -*- coding: utf-8 -*-
"""kb_v2 —— 规则库 v2.0 的知识层（已转正为后端主线）。

模块结构
--------
kb_importer   CSV（+ overlay 补充分支）→ 内存知识库
engine_v2     三值正向链式推理 / 反向问询 / 部分命中 / 现象搜索
bayes_v2      Noisy-OR 贝叶斯网络概率推理（结论互不排斥，不归一化为 1）
overlay_branches.json   补充分支（AI 生成，待人工复核）

对外只暴露下面这几个符号，上层（main.py）不需要知道内部结构。
"""

from .kb_importer import (
    CONTEXT_SYMBOLS,
    STRENGTH,
    KnowledgeBase,
    load,
    reload,
)
from .bayes_v2 import infer_probabilities
from .engine_v2 import ask, category_detail, infer, search, triage

__all__ = [
    "CONTEXT_SYMBOLS",
    "STRENGTH",
    "KnowledgeBase",
    "load",
    "reload",
    "infer",
    "ask",
    "search",
    "triage",
    "category_detail",
    "infer_probabilities",
]
