# -*- coding: utf-8 -*-
"""规则库 v2.0 导入器：把「课堂命题逻辑格式」的 CSV 载入内存。

设计原则
--------
1. 只读 CSV 的 forward 行作为正向规则；backward 行建立「目标 → 待验证前提」索引，
   用于反向问询（给目标 F，只问缺哪些 E），不做任何因果反推。
2. 不解析中文。符号的正负由 `antecedent_expression` 里的 `¬` 显式给出；
   中文只作为显示标签。这是文档 §8 明确要求的（"不自动解析中文为额外逻辑原子"）。
3. 三值语义：symbol ∈ {True, False, None(unknown)}。
   `¬E` 成立当且仅当 E 已确知为 False；E 未知不满足 `¬E`。
4. 结论 F 可以反过来作为后续规则的前提（链式），由引擎迭代到不动点。

零第三方依赖，纯标准库。
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from collections import defaultdict


CSV_NAME = "规则库-v2.0.csv"
_HERE = os.path.dirname(os.path.abspath(__file__))

# 上下文事实：所有规则都要求 E1 = 本案例为台式计算机整机诊断。
# 它在 UI 里不是一个「可勾选现象」，而是「进入本诊断器」这个动作本身。
CONTEXT_SYMBOLS = ("E1",)

# rule_type 的证据强度分级（文档 §7：边界/风险不是故障结论）
STRENGTH = {
    "阶段分类": "stage",
    "故障候选": "candidate",
    "定位支持": "locating",
    "排除支持": "exclusion",
    "处置建议": "advice",
    "边界或风险提示": "boundary",
}


def _parse_cond(expr: str) -> dict:
    """把 `E1 ∧ E12 ∧ ¬E13` 解析成 {"E1": True, "E12": True, "E13": False}。

    正负号完全来自表达式本身的 ¬，不猜测中文语义。
    """
    cond = {}
    for m in re.finditer(r"(¬?)\s*([EF]\d+)", expr or ""):
        neg, sym = m.group(1), m.group(2)
        cond[sym] = (neg == "")
    return cond


class KnowledgeBase:
    def __init__(self, csv_path: str = None):
        self.csv_path = csv_path or os.path.join(_HERE, CSV_NAME)
        self.symbols = {}          # code -> label
        self.symbol_kind = {}      # code -> "E" / "F"
        self.rules = []            # 正向规则列表
        self.rules_by_id = {}
        self.backward = {}         # rule_id -> backward 行
        self.by_symbol = defaultdict(list)   # 前提里出现过该 symbol 的正向规则 id
        self.by_conclusion = defaultdict(list)  # 结论 symbol -> 正向规则 id
        self.meta = {}
        self._load()

    # ------------------------------------------------------------------
    def _load(self):
        with io.open(self.csv_path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))

        for r in rows:
            for line in (r["symbol_definitions"] or "").splitlines():
                m = re.match(r"^\s*([EF]\d+)\s*[:：]\s*(.+?)\s*$", line)
                if m:
                    code, label = m.group(1), m.group(2)
                    self.symbols[code] = label
                    self.symbol_kind[code] = code[0]

        for r in rows:
            rid = r["rule_id"].strip()
            if r["direction"] != "forward":
                self.backward[rid] = r
                continue
            cond = _parse_cond(r["antecedent_expression"])
            rule = {
                "id": rid,
                "base_id": r["base_rule_id"].strip(),
                "category": r["category"].strip(),
                "category_code": r["category_code"].strip(),
                "phase": r["phase"].strip(),
                "title": r["title"].strip(),
                "cond": cond,
                "conclude": r["conclusion_symbol"].strip(),
                "rule_type": r["rule_type"].strip(),
                "strength": STRENGTH.get(r["rule_type"].strip(), "other"),
                "priority": int(r["priority"] or 0),
                "scope": r["scope"].strip(),
                "chinese": r["chinese_rule"].strip(),
                "conclusion_text": r["conclusion_text"].strip(),
                "verification_steps": r["verification_steps"].strip(),
                "source_ids": r["source_ids"].strip(),
                "source_urls": r["source_urls"].strip(),
                "source_basis": r["source_basis"].strip(),
                "validation_status": r["validation_status"].strip(),
                "logic_expression": r["logic_expression"].strip(),
                "paired_rule_id": r["paired_rule_id"].strip(),
                "uses_f_premise": sorted(s for s in cond if s.startswith("F")),
            }
            self.rules.append(rule)
            self.rules_by_id[rid] = rule
            for s in cond:
                self.by_symbol[s].append(rid)
            self.by_conclusion[rule["conclude"]].append(rid)

        self.meta = {
            "version": rows[0]["version"].strip(),
            "symbols": len(self.symbols),
            "symptom_count": sum(1 for k in self.symbol_kind.values() if k == "E"),
            "conclusion_count": sum(1 for k in self.symbol_kind.values() if k == "F"),
            "forward_rules": len(self.rules),
            "backward_rules": len(self.backward),
            "categories": sorted({r["category"] for r in self.rules}),
            "sources": sorted({s for r in self.rules for s in r["source_ids"].split(";") if s}),
            "validation_status": rows[0]["validation_status"].strip(),
        }

    # ------------------------------------------------------------------
    def label(self, code: str) -> str:
        return self.symbols.get(code, code)

    def condition_symbols(self, rule) -> list:
        """规则前提里的符号（排除上下文 E1），按表达式顺序。"""
        return [s for s in rule["cond"] if s not in CONTEXT_SYMBOLS]

    def observations(self) -> list:
        """所有「可被用户观测/勾选」的符号：E 类，且出现在某个规则前提里。"""
        seen = set()
        for r in self.rules:
            for s in r["cond"]:
                if s.startswith("E") and s not in CONTEXT_SYMBOLS:
                    seen.add(s)
        return sorted(seen, key=lambda x: int(x[1:]))

    def describable_conclusions(self) -> list:
        """所有可能被推出的结论 F。"""
        return sorted(self.by_conclusion, key=lambda x: int(x[1:]))


_KB = None


def load(csv_path: str = None) -> KnowledgeBase:
    global _KB
    if _KB is None or csv_path:
        _KB = KnowledgeBase(csv_path)
    return _KB


if __name__ == "__main__":
    kb = load()
    m = kb.meta
    print("=" * 70)
    print(f"规则库 v{m['version']}  载入完成")
    print("=" * 70)
    print(f"符号 {m['symbols']} 个（现象 {m['symptom_count']} / 结论 {m['conclusion_count']}）")
    print(f"正向规则 {m['forward_rules']} 条  |  反向分支 {m['backward_rules']} 条")
    print(f"类别 {len(m['categories'])} 个  |  来源 {len(m['sources'])} 个")
    print(f"可观测现象（排除上下文）: {len(kb.observations())} 个")
    print(f"可派生结论: {len(kb.describable_conclusions())} 个")
