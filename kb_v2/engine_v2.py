# -*- coding: utf-8 -*-
"""规则库 v2.0 推理引擎：三值正向链式推理 + 反向问询。

与 v1.1 `rule_engine.py` 的三个关键差异
--------------------------------------
1. **链式（多跳）**：结论 F 可以作为后续规则的前提。例：
   E1∧E12∧E11∧E13 ⇒ F5（阶段/候选），F5 再参与别的规则。
   因此推理是「迭代到不动点」，不是一遍扫描。
2. **三值语义**：证据可以是 True / False / 未观测(None)。
   `¬E` 只在 E 确知为 False 时成立；未观测既不是 True 也不是 False。
3. **反向问询**：给定目标 F，返回「要确认它，还缺哪些 E」。
   这是 623 个现象能用的前提 —— UI 不可能让用户一次勾 623 个框。

零第三方依赖。
"""

from __future__ import annotations

from kb_importer import load, CONTEXT_SYMBOLS


# ----------------------------------------------------------------------
# 正向推理
# ----------------------------------------------------------------------
def infer(observations: dict, kb=None, max_rounds: int = 20) -> dict:
    """三值正向链式推理。

    observations: {symbol: True/False}，未给出的即「未观测」。
                  上下文符号（E1）自动视为成立。
    返回:
      fired       每条被触发规则的记录（含轮次、前提、结论、来源）
      derived     {F: True} 派生出的结论
      conclusions 按证据强度分组的结论列表
      conflicts   同一轮内互斥的结论（例如同时推出"边界：正常"与"故障候选"）
      unknown_used 因未观测而未触发、但只差一步的规则（可做追问）
    """
    kb = kb or load()

    known = {k: bool(v) for k, v in (observations or {}).items()}
    for c in CONTEXT_SYMBOLS:
        known.setdefault(c, True)

    derived = {}          # F -> True
    fired = []
    unknown_gap = []      # (rule, missing_symbols)

    state = dict(known)

    for rnd in range(1, max_rounds + 1):
        newly = False
        for rule in kb.rules:
            # 逐条核对：任一符号"已知但不符"→ 直接否决；
            # 任一符号"未知"→ 记入 miss，该规则本轮不触发（三值语义核心）。
            ok = True
            miss = []
            for sym, want in rule["cond"].items():
                if sym in state:
                    if state[sym] != want:
                        ok = False
                else:
                    miss.append(sym)
            if not ok or miss:
                # 仅差一个未知符号时，作为"追问线索"记下
                if ok and len(miss) == 1 and rule["conclude"] not in derived:
                    unknown_gap.append((rule, miss))
                continue

            # 前提全部满足 → 触发
            c = rule["conclude"]
            if c not in derived:
                derived[c] = True
                state[c] = True
                fired.append({
                    "round": rnd,
                    "rule_id": rule["id"],
                    "base_id": rule["base_id"],
                    "conclusion": c,
                    "conclusion_text": rule["conclusion_text"],
                    "rule_type": rule["rule_type"],
                    "strength": rule["strength"],
                    "priority": rule["priority"],
                    "category": rule["category"],
                    "chinese": rule["chinese"],
                    "logic_expression": rule["logic_expression"],
                    "verification_steps": rule["verification_steps"],
                    "source_ids": rule["source_ids"],
                    "source_urls": rule["source_urls"],
                    "source_basis": rule["source_basis"],
                    "uses_f_premise": rule["uses_f_premise"],
                })
                newly = True
        if not newly:
            break

    # 按证据强度分组
    groups = {"stage": [], "candidate": [], "locating": [], "exclusion": [],
              "advice": [], "boundary": [], "other": []}
    seen_concl = set()
    for f in fired:
        if f["conclusion"] in seen_concl:
            continue
        seen_concl.add(f["conclusion"])
        groups[f["strength"]].append({
            "fault_code": f["conclusion"],
            "fault": f["conclusion_text"],
            "rule_id": f["rule_id"],
            "rule_type": f["rule_type"],
            "priority": f["priority"],
            "category": f["category"],
            "verification_steps": f["verification_steps"],
            "source_ids": f["source_ids"],
            "source_urls": f["source_urls"],
            "path": f["logic_expression"],
        })

    # 冲突：同一案例里同时出现"故障候选"与明确的"边界：正常/无异常"
    conflicts = _detect_conflicts(groups)

    return {
        "status": "ok",
        "observations_used": {k: v for k, v in known.items() if k not in CONTEXT_SYMBOLS},
        "rounds": len({f["round"] for f in fired}) or 0,
        "fired_count": len(fired),
        "derived_count": len(derived),
        "conclusions": groups,
        "conflicts": conflicts,
        "reason_path": fired,
        "note": "三值正向链式推理；¬E 需 E 确知为 False，未观测不满足。"
                "结论分「阶段/候选/定位/排除/处置/边界」六级证据强度。",
    }


_OPPOSITE_HINTS = (
    ("边界：正常", ("F8",)),
)


def _detect_conflicts(groups) -> list:
    """轻量冲突检测：同时存在强故障候选与「正常/无异常」边界提示。"""
    out = []
    boundary_codes = {c["fault_code"] for c in groups.get("boundary", [])}
    cand = groups.get("candidate", [])
    # F8「边界：正常自检轮询」与任何故障候选同时出现时提示复核
    if "F8" in boundary_codes and cand:
        out.append({
            "type": "boundary_vs_candidate",
            "message": "同时命中「正常自检轮询」边界与故障候选，需按阶段与时间序复核，勿直接下故障结论。",
            "boundary": ["F8"],
            "candidates": [c["fault_code"] for c in cand[:5]],
        })
    return out


# ----------------------------------------------------------------------
# 反向问询
# ----------------------------------------------------------------------
def ask(goal: str, observations: dict, kb=None) -> dict:
    """给定目标 F，回答「要确认/排除它，还缺哪些证据」。

    只用 backward 行 + 正向规则前提，不生成新的因果（文档 §3：不能写成 Fj ⇒ E…）。
    """
    kb = kb or load()
    known = {k: bool(v) for k, v in (observations or {}).items()}
    for c in CONTEXT_SYMBOLS:
        known.setdefault(c, True)

    branches = []
    for rid in kb.by_conclusion.get(goal, []):
        rule = kb.rules_by_id[rid]
        need, have, blocked = [], [], []
        for sym, want in rule["cond"].items():
            lbl = kb.label(sym)
            if sym in known:
                (have if known[sym] == want else blocked).append(
                    {"symbol": sym, "label": lbl, "want": want, "got": known[sym]})
            else:
                need.append({"symbol": sym, "label": lbl, "want": want})
        branches.append({
            "rule_id": rid,
            "chinese": rule["chinese"],
            "verification_steps": rule["verification_steps"],
            "satisfied": not blocked and not need,
            "available": have,
            "unknown": need,
            "blocked": blocked,
        })

    # 去重：多个分支里共同缺的符号，优先问（能一次区分多支）
    freq = {}
    for b in branches:
        for u in b["unknown"]:
            freq[u["symbol"]] = freq.get(u["symbol"], 0) + 1
    priority_questions = sorted(freq.items(), key=lambda kv: -kv[1])
    questions = [{"symbol": s, "label": kb.label(s), "bears_on": n}
                 for s, n in priority_questions]

    return {
        "goal": goal,
        "goal_text": kb.label(goal),
        "branches": branches,
        "already_satisfied": any(b["satisfied"] for b in branches),
        "questions": questions,
        "note": "反向只列「待验证前提」，不反推生成证据；未知项需补采。",
    }


# ----------------------------------------------------------------------
if __name__ == "__main__":
    import json
    kb = load()

    demo = {"E1": True, "E12": True, "E11": True, "E13": True}
    print("=" * 70)
    print(f"输入证据：风扇转动(E12) + 显示器无画面(E11) + POST状态未知(E13)")
    print("=" * 70)
    res = infer(demo, kb)
    print(f"触发 {res['fired_count']} 条规则，派生 {res['derived_count']} 个结论，{res['rounds']} 轮")
    for strength, items in res["conclusions"].items():
        if items:
            print(f"\n【{strength}】")
            for it in items:
                print(f"  {it['fault_code']:5s} {it['fault']}")
                print(f"        规则 {it['rule_id']}  |  {it['path']}")

    print("\n" + "=" * 70)
    print("反向问询：如何确认 F5（候选：自检或显示链路异常）")
    print("=" * 70)
    a = ask("F5", {"E1": True, "E11": True, "E12": True}, kb)
    for b in a["branches"]:
        print(f"  分支 {b['rule_id']}: 已满足={b['satisfied']}")
        for u in b["unknown"]:
            print(f"     缺 → {u['symbol']} {u['label']}")
