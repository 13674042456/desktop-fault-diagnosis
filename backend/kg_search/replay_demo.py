"""No-key replay demo for the personal improvement panel.

Re-runs the recorded 18-question DeepSeek paired replay (B1 baseline vs M1
guard) through the real search/ReplayGuide code path, without any API call,
and reports whether the recomputed numbers match the frozen JSON artifact.
"""
from __future__ import annotations

import statistics
import time

from .experiments import IMPROVED_OUTPUT
from .model import Question
from .replay import ReplayGuide
from .search import search


def select_live_cases(live_runs, cases_by_id):
    selected, seen = [], set()
    for record in live_runs:
        question_id = record['question']['id']
        if question_id not in seen:
            seen.add(question_id)
            selected.append(cases_by_id[question_id])
    selected.sort(key=lambda case: (len(case['question']['relations']), case['question']['id']))
    return selected


def _expected_conditions():
    import json
    path = IMPROVED_OUTPUT / 'paired_replay.json'
    if not path.exists():
        return None
    return {row['key']: row for row in json.loads(path.read_text(encoding='utf-8')).get('conditions', [])}


def _run_condition(graph, case, audit, *, guard, budget, seed, max_calls):
    question = Question.from_dict(case['question'])
    guide = ReplayGuide(audit, max_calls=max_calls, guard=guard)
    result = search(graph, question, budget=budget, seed=seed, guide=guide, trace_limit=0)
    overrides = guide.audit and [record for record in guide.audit if record.get('guard_override')] or []
    return {
        'question_id': question.id,
        'hops': question.hops,
        'correct': result.answer in case['answers'],
        'expanded': result.expanded,
        'generated': result.generated,
        'llm_calls': guide.stats['calls'],
        'guard_overrides': guide.stats['guard_overrides'],
    }, overrides


def _summarize(rows):
    return {
        'questions': len(rows),
        'accuracy': round(sum(row['correct'] for row in rows) / max(1, len(rows)), 4),
        'mean_expanded': round(statistics.mean(row['expanded'] for row in rows), 4),
        'total_llm_calls': sum(row['llm_calls'] for row in rows),
        'total_guard_overrides': sum(row['guard_overrides'] for row in rows),
    }


def run_replay_demo(graph, cases_by_id, audit, live_runs, *, budget=80, seed=42, max_calls=4):
    started = time.perf_counter()
    selected = select_live_cases(live_runs, cases_by_id)
    baseline_rows, guard_rows, per_question, sample_override = [], [], [], None
    for case in selected:
        base, _ = _run_condition(graph, case, audit, guard=False,
                                 budget=budget, seed=seed, max_calls=max_calls)
        guarded, overrides = _run_condition(graph, case, audit, guard=True,
                                            budget=budget, seed=seed, max_calls=max_calls)
        baseline_rows.append(base)
        guard_rows.append(guarded)
        per_question.append({
            'question_id': guarded['question_id'], 'hops': guarded['hops'],
            'baseline_expanded': base['expanded'], 'guard_expanded': guarded['expanded'],
            'guard_overrides': guarded['guard_overrides'], 'correct': guarded['correct'],
        })
        if sample_override is None and overrides:
            record = sorted(overrides, key=lambda item: (len(item.get('path', [])), item.get('path', [])))[0]
            sample_override = {
                'question_id': record['question_id'],
                'path': record.get('path'),
                'model_legal': record.get('model_legal'),
                'model_score': record.get('model_score'),
                'program_legal': record.get('program_legal'),
                'program_reasons': record.get('program_reasons'),
                'guard_override': record.get('guard_override'),
                'effective_score': round(record['evaluation']['score'], 4) if record.get('evaluation') else None,
            }
    baseline = _summarize(baseline_rows)
    guard = _summarize(guard_rows)
    expected = _expected_conditions()
    matches = None
    if expected:
        b1, m1 = expected.get('B1_A*_manual_LLM'), expected.get('M1_A*_manual_LLM_guard')
        matches = bool(
            b1 and m1
            and abs(b1['mean_expanded'] - baseline['mean_expanded']) < 1e-4
            and abs(m1['mean_expanded'] - guard['mean_expanded']) < 1e-4
            and b1['total_llm_calls'] == baseline['total_llm_calls']
            and m1['total_llm_calls'] == guard['total_llm_calls']
            and m1['total_guard_overrides'] == guard['total_guard_overrides']
        )
    return {
        'mode': 'offline_replay',
        'notice': ('回放 docs/experiments-search/llm_live_audit.json 中 72 条已记录的真实 DeepSeek '
                   '评分；不调用任何 API，不代表新的在线模型请求。'),
        'questions': len(selected),
        'budget': budget, 'seed': seed, 'max_calls': max_calls,
        'baseline': baseline,
        'guard': guard,
        'guard_overrides': guard['total_guard_overrides'],
        'artifact_matches': matches,
        'elapsed_ms': round((time.perf_counter() - started) * 1000, 1),
        'sample_override': sample_override,
        'per_question': per_question,
    }