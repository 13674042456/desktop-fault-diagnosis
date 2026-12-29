"""Offline benchmark for the personal improvement modules.

Generates ``docs/experiments-improved/`` from frozen baseline artifacts:

* replay of the 72 recorded real DeepSeek evaluations under the programmatic
  prefix guard (no new API calls);
* paired replay on the 18 live questions with retrieval / guard ablations;
* full 136-question test evaluation of the contrastive retriever;
* leave-one-question-out small-sample calibration of the recorded scores.

Run from ``backend``: ``python -m kg_search.bench_improved``.
"""
from __future__ import annotations

import json
import math
import platform
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .calibration import (CALIBRATION_FEATURES, LogisticCalibrator, brier, ece,
                          leave_one_question_out, make_row)
from .dataset import build_graph, fingerprint, oracle_paths
from .experiments import (DEFAULT_OUTPUT, IMPROVED_OUTPUT, load_models, run_variant, write_json)
from .guard import verify_prefix
from .heuristic import MANUAL_WEIGHTS
from .model import Question, initial, transition
from .replay import ReplayGuide
from .retrieval import build_retriever
from .search import search

BUDGET = 80
SEED = 42
MAX_CALLS = 4


def load_inputs():
    graph = build_graph()
    cases = json.loads((DEFAULT_OUTPUT / 'questions.json').read_text(encoding='utf-8'))
    audit = json.loads((DEFAULT_OUTPUT / 'llm_live_audit.json').read_text(encoding='utf-8'))
    live_runs = json.loads((DEFAULT_OUTPUT / 'llm_live_runs.json').read_text(encoding='utf-8'))
    baseline_summary = json.loads((DEFAULT_OUTPUT / 'summary.json').read_text(encoding='utf-8'))
    return graph, cases, audit, live_runs, baseline_summary


def reconstruct_state(graph, question, path):
    state = initial(question)
    for edge_id in path:
        state = transition(state, graph.edges[edge_id])
    return state


def gold_prefixes(graph, question):
    prefixes = set()
    for _, path in oracle_paths(graph, question):
        for length in range(len(path) + 1):
            prefixes.add(tuple(path[:length]))
    return prefixes


def score_summary(values):
    return {'mean': round(statistics.mean(values), 4), 'min': round(min(values), 4),
            'max': round(max(values), 4)} if values else None


def paired_delta(conditions, key, baseline_key, field):
    lookup = {row['key']: row for row in conditions}
    if key not in lookup or baseline_key not in lookup:
        return None
    return round(lookup[key][field] - lookup[baseline_key][field], 4)


def run_replay_audit(graph, cases_by_id, audit):
    records = []
    reasons = Counter()
    compatible_scores, incompatible_scores = [], []
    compatible_labels, incompatible_labels = [], []
    positives = 0
    for record in audit:
        if record.get('status') != 'accepted' or not record.get('evaluation'):
            continue
        question = Question.from_dict(cases_by_id[record['question_id']]['question'])
        state = reconstruct_state(graph, question, record['path'])
        check = verify_prefix(graph, question, state)
        evaluation = record['evaluation']
        legal_prefix = tuple(record['path']) in gold_prefixes(graph, question)
        positives += int(legal_prefix)
        if not legal_prefix:
            reasons.update(check.reasons)
        model_legal = evaluation.get('legal')
        override = bool(model_legal and not check.legal)
        (compatible_scores if check.legal else incompatible_scores).append(evaluation['score'])
        (compatible_labels if legal_prefix else incompatible_labels).append(evaluation['score'])
        records.append({
            'question_id': record['question_id'],
            'path': record['path'],
            'model_legal': model_legal,
            'model_score': evaluation['score'],
            'program_legal': check.legal,
            'program_reasons': list(check.reasons),
            'program_error_count': check.error_count,
            'is_gold_proof_prefix': legal_prefix,
            'guard_override': override,
            'effective_legal_after_guard': False if override else model_legal,
            'effective_score_after_guard': round(1.0 / (1.0 + _heuristic(graph, question, state)), 6)
            if override else evaluation['score'],
        })
    overridden = sum(1 for r in records if r['guard_override'])
    illegal_after = sum(1 for r in records if r['program_legal'] is False
                        and r['effective_legal_after_guard'] is True)
    summary = {
        'evaluated_prefixes': len(records),
        'accepted': len(records),
        'query_compatible': sum(1 for r in records if r['program_legal']),
        'query_incompatible': sum(1 for r in records if not r['program_legal']),
        'model_legal_true': sum(1 for r in records if r['model_legal'] is True),
        'model_legal_true_on_incompatible_prefix': overridden,
        'guard_overrides': overridden,
        'illegal_accepted_after_guard': illegal_after,
        'gold_proof_prefixes': positives,
        'compatible_score_mean': round(statistics.mean(compatible_scores), 4) if compatible_scores else None,
        'incompatible_score_mean': round(statistics.mean(incompatible_scores), 4) if incompatible_scores else None,
        'gold_prefix_score_mean': round(statistics.mean(compatible_labels), 4) if compatible_labels else None,
        'non_gold_prefix_score_mean': round(statistics.mean(incompatible_labels), 4) if incompatible_labels else None,
        'incompatible_reasons': dict(reasons),
        'notice': ('Replays the 72 accepted evaluations recorded from deepseek-flash in '
                   'docs/experiments-search/llm_live_audit.json; no new API calls were made. '
                   'program_legal checks the query contract (relations, categories, reviewed-only, '
                   'cycle, hop limit); is_gold_proof_prefix additionally asks whether the prefix '
                   'extends to an enumerated oracle proof path.'),
    }
    return summary, records


def _heuristic(graph, question, state):
    from .heuristic import heuristic
    return heuristic(graph, question, state)


CONDITION_LABELS = {
    'B0_A*_manual': ('B0', 'A*_manual（无模型）', '手工权重 A*，不使用模型评分或检索。'),
    'B1_A*_manual_LLM': ('B1', 'A*_manual + DeepSeek 评分（回放）', '回放 72 条真实 DeepSeek 评分，无程序校验。'),
    'M1_A*_manual_LLM_guard': ('M1', 'A*_manual + 约束校验', '同一批评分，加入程序化前缀合法性校验与覆盖。'),
    'M2_A*_manual_RAG': ('M2', 'A*_manual + 对比检索（无模型）', '仅用训练前缀 kNN 检索价值评估替代 LLM 评分。'),
    'M3_A*_manual_RAG_guard': ('M3', 'A*_manual + 检索 + 约束校验', '检索评估 + 回放 DeepSeek 评分 + 程序校验。'),
    'B2_Hybrid': ('B2', 'Hybrid（GA+规则+ML）', '小组基线最强离线配置。'),
    'M4_Hybrid_RAG_guard': ('M4', 'GA+规则+检索+约束校验', 'GA 权重、专家剪枝、检索评估与约束校验组合。'),
}


def run_paired(graph, cases_by_id, audit, live_runs, retriever, model, ga):
    selected = []
    seen = set()
    for record in live_runs:
        question_id = record['question']['id']
        if question_id not in seen:
            seen.add(question_id)
            selected.append(cases_by_id[question_id])
    selected.sort(key=lambda case: (len(case['question']['relations']), case['question']['id']))

    def evaluate_condition(key, case):
        question = Question.from_dict(case['question'])
        guide = None
        if key == 'B0_A*_manual':
            result = search(graph, question, budget=BUDGET, seed=SEED, trace_limit=0)
        elif key in ('B1_A*_manual_LLM', 'M1_A*_manual_LLM_guard'):
            guide = ReplayGuide(audit, max_calls=MAX_CALLS, guard=key == 'M1_A*_manual_LLM_guard')
            result = search(graph, question, budget=BUDGET, seed=SEED, guide=guide, trace_limit=0)
        elif key == 'M2_A*_manual_RAG':
            result = search(graph, question, budget=BUDGET, seed=SEED, evaluator=retriever, trace_limit=0)
        elif key == 'M3_A*_manual_RAG_guard':
            guide = ReplayGuide(audit, max_calls=MAX_CALLS, guard=True)
            result = search(graph, question, budget=BUDGET, seed=SEED, evaluator=retriever,
                            guide=guide, trace_limit=0)
        elif key == 'B2_Hybrid':
            result = run_variant(graph, question, 'Hybrid', model=model, ga=ga, budget=BUDGET, seed=SEED, trace_limit=0)
        elif key == 'M4_Hybrid_RAG_guard':
            guide = ReplayGuide(audit, max_calls=MAX_CALLS, guard=True)
            result = search(graph, question, budget=BUDGET, seed=SEED, weights=ga['weights'],
                            expert=True, evaluator=retriever, guide=guide, trace_limit=0)
        else:
            raise ValueError(key)
        return result, guide

    keys = list(CONDITION_LABELS)
    per_question = {key: [] for key in keys}
    for case in selected:
        for key in keys:
            result, guide = evaluate_condition(key, case)
            per_question[key].append({
                'question_id': case['question']['id'], 'hops': len(case['question']['relations']),
                'correct': result.answer in case['answers'], 'answer': result.answer,
                'expanded': result.expanded, 'generated': result.generated,
                'redundancy_ratio': round(result.redundancy_ratio, 6),
                'elapsed_ms': round(result.elapsed_ms, 4), 'steps': result.steps,
                'llm_calls': guide.stats['calls'] if guide else 0,
                'llm_successes': guide.stats['successes'] if guide else 0,
                'guard_overrides': guide.stats['guard_overrides'] if guide else 0,
            })

    conditions = []
    for key, (code, label, description) in CONDITION_LABELS.items():
        rows = per_question[key]
        conditions.append({
            'key': key, 'code': code, 'label': label, 'description': description,
            'questions': len(rows),
            'accuracy': sum(row['correct'] for row in rows) / len(rows),
            'mean_expanded': round(statistics.mean(row['expanded'] for row in rows), 4),
            'mean_generated': round(statistics.mean(row['generated'] for row in rows), 4),
            'mean_redundancy_ratio': round(statistics.mean(row['redundancy_ratio'] for row in rows), 4),
            'mean_elapsed_ms': round(statistics.mean(row['elapsed_ms'] for row in rows), 4),
            'total_llm_calls': sum(row['llm_calls'] for row in rows),
            'total_guard_overrides': sum(row['guard_overrides'] for row in rows),
        })

    recorded = {(record['question']['id'], record['variant']): record for record in live_runs}
    mismatches = []
    for key, recorded_variant in (('B0_A*_manual', 'A*_manual'), ('B1_A*_manual_LLM', 'A*_manual_LLM')):
        for row in per_question[key]:
            reference = recorded.get((row['question_id'], recorded_variant))
            if reference is None:
                continue
            if (row['expanded'] != reference['result']['expanded']
                    or row['answer'] != reference['result']['answer']):
                mismatches.append({'condition': key, 'question_id': row['question_id'],
                                   'replay': {'expanded': row['expanded'], 'answer': row['answer']},
                                   'recorded': {'expanded': reference['result']['expanded'],
                                                'answer': reference['result']['answer']}})
    lookup = {row['key']: row for row in conditions}
    return {
        'questions': len(selected),
        'budget': BUDGET, 'seed': SEED, 'max_calls_per_question': MAX_CALLS,
        'question_ids': [case['question']['id'] for case in selected],
        'hop_distribution': dict(Counter(len(case['question']['relations']) for case in selected)),
        'validation': {
            'compared_runs': sum(len(per_question[k]) for k in ('B0_A*_manual', 'B1_A*_manual_LLM')),
            'mismatches': len(mismatches), 'details': mismatches,
            'meaning': 'Replay reproduces the recorded 18-question baseline runs (expanded/answer) before evaluating ablations.',
        },
        'conditions': conditions,
        'deltas': {
            'guard_vs_llm_expanded': paired_delta(conditions, 'M1_A*_manual_LLM_guard', 'B1_A*_manual_LLM', 'mean_expanded'),
            'guard_vs_llm_ratio': round(1 - lookup['M1_A*_manual_LLM_guard']['mean_expanded']
                                        / lookup['B1_A*_manual_LLM']['mean_expanded'], 4),
            'rag_vs_manual_expanded': paired_delta(conditions, 'M2_A*_manual_RAG', 'B0_A*_manual', 'mean_expanded'),
        },
        'per_question': per_question,
        'notice': ('B1/M1/M3/M4 replay stored real DeepSeek evaluations offline; they are not new live API calls. '
                   'All other conditions are deterministic offline runs.'),
    }


FULL_CONDITIONS = [
    ('A*_zero', 'A*_zero', '零权重 A*，无信息基线'),
    ('A*_manual', 'A*_manual', '手工权重 A*，小组基线'),
    ('A*_GA', 'A*_GA', '遗传算法训练权重 A*'),
    ('A*_GA_rules', 'A*_GA_rules', 'GA 权重 + 专家规则剪枝'),
    ('A*_GA_ML', 'A*_GA_ML', 'GA 权重 + 机器学习价值模型'),
    ('Hybrid', 'Hybrid', 'GA + 专家规则 + 机器学习价值模型'),
    ('A*_manual_RAG', 'A*_manual_RAG', '手工权重 + 对比检索评估（个人改进）'),
    ('A*_GA_RAG', 'A*_GA + RAG', 'GA 权重 + 对比检索评估（个人改进）'),
    ('A*_GA_rules_RAG', 'A*_GA_rules + RAG', 'GA 权重 + 专家规则 + 对比检索评估（个人改进）'),
]


def run_full_test(graph, cases, retriever, model, ga, baseline_summary):
    test_cases = [case for case in cases if case['split'] == 'test']
    rows_all = []
    by_key = {key: [] for key, _, _ in FULL_CONDITIONS}
    for case in test_cases:
        question = Question.from_dict(case['question'])
        for key, _, _ in FULL_CONDITIONS:
            if key == 'A*_GA_RAG':
                result = search(graph, question, budget=BUDGET, seed=SEED, weights=ga['weights'],
                                evaluator=retriever, trace_limit=0)
            elif key == 'A*_GA_rules_RAG':
                result = search(graph, question, budget=BUDGET, seed=SEED, weights=ga['weights'],
                                expert=True, evaluator=retriever, trace_limit=0)
            else:
                result = run_variant(graph, question, key, model=model, ga=ga, budget=BUDGET,
                                     seed=SEED, trace_limit=0)
            row = {'question_id': question.id, 'hops': question.hops,
                   'correct': result.answer in case['answers'], 'expanded': result.expanded,
                   'generated': result.generated, 'steps': result.steps,
                   'redundancy_ratio': round(result.redundancy_ratio, 6),
                   'elapsed_ms': round(result.elapsed_ms, 4)}
            by_key[key].append(row)
            rows_all.append({**row, 'variant': key})

    def aggregate(rows):
        successful = [row for row in rows if row['correct']]
        return {
            'runs': len(rows),
            'accuracy': sum(row['correct'] for row in rows) / len(rows),
            'mean_expanded': round(statistics.mean(row['expanded'] for row in rows), 4),
            'mean_generated': round(statistics.mean(row['generated'] for row in rows), 4),
            'mean_steps_success': round(statistics.mean(row['steps'] for row in successful), 4) if successful else None,
            'mean_redundancy_ratio': round(statistics.mean(row['redundancy_ratio'] for row in rows), 4),
            'mean_elapsed_ms': round(statistics.mean(row['elapsed_ms'] for row in rows), 4),
        }

    conditions = []
    for key, label, description in FULL_CONDITIONS:
        conditions.append({'variant': key, 'label': label, 'description': description,
                           **aggregate(by_key[key]), 'source': 'measured in this run'})
    # Frozen baseline numbers for BFS / MCTS (MCTS is not re-run here) so the
    # paper table covers the complete baseline family on the same 136 questions.
    frozen = []
    for row in baseline_summary.get('results', []):
        if row['split'] == 'test' and row['hops'] == 'all' and row['variant'] in ('BFS', 'MCTS'):
            frozen.append({'variant': row['variant'], 'label': row['variant'],
                           'description': '小组基线冻结结果（summary.json）',
                           'runs': row['runs'], 'accuracy': row['accuracy'],
                           'mean_expanded': round(row['mean_expanded'], 4),
                           'mean_generated': round(row['mean_work'], 4) if False else None,
                           'mean_steps_success': row.get('mean_steps_success'),
                           'mean_redundancy_ratio': round(row['mean_redundancy_ratio'], 4),
                           'mean_elapsed_ms': round(row['mean_elapsed_ms'], 4),
                           'source': 'docs/experiments-search/summary.json (frozen)'})
    for row in frozen:
        row.pop('mean_generated', None)
    by_hops = []
    for key, label, _ in FULL_CONDITIONS:
        for hops in (2, 3, 4):
            rows = [row for row in by_key[key] if row['hops'] == hops]
            if rows:
                by_hops.append({'variant': key, 'hops': hops, **aggregate(rows)})
    return {
        'questions': len(test_cases), 'budget': BUDGET, 'seed': SEED,
        'conditions': conditions,
        'frozen_baseline': frozen,
        'by_hops': by_hops,
        'notice': ('All 136 test questions come from the frozen held-out test split; '
                   'the retrieval index only contains train-split prefixes. MCTS/BFS rows are '
                   'copied from the frozen baseline summary because their search is unchanged.'),
    }


def run_calibration(graph, cases_by_id, audit):
    rows, labels, question_ids, details = [], [], [], []
    for record in audit:
        if record.get('status') != 'accepted' or not record.get('evaluation'):
            continue
        case = cases_by_id[record['question_id']]
        question = Question.from_dict(case['question'])
        state = reconstruct_state(graph, question, record['path'])
        check = verify_prefix(graph, question, state)
        label = int(tuple(record['path']) in gold_prefixes(graph, question))
        row = make_row(record['evaluation']['score'], check.legal, check.error_count)
        rows.append(row)
        labels.append(label)
        question_ids.append(record['question_id'])
        details.append({'question_id': record['question_id'], 'path': record['path'], 'label': label,
                        'llm_score': row[0], 'program_legal': bool(check.legal),
                        'program_error_count': check.error_count,
                        'program_reasons': list(check.reasons)})
    feature_sets = {
        'platt_score_only': [0],
        'platt_score_legality': [0, 1],
        'platt_score_legality_error': [0, 1, 2],
    }
    metrics = leave_one_question_out(rows, labels, question_ids, feature_sets=feature_sets)

    # Out-of-fold predictions for the deployed configuration (score + legality).
    production_columns = [0, 1]
    production_names = [CALIBRATION_FEATURES[i] for i in production_columns]
    predictions = [None] * len(rows)
    for group in sorted(set(question_ids)):
        train_index = [i for i, qid in enumerate(question_ids) if qid != group]
        test_index = [i for i, qid in enumerate(question_ids) if qid == group]
        folded = LogisticCalibrator.fit([[rows[i][j] for j in production_columns] for i in train_index],
                                        [labels[i] for i in train_index], feature_names=production_names)
        for i in test_index:
            predictions[i] = folded.predict([rows[i][j] for j in production_columns])
    metrics['deployed_configuration'] = 'platt_score_legality'
    metrics['deployed_features'] = production_names
    metrics['out_of_fold'] = [
        {**detail, 'raw_score': round(detail['llm_score'], 4), 'calibrated_score': round(pred, 4),
         'raw_error': round(detail['llm_score'] - detail['label'], 4),
         'calibrated_error': round(pred - detail['label'], 4)}
        for detail, pred in zip(details, predictions)
    ]
    metrics['reliability'] = []
    for index in range(5):
        low, high = index / 5, (index + 1) / 5
        bucket = [(details[i], predictions[i]) for i in range(len(rows))
                  if (low <= predictions[i] < high) or (index == 4 and predictions[i] == 1.0)]
        if bucket:
            metrics['reliability'].append({
                'bin': f'{low:.1f}-{high:.1f}', 'count': len(bucket),
                'mean_raw': round(statistics.mean(item[0]['llm_score'] for item in bucket), 4),
                'mean_calibrated': round(statistics.mean(item[1] for item in bucket), 4),
                'empirical_positive_rate': round(statistics.mean(item[0]['label'] for item in bucket), 4),
            })
    metrics['label_definition'] = ('Positive = prefix of an oracle proof path enumerated by '
                                   'dataset.oracle_paths; negative otherwise. This is stricter than '
                                   'local relation/category legality.')
    metrics['notice'] = ('72 accepted evaluations from 18 questions, recorded from deepseek-flash. '
                         'Scores are replayed offline; leave-one-question-out prevents the same '
                         'question from appearing in calibration train and test folds.')

    deployed = LogisticCalibrator.fit([[row[j] for j in production_columns] for row in rows],
                                      labels, feature_names=production_names)
    deployed.metadata.update({
        'source_audit_sha256': fingerprint([(r['question_id'], r['path'], r['evaluation']) for r in audit
                                            if r.get('status') == 'accepted']),
        'questions': len(set(question_ids)),
        'protocol': 'fit on all 72 accepted recorded evaluations; validated leave-one-question-out',
        'label_definition': metrics['label_definition'],
        'brier_out_of_fold': metrics['models']['platt_score_legality']['brier'],
        'ece_out_of_fold': metrics['models']['platt_score_legality']['ece'],
    })
    return metrics, deployed


def run_calibration_ranking_ablation(graph, cases_by_id, audit, live_runs):
    """Use out-of-fold (leave-one-question-out) calibrated scores inside A* ranking.

    Each question is scored by a calibrator fitted on the other 17 questions,
    so no evaluation from the target question leaks into its search ranking.
    Only guard-mode replay is tested because the calibrated features themselves
    include the program legality flag.
    """
    from .replay_demo import select_live_cases
    rows, labels, question_ids = [], [], []
    for record in audit:
        if record.get('status') != 'accepted' or not record.get('evaluation'):
            continue
        question = Question.from_dict(cases_by_id[record['question_id']]['question'])
        state = reconstruct_state(graph, question, record['path'])
        check = verify_prefix(graph, question, state)
        rows.append(make_row(record['evaluation']['score'], check.legal, check.error_count))
        labels.append(int(tuple(record['path']) in gold_prefixes(graph, question)))
        question_ids.append(record['question_id'])
    columns = [0, 1]
    names = [CALIBRATION_FEATURES[i] for i in columns]
    folds = {}
    for group in sorted(set(question_ids)):
        train_ids = [i for i, qid in enumerate(question_ids) if qid != group]
        folds[group] = LogisticCalibrator.fit(
            [[rows[i][j] for j in columns] for i in train_ids],
            [labels[i] for i in train_ids], feature_names=names)
    selected = select_live_cases(live_runs, cases_by_id)
    raw_expanded, calibrated_expanded, changed = [], [], 0
    raw_overrides = calibrated_overrides = 0
    for case in selected:
        question = Question.from_dict(case['question'])
        raw_guide = ReplayGuide(audit, max_calls=MAX_CALLS, guard=True)
        raw_result = search(graph, question, budget=BUDGET, seed=SEED, guide=raw_guide, trace_limit=0)
        calibrated_guide = ReplayGuide(audit, max_calls=MAX_CALLS, guard=True,
                                       calibrator=folds[question.id], use_calibrated=True)
        calibrated_result = search(graph, question, budget=BUDGET, seed=SEED,
                                   guide=calibrated_guide, trace_limit=0)
        raw_expanded.append(raw_result.expanded)
        calibrated_expanded.append(calibrated_result.expanded)
        changed += int(raw_result.expanded != calibrated_result.expanded)
        raw_overrides += raw_guide.stats['guard_overrides']
        calibrated_overrides += calibrated_guide.stats['guard_overrides']
    return {
        'protocol': ('leave-one-question-out calibrator fitted on the other 17 questions; '
                     'replaces the effective score used by A* priority with calibrated_score'),
        'questions': len(selected),
        'raw_guard_mean_expanded': round(statistics.mean(raw_expanded), 4),
        'calibrated_ranking_mean_expanded': round(statistics.mean(calibrated_expanded), 4),
        'changed_questions': changed,
        'raw_guard_overrides': raw_overrides,
        'calibrated_ranking_overrides': calibrated_overrides,
        'delta_expanded': round(statistics.mean(calibrated_expanded) - statistics.mean(raw_expanded), 4),
        'conclusion': ('Under the deployed guard, calibrated_score is dominated by program_legal and '
                       'does not change search expansions on the 18 replay questions; it is best '
                       'treated as an audit/confidence score rather than an extra ranking signal.'),
    }


def main():
    graph, cases, audit, live_runs, baseline_summary = load_inputs()
    cases_by_id = {case['question']['id']: case for case in cases}
    model, ga = load_models()
    retriever = build_retriever()

    replay_summary, replay_records = run_replay_audit(graph, cases_by_id, audit)
    paired = run_paired(graph, cases_by_id, audit, live_runs, retriever, model, ga)
    full_test = run_full_test(graph, cases, retriever, model, ga, baseline_summary)
    calibration, deployed = run_calibration(graph, cases_by_id, audit)
    calibration['ranking_ablation'] = run_calibration_ranking_ablation(graph, cases_by_id, audit, live_runs)

    # One compact example showing what the LLM prompt receives as contrast examples.
    example_record = next((r for r in audit if r.get('status') == 'accepted' and len(r['path']) <= 2), None)
    contrast_sample = []
    if example_record:
        question = Question.from_dict(cases_by_id[example_record['question_id']]['question'])
        state = reconstruct_state(graph, question, example_record['path'])
        contrast_sample = retriever.examples(graph, question, state)

    write_json(IMPROVED_OUTPUT / 'replay_audit.json', {'summary': replay_summary, 'records': replay_records})
    write_json(IMPROVED_OUTPUT / 'paired_replay.json', paired)
    write_json(IMPROVED_OUTPUT / 'full_test.json', full_test)
    write_json(IMPROVED_OUTPUT / 'calibration.json', calibration)
    write_json(IMPROVED_OUTPUT / 'calibrator.json', deployed.to_dict())

    lookup = {row['key']: row for row in paired['conditions']}
    full_lookup = {row['variant']: row for row in full_test['conditions']}
    cal_model = calibration['models']['platt_score_legality']
    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'title': '个人改进模块：程序化约束校验、对比式检索增强与小样本校准',
        'environment': {'python': platform.python_version(), 'platform': platform.platform(),
                        'budget': BUDGET, 'seed': SEED},
        'headline': {
            'guard_overrides': replay_summary['guard_overrides'],
            'illegal_accepted_after_guard': replay_summary['illegal_accepted_after_guard'],
            'paired_llm_expanded': lookup['B1_A*_manual_LLM']['mean_expanded'],
            'paired_guard_expanded': lookup['M1_A*_manual_LLM_guard']['mean_expanded'],
            'paired_rag_expanded': lookup['M2_A*_manual_RAG']['mean_expanded'],
            'test_manual_expanded': full_lookup['A*_manual']['mean_expanded'],
            'test_rag_expanded': full_lookup['A*_manual_RAG']['mean_expanded'],
            'calibration_raw_brier': round(calibration['raw']['brier'], 4),
            'calibration_brier': round(cal_model['brier'], 4),
            'calibration_raw_ece': round(calibration['raw']['ece'], 4),
            'calibration_ece': round(cal_model['ece'], 4),
        },
        'replay_audit': replay_summary,
        'paired_replay': {key: value for key, value in paired.items() if key != 'per_question'},
        'full_test': {key: value for key, value in full_test.items() if key != 'by_hops'},
        'full_test_by_hops': full_test['by_hops'],
        'calibration': {key: value for key, value in calibration.items() if key != 'out_of_fold'},
        'contrast_examples_sample': {
            'question_id': example_record['question_id'] if example_record else None,
            'path': example_record['path'] if example_record else None,
            'examples': contrast_sample,
        },
        'downstream_consumers': ['backend/kg_search/llm.py', 'backend/kg_search/api.py',
                                 'frontend SearchExperiments.vue / SearchImprovement.vue'],
        'protocol_notes': [
            '基线来自小组五次课堂报告仓库；本目录所有改进实验由个人模块产生。',
            '真实模型评分仅回放已记录的 deepseek-flash 响应，不伪装成新的在线调用。',
            '检索索引仅使用训练集前缀（path_samples_train.json），测试题不进入索引。',
            '所有离线实验固定 budget=80、seed=42；配对子集为 18 道真实 LLM 实验题。',
            '论文表格中的百分比与均值均由本目录 JSON 直接读取和计算。',
        ],
        'limits': [
            '样本量小：18 题真实 LLM 配对、72 条评分，结论是可行性证据而非统计显著性结论。',
            '题库和图谱模板化程度高，结果不代表真实硬件故障诊断准确率。',
            '回放使用真实记录，但无法反映不同时间、不同模型版本或提示词漂移。',
            'kNN 检索评估在测试集上使用训练前缀，属于同图转导评估，不是跨图谱泛化。',
            '约束校验只保证查询合同一致，不评估模型解释文本的真实性。',
        ],
    }
    write_json(IMPROVED_OUTPUT / 'summary.json', summary)
    print(json.dumps(summary['headline'], ensure_ascii=False, indent=2))
    print('validation mismatches:', paired['validation']['mismatches'])


if __name__ == '__main__':
    main()