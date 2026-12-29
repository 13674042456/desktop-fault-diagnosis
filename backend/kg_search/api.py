import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from .dataset import RELATION_LABELS, build_dataset, build_graph, fingerprint
from .experiments import (DEFAULT_OUTPUT, IMPROVED_LIVE_VARIANTS, IMPROVED_OUTPUT, IMPROVED_VARIANTS,
                          LIVE_VARIANTS, VARIANTS, load_models, run_variant, validate_models)
from .llm import NodeGuide, configuration, grounded_explanation
from .model import Question

router = APIRouter(prefix='/api/search-lab', tags=['多跳搜索实验'])
live_lock = threading.Lock()
Variant = Literal['BFS', 'A*_zero', 'A*_manual', 'A*_GA', 'MCTS', 'A*_GA_rules', 'A*_GA_ML', 'Hybrid',
                  'A*_manual_LLM', 'Hybrid_LLM', 'A*_manual_RAG', 'A*_manual_LLM_guard', 'A*_manual_LLM_guard_RAG']
IMPROVED_ARTIFACTS = {
    'improved-replay-audit.json': 'replay_audit.json',
    'improved-paired-replay.json': 'paired_replay.json',
    'improved-calibration.json': 'calibration.json',
    'improved-full-test.json': 'full_test.json',
}


@lru_cache(maxsize=1)
def runtime():
    graph = build_graph()
    stored_cases = read_artifact('questions.json')
    manifest = read_artifact('manifest.json')
    if stored_cases is not None and manifest is not None:
        if fingerprint({**graph.to_dict(), 'provenance': graph.provenance}) != manifest['graph_sha256']:
            raise HTTPException(503, 'STALE_GRAPH: run python -m kg_search all and restart the server')
    cases = stored_cases if stored_cases is not None else build_dataset(graph)
    return graph, {c['question']['id']: c for c in cases}


class SearchRequest(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    question_id: str = Field(min_length=1, max_length=100)
    variant: Variant = 'Hybrid'
    budget: int = Field(default=80, ge=1, le=500)
    seed: int = Field(default=42, ge=0, le=2**31 - 1)
    llm_max_calls: int = Field(default=4, ge=1, le=8)


def read_artifact(name):
    path = DEFAULT_OUTPUT / name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def read_improved(name):
    path = IMPROVED_OUTPUT / name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def improved_calibrator():
    data = read_improved('calibrator.json')
    if not data:
        return None
    from .calibration import LogisticCalibrator
    return LogisticCalibrator.from_dict(data)


@router.get('/meta')
def metadata():
    graph, cases = runtime()
    config = configuration()
    return {'entities': len(graph.entities), 'triples': len(graph.edges), 'questions': len(cases),
            'variants': list(VARIANTS) + list(IMPROVED_VARIANTS) + list(LIVE_VARIANTS),
            'relation_labels': RELATION_LABELS,
            'categories': graph.category_labels,
            'models_ready': all((DEFAULT_OUTPUT / f).exists() for f in ('ga.json', 'value_model.json')),
            'improvement_ready': (IMPROVED_OUTPUT / 'summary.json').exists(),
            'llm': {'configured': bool(config['api_key']), 'provider': 'DeepSeek', 'model': config['model'],
                    'description': 'DeepSeek V4.1 Flash；仅返回节点合法性、价值评分和逐边评分说明'},
            'dataset_notice': '规则库自动生成的教学问答；按类别划分，图谱共享。结果不是实机诊断准确率。'}


@router.get('/questions')
def questions(split: Literal['train', 'validation', 'test'] = 'test', hops: int = Query(default=0, ge=0, le=4)):
    graph, cases = runtime()
    return [{**case['question'], 'hops': len(case['question']['relations']),
             'category_label': graph.category_labels[case['question']['category']]}
            for case in cases.values() if case['split'] == split and (not hops or len(case['question']['relations']) == hops)]


def get_case(question_id):
    graph, cases = runtime()
    if question_id not in cases:
        raise HTTPException(404, 'UNKNOWN_QUESTION')
    return graph, cases[question_id]


def execute(req):
    graph, case = get_case(req.question_id)
    try:
        base_variant = LIVE_VARIANTS.get(req.variant, req.variant)
        model, ga = load_models(DEFAULT_OUTPUT) if base_variant not in ('BFS', 'A*_zero', 'A*_manual', 'A*_manual_RAG', 'MCTS') else (None, None)
        if model is not None:
            validate_models(graph, list(runtime()[1].values()), model, ga)
    except ValueError as exc:
        raise HTTPException(503, str(exc)) from None
    guide = None
    if req.variant in LIVE_VARIANTS:
        if not configuration()['api_key']:
            raise HTTPException(503, 'DEEPSEEK_NOT_CONFIGURED')
        improved_guide = req.variant in IMPROVED_LIVE_VARIANTS
        retriever = None
        if req.variant == 'A*_manual_LLM_guard_RAG':
            try:
                from .retrieval import get_retriever
                retriever = get_retriever()
            except ValueError as exc:
                raise HTTPException(503, str(exc)) from None
        guide = NodeGuide(max_calls=req.llm_max_calls, guard=improved_guide,
                          retriever=retriever, calibrator=improved_calibrator() if improved_guide else None)
    result = run_variant(graph, Question.from_dict(case['question']), req.variant,
                         model=model, ga=ga, budget=req.budget, seed=req.seed, guide=guide, trace_limit=800)
    entity_ids = {n['entity'] for n in result.trace}
    response = {'question_id': req.question_id, 'variant': req.variant, 'question': case['question'],
                'result': result.to_dict(), 'correct': result.answer in case['answers'],
                'answer_label': graph.entities[result.answer].label if result.answer else None,
                'expected_answers': [{'id': a, 'label': graph.entities[a].label} for a in case['answers']],
                'explanation': grounded_explanation(graph, result),
                'entities': {i: {'label': graph.entities[i].label, 'kind': graph.entities[i].kind} for i in entity_ids},
                'path_edges': [dict(id=i, head=graph.edges[i].head, relation=graph.edges[i].relation,
                                    tail=graph.edges[i].tail) for i in result.path],
                'node_evaluations': guide.audit if guide else [],
                'trace_truncated': result.generated + 1 > len(result.trace)}
    return response


@router.post('/run')
def run(req: SearchRequest, request: Request):
    if req.variant not in LIVE_VARIANTS:
        return execute(req)
    # Cloud billing entrypoint is local-only; ordinary graph queries remain available.
    if request.client and request.client.host not in ('127.0.0.1', '::1', 'localhost', 'testclient'):
        raise HTTPException(403, 'LIVE_LLM_LOCAL_ONLY')
    if not live_lock.acquire(blocking=False):
        raise HTTPException(429, 'LLM_SEARCH_BUSY')
    try:
        return execute(req)
    finally:
        live_lock.release()


@router.post('/compare')
def compare(req: SearchRequest):
    get_case(req.question_id)
    return {'budget': req.budget, 'seed': req.seed,
            'runs': [execute(req.model_copy(update={'variant': variant})) for variant in VARIANTS]}


@router.get('/experiments')
def experiments():
    return {'summary': read_artifact('summary.json'), 'ga': read_artifact('ga.json'),
            'classifier': read_artifact('classifier_metrics.json'), 'manifest': read_artifact('manifest.json'),
            'failures': read_artifact('failure_cases.json'), 'robustness': read_artifact('robustness.json'),
            'live_llm': read_artifact('llm_live_summary.json'),
            'live_llm_constraints': read_artifact('llm_constraint_audit.json'),
            'live_llm_failures': read_artifact('llm_failure_cases.json'),
            'improvement': read_improved('summary.json')}


@lru_cache(maxsize=1)
def replay_demo_payload():
    graph, cases = runtime()
    # 回放演示只读取仓库内冻结的真实 LLM 评分，避免受运行时数据目录覆盖影响。
    frozen = Path(__file__).resolve().parents[2] / 'docs' / 'experiments-search'
    def frozen_json(name):
        path = frozen / name
        return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
    audit = frozen_json('llm_live_audit.json')
    live_runs = frozen_json('llm_live_runs.json')
    if not audit or not live_runs:
        raise HTTPException(503, 'REPLAY_ARTIFACTS_MISSING')
    from .replay_demo import run_replay_demo
    return run_replay_demo(graph, cases, audit, live_runs)


@router.get('/replay-demo')
def replay_demo():
    return replay_demo_payload()


@router.get('/artifacts/{name}')
def artifact(name: str):
    allowed = {'graph.json', 'questions.json', 'triples.csv', 'runs.csv', 'runs.json', 'summary.json',
               'failure_cases.json', 'robustness.json', 'manifest.json', 'ga.json', 'value_model.json',
               'classifier_metrics.json', 'search_tree.html', 'search_trees.json', 'llm_live_audit.json',
               'llm_live_summary.json', 'llm_live_runs.json', 'llm_failure_cases.json', 'llm_constraint_audit.json'}
    if name in IMPROVED_ARTIFACTS:
        path = IMPROVED_OUTPUT / IMPROVED_ARTIFACTS[name]
    else:
        path = DEFAULT_OUTPUT / name
    if (name not in allowed and name not in IMPROVED_ARTIFACTS) or not path.is_file():
        raise HTTPException(404, 'ARTIFACT_NOT_FOUND')
    if name == 'search_tree.html':
        return FileResponse(path, media_type='text/html')
    return FileResponse(path, filename=name)
