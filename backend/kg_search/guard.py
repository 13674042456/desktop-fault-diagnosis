"""Programmatic prefix-legality verification for LLM node evaluations.

The baseline DeepSeek experiment (docs/experiments-search/llm_live_audit.json)
showed that the model returned legal=true for 64 of 72 accepted evaluations,
including all 64 prefixes that violate the query contract. This module
recomputes prefix legality from the query itself (relation prefix, per-hop
category, reviewed-only source, cycle check and hop limit) and can override a
model's legal=true with a deterministic heuristic score.

It is a pure post-check: the model still only scores nodes, never supplies an
answer, and the final answer is read from the graph-verified search path.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from .heuristic import heuristic
from .model import category_at


@dataclass(frozen=True)
class PrefixCheck:
    legal: bool
    reasons: tuple
    error_count: int

    def to_dict(self):
        return asdict(self)


def verify_prefix(graph, question, state):
    """Check a state's path prefix against the query contract.

    Mirrors the constraints used by the expert module / redundancy metric so a
    prefix accepted here has the same relation, category, source, cycle and hop
    semantics as a goal path in ``model.is_goal``.
    """
    edges = [graph.edges[edge_id] for edge_id in state.path]
    reasons = set()
    if len(edges) > question.hops:
        reasons.add('hop_overflow')
    visited = {question.start}
    current = question.start
    for index, edge in enumerate(edges):
        if edge.head != current:
            reasons.add('disconnected_path')
        if index >= question.hops or edge.relation != question.relations[index]:
            reasons.add('relation_mismatch')
        if edge.category != category_at(question, index):
            reasons.add('category_mismatch')
        if question.reviewed_only and not edge.reviewed:
            reasons.add('unreviewed_source')
        if edge.tail in visited:
            reasons.add('cycle')
        visited.add(edge.tail)
        current = edge.tail
    return PrefixCheck(not reasons, tuple(sorted(reasons)), len(reasons))


def fallback_score(graph, question, state):
    """Deterministic replacement score in (0, 1] from the manual heuristic."""
    return 1.0 / (1.0 + heuristic(graph, question, state))


def verify_evaluation(evaluation, graph, question, state, *, enforce=False):
    """Attach program legality and optionally override an invalid legal=true.

    Returns ``(result, info)``. ``result`` is a new dict safe to put in a
    NodeGuide cache; ``info`` records the model's original answer before any
    override. When ``enforce`` is true and the program rejects a prefix that the
    model called legal, ``legal`` is forced to false and ``score`` becomes the
    deterministic heuristic fallback. ``fallback`` is intentionally left
    untouched: an accepted model reply still participates in ranking, with the
    same advisory legal=false penalty the search already applies.
    """
    check = verify_prefix(graph, question, state)
    result = dict(evaluation)
    info = {
        'program_legal': check.legal,
        'program_reasons': list(check.reasons),
        'program_error_count': check.error_count,
        'model_legal': evaluation.get('legal'),
        'model_score': evaluation.get('score'),
        'guard_override': False,
    }
    if enforce and not check.legal and evaluation.get('legal') is True:
        result['legal'] = False
        result['score'] = fallback_score(graph, question, state)
        result['guard_override'] = True
        result['model_legal'] = True
        info['guard_override'] = True
    result['program_legal'] = check.legal
    result['program_reasons'] = list(check.reasons)
    return result, info