"""Offline replay of recorded DeepSeek node evaluations.

Used only for reproducible analysis and the improved-experiment benchmark:
it replays the 72 accepted real evaluations stored in
``docs/experiments-search/llm_live_audit.json`` through the exact same
``NodeGuide`` protocol (cache, call cap, JSON validation, fallback) without
issuing any new API request. A replay result is never labelled as a new live
model response.
"""
from __future__ import annotations

from collections import Counter

from .calibration import calibration_vector
from .guard import verify_evaluation
from .heuristic import heuristic


class ReplayGuide:
    def __init__(self, records, *, max_calls=4, guard=False, model='deepseek-flash',
                 calibrator=None, use_calibrated=False):
        self.model = model
        self.provider = 'deepseek'
        self.live = False
        self.replay = True
        self.guard = bool(guard)
        self.calibrator = calibrator
        self.use_calibrated = bool(use_calibrated)
        self.max_calls = int(max_calls)
        self._records = {(r['question_id'], tuple(r['path'])): r for r in records
                         if r.get('status') == 'accepted' and r.get('evaluation')}
        self.stats = Counter(calls=0, successes=0, errors=0, cache_hits=0, fallbacks=0,
                             input_tokens=0, output_tokens=0,
                             guard_overrides=0, program_incompatible=0)
        self.cache, self.audit = {}, []

    def evaluate(self, graph, question, state):
        key = fingerprint_key(question.id, state.path)
        if key in self.cache:
            self.stats['cache_hits'] += 1
            return self.cache[key]
        fallback = {'legal': True, 'score': 1.0 / (1.0 + heuristic(graph, question, state)),
                    'explanations': [], 'live': False, 'fallback': True}
        if self.stats['calls'] >= self.max_calls:
            self.stats['fallbacks'] += 1
            return fallback
        self.stats['calls'] += 1
        record = self._records.get(key)
        record_info = {'question_id': question.id, 'request_sha256': None, 'path': list(state.path),
                       'requested_model': self.model, 'live': False, 'replay': True}
        if record is None:
            self.stats['errors'] += 1
            self.stats['fallbacks'] += 1
            record_info.update(status='fallback', error_type='MissingReplayRecord')
            self.audit.append(record_info)
            return fallback
        self.stats['successes'] += 1
        result, info = verify_evaluation(record['evaluation'], graph, question, state,
                                         enforce=self.guard)
        result = dict(result)
        result['live'] = False
        result['replay'] = True
        result['fallback'] = False
        if self.guard:
            result['model_legal'] = info['model_legal']
            result['guard_override'] = info['guard_override']
        if self.calibrator is not None:
            row = calibration_vector(self.calibrator.feature_names, info['model_score'],
                                     info['program_legal'], info['program_error_count'])
            calibrated = round(self.calibrator.predict(row), 6)
            result['calibrated_score'] = calibrated
            if self.use_calibrated:
                result['raw_effective_score'] = result['score']
                result['score'] = calibrated
        if self.guard and not info['program_legal']:
            self.stats['program_incompatible'] += 1
            if info['guard_override']:
                self.stats['guard_overrides'] += 1
        record_info.update(status='accepted', returned_model=self.model,
                           evaluation=result, **info)
        self.audit.append(record_info)
        self.cache[key] = result
        return result


def fingerprint_key(question_id, path):
    return question_id, tuple(path)