"""Contrastive retrieval over labelled training path prefixes.

The retriever plays two roles, both using the same training-only index built
from ``docs/experiments-search/path_samples_train.json``:

1. ``score`` / ``predict``: distance-weighted k-NN probability that a state's
   prefix can still be extended to a valid proof. It is accepted by the search
   engine as an ``evaluator`` (same ``predict`` interface as ``ValueModel``).
2. ``examples``: nearest positive / negative training prefixes returned as
   contrast exemplars for the LLM node judge prompt (comparison-based
   retrieval augmentation).

Only ``split == 'train'`` samples are indexed; test questions and gold answers
never enter the index or the returned examples.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from .dataset import fingerprint
from .heuristic import FEATURE_NAMES, features

DEFAULT_SAMPLE_FILE = (Path(__file__).resolve().parents[2]
                       / 'docs' / 'experiments-search' / 'path_samples_train.json')


class ContrastiveRetriever:
    def __init__(self, samples, *, k=25, eps=0.05, metadata=None):
        if not samples:
            raise ValueError('Retrieval index requires training path prefixes')
        if any(s.get('split') != 'train' for s in samples):
            raise ValueError('Retrieval index accepts training samples only')
        if any('features' not in s or 'label' not in s for s in samples):
            raise ValueError('Training samples require features and labels')
        self.samples = list(samples)
        self.k = int(k)
        self.eps = float(eps)
        self.dim = len(FEATURE_NAMES)
        size = len(self.samples)
        self.means = [sum(s['features'][j] for s in self.samples) / size for j in range(self.dim)]
        self.scales = [max(1e-6, math.sqrt(sum((s['features'][j] - self.means[j]) ** 2
                                               for s in self.samples) / size))
                       for j in range(self.dim)]
        self.by_hop = defaultdict(list)
        for index, sample in enumerate(self.samples):
            row = tuple((sample['features'][j] - self.means[j]) / self.scales[j]
                        for j in range(self.dim))
            self.by_hop[int(sample['features'][0])].append((row, int(sample['label']), index))
        self.metadata = metadata or {
            'method': 'distance-weighted k-NN over training path prefixes',
            'train_samples': size,
            'train_questions': len({s.get('question_id') for s in self.samples}),
            'positive_samples': sum(int(s['label']) for s in self.samples),
            'k': self.k,
            'eps': self.eps,
            'features': list(FEATURE_NAMES),
            'index_sha256': fingerprint([[s.get('question_id'), s['path'], s['label'],
                                          s['features']] for s in self.samples]),
            'notice': 'Only train-split prefixes are indexed; no test answers or gold paths are used.',
        }

    def _neighbours(self, graph, question, state):
        f = features(graph, question, state)
        row = tuple((f[j] - self.means[j]) / self.scales[j] for j in range(self.dim))
        pool = self.by_hop.get(int(f[0])) or []
        scored = []
        for r, label, index in pool:
            distance2 = sum((a - b) ** 2 for a, b in zip(row, r))
            scored.append((distance2, label, index))
        scored.sort(key=lambda item: (item[0], item[2]))
        return scored

    def score(self, graph, question, state):
        """Distance-weighted k-NN probability of a valid extendable prefix."""
        top = self._neighbours(graph, question, state)[:self.k]
        if not top:
            return 0.0
        weight_sum = total = 0.0
        for distance2, label, _ in top:
            weight = 1.0 / (math.sqrt(distance2) + self.eps)
            weight_sum += weight
            total += weight * label
        return total / weight_sum

    # Search engine evaluator interface (same as ValueModel.predict).
    def predict(self, graph, question, state):
        return self.score(graph, question, state)

    @staticmethod
    def _edge_summary(graph, edge_id):
        edge = graph.edges[edge_id]
        head = graph.entities[edge.head].label
        tail = graph.entities[edge.tail].label
        return {'edge_id': edge_id, 'head': head[:48], 'relation': edge.relation, 'tail': tail[:48]}

    def examples(self, graph, question, state, *, k_pos=2, k_neg=2):
        """Return nearest positive and negative training prefixes as contrast exemplars."""
        scored = self._neighbours(graph, question, state)
        positives = [item for item in scored if item[1] == 1][:k_pos]
        negatives = [item for item in scored if item[1] == 0][:k_neg]
        result = []
        for label, group in (('positive', positives), ('negative', negatives)):
            for distance2, _, index in group:
                sample = self.samples[index]
                result.append({
                    'label': label,
                    'similarity': round(1.0 / (1.0 + math.sqrt(distance2)), 4),
                    'hops': len(sample['path']),
                    'question_id': sample.get('question_id'),
                    'path': [self._edge_summary(graph, edge_id) for edge_id in sample['path']],
                })
        return result


def build_retriever(sample_file=DEFAULT_SAMPLE_FILE, *, k=25, eps=0.05):
    path = Path(sample_file)
    if not path.is_file():
        raise ValueError('RETRIEVER_NOT_READY: run python -m kg_search all first')
    samples = json.loads(path.read_text(encoding='utf-8'))
    return ContrastiveRetriever(samples, k=k, eps=eps)


@lru_cache(maxsize=4)
def _cached_retriever(sample_file, k, eps):
    return build_retriever(sample_file, k=k, eps=eps)


def get_retriever(sample_file=DEFAULT_SAMPLE_FILE, *, k=25, eps=0.05):
    """Cached retriever factory used by the search API and experiments."""
    return _cached_retriever(str(Path(sample_file).resolve()), int(k), float(eps))


def clear_cache():
    _cached_retriever.cache_clear()