"""Small-sample score calibration for LLM node evaluations.

The raw DeepSeek scores on the 72 accepted evaluations are poorly separated:
64 query-incompatible prefixes received a mean score of about 0.49 while the
8 valid prefixes averaged about 0.67. This module fits a tiny logistic (Platt)
calibrator from a handful of labelled evaluations and reports Brier score and
expected calibration error (ECE) with leave-one-question-out validation.

Features (``CALIBRATION_FEATURES``): LLM raw score, program legality flag and a
bounded program-error ratio. Rows are constructed by ``make_row``.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

CALIBRATION_FEATURES = ('llm_score', 'program_legal', 'program_error_ratio')
DEFAULT_MAX_ERRORS = 4.0


def sigmoid(value):
    return 1.0 / (1.0 + math.exp(-max(-35.0, min(35.0, value))))


def make_row(llm_score, program_legal, error_count, *, max_errors=DEFAULT_MAX_ERRORS):
    values = calibration_dict(llm_score, program_legal, error_count, max_errors=max_errors)
    return [values[name] for name in CALIBRATION_FEATURES]


def calibration_dict(llm_score, program_legal, error_count, *, max_errors=DEFAULT_MAX_ERRORS):
    score = (float(llm_score) if isinstance(llm_score, (int, float))
             and not isinstance(llm_score, bool) and math.isfinite(llm_score) else 0.0)
    score = max(0.0, min(1.0, score))
    return {
        'llm_score': score,
        'program_legal': 1.0 if program_legal else 0.0,
        'program_error_ratio': min(1.0, max(0, error_count) / max_errors),
    }


def calibration_vector(feature_names, llm_score, program_legal, error_count):
    values = calibration_dict(llm_score, program_legal, error_count)
    return [values[name] for name in feature_names]


def brier(predicted, labels):
    if not predicted or len(predicted) != len(labels):
        raise ValueError('predicted and labels must be non-empty and aligned')
    return sum((float(p) - float(y)) ** 2 for p, y in zip(predicted, labels)) / len(predicted)


def ece(predicted, labels, bins=5):
    if not predicted or len(predicted) != len(labels):
        raise ValueError('predicted and labels must be non-empty and aligned')
    buckets = [[] for _ in range(bins)]
    for p, y in zip(predicted, labels):
        value = max(0.0, min(1.0, float(p)))
        buckets[min(bins - 1, int(value * bins))].append((value, float(y)))
    total = 0.0
    for bucket in buckets:
        if bucket:
            confidence = sum(p for p, _ in bucket) / len(bucket)
            accuracy = sum(y for _, y in bucket) / len(bucket)
            total += len(bucket) / len(predicted) * abs(confidence - accuracy)
    return total


@dataclass
class LogisticCalibrator:
    weights: list
    bias: float
    feature_names: tuple = CALIBRATION_FEATURES
    metadata: dict = field(default_factory=dict)

    def predict(self, row):
        if len(row) != len(self.weights):
            raise ValueError('Calibration row length does not match weights')
        return sigmoid(self.bias + sum(w * x for w, x in zip(self.weights, row)))

    def to_dict(self):
        return {'type': 'logistic_platt', **asdict(self)}

    @classmethod
    def from_dict(cls, data):
        return cls(weights=list(data['weights']), bias=float(data['bias']),
                   feature_names=tuple(data.get('feature_names', CALIBRATION_FEATURES)),
                   metadata=dict(data.get('metadata', {})))

    @classmethod
    def fit(cls, rows, labels, *, l2=0.001, epochs=2000, learning_rate=0.3, feature_names=None):
        if not rows or len(rows) != len(labels):
            raise ValueError('Calibrator fitting requires aligned non-empty rows and labels')
        if len(set(int(y) for y in labels)) < 2:
            raise ValueError('Calibration requires both positive and negative examples')
        dim = len(rows[0])
        if any(len(row) != dim for row in rows):
            raise ValueError('Calibration rows must share a feature length')
        if feature_names is None:
            feature_names = CALIBRATION_FEATURES[:dim] if dim <= len(CALIBRATION_FEATURES) else tuple(f'f{i}' for i in range(dim))
        feature_names = tuple(feature_names)
        if len(feature_names) != dim:
            raise ValueError('feature_names must match row length')
        weights, bias = [0.0] * dim, 0.0
        size = len(rows)
        for _ in range(epochs):
            gradient, gradient_bias = [0.0] * dim, 0.0
            for row, label in zip(rows, labels):
                probability = sigmoid(bias + sum(w * x for w, x in zip(weights, row)))
                delta = probability - float(label)
                gradient_bias += delta
                for j in range(dim):
                    gradient[j] += delta * row[j]
            bias -= learning_rate * gradient_bias / size
            weights = [w - learning_rate * (g / size + l2 * w) for w, g in zip(weights, gradient)]
        return cls(weights, bias, feature_names,
                   {'samples': size, 'positives': int(sum(int(y) for y in labels)),
                    'l2': l2, 'epochs': epochs, 'learning_rate': learning_rate,
                    'method': 'small-sample logistic (Platt) calibration, full-batch gradient descent'})


def _fit_and_predict(train_rows, train_labels, test_rows, **kwargs):
    model = LogisticCalibrator.fit(train_rows, train_labels, **kwargs)
    return [model.predict(row) for row in test_rows]


def leave_one_question_out(rows, labels, question_ids, *, feature_sets):
    """Evaluate raw score vs calibrated score with leave-one-question-out CV.

    ``rows`` are full calibration rows built by ``make_row``. ``feature_sets``
    maps a name to column indices, e.g. ``{'platt_score_only': [0]}``.
    """
    if len(rows) != len(labels) or len(rows) != len(question_ids):
        raise ValueError('rows, labels and question_ids must be aligned')
    groups = sorted(set(question_ids))
    if len(groups) < 2:
        raise ValueError('At least two question groups are required for leave-one-question-out')
    raw_predictions = [float(row[0]) for row in rows]
    result = {
        'protocol': 'leave-one-question-out by question; raw = LLM score, calibrated = logistic output',
        'samples': len(rows), 'questions': len(groups),
        'positives': int(sum(int(y) for y in labels)),
        'raw': {'brier': brier(raw_predictions, labels), 'ece': ece(raw_predictions, labels)},
        'models': {},
    }
    for name, columns in feature_sets.items():
        predictions = [None] * len(rows)
        names = [CALIBRATION_FEATURES[j] for j in columns]
        for group in groups:
            train_index = [i for i, qid in enumerate(question_ids) if qid != group]
            test_index = [i for i, qid in enumerate(question_ids) if qid == group]
            fitted = LogisticCalibrator.fit([[rows[i][j] for j in columns] for i in train_index],
                                            [labels[i] for i in train_index], feature_names=names)
            for i in test_index:
                predictions[i] = fitted.predict([rows[i][j] for j in columns])
        result['models'][name] = {
            'features': names,
            'brier': brier(predictions, labels),
            'ece': ece(predictions, labels),
            'accuracy_at_0_5': sum((p >= 0.5) == bool(y) for p, y in zip(predictions, labels)) / len(predictions),
        }
    return result