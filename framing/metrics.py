"""Match the supplied official scorer, including None and zero_division=1."""
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support
from .common import LABELS


def encode(rows):
    return np.asarray([[int(label in row['labels']) for label in LABELS] for row in rows], dtype=np.int8)


def with_none(y):
    y = np.asarray(y, dtype=np.int8)
    return np.column_stack([y, ~y.astype(bool).any(axis=1)])


def score(y, pred):
    gold, predicted = with_none(y), with_none(pred)
    return {f'{average}_f1': float(f1_score(gold, predicted, average=average, zero_division=1))
            for average in ['micro', 'macro']}


def calibrate(y, probabilities):
    # One global threshold has much less variance than 14 independently tuned
    # thresholds with only ~200 validation paragraphs.
    candidates = []
    for threshold in np.linspace(0.10, 0.80, 71):
        result = score(y, probabilities >= threshold)
        candidates.append(dict(threshold=float(threshold), **result))
    best = max(candidates, key=lambda row: (row['micro_f1'], -abs(row['threshold']-0.5)))
    return best, candidates


def per_label(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(with_none(y), with_none(pred), zero_division=1)
    return [dict(label=label, precision=float(p), recall=float(r), f1=float(f), support=int(n))
            for label, p, r, f, n in zip(LABELS+['None'], precision, recall, f1, support)]
