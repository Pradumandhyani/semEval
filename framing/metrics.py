"""Match the supplied official scorer, including None and zero_division=1."""
import numpy as np
from sklearn.metrics import f1_score, precision_recall_fscore_support, hamming_loss
from .common import LABELS


def encode(rows):
    return np.asarray([[int(label in row['labels']) for label in LABELS] for row in rows], dtype=np.int8)


def with_none(y):
    y = np.asarray(y, dtype=np.int8)
    return np.column_stack([y, ~y.astype(bool).any(axis=1)])


def score(y, pred):
    gold, predicted = with_none(y), with_none(pred)
    result = {}
    for average in ['micro', 'macro']:
        precision, recall, f1, _ = precision_recall_fscore_support(
            gold, predicted, average=average, zero_division=1)
        result.update({f'{average}_precision': float(precision),
                       f'{average}_recall': float(recall), f'{average}_f1': float(f1)})
    result['hamming_loss'] = float(hamming_loss(y, pred))
    result['exact_match_accuracy'] = float(np.mean(np.all(np.asarray(y) == pred, axis=1)))
    return result


def calibrate(y, probabilities):
    # One global threshold has much less variance than 14 independently tuned
    # thresholds with only ~200 validation paragraphs.
    candidates = []
    for threshold in np.linspace(0.05, 0.85, 81):
        gold, predicted = with_none(y), with_none(probabilities >= threshold)
        tp = np.logical_and(gold, predicted).sum()
        denominator = gold.sum() + predicted.sum()
        result = dict(micro_f1=float(2 * tp / denominator) if denominator else 1.0)
        candidates.append(dict(threshold=float(threshold), **result))
    best = max(candidates, key=lambda row: (row['micro_f1'], -abs(row['threshold']-0.5)))
    best.update(score(y, probabilities >= best['threshold']))
    return best, candidates


def calibrate_exact(y,probabilities):
    """Exact global Micro-F1 threshold search, including implicit None events."""
    y=np.asarray(y,dtype=np.int8)
    p=np.asarray(probabilities,dtype=np.float64)
    if y.shape!=p.shape or not len(y) or not np.isfinite(p).all():
        raise ValueError('Invalid threshold calibration inputs')
    order=np.argsort(-p.ravel(),kind='stable')
    values=p.ravel()[order]
    row_ids=order//p.shape[1]
    first=np.zeros(len(order),dtype=np.int64)
    first[np.unique(row_ids,return_index=True)[1]]=1
    none=~y.astype(bool).any(axis=1)
    true_positive=none.sum()+np.cumsum(y.ravel()[order])-np.cumsum(first*none[row_ids])
    predicted_count=len(y)+np.arange(1,len(order)+1)-np.cumsum(first)
    gold_count=int(y.sum()+none.sum())
    ends=np.r_[np.flatnonzero(values[:-1]!=values[1:]),len(values)-1]
    candidates=[]
    # Start with no predicted frames, which produces implicit None for all rows.
    threshold=max(.5,float(np.nextafter(values[0],np.inf)))
    candidates.append(dict(threshold=threshold,micro_f1=float(2*none.sum()/(gold_count+len(y)))))
    for end in ends:
        lower=float(np.nextafter(values[end+1],np.inf)) if end+1<len(values) else 0.
        threshold=float(np.clip(.5,lower,values[end]))
        candidates.append(dict(threshold=threshold,micro_f1=float(2*true_positive[end]/(gold_count+predicted_count[end]))))
    best=max(candidates,key=lambda row:(row['micro_f1'],-abs(row['threshold']-.5)))
    best.update(score(y,p>=best['threshold']))
    return best,candidates


def per_label(y, pred):
    precision, recall, f1, support = precision_recall_fscore_support(with_none(y), with_none(pred), zero_division=1)
    return [dict(label=label, precision=float(p), recall=float(r), f1=float(f), support=int(n))
            for label, p, r, f, n in zip(LABELS+['None'], precision, recall, f1, support)]
