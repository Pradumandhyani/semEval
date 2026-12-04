"""Reuse baseline probabilities alongside transformer candidates without leakage."""
import json
from pathlib import Path
import joblib
import numpy as np
from .common import LABELS
from .baseline import texts,predict


def check_probabilities(p,count):
    p=np.asarray(p)
    if p.shape!=(count,len(LABELS)) or not np.isfinite(p).all() or np.any((p<0)|(p>1)):
        raise ValueError('Cached probabilities have invalid values or row/label shape')
    return p


def load_baseline(fingerprint,split,directory=Path('models/baseline_v3'),
                  report_path=Path('reports/baseline_v3/baseline_results.json')):
    directory=Path(directory)
    if not directory.exists():
        return None
    complete=json.loads((directory/'complete.json').read_text())
    if complete['data_fingerprint']!=fingerprint:
        raise ValueError('Baseline predictions use a different dataset/split')
    # Only load this project's trusted local artifact. The full-data model is
    # used for development inference; held-out evaluation uses its cached
    # training-partition probabilities, never this full-data fitted model.
    metadata=joblib.load(directory/'model.joblib')
    if metadata['labels']!=LABELS:
        raise ValueError('Baseline model label order mismatch')
    with np.load(directory/'selection_probabilities.npz',allow_pickle=False) as archive:
        validation=check_probabilities(archive['validation'],len(split['validation']))
    report=json.loads(Path(report_path).read_text())
    record=dict(kind='baseline',directory=directory,checkpoint=directory/'model.joblib',
                config=dict(model='TF-IDF logistic regression',loss='tfidf',max_length=0),summary=report)
    return record,validation


def baseline_probabilities(record,partition,count):
    directory=record['directory']
    if partition=='test':
        with np.load(directory/'selection_probabilities.npz',allow_pickle=False) as archive:
            return check_probabilities(archive['test'],count)
    if partition=='dev':
        return check_probabilities(np.load(directory/'dev_probabilities.npy',allow_pickle=False),count)
    raise ValueError(f'Unsupported baseline prediction partition: {partition}')


def predict_baseline(path,rows):
    metadata=joblib.load(path)
    if metadata['labels']!=LABELS:
        raise ValueError('Baseline model label order mismatch')
    features=metadata['features'].transform(texts(rows,metadata['selection']['title']))
    return predict(metadata['heads'],features)
