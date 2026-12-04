"""Optimize trusted saved baseline validation probabilities on CPU."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from .common import load_rows,dump_json
from .metrics import encode,per_label
from .optimization import optimize,apply


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/english'))
    p.add_argument('--model',type=Path,default=Path('models/baseline_v3'))
    p.add_argument('--output',type=Path,default=Path('reports/baseline_v3/validation_optimization.json'))
    args=p.parse_args()
    fingerprint=hashlib.sha256((args.data/'train.jsonl').read_bytes()+(args.data/'split.json').read_bytes()).hexdigest()
    if json.loads((args.model/'complete.json').read_text())['data_fingerprint'] != fingerprint:
        raise ValueError('Saved probabilities belong to a different dataset/split')
    rows=load_rows(args.data/'train.jsonl')
    split=json.loads((args.data/'split.json').read_text())
    y=encode([rows[i] for i in split['validation']])
    with np.load(args.model/'selection_probabilities.npz',allow_pickle=False) as archive:
        probabilities=archive['validation']
    selected,trials=optimize(y,probabilities)
    report=dict(selected=selected,candidates=trials,per_label=per_label(y,apply(probabilities,selected)),
                scope='Validation only; no test probabilities or labels used')
    dump_json(args.output,report)
    print(json.dumps(report),flush=True)


if __name__=='__main__':
    main()
