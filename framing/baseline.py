"""CPU benchmark: tune TF-IDF logistic models, then refit the selected model."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from .common import LABELS, load_rows, dump_json, write_predictions, validate_and_zip
from .metrics import encode, calibrate, score, per_label


def texts(rows, title=False):
    return [(r['title']+'\n' if title and r['title']!=r['text'] else '')+r['text'] for r in rows]


def fit_heads(x, y, c):
    heads = []
    for column in y.T:
        if len(np.unique(column)) == 1:
            heads.append(float(column[0]))
        else:
            head = LogisticRegression(C=c, solver='liblinear', max_iter=1000, random_state=42)
            head.fit(x, column)
            heads.append(head)
    return heads


def predict(heads, x):
    return np.column_stack([np.full(x.shape[0], h) if isinstance(h,float) else h.predict_proba(x)[:,1] for h in heads])


def vectorizer():
    return FeatureUnion([
        ('word', TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True, min_df=2, max_features=45000)),
        ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3,5), sublinear_tf=True, min_df=3, max_features=55000)),
    ], transformer_weights={'word':1.0, 'char':0.6})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/english')
    parser.add_argument('--out', default='models/baseline')
    parser.add_argument('--report-dir', default='reports')
    parser.add_argument('--reuse', action='store_true')
    args = parser.parse_args()
    data, out = Path(args.data), Path(args.out)
    reports = Path(args.report_dir)
    fingerprint = hashlib.sha256((data/'train.jsonl').read_bytes() + (data/'split.json').read_bytes()).hexdigest()
    complete = out/'complete.json'
    if args.reuse and complete.exists():
        saved = json.loads(complete.read_text())
        if saved['data_fingerprint'] != fingerprint:
            raise ValueError('Baseline data changed; choose a new --out directory')
        if all(p.exists() for p in [out/'selection_probabilities.npz', out/'model.joblib', reports/'baseline_results.json']):
            print('Reusing completed CPU baseline', flush=True)
            return
    if args.reuse and (out/'model.joblib').exists():
        raise ValueError('Existing baseline has no compatible completion record; choose a new --out')
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(data/'train.jsonl')
    dev = load_rows(data/'dev.jsonl')
    split = json.loads((data/'split.json').read_text())
    y = encode(rows)
    train, val, test = (np.asarray(split[k]) for k in ['train','validation','test'])
    experiments, best = [], None
    start = time.monotonic()
    for use_title in [False, True]:
        inputs = texts(rows, use_title)
        features = vectorizer()
        xtrain = features.fit_transform([inputs[i] for i in train])
        xval = features.transform([inputs[i] for i in val])
        for c in [0.5, 2.0, 8.0, 32.0]:
            heads = fit_heads(xtrain, y[train], c)
            probabilities = predict(heads, xval)
            calibrated, _ = calibrate(y[val], probabilities)
            experiment = dict(C=c, title=use_title, **calibrated)
            experiments.append(experiment)
            print(experiment, flush=True)
            if best is None or calibrated['micro_f1'] > best['micro_f1']:
                best = experiment.copy()
                selected = (features, heads, probabilities)
    features, heads, val_probabilities = selected
    x_test = features.transform([texts(rows, best['title'])[i] for i in test])
    test_probabilities = predict(heads, x_test)
    predicted = test_probabilities >= best['threshold']
    report = dict(model='TF-IDF word/character logistic regression', selected=best,
                  validation_selection=experiments, heldout_test=score(y[test],predicted),
                  heldout_test_per_label=per_label(y[test],predicted),
                  split_counts={k:len(split[k]) for k in ['train','validation','test']},
                  seconds=time.monotonic()-start,
                  note='Test labels used once after validation selection. Final model refitted on all training rows.')
    dump_json(reports/'baseline_results.json', report)
    write_predictions(reports/'baseline_test_predictions.tsv', [rows[i] for i in test],
                      [[LABELS[j] for j in np.flatnonzero(p)] for p in predicted])
    write_predictions(reports/'baseline_test_gold.tsv', [rows[i] for i in test], [rows[i]['labels'] for i in test])
    np.savez_compressed(out/'selection_probabilities.npz', validation=val_probabilities, test=test_probabilities)
    features = vectorizer()
    x = features.fit_transform(texts(rows,best['title']))
    heads = fit_heads(x,y,best['C'])
    joblib.dump(dict(features=features,heads=heads,selection=best,labels=LABELS), out/'model.joblib')
    dev_probabilities = predict(heads, features.transform(texts(dev,best['title'])))
    np.save(out/'dev_probabilities.npy',dev_probabilities)
    labels = [[LABELS[j] for j in np.flatnonzero(p>=best['threshold'])] for p in dev_probabilities]
    prediction = Path('outputs/baseline/subtask_1_best_prediction.txt')
    write_predictions(prediction,dev,labels)
    package=validate_and_zip(prediction,data/'dev-target.tsv','outputs/submission_baseline_en_dev.zip')
    dump_json(reports/'baseline_submission.json',package)
    dump_json(complete, dict(data_fingerprint=fingerprint))
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
