"""Fixed article-grouped train/calibration/test partitions shared by every model."""
import argparse
import hashlib
import re
import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from .common import load_rows, dump_json
from .metrics import encode


def article_groups(rows):
    # Merge articles with duplicate long paragraphs or the same normalized title.
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i, row in enumerate(rows):
        text = re.sub(r'\s+', ' ', row['text']).strip().lower()
        title = re.sub(r'\W+', '', row['title']).lower()
        fingerprints = [('article', row['article_hash'])]
        if len(text) >= 100:
            fingerprints.append(('paragraph', text))
        if len(title) >= 25:
            fingerprints.append(('title', title))
        for fingerprint in fingerprints:
            if fingerprint in seen:
                parent[find(i)] = find(seen[fingerprint])
            seen[fingerprint] = i
    groups = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def article_group_ids(rows):
    result=np.empty(len(rows),dtype=np.int64)
    for group,indices in enumerate(article_groups(rows)):
        result[indices]=group
    return result


def make_split(rows):
    groups=article_groups(rows)
    labels = encode(rows)
    aggregated = np.asarray([np.max(labels[g], axis=0) for g in groups])
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.15, random_state=2027)
    development, test = next(splitter.split(np.zeros(len(groups)), aggregated))
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.1764706, random_state=9)
    train, validation = next(splitter.split(np.zeros(len(development)), aggregated[development]))
    indices = dict(train=development[train], validation=development[validation], test=test)
    result = {name: sorted(i for group in selected for i in groups[group]) for name, selected in indices.items()}
    result['group_count'] = len(groups)
    result['fingerprint'] = hashlib.sha256(('\n'.join(r['article_hash']+str(r['start'])+str(r['end'])
                                                   for r in rows)).encode()).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/english/train.jsonl')
    parser.add_argument('--output', default='data/english/split.json')
    args = parser.parse_args()
    result = make_split(load_rows(args.data))
    dump_json(args.output, result)
    print({k:len(v) if isinstance(v,list) else v for k,v in result.items()})


if __name__ == '__main__':
    main()
