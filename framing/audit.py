"""Validate curated data and summarize training statistics without changing it."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from .common import LABELS, load_rows, dump_json, key,read_text,read_tsv
from .split import article_groups
from .metrics import encode


def audit(data):
    rows=load_rows(data/'train.jsonl')
    dev=load_rows(data/'dev.jsonl')
    if read_text(data/'labels.txt').splitlines()!=LABELS:
        raise ValueError('Dataset label order differs from the classifier/scorer label mapping')
    split=json.loads((data/'split.json').read_text())
    partitions=[split[n] for n in ['train','validation','test']]
    if sorted(sum(partitions,[])) != list(range(len(rows))):
        raise ValueError('Split must cover each labeled row exactly once')
    if len({key(r) for r in rows}) != len(rows):
        raise ValueError('Duplicate annotation keys')
    if {r['doc_id'] for r in rows} & {r['doc_id'] for r in dev}:
        raise ValueError('Training/development document overlap')
    for row in rows:
        if not isinstance(row.get('text'),str) or not isinstance(row.get('title'),str) or not isinstance(row.get('labels'),list):
            raise ValueError('Invalid text/title/labels field type')
        if not set(row['labels'])<=set(LABELS) or len(row['labels'])!=len(set(row['labels'])):
            raise ValueError('Invalid label mapping')
        if not row['text'].strip():
            raise ValueError('Empty training paragraph')
    groups=[{rows[i]['article_hash'] for i in partition} for partition in partitions]
    for i in range(3):
        for j in range(i):
            if groups[i]&groups[j]:
                raise ValueError('Article leakage between partitions')
    seen=defaultdict(list)
    for partition,indices in zip(['train','validation','test'],partitions):
        for i in indices:
            text=re.sub(r'\s+',' ',rows[i]['text']).strip().lower()
            if len(text)>=100:
                seen[text].append((partition,tuple(sorted(rows[i]['labels']))))
    if any(len({p for p,_ in values})>1 for values in seen.values()):
        raise ValueError('Long duplicate paragraph leaks between partitions')
    train=[rows[i] for i in split['train']]
    y=encode(train).astype(np.int64)
    normal=lambda value:re.sub(r'\s+',' ',value).strip().casefold()
    text_groups=defaultdict(list)
    input_groups=defaultdict(list)
    partition={i:name for name in ['train','validation','test'] for i in split[name]}
    for i,row in enumerate(rows):
        text_groups[normal(row['text'])].append(i)
        input_groups[(row['title'],row['text'])].append(i)
    duplicates=[]
    for text,indices in text_groups.items():
        if len(indices)<2:
            continue
        duplicates.append(dict(text=text,conflicting_labels=len({tuple(sorted(rows[i]['labels'])) for i in indices})>1,
            rows=[dict(index=i,partition=partition[i],key=list(key(rows[i])),title=rows[i]['title'],labels=rows[i]['labels']) for i in indices],
            action='Keep separate source annotations: article/title context differs; all connected articles stay in one partition'))
    offset_mismatches=[]
    for name,batch,folder in [('labeled',rows,'train-articles'),('development',dev,'dev-articles')]:
        documents={}
        for i,row in enumerate(batch):
            if row['doc_id'] not in documents:
                documents[row['doc_id']]=read_text(data/folder/row['doc_id'])
            raw=documents[row['doc_id']]
            if not 0<=row['start']<row['end']<=len(raw):
                raise ValueError(f'Out-of-bounds offset: {key(row)}')
            if name=='labeled' and hashlib.sha256(raw.encode('utf-8')).hexdigest()!=row['article_hash']:
                raise ValueError(f'Article hash mismatch: {row["doc_id"]}')
            if raw[row['start']:row['end']].strip()!=row['text'].strip():
                offset_mismatches.append(dict(dataset=name,index=i,key=list(key(row)),
                    policy='Use released companion paragraph text for training; preserve official keys'))
    if any(row['dataset']=='development' for row in offset_mismatches):
        raise ValueError('Development offsets do not reproduce target paragraphs')
    target=read_tsv(data/'dev-target.tsv',labeled=False)
    if [key(row) for row in dev]!=[key(row) for row in target]:
        raise ValueError('Development JSON rows differ from target keys/order')
    shared_text=[list(key(row)) for row in dev if len(normal(row['text']))>=100 and normal(row['text']) in text_groups]
    if shared_text:
        raise ValueError('A long paragraph is shared by released training and development targets')
    shared_groups=[]
    for group in article_groups(rows):
        if len({partition[i] for i in group})>1:
            shared_groups.append(group)
    if shared_groups:
        raise ValueError('Connected articles/titles/duplicates cross fixed partitions')
    result=dict(data_fingerprint=hashlib.sha256((data/'train.jsonl').read_bytes()+(data/'split.json').read_bytes()).hexdigest(),
                split_counts={n:len(split[n]) for n in ['train','validation','test']},
                labels=LABELS,training_label_counts=dict(zip(LABELS,y.sum(axis=0).tolist())),
                training_label_cooccurrence=(y.T@y).tolist(),
                labels_per_training_paragraph=dict(Counter(map(int,y.sum(axis=1)))),
                training_word_length_percentiles=np.percentile([len(r['text'].split()) for r in train],[0,50,90,95,99,100]).tolist(),
                duplicate_long_text_groups=sum(len(v)>1 for v in seen.values()),
                conflicting_long_text_groups=sum(len({labels for _,labels in v})>1 for v in seen.values()),
                annotation_note='Conflicts are reported, never silently relabeled. No synthetic augmentation is applied.',
                status='passed')
    result.update(audit_version=2,labeled_rows=len(rows),development_rows=len(dev),
        truly_blank_text_rows=0,invalid_label_rows=0,invalid_offset_rows=0,invalid_rows_removed=0,
        blank_json_lines={name:sum(not line.strip() for line in read_text(data/name).splitlines()) for name in ['train.jsonl','dev.jsonl']},
        valid_no_frame_rows=sum(not row['labels'] for row in rows),
        duplicate_annotation_keys=0,train_development_long_text_overlap=0,
        exact_input_duplicate_excess=sum(len(indices)-1 for indices in input_groups.values() if len(indices)>1),
        duplicate_text_details=duplicates,offset_text_mismatch_details=offset_mismatches,
        label_support_by_partition={name:dict(zip(LABELS,encode([rows[i] for i in split[name]]).sum(axis=0).tolist())) for name in ['train','validation','test']},
        article_counts={name:len({rows[i]['article_hash'] for i in split[name]}) for name in ['train','validation','test']},
        retained_no_frame_policy='An empty label list is a valid no-frame target and must remain in training/evaluation.',
        cleaning_decision='No confirmed invalid or blank rows exist. Keep original data and fixed split; no score-driven deletions.',
        data_limitations='Small labeled corpus, rare labels, and differing annotations for repeated text require careful validation.')
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data/english'))
    p.add_argument('--output',type=Path,default=Path('reports/gpu_v3_data_audit.json'))
    args=p.parse_args()
    report=audit(args.data)
    dump_json(args.output,report)
    print(json.dumps(dict(status=report['status'],labeled_rows=report['labeled_rows'],
        development_rows=report['development_rows'],truly_blank_text_rows=report['truly_blank_text_rows'],
        valid_no_frame_rows=report['valid_no_frame_rows'],invalid_rows_removed=report['invalid_rows_removed'],
        split_counts=report['split_counts'],report=str(args.output))),flush=True)


if __name__=='__main__':
    main()
