"""Curate EN text only, excluding ST2 and all development annotations."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path
import shutil
from .common import LABELS, read_text, read_tsv, dump_json, dump_rows, key


def source_rows(directory, source):
    rows = read_tsv(directory / 'subtask-1-annotations.txt')
    # Use companion paragraph text solely to audit the offset convention.
    companion = directory / 'subtask-1-annotations-with-paragraphs.txt'
    paragraphs = {}
    if companion.exists():
        for line in read_text(companion).splitlines():
            parts = line.split('\t')
            if len(parts) >= 5:
                paragraphs[(parts[0], int(parts[1]), int(parts[2]))] = parts[-1].strip()
    documents = {}
    policies = Counter()
    mismatches = []
    for row in rows:
        doc = row['doc_id']
        if doc not in documents:
            raw = read_text(directory / 'raw-documents' / doc)
            expected = [(r, paragraphs[key(r)]) for r in rows if r['doc_id'] == doc and key(r) in paragraphs]
            variants = [('preserve_newlines', raw), ('normalize_lf', raw.replace('\r\n', '\n'))]
            best = max(variants, key=lambda pair: sum(pair[1][r['start']:r['end']].strip() == p for r, p in expected))
            documents[doc] = best[1]
            policies[best[0]] += 1
        raw = documents[doc]
        reference = paragraphs.get(key(row))
        extracted = raw[row['start']:row['end']]
        if reference is not None and extracted.strip() != reference:
            mismatches.append(list(key(row)))
        text = reference if reference is not None else extracted
        if not text.strip():
            raise ValueError(f'Invalid offset {key(row)}')
        row.update(text=text, title=raw.splitlines()[0],
                   source=source, article_hash=hashlib.sha256(raw.encode()).hexdigest())
    return rows, documents, dict(policies), mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('.'))
    args = parser.parse_args()
    root = args.root.resolve()
    release = root / 'data-fourth-batch-russian-2026_11_1' / 'data'
    sources = [
        ('initial', release / '1_initial-training-data/subtask1/SEMEVAL23_FRAMING_INITIAL_TRAIN-B/EN'),
        ('second', release / '2_training-second-batch-oct-revised/EN'),
        ('trial', root / 'trialdataSemEval2027Task9 (1)/EN'),
    ]
    rows, reports, documents = [], [], {}
    out = root / 'data/english'
    for source, directory in sources:
        batch, docs, policies, mismatches = source_rows(directory, source)
        rows.extend(batch)
        reports.append(dict(source=source, paragraphs=len(batch), articles=len(docs), offset_policies=policies,
                            companion_text_used_for_offset_mismatches=mismatches))
        for name, text in docs.items():
            if name in documents and documents[name] != text:
                raise ValueError(f'Conflicting document: {name}')
            documents[name] = text
    # Detect any target overlap without reading the ST2b gold labels.
    dev = release / '3_dev-set-nov-release/EN'
    targets = read_tsv(dev / 'subtask-1-participant.txt', labeled=False)
    target_docs = {}
    for name in sorted({r['doc_id'] for r in targets}):
        target_docs[name] = read_text(dev / 'raw-documents' / name)
    target_hashes = {hashlib.sha256(text.encode()).hexdigest() for text in target_docs.values()}
    leaked = [r for r in rows if r['article_hash'] in target_hashes or r['doc_id'] in target_docs]
    if leaked:
        raise ValueError('Training/development article overlap; investigate before training')
    seen, clean, conflicts = {}, [], []
    priority = {'initial': 0, 'trial': 1, 'second': 2}
    for row in rows:
        fingerprint = (row['article_hash'], row['start'], row['end'])
        if fingerprint in seen:
            if set(seen[fingerprint]['labels']) != set(row['labels']):
                previous = seen[fingerprint]
                winner = max([previous, row], key=lambda r: priority[r['source']])
                conflicts.append(dict(key=list(key(row)), sources=[previous['source'], row['source']],
                                      selected=winner['source'], labels=winner['labels']))
                previous.update(winner)
            continue
        seen[fingerprint] = row
        clean.append(row)
    for folder, docs in [('train-articles', documents), ('dev-articles', target_docs)]:
        (out / folder).mkdir(parents=True, exist_ok=True)
        for name, text in docs.items():
            with (out / folder / name).open('w', encoding='utf-8', newline='') as f:
                f.write(text)
    for row in targets:
        raw = target_docs[row['doc_id']]
        if row['end'] > len(raw) or not raw[row['start']:row['end']].strip():
            raise ValueError(f'Invalid development offset: {key(row)}')
        row.update(text=raw[row['start']:row['end']], title=raw.splitlines()[0])
    dump_rows(out / 'train.jsonl', clean)
    dump_rows(out / 'dev.jsonl', targets)
    shutil.copy2(dev / 'subtask-1-participant.txt', out / 'dev-target.tsv')
    (out / 'labels.txt').write_text('\n'.join(LABELS) + '\n', encoding='utf-8')
    report = dict(sources=reports, training_paragraphs=len(clean),
                  training_articles=len({r['article_hash'] for r in clean}),
                  empty_label_paragraphs=sum(not r['labels'] for r in clean),
                  label_counts=dict(Counter(l for r in clean for l in r['labels'])),
                  dev_paragraphs=len(targets), dev_articles=len(target_docs),
                  excluded='All non-English data, images, ST2 annotations, development ST2b gold labels',
                  deduplicated_paragraphs=len(rows)-len(clean), annotation_conflicts=conflicts)
    dump_json(root / 'reports/data_audit.json', report)
    print(report)


if __name__ == '__main__':
    main()
