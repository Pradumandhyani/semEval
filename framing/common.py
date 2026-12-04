"""Strict data IO and submission packaging. Character offsets are end-exclusive."""
import hashlib
import json
from pathlib import Path
import zipfile

LABELS = [
    'Economic', 'Capacity_and_resources', 'Morality', 'Fairness_and_equality',
    'Legality_Constitutionality_and_jurisprudence', 'Policy_prescription_and_evaluation',
    'Crime_and_punishment', 'Security_and_defense', 'Health_and_safety',
    'Quality_of_life', 'Cultural_identity', 'Public_opinion', 'Political',
    'External_regulation_and_reputation',
]


def read_text(path):
    # Universal newline conversion corrupts the released CRLF character offsets.
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return f.read()


def read_tsv(path, labeled=True):
    rows = []
    seen = set()
    for number, line in enumerate(read_text(path).splitlines(), 1):
        if not line.strip():
            continue
        fields = [s.strip() for s in line.split('\t')]
        if len(fields) < 3:
            raise ValueError(f'{path}:{number}: expected document, start, end')
        doc, start, end = fields[:3]
        start, end = int(start), int(end)
        if Path(doc).name != doc or not doc.startswith('EN_') or start < 0 or end <= start:
            raise ValueError(f'{path}:{number}: invalid English paragraph key')
        labels = [s for s in fields[3:] if s] if labeled else []
        if not set(labels) <= set(LABELS) or len(set(labels)) != len(labels):
            raise ValueError(f'{path}:{number}: invalid or duplicate labels: {labels}')
        key = (doc, start, end)
        if key in seen:
            raise ValueError(f'{path}:{number}: duplicate paragraph: {key}')
        seen.add(key)
        rows.append(dict(doc_id=doc, start=start, end=end, labels=labels))
    if not rows:
        raise ValueError(f'Empty input: {path}')
    return rows


def key(row):
    return row['doc_id'], row['start'], row['end']


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines() if line]


def dump_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def write_predictions(path, rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError('Number of predictions does not match target')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='\n') as f:
        for row, labels in zip(rows, predictions):
            selected = [label for label in LABELS if label in set(labels)]
            if set(selected) != set(labels):
                raise ValueError(f'Unknown labels: {labels}')
            # Empty fourth field represents None; never emit literal None.
            f.write('\t'.join([row['doc_id'], str(row['start']), str(row['end'])] + selected) + '\t' * (not selected) + '\n')


def validate_and_zip(prediction, target, destination):
    predicted = read_tsv(prediction)
    expected = read_tsv(target, labeled=False)
    if [key(r) for r in predicted] != [key(r) for r in expected]:
        raise ValueError('Prediction keys/order differ from official participant file')
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, 'w', compression=zipfile.ZIP_DEFLATED) as z:
        z.write(prediction, 'subtask_1_best_prediction.txt')
    with zipfile.ZipFile(destination) as z:
        assert z.namelist() == ['subtask_1_best_prediction.txt']
        assert z.testzip() is None
    return dict(rows=len(predicted), zip=str(destination),
                sha256=hashlib.sha256(destination.read_bytes()).hexdigest())
