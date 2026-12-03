import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from framing.common import LABELS, read_text, read_tsv, write_predictions, validate_and_zip, load_rows
from framing.metrics import score


class PipelineTests(unittest.TestCase):
    def test_metric_matches_official_scorer(self):
        spec=importlib.util.spec_from_file_location('official','official/scorer-subtask-1.py')
        official=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(official)
        rng=np.random.default_rng(2027)
        y=(rng.random((100,14))<0.08).astype(int)
        p=(rng.random((100,14))<0.10).astype(int)
        def entries(a):
            return [dict(doc_id=str(i),begin_span='0',end_span='1',frames=[LABELS[j] for j in np.flatnonzero(row)])
                    for i,row in enumerate(a)]
        macro,micro=official.evaluate(entries(p),entries(y),LABELS)
        self.assertAlmostEqual(score(y,p)['micro_f1'],micro)
        self.assertAlmostEqual(score(y,p)['macro_f1'],macro)

    def test_zip_empty_labels_and_missing_keys(self):
        rows=[dict(doc_id='EN_A.txt',start=0,end=2),dict(doc_id='EN_A.txt',start=4,end=7)]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            target=root/'target.tsv'
            target.write_text('EN_A.txt\t0\t2\nEN_A.txt\t4\t7\n',encoding='utf-8')
            pred=root/'prediction.txt'
            write_predictions(pred,rows,[[],['Economic','Political']])
            self.assertEqual(read_tsv(pred)[0]['labels'],[])
            self.assertNotIn('None',read_text(pred))
            validate_and_zip(pred,target,root/'submission.zip')
            with zipfile.ZipFile(root/'submission.zip') as z:
                self.assertEqual(z.namelist(),['subtask_1_best_prediction.txt'])
            write_predictions(pred,rows[:1],[[]])
            with self.assertRaises(ValueError):
                validate_and_zip(pred,target,root/'submission.zip')

    def test_crlf_offsets_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'article.txt'
            p.write_bytes(b'Title\r\n\r\nParagraph')
            self.assertEqual(read_text(p)[9:],'Paragraph')

    def test_no_train_dev_or_split_article_overlap(self):
        import json
        rows=load_rows('data/english/train.jsonl')
        dev=load_rows('data/english/dev.jsonl')
        self.assertFalse({r['doc_id'] for r in rows}&{r['doc_id'] for r in dev})
        split=json.loads(Path('data/english/split.json').read_text())
        groups=[{rows[i]['article_hash'] for i in split[name]} for name in ['train','validation','test']]
        for i in range(3):
            for j in range(i):
                self.assertFalse(groups[i]&groups[j])
        self.assertEqual(sorted(split['train']+split['validation']+split['test']),list(range(len(rows))))


if __name__=='__main__':
    unittest.main()
