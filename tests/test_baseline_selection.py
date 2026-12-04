"""A stronger baseline must remain eligible for validation model selection."""
from contextlib import ExitStack,redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import joblib
import numpy as np
from framing.common import LABELS,dump_json,dump_rows
from framing.metrics import encode
from framing.candidates import load_baseline,baseline_probabilities


class BaselineCandidateTests(unittest.TestCase):
    def test_import_validates_fingerprint_labels_and_validation_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            dump_json(root/'complete.json',dict(data_fingerprint='same'))
            joblib.dump(dict(labels=LABELS),root/'model.joblib')
            # Test probabilities are deliberately absent. Selection must load
            # validation only; reading the test partition here would fail.
            np.savez(root/'selection_probabilities.npz',validation=np.full((3,14),.2))
            dump_json(root/'report.json',dict(seconds=1))
            split=dict(validation=[0,1,2])
            record,p=load_baseline('same',split,root,root/'report.json')
            self.assertEqual(record['kind'],'baseline')
            self.assertEqual(p.shape,(3,14))
            with self.assertRaises(ValueError):
                load_baseline('different',split,root,root/'report.json')
            joblib.dump(dict(labels=LABELS[::-1]),root/'model.joblib')
            with self.assertRaises(ValueError):
                load_baseline('same',split,root,root/'report.json')

    def test_heldout_probabilities_are_cached_not_full_data_model_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            expected=np.full((4,14),.3)
            np.savez(root/'selection_probabilities.npz',test=expected)
            # No model.joblib exists: held-out prediction must use its separate
            # training-partition cache rather than the model fitted on all rows.
            np.testing.assert_array_equal(baseline_probabilities(dict(directory=root),'test',4),expected)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'GPU training dependencies are not installed')
class SelectionPipelineTests(unittest.TestCase):
    def test_compatible_full_refit_is_available_for_development_only(self):
        from framing.train_experiments import compatible_refit,configurations
        config=configurations('balanced',64)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/'base_bce'
            dump_json(run/'best_epoch.json',dict(epoch=2))
            final=root/'final/base_bce'
            recipe=dict(version=3,config=config,data_fingerprint='same',labels=LABELS,refit_epochs=2)
            dump_json(final/'recipe.json',recipe)
            dump_json(final/'complete.json',dict(epochs_ran=2))
            dump_json(final/'best_epoch.json',dict(epoch=2,checkpoint='epoch_2'))
            dump_json(final/'epoch_2/config.json',{})
            record=dict(config=config,directory=run)
            self.assertEqual(compatible_refit(record,'same'),final/'epoch_2')
            self.assertIsNone(compatible_refit(record,'different'))

    def test_stronger_baseline_is_selected_without_gpu_or_training_and_old_report_survives(self):
        import framing.train_experiments as training
        rows=[dict(doc_id=f'EN_{i}.txt',start=0,end=5,text='Hello',title='Title',
                   article_hash=str(i),labels=[LABELS[i%14]]) for i in range(30)]
        dev=[dict(doc_id='EN_dev.txt',start=0,end=5,text='Hello',title='Title',labels=[])]
        split=dict(train=list(range(20)),validation=list(range(20,25)),test=list(range(25,30)))
        config=training.configurations('balanced',64)[0]
        y=encode([rows[i] for i in split['validation']])
        good=np.where(y,.9,.1)
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            old_cwd=Path.cwd()
            os.chdir(tmp)
            stack.callback(os.chdir,old_cwd)
            stack.enter_context(redirect_stdout(io.StringIO()))
            dump_rows('data/english/train.jsonl',rows)
            dump_rows('data/english/dev.jsonl',dev)
            dump_json('data/english/split.json',split)
            Path('data/english/dev-target.tsv').write_text('EN_dev.txt\t0\t5\n',encoding='utf-8')
            data=Path('data/english')
            fingerprint=hashlib.sha256((data/'train.jsonl').read_bytes()+(data/'split.json').read_bytes()).hexdigest()
            baseline=Path('models/baseline_v3')
            dump_json(baseline/'complete.json',dict(data_fingerprint=fingerprint))
            joblib.dump(dict(labels=LABELS),baseline/'model.joblib')
            np.savez(baseline/'selection_probabilities.npz',validation=good,test=np.zeros((5,14)))
            np.save(baseline/'dev_probabilities.npy',np.zeros((1,14)))
            dump_json('reports/baseline_v3/baseline_results.json',dict(seconds=1,selected=dict(micro_f1=.9)))
            old=Path('models/old')
            run=old/'base_bce'
            dump_json(run/'recipe.json',dict(version=3,config=config,data_fingerprint=fingerprint,labels=LABELS))
            dump_json(run/'complete.json',dict(seconds=1))
            dump_json(run/'best_epoch.json',dict(epoch=1,checkpoint='epoch_1'))
            dump_json(run/'epoch_1/config.json',dict(id2label=dict(enumerate(LABELS))))
            np.save(run/'validation.npy',np.full((5,14),.9))
            previous=old/'reports/transformer_results.json'
            dump_json(previous,dict(original=True))
            previous_bytes=previous.read_bytes()
            stack.enter_context(patch.object(training.torch.cuda,'is_available',return_value=False))
            fit=stack.enter_context(patch.object(training,'fit',side_effect=AssertionError('Selection must not train')))
            infer=stack.enter_context(patch.object(training,'predict_checkpoint',side_effect=AssertionError('Selected baseline does not require GPU inference')))
            argv=['training','--select-only','--max-length','64','--out','models/selected',
                  '--reuse-root',str(old),'--output-dir','outputs/selected']
            stack.enter_context(patch('sys.argv',argv))
            self.assertEqual(training.main(),0)
            report=json.loads(Path('models/selected/reports/transformer_results.json').read_text())
            self.assertEqual(report['selected']['members'],['tfidf_baseline'])
            self.assertEqual(report['selected']['micro_f1'],1.)
            self.assertIn('Previously inspected',report['test_status'])
            self.assertEqual(previous.read_bytes(),previous_bytes)
            metadata=json.loads(Path('models/selected/inference.json').read_text())
            self.assertEqual(metadata['model_types'],['baseline'])
            self.assertTrue((Path('models/selected')/metadata['models'][0]).resolve().is_file())
            self.assertTrue(Path('outputs/selected/submission_en_dev.zip').exists())
            # Changing only cached test predictions cannot change selection.
            np.savez(baseline/'selection_probabilities.npz',validation=good,test=np.ones((5,14)))
            self.assertEqual(training.main(),0)
            again=json.loads(Path('models/selected/reports/transformer_results.json').read_text())
            self.assertEqual(again['selected'],report['selected'])
            fit.assert_not_called()
            infer.assert_not_called()


if __name__=='__main__':
    unittest.main()
