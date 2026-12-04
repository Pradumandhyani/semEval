"""Offline regression tests for losses, selection and interrupted training."""
import importlib.util
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from framing.common import LABELS
from framing.metrics import score
from framing.optimization import optimize, apply, select_ensemble


class OptimizationTests(unittest.TestCase):
    def test_rejects_misaligned_or_invalid_probabilities(self):
        y=np.zeros((20,14),dtype=int)
        for p in [np.zeros((19,14)),np.full((20,14),np.nan),np.full((20,14),1.1)]:
            with self.assertRaises(ValueError):
                optimize(y,p)

    def test_selection_rejects_harmful_ensemble_members(self):
        rng=np.random.default_rng(17)
        y=(rng.random((60,14))<.15).astype(int)
        good=np.where(y,.8,.1)
        bad=1-good
        selected,_=select_ensemble(y,{'good':good,'bad':bad})
        self.assertEqual(selected['members'],['good'])
        np.testing.assert_array_equal(apply(good,selected),y)
        self.assertEqual(score(y,y)['exact_match_accuracy'],1.)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'GPU training dependencies are not installed')
class TrainingTests(unittest.TestCase):
    def test_hardware_precision_and_memory_batch_selection(self):
        import torch
        from framing.gpu_support import precision_dtype,choose_batch
        with patch.object(torch.cuda,'is_bf16_supported',return_value=True):
            self.assertEqual(precision_dtype(),torch.bfloat16)
        with patch.object(torch.cuda,'is_bf16_supported',return_value=False):
            with patch.object(torch.cuda,'get_device_capability',return_value=(7,5)):
                self.assertEqual(precision_dtype(),torch.float16)
            with patch.object(torch.cuda,'get_device_capability',return_value=(6,0)):
                self.assertEqual(precision_dtype(),torch.float32)
        self.assertEqual(choose_batch('microsoft/deberta-v3-large',512,16),1)
        self.assertGreater(choose_batch('microsoft/deberta-v3-base',256,40),1)

    def test_all_losses_have_finite_gradients(self):
        import torch
        from framing.gpu_support import classification_loss,positive_weights
        torch.manual_seed(4)
        y=(torch.rand(6,14)<.2).float()
        for kind in ['bce','weighted_bce','focal','asl','class_balanced']:
            logits=(torch.randn(6,14)*12).requires_grad_()
            loss=classification_loss(logits,y,kind,torch.full((14,),2.),y.sum(axis=0))
            loss.backward()
            self.assertTrue(torch.isfinite(loss),kind)
            self.assertTrue(torch.isfinite(logits.grad).all(),kind)
        self.assertLessEqual(positive_weights(y.numpy()).max(),2.)

    def test_random_state_round_trips_with_restricted_loader(self):
        import torch
        from framing.gpu_support import rng_state,restore_rng,atomic_save
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'state.pt'
            atomic_save(rng_state(),path)
            expected=(random.random(),np.random.rand(),torch.rand(4))
            restore_rng(torch.load(path,weights_only=True))
            actual=(random.random(),np.random.rand(),torch.rand(4))
            self.assertEqual(actual[:2],expected[:2])
            torch.testing.assert_close(actual[2],expected[2])

    def test_saved_prediction_import_and_comparison(self):
        from framing.train_experiments import import_existing,comparison,configurations
        from framing.common import dump_json
        rows=[dict(labels=[LABELS[i%14]]) for i in range(30)]
        from framing.metrics import encode
        y=encode(rows)
        config=configurations('balanced',256)[0]
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/'base_bce'
            dump_json(run/'recipe.json',dict(version=3,config=config,data_fingerprint='test',labels=LABELS))
            dump_json(run/'complete.json',dict(seconds=1))
            dump_json(run/'best_epoch.json',dict(epoch=1,checkpoint='epoch_1'))
            dump_json(run/'epoch_1/config.json',dict(id2label=dict(enumerate(LABELS))))
            np.save(run/'validation.npy',np.where(y,.8,.1))
            records,probabilities=import_existing([root],'test',rows)
            self.assertEqual(len(records),1)
            comparison(records,probabilities,y,root,.3)
            self.assertTrue((root/'experiment_comparison.csv').exists())
            records,_=import_existing([root],'wrong_data',rows)
            self.assertFalse(records)

    def test_complete_pipeline_packages_and_reuses_a_finished_run(self):
        import os
        import torch
        from types import SimpleNamespace
        from contextlib import ExitStack
        import framing.train_experiments as training
        from framing.common import dump_json,dump_rows,read_tsv
        config=training.configurations('balanced',64)[0]
        rows=[dict(doc_id=f'EN_{i}.txt',start=0,end=5,text='Hello',title='Title',
                   article_hash=str(i),labels=[LABELS[i%14]]) for i in range(30)]
        dev=[dict(doc_id='EN_dev.txt',start=0,end=5,text='Hello',title='Title',labels=[])]
        def fit(config,train,val,directory,*a,**kw):
            dump_json(directory/'complete.json',dict(seconds=1))
            dump_json(directory/'best_epoch.json',dict(epoch=1,checkpoint='epoch_1'))
            dump_json(directory/'epoch_1/config.json',dict(id2label=dict(enumerate(LABELS))))
            np.save(directory/'validation.npy',np.full((len(val),14),.2))
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            old_cwd=Path.cwd()
            os.chdir(tmp)
            stack.callback(os.chdir,old_cwd)
            dump_rows('data/english/train.jsonl',rows)
            dump_rows('data/english/dev.jsonl',dev)
            dump_json('data/english/split.json',dict(train=list(range(20)),validation=list(range(20,25)),test=list(range(25,30))))
            Path('data/english/dev-target.tsv').write_text('EN_dev.txt\t0\t5\n',encoding='utf-8')
            stack.enter_context(patch.object(training.torch.cuda,'is_available',return_value=True))
            stack.enter_context(patch.object(training.torch.cuda,'get_device_name',return_value='Mock GPU'))
            stack.enter_context(patch.object(training.torch.cuda,'get_device_properties',return_value=SimpleNamespace(total_memory=16*2**30)))
            stack.enter_context(patch.object(training,'precision_dtype',return_value=torch.float32))
            stack.enter_context(patch.object(training,'configurations',return_value=[config]))
            fit_mock=stack.enter_context(patch.object(training,'fit',side_effect=fit))
            stack.enter_context(patch.object(training,'predict_checkpoint',side_effect=lambda path,rows,*a:np.full((len(rows),14),.2)))
            stack.enter_context(patch('sys.argv',['training','--out','models/test','--max-length','64','--no-refit']))
            self.assertEqual(training.main(),0)
            self.assertEqual(fit_mock.call_count,1)
            report=json.loads(Path('models/test/reports/transformer_results.json').read_text())
            self.assertIn('exact_match_accuracy',report['heldout_test'])
            self.assertEqual(len(read_tsv('outputs/gpu_v3/subtask_1_best_prediction.txt')),1)
            self.assertEqual(training.main(),0)
            self.assertEqual(fit_mock.call_count,1)

    def test_interrupted_fit_matches_uninterrupted_weights(self):
        import torch
        from types import SimpleNamespace
        from contextlib import ExitStack
        import framing.train_experiments as training
        from framing.gpu_support import BudgetExpired

        class Tokenizer:
            def encode(self,text,**kwargs):
                return [1+ord(c)%12 for c in text[:8]]
            def num_special_tokens_to_add(self,**kwargs):
                return 2
            def prepare_for_model(self,ids,pair_ids,**kwargs):
                ids=([1]+ids+pair_ids+[2])[:24]
                return dict(input_ids=ids,attention_mask=[1]*len(ids))
            def pad(self,features,**kwargs):
                length=max(len(x['input_ids']) for x in features)
                return {k:torch.tensor([f[k]+[0]*(length-len(f[k])) for f in features]) for k in features[0]}
            def save_pretrained(self,path):
                pass

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embedding=torch.nn.Embedding(16,8)
                self.dropout=torch.nn.Dropout(.2)
                self.classifier=torch.nn.Linear(8,14)
            def forward(self,input_ids,attention_mask):
                x=(self.embedding(input_ids)*attention_mask.unsqueeze(-1)).sum(dim=1)/attention_mask.sum(dim=1,keepdim=True)
                return SimpleNamespace(logits=self.classifier(self.dropout(x)))
            def save_pretrained(self,path,**kwargs):
                Path(path).mkdir(parents=True,exist_ok=True)
                torch.save(self.state_dict(),Path(path)/'model.pt')

        rows=[dict(text=f'Paragraph {i}',title='Title',labels=[LABELS[i%14]]) for i in range(20)]
        config=training.configurations('balanced',64)[0]
        config['epochs']=2
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(patch.object(training.AutoTokenizer,'from_pretrained',return_value=Tokenizer()))
            stack.enter_context(patch.object(training.AutoModelForSequenceClassification,'from_pretrained',side_effect=lambda *a,**kw:Model()))
            stack.enter_context(patch.object(training,'configure_memory_saving_training',side_effect=lambda model,**kw:model))
            stack.enter_context(patch.object(torch.nn.Module,'cuda',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(training,'precision_dtype',return_value=torch.float32))
            stack.enter_context(patch.object(torch.cuda,'reset_peak_memory_stats'))
            stack.enter_context(patch.object(torch.cuda,'max_memory_allocated',return_value=0))
            # Only the positive-weight allocation is device-specific here.
            real_tensor=torch.tensor
            def tensor(*a,**kw):
                kw.pop('device',None)
                return real_tensor(*a,**kw)
            stack.enter_context(patch.object(training.torch,'tensor',side_effect=tensor))
            full,resumed=Path(tmp)/'full',Path(tmp)/'resumed'
            training.fit(config,rows,rows[:6],full,2,None,1)
            with self.assertRaises(BudgetExpired):
                training.fit(config,rows,rows[:6],resumed,2,-1,1)
            training.fit(config,rows,rows[:6],resumed,2,None,1)
            a=torch.load(full/'resume.pt',weights_only=True)
            b=torch.load(resumed/'resume.pt',weights_only=True)
            self.assertEqual(a['global_step'],b['global_step'])
            for name in a['model']:
                torch.testing.assert_close(a['model'][name],b['model'][name],rtol=0,atol=0)
            self.assertEqual(len(b['history']),2)


if __name__=='__main__':
    unittest.main()
