"""Verify exact thresholds, article-level calibration and full fine-tuning."""
import importlib.util
import unittest
import numpy as np
from framing.common import LABELS
from framing.metrics import calibrate,calibrate_exact
from framing.optimization import micro,optimize_robust,calibration_splits


class CalibrationTests(unittest.TestCase):
    def test_audit_retains_valid_no_frame_rows_and_original_fixed_split(self):
        from pathlib import Path
        import json
        from framing.audit import audit
        from framing.common import load_rows
        from framing.split import make_split
        data=Path('data/english')
        original=(data/'train.jsonl').read_bytes()
        rows=load_rows(data/'train.jsonl')
        report=audit(data)
        self.assertEqual(report['valid_no_frame_rows'],sum(not r['labels'] for r in rows))
        self.assertEqual(report['invalid_rows_removed'],0)
        self.assertEqual(original,(data/'train.jsonl').read_bytes())
        self.assertEqual(make_split(rows),json.loads((data/'split.json').read_text()))

    def test_exact_threshold_matches_brute_force_with_ties_and_none(self):
        rng=np.random.default_rng(19)
        for positives in [0.,.12,1.]:
            y=(rng.random((24,14))<positives).astype(np.int8)
            p=np.round(rng.random(y.shape),1)
            selected,_=calibrate_exact(y,p)
            brute=max(micro(y,p>=t) for t in np.r_[np.unique(p),1.000001])
            self.assertAlmostEqual(selected['micro_f1'],brute)
            self.assertGreaterEqual(selected['micro_f1']+1e-12,calibrate(y,p)[0]['micro_f1'])

    def test_grouped_calibration_keeps_articles_together_and_prefers_simple_policy(self):
        groups=np.repeat(np.arange(8),6)
        y=np.zeros((len(groups),14),dtype=np.int8)
        y[np.arange(len(groups)),groups%3]=1
        p=np.where(y,.8,.2)
        for train,heldout in calibration_splits(groups):
            self.assertFalse(set(groups[train])&set(groups[heldout]))
        recipe,trials=optimize_robust(y,p,groups)
        self.assertEqual(recipe['micro_f1'],1.)
        self.assertEqual(recipe['calibration_strategy'],'global')
        self.assertEqual(recipe['selection_basis'],'article_grouped_calibration_cv')
        self.assertEqual(len(trials),4)


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('transformers'),
                     'GPU training dependencies are not installed')
class TrainingControlTests(unittest.TestCase):
    def test_full_finetuning_saves_input_style_and_updates_embedding_weights(self):
        from contextlib import ExitStack,redirect_stdout
        import io
        from pathlib import Path
        import tempfile
        from unittest.mock import patch
        import torch
        from transformers import DebertaV2Config,DebertaV2ForSequenceClassification
        import framing.train_experiments as training
        class Tokenizer:
            def encode(self,text,**kwargs):
                return [1+len(word)%30 for word in text.split()]
            def num_special_tokens_to_add(self,pair=False):
                return 3 if pair else 2
            def prepare_for_model(self,ids,pair_ids=None,**kwargs):
                ids=[1]+ids+[2]+(pair_ids+[2] if pair_ids else [])
                return dict(input_ids=ids,attention_mask=[1]*len(ids))
            def pad(self,features,**kwargs):
                length=max(len(f['input_ids']) for f in features)
                return {key:torch.tensor([f[key]+[0]*(length-len(f[key])) for f in features]) for key in features[0]}
            def save_pretrained(self,path):
                pass
        initial=[]
        def model_factory(*args,**kwargs):
            model=DebertaV2ForSequenceClassification(DebertaV2Config(vocab_size=32,hidden_size=16,
                intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_labels=14,
                max_position_embeddings=64,problem_type='multi_label_classification'))
            initial.append(model.get_input_embeddings().weight.detach().clone())
            return model
        rows=[dict(text=f'Paragraph number {i}',title='Title',article_hash=str(i),labels=[LABELS[i%14]]) for i in range(20)]
        config=training.configurations('h100',64)[0]
        config['epochs']=1
        with tempfile.TemporaryDirectory() as tmp,ExitStack() as stack:
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.object(training.AutoTokenizer,'from_pretrained',return_value=Tokenizer()))
            stack.enter_context(patch.object(training.AutoModelForSequenceClassification,'from_pretrained',side_effect=model_factory))
            stack.enter_context(patch.object(torch.nn.Module,'cuda',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(torch.Tensor,'cuda',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(training,'precision_dtype',return_value=torch.float32))
            stack.enter_context(patch.object(torch.cuda,'reset_peak_memory_stats'))
            stack.enter_context(patch.object(torch.cuda,'max_memory_allocated',return_value=0))
            directory=Path(tmp)
            training.fit(config,rows,rows[:8],directory,2,None,1)
            restored=DebertaV2ForSequenceClassification.from_pretrained(training.best_path(directory),local_files_only=True)
            self.assertEqual(restored.config.framing_input_style,'paragraph_v5')
            self.assertFalse(restored.config.framing_use_title)
            self.assertGreater(float((restored.get_input_embeddings().weight.detach()-initial[0]).abs().sum()),0.)

    def test_h100_profile_uses_plain_bce_and_fully_trainable_models(self):
        from framing.train_experiments import configurations
        configs=configurations('h100',512)
        self.assertEqual(len(configs),6)
        self.assertTrue(all(c['loss']=='bce' and not c['freeze_embeddings'] for c in configs))
        self.assertTrue(all(c['head_lr_multiplier']==1. and c['robust_validation'] for c in configs))
        self.assertEqual(len({c['name'] for c in configs}),6)

    def test_unfrozen_deberta_embeddings_receive_finite_gradients(self):
        import torch
        from transformers import DebertaV2Config,DebertaV2ForSequenceClassification
        from framing.training_checks import configure_memory_saving_training
        model=DebertaV2ForSequenceClassification(DebertaV2Config(vocab_size=32,hidden_size=16,
            intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_labels=14,
            max_position_embeddings=32,problem_type='multi_label_classification'))
        configure_memory_saving_training(model,freeze_embeddings=False,gradient_checkpointing=False)
        logits=model(input_ids=torch.randint(1,32,(2,8)),attention_mask=torch.ones(2,8)).logits
        torch.nn.functional.binary_cross_entropy_with_logits(logits,torch.zeros(2,14)).backward()
        grad=model.get_input_embeddings().weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(float(grad.abs().sum()),0.)

    def test_paragraph_only_inputs_use_single_sequence_and_keep_no_frame_targets(self):
        from framing.tokenization import ParagraphInputs
        class Tokenizer:
            def encode(self,text,**kwargs):
                return list(range(1,len(text.split())+1))
            def num_special_tokens_to_add(self,pair=False):
                return 3 if pair else 2
            def prepare_for_model(self,ids,pair_ids=None,**kwargs):
                return dict(input_ids=[0]+ids+[0]+(pair_ids+[0] if pair_ids else []),pair_used=pair_ids is not None)
        rows=[dict(text='one two three four five six seven eight',title='Title words',labels=[])]
        data=ParagraphInputs(rows,Tokenizer(),8,False)
        self.assertFalse(data.inputs[0]['pair_used'])
        self.assertEqual(len(data.inputs[0]['input_ids']),8)
        self.assertEqual(data.truncated_count,1)
        self.assertEqual(data.y.sum(),0)
        self.assertIn(8,data.inputs[0]['input_ids'])


if __name__=='__main__':
    unittest.main()
