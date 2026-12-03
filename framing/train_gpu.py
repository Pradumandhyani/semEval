"""Repeated supervised DeBERTa fine-tuning, validation selection and full refit.

Run on a CUDA GPU. No development labels are loaded by this program.
"""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from .common import LABELS, load_rows, dump_json, write_predictions, validate_and_zip
from .metrics import encode, score, calibrate, per_label
from .training_checks import configure_memory_saving_training


PROFILES = {
    'balanced': [
        dict(name='base_bce_s42', model='microsoft/deberta-v3-base', seed=42, lr=2e-5, epochs=7, batch=2, pos_weight_power=0.0),
        dict(name='base_weighted_s123', model='microsoft/deberta-v3-base', seed=123, lr=2e-5, epochs=7, batch=2, pos_weight_power=0.5),
    ],
    'competition': [
        dict(name='base_bce_s42', model='microsoft/deberta-v3-base', seed=42, lr=2e-5, epochs=7, batch=2, pos_weight_power=0.0),
        dict(name='base_weighted_s123', model='microsoft/deberta-v3-base', seed=123, lr=2e-5, epochs=7, batch=2, pos_weight_power=0.5),
        dict(name='large_weighted_s2027', model='microsoft/deberta-v3-large', seed=2027, lr=1e-5, epochs=6, batch=1, pos_weight_power=0.5),
    ],
    'quick': [
        dict(name='small_s42', model='microsoft/deberta-v3-small', seed=42, lr=3e-5, epochs=5, batch=8),
        dict(name='small_s123', model='microsoft/deberta-v3-small', seed=123, lr=2e-5, epochs=5, batch=8),
    ],
}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Paragraphs(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.y = encode(rows)
        self.inputs = []
        for row in rows:
            paragraph = tokenizer.encode(row['text'], add_special_tokens=False)
            title = tokenizer.encode(row['title'], add_special_tokens=False)[:32]
            if row['text'].strip() == row['title'].strip():
                title = []
            budget = max_length - len(title) - tokenizer.num_special_tokens_to_add(pair=True)
            if len(paragraph) > budget:
                head = int(budget * 0.75)
                paragraph = paragraph[:head] + paragraph[-(budget-head):]
            self.inputs.append(tokenizer.prepare_for_model(paragraph, pair_ids=title,
                                                          truncation=False, return_attention_mask=True))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, index):
        return self.inputs[index], self.y[index]


class Collate:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        x, y = zip(*features)
        batch = self.tokenizer.pad(list(x), padding=True, pad_to_multiple_of=8, return_tensors='pt')
        return batch, torch.tensor(np.asarray(y), dtype=torch.float32)


def loader(dataset, tokenizer, batch, shuffle=False, seed=42):
    return DataLoader(dataset,batch_size=batch,shuffle=shuffle,num_workers=0,
                      pin_memory=True,collate_fn=Collate(tokenizer),
                      generator=torch.Generator().manual_seed(seed))


def load_model(name):
    return AutoModelForSequenceClassification.from_pretrained(
        name,num_labels=len(LABELS),problem_type='multi_label_classification',
        id2label=dict(enumerate(LABELS)),label2id={v:k for k,v in enumerate(LABELS)},
        trust_remote_code=False).cuda()


@torch.inference_mode()
def infer(model, batches):
    model.eval()
    result=[]
    for x, _ in batches:
        with torch.autocast('cuda',dtype=torch.float16):
            logits=model(**{k:v.cuda(non_blocking=True) for k,v in x.items()}).logits
        result.append(logits.float().sigmoid().cpu().numpy())
    return np.concatenate(result)


def fit(config, train_rows, val_rows, directory, max_length, fixed_epochs=None):
    directory.mkdir(parents=True,exist_ok=True)
    seed_all(config['seed'])
    tokenizer=AutoTokenizer.from_pretrained(config['model'],use_fast=False,trust_remote_code=False)
    train_data=Paragraphs(train_rows,tokenizer,max_length)
    val_data=Paragraphs(val_rows,tokenizer,max_length) if val_rows else None
    model=load_model(config['model'])
    # The vocabulary embedding is the largest parameter block. Keeping its
    # pretrained representation fixed saves optimizer memory on a free T4.
    configure_memory_saving_training(model)
    no_decay=lambda name: any(s in name for s in ['bias','LayerNorm','layer_norm'])
    head=lambda name: name.startswith(('classifier.', 'pooler.'))
    optimizer=torch.optim.AdamW([
        dict(params=[p for n,p in model.named_parameters() if p.requires_grad and head(n)==is_head and no_decay(n)==is_no_decay],
             weight_decay=0.0 if is_no_decay else 0.01,lr=config['lr']*(5 if is_head else 1))
        for is_head in [False,True] for is_no_decay in [False,True]
    ],lr=config['lr'],foreach=False)
    batch_size=config['batch']
    accumulation=max(1,16//batch_size)
    epochs=fixed_epochs or config['epochs']
    batches=loader(train_data,tokenizer,batch_size,True,config['seed'])
    updates=math.ceil(len(batches)/accumulation)*epochs
    scheduler=get_cosine_schedule_with_warmup(optimizer,max(1,int(0.1*updates)),updates)
    scaler=torch.amp.GradScaler('cuda')
    positives=encode(train_rows).sum(axis=0)
    weight=np.minimum(((len(train_rows)-positives)/np.maximum(positives,1))**config.get('pos_weight_power',0.0),3.0)
    pos_weight=torch.tensor(weight,dtype=torch.float32,device='cuda')
    best=-1.0
    history=[]
    stale=0
    started=time.monotonic()
    first_epoch=1
    resume_path=directory/'resume.pt'
    if resume_path.exists():
        # This checkpoint is created by this project and contains only tensors
        # and primitive state, so the restricted weights-only loader suffices.
        checkpoint=torch.load(resume_path,map_location='cpu',weights_only=True)
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        scaler.load_state_dict(checkpoint['scaler'])
        history=checkpoint['history']
        best=checkpoint['best']
        stale=checkpoint['stale']
        first_epoch=checkpoint['epoch']+1
        del checkpoint
        print(f"RESUMING {config['name']} at epoch {first_epoch}",flush=True)
    for epoch in range(first_epoch,epochs+1):
        seed_all(config['seed']+epoch)
        batches=loader(train_data,tokenizer,batch_size,True,config['seed']+epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum=0.0
        for step,(x,y) in enumerate(batches):
            # Account for a partial final accumulation window.
            window=min(accumulation,len(batches)-(step//accumulation)*accumulation)
            with torch.autocast('cuda',dtype=torch.float16):
                logits=model(**{k:v.cuda(non_blocking=True) for k,v in x.items()}).logits
                loss=torch.nn.functional.binary_cross_entropy_with_logits(logits.float(),y.cuda(),pos_weight=pos_weight)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            scaler.scale(loss/window).backward()
            loss_sum+=loss.item()
            if (step+1)%accumulation==0 or step+1==len(batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                old_scale=scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale()>=old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step+1)%50==0:
                print(json.dumps(dict(run=config['name'],epoch=epoch,step=step+1,
                                      steps=len(batches),loss=loss_sum/(step+1))),flush=True)
        row=dict(epoch=epoch,loss=loss_sum/len(batches),elapsed_seconds=time.monotonic()-started)
        if val_data is not None:
            probabilities=infer(model,loader(val_data,tokenizer,batch_size*2))
            calibrated,_=calibrate(encode(val_rows),probabilities)
            row.update(calibrated)
            if calibrated['micro_f1']>best:
                best=calibrated['micro_f1']
                stale=0
                model.save_pretrained(directory/'best',safe_serialization=True)
                tokenizer.save_pretrained(directory/'best')
                np.save(directory/'validation.npy',probabilities)
                dump_json(directory/'best_epoch.json',row)
            else:
                stale+=1
        history.append(row)
        dump_json(directory/'history.json',history)
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
                        history=history,best=best,stale=stale,epoch=epoch),directory/'resume.pt.tmp')
        os.replace(directory/'resume.pt.tmp',resume_path)
        print(json.dumps(dict(run=config['name'],**row)),flush=True)
        if val_data is not None and stale>=2 and epoch>=4:
            break
    if val_data is None:
        model.save_pretrained(directory/'best',safe_serialization=True)
        tokenizer.save_pretrained(directory/'best')
    dump_json(directory/'complete.json',dict(config=config,epochs_ran=len(history),seconds=time.monotonic()-started,
                                           frozen_embeddings=True,pos_weight=weight.tolist()))
    # Completed best weights are retained; epoch-resume state is no longer needed.
    resume_path.unlink(missing_ok=True)
    del model,optimizer,scheduler,scaler
    gc.collect()
    torch.cuda.empty_cache()


def predict_checkpoint(directory,rows,max_length,batch):
    tokenizer=AutoTokenizer.from_pretrained(directory,use_fast=False,trust_remote_code=False)
    model=AutoModelForSequenceClassification.from_pretrained(directory,trust_remote_code=False).cuda()
    probabilities=infer(model,loader(Paragraphs(rows,tokenizer,max_length),tokenizer,batch))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return probabilities


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data',type=Path,default=Path('data/english'))
    parser.add_argument('--out',type=Path,default=Path('models/deberta_v2'))
    parser.add_argument('--profile',choices=PROFILES,default='balanced')
    parser.add_argument('--max-length',type=int,default=256)
    args=parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required. Select a T4 GPU in Colab Runtime > Change runtime type.')
    torch.set_num_threads(min(2,os.cpu_count() or 1))
    if args.max_length < 64 or args.max_length > 512:
        raise ValueError('--max-length must be between 64 and 512')
    rows=load_rows(args.data/'train.jsonl')
    dev=load_rows(args.data/'dev.jsonl')
    split=json.loads((args.data/'split.json').read_text())
    train,val,test=([rows[i] for i in split[name]] for name in ['train','validation','test'])
    configs=PROFILES[args.profile]
    fingerprint=hashlib.sha256((args.data/'train.jsonl').read_bytes()+(args.data/'split.json').read_bytes()).hexdigest()
    def validate_recipe(directory,config,epochs=None):
        recipe=dict(version=2,config=config,max_length=args.max_length,data_fingerprint=fingerprint,
                    labels=LABELS,refit_epochs=epochs)
        path=directory/'recipe.json'
        if path.exists() and json.loads(path.read_text())!=recipe:
            raise ValueError(f'Checkpoint recipe changed at {directory}. Choose a new --out directory.')
        dump_json(path,recipe)
    environment=dict(torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
                     memory_gb=torch.cuda.get_device_properties(0).total_memory/2**30,
                     profile=args.profile,configs=configs,max_length=args.max_length)
    dump_json('reports/gpu_environment.json',environment)
    print(json.dumps(environment),flush=True)
    candidates=[]
    predictions={}
    for config in configs:
        directory=args.out/config['name']
        validate_recipe(directory,config)
        if not (directory/'complete.json').exists():
            fit(config,train,val,directory,args.max_length)
        probabilities=np.load(directory/'validation.npy')
        calibrated,_=calibrate(encode(val),probabilities)
        predictions[config['name']]=probabilities
        candidates.append(dict(members=[config['name']],**calibrated))
        # A valid intermediate candidate is available even if a later GPU quota
        # interruption prevents the full experiment suite/refit from completing.
        candidate_probabilities=predict_checkpoint(directory/'best',dev,args.max_length,config['batch'])
        candidate_labels=[[LABELS[j] for j in np.flatnonzero(row>=calibrated['threshold'])] for row in candidate_probabilities]
        candidate_file=Path('outputs/candidates')/config['name']/'subtask_1_best_prediction.txt'
        write_predictions(candidate_file,dev,candidate_labels)
        package=validate_and_zip(candidate_file,args.data/'dev-target.tsv',f"outputs/candidates/{config['name']}.zip")
        dump_json(f"reports/candidate_{config['name']}.json",dict(**package,validation=calibrated,
                  training_scope='Train partition only; provisional before full-data refit'))
        print('CANDIDATE_READY '+json.dumps(package),flush=True)
    ranked=sorted(candidates,key=lambda x:x['micro_f1'],reverse=True)
    for members in [list(predictions),[x['members'][0] for x in ranked[:2]]]:
        if len(members)>1 and not any(c['members']==members for c in candidates):
            average=np.mean([predictions[m] for m in members],axis=0)
            calibrated,_=calibrate(encode(val),average)
            candidates.append(dict(members=members,**calibrated))
    selected=max(candidates,key=lambda x:(x['micro_f1'],-len(x['members'])))
    dump_json('reports/transformer_selection.json',dict(candidates=candidates,selected=selected))
    # The untouched local test is evaluated only for the validation-selected system.
    test_probabilities=[]
    for config in configs:
        if config['name'] in selected['members']:
            p=predict_checkpoint(args.out/config['name']/'best',test,args.max_length,config['batch'])
            test_probabilities.append(p)
    p=np.mean(test_probabilities,axis=0)
    predicted=p>=selected['threshold']
    test_scores=score(encode(test),predicted)
    test_scores['exact_match_accuracy']=float(np.mean(np.all(encode(test)==predicted,axis=1)))
    report=dict(selected=selected,heldout_test=test_scores,
                per_label=per_label(encode(test),predicted),
                note='Local test is article-disjoint, never used for model/threshold selection. This is not a Codabench score.')
    dump_json('reports/transformer_results.json',report)
    write_predictions('reports/transformer_test_predictions.tsv',test,
                      [[LABELS[j] for j in np.flatnonzero(row)] for row in predicted])
    write_predictions('reports/transformer_test_gold.tsv',test,[r['labels'] for r in test])
    print(json.dumps(report),flush=True)
    # Refit selected recipes on ALL allowed training paragraphs, for the
    # validation-selected number of epochs. Do not train repeatedly on dev data.
    dev_probabilities=[]
    model_paths=[]
    for config in configs:
        if config['name'] not in selected['members']:
            continue
        directory=args.out/'final'/config['name']
        epoch=json.loads((args.out/config['name']/'best_epoch.json').read_text())['epoch']
        validate_recipe(directory,config,epoch)
        if not (directory/'complete.json').exists():
            fit(config,rows,[],directory,args.max_length,fixed_epochs=epoch)
        probabilities=predict_checkpoint(directory/'best',dev,args.max_length,config['batch'])
        np.save(directory/'dev_probabilities.npy',probabilities)
        dev_probabilities.append(probabilities)
        model_paths.append(str(directory/'best'))
    p=np.mean(dev_probabilities,axis=0)
    predictions_list=[[LABELS[j] for j in np.flatnonzero(row>=selected['threshold'])] for row in p]
    destination=Path('outputs/subtask_1_best_prediction.txt')
    write_predictions(destination,dev,predictions_list)
    package=validate_and_zip(destination,args.data/'dev-target.tsv','outputs/submission_en_dev.zip')
    dump_json('reports/final_submission.json',dict(**package,selected=selected,models=model_paths))
    dump_json(args.out/'inference.json',dict(models=model_paths,threshold=selected['threshold'],
                                           labels=LABELS,max_length=args.max_length,batch_size=1))
    print('TRAINING_COMPLETE '+json.dumps(package),flush=True)


if __name__=='__main__':
    main()
