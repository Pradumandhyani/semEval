"""Budgeted GPU experiments with validation-only selection and resumable steps.

New runs live in gpu_v3 directories; legacy DeBERTa runs are never overwritten.
"""
import argparse
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup
from .common import LABELS, load_rows, dump_json, write_predictions, validate_and_zip
from .metrics import encode, score, per_label, calibrate
from .optimization import apply, optimize, optimize_robust,global_epoch_score,select_ensemble
from .gpu_support import (BudgetExpired, precision_dtype, choose_batch, positive_weights,
                          classification_loss, rng_state, restore_rng, atomic_save)
from .train_gpu import Paragraphs, loader, seed_all
from .training_checks import configure_memory_saving_training
from .candidates import load_baseline,baseline_probabilities,check_probabilities
from .split import article_group_ids
from .tokenization import ParagraphInputs


def configurations(profile, max_length):
    base = dict(model='microsoft/deberta-v3-base', seed=42, lr=1e-5, epochs=8,
                loss='bce', max_length=max_length, weight_decay=.01, warmup=.1, dropout=.1)
    def run(name, **changes):
        return dict(base, name=name, **changes)
    if profile=='h100':
        # Standard full fine-tuning is the control. Avoid combining several
        # losses/class weights/dropout schemes before establishing that control.
        full=dict(freeze_embeddings=False,head_lr_multiplier=1.,input_style='paragraph_v5',
                  use_title=False,robust_validation=True,gradient_checkpointing=False,patience=2)
        def experiment(name,**changes):
            recipe=dict(full)
            recipe.update(changes)
            return run(name,**recipe)
        return [experiment('full_base_bce_lr2e5',lr=2e-5),
                experiment('full_base_bce_title',lr=2e-5,use_title=True),
                experiment('full_base_bce_lr1e5',lr=1e-5),
                experiment('full_roberta_base_bce',model='FacebookAI/roberta-base',lr=2e-5),
                experiment('full_deberta_large_bce',model='microsoft/deberta-v3-large',lr=6e-6,
                           epochs=6,large=True,gradient_checkpointing=True),
                experiment('full_roberta_large_bce',model='FacebookAI/roberta-large',lr=1e-5,
                           epochs=6,large=True,gradient_checkpointing=True)]
    configs = [run('base_bce'), run('base_asl', loss='asl')]
    if profile in {'competition', 'research'}:
        configs += [run('base_weighted', loss='weighted_bce'), run('base_focal', loss='focal'),
                    run('base_class_balanced', loss='class_balanced'),
                    run('base_bce_lr2e5', lr=2e-5),
                    run('roberta_bce', model='FacebookAI/roberta-base')]
    if profile == 'research':
        configs += [run('base_bce_lr5e6', lr=5e-6), run('base_bce_lr3e5', lr=3e-5),
                    run('base_bce_long', max_length=512),
                    run('base_bce_regularized', weight_decay=.05, dropout=.2, warmup=.05),
                    run('large_asl', model='microsoft/deberta-v3-large', lr=5e-6, loss='asl', large=True),
                    run('roberta_large_bce', model='FacebookAI/roberta-large', lr=5e-6, large=True),
                    run('electra_large_bce', model='google/electra-large-discriminator', lr=5e-6, large=True)]
    if profile == 'quick':
        configs = [run('small_bce', model='microsoft/deberta-v3-small', epochs=4)]
    return configs


def cleanup():
    gc.collect()
    torch.cuda.empty_cache()


def experiment_batch(config):
    memory=torch.cuda.get_device_properties(0).total_memory/2**30
    if config.get('freeze_embeddings') is False and memory>=60:
        return 8 if 'large' in config['model'] else 16
    return choose_batch(config['model'],config['max_length'])


def autocast():
    dtype = precision_dtype()
    return torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32)


@torch.inference_mode()
def infer(model, batches):
    model.eval()
    probabilities, loss_sum, count = [], 0., 0
    for x, y in batches:
        with autocast():
            logits = model(**{k:v.cuda(non_blocking=True) for k,v in x.items()}).logits.float()
        if not torch.isfinite(logits).all():
            raise RuntimeError('Non-finite inference logits; use a fresh experiment directory and FP32')
        probabilities.append(logits.sigmoid().cpu().numpy())
        loss_sum += float(classification_loss(logits, y.cuda())) * len(y)
        count += len(y)
    return np.concatenate(probabilities), loss_sum/count


def best_path(directory):
    return directory/json.loads((directory/'best_epoch.json').read_text())['checkpoint']


def fit(config, train_rows, val_rows, directory, batch_size, deadline, checkpoint_steps, fixed_epochs=None):
    directory.mkdir(parents=True, exist_ok=True)
    seed_all(config['seed'])
    tokenizer = AutoTokenizer.from_pretrained(config['model'], use_fast=False, trust_remote_code=False)
    new_inputs=config.get('input_style')=='paragraph_v5'
    make_data=lambda rows:ParagraphInputs(rows,tokenizer,config['max_length'],config.get('use_title',False)) if new_inputs else Paragraphs(rows,tokenizer,config['max_length'])
    train_data=make_data(train_rows)
    token_lengths = train_data.original_lengths if new_inputs else [len(tokenizer.encode(r['text'],add_special_tokens=False)) for r in train_rows]
    dump_json(directory/'tokenization.json',dict(max_length=config['max_length'],
              paragraph_token_percentiles=np.percentile(token_lengths,[50,90,95,99,100]).tolist(),
              rows_at_token_limit=sum(len(x['input_ids'])>=config['max_length'] for x in train_data.inputs),
              truly_truncated_rows=train_data.truncated_count if new_inputs else None,
              policy='Paragraph only' if new_inputs and not config.get('use_title') else 'Paragraph plus short title; long paragraphs keep head/tail'))
    val_data = make_data(val_rows) if val_rows else None
    model = AutoModelForSequenceClassification.from_pretrained(
        config['model'], num_labels=len(LABELS), problem_type='multi_label_classification',
        id2label=dict(enumerate(LABELS)), label2id={v:k for k,v in enumerate(LABELS)},
        hidden_dropout_prob=config['dropout'], attention_probs_dropout_prob=config['dropout'],
        trust_remote_code=False).cuda()
    if new_inputs:
        model.config.framing_input_style='paragraph_v5'
        model.config.framing_use_title=config.get('use_title',False)
    configure_memory_saving_training(model,freeze_embeddings=config.get('freeze_embeddings',True),
                                    gradient_checkpointing=config.get('gradient_checkpointing',True))
    # A lower head multiplier and LR avoid the old aggressive 5x head updates.
    groups = []
    for is_head in [False, True]:
        for no_decay in [False, True]:
            params = [p for n,p in model.named_parameters() if p.requires_grad
                      and n.startswith(('classifier.', 'pooler.')) == is_head
                      and any(t in n for t in ['bias','LayerNorm','layer_norm']) == no_decay]
            if params:
                groups.append(dict(params=params, lr=config['lr']*(config.get('head_lr_multiplier',2) if is_head else 1),
                                   weight_decay=0 if no_decay else config['weight_decay']))
    optimizer = torch.optim.AdamW(groups, foreach=False)
    accumulation = max(1, math.ceil(16/batch_size))
    epochs = fixed_epochs or config['epochs']
    steps_per_epoch = math.ceil(len(train_data)/batch_size)
    updates_per_epoch = math.ceil(steps_per_epoch/accumulation)
    updates = epochs*updates_per_epoch
    scheduler = get_cosine_schedule_with_warmup(optimizer, max(1,int(config['warmup']*updates)), updates)
    scaler = torch.amp.GradScaler('cuda', enabled=precision_dtype()==torch.float16)
    y_train = encode(train_rows)
    weights = positive_weights(y_train) if config['loss']=='weighted_bce' else np.ones(len(LABELS),dtype=np.float32)
    pos_weight = torch.tensor(weights, device='cuda') if config['loss']=='weighted_bce' else None
    class_counts=y_train.sum(axis=0) if config['loss']=='class_balanced' else None
    history, best, stale = [], -1., 0
    first_epoch, first_step, global_step, elapsed = 1, 0, 0, 0.
    loss_sum, samples = 0., 0
    resume = directory/'resume.pt'
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        if state['batch_size'] != batch_size:
            raise ValueError('Resume batch size mismatch')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        history, best, stale = state['history'], state['best'], state['stale']
        first_epoch, first_step, global_step = state['epoch'], state['next_step'], state['global_step']
        loss_sum, samples, elapsed = state['loss_sum'], state['samples'], state['elapsed_seconds']
        restore_rng(state['rng'])
        del state
        print(f'RESUMING {config["name"]}: epoch {first_epoch}, micro-batch {first_step}', flush=True)
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    def save(epoch, next_step):
        atomic_save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                         scaler=scaler.state_dict(), history=history, best=best, stale=stale,
                         epoch=epoch, next_step=next_step, global_step=global_step, batch_size=batch_size,
                         rng=rng_state(), loss_sum=loss_sum, samples=samples,
                         elapsed_seconds=elapsed+time.monotonic()-started), resume)
    try:
        # A completed early-stopping epoch may have been saved just before a disconnect.
        epoch_range = [] if stale >= config.get('patience',3) and len(history) >= 4 else range(first_epoch, epochs+1)
        for epoch in epoch_range:
            batches = loader(train_data, tokenizer, batch_size, True, config['seed']+epoch)
            if first_step == 0:
                seed_all(config['seed']+epoch)
                loss_sum, samples = 0., 0
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for step, (x,y) in enumerate(batches):
                if step < first_step:
                    continue
                start = (step//accumulation)*accumulation*batch_size
                window_samples = min(accumulation*batch_size, len(train_data)-start)
                with autocast():
                    logits = model(**{k:v.cuda(non_blocking=True) for k,v in x.items()}).logits
                    loss = classification_loss(logits, y.cuda(), config['loss'], pos_weight, class_counts)
                if not torch.isfinite(loss):
                    raise RuntimeError('Non-finite training loss')
                # Sample-weighted accumulation handles short final micro-batches.
                scaler.scale(loss*(len(y)/window_samples)).backward()
                loss_sum += float(loss.detach())*len(y)
                samples += len(y)
                if (step+1)%accumulation == 0 or step+1 == len(batches):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                    global_step += 1
                    expired = deadline is not None and time.monotonic() >= deadline
                    if global_step%checkpoint_steps == 0 or expired:
                        save(epoch, step+1)
                    if expired:
                        raise BudgetExpired('Saved a step checkpoint at the time limit')
                if (step+1)%25 == 0:
                    print(json.dumps(dict(run=config['name'], epoch=epoch, step=step+1,
                                          steps=len(batches), training_loss=loss_sum/samples)), flush=True)
            first_step = 0
            row = dict(epoch=epoch, training_loss=loss_sum/samples,
                       elapsed_seconds=elapsed+time.monotonic()-started,
                       peak_gpu_memory_gb=torch.cuda.max_memory_allocated()/2**30)
            if val_data is not None:
                p, val_loss = infer(model, loader(val_data, tokenizer, batch_size))
                if config.get('robust_validation'):
                    calibrated=global_epoch_score(encode(val_rows),p,article_group_ids(val_rows))
                else:
                    calibrated, _ = calibrate(encode(val_rows), p)
                row.update(validation_loss=val_loss, **calibrated)
                improved = row['micro_f1'] > best + 1e-6
                stale = 0 if improved else stale+1
            else:
                improved = epoch == epochs
            if improved:
                best = row.get('micro_f1', 0.)
                checkpoint = f'epoch_{epoch}'
                model.save_pretrained(directory/checkpoint, safe_serialization=True)
                tokenizer.save_pretrained(directory/checkpoint)
                dump_json(directory/'best_epoch.json', dict(row, checkpoint=checkpoint))
                if val_data is not None:
                    np.save(directory/'validation.npy', p)
            history.append(row)
            dump_json(directory/'history.json', history)
            print(json.dumps(dict(run=config['name'], **row)), flush=True)
            loss_sum, samples = 0., 0
            save(epoch+1, 0)
            if val_data is not None and stale >= config.get('patience',3) and epoch >= 4:
                break
        dump_json(directory/'complete.json', dict(config=config, epochs_ran=len(history),
                  seconds=elapsed+time.monotonic()-started, batch_size=batch_size,
                  pos_weight=weights.tolist(), precision=str(precision_dtype()),
                  frozen_embeddings=config.get('freeze_embeddings',True),
                  peak_gpu_memory_gb=torch.cuda.max_memory_allocated()/2**30))
        # Retain resume.pt, including optimizer/scaler/random states, for recovery.
    finally:
        del model, optimizer, scheduler, scaler
        cleanup()


def predict_checkpoint(directory, rows, max_length, batch):
    tokenizer = AutoTokenizer.from_pretrained(directory, use_fast=False, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(directory, trust_remote_code=False).cuda()
    try:
        if [model.config.id2label[i] for i in range(len(LABELS))] != LABELS:
            raise ValueError('Checkpoint label order does not match dataset')
        dataset = (ParagraphInputs(rows,tokenizer,max_length,getattr(model.config,'framing_use_title',False))
                   if getattr(model.config,'framing_input_style',None)=='paragraph_v5' else Paragraphs(rows,tokenizer,max_length))
        while True:
            try:
                return infer(model, loader(dataset, tokenizer, batch))[0]
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch = max(1, batch//2)
                cleanup()
    finally:
        del model
        cleanup()


def validate_recipe(directory, config, fingerprint, fixed_epochs=None):
    recipe = dict(version=3, config=config, data_fingerprint=fingerprint, labels=LABELS, refit_epochs=fixed_epochs)
    path = directory/'recipe.json'
    if path.exists() and json.loads(path.read_text()) != recipe:
        raise ValueError(f'Incompatible checkpoint at {directory}. Select a new --out directory.')
    if not path.exists() and directory.exists() and any(directory.iterdir()):
        raise ValueError(f'Unidentified checkpoint at {directory}; refusing to overwrite it')
    dump_json(path, recipe)


def compatible_refit(record,fingerprint):
    """Find a completed full-data refit without using it for held-out scoring."""
    config=record['config']
    directory=record['directory'].parent/'final'/config.get('name',record['directory'].name)
    required=[directory/'recipe.json',directory/'complete.json',directory/'best_epoch.json']
    if not all(path.exists() for path in required):
        return None
    recipe=json.loads(required[0].read_text())
    epoch=json.loads((record['directory']/'best_epoch.json').read_text())['epoch']
    if (recipe.get('version')!=3 or recipe.get('data_fingerprint')!=fingerprint or recipe.get('labels')!=LABELS
            or recipe.get('config')!=config or recipe.get('refit_epochs')!=epoch):
        return None
    checkpoint=best_path(directory)
    return checkpoint if (checkpoint/'config.json').exists() else None


def import_existing(roots, fingerprint, val_rows):
    records, probabilities = {}, {}
    for root in roots:
        for path in sorted(root.glob('*/recipe.json')):
            directory = path.parent
            recipe = json.loads(path.read_text())
            if recipe.get('data_fingerprint') != fingerprint or recipe.get('labels') != LABELS:
                continue
            if not (directory/'complete.json').exists() or not (directory/'validation.npy').exists():
                continue
            version = recipe.get('version')
            checkpoint = directory/'best' if version == 2 else best_path(directory)
            if not (checkpoint/'config.json').exists():
                continue
            model_config = json.loads((checkpoint/'config.json').read_text())
            if [model_config.get('id2label', {}).get(str(i)) for i in range(len(LABELS))] != LABELS:
                continue
            p = np.load(directory/'validation.npy', allow_pickle=False)
            if p.shape != (len(val_rows),len(LABELS)) or not np.isfinite(p).all():
                continue
            name = recipe['config'].get('name',directory.name)
            if name in records:
                if records[name]['directory'].resolve()==directory.resolve():
                    continue
                name += '_'+hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:8]
            config = dict(recipe['config'])
            config['max_length'] = recipe.get('max_length', config.get('max_length',256))
            records[name] = dict(directory=directory, checkpoint=checkpoint, config=config)
            probabilities[name] = p
    return records, probabilities


def comparison(records, probabilities, y, report_dir, baseline_score,groups=None,fitter=None):
    rows = []
    for name, p in probabilities.items():
        selected, _ = fitter(p) if fitter is not None else (optimize_robust(y,p,groups) if groups is not None else optimize(y,p))
        directory = records[name]['directory']
        is_baseline=records[name].get('kind')=='baseline'
        epoch = {} if is_baseline else json.loads((directory/'best_epoch.json').read_text())
        complete = records[name]['summary'] if is_baseline else json.loads((directory/'complete.json').read_text())
        row = dict(name=name, loss=records[name]['config'].get('loss','legacy_bce'),
                   best_epoch=epoch.get('epoch'), training_loss=epoch.get('training_loss',epoch.get('loss')),
                   validation_loss=epoch.get('validation_loss'), seconds=complete.get('seconds'),
                   peak_gpu_memory_gb=complete.get('peak_gpu_memory_gb'),
                   improvement_over_baseline=(selected['micro_f1']-baseline_score if baseline_score is not None else None),
                   threshold=json.dumps(selected['threshold']),
                   **{k:v for k,v in selected.items() if k!='threshold' and isinstance(v,(float,int,str))})
        rows.append(row)
        dump_json(report_dir/(name+'_validation_metrics.json'), dict(selected=selected,
                  per_label=per_label(y,apply(p,selected))))
        plot_history(directory,report_dir/(name+'_training.svg'))
    if rows:
        with (report_dir/'experiment_comparison.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    dump_json(report_dir/'experiment_comparison.json', rows)


def plot_history(directory,destination=None):
    history_path = directory/'history.json'
    if not history_path.exists():
        return
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('Install requirements-gpu.txt to generate training curves.',flush=True)
        return
    history = json.loads(history_path.read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
    for key in ['training_loss','validation_loss']:
        values=[(row['epoch'],row[key]) for row in history if key in row]
        if values:
            x,y=zip(*values)
            axes[0].plot(x,y,marker='o',label=key)
    for key in ['micro_f1','macro_f1']:
        values=[(row['epoch'],row[key]) for row in history if key in row]
        if values:
            x,y=zip(*values)
            axes[1].plot(x,y,marker='o',label=key)
    for ax in axes:
        ax.set_xlabel('Epoch')
        ax.grid(alpha=.25)
        if ax.lines:
            ax.legend()
    axes[0].set_ylabel('Loss (training objective / validation BCE)')
    axes[1].set_ylabel('Validation F1 (official definition)')
    axes[1].set_ylim(0,1)
    fig.savefig(destination or directory/'training.svg')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('data/english'))
    parser.add_argument('--out', type=Path, default=Path('models/gpu_v3_256'))
    parser.add_argument('--profile', choices=['balanced','competition','research','quick','h100'], default='balanced')
    parser.add_argument('--max-length', type=int, default=256)
    parser.add_argument('--max-hours', type=float, default=6.)
    parser.add_argument('--checkpoint-steps', type=int, default=50)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--reuse-root', type=Path, action='append', default=[])
    parser.add_argument('--no-refit', action='store_true')
    parser.add_argument('--optimize-only', action='store_true')
    parser.add_argument('--select-only', action='store_true',help='Select from completed candidates; perform no training or refitting')
    parser.add_argument('--output-dir',type=Path,default=Path('outputs/gpu_v3'))
    parser.add_argument('--robust-calibration',action='store_true',help='Select calibration on separate validation article groups')
    args = parser.parse_args()
    if not 64 <= args.max_length <= 512 or args.max_hours <= 0 or args.checkpoint_steps < 1:
        parser.error('Use max-length 64..512, positive max-hours and checkpoint-steps')
    if args.batch_size is not None and args.batch_size not in [1,2,4,8,16]:
        parser.error('batch-size must be 1, 2, 4, 8, or 16')
    args.out.mkdir(parents=True, exist_ok=True)
    report_dir = args.out/'reports'
    report_dir.mkdir(exist_ok=True)
    rows = load_rows(args.data/'train.jsonl')
    dev = load_rows(args.data/'dev.jsonl')
    split = json.loads((args.data/'split.json').read_text())
    train,val,test = ([rows[i] for i in split[name]] for name in ['train','validation','test'])
    validation_groups=article_group_ids(val) if args.robust_calibration or args.profile=='h100' else None
    threshold_cache={}
    y_val=encode(val)
    def fit_thresholds(p):
        values=np.ascontiguousarray(p)
        key=(values.dtype.str,hashlib.sha256(values.tobytes()).digest())
        if key not in threshold_cache:
            threshold_cache[key]=(optimize_robust(y_val,p,validation_groups) if validation_groups is not None else optimize(y_val,p))
        return threshold_cache[key]
    fingerprint = hashlib.sha256((args.data/'train.jsonl').read_bytes()+(args.data/'split.json').read_bytes()).hexdigest()
    previous_roots=sorted({path for pattern in ['deberta_v2*','gpu_v3_*','h100_v5_*'] for path in Path('models').glob(pattern) if path.is_dir()})
    source_roots=args.reuse_root+previous_roots+[args.out]
    records, predictions = import_existing(source_roots, fingerprint, val)
    baseline_path = Path('reports/baseline_v3/baseline_results.json')
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    baseline_score = baseline.get('selected',{}).get('micro_f1')
    candidate=load_baseline(fingerprint,split)
    if candidate is not None:
        records['tfidf_baseline'],predictions['tfidf_baseline']=candidate
        calibrated,_=fit_thresholds(predictions['tfidf_baseline'])
        baseline_score=calibrated['micro_f1']
        print('OPTIMIZED_BASELINE_VALIDATION '+json.dumps(calibrated),flush=True)
    if predictions:
        selected,candidates = select_ensemble(y_val,predictions,validation_groups,fit_thresholds)
        dump_json(report_dir/'existing_prediction_optimization.json',dict(selected=selected,candidates=candidates))
        dump_json(report_dir/'selection_review_summary.json',dict(
            selected_members=selected['members'],weights=selected['weights'],
            validation_micro_f1=selected['micro_f1'],validation_macro_f1=selected['macro_f1'],
            selection_basis=selected.get('selection_basis','fitted_validation_thresholds'),
            inference_threshold=selected['threshold'],temperature=selected['temperature'],
            calibration_strategy=selected.get('calibration_strategy',selected['method']),
            full_validation_scores=selected.get('full_validation_scores'),
            optimized_baseline_validation_micro_f1=baseline_score,
            candidate_validation=[dict(members=c['members'],micro_f1=c['micro_f1'],macro_f1=c['macro_f1']) for c in candidates],
            scope='Validation only; no training or test evaluation in this review'))
    if args.optimize_only:
        comparison(records,predictions,y_val,report_dir,baseline_score,validation_groups,fit_thresholds)
        print('CPU optimization reports:',report_dir,flush=True)
        return
    if not args.select_only and not torch.cuda.is_available():
        raise RuntimeError('CUDA NVIDIA GPU is required. Install CUDA-enabled PyTorch in this Python environment.')
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    environment = dict(torch=str(torch.__version__),
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       memory_gb=torch.cuda.get_device_properties(0).total_memory/2**30 if torch.cuda.is_available() else 0,
                       precision=str(precision_dtype()) if torch.cuda.is_available() else 'cpu',
                       profile=args.profile, data_fingerprint=fingerprint)
    dump_json(report_dir/'gpu_environment.json',environment)
    print(json.dumps(environment),flush=True)
    deadline = time.monotonic()+args.max_hours*3600
    paused = False
    # Resume compatible interrupted v3 runs before starting fresh candidates.
    configs = [] if args.select_only else configurations(args.profile,args.max_length)
    configs.sort(key=lambda c: not (args.out/c['name']/'resume.pt').exists())
    for config in configs:
        runtime_path=args.out/(config['name']+'_runtime.json')
        runtime=json.loads(runtime_path.read_text()) if runtime_path.exists() else {}
        directory = args.out/runtime.get('directory',config['name'])
        # A new output root can reuse an exact completed recipe from --reuse-root.
        existing=next((r for r in records.values() if r.get('kind')!='baseline' and r['config']==config),None)
        if existing is not None:
            directory=existing['directory']
        validate_recipe(directory,config,fingerprint)
        if config.get('large') and not (directory/'complete.json').exists():
            best = max((fit_thresholds(p)[0]['micro_f1'] for name,p in predictions.items()
                        if records[name].get('kind')!='baseline'),default=0)
            if args.profile=='h100':
                justified=environment['memory_gb']>=40
            else:
                justified=baseline_score is not None and environment['memory_gb']>=22 and best>=baseline_score+.03
            if not justified:
                print('Skipping unjustified large model:',config['name'],flush=True)
                continue
        if not (directory/'complete.json').exists():
            if time.monotonic() >= deadline:
                paused=True
                break
            batch = runtime.get('batch_size') or args.batch_size or experiment_batch(config)
            resume_path = directory/'resume.pt'
            if resume_path.exists():
                saved = torch.load(resume_path,map_location='cpu',weights_only=True)
                batch = saved['batch_size']
                del saved
            while True:
                try:
                    fit(config,train,val,directory,batch,deadline,args.checkpoint_steps)
                    break
                except torch.cuda.OutOfMemoryError:
                    cleanup()
                    if batch == 1:
                        raise RuntimeError(f'OOM with micro-batch 1 at {directory}; this GPU cannot fit the model at this sequence length.')
                    batch=max(1,batch//2)
                    # A new attempt preserves the incompatible optimizer schedule
                    # and all prior weights instead of silently changing its batch.
                    directory=args.out/(config['name']+f'_mb{batch}')
                    validate_recipe(directory,config,fingerprint)
                    resume_path=directory/'resume.pt'
                    dump_json(runtime_path,dict(directory=directory.name,batch_size=batch))
                    print('OOM: preserving prior attempt; restarting at',directory,'with micro-batch',batch,flush=True)
                except BudgetExpired as error:
                    print('BUDGET_PAUSED:',error,flush=True)
                    paused=True
                    break
            if paused:
                break
        checkpoint=best_path(directory)
        p=np.load(directory/'validation.npy',allow_pickle=False)
        # Replace an imported copy of this same run rather than double-counting.
        duplicates=[n for n,r in records.items() if r['directory'].resolve()==directory.resolve()]
        for name in duplicates:
            records.pop(name)
            predictions.pop(name)
        records[config['name']]=dict(directory=directory,checkpoint=checkpoint,config=config)
        predictions[config['name']]=p
        thresholds,_=fit_thresholds(p)
        candidate_p=predict_checkpoint(checkpoint,dev,config['max_length'],1)
        candidate_file=args.output_dir/'candidates'/config['name']/'subtask_1_best_prediction.txt'
        labels=[[LABELS[j] for j in np.flatnonzero(row)] for row in apply(candidate_p,thresholds)]
        write_predictions(candidate_file,dev,labels)
        validate_and_zip(candidate_file,args.data/'dev-target.tsv',candidate_file.parent.with_suffix('.zip'))
        comparison(records,predictions,y_val,report_dir,baseline_score,validation_groups,fit_thresholds)
    if not predictions:
        dump_json(report_dir/'run_status.json',dict(status='paused',reason='No completed candidate yet; rerun to resume'))
        print('No candidate has completed. Rerun the same command to resume.',flush=True)
        return 75
    selected,candidates=select_ensemble(y_val,predictions,validation_groups,fit_thresholds)
    dump_json(report_dir/'transformer_selection.json',dict(selected=selected,candidates=candidates))
    comparison(records,predictions,y_val,report_dir,baseline_score,validation_groups,fit_thresholds)
    # All selection decisions are fixed before any test predictions are read.
    test_probabilities=[]
    for name in selected['members']:
        record=records[name]
        if record.get('kind')=='baseline':
            p=baseline_probabilities(record,'test',len(test))
        else:
            cache_path=record['directory']/'test_probabilities.npy'
            if cache_path.exists():
                p=check_probabilities(np.load(cache_path,allow_pickle=False),len(test))
            else:
                if not torch.cuda.is_available():
                    raise RuntimeError('Selection includes a transformer without cached test probabilities. Run --select-only in the PBS GPU job, or use --optimize-only for a CPU validation review.')
                p=predict_checkpoint(record['checkpoint'],test,record['config']['max_length'],1)
                np.save(cache_path,p)
        test_probabilities.append(p)
    test_p=sum(w*p for w,p in zip(selected['weights'],test_probabilities))
    pred=apply(test_p,selected)
    test_scores=score(encode(test),pred)
    report=dict(selected=selected,heldout_test=test_scores,per_label=per_label(encode(test),pred),
                baseline_heldout_test=baseline.get('heldout_test'),budget_paused=paused,
                target_micro_f1=.70 if args.profile=='h100' else .50,
                evaluation_scope='Training-partition models; full-data fitted models are used only for development prediction.',
                note='Article-disjoint local test; selection uses validation only. Not a hidden competition score.')
    prior_results=[root/'reports/transformer_results.json' for root in source_roots]
    if any(path.exists() for path in prior_results):
        report['test_status']='Previously inspected local test: diagnostic reevaluation, not a fresh final test. Further selection must use validation only.'
    report['heldout_improvement_over_baseline']={key:test_scores[key]-baseline['heldout_test'][key]
        for key in ['micro_f1','macro_f1'] if key in baseline.get('heldout_test',{})}
    report['local_test_target_reached']=test_scores['micro_f1']>=report['target_micro_f1']
    dump_json(report_dir/'transformer_results.json',report)
    write_predictions(report_dir/'transformer_test_predictions.tsv',test,
                      [[LABELS[j] for j in np.flatnonzero(row)] for row in pred])
    write_predictions(report_dir/'transformer_test_gold.tsv',test,[r['labels'] for r in test])
    model_paths,lengths,model_types,model_scopes,dev_probabilities=[],[],[],[],[]
    for name in selected['members']:
        record=records[name]
        config=record['config']
        checkpoint=record['checkpoint']
        if record.get('kind')=='baseline':
            dev_probabilities.append(baseline_probabilities(record,'dev',len(dev)))
            model_paths.append(os.path.relpath(checkpoint,args.out))
            lengths.append(0)
            model_types.append('baseline')
            model_scopes.append('all_released_training')
            continue
        checkpoint=compatible_refit(record,fingerprint) or checkpoint
        # Legacy checkpoints remain usable for inference. Only new recipes refit.
        if (checkpoint==record['checkpoint'] and not args.select_only and not args.no_refit and not paused
                and config.get('loss') and time.monotonic()<deadline):
            directory=args.out/'final'/name
            epoch=json.loads((record['directory']/'best_epoch.json').read_text())['epoch']
            validate_recipe(directory,config,fingerprint,epoch)
            try:
                if not (directory/'complete.json').exists():
                    refit_batch=experiment_batch(config)
                    if (directory/'resume.pt').exists():
                        resume_state=torch.load(directory/'resume.pt',map_location='cpu',weights_only=True)
                        refit_batch=resume_state['batch_size']
                        del resume_state
                    fit(config,rows,[],directory,refit_batch,deadline,args.checkpoint_steps,fixed_epochs=epoch)
                checkpoint=best_path(directory)
            except BudgetExpired:
                paused=True
        p=predict_checkpoint(checkpoint,dev,config['max_length'],1)
        dev_probabilities.append(p)
        model_paths.append(os.path.relpath(checkpoint,args.out))
        lengths.append(config['max_length'])
        model_types.append('transformer')
        model_scopes.append('all_released_training' if checkpoint!=record['checkpoint'] else 'train_partition')
    combined=sum(w*p for w,p in zip(selected['weights'],dev_probabilities))
    labels=[[LABELS[j] for j in np.flatnonzero(row)] for row in apply(combined,selected)]
    destination=args.output_dir/'subtask_1_best_prediction.txt'
    write_predictions(destination,dev,labels)
    package=validate_and_zip(destination,args.data/'dev-target.tsv',args.output_dir/'submission_en_dev.zip')
    dump_json(report_dir/'final_submission.json',dict(**package,selected=selected,
              models=model_paths,model_scopes=model_scopes,budget_paused=paused,
              refit_requested=not args.no_refit and not args.select_only))
    dump_json(args.out/'inference.json',dict(models=model_paths,paths_relative_to_metadata=True,
              weights=selected['weights'],temperature=selected['temperature'],threshold=selected['threshold'],
              labels=LABELS,max_length=args.max_length,model_max_lengths=lengths,
              model_types=model_types,model_scopes=model_scopes,batch_size=1))
    dump_json(report_dir/'run_status.json',dict(status='paused_with_results' if paused else 'complete'))
    print('LOCAL TEST RESULTS '+json.dumps(test_scores),flush=True)
    print('SUBMISSION_READY '+json.dumps(package),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
