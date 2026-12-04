"""Download pretrained assets on a login node; validate them offline on compute.

Only assets are downloaded. No model weights are instantiated and no training
or evaluation runs on the login node.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from huggingface_hub import HfApi,snapshot_download
from transformers import AutoConfig,AutoTokenizer
from .common import dump_json
from .train_experiments import configurations
from .common import load_rows
from .tokenization import ParagraphInputs


def weight_patterns(filenames):
    names=set(filenames)
    if 'model.safetensors' in names:
        return ['model.safetensors']
    if 'model.safetensors.index.json' in names:
        return ['model.safetensors.index.json','model-*.safetensors']
    if 'pytorch_model.bin' in names:
        return ['pytorch_model.bin']
    if 'pytorch_model.bin.index.json' in names:
        return ['pytorch_model.bin.index.json','pytorch_model-*.bin']
    raise ValueError('Repository contains no supported PyTorch model weights')


def verify_weights(snapshot):
    for filename in ['model.safetensors','pytorch_model.bin']:
        path=snapshot/filename
        if path.is_file() and path.stat().st_size:
            return [filename]
    for filename in ['model.safetensors.index.json','pytorch_model.bin.index.json']:
        path=snapshot/filename
        if path.is_file():
            shards=sorted(set(json.loads(path.read_text())['weight_map'].values()))
            if shards and all((snapshot/shard).is_file() and (snapshot/shard).stat().st_size for shard in shards):
                return [filename]+shards
    raise ValueError(f'Incomplete cached weights at {snapshot}. Rerun --prepare-only on the login node.')


def prepare(profile,max_length,offline=False):
    models=sorted({c['model'] for c in configurations(profile,max_length)})
    manifest=[]
    for name in models:
        print(('Checking cached model: ' if offline else 'Downloading model: ')+name,flush=True)
        if offline:
            snapshot=Path(snapshot_download(name,local_files_only=True))
        else:
            files=HfApi().list_repo_files(name)
            patterns=['*.json','*.model','*.txt','vocab.*','merges.txt']+weight_patterns(files)
            snapshot=Path(snapshot_download(name,allow_patterns=patterns,max_workers=2))
        weights=verify_weights(snapshot)
        # Validate real tokenizer assets through the same slow-tokenizer path
        # used in training. Local-only loading also catches missing configs.
        AutoConfig.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
        tokenizer=AutoTokenizer.from_pretrained(snapshot,use_fast=False,local_files_only=True,trust_remote_code=False)
        tokenizer.encode('Offline preparation check')
        data=Path('data/english')
        if (data/'train.jsonl').exists():
            tokenization={}
            for partition in ['train','dev']:
                rows=load_rows(data/f'{partition}.jsonl')
                paragraph=ParagraphInputs(rows,tokenizer,max_length,False)
                title=ParagraphInputs(rows,tokenizer,max_length,True)
                tokenization[partition]=dict(rows=len(rows),
                    token_percentiles=np.percentile(paragraph.original_lengths,[0,50,90,95,99,100]).tolist(),
                    paragraph_only_truncated=paragraph.truncated_count,paragraph_title_truncated=title.truncated_count)
            dump_json('reports/tokenization_'+name.replace('/','_')+'.json',dict(model=name,max_length=max_length,datasets=tokenization))
        manifest.append(dict(model=name,revision=snapshot.name,weights=weights))
    dump_json('reports/offline_assets.json',dict(profile=profile,models=manifest,status='ready',offline=offline))
    return manifest


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--profile',choices=['balanced','competition','research','quick','h100'],default='balanced')
    p.add_argument('--max-length',type=int,default=256)
    p.add_argument('--offline',action='store_true')
    args=p.parse_args()
    prepare(args.profile,args.max_length,args.offline)


if __name__=='__main__':
    main()
