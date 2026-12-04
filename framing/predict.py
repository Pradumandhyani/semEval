"""Predict a newly released EN target file using the saved fine-tuned ensemble."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import LABELS,read_text,read_tsv,write_predictions,validate_and_zip
from .train_experiments import predict_checkpoint
from .optimization import apply
from .candidates import predict_baseline


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path('models/h100_v5_512/inference.json'))
    p.add_argument('--articles',type=Path,required=True)
    p.add_argument('--target',type=Path,required=True)
    p.add_argument('--output',type=Path,default=Path('outputs/subtask_1_best_prediction.txt'))
    p.add_argument('--zip',type=Path,default=Path('outputs/submission_en.zip'))
    args=p.parse_args()
    metadata=json.loads(args.model.read_text())
    if metadata['labels']!=LABELS:
        raise ValueError('Model label order mismatch')
    rows=read_tsv(args.target,labeled=False)
    docs={}
    for row in rows:
        name=row['doc_id']
        if name not in docs:
            docs[name]=read_text(args.articles/name)
        raw=docs[name]
        if row['end']>len(raw):
            raise ValueError(f'Invalid offset for {name}')
        row.update(text=raw[row['start']:row['end']],title=raw.splitlines()[0])
    weights=metadata.get('weights',[1/len(metadata['models'])]*len(metadata['models']))
    lengths=metadata.get('model_max_lengths',[metadata['max_length']]*len(metadata['models']))
    probabilities=[]
    model_types=metadata.get('model_types',['transformer']*len(metadata['models']))
    for directory,length,kind in zip(metadata['models'],lengths,model_types):
        path=Path(directory)
        if metadata.get('paths_relative_to_metadata'):
            path=args.model.parent/path
        probabilities.append(predict_baseline(path,rows) if kind=='baseline' else
                             predict_checkpoint(path,rows,length,metadata['batch_size']))
    combined=sum(weight*p for weight,p in zip(weights,probabilities))
    predictions=[[LABELS[j] for j in np.flatnonzero(row)] for row in apply(combined,metadata)]
    write_predictions(args.output,rows,predictions)
    print(validate_and_zip(args.output,args.target,args.zip))


if __name__=='__main__':
    main()
