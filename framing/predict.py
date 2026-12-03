"""Predict a newly released EN target file using the saved fine-tuned ensemble."""
import argparse
import json
from pathlib import Path
import numpy as np
from .common import LABELS,read_text,read_tsv,write_predictions,validate_and_zip
from .train_gpu import predict_checkpoint


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--model',type=Path,default=Path('models/deberta/inference.json'))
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
    probabilities=np.mean([predict_checkpoint(Path(directory),rows,metadata['max_length'],metadata['batch_size'])
                           for directory in metadata['models']],axis=0)
    predictions=[[LABELS[j] for j in np.flatnonzero(row>=metadata['threshold'])] for row in probabilities]
    write_predictions(args.output,rows,predictions)
    print(validate_and_zip(args.output,args.target,args.zip))


if __name__=='__main__':
    main()
