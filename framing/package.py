"""Verify exact target keys and create the one-file Codabench ZIP."""
import argparse
from .common import validate_and_zip


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--predictions',required=True)
    p.add_argument('--target',default='data/english/dev-target.tsv')
    p.add_argument('--output',default='outputs/submission_en_dev.zip')
    a=p.parse_args()
    print(validate_and_zip(a.predictions,a.target,a.output))


if __name__=='__main__':
    main()
