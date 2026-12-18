"""Retrain the state Transformer without access to previous commands."""
import argparse, torch
from pathlib import Path
from learn import Experiment
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,required=True)
    args=p.parse_args()
    args.data=Path('../data/b1_normal_recovery.npz')
    args.kind='transformer';args.steps=3000;args.bs=96;args.out=Path('no_prev')
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    exp=Experiment(args)
    exp.data[0][:,22:]=0
    exp.info['disable_prev']=True
    exp.train()
