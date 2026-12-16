#!/usr/bin/env python3
"""Plot the auditable GRPO v2 loss/reward/KL/truncation series."""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

parser=argparse.ArgumentParser();parser.add_argument('--metrics',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
x=json.loads(args.metrics.read_text()); series=[('loss',x.get('loss',[])),('reward',x.get('reward',[])),('reward_std',x.get('reward_std',[])),('kl',x.get('kl',[]))]
fig,axes=plt.subplots(2,2,figsize=(12,8))
for ax,(name,values) in zip(axes.flat,series):ax.plot(range(1,len(values)+1),values,linewidth=1);ax.set_title(name);ax.set_xlabel('logged optimizer step');ax.grid(alpha=.25)
fig.tight_layout();args.output.parent.mkdir(parents=True,exist_ok=True);fig.savefig(args.output,dpi=160);plt.close(fig)
