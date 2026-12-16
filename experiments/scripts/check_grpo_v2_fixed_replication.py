#!/usr/bin/env python3
"""Promote the generation-mode repair only after a second-seed replication."""
import argparse, json, os
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument('--baseline',type=Path,required=True)
parser.add_argument('--seed42-train',type=Path,required=True)
parser.add_argument('--seed42-dev',type=Path,required=True)
parser.add_argument('--seed43-train',type=Path,required=True)
parser.add_argument('--seed43-dev',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
baseline=json.load(args.baseline.open())

def assess(train_path,dev_path):
    train=json.load(train_path.open());dev=json.load(dev_path.open())
    checks={
      'reward_zero_variance_le_70pct':train['frac_reward_zero_std_mean']<=.70,
      'parse_rate_ge_95pct':dev['parse_rate']>=.95,
      'train_truncated_ratio_le_5pct':train['truncated_ratio_mean']<=.05,
      'dev_truncated_ratio_le_5pct':dev['truncated_ratio']<=.05,
      'kl_median_positive_and_le_0_5':0.001<=train['kl_median']<=.5,
      'kl_p95_lt_1_5':train['kl_p95']<1.5,
      'finite':not train['has_non_finite'],
      'dev_gain_ge_1pp':dev['accuracy']>=baseline['accuracy']+.01,
    }
    return {'pass':all(checks.values()),'checks':checks,'accuracy':dev['accuracy'],
            'parse_rate':dev['parse_rate'],'training':{k:train[k] for k in
            ('frac_reward_zero_std_mean','truncated_ratio_mean','kl_median','kl_p95','has_non_finite')}}

s42=assess(args.seed42_train,args.seed42_dev);s43=assess(args.seed43_train,args.seed43_dev)
passed=s42['pass'] and s43['pass']
report={'status':'PASS' if passed else 'FAIL','winner_variant':'v3' if passed else None,
        'generation_fix':'eval_mode_with_cache_during_sampling','baseline_accuracy':baseline['accuracy'],
        'seed42':s42,'seed43':s43}
args.output.parent.mkdir(parents=True,exist_ok=True);tmp=args.output.with_suffix('.tmp')
tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');os.replace(tmp,args.output)
print(json.dumps(report,indent=2));raise SystemExit(0 if passed else 2)
