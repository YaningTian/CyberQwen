#!/usr/bin/env python3
"""Deterministically create the overnight SFT subset, preserving 3:1 mix."""
import json, random
from pathlib import Path

ROOT=Path('/disk/yaningtian/CyberQwen')
OUT=ROOT/'experiments/datasets_fast'
SEED=42

def take(path, general, cyber):
    pools={'general':[], 'cybersecurity':[]}
    with open(path) as f:
        for line in f:
            row=json.loads(line); domain=row.get('metadata',{}).get('domain')
            if domain in pools: pools[domain].append(row)
    rng=random.Random(SEED)
    for rows in pools.values(): rng.shuffle(rows)
    if len(pools['general']) < general or len(pools['cybersecurity']) < cyber: raise RuntimeError('source split too small')
    rows=pools['general'][:general]+pools['cybersecurity'][:cyber]; rng.shuffle(rows)
    return rows

def write(name, rows):
    with open(OUT/name,'w') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    train=take(ROOT/'data/sft/train.jsonl',4500,1500)
    valid=take(ROOT/'data/sft/valid.jsonl',600,200)
    write('train.jsonl',train); write('valid.jsonl',valid)
    info={name:{'file_name':file,'formatting':'openai','columns':{'messages':'messages'},'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}} for name,file in [('cyberqwen_fast_train','train.jsonl'),('cyberqwen_fast_valid','valid.jsonl')]}
    (OUT/'dataset_info.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    (OUT/'subset_manifest.json').write_text(json.dumps({'seed':SEED,'train':{'total':6000,'general':4500,'cybersecurity':1500},'valid':{'total':800,'general':600,'cybersecurity':200},'ratio':'3:1','purpose':'overnight SFT before 2026-11-03 08:00 Asia/Shanghai; single GPU fallback because physical GPU 3 breaks NCCL'},indent=2)+'\n')

if __name__=='__main__': main()
