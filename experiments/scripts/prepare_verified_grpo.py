#!/usr/bin/env python3
import json
from pathlib import Path
src=Path('/disk/yaningtian/CyberQwen/data/grpo/train.jsonl')
dst=Path('/disk/yaningtian/CyberQwen/data/grpo/verified_train.jsonl')
rows=[]
for line in src.open():
    x=json.loads(line); m=x.get('metadata',{}); truth=str(m.get('ground_truth','')).strip()
    if truth and m.get('verifier'):
        rows.append({'id':x['id'],'prompt':x['prompt'],'ground_truth':truth,'verifier':m['verifier']})
with dst.open('w') as f:
    for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
print(f'wrote {len(rows)} verified GRPO rows to {dst}')
