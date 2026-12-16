#!/usr/bin/env python3
"""Freeze training views without touching the benchmark-only evaluation set."""
import hashlib, json, os, random, shutil
from pathlib import Path

ROOT = Path('/disk/yaningtian/CyberQwen')
OUT = ROOT / 'experiments/datasets'
GRPO = ROOT / 'data/grpo/train.jsonl'

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def answer(messages):
    for m in reversed(messages):
        if m.get('role') == 'assistant': return m.get('content', '')
    return ''

def main():
    OUT.mkdir(parents=True, exist_ok=True); GRPO.parent.mkdir(parents=True, exist_ok=True)
    sources = {'sft_train.jsonl': ROOT/'data/sft/train.jsonl', 'sft_valid.jsonl': ROOT/'data/sft/valid.jsonl', 'dpo.jsonl': ROOT/'data/dpo/final.jsonl'}
    for name, src in sources.items():
        dst = OUT/name
        if not dst.exists() or digest(dst) != digest(src): shutil.copyfile(src, dst)
    info = {
      'cyberqwen_sft_train': {'file_name':'sft_train.jsonl','formatting':'openai','columns':{'messages':'messages'},'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}},
      'cyberqwen_sft_valid': {'file_name':'sft_valid.jsonl','formatting':'openai','columns':{'messages':'messages'},'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}},
      'cyberqwen_dpo': {'file_name':'dpo.jsonl','formatting':'openai','ranking':True,'columns':{'messages':'prompt','chosen':'chosen','rejected':'rejected'},'tags':{'role_tag':'role','content_tag':'content','user_tag':'user','assistant_tag':'assistant','system_tag':'system'}}
    }
    (OUT/'dataset_info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2)+'\n')
    rng = random.Random(42); candidates=[]
    with open(ROOT/'data/sft/train.jsonl') as f:
        for line in f:
            row=json.loads(line); meta=row.get('metadata', {})
            if meta.get('domain') == 'cybersecurity' and answer(row['messages']): candidates.append(row)
    rng.shuffle(candidates)
    # The SFT training split has 23,075 cyber rows by design.  Complete the
    # 25k GRPO set only with the already-frozen DPO training corpus, never a
    # validation or benchmark row.
    if len(candidates) < 25000:
        with open(ROOT/'data/dpo/final.jsonl') as f:
            for line in f:
                row=json.loads(line)
                prompt=row.get('prompt', [])
                if prompt and row.get('chosen'):
                    candidates.append({'id':'grpo_'+row['id'], 'messages':prompt+[{'role':'assistant','content':row['chosen']}], 'metadata':row.get('metadata', {})})
                    if len(candidates) >= 25000: break
    if len(candidates) < 25000: raise RuntimeError(f'only {len(candidates)} eligible non-benchmark rows for GRPO')
    with open(GRPO, 'w') as f:
        for row in candidates[:25000]:
            prompt=[m for m in row['messages'] if m.get('role') != 'assistant']
            f.write(json.dumps({'id':row['id'], 'prompt':prompt, 'answer':answer(row['messages']), 'metadata':row.get('metadata', {})}, ensure_ascii=False)+'\n')
    version={'seed':42, 'sft_train_sha256':digest(sources['sft_train.jsonl']), 'sft_valid_sha256':digest(sources['sft_valid.jsonl']), 'dpo_sha256':digest(sources['dpo.jsonl']), 'grpo_count':25000}
    (ROOT/'experiments/dataset_version.json').write_text(json.dumps(version, indent=2)+'\n')

if __name__ == '__main__': main()
