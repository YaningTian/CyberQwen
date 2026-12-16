#!/usr/bin/env python3
"""Shared deterministic evaluation harness for Base, SFT, DPO and GRPO."""
import argparse, json, re
from collections import Counter, defaultdict
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

def choice(text):
    hit=re.findall(r'(?<![A-Z])([ABCD])(?![A-Z])', text.upper())
    return hit[-1] if hit else ''

def group(row):
    if row['benchmark']=='CyberMetric': return 'CyberMetric'
    if row['benchmark']=='C-Eval':
        return 'C-Eval computer_network' if ':computer_network:' in row['id'] else 'C-Eval Overall'
    if row['benchmark']=='CTI-Bench':
        task = row['id'].split(':')[1]
        return {'cti-mcq':'CTI-MCQ', 'cti-rcm':'CTI-RCM', 'cti-rcm-2021':'CTI-RCM-2021',
                'cti-vsp':'CTI-VSP', 'cti-ate':'CTI-ATE', 'cti-taa':'CTI-TAA'}.get(task, task)
    return 'CTI-MCQ' if re.fullmatch(r'[ABCD]', str(row.get('answer','')).strip().upper()) else 'CTI-RCM'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--state',required=True); ap.add_argument('--eval-file',required=True); ap.add_argument('--output',required=True); ap.add_argument('--batch-size',type=int,default=4); ap.add_argument('--shard-index',type=int,default=0); ap.add_argument('--num-shards',type=int,default=1); args=ap.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError('shard-index must be in [0, num-shards)')
    out=Path(args.output); pred_dir=out/'predictions'; pred_dir.mkdir(parents=True,exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for this experiment; refusing CPU evaluation.')
    device=torch.device('cuda:0')
    model_path = Path(args.model)
    adapter_config = model_path / 'adapter_config.json'
    base_model_path = args.model
    if adapter_config.exists():
        base_model_path = json.loads(adapter_config.read_text())['base_model_name_or_path']
    tok=AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    tok.padding_side='left'
    model=AutoModelForCausalLM.from_pretrained(base_model_path, torch_dtype=torch.bfloat16, trust_remote_code=False).to(device)
    if adapter_config.exists():
        model=PeftModel.from_pretrained(model, args.model)
    model.eval()
    rows=[json.loads(x) for i,x in enumerate(open(args.eval_file)) if i % args.num_shards == args.shard_index]
    stats=Counter(); correct=Counter()
    prediction_name = 'all.jsonl' if args.num_shards == 1 else f'all_shard_{args.shard_index}.jsonl'
    with open(pred_dir/prediction_name,'w') as sink, torch.inference_mode():
        for start in range(0,len(rows),args.batch_size):
            batch=rows[start:start+args.batch_size]
            def request(r):
                g=group(r)
                suffix = ('\n\nAnswer with only A, B, C, or D.' if g in {'CyberMetric','C-Eval Overall','C-Eval computer_network','CTI-MCQ'}
                          else '\n\nReturn only the CWE identifier.' if g in {'CTI-RCM','CTI-RCM-2021'}
                          else '\n\nReturn only the complete CVSS vector.' if g=='CTI-VSP'
                          else '\n\nReturn only the comma-separated main ATT&CK technique IDs.' if g=='CTI-ATE'
                          else '\n\nReturn only the threat actor name.' if g=='CTI-TAA' else '')
                return r['prompt'] + suffix
            texts=[tok.apply_chat_template([{'role':'user','content':request(r)}],tokenize=False,add_generation_prompt=True,enable_thinking=False) for r in batch]
            inputs=tok(texts,return_tensors='pt',padding=True,truncation=True,max_length=2048).to(device)
            limits={'CTI-VSP':64,'CTI-ATE':128,'CTI-TAA':32}
            max_new=max(limits.get(group(r),16) for r in batch)
            generated=model.generate(**inputs,do_sample=False,temperature=None,max_new_tokens=max_new,pad_token_id=tok.eos_token_id)
            prompt_width=inputs['input_ids'].shape[1]
            for r, ids in zip(batch,generated):
                raw=tok.decode(ids[prompt_width:],skip_special_tokens=True); parsed=choice(raw); ans=str(r['answer']).strip().upper(); g=group(r)
                if g in {'CTI-RCM','CTI-RCM-2021'}:
                    hits=re.findall(r'(?i)CWE[-\s:]?(\d{1,5})',raw); parsed=f'CWE-{int(hits[-1])}' if hits else ''
                ok=(parsed==ans) if re.fullmatch(r'[ABCD]',ans) or g in {'CTI-RCM','CTI-RCM-2021'} else raw.strip()==r['answer'].strip()
                stats[g]+=1; correct[g]+=ok
                sink.write(json.dumps({'id':r['id'],'benchmark':r['benchmark'],'group':g,'answer':r['answer'],'raw_prediction':raw,'parsed_answer':parsed,'correct':ok},ensure_ascii=False)+'\n')
    summary={k:{'count':stats[k],'correct':correct[k],'accuracy':correct[k]/stats[k] if stats[k] else None} for k in sorted(stats)}
    summary_name = 'summary.json' if args.num_shards == 1 else f'summary_shard_{args.shard_index}.json'
    (out/summary_name).write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if args.num_shards != 1:
        return
    for key in ['C-Eval Overall','C-Eval computer_network','CyberMetric','CTI-MCQ','CTI-RCM','CTI-RCM-2021','CTI-VSP','CTI-ATE','CTI-TAA']:
        (out/(key.lower().replace(' ','_').replace('-','_')+'.json')).write_text(json.dumps(summary.get(key,{}),ensure_ascii=False,indent=2)+'\n')

if __name__ == '__main__': main()
