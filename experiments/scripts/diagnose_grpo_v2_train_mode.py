#!/usr/bin/env python3
"""Reproduce one GRPO generation batch without optimizer/trainer side effects."""
import json
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, GenerationConfig

BASE=Path('/disk/yaningtian/Qwen3-8B'); SFT=Path('/disk/yaningtian/CyberQwen/outputs/sft_overnight/checkpoint-500')
DATA=Path('/disk/yaningtian/CyberQwen/data/grpo_v2/ablation_train.jsonl')
OUT=Path('/disk/yaningtian/CyberQwen/experiments/results/grpo_v2_minimal/train_mode_generation.json')
torch.manual_seed(42)
rows=[json.loads(x) for _,x in zip(range(4),DATA.open())]
tok=AutoTokenizer.from_pretrained(BASE); tok.pad_token=tok.eos_token; tok.padding_side='left'
q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
base=AutoModelForCausalLM.from_pretrained(BASE,quantization_config=q,torch_dtype=torch.bfloat16,device_map={'':0})
model=PeftModel.from_pretrained(base,SFT,is_trainable=True)
model.load_adapter(SFT,adapter_name='sft_reference',is_trainable=False); model.set_adapter('default')
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False}); model.enable_input_require_grads(); model.config.use_cache=False; model.train()
prompts=[]
for row in rows:
    prompts.extend([row['prompt']]*4)
enc=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda:0')
cfg=GenerationConfig(max_new_tokens=64,do_sample=True,pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,eos_token_id=tok.eos_token_id,temperature=.8,top_p=.95)
with torch.no_grad(): generated=model.generate(enc['input_ids'],attention_mask=enc['attention_mask'],generation_config=cfg)
width=enc['input_ids'].shape[1]; details=[]
for seq in generated:
    ids=seq[width:].tolist(); terminated=tok.eos_token_id in ids
    if terminated: ids=ids[:ids.index(tok.eos_token_id)+1]
    details.append({'terminated':terminated,'tokens':len(ids),'last_token':ids[-1] if ids else None,'text':tok.decode(ids,skip_special_tokens=True)})
report={'eos_token_id':tok.eos_token_id,'pad_token_id':tok.pad_token_id,'terminated_rate':sum(x['terminated'] for x in details)/len(details),'details':details}
OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n');print(json.dumps(report,ensure_ascii=False,indent=2))
