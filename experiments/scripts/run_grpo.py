#!/usr/bin/env python3
import json, os, re
from pathlib import Path
os.environ.setdefault('TMPDIR','/disk/yaningtian/CyberQwen/cache/tmp')
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from trl import GRPOConfig, GRPOTrainer

ROOT=Path('/disk/yaningtian/CyberQwen')
MODEL=Path('/disk/yaningtian/Qwen3-8B')
def exact_reward(completions, ground_truth, **kwargs):
    return [1.0 if str(t).lower() in str(c).lower() else 0.0 for c,t in zip(completions,ground_truth)]
def format_reward(completions, **kwargs):
    return [0.25 if re.search(r'\b(?:CWE-\d+|T\d{4}(?:\.\d{3})?|CVSS|critical|high|medium|low)\b',str(c),re.I) else 0.0 for c in completions]
def main():
    local_rank = int(os.environ.get('LOCAL_RANK', '0'))
    data=[]
    for line in (ROOT/'data/grpo/verified_train.jsonl').open():
        x=json.loads(line); data.append({'prompt':x['prompt'],'ground_truth':x['ground_truth']})
    tok=AutoTokenizer.from_pretrained(MODEL); tok.pad_token=tok.eos_token; tok.padding_side='left'
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=__import__('torch').bfloat16)
    # In torchrun each rank sees both selected CUDA devices.  Pin the 4-bit
    # base model to its own local device so Accelerate/DDP can synchronize the
    # trainable LoRA weights via the configured Gloo backend.
    base=AutoModelForCausalLM.from_pretrained(MODEL,quantization_config=q,torch_dtype=__import__('torch').bfloat16,device_map={'': local_rank})
    model=PeftModel.from_pretrained(base,ROOT/'outputs/sft_overnight/best',is_trainable=True)
    # TRL 0.18 assumes this Transformers bookkeeping dictionary exists.  Qwen3
    # in the installed Transformers build does not define it, so provide the
    # same empty container used by compatible model classes.
    if not hasattr(model, 'warnings_issued'):
        model.warnings_issued = {}
    args=GRPOConfig(output_dir=str(ROOT/'outputs/grpo_overnight'),do_train=True,learning_rate=5e-6,num_train_epochs=1,per_device_train_batch_size=1,gradient_accumulation_steps=8,bf16=True,gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant': False},ddp_backend='gloo',ddp_find_unused_parameters=False,max_prompt_length=2048,max_completion_length=256,num_generations=2,temperature=.8,top_p=.95,beta=.04,logging_steps=10,save_strategy='steps',save_steps=100,save_total_limit=3,seed=42,report_to='none',use_vllm=False)
    trainer=GRPOTrainer(model=model,reward_funcs=[exact_reward,format_reward],args=args,train_dataset=Dataset.from_list(data),processing_class=tok)
    trainer.train(); trainer.save_model(str(ROOT/'outputs/grpo_overnight/best'))
if __name__=='__main__': main()
