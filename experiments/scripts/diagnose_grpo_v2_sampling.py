#!/usr/bin/env python3
"""Diagnose whether sampled short answers are valid before the 64-token cap."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from experiments.rewards.cyber_reward_v2 import correctness_one, parse_answer

BASE = Path('/disk/yaningtian/Qwen3-8B')
SFT = Path('/disk/yaningtian/CyberQwen/outputs/sft_overnight/checkpoint-500')


def choose(rows: list[dict], total: int) -> list[dict]:
    by_family: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_family[row['family']].append(row)
    targets = {'cwe': 85, 'severity': 41, 'attack': 41, 'mcq_cvss': 68, 'safety': 21}
    assert sum(targets.values()) == total
    picked = []
    for family, count in targets.items():
        picked.extend(sorted(by_family[family], key=lambda x: x['id'])[:count])
    return picked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=256)
    parser.add_argument('--generations', type=int, default=4)
    parser.add_argument('--max-new-tokens', type=int, default=64)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.samples != 256:
        raise ValueError('the locked diagnostic subset contains exactly 256 rows')
    torch.manual_seed(args.seed)
    rows = choose([json.loads(line) for line in args.data.open()], args.samples)
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=quant,
        torch_dtype=torch.bfloat16, device_map={'': 0}, trust_remote_code=False)
    model = PeftModel.from_pretrained(base, SFT).eval()
    args.output.mkdir(parents=True, exist_ok=True)
    pred_tmp = args.output / 'predictions.jsonl.tmp'
    totals = Counter(); groups: dict[str, list[float]] = defaultdict(list)
    with pred_tmp.open('w') as sink, torch.inference_mode():
        for row in rows:
            encoded = tokenizer(row['prompt'], return_tensors='pt', truncation=True, max_length=2048).to('cuda:0')
            generated = model.generate(**encoded, do_sample=True, temperature=.8, top_p=.95,
                num_return_sequences=args.generations, max_new_tokens=args.max_new_tokens,
                eos_token_id=tokenizer.eos_token_id, pad_token_id=tokenizer.pad_token_id)
            width = encoded['input_ids'].shape[1]
            row_rewards = []
            for generation_index, sequence in enumerate(generated):
                ids = sequence[width:].tolist()
                terminated = tokenizer.eos_token_id in ids
                if terminated:
                    ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
                text = tokenizer.decode(ids, skip_special_tokens=True)
                parsed, conflict = parse_answer(text, row['task_type'])
                first_valid = None
                for end in range(1, len(ids) + 1):
                    prefix = tokenizer.decode(ids[:end], skip_special_tokens=True)
                    value, prefix_conflict = parse_answer(prefix, row['task_type'])
                    if value is not None and not prefix_conflict:
                        first_valid = end
                        break
                correct = correctness_one(text, row['ground_truth'], row['task_type'], row['verifier_payload'])
                reward = correct + (.05 if terminated else -.10)
                row_rewards.append(reward)
                key = row['family']; totals['generations'] += 1; totals[f'{key}:generations'] += 1
                totals['terminated'] += terminated; totals[f'{key}:terminated'] += terminated
                valid = parsed is not None and not conflict
                totals['valid'] += valid; totals[f'{key}:valid'] += valid
                totals['early_valid'] += first_valid is not None; totals[f'{key}:early_valid'] += first_valid is not None
                totals['correct'] += correct >= .999; totals[f'{key}:correct'] += correct >= .999
                if first_valid is not None:
                    totals['tokens_after_first_valid'] += max(0, len(ids) - first_valid)
                sink.write(json.dumps({'id': row['id'], 'family': key, 'generation': generation_index,
                    'text': text, 'token_count': len(ids), 'terminated': terminated, 'valid': valid,
                    'first_valid_token': first_valid, 'correctness': correct, 'reward': reward}, ensure_ascii=False) + '\n')
            mean = sum(row_rewards) / len(row_rewards)
            groups[row['family']].append(sum((value - mean) ** 2 for value in row_rewards) / len(row_rewards))
    os.replace(pred_tmp, args.output / 'predictions.jsonl')
    count = totals['generations']
    report = {
        'samples': len(rows), 'generations_per_sample': args.generations, 'generation_count': count,
        'eos_rate': totals['terminated'] / count, 'valid_rate': totals['valid'] / count,
        'early_valid_rate': totals['early_valid'] / count, 'correct_rate': totals['correct'] / count,
        'mean_tokens_after_first_valid': totals['tokens_after_first_valid'] / max(1, totals['early_valid']),
        'zero_variance_group_rate': sum(v == 0 for values in groups.values() for v in values) / len(rows),
        'by_family': {},
    }
    for family, variances in sorted(groups.items()):
        n = totals[f'{family}:generations']
        report['by_family'][family] = {'generations': n,
            'eos_rate': totals[f'{family}:terminated'] / n,
            'valid_rate': totals[f'{family}:valid'] / n,
            'early_valid_rate': totals[f'{family}:early_valid'] / n,
            'correct_rate': totals[f'{family}:correct'] / n,
            'zero_variance_group_rate': sum(v == 0 for v in variances) / len(variances)}
    report['recommended_branch'] = ('answer_aware_stop' if report['early_valid_rate'] >= .70
                                    else 'format_calibration_sft')
    tmp = args.output / 'summary.json.tmp'; tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, args.output / 'summary.json')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
