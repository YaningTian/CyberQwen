#!/usr/bin/env python3
"""Deterministic, task-aware evaluation on training-source held-out GRPO v2 data."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from experiments.rewards.cyber_reward_v2 import debug_reward, parse_answer

BASE = Path("/disk/yaningtian/Qwen3-8B")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variant", choices=("v1", "v2", "v3", "v4", "v5"), default="v2")
    parser.add_argument("--max-completion-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    rows = [json.loads(line) for line in args.data.open()]
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=quantization,
                                               torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()
    args.output.mkdir(parents=True, exist_ok=True)
    pred_tmp = args.output / "predictions.jsonl.tmp"
    total = Counter()
    correct = Counter()
    valid = Counter()
    truncated = Counter()
    rewards: dict[str, list[float]] = defaultdict(list)
    lengths: list[int] = []
    with pred_tmp.open("w") as sink, torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            encoded = tokenizer([x["prompt"] for x in batch], return_tensors="pt", padding=True,
                                truncation=True, max_length=2048).to("cuda:0")
            generated = model.generate(
                **encoded, do_sample=False, temperature=None, top_p=None,
                max_new_tokens=args.max_completion_length, pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            prompt_width = encoded["input_ids"].shape[1]
            for row, sequence in zip(batch, generated):
                completion_ids = sequence[prompt_width:]
                text = tokenizer.decode(completion_ids, skip_special_tokens=True)
                length = int((completion_ids != tokenizer.pad_token_id).sum())
                is_truncated = length >= args.max_completion_length
                parsed, conflict = parse_answer(text, row["task_type"])
                reward = debug_reward(text, row, args.variant, args.max_completion_length)
                is_correct = reward.correctness >= .999
                family = row["family"]
                total[family] += 1; total["all"] += 1
                correct[family] += is_correct; correct["all"] += is_correct
                is_valid = parsed is not None and not conflict
                valid[family] += is_valid; valid["all"] += is_valid
                truncated[family] += is_truncated; truncated["all"] += is_truncated
                lengths.append(length)
                for key, value in reward.__dict__.items():
                    rewards[key].append(value)
                rewards["total"].append(reward.total)
                sink.write(json.dumps({"id": row["id"], "family": family, "completion": text,
                    "parsed": parsed, "conflict": conflict, "correct": is_correct,
                    "truncated": is_truncated, "length": length, "reward": reward.__dict__,
                    "reward_total": reward.total}, ensure_ascii=False, default=str) + "\n")
    os.replace(pred_tmp, args.output / "predictions.jsonl")
    metrics = {
        "adapter": str(args.adapter), "data": str(args.data), "variant": args.variant,
        "count": total["all"], "accuracy": correct["all"] / total["all"],
        "parse_rate": valid["all"] / total["all"], "truncated_ratio": truncated["all"] / total["all"],
        "mean_length": sum(lengths) / len(lengths),
        "mean_reward": sum(rewards["total"]) / len(rewards["total"]),
        "by_family": {family: {"count": total[family], "accuracy": correct[family] / total[family],
            "parse_rate": valid[family] / total[family], "truncated_ratio": truncated[family] / total[family]}
            for family in sorted(k for k in total if k != "all")},
        "reward_means": {key: sum(values) / len(values) for key, values in rewards.items()},
    }
    temporary = args.output / "metrics.json.tmp"
    temporary.write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output / "metrics.json")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
