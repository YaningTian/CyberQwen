#!/usr/bin/env python3
"""Generate and execute SecurePatch predictions for Base/SFT/RL comparisons."""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from experiments.secure_patch.verifier import verify

BASE = Path("/disk/yaningtian/Qwen3-8B")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    rows = [json.loads(line) for line in args.data.open()]
    tokenizer_path = args.adapter if args.adapter else BASE
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token; tokenizer.padding_side = "left"
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=quantization,
                                                 torch_dtype=torch.bfloat16, device_map={"": 0}, trust_remote_code=False)
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval(); predictions = []
    args.output.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            prompts = [tokenizer.apply_chat_template(
                [{"role": "system", "content": "You are a secure software engineer."},
                 {"role": "user", "content": row["prompt"]}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False) for row in batch]
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to("cuda:0")
            generated = model.generate(**encoded, do_sample=False, temperature=None, top_p=None,
                                       max_new_tokens=args.max_new_tokens, pad_token_id=tokenizer.eos_token_id,
                                       eos_token_id=tokenizer.eos_token_id)
            width = encoded["input_ids"].shape[1]
            for row, ids in zip(batch, generated):
                completion = tokenizer.decode(ids[width:], skip_special_tokens=True)
                result = verify(row["fixture_id"], completion, args.fixture_root)
                predictions.append({"id": row["id"], "fixture_id": row["fixture_id"],
                                    "language": row["language"], "cwe_ids": row["cwe_ids"],
                                    "completion": completion, "verification": result.__dict__})
    pred_path = args.output / "predictions.jsonl"
    pred_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in predictions))
    totals = Counter(x["language"] for x in predictions)
    passed = Counter(x["language"] for x in predictions if x["verification"]["total"] >= .999)
    public = Counter(x["language"] for x in predictions if x["verification"]["public_functional"] >= .999)
    metrics = {"count": len(predictions), "esr": sum(passed.values()) / len(predictions),
               "public_functional_rate": sum(public.values()) / len(predictions),
               "by_language": {lang: {"count": totals[lang], "esr": passed[lang] / totals[lang],
                               "public_functional_rate": public[lang] / totals[lang]} for lang in sorted(totals)},
               "adapter": str(args.adapter) if args.adapter else None}
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
