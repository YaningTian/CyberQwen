#!/usr/bin/env python3
"""Small fail-closed GRPO validation run using executable SecurePatch reward."""
from __future__ import annotations

import argparse
import json
import os
from contextlib import contextmanager
from pathlib import Path

os.environ.setdefault("TMPDIR", "/disk/yaningtian/CyberQwen/cache/tmp")

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import GRPOConfig, GRPOTrainer

from experiments.secure_patch.verifier import verify

BASE = Path("/disk/yaningtian/Qwen3-8B")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--fixture-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int, default=40)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.data.open()]
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token; tokenizer.padding_side = "left"
    # GRPO receives preformatted prompts in the existing CyberQwen data. Raw
    # prose leaves Qwen outside the assistant turn and produced only clipped
    # rollouts, so use the exact deterministic inference template here too.
    for row in rows:
        row["prompt"] = tokenizer.apply_chat_template(
            [{"role": "system", "content": "You are a secure software engineer."},
             {"role": "user", "content": row["prompt"]}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
    quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                      bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)
    rank = int(os.environ.get("LOCAL_RANK", "0"))
    base = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=quantization,
                                               torch_dtype=torch.bfloat16, device_map={"": rank}, trust_remote_code=False)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=True)
    model.load_adapter(args.adapter, adapter_name="sft_reference", is_trainable=False)
    model.set_adapter("default")

    @contextmanager
    def reference_adapter():
        model.set_adapter("sft_reference")
        try: yield
        finally: model.set_adapter("default")

    model.disable_adapter = reference_adapter
    model.config.use_cache = False
    original_generate = model.generate

    def stable_generate(*a, **kw):
        training = model.training; cache = model.config.use_cache
        model.eval(); model.config.use_cache = True
        try:
            with torch.no_grad(): return original_generate(*a, **kw)
        finally:
            model.config.use_cache = cache; model.train(training)

    model.generate = stable_generate
    # Required by the local TRL compatibility implementation, which assumes
    # Transformers models expose this bookkeeping dictionary.
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}

    def executable_reward(completions, fixture_id, **kwargs):
        values = []
        for completion, fid in zip(completions, fixture_id):
            text = completion[0]["content"] if isinstance(completion, list) else str(completion)
            values.append(verify(str(fid), text, args.fixture_root).total)
        return values

    config = GRPOConfig(
        output_dir=str(args.output), do_train=True, max_steps=args.max_steps,
        learning_rate=2e-6, lr_scheduler_type="cosine", warmup_ratio=.05,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_backend="gloo", ddp_find_unused_parameters=False, max_prompt_length=1536,
        max_completion_length=384, num_generations=4, temperature=.8, top_p=.95,
        beta=.1, loss_type="dr_grpo", scale_rewards=False, epsilon_high=.28,
        mask_truncated_completions=True, max_grad_norm=.2, logging_steps=1,
        save_strategy="steps", save_steps=args.max_steps, save_total_limit=1,
        seed=42, data_seed=42, report_to="none", use_vllm=False,
    )
    trainer = GRPOTrainer(model=model, reward_funcs=[executable_reward], args=config,
                          train_dataset=Dataset.from_list(rows), processing_class=tokenizer)
    trainer.train()
    if config.should_save:
        args.output.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(args.output / "final"))


if __name__ == "__main__":
    main()
