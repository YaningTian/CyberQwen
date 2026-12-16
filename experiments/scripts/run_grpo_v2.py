#!/usr/bin/env python3
"""Run one reproducible CyberQwen GRPO v2 stage under torchrun/Gloo."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("TMPDIR", "/disk/yaningtian/CyberQwen/cache/tmp")

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from experiments.rewards.cyber_reward_v2 import REWARD_VERSION, SUPPORTED_REWARD_VERSIONS, make_reward_functions

ROOT = Path("/disk/yaningtian/CyberQwen")
DEFAULT_CONFIG_PATH = ROOT / "experiments/configs/grpo_v2.json"
DATA_MANIFEST = ROOT / "data/grpo_v2/manifest.json"
REWARD_SOURCE = ROOT / "experiments/rewards/cyber_reward_v2.py"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_rows(path: Path, expected_reward_version: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.open()]
    required = {"prompt", "task_type", "ground_truth", "verifier", "verifier_payload",
                "output_contract", "provenance", "reward_version"}
    for index, row in enumerate(rows):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"row {index} missing fields: {sorted(missing)}")
        if row["reward_version"] != expected_reward_version:
            raise ValueError(f"row {index} reward version mismatch")
    return rows


class CompleteCheckpointCallback(TrainerCallback):
    """Publish checkpoints only after all files exist, using an atomic marker."""

    def __init__(self, run_fingerprint: str):
        self.run_fingerprint = run_fingerprint

    def on_save(self, args, state, control, **kwargs):
        if args.should_save:
            checkpoint = Path(args.output_dir) / f"checkpoint-{state.global_step}"
            temporary = checkpoint / ".complete.tmp"
            temporary.write_text(self.run_fingerprint + "\n")
            os.replace(temporary, checkpoint / ".complete")
        return control


def latest_complete(output_dir: Path, fingerprint: str) -> Path | None:
    candidates = []
    for checkpoint in output_dir.glob("checkpoint-*"):
        try:
            step = int(checkpoint.name.split("-")[-1])
            marker = (checkpoint / ".complete").read_text().strip()
        except (ValueError, OSError):
            continue
        if marker == fingerprint:
            candidates.append((step, checkpoint))
    return max(candidates)[1] if candidates else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("a", "b"), required=True)
    parser.add_argument("--variant", choices=("v1", "v2", "v3", "v4", "v5"), required=True)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--data-manifest", type=Path, default=DATA_MANIFEST)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--eval-data", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--sft-adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", choices=("auto", "never"), default="auto")
    args = parser.parse_args()

    config_path = args.config.resolve()
    config = json.loads(config_path.read_text())
    data_manifest_path = args.data_manifest.resolve()
    data_manifest = json.loads(data_manifest_path.read_text())
    reward_version = str(config["reward_version"])
    if reward_version not in SUPPORTED_REWARD_VERSIONS:
        raise RuntimeError(f"unsupported reward version: {reward_version}")
    if data_manifest["reward_version"] != reward_version:
        raise RuntimeError("data/reward version mismatch")
    expected = data_manifest["checksums"].get(args.data.name)
    actual = sha256(args.data)
    if expected != actual:
        raise RuntimeError(f"data hash mismatch: expected {expected}, got {actual}")
    locked_sft_adapter = (args.sft_adapter or Path(config["sft_adapter"])).resolve()
    adapter = (args.adapter or locked_sft_adapter).resolve()
    if args.stage == "a" and adapter != locked_sft_adapter:
        raise RuntimeError(f"stage A must start from the locked SFT adapter: {locked_sft_adapter}")
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"missing adapter: {adapter}")

    stage = config[f"stage_{args.stage}"]
    max_steps = args.max_steps or int(stage["max_steps"])
    eval_hash = sha256(args.eval_data) if args.eval_data else None
    if args.eval_data and data_manifest["checksums"].get(args.eval_data.name) != eval_hash:
        raise RuntimeError("eval data hash mismatch")
    run_spec = {
        "schema_version": config["schema_version"], "reward_version": reward_version,
        "config": str(config_path), "config_sha256": sha256(config_path),
        "reward_source_sha256": sha256(REWARD_SOURCE),
        **({"strict_reward_source_sha256": sha256(ROOT / "experiments/rewards/cyber_reward_v5.py")} if args.variant == "v5" else {}),
        "stage": args.stage, "variant": args.variant, "seed": args.seed,
        "data": str(args.data), "data_sha256": actual, "adapter": str(adapter),
        "locked_sft_adapter": str(locked_sft_adapter),
        "eval_data": str(args.eval_data) if args.eval_data else None, "eval_data_sha256": eval_hash,
        "adapter_config_sha256": sha256(adapter / "adapter_config.json"),
        "max_steps": max_steps, "parameters": {**config["common"], **stage},
    }
    fingerprint = hashlib.sha256(json.dumps(run_spec, sort_keys=True).encode()).hexdigest()
    run_spec["fingerprint"] = fingerprint
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != run_spec:
        raise RuntimeError("output directory contains a run with a different fingerprint")
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        temporary = manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(run_spec, indent=2, sort_keys=True) + "\n")
        os.replace(temporary, manifest_path)

    rows = load_rows(args.data, reward_version)
    eval_rows = load_rows(args.eval_data, reward_version) if args.eval_data else None
    tokenizer = AutoTokenizer.from_pretrained(config["base_model"], trust_remote_code=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    quantization = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base = AutoModelForCausalLM.from_pretrained(
        config["base_model"], quantization_config=quantization, torch_dtype=torch.bfloat16,
        device_map={"": local_rank}, trust_remote_code=False,
    )
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    # TRL normally computes PEFT KL with all adapters disabled, which would
    # anchor this run to raw Qwen3.  Keep an immutable copy of the initialization
    # adapter and make TRL's reference context select that copy instead.
    model.load_adapter(adapter, adapter_name="sft_reference", is_trainable=False)
    model.set_adapter("default")

    @contextmanager
    def use_locked_reference_adapter():
        model.set_adapter("sft_reference")
        try:
            yield
        finally:
            model.set_adapter("default")

    model.disable_adapter = use_locked_reference_adapter
    model.config.use_cache = False
    # Qwen3 generation is corrupted when gradient checkpointing is active in
    # train mode with use_cache=False (valid first token followed by garbage to
    # max length). GRPO sampling itself is inference, so temporarily use the
    # model's normal eval/cache path and restore training state immediately.
    original_generate = model.generate

    def generate_for_grpo(*generation_args, **generation_kwargs):
        was_training = model.training
        previous_use_cache = model.config.use_cache
        model.eval()
        model.config.use_cache = True
        try:
            with torch.no_grad():
                return original_generate(*generation_args, **generation_kwargs)
        finally:
            model.config.use_cache = previous_use_cache
            model.train(was_training)

    if config["common"].get("generation_eval_mode"):
        model.generate = generate_for_grpo
    if not hasattr(model, "warnings_issued"):
        model.warnings_issued = {}

    common = config["common"]
    training_args = GRPOConfig(
        output_dir=str(args.output), do_train=True, max_steps=max_steps,
        learning_rate=float(stage["learning_rate"]), lr_scheduler_type=common["lr_scheduler_type"],
        warmup_ratio=float(common["warmup_ratio"]), per_device_train_batch_size=int(stage["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(stage["gradient_accumulation_steps"]),
        bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_backend="gloo", ddp_find_unused_parameters=False,
        max_prompt_length=int(common["max_prompt_length"]), max_completion_length=int(stage["max_completion_length"]),
        num_generations=int(stage["num_generations"]), temperature=0.8, top_p=0.95,
        beta=float(stage["beta"]), loss_type=common["loss_type"], scale_rewards=bool(common["scale_rewards"]),
        epsilon_high=float(common["epsilon_high"]) if common.get("epsilon_high") is not None else None,
        mask_truncated_completions=bool(common.get("mask_truncated_completions", False)),
        max_grad_norm=float(common["max_grad_norm"]), logging_steps=1,
        eval_strategy="steps" if args.eval_data else "no", eval_steps=100 if args.eval_data else None,
        per_device_eval_batch_size=2,
        # Set load_best_model_at_end after construction. Transformers 5.x
        # validates save_steps % eval_steps == 0, incorrectly rejecting our
        # safe schedule (save every 50, evaluate every 100), even though every
        # evaluation step has a checkpoint.
        # GRPOTrainer's built-in evaluation loop reports eval_loss but does not
        # execute reward functions, so eval_reward is not a valid best-model
        # metric here. Reward-based promotion is performed by the explicit dev
        # and frozen-eval stages in run_grpo_v2_full.sh.
        load_best_model_at_end=False, metric_for_best_model="loss" if args.eval_data else None,
        greater_is_better=False if args.eval_data else None,
        save_strategy="steps", save_steps=int(stage["save_steps"]), save_total_limit=int(common["save_total_limit"]),
        seed=args.seed, data_seed=args.seed, report_to="none", use_vllm=False,
    )
    if args.eval_data:
        training_args.load_best_model_at_end = True
    rewards = make_reward_functions(args.variant, tokenizer, int(stage["max_completion_length"]))
    trainer = GRPOTrainer(
        model=model, reward_funcs=rewards, args=training_args,
        train_dataset=Dataset.from_list(rows), processing_class=tokenizer,
        eval_dataset=Dataset.from_list(eval_rows) if eval_rows else None,
        callbacks=[CompleteCheckpointCallback(fingerprint)],
    )
    resume = latest_complete(args.output, fingerprint) if args.resume == "auto" else None
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if training_args.should_save:
        state_tmp = args.output / "trainer_state.json.tmp"
        trainer.state.save_to_json(str(state_tmp))
        os.replace(state_tmp, args.output / "trainer_state.json")
        final_tmp = args.output / "final.tmp"
        final = args.output / "final"
        if final_tmp.exists() or final.exists():
            raise RuntimeError("refusing to overwrite an existing final adapter")
        trainer.save_model(str(final_tmp))
        (final_tmp / ".complete").write_text(fingerprint + "\n")
        os.replace(final_tmp, final)


if __name__ == "__main__":
    main()
