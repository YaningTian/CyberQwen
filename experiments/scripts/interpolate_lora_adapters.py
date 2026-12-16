#!/usr/bin/env python3
"""Interpolate two compatible LoRA adapters without touching the base model."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-adapter", type=Path, required=True)
    parser.add_argument("--candidate-adapter", type=Path, required=True)
    parser.add_argument("--alpha", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 <= args.alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output: {args.output}")

    base_config = json.loads((args.base_adapter / "adapter_config.json").read_text())
    candidate_config = json.loads((args.candidate_adapter / "adapter_config.json").read_text())
    compatibility_keys = ("base_model_name_or_path", "r", "lora_alpha")
    for key in compatibility_keys:
        if base_config.get(key) != candidate_config.get(key):
            raise ValueError(f"incompatible adapter config for {key}")
    if set(base_config.get("target_modules", [])) != set(candidate_config.get("target_modules", [])):
        raise ValueError("incompatible adapter config for target_modules")

    base = load_file(args.base_adapter / "adapter_model.safetensors", device="cpu")
    candidate = load_file(args.candidate_adapter / "adapter_model.safetensors", device="cpu")
    if base.keys() != candidate.keys():
        raise ValueError("adapter tensor keys differ")
    merged: dict[str, torch.Tensor] = {}
    for key in base:
        if base[key].shape != candidate[key].shape:
            raise ValueError(f"tensor shape differs for {key}")
        if torch.is_floating_point(base[key]):
            value = base[key].float().lerp(candidate[key].float(), args.alpha)
            merged[key] = value.to(candidate[key].dtype).contiguous()
        else:
            merged[key] = candidate[key].contiguous()

    args.output.mkdir(parents=True, exist_ok=True)
    save_file(merged, args.output / "adapter_model.safetensors")
    inference_files = {
        "adapter_config.json", "chat_template.jinja", "tokenizer.json",
        "tokenizer_config.json", "special_tokens_map.json",
    }
    for name in inference_files:
        source = args.candidate_adapter / name
        if source.is_file():
            shutil.copy2(source, args.output / name)
    manifest = {
        "base_adapter": str(args.base_adapter.resolve()),
        "candidate_adapter": str(args.candidate_adapter.resolve()),
        "alpha": args.alpha,
        "tensor_count": len(merged),
    }
    (args.output / "interpolation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


if __name__ == "__main__":
    main()
