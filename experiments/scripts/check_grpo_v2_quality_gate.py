#!/usr/bin/env python3
"""Gate a GRPO stage on training stability and verifier-dev behavior."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--stage", choices=("a", "b"), required=True)
parser.add_argument("--training", type=Path, required=True)
parser.add_argument("--dev", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

training = json.loads(args.training.read_text())
dev = json.loads(args.dev.read_text())
zero_std_limit = 0.70 if args.stage == "a" else 0.75
checks = {
    "finite": not training["has_non_finite"],
    "parse_rate_ge_95pct": dev["parse_rate"] >= 0.95,
    "dev_truncated_ratio_le_5pct": dev["truncated_ratio"] <= 0.05,
    "train_truncated_ratio_le_5pct": training["truncated_ratio_mean"] <= 0.05,
    f"reward_zero_variance_le_{int(zero_std_limit * 100)}pct":
        training["frac_reward_zero_std_mean"] <= zero_std_limit,
}
report = {
    "status": "PASS" if all(checks.values()) else "FAIL",
    "stage": args.stage,
    "checks": checks,
    "training": {key: training[key] for key in (
        "last_step", "has_non_finite", "frac_reward_zero_std_mean",
        "truncated_ratio_mean", "kl_median", "kl_p95")},
    "dev": {key: dev[key] for key in (
        "count", "accuracy", "parse_rate", "truncated_ratio", "mean_length", "mean_reward")},
}
args.output.parent.mkdir(parents=True, exist_ok=True)
temporary = args.output.with_suffix(args.output.suffix + ".tmp")
temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
os.replace(temporary, args.output)
print(json.dumps(report, indent=2))
raise SystemExit(0 if report["status"] == "PASS" else 2)
