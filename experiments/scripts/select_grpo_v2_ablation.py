#!/usr/bin/env python3
"""Fail-closed selector for the three locked GRPO v2 reward ablations."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", action="append", required=True, help="variant:run_dir:dev_metrics")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidates = []
    for spec in args.candidate:
        variant, run_dir, dev_path = spec.split(":", 2)
        train = json.loads((Path(run_dir) / "training_metrics.json").read_text())
        dev = json.loads(Path(dev_path).read_text())
        checks = {
            "reward_zero_variance_le_70pct": train["frac_reward_zero_std_mean"] is not None and train["frac_reward_zero_std_mean"] <= .70,
            "parse_rate_ge_95pct": dev["parse_rate"] >= .95,
            "truncated_ratio_le_5pct": dev["truncated_ratio"] <= .05,
            "kl_median_in_range": train["kl_median"] is not None and .05 <= train["kl_median"] <= .5,
            "kl_p95_lt_1_5": train["kl_p95"] is not None and train["kl_p95"] < 1.5,
            "finite": not train["has_non_finite"],
            "dev_gain_ge_1pp": dev["accuracy"] >= baseline["accuracy"] + .01,
        }
        candidates.append({"variant": variant, "run_dir": run_dir, "dev_metrics": dev_path,
                           "accuracy": dev["accuracy"], "checks": checks, "pass": all(checks.values())})
    eligible = [x for x in candidates if x["pass"]]
    winner = max(eligible, key=lambda x: x["accuracy"]) if eligible else None
    report = {"status": "PASS" if winner else "FAIL", "baseline_accuracy": baseline["accuracy"],
              "winner": winner, "candidates": candidates,
              "requires_second_seed": bool(winner), "second_seed_status": "PENDING" if winner else "NOT_RUN"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, args.output)
    print(json.dumps(report, indent=2))
    if not winner:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
