#!/usr/bin/env python3
"""Aggregate trainer_state metrics used by the GRPO v2 promotion gate."""
from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    index = min(len(values) - 1, math.ceil(fraction * len(values)) - 1)
    return values[index]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root_state = args.run / "trainer_state.json"
    states = [root_state] if root_state.is_file() else sorted(
        args.run.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[-1]))
    if not states:
        raise SystemExit("no checkpoint trainer_state.json found")
    state = json.loads(states[-1].read_text())
    logs = [x for x in state["log_history"] if "loss" in x]
    series = lambda key: [float(x[key]) for x in logs if key in x and math.isfinite(float(x[key]))]
    kl = series("kl")
    zero = series("frac_reward_zero_std")
    clipped = series("completions/clipped_ratio")
    grad = series("grad_norm")
    report = {
        "checkpoint": str(states[-1].parent), "steps_logged": len(logs),
        "last_step": logs[-1].get("step") if logs else None,
        "frac_reward_zero_std_mean": statistics.fmean(zero) if zero else None,
        "frac_reward_zero_std_last": zero[-1] if zero else None,
        "truncated_ratio_mean": statistics.fmean(clipped) if clipped else None,
        "kl_median": statistics.median(kl) if kl else None,
        "kl_p95": percentile(kl, .95), "grad_norm_max": max(grad) if grad else None,
        "has_non_finite": any(not math.isfinite(float(v)) for x in logs for v in x.values() if isinstance(v, (int, float))),
        "reward_components": {k: series(k) for k in sorted({key for x in logs for key in x if key.startswith("rewards/")})},
        "loss": series("loss"), "reward": series("reward"), "reward_std": series("reward_std"), "kl": kl,
    }
    output = args.output or args.run / "training_metrics.json"
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    temporary.replace(output)
    print(json.dumps({k: v for k, v in report.items() if not isinstance(v, list) and k != "reward_components"}, indent=2))


if __name__ == "__main__":
    main()
