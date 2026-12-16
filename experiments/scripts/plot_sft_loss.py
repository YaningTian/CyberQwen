#!/usr/bin/env python3
"""Render the current SFT training/evaluation loss history from checkpoints."""
from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path("/disk/yaningtian/CyberQwen")
OUT = ROOT / "experiments/reports/sft_loss_curve.png"


def main() -> None:
    states = sorted((ROOT / "outputs/sft_overnight").glob("checkpoint-*/trainer_state.json"))
    points: dict[int, dict] = {}
    for path in states:
        for row in json.loads(path.read_text()).get("log_history", []):
            if "step" in row:
                points[int(row["step"])] = row

    # The active run may have reported losses after its latest checkpoint.  Fold
    # those terminal log entries in as well, keeping the newest occurrence for
    # each step (important after a checkpoint resume).
    log = ROOT / "experiments/logs/e1_sft_overnight.log"
    if log.exists():
        text = log.read_text(errors="replace")
        for match in re.finditer(
            r"(\d+)/500[^\n]{0,500}?\{'loss': '([0-9.]+)'", text
        ):
            points[int(match.group(1))] = {"loss": float(match.group(2))}

    train = sorted((step, row["loss"]) for step, row in points.items() if "loss" in row)
    valid = sorted((step, row["eval_loss"]) for step, row in points.items() if "eval_loss" in row)
    if not train:
        raise SystemExit("No training losses found")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.plot(*zip(*train), marker="o", linewidth=2, label="train loss")
    if valid:
        axis.plot(*zip(*valid), marker="s", linewidth=2, label="validation loss")
    axis.set(xlabel="global step", ylabel="loss", title="CyberQwen SFT loss")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUT, dpi=160)
    print(OUT)


if __name__ == "__main__":
    main()
