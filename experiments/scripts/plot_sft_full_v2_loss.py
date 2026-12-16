#!/usr/bin/env python3
"""Plot the completed 3,846-step SFT run from its preserved training log."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager


ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "experiments/logs/full_v2_large.log"
REPORTS = ROOT / "experiments/reports"
END_MARKER = "2026-11-04T21:50:00+00:00 evaluating full 16,619-row SFT validation set"
TRAIN_PATTERN = re.compile(r"\{'loss': '([^']+)'[^}]*'epoch': '([^']+)'\}")
EVAL_PATTERN = re.compile(r"\{'eval_loss': '([^']+)'[^}]*'epoch': '([^']+)'\}")
STEP_PATTERN = re.compile(r"(\d+)/(?:3845|3846)")


def main() -> None:
    text = LOG.read_text(errors="replace")
    if END_MARKER not in text:
        raise RuntimeError("Cannot isolate the completed full SFT run")
    text = text.split(END_MARKER, 1)[0]

    # A restarted segment repeats steps 510–630; its later entry is authoritative.
    train: dict[int, float] = {}
    for match in TRAIN_PATTERN.finditer(text):
        preceding = text[max(0, match.start() - 300) : match.start()]
        steps = list(STEP_PATTERN.finditer(preceding))
        if not steps:
            raise RuntimeError("Training loss has no nearby progress step")
        train[int(steps[-1].group(1))] = float(match.group(1))

    eval_matches = list(EVAL_PATTERN.finditer(text))
    valid = {
        3846 if i == len(eval_matches) - 1 else 500 * (i + 1): float(match.group(1))
        for i, match in enumerate(eval_matches)
    }
    if len(train) != 384 or len(valid) != 8 or max(train) != 3840 or max(valid) != 3846:
        raise RuntimeError(f"Unexpected log coverage: train={len(train)}, valid={len(valid)}")

    REPORTS.mkdir(parents=True, exist_ok=True)
    csv_path = REPORTS / "sft_full_v2_loss_points.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("step", "train_loss", "validation_loss"))
        for step in sorted(set(train) | set(valid)):
            writer.writerow((step, train.get(step, ""), valid.get(step, "")))

    steps = sorted(train)
    values = [train[step] for step in steps]
    window = 15
    smooth = [sum(values[max(0, i - window + 1) : i + 1]) / min(i + 1, window) for i in range(len(values))]

    cjk_font = Path("/home/yaningtian/.fonts/NotoSerifCJKsc-Regular.otf")
    font_manager.fontManager.addfont(str(cjk_font))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(cjk_font)).get_name()
    figure, axis = plt.subplots(figsize=(11, 5.7))
    axis.plot(steps, values, color="#5695c3", alpha=0.28, linewidth=0.9, label="训练 loss（每 10 步）")
    axis.plot(steps, smooth, color="#176a9e", linewidth=2.3, label="训练 loss（15 点滑动平均）")
    axis.plot(sorted(valid), [valid[s] for s in sorted(valid)], color="#d97522", marker="o", linewidth=2,
              label="周期验证 loss（2,000 条 dev）")
    axis.set(title="CyberQwen 完整 SFT：训练与验证 loss", xlabel="更新步数", ylabel="Loss", xlim=(0, 3900))
    axis.grid(alpha=0.25)
    axis.legend(frameon=False)
    axis.text(0.99, -0.17, "来源：full_v2_large.log；恢复训练的重复步数保留较新记录", transform=axis.transAxes,
              ha="right", va="top", fontsize=9, color="#52616d")
    figure.tight_layout()
    output = REPORTS / "sft_full_v2_loss_curve.png"
    figure.savefig(output, dpi=180, bbox_inches="tight")

    axis.text(0.025, 0.075, "完整 SFT\n3,846 更新步", transform=axis.transAxes,
              ha="left", va="bottom", fontsize=13, fontweight="bold", color="#124766",
              bbox={"boxstyle": "round,pad=0.55", "facecolor": "#e9f2f7",
                    "edgecolor": "#176a9e", "linewidth": 1.5, "alpha": 0.95})
    stamped = REPORTS / "sft_full_v2_loss_curve_stamped.png"
    figure.savefig(stamped, dpi=180, bbox_inches="tight")
    print(f"{output}\n{stamped}\n{csv_path}\ntrain_points={len(train)}, validation_points={len(valid)}")


if __name__ == "__main__":
    main()
