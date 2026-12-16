#!/usr/bin/env python3
"""Select SFT, Stage A, or Stage B without allowing a regressed model to win."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--sft", type=Path, required=True)
parser.add_argument("--stage-a", type=Path)
parser.add_argument("--stage-a-quality", type=Path)
parser.add_argument("--stage-a-gate", type=Path)
parser.add_argument("--stage-b", type=Path)
parser.add_argument("--stage-b-quality", type=Path)
parser.add_argument("--stage-b-gate", type=Path)
parser.add_argument("--old-sft", type=Path)
parser.add_argument("--old-stage-a", type=Path)
parser.add_argument("--old-stage-b", type=Path)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

KEYS = ("CyberMetric", "CTI-MCQ", "C-Eval computer_network")


def read(path: Path | None) -> dict | None:
    return json.loads(path.read_text()) if path and path.is_file() else None


def composite(summary: dict) -> float:
    return sum(summary[key]["accuracy"] for key in KEYS) / len(KEYS)


def metrics(summary: dict | None) -> dict | None:
    if summary is None:
        return None
    return {key: summary[key]["accuracy"] for key in (*KEYS, "C-Eval Overall")}


sft = read(args.sft)
stage_a, stage_b = read(args.stage_a), read(args.stage_b)
a_quality, b_quality = read(args.stage_a_quality), read(args.stage_b_quality)
a_gate, b_gate = read(args.stage_a_gate), read(args.stage_b_gate)

a_eligible = bool(stage_a and a_quality and a_gate and
                  a_quality["status"] == "PASS" and a_gate["status"] == "PASS")
b_eligible = bool(stage_b and b_quality and b_gate and
                  b_quality["status"] == "PASS" and b_gate["status"] == "PASS")

selected = "sft"
reason = "no GRPO stage passed both quality and frozen-evaluation gates"
if a_eligible:
    selected, reason = "stage_a", "Stage A passed all gates"
if b_eligible and stage_a and composite(stage_b) >= composite(stage_a):
    selected, reason = "stage_b", "Stage B passed all gates without lowering the security composite"
elif b_eligible and stage_a:
    reason = ("Stage B passed absolute gates but regressed versus Stage A; retaining Stage A"
              if a_eligible else
              "Stage B passed absolute gates but regressed versus ineligible Stage A; retaining SFT")

summaries = {
    "new_sft": metrics(sft), "new_stage_a": metrics(stage_a), "new_stage_b": metrics(stage_b),
    "old_sft": metrics(read(args.old_sft)), "old_stage_a": metrics(read(args.old_stage_a)),
    "old_stage_b": metrics(read(args.old_stage_b)),
}
baseline_metrics = summaries["new_sft"]
for name, values in list(summaries.items()):
    if values is not None and name != "new_sft":
        values["delta_vs_new_sft"] = {key: values[key] - baseline_metrics[key] for key in baseline_metrics}

report = {
    "status": "PASS" if selected != "sft" else "FAIL",
    "selected": selected,
    "reason": reason,
    "eligibility": {"stage_a": a_eligible, "stage_b": b_eligible},
    "summaries": summaries,
}
args.output.parent.mkdir(parents=True, exist_ok=True)
temporary = args.output.with_suffix(args.output.suffix + ".tmp")
temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
os.replace(temporary, args.output)
print(json.dumps(report, indent=2))
