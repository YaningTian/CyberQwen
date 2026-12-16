#!/usr/bin/env python3
"""Apply the locked frozen-evaluation promotion thresholds."""
import argparse, json, os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--baseline", type=Path, required=True)
parser.add_argument("--candidate", type=Path, required=True)
parser.add_argument("--cti-bench", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
b = json.loads(args.baseline.read_text()); c = json.loads(args.candidate.read_text()); cti = json.loads(args.cti_bench.read_text())
keys = ["CyberMetric", "CTI-MCQ", "C-Eval computer_network"]
base_composite = sum(b[k]["accuracy"] for k in keys) / len(keys)
candidate_composite = sum(c[k]["accuracy"] for k in keys) / len(keys)
checks = {
    "security_composite_gain_ge_1pp": candidate_composite >= base_composite + .01,
    "ceval_overall_regression_le_0_5pp": c["C-Eval Overall"]["accuracy"] >= b["C-Eval Overall"]["accuracy"] - .005,
    "cybermetric_not_below_sft": c["CyberMetric"]["accuracy"] >= b["CyberMetric"]["accuracy"],
    "cti_official_task_metrics_present": all(k in cti for k in ('cti-rcm','cti-rcm-2021','cti-vsp','cti-ate','cti-taa')),
}
report = {"status": "PASS" if all(checks.values()) else "FAIL", "checks": checks,
          "baseline_security_composite": base_composite, "candidate_security_composite": candidate_composite,
          "candidate": c, "cti_bench_official": cti}
args.output.parent.mkdir(parents=True, exist_ok=True)
tmp = args.output.with_suffix(".tmp"); tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n"); os.replace(tmp, args.output)
print(json.dumps(report, indent=2))
raise SystemExit(0 if report["status"] == "PASS" else 2)
