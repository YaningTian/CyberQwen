#!/usr/bin/env python3
"""Score CTI technique extraction using set precision/recall/F1, not text equality."""
import argparse, json, os, re
from pathlib import Path

ID = re.compile(r"(?<![A-Z0-9])T\d{4}(?:\.\d{3})?(?!\d)", re.I)
parser = argparse.ArgumentParser()
parser.add_argument("--eval-file", type=Path, required=True)
parser.add_argument("--predictions", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
truth = {x["id"]: x for x in map(json.loads, args.eval_file.open())}
tp = fp = fn = exact = count = 0
for pred in map(json.loads, args.predictions.open()):
    row = truth[pred["id"]]
    expected = {x.upper() for x in ID.findall(str(row.get("answer", "")))}
    if not expected:
        continue
    actual = {x.upper() for x in ID.findall(str(pred.get("raw_prediction", "")))}
    tp += len(expected & actual); fp += len(actual - expected); fn += len(expected - actual)
    exact += actual == expected; count += 1
precision = tp / (tp + fp) if tp + fp else 0.0
recall = tp / (tp + fn) if tp + fn else 0.0
report = {"metric": "micro_set_f1", "count": count, "true_positive": tp, "false_positive": fp,
          "false_negative": fn, "precision": precision, "recall": recall,
          "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
          "set_exact_match": exact / count if count else 0.0}
args.output.parent.mkdir(parents=True, exist_ok=True)
tmp = args.output.with_suffix(".tmp"); tmp.write_text(json.dumps(report, indent=2) + "\n"); os.replace(tmp, args.output)
print(json.dumps(report, indent=2))
