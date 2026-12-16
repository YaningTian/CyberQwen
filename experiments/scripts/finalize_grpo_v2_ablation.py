#!/usr/bin/env python3
"""Require the selected reward to pass again under the locked second seed."""
import argparse, json, os
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--primary", type=Path, required=True)
parser.add_argument("--replicate", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
primary = json.loads(args.primary.read_text()); replicate = json.loads(args.replicate.read_text())
p = primary.get("winner"); r = replicate.get("winner")
ok = primary.get("status") == replicate.get("status") == "PASS" and p and r and p["variant"] == r["variant"]
report = {"status": "PASS" if ok else "FAIL", "winner_variant": p["variant"] if ok else None,
          "primary": primary, "replicate": replicate, "second_seed_status": "PASS" if ok else "FAIL"}
args.output.parent.mkdir(parents=True, exist_ok=True)
tmp = args.output.with_suffix(".json.tmp"); tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n"); os.replace(tmp, args.output)
print(json.dumps({"status": report["status"], "winner_variant": report["winner_variant"]}, indent=2))
raise SystemExit(0 if ok else 2)
