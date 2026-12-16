#!/usr/bin/env python3
"""Fail-closed audit for the frozen GRPO v2 training snapshot."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("/disk/yaningtian/CyberQwen")
DATA = ROOT / "data/grpo_v2"
TARGETS = {"cwe": 5000, "severity": 2400, "attack": 2400, "mcq_cvss": 4000,
           "secure_code": 3000, "mitigation_soc": 2000, "safety": 1200}
REQUIRED = {"id", "family", "stage", "task_type", "prompt", "ground_truth", "verifier",
            "verifier_payload", "output_contract", "source_group", "provenance", "reward_version"}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized_hash(value: str) -> str:
    normalized = re.sub(r"\s+", " ", value).strip().lower()
    return hashlib.sha256(normalized.encode()).hexdigest()


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def main() -> None:
    failures: list[str] = []
    manifest = json.loads((DATA / "manifest.json").read_text())
    all_rows = rows(DATA / "all.jsonl")
    if len(all_rows) != 20000:
        failures.append(f"total={len(all_rows)}")
    if Counter(x["family"] for x in all_rows) != Counter(TARGETS):
        failures.append("family quotas differ")
    for name, expected in manifest["checksums"].items():
        actual = digest(DATA / name)
        if actual != expected:
            failures.append(f"checksum {name}: {actual} != {expected}")
    for index, row in enumerate(all_rows):
        missing = REQUIRED - row.keys()
        if missing:
            failures.append(f"row {index} missing {sorted(missing)}")
        for field in ("verifier_payload", "output_contract", "provenance"):
            try:
                value = json.loads(row[field])
                if not isinstance(value, dict):
                    raise ValueError
            except (ValueError, TypeError, json.JSONDecodeError):
                failures.append(f"row {index} invalid {field}")
    ids = [x["id"] for x in all_rows]
    prompt_hashes = [normalized_hash(x["prompt"]) for x in all_rows]
    if len(set(ids)) != len(ids):
        failures.append("duplicate id")
    if len(set(prompt_hashes)) != len(prompt_hashes):
        failures.append("duplicate normalized prompt")
    train = rows(DATA / "stage_a_train.jsonl") + rows(DATA / "stage_b_train.jsonl")
    dev = rows(DATA / "stage_a_dev.jsonl") + rows(DATA / "stage_b_dev.jsonl")
    overlap = {x["source_group"] for x in train} & {x["source_group"] for x in dev}
    if overlap:
        failures.append(f"train/dev source group overlap={len(overlap)}")
    eval_hashes = {normalized_hash(json.loads(line)["prompt"]) for line in (ROOT / "data/eval/frozen_eval.jsonl").open()}
    contamination = set(prompt_hashes) & eval_hashes
    if contamination:
        failures.append(f"frozen eval exact contamination={len(contamination)}")
    ablation = rows(DATA / "ablation_train.jsonl")
    if len(ablation) != 2400 or not {x["id"] for x in ablation} <= {x["id"] for x in train}:
        failures.append("invalid ablation subset")
    report = {
        "status": "FAIL" if failures else "PASS", "failures": failures,
        "total": len(all_rows), "family_counts": Counter(x["family"] for x in all_rows),
        "train": len(train), "dev": len(dev), "source_group_overlap": len(overlap),
        "duplicate_ids": len(ids) - len(set(ids)),
        "duplicate_normalized_prompts": len(prompt_hashes) - len(set(prompt_hashes)),
        "frozen_eval_exact_contamination": len(contamination),
        "reward_version": manifest["reward_version"],
        "secure_code_verifier_modes": manifest["secure_code_verifier_modes"],
    }
    out = ROOT / "experiments/reports/grpo_v2_data_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True, default=dict) + "\n")
    temporary.replace(out)
    print(json.dumps(report, indent=2, default=dict))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
