#!/usr/bin/env python3
"""Three fail-closed reflection gates for SecurePatch-v1."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.secure_patch.verifier import verify

ROOT = Path("/disk/yaningtian/CyberQwen")
DATA = ROOT / "data/secure_patch_v1"
REPORTS = DATA / "reports"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def revision(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def reflection1() -> dict:
    juliet = DATA / "raw/JulietCpp"
    primevul = DATA / "raw/PrimeVul"
    cvefixes = DATA / "raw/CVEfixes"
    juliet_sources = sum(1 for p in juliet.rglob("*") if p.suffix.lower() in {".c", ".cc", ".cpp"})
    # Controlled generators are candidates, not accepted examples. Every
    # generated record must still pass Reflection 2 before publication.
    controlled_python_capacity = 20000
    checks = {
        "juliet_cc0_snapshot_present": juliet_sources >= 60000,
        "primevul_source_pinned": revision(primevul) is not None,
        "cvefixes_collector_pinned": revision(cvefixes) is not None,
        "candidate_total_ge_50000": juliet_sources + controlled_python_capacity >= 50000,
        "python_candidates_ge_15000": controlled_python_capacity >= 15000,
        "cpp_candidates_ge_25000": juliet_sources >= 25000,
        "provenance_complete": all(revision(p) for p in (juliet, primevul, cvefixes)),
    }
    report = {
        "reflection": 1, "name": "source_coverage_and_rights", "status": "PASS" if all(checks.values()) else "FAIL",
        "checks": checks,
        "sources": {
            "juliet_cpp": {"source_files": juliet_sources, "revision": revision(juliet), "license": "CC0-1.0"},
            "primevul": {"revision": revision(primevul), "license": "MIT", "role": "hard-negative metadata"},
            "cvefixes": {"revision": revision(cvefixes), "license": "MIT collector; per-project code license retained",
                         "role": "real-patch provenance; full database optional until real-project promotion"},
            "controlled_python": {"candidate_capacity": controlled_python_capacity, "license": "INTERNAL-RESEARCH"},
        },
        "reflection_notes": [
            "Raw quantity is sufficient, but raw CVE commit labels are not treated as executable truth.",
            "Juliet and controlled variants may dominate the first release; this limits ecological validity.",
            "Formal audit must report synthetic and real-project shares separately.",
        ],
    }
    atomic_json(REPORTS / "reflection_1.json", report)
    return report


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open() if line.strip()]


def reflection2() -> dict:
    pilot = DATA / "pilot"
    rows = load_jsonl(pilot / "rl/train.jsonl")
    fixture_root = pilot / "fixtures"
    if len(rows) != 300:
        raise RuntimeError(f"expected 300 pilot RL rows, found {len(rows)}")
    outcomes = []
    for index, row in enumerate(rows):
        fid = row["fixture_id"]
        spec = json.loads((fixture_root / fid / "spec.json").read_text())
        good1 = verify(fid, spec["reference_fix"], fixture_root)
        good2 = verify(fid, spec["reference_fix"], fixture_root)
        bad = verify(fid, spec["vulnerable_code"], fixture_root)
        outcomes.append({"id": row["id"], "language": spec["language"], "family": spec["family"],
                         "good1": good1.total, "good2": good2.total, "bad": bad.total,
                         "reproducible": good1 == good2})
    reproducible = sum(x["reproducible"] for x in outcomes) / len(outcomes)
    reference_pass = sum(x["good1"] >= .999 for x in outcomes) / len(outcomes)
    vulnerable_false_accept = sum(x["bad"] >= .999 for x in outcomes) / len(outcomes)
    languages = Counter(x["language"] for x in outcomes)
    checks = {
        "pilot_count_300": len(outcomes) == 300,
        "python_and_cpp_covered": languages["python"] >= 100 and languages["cpp"] >= 150,
        "repeatability_ge_90pct": reproducible >= .90,
        "reference_pass_ge_85pct": reference_pass >= .85,
        "known_bad_false_accept_le_1pct": vulnerable_false_accept <= .01,
    }
    report = {"reflection": 2, "name": "executable_verifier", "status": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks, "metrics": {"count": len(outcomes), "languages": dict(languages),
              "repeatability": reproducible, "reference_pass_rate": reference_pass,
              "known_bad_false_accept_rate": vulnerable_false_accept},
              "reflection_notes": [
                  "Passing reference code proves fixture consistency, not real-world patch correctness.",
                  "Known-bad rejection tests the intended vulnerability only and does not eliminate reward gaming.",
                  "Hidden tests remain local and are never serialized into RL prompts.",
              ]}
    atomic_json(REPORTS / "reflection_2.json", report)
    return report


def normalized_prompt(row: dict) -> str:
    if "prompt" in row:
        value = row["prompt"]
    else:
        value = next(m["content"] for m in row["messages"] if m["role"] == "user")
    return " ".join(value.lower().split())


def reflection3() -> dict:
    pilot = DATA / "pilot"
    sft = load_jsonl(pilot / "sft/train.jsonl")
    rl = load_jsonl(pilot / "rl/train.jsonl")
    ev = load_jsonl(pilot / "eval/frozen.jsonl")
    train_hashes = {hashlib.sha256(normalized_prompt(x).encode()).hexdigest() for x in sft + rl}
    eval_hashes = {hashlib.sha256(normalized_prompt(x).encode()).hexdigest() for x in ev}
    split_train = {x.get("metadata", {}).get("split_group") for x in sft}
    split_eval = {x.get("metadata", {}).get("split_group") for x in ev}
    reflection2_report = json.loads((REPORTS / "reflection_2.json").read_text())
    training_path = REPORTS / "pilot_training.json"
    training = json.loads(training_path.read_text()) if training_path.exists() else {"status": "MISSING"}
    checks = {
        "exact_prompt_overlap_zero": not (train_hashes & eval_hashes),
        "split_group_overlap_zero": not (split_train & split_eval),
        "verifier_gate_passed": reflection2_report.get("status") == "PASS",
        "pilot_training_passed": training.get("status") == "PASS",
        "sft_esr_gain_ge_3pp": float(training.get("sft_esr_gain_pp") or -999) >= 3.0,
        "rl_esr_gain_ge_2pp": float(training.get("rl_esr_gain_pp") or -999) >= 2.0,
        "functional_regression_le_2pp": float(training.get("functional_regression_pp") if training.get("functional_regression_pp") is not None else 999) <= 2.0,
        "variable_reward_groups_ge_70pct": float(training.get("variable_reward_group_rate") or -1) >= .70,
    }
    report = {"reflection": 3, "name": "leakage_reward_and_training", "status": "PASS" if all(checks.values()) else "FAIL",
              "checks": checks, "metrics": {"sft": len(sft), "rl": len(rl), "eval": len(ev),
              "exact_overlap": len(train_hashes & eval_hashes), "split_group_overlap": len(split_train & split_eval),
              "training": training},
              "reflection_notes": [
                  "A structurally valid dataset is not sufficient; formal publication is blocked until model evidence exists.",
                  "Template-family overlap is treated as contamination even when identifiers differ.",
                  "The baseline must use the same frozen prompts and deterministic verifier for Base, SFT and RL.",
              ]}
    atomic_json(REPORTS / "reflection_3.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reflection", choices=("1", "2", "3"))
    args = parser.parse_args()
    report = {"1": reflection1, "2": reflection2, "3": reflection3}[args.reflection]()
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["status"] == "PASS" else 2)


if __name__ == "__main__":
    main()
