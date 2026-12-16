#!/usr/bin/env python3
"""Create immutable Stage-B copies tagged for the v2.2 dense verifier reward."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/disk/yaningtian/CyberQwen")
SOURCE = ROOT / "data/grpo_v2"
TARGET = ROOT / "data/grpo_v2_dense"
VERSION = "cyber_reward_v2.2.0"
FILES = ("stage_b_train.jsonl", "stage_b_dev.jsonl")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def main() -> None:
    TARGET.mkdir(parents=True, exist_ok=True)
    checksums: dict[str, str] = {}
    counts: dict[str, int] = {}
    for name in FILES:
        destination = TARGET / name
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        rows = 0
        with (SOURCE / name).open() as source, temporary.open("w") as output:
            for line in source:
                row = json.loads(line)
                row["reward_version"] = VERSION
                output.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                rows += 1
        os.replace(temporary, destination)
        checksums[name] = digest(destination)
        counts[name] = rows
    manifest = {
        "schema_version": "grpo_v2_dense_data.1",
        "reward_version": VERSION,
        "source_manifest_sha256": digest(SOURCE / "manifest.json"),
        "checksums": checksums,
        "split_counts": counts,
        "notes": [
            "Content is byte-equivalent in semantic fields to data/grpo_v2 Stage B.",
            "Only reward_version differs, selecting dense exact-set-F1 verification for secure_code_static."
        ]
    }
    destination = TARGET / "manifest.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, destination)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
