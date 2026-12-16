#!/usr/bin/env python3
"""Validate the frozen SFT inputs and build a deterministic stratified dev set."""
from __future__ import annotations

import collections
import hashlib
import json
import os
from pathlib import Path

ROOT = Path("/disk/yaningtian/CyberQwen")
TRAIN = ROOT / "data/sft/train.jsonl"
VALID = ROOT / "data/sft/valid.jsonl"
DATASET_MANIFEST = ROOT / "data/dataset_manifest.json"
OUT = ROOT / "experiments/datasets_full_v2"
DEV_SIZE = 2000
SEED = 42


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def load(path: Path) -> list[dict]:
    with path.open() as source:
        return [json.loads(line) for line in source]


def stratum(row: dict) -> tuple[str, str, str]:
    metadata = row.get("metadata", {})
    return (
        str(metadata.get("domain", "")),
        str(metadata.get("task", "")),
        str(metadata.get("source", "")),
    )


def deterministic_rank(row: dict) -> str:
    identity = f"{SEED}:{row.get('id', '')}"
    return hashlib.sha256(identity.encode()).hexdigest()


def stratified_sample(rows: list[dict], size: int) -> list[dict]:
    groups: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    for row in rows:
        groups[stratum(row)].append(row)
    if len(groups) > size:
        raise RuntimeError("dev size is smaller than the number of source strata")

    # Every source stratum is represented, then the remaining quota is assigned
    # proportionally using largest remainders.
    allocation = {key: 1 for key in groups}
    remaining = size - len(groups)
    capacity = sum(len(value) - 1 for value in groups.values())
    fractions = []
    for key, values in groups.items():
        exact = remaining * (len(values) - 1) / capacity if capacity else 0.0
        extra = int(exact)
        allocation[key] += extra
        fractions.append((exact - extra, key))
    missing = size - sum(allocation.values())
    for _, key in sorted(fractions, key=lambda item: (-item[0], item[1]))[:missing]:
        allocation[key] += 1

    selected = []
    for key in sorted(groups):
        ranked = sorted(groups[key], key=lambda row: (deterministic_rank(row), row.get("id", "")))
        selected.extend(ranked[: allocation[key]])
    return sorted(selected, key=lambda row: (deterministic_rank(row), row.get("id", "")))


def counts(rows: list[dict], field: str) -> dict[str, int]:
    return dict(sorted(collections.Counter(str(row.get("metadata", {}).get(field, "")) for row in rows).items()))


def main() -> None:
    manifest = json.loads(DATASET_MANIFEST.read_text())
    expected = {
        TRAIN: (92300, manifest["hashes"]["data/sft/train.jsonl"]),
        VALID: (16619, manifest["hashes"]["data/sft/valid.jsonl"]),
    }
    loaded = {}
    for path, (expected_count, expected_hash) in expected.items():
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            raise RuntimeError(f"hash mismatch for {path}: {actual_hash} != {expected_hash}")
        rows = load(path)
        if len(rows) != expected_count:
            raise RuntimeError(f"count mismatch for {path}: {len(rows)} != {expected_count}")
        loaded[path] = rows

    train_domains = counts(loaded[TRAIN], "domain")
    if train_domains != {"cybersecurity": 23075, "general": 69225}:
        raise RuntimeError(f"unexpected SFT train domain counts: {train_domains}")

    dev = stratified_sample(loaded[VALID], DEV_SIZE)
    if len({row["id"] for row in dev}) != DEV_SIZE:
        raise RuntimeError("duplicate IDs in periodic dev sample")

    OUT.mkdir(parents=True, exist_ok=True)
    dev_text = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in dev)
    atomic_text(OUT / "dev.jsonl", dev_text)
    dataset_info = {
        "cyberqwen_full_train": {
            "file_name": str(TRAIN), "formatting": "openai", "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        },
        "cyberqwen_full_dev": {
            "file_name": "dev.jsonl", "formatting": "openai", "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        },
        "cyberqwen_full_valid": {
            "file_name": str(VALID), "formatting": "openai", "columns": {"messages": "messages"},
            "tags": {"role_tag": "role", "content_tag": "content", "user_tag": "user",
                     "assistant_tag": "assistant", "system_tag": "system"},
        },
    }
    atomic_text(OUT / "dataset_info.json", json.dumps(dataset_info, ensure_ascii=False, indent=2) + "\n")
    report = {
        "status": "PASS", "seed": SEED,
        "train": {"count": len(loaded[TRAIN]), "sha256": sha256(TRAIN),
                  "domains": train_domains, "tasks": counts(loaded[TRAIN], "task")},
        "periodic_dev": {"count": len(dev), "sha256": sha256(OUT / "dev.jsonl"),
                         "domains": counts(dev, "domain"), "tasks": counts(dev, "task"),
                         "source_strata": len({stratum(row) for row in dev})},
        "full_valid": {"count": len(loaded[VALID]), "sha256": sha256(VALID),
                       "domains": counts(loaded[VALID], "domain")},
    }
    atomic_text(OUT / "manifest.json", json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
