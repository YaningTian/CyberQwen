#!/usr/bin/env python3
"""Wait for a stable set of idle GPUs and print their CUDA ordinals."""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from io import StringIO


def command(*args: str) -> str:
    result = subprocess.run(args, check=True, text=True, capture_output=True)
    return result.stdout


def gpu_rows() -> list[dict]:
    text = command(
        "nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,memory.free,utilization.gpu",
        "--format=csv,noheader,nounits",
    )
    rows = []
    # CUDA omits the faulty GPU while nvidia-smi preserves physical indices.
    # The position in this successful-device list is therefore the CUDA ordinal.
    for cuda_ordinal, fields in enumerate(csv.reader(StringIO(text), skipinitialspace=True)):
        if len(fields) != 6:
            continue
        physical, uuid, bus, name, free, util = fields
        rows.append({"cuda_ordinal": cuda_ordinal, "physical_index": int(physical),
                     "uuid": uuid, "pci_bus_id": bus, "name": name,
                     "memory_free_mib": int(free), "utilization": int(util)})
    return rows


def compute_uuids() -> set[str]:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader,nounits"],
        text=True, capture_output=True,
    )
    if result.returncode != 0:
        return set()
    active = set()
    for fields in csv.reader(StringIO(result.stdout), skipinitialspace=True):
        if len(fields) >= 2 and fields[1].strip().isdigit():
            active.add(fields[0].strip())
    return active


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--min-free-mib", type=int, default=20480)
    parser.add_argument("--max-utilization", type=int, default=5)
    parser.add_argument("--stable-seconds", type=int, default=600)
    parser.add_argument("--poll-seconds", type=int, default=60)
    args = parser.parse_args()
    if args.count < 1:
        raise ValueError("count must be positive")

    stable_key = None
    stable_since = None
    while True:
        try:
            rows = gpu_rows()
            active = compute_uuids()
            eligible = [row for row in rows if row["name"].endswith("RTX 4090")
                        and row["memory_free_mib"] >= args.min_free_mib
                        and row["utilization"] < args.max_utilization
                        and row["uuid"] not in active]
            # Prefer the most free memory, then stable physical numbering.
            chosen = sorted(eligible, key=lambda row: (-row["memory_free_mib"], row["physical_index"]))[:args.count]
            key = tuple(sorted(row["uuid"] for row in chosen)) if len(chosen) == args.count else None
            now = time.monotonic()
            if key is None or key != stable_key:
                stable_key, stable_since = key, now if key is not None else None
            stable_for = int(now - stable_since) if stable_since is not None else 0
            print(json.dumps({"event": "gpu_wait", "eligible": eligible, "chosen": chosen,
                              "stable_seconds": stable_for}, sort_keys=True), file=sys.stderr, flush=True)
            if key is not None and stable_for >= args.stable_seconds:
                chosen = sorted(chosen, key=lambda row: row["physical_index"])
                print(",".join(str(row["cuda_ordinal"]) for row in chosen), flush=True)
                return
        except Exception as exc:
            stable_key = stable_since = None
            print(json.dumps({"event": "gpu_wait_error", "error": repr(exc)}), file=sys.stderr, flush=True)
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
