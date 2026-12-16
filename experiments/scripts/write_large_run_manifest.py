#!/usr/bin/env python3
"""Write a reproducibility manifest without importing CUDA libraries."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


parser = argparse.ArgumentParser()
parser.add_argument("--phase", required=True)
parser.add_argument("--config", type=Path, required=True)
parser.add_argument("--data", type=Path, action="append", default=[])
parser.add_argument("--adapter", type=Path)
parser.add_argument("--gpus", required=True)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

manifest = {
    "created_at": datetime.now(timezone.utc).isoformat(),
    "phase": args.phase,
    "config": {"path": str(args.config.resolve()), "sha256": sha256(args.config)},
    "data": [{"path": str(path.resolve()), "sha256": sha256(path),
              "lines": sum(1 for _ in path.open())} for path in args.data],
    "adapter": str(args.adapter.resolve()) if args.adapter else None,
    "cuda_visible_devices": args.gpus,
    "versions": {},
}
inventory = subprocess.run(
    ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name,memory.free,utilization.gpu",
     "--format=csv,noheader,nounits"], text=True, capture_output=True,
)
manifest["gpu_inventory"] = inventory.stdout.splitlines() if inventory.returncode == 0 else []
for distribution in ("torch", "transformers", "trl", "llamafactory", "peft", "datasets"):
    try:
        manifest["versions"][distribution] = importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        manifest["versions"][distribution] = None
args.output.parent.mkdir(parents=True, exist_ok=True)
temporary = args.output.with_suffix(args.output.suffix + ".tmp")
temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
os.replace(temporary, args.output)
print(json.dumps(manifest, indent=2))
