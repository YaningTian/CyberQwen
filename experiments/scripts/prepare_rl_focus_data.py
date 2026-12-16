#!/usr/bin/env python3
"""Build a deterministic benchmark-oriented replay set without using eval labels."""
from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

ROOT = Path('/disk/yaningtian/CyberQwen')
SOURCE = ROOT / 'data/grpo_v2'
TARGET = ROOT / 'data/grpo_v2_rl_focus'
VERSION = 'cyber_reward_v2.3.0'
QUOTAS = {
    'mcq_cvss': 2500,
    'cwe': 1500,
    'attack': 600,
    'severity': 600,
    'mitigation_soc': 500,
    'secure_code': 300,
}
EXCLUDED = {'v2:secure:sft_false.json:3266', 'v2:secure:sft_false.json:3277'}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank(row: dict) -> str:
    return hashlib.sha256(f"rl-focus-v1:{row['id']}".encode()).hexdigest()


def main() -> None:
    rows = []
    for name in ('stage_a_train.jsonl', 'stage_b_train.jsonl'):
        rows.extend(json.loads(line) for line in (SOURCE / name).open())
    groups = defaultdict(list)
    for row in rows:
        if row['id'] not in EXCLUDED and row['family'] in QUOTAS:
            groups[row['family']].append(row)
    selected = []
    for family, count in QUOTAS.items():
        candidates = sorted(groups[family], key=rank)
        if len(candidates) < count:
            raise RuntimeError(f'{family}: {len(candidates)} < {count}')
        selected.extend(candidates[:count])
    selected.sort(key=rank)
    for row in selected:
        row['reward_version'] = VERSION

    dev = []
    for name in ('stage_a_dev.jsonl', 'stage_b_dev.jsonl'):
        dev.extend(json.loads(line) for line in (SOURCE / name).open())
    dev = [row for row in dev if row['family'] in QUOTAS]
    for row in dev:
        row['reward_version'] = VERSION

    TARGET.mkdir(parents=True, exist_ok=True)
    outputs = {'train.jsonl': selected, 'dev.jsonl': dev}
    checksums = {}
    for name, content in outputs.items():
        path = TARGET / name
        temporary = path.with_suffix('.jsonl.tmp')
        temporary.write_text(''.join(json.dumps(x, ensure_ascii=False, sort_keys=True) + '\n' for x in content))
        os.replace(temporary, path)
        checksums[name] = digest(path)
    manifest = {
        'schema_version': 'grpo_v2_rl_focus.1',
        'reward_version': VERSION,
        'seed': 42,
        'quotas': QUOTAS,
        'excluded_ids': sorted(EXCLUDED),
        'split_counts': {name: len(rows) for name, rows in outputs.items()},
        'checksums': checksums,
        'notes': ['No benchmark labels were used for selection.',
                  'Safety is excluded because prior diagnostics showed 100% correctness and zero variance.'],
    }
    path = TARGET / 'manifest.json'
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, path)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
