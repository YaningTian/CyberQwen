#!/usr/bin/env python3
"""Create the frozen C-Eval subset deterministically from the master eval set."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path('/disk/yaningtian/CyberQwen')
SOURCE = ROOT / 'data/eval/frozen_eval.jsonl'
OUT = ROOT / 'experiments/evaluation/sets/c_eval_frozen.jsonl'


def main() -> None:
    rows = [line for line in SOURCE.open() if json.loads(line)['benchmark'] == 'C-Eval']
    if len(rows) != 6911:
        raise RuntimeError(f'Expected 6911 C-Eval rows, found {len(rows)}')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT.with_suffix('.jsonl.tmp')
    temp.write_text(''.join(rows))
    temp.replace(OUT)
    print(f'wrote {len(rows)} rows; sha256={hashlib.sha256(OUT.read_bytes()).hexdigest()}')


if __name__ == '__main__':
    main()
