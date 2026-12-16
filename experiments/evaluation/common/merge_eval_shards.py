#!/usr/bin/env python3
"""Merge deterministic evaluation shards and write the canonical summary."""
import argparse
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', required=True)
    parser.add_argument('--num-shards', required=True, type=int)
    args = parser.parse_args()
    out = Path(args.output)
    pred_dir = out / 'predictions'
    rows = []
    for index in range(args.num_shards):
        path = pred_dir / f'all_shard_{index}.jsonl'
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(json.loads(line) for line in path.open())
    if len({row['id'] for row in rows}) != len(rows):
        raise RuntimeError('Duplicate prediction ids across evaluation shards')
    rows.sort(key=lambda row: row['id'])
    with (pred_dir / 'all.jsonl').open('w') as sink:
        for row in rows:
            sink.write(json.dumps(row, ensure_ascii=False) + '\n')
    totals, correct = Counter(), Counter()
    for row in rows:
        totals[row['group']] += 1
        correct[row['group']] += bool(row['correct'])
    summary = {key: {'count': totals[key], 'correct': correct[key], 'accuracy': correct[key] / totals[key] if totals[key] else None} for key in sorted(totals)}
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n')
    for key in ['C-Eval Overall', 'C-Eval computer_network', 'CyberMetric', 'CTI-MCQ', 'CTI-RCM',
                'CTI-RCM-2021', 'CTI-VSP', 'CTI-ATE', 'CTI-TAA']:
        (out / (key.lower().replace(' ', '_').replace('-', '_') + '.json')).write_text(json.dumps(summary.get(key, {}), ensure_ascii=False, indent=2) + '\n')
    print(f'merged {len(rows)} predictions from {args.num_shards} shards')


if __name__ == '__main__':
    main()
