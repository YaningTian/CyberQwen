"""Rescore identical held-out predictions with legacy exact and strict verifiers."""
import json
from pathlib import Path
from experiments.rewards.cyber_reward_v5 import score, strict_code

ROOT = Path('/disk/yaningtian/CyberQwen')
RUN = ROOT/'experiments/results/reward_revision_20261124'
truth = {x['id']: x for x in map(json.loads, (RUN/'stage_b_dev.jsonl').open())}
summary = {}
for label in ('baseline', 'control', 'strict_dense'):
    result_dir = RUN/('baseline_batch8' if label == 'baseline' else label)
    predictions = [json.loads(x) for x in (result_dir/'predictions.jsonl').open()]
    assert len(predictions) == len(truth) == 250
    assert {p['id'] for p in predictions} == set(truth)
    values = [score(p['completion'], truth[p['id']]['ground_truth'], truth[p['id']]['task_type']) for p in predictions]
    code = [p for p in predictions if truth[p['id']]['task_type'] == 'secure_code_static']
    summary[label] = dict(count=len(values), strict_exact_accuracy=sum(x >= .999 for x in values)/len(values),
                          strict_mean_correctness=sum(values)/len(values),
                          code_schema_valid=sum(strict_code(p['completion']) is not None for p in code)/len(code),
                          legacy_metrics=json.loads((result_dir/'metrics.json').read_text()))
(RUN/'comparison.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
