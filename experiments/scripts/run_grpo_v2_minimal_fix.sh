#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp" HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"
run=outputs/grpo_v2_minimal/v3_fixed_seed42
result=experiments/results/grpo_v2_minimal/v3_fixed_seed42
CUDA_VISIBLE_DEVICES=5,6 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  experiments/scripts/run_grpo_v2.py --stage a --variant v3 --data data/grpo_v2/ablation_train.jsonl \
  --output "$run" --max-steps 120 --seed 42 --resume auto
python experiments/scripts/summarize_grpo_v2_run.py --run "$run"
python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$run/training_metrics.json" \
  --output experiments/reports/grpo_v2_v3_fixed_seed42.png
CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$run/final" \
  --data data/grpo_v2/stage_a_dev.jsonl --output "$result" --variant v3 --max-completion-length 64
python - <<'PY'
import json, os
from pathlib import Path
root=Path('/disk/yaningtian/CyberQwen')
baseline=json.load(open(root/'experiments/results/grpo_v2_ablation/baseline/metrics.json'))
old=json.load(open(root/'experiments/results/grpo_v2_ablation/v3_seed42/metrics.json'))
new=json.load(open(root/'experiments/results/grpo_v2_minimal/v3_fixed_seed42/metrics.json'))
train=json.load(open(root/'outputs/grpo_v2_minimal/v3_fixed_seed42/training_metrics.json'))
report={'baseline_accuracy':baseline['accuracy'],'old_v3_accuracy':old['accuracy'],
        'fixed_v3_accuracy':new['accuracy'],'gain_vs_baseline':new['accuracy']-baseline['accuracy'],
        'gain_vs_old_v3':new['accuracy']-old['accuracy'],'parse_rate':new['parse_rate'],
        'dev_truncated_ratio':new['truncated_ratio'],
        'train_zero_variance_mean':train['frac_reward_zero_std_mean'],
        'train_truncated_ratio_mean':train['truncated_ratio_mean'],
        'kl_median':train['kl_median'],'kl_p95':train['kl_p95'],'has_non_finite':train['has_non_finite']}
out=root/'experiments/results/grpo_v2_minimal/comparison.json';tmp=out.with_suffix('.tmp')
tmp.write_text(json.dumps(report,indent=2,sort_keys=True)+'\n');os.replace(tmp,out);print(json.dumps(report,indent=2))
PY
