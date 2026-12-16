#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/grpo_v2_fixed_pipeline.lock"
flock -n 9 || { echo 'fixed GRPO v2 pipeline is already running'; exit 1; }
export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp" HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"

run=outputs/grpo_v2_minimal/v3_fixed_seed43
result=experiments/results/grpo_v2_minimal/v3_fixed_seed43
CUDA_VISIBLE_DEVICES=5,6 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  experiments/scripts/run_grpo_v2.py --stage a --variant v3 --data data/grpo_v2/ablation_train.jsonl \
  --output "$run" --max-steps 120 --seed 43 --resume auto
python experiments/scripts/summarize_grpo_v2_run.py --run "$run"
python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$run/training_metrics.json" \
  --output experiments/reports/grpo_v2_v3_fixed_seed43.png
CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$run/final" \
  --data data/grpo_v2/stage_a_dev.jsonl --output "$result" --variant v3 --max-completion-length 64

promotion=experiments/results/grpo_v2_minimal/promotion_fixed.json
python experiments/scripts/check_grpo_v2_fixed_replication.py \
  --baseline experiments/results/grpo_v2_ablation/baseline/metrics.json \
  --seed42-train outputs/grpo_v2_minimal/v3_fixed_seed42/training_metrics.json \
  --seed42-dev experiments/results/grpo_v2_minimal/v3_fixed_seed42/metrics.json \
  --seed43-train outputs/grpo_v2_minimal/v3_fixed_seed43/training_metrics.json \
  --seed43-dev experiments/results/grpo_v2_minimal/v3_fixed_seed43/metrics.json \
  --output "$promotion"

GRPO_V2_PROMOTION="$promotion" ./experiments/scripts/run_grpo_v2_full.sh
