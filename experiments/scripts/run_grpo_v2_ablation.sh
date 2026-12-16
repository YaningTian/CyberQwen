#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/grpo_v2_ablation.lock"
flock -n 9 || { echo 'GRPO v2 ablation is already running'; exit 1; }
export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp" HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"
python experiments/scripts/audit_grpo_v2_data.py
mkdir -p outputs/grpo_v2_ablation experiments/results/grpo_v2_ablation
if [[ ! -f experiments/results/grpo_v2_ablation/baseline/metrics.json ]]; then
  CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py \
    --adapter outputs/sft_overnight/checkpoint-500 --data data/grpo_v2/stage_a_dev.jsonl \
    --output experiments/results/grpo_v2_ablation/baseline --variant v2 --max-completion-length 64
fi
for variant in v1 v2 v3; do
  run="outputs/grpo_v2_ablation/${variant}_seed42"
  if [[ ! -d "$run/final" ]]; then
    CUDA_VISIBLE_DEVICES=5,6 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
      experiments/scripts/run_grpo_v2.py --stage a --variant "$variant" --data data/grpo_v2/ablation_train.jsonl \
      --output "$run" --max-steps 120 --seed 42
  fi
  python experiments/scripts/summarize_grpo_v2_run.py --run "$run"
  python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$run/training_metrics.json" --output "experiments/reports/grpo_v2_${variant}_seed42.png"
  CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$run/final" \
    --data data/grpo_v2/stage_a_dev.jsonl --output "experiments/results/grpo_v2_ablation/${variant}_seed42" \
    --variant "$variant" --max-completion-length 64
done
python experiments/scripts/select_grpo_v2_ablation.py \
  --baseline experiments/results/grpo_v2_ablation/baseline/metrics.json \
  --candidate "v1:outputs/grpo_v2_ablation/v1_seed42:experiments/results/grpo_v2_ablation/v1_seed42/metrics.json" \
  --candidate "v2:outputs/grpo_v2_ablation/v2_seed42:experiments/results/grpo_v2_ablation/v2_seed42/metrics.json" \
  --candidate "v3:outputs/grpo_v2_ablation/v3_seed42:experiments/results/grpo_v2_ablation/v3_seed42/metrics.json" \
  --output experiments/results/grpo_v2_ablation/selection_seed42.json
winner="$(python -c 'import json; print(json.load(open("experiments/results/grpo_v2_ablation/selection_seed42.json"))["winner"]["variant"])')"
run="outputs/grpo_v2_ablation/${winner}_seed43"
CUDA_VISIBLE_DEVICES=5,6 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  experiments/scripts/run_grpo_v2.py --stage a --variant "$winner" --data data/grpo_v2/ablation_train.jsonl \
  --output "$run" --max-steps 120 --seed 43
python experiments/scripts/summarize_grpo_v2_run.py --run "$run"
python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$run/training_metrics.json" --output "experiments/reports/grpo_v2_${winner}_seed43.png"
CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$run/final" \
  --data data/grpo_v2/stage_a_dev.jsonl --output "experiments/results/grpo_v2_ablation/${winner}_seed43" \
  --variant "$winner" --max-completion-length 64
python experiments/scripts/select_grpo_v2_ablation.py \
  --baseline experiments/results/grpo_v2_ablation/baseline/metrics.json \
  --candidate "$winner:$run:experiments/results/grpo_v2_ablation/${winner}_seed43/metrics.json" \
  --output experiments/results/grpo_v2_ablation/selection_seed43.json
python experiments/scripts/finalize_grpo_v2_ablation.py \
  --primary experiments/results/grpo_v2_ablation/selection_seed42.json \
  --replicate experiments/results/grpo_v2_ablation/selection_seed43.json \
  --output experiments/results/grpo_v2_ablation/promotion.json
