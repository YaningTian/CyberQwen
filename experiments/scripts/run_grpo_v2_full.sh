#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/grpo_v2_full.lock"
flock -n 9 || { echo 'GRPO v2 full training is already running'; exit 1; }
export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp" HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"
promotion="${GRPO_V2_PROMOTION:-experiments/results/grpo_v2_ablation/promotion.json}"
test -f "$promotion"
winner="$(python -c 'import json,sys; x=json.load(open(sys.argv[1])); assert x["status"]=="PASS"; print(x["winner_variant"])' "$promotion")"

frozen_eval () {
  local state="$1"
  local adapter="$2"
  local output="experiments/results/$state"
  mkdir -p "$output/predictions"
  CUDA_VISIBLE_DEVICES=5 python experiments/evaluation/common/evaluate.py --model "$adapter" --state "$state" \
    --eval-file data/eval/frozen_eval.jsonl --output "$output" --batch-size 4 --shard-index 0 --num-shards 2 &
  local first=$!
  CUDA_VISIBLE_DEVICES=6 python experiments/evaluation/common/evaluate.py --model "$adapter" --state "$state" \
    --eval-file data/eval/frozen_eval.jsonl --output "$output" --batch-size 4 --shard-index 1 --num-shards 2 &
  local second=$!
  wait "$first"; wait "$second"
  python experiments/evaluation/common/merge_eval_shards.py --output "$output" --num-shards 2
  python experiments/scripts/score_cti_bench_official.py --eval-file data/eval/frozen_eval.jsonl \
    --predictions "$output/predictions/all.jsonl" --cti-root data/eval/raw/cti_bench \
    --output "$output/cti_bench_official.json"
}

stage_a=outputs/grpo_v2_full/stage_a
CUDA_VISIBLE_DEVICES=5,6 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  experiments/scripts/run_grpo_v2.py --stage a --variant "$winner" --data data/grpo_v2/stage_a_train.jsonl \
  --eval-data data/grpo_v2/stage_a_dev.jsonl --output "$stage_a" --max-steps 300 --seed 42
python experiments/scripts/summarize_grpo_v2_run.py --run "$stage_a"
python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$stage_a/training_metrics.json" --output experiments/reports/grpo_v2_stage_a.png
CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$stage_a/final" \
  --data data/grpo_v2/stage_a_dev.jsonl --output experiments/results/grpo_v2_stage_a_dev \
  --variant "$winner" --max-completion-length 64
frozen_eval grpo_v2_stage_a "$stage_a/final"
python experiments/scripts/check_grpo_v2_frozen_gate.py \
  --baseline experiments/results/sft_overnight/summary.json \
  --candidate experiments/results/grpo_v2_stage_a/summary.json \
  --cti-bench experiments/results/grpo_v2_stage_a/cti_bench_official.json \
  --output experiments/results/grpo_v2_stage_a/promotion_gate.json

stage_b=outputs/grpo_v2_full/stage_b
CUDA_VISIBLE_DEVICES=5,6 torchrun --standalone --nnodes=1 --nproc_per_node=2 \
  experiments/scripts/run_grpo_v2.py --stage b --variant "$winner" --data data/grpo_v2/stage_b_train.jsonl \
  --adapter "$stage_a/final" --output "$stage_b" --max-steps 150 --seed 42
python experiments/scripts/summarize_grpo_v2_run.py --run "$stage_b"
python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$stage_b/training_metrics.json" --output experiments/reports/grpo_v2_stage_b.png
CUDA_VISIBLE_DEVICES=6 python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$stage_b/final" \
  --data data/grpo_v2/stage_b_dev.jsonl --output experiments/results/grpo_v2_stage_b_dev \
  --variant "$winner" --max-completion-length 384 --batch-size 2
frozen_eval grpo_v2_stage_b "$stage_b/final"
python experiments/scripts/check_grpo_v2_frozen_gate.py \
  --baseline experiments/results/sft_overnight/summary.json \
  --candidate experiments/results/grpo_v2_stage_b/summary.json \
  --cti-bench experiments/results/grpo_v2_stage_b/cti_bench_official.json \
  --output experiments/results/grpo_v2_stage_b/promotion_gate.json
