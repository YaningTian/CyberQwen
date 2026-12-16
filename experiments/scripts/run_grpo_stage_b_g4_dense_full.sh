#!/usr/bin/env bash
# Full confirmation run for the best 120-step ablation. It stays unpublished.
set -euo pipefail

ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/grpo_stage_b_g4_dense_full.lock"
flock -n 9 || { echo "$(date -Is) dense G=4 full run is already active"; exit 1; }

export PATH=/home/yaningtian/.local/bin:/disk/yaningtian/miniconda3/bin:$PATH
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp"
export HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$ROOT/cache/huggingface/transformers"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_VERSION_CHECK=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"

CONFIG=experiments/configs/grpo_v2_stage_b_g4_dense_full.json
DATA_ROOT=data/grpo_v2_dense
OUTPUT=outputs/grpo_v2_ablation/stage_b_g4_dense_full_seed42
RESULT=experiments/results/grpo_v2_ablation/stage_b_g4_dense_full_seed42
DEV_RESULT="${RESULT}_dev"
ADAPTER=outputs/grpo_v2_large/stage_a/final
GPU_STABLE_SECONDS="${GPU_STABLE_SECONDS:-0}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-30}"

log() { printf '%s %s\n' "$(date -Is)" "$*"; }
wait_gpus() {
  python experiments/scripts/wait_for_idle_gpus.py --count "$1" --stable-seconds "$GPU_STABLE_SECONDS" --poll-seconds "$GPU_POLL_SECONDS"
}
frozen_eval() {
  local gpu_csv="$1"
  [[ -f "$RESULT/summary.json" && -f "$RESULT/cti_bench_official.json" ]] && return
  mkdir -p "$RESULT/predictions"
  IFS=, read -r -a cards <<< "$gpu_csv"
  CUDA_VISIBLE_DEVICES="${cards[0]}" python experiments/evaluation/common/evaluate.py --model "$OUTPUT/final" --state grpo_v2_ablation_g4_dense_full --eval-file data/eval/frozen_eval.jsonl --output "$RESULT" --batch-size 4 --shard-index 0 --num-shards 2 &
  local first=$!
  CUDA_VISIBLE_DEVICES="${cards[1]}" python experiments/evaluation/common/evaluate.py --model "$OUTPUT/final" --state grpo_v2_ablation_g4_dense_full --eval-file data/eval/frozen_eval.jsonl --output "$RESULT" --batch-size 4 --shard-index 1 --num-shards 2 &
  local second=$!
  wait "$first"; wait "$second"
  python experiments/evaluation/common/merge_eval_shards.py --output "$RESULT" --num-shards 2
  python experiments/scripts/score_cti_bench_official.py --eval-file data/eval/frozen_eval.jsonl --predictions "$RESULT/predictions/all.jsonl" --cti-root data/eval/raw/cti_bench --output "$RESULT/cti_bench_official.json"
}

python experiments/scripts/prepare_grpo_v2_dense_data.py
[[ -f "$ADAPTER/adapter_config.json" ]] || { echo "missing Stage A adapter: $ADAPTER" >&2; exit 1; }
if [[ ! -d "$OUTPUT/final" ]]; then
  log "waiting for two immediately idle RTX 4090 GPUs for full G=4 dense-reward training"
  train_gpus="$(wait_gpus 2)"
  log "starting full 297-step run on CUDA ordinals $train_gpus"
  CUDA_VISIBLE_DEVICES="$train_gpus" torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    experiments/scripts/run_grpo_v2.py --config "$CONFIG" --data-manifest "$DATA_ROOT/manifest.json" \
    --sft-adapter outputs/sft_full_v2/best --stage b --variant v4 \
    --data "$DATA_ROOT/stage_b_train.jsonl" --adapter "$ADAPTER" --output "$OUTPUT" \
    --max-steps 297 --seed 42 --resume auto
  python experiments/scripts/summarize_grpo_v2_run.py --run "$OUTPUT"
  python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$OUTPUT/training_metrics.json" --output experiments/reports/grpo_v2_stage_b_g4_dense_full_seed42.png
fi

if [[ ! -f "$DEV_RESULT/metrics.json" ]]; then
  dev_gpu="$(wait_gpus 1)"
  CUDA_VISIBLE_DEVICES="$dev_gpu" python experiments/scripts/evaluate_grpo_v2_dev.py --adapter "$OUTPUT/final" --data "$DATA_ROOT/stage_b_dev.jsonl" --output "$DEV_RESULT" --variant v4 --max-completion-length 192 --batch-size 2
fi
python experiments/scripts/check_grpo_v2_quality_gate.py --stage b --training "$OUTPUT/training_metrics.json" --dev "$DEV_RESULT/metrics.json" --output "$RESULT/quality_gate.json"

eval_gpus="$(wait_gpus 2)"
log "starting frozen evaluation on CUDA ordinals $eval_gpus"
frozen_eval "$eval_gpus"
python experiments/scripts/check_grpo_v2_frozen_gate.py --baseline experiments/results/sft_full_v2/summary.json --candidate "$RESULT/summary.json" --cti-bench "$RESULT/cti_bench_official.json" --output "$RESULT/promotion_gate.json" || true
log "full G=4 dense-reward confirmation run complete; candidate remains unpublished"
