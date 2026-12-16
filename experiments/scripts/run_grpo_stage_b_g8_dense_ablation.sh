#!/usr/bin/env bash
# Isolated Stage-B group-size ablation: G=8 with the v2.2 dense verifier reward.
set -euo pipefail

ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/grpo_stage_b_g8_dense_ablation.lock"
flock -n 9 || { echo "$(date -Is) dense G=8 ablation is already active"; exit 1; }

export PATH=/home/yaningtian/.local/bin:/disk/yaningtian/miniconda3/bin:$PATH
export PYTHONUNBUFFERED=1
export TMPDIR="$ROOT/cache/tmp"
export HF_HOME="$ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$ROOT/cache/huggingface/transformers"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_VERSION_CHECK=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"

CONFIG=experiments/configs/grpo_v2_stage_b_g8_dense_ablation.json
DATA_ROOT=data/grpo_v2_dense
OUTPUT=outputs/grpo_v2_ablation/stage_b_g8_dense_seed42
RESULT=experiments/results/grpo_v2_ablation/stage_b_g8_dense_seed42_dev
ADAPTER=outputs/grpo_v2_large/stage_a/final
GPU_STABLE_SECONDS="${GPU_STABLE_SECONDS:-0}"
GPU_POLL_SECONDS="${GPU_POLL_SECONDS:-30}"

log() { printf '%s %s\n' "$(date -Is)" "$*"; }
wait_gpus() {
  python experiments/scripts/wait_for_idle_gpus.py --count "$1" \
    --stable-seconds "$GPU_STABLE_SECONDS" --poll-seconds "$GPU_POLL_SECONDS"
}

python experiments/scripts/prepare_grpo_v2_dense_data.py
[[ -f "$ADAPTER/adapter_config.json" ]] || { echo "missing Stage A adapter: $ADAPTER" >&2; exit 1; }
if [[ -d "$OUTPUT/final" ]]; then
  log "training is already complete at $OUTPUT; not overwriting"
else
  log "waiting for two immediately idle RTX 4090 GPUs"
  gpus="$(wait_gpus 2)"
  log "starting isolated Stage-B G=8 dense-reward ablation on CUDA ordinals $gpus"
  CUDA_VISIBLE_DEVICES="$gpus" torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    experiments/scripts/run_grpo_v2.py --config "$CONFIG" --data-manifest "$DATA_ROOT/manifest.json" \
    --sft-adapter outputs/sft_full_v2/best --stage b --variant v4 \
    --data "$DATA_ROOT/stage_b_train.jsonl" --adapter "$ADAPTER" --output "$OUTPUT" \
    --max-steps 120 --seed 42 --resume auto
  python experiments/scripts/summarize_grpo_v2_run.py --run "$OUTPUT"
  python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$OUTPUT/training_metrics.json" \
    --output experiments/reports/grpo_v2_stage_b_g8_dense_seed42.png
fi

if [[ ! -f "$RESULT/metrics.json" ]]; then
  log "waiting for one immediately idle RTX 4090 GPU for Stage-B dev evaluation"
  eval_gpu="$(wait_gpus 1)"
  CUDA_VISIBLE_DEVICES="$eval_gpu" python experiments/scripts/evaluate_grpo_v2_dev.py \
    --adapter "$OUTPUT/final" --data "$DATA_ROOT/stage_b_dev.jsonl" --output "$RESULT" \
    --variant v4 --max-completion-length 192 --batch-size 2
fi

python experiments/scripts/check_grpo_v2_quality_gate.py --stage b \
  --training "$OUTPUT/training_metrics.json" --dev "$RESULT/metrics.json" \
  --output "experiments/results/grpo_v2_ablation/stage_b_g8_dense_seed42_quality_gate.json" || true
log "Stage-B G=8 dense-reward ablation complete"
