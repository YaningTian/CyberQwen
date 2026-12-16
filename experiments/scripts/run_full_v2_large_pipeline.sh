#!/usr/bin/env bash
# Restart-safe full-data SFT -> verified GRPO -> frozen-evaluation pipeline.
set -euo pipefail

ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/full_v2_large.lock"
flock -n 9 || { echo "$(date -Is) full_v2_large pipeline is already active"; exit 1; }

export PATH=/home/yaningtian/.local/bin:/disk/yaningtian/miniconda3/bin:$PATH
export PYTHONUNBUFFERED=1
export TMPDIR="$ROOT/cache/tmp"
export HF_HOME="$ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$ROOT/cache/huggingface/transformers"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_VERSION_CHECK=1
export PYTHONPATH="$ROOT:/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}"

STABLE_SECONDS="${GPU_STABLE_SECONDS:-600}"
POLL_SECONDS="${GPU_POLL_SECONDS:-60}"
SFT_CONFIG=experiments/configs/sft_full_v2.yaml
SFT_VALID_CONFIG=experiments/configs/sft_full_v2_valid.yaml
GRPO_CONFIG=experiments/configs/grpo_v2_large.json
SFT_OUT=outputs/sft_full_v2
GRPO_OUT=outputs/grpo_v2_large
MANIFEST_DIR=experiments/manifests/full_v2_large
RESULT_ROOT=experiments/results
mkdir -p "$MANIFEST_DIR" experiments/logs cache/tmp

log () { printf '%s %s\n' "$(date -Is)" "$*"; }

wait_gpus () {
  local count="$1"
  log "waiting for $count idle RTX 4090 GPU(s): >=20 GiB free, <5% utilization, no compute process, stable ${STABLE_SECONDS}s" >&2
  python experiments/scripts/wait_for_idle_gpus.py --count "$count" \
    --stable-seconds "$STABLE_SECONDS" --poll-seconds "$POLL_SECONDS"
}

available_bytes="$(df --output=avail -B1 /disk/yaningtian | tail -n 1 | tr -d ' ')"
minimum_bytes=$((100 * 1024 * 1024 * 1024))
if (( available_bytes < minimum_bytes )); then
  echo "need at least 100 GiB free on /disk/yaningtian; available bytes: $available_bytes" >&2
  exit 1
fi

log "validating full SFT and GRPO data"
python experiments/scripts/prepare_sft_full_v2.py
python experiments/scripts/audit_grpo_v2_data.py

mkdir -p "$SFT_OUT"
if [[ ! -L "$SFT_OUT/best" || ! -f "$SFT_OUT/trainer_state.json" ]]; then
  # Incomplete checkpoints are never selected for recovery; keep them for audit.
  mkdir -p "$SFT_OUT/quarantine"
  for checkpoint in "$SFT_OUT"/checkpoint-*; do
    [[ -d "$checkpoint" ]] || continue
    if [[ ! -f "$checkpoint/.complete" ]]; then
      destination="$SFT_OUT/quarantine/$(basename "$checkpoint")-$(date +%s)"
      log "quarantining incomplete SFT checkpoint $checkpoint -> $destination"
      mv "$checkpoint" "$destination"
    fi
  done
  sft_gpus="$(wait_gpus 3)"
  python experiments/scripts/write_large_run_manifest.py --phase sft \
    --config "$SFT_CONFIG" --data data/sft/train.jsonl \
    --data experiments/datasets_full_v2/dev.jsonl --gpus "$sft_gpus" \
    --output "$MANIFEST_DIR/sft.json"
  resume_args=()
  latest_complete="$(find "$SFT_OUT" -maxdepth 2 -type f -path '*/checkpoint-*/.complete' -printf '%h\n' | sort -V | tail -n 1)"
  if [[ -n "$latest_complete" ]]; then
    log "resuming SFT from $latest_complete"
    resume_args+=("resume_from_checkpoint=$latest_complete")
  fi
  log "starting full SFT on CUDA ordinals $sft_gpus"
  CUDA_VISIBLE_DEVICES="$sft_gpus" torchrun --standalone --nnodes=1 --nproc_per_node=3 \
    experiments/scripts/run_sft_full_v2.py "$SFT_CONFIG" "${resume_args[@]}"
  sft_best="$(python - <<'PY'
import json
state=json.load(open('outputs/sft_full_v2/trainer_state.json'))
print(state['best_model_checkpoint'])
PY
)"
  [[ -d "$sft_best" && -f "$sft_best/.complete" ]] || { echo "invalid best SFT checkpoint: $sft_best" >&2; exit 1; }
  ln -sfn "$sft_best" "$SFT_OUT/.best.new"
  mv -Tf "$SFT_OUT/.best.new" "$SFT_OUT/best"
else
  sft_best="$(readlink -f "$SFT_OUT/best")"
  log "full SFT already complete at $sft_best"
fi

if [[ ! -f "$RESULT_ROOT/sft_full_v2_valid/eval_results.json" ]]; then
  valid_gpu="$(wait_gpus 1)"
  log "evaluating full 16,619-row SFT validation set on CUDA ordinal $valid_gpu"
  CUDA_VISIBLE_DEVICES="$valid_gpu" llamafactory-cli train "$SFT_VALID_CONFIG" \
    "adapter_name_or_path=$sft_best"
fi

frozen_eval () {
  local state="$1" adapter="$2" gpu_csv="$3"
  local output="$RESULT_ROOT/$state"
  if [[ -f "$output/summary.json" && -f "$output/cti_bench_official.json" ]]; then
    log "$state frozen evaluation already complete"
    return
  fi
  mkdir -p "$output/predictions"
  IFS=, read -r -a gpu_array <<< "$gpu_csv"
  [[ "${#gpu_array[@]}" -ge 2 ]] || { echo "frozen_eval needs two GPUs" >&2; exit 1; }
  log "running $state frozen evaluation on CUDA ordinals ${gpu_array[0]},${gpu_array[1]}"
  CUDA_VISIBLE_DEVICES="${gpu_array[0]}" python experiments/evaluation/common/evaluate.py \
    --model "$adapter" --state "$state" --eval-file data/eval/frozen_eval.jsonl \
    --output "$output" --batch-size 4 --shard-index 0 --num-shards 2 &
  first=$!
  CUDA_VISIBLE_DEVICES="${gpu_array[1]}" python experiments/evaluation/common/evaluate.py \
    --model "$adapter" --state "$state" --eval-file data/eval/frozen_eval.jsonl \
    --output "$output" --batch-size 4 --shard-index 1 --num-shards 2 &
  second=$!
  wait "$first"; wait "$second"
  python experiments/evaluation/common/merge_eval_shards.py --output "$output" --num-shards 2
  python experiments/scripts/score_cti_bench_official.py \
    --eval-file data/eval/frozen_eval.jsonl --predictions "$output/predictions/all.jsonl" \
    --cti-root data/eval/raw/cti_bench --output "$output/cti_bench_official.json"
}

if [[ ! -f "$RESULT_ROOT/sft_full_v2/summary.json" ]]; then
  eval_gpus="$(wait_gpus 2)"
  frozen_eval sft_full_v2 "$sft_best" "$eval_gpus"
fi

run_grpo_stage () {
  local stage="$1" output="$2" data="$3" steps="$4" gpu_csv="$5" adapter="$6"
  local eval_args=()
  if [[ "$stage" == a ]]; then eval_args=(--eval-data data/grpo_v2/stage_a_dev.jsonl); fi
  if [[ -d "$output/final" && -f "$output/training_metrics.json" ]]; then
    log "GRPO Stage $stage already complete"
    return
  fi
  python experiments/scripts/write_large_run_manifest.py --phase "grpo_stage_$stage" \
    --config "$GRPO_CONFIG" --data "$data" --adapter "$adapter" --gpus "$gpu_csv" \
    --output "$MANIFEST_DIR/grpo_stage_$stage.json"
  log "starting GRPO Stage $stage on CUDA ordinals $gpu_csv for $steps steps"
  CUDA_VISIBLE_DEVICES="$gpu_csv" torchrun --standalone --nnodes=1 --nproc_per_node=2 \
    experiments/scripts/run_grpo_v2.py --config "$GRPO_CONFIG" --sft-adapter "$sft_best" \
    --stage "$stage" --variant v3 --data "$data" "${eval_args[@]}" \
    --adapter "$adapter" --output "$output" --max-steps "$steps" --seed 42
  python experiments/scripts/summarize_grpo_v2_run.py --run "$output"
  python experiments/scripts/plot_grpo_v2_metrics.py --metrics "$output/training_metrics.json" \
    --output "experiments/reports/grpo_v2_large_stage_$stage.png"
}

stage_a="$GRPO_OUT/stage_a"
stage_a_gpus="$(wait_gpus 2)"
run_grpo_stage a "$stage_a" data/grpo_v2/stage_a_train.jsonl 889 "$stage_a_gpus" "$sft_best"
if [[ ! -f "$RESULT_ROOT/grpo_v2_large_stage_a_dev/metrics.json" ]]; then
  dev_gpu="$(wait_gpus 1)"
  CUDA_VISIBLE_DEVICES="$dev_gpu" python experiments/scripts/evaluate_grpo_v2_dev.py \
    --adapter "$stage_a/final" --data data/grpo_v2/stage_a_dev.jsonl \
    --output "$RESULT_ROOT/grpo_v2_large_stage_a_dev" --variant v3 --max-completion-length 64
fi

a_quality=1
python experiments/scripts/check_grpo_v2_quality_gate.py --stage a \
  --training "$stage_a/training_metrics.json" \
  --dev "$RESULT_ROOT/grpo_v2_large_stage_a_dev/metrics.json" \
  --output "$RESULT_ROOT/grpo_v2_large_stage_a/quality_gate.json" || a_quality=0

if (( a_quality )); then
  a_eval_gpus="$(wait_gpus 2)"
  frozen_eval grpo_v2_large_stage_a "$stage_a/final" "$a_eval_gpus"
fi
a_frozen=1
if (( a_quality )); then
  python experiments/scripts/check_grpo_v2_frozen_gate.py \
    --baseline "$RESULT_ROOT/sft_full_v2/summary.json" \
    --candidate "$RESULT_ROOT/grpo_v2_large_stage_a/summary.json" \
    --cti-bench "$RESULT_ROOT/grpo_v2_large_stage_a/cti_bench_official.json" \
    --output "$RESULT_ROOT/grpo_v2_large_stage_a/promotion_gate.json" || a_frozen=0
else
  a_frozen=0
fi

finalize () {
  python experiments/scripts/select_grpo_v2_large_candidate.py \
    --sft "$RESULT_ROOT/sft_full_v2/summary.json" \
    --stage-a "$RESULT_ROOT/grpo_v2_large_stage_a/summary.json" \
    --stage-a-quality "$RESULT_ROOT/grpo_v2_large_stage_a/quality_gate.json" \
    --stage-a-gate "$RESULT_ROOT/grpo_v2_large_stage_a/promotion_gate.json" \
    --stage-b "$RESULT_ROOT/grpo_v2_large_stage_b/summary.json" \
    --stage-b-quality "$RESULT_ROOT/grpo_v2_large_stage_b/quality_gate.json" \
    --stage-b-gate "$RESULT_ROOT/grpo_v2_large_stage_b/promotion_gate.json" \
    --old-sft "$RESULT_ROOT/sft_overnight/summary.json" \
    --old-stage-a "$RESULT_ROOT/grpo_v2_stage_a/summary.json" \
    --old-stage-b "$RESULT_ROOT/grpo_v2_stage_b/summary.json" \
    --output "$RESULT_ROOT/grpo_v2_large/final_report.json"
}

if (( ! a_quality )); then
  log "Stage A failed the training-quality gate; stopping before Stage B"
  finalize
  exit 0
fi

stage_b="$GRPO_OUT/stage_b"
stage_b_gpus="$(wait_gpus 2)"
run_grpo_stage b "$stage_b" data/grpo_v2/stage_b_train.jsonl 297 "$stage_b_gpus" "$stage_a/final"
if [[ ! -f "$RESULT_ROOT/grpo_v2_large_stage_b_dev/metrics.json" ]]; then
  dev_gpu="$(wait_gpus 1)"
  CUDA_VISIBLE_DEVICES="$dev_gpu" python experiments/scripts/evaluate_grpo_v2_dev.py \
    --adapter "$stage_b/final" --data data/grpo_v2/stage_b_dev.jsonl \
    --output "$RESULT_ROOT/grpo_v2_large_stage_b_dev" --variant v3 \
    --max-completion-length 384 --batch-size 2
fi

b_quality=1
python experiments/scripts/check_grpo_v2_quality_gate.py --stage b \
  --training "$stage_b/training_metrics.json" \
  --dev "$RESULT_ROOT/grpo_v2_large_stage_b_dev/metrics.json" \
  --output "$RESULT_ROOT/grpo_v2_large_stage_b/quality_gate.json" || b_quality=0
if (( b_quality )); then
  b_eval_gpus="$(wait_gpus 2)"
  frozen_eval grpo_v2_large_stage_b "$stage_b/final" "$b_eval_gpus"
  python experiments/scripts/check_grpo_v2_frozen_gate.py \
    --baseline "$RESULT_ROOT/sft_full_v2/summary.json" \
    --candidate "$RESULT_ROOT/grpo_v2_large_stage_b/summary.json" \
    --cti-bench "$RESULT_ROOT/grpo_v2_large_stage_b/cti_bench_official.json" \
    --output "$RESULT_ROOT/grpo_v2_large_stage_b/promotion_gate.json" || true
fi

finalize
selected="$(python -c 'import json; print(json.load(open("experiments/results/grpo_v2_large/final_report.json"))["selected"])')"
if [[ "$selected" == stage_a ]]; then candidate="$stage_a/final";
elif [[ "$selected" == stage_b ]]; then candidate="$stage_b/final";
else candidate=""; fi
if [[ -n "$candidate" ]]; then
  mkdir -p "$GRPO_OUT"
  ln -sfn "$ROOT/$candidate" "$GRPO_OUT/.best.new"
  mv -Tf "$GRPO_OUT/.best.new" "$GRPO_OUT/best"
  log "published $selected as $GRPO_OUT/best"
else
  log "no GRPO stage passed; existing best models were not changed"
fi
log "full_v2_large pipeline complete"
