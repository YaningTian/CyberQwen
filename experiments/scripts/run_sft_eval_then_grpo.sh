#!/usr/bin/env bash
# Sequential, restart-safe post-SFT handoff: frozen evaluation then verified GRPO.
set -euo pipefail

ROOT=/disk/yaningtian/CyberQwen
LOG="$ROOT/experiments/logs/sft_eval_then_grpo.log"
cd "$ROOT"
exec 9>"$ROOT/experiments/sft_eval_then_grpo.lock"
flock -n 9 || { echo "$(date -Is) handoff is already active"; exit 1; }

export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1
export TMPDIR="$ROOT/cache/tmp"
export HF_HOME="$ROOT/cache/huggingface"
export HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export TRANSFORMERS_CACHE="$ROOT/cache/huggingface/transformers"
export PYTHONPATH=/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}

# checkpoint-500 is the trainer-selected best checkpoint (lowest validation loss).
ln -sfn "$ROOT/outputs/sft_overnight/checkpoint-500" "$ROOT/outputs/sft_overnight/best"
ln -sfn "$ROOT/outputs/sft_overnight/checkpoint-500" "$ROOT/outputs/sft_overnight/last"

printf '%s SFT frozen evaluation shards: physical GPUs 6,7 (CUDA logical 5,6)\n' "$(date -Is)" | tee -a "$LOG"
EVAL_OUT="$ROOT/experiments/results/sft_overnight"
if [ -e "$EVAL_OUT/summary.json" ]; then
  echo "$(date -Is) SFT frozen evaluation already exists; refusing to overwrite it" | tee -a "$LOG"
  exit 1
fi
mkdir -p "$EVAL_OUT"
CUDA_VISIBLE_DEVICES=5 python "$ROOT/experiments/evaluation/common/evaluate.py" --model "$ROOT/outputs/sft_overnight/best" --state sft_overnight --eval-file "$ROOT/data/eval/frozen_eval.jsonl" --output "$EVAL_OUT" --batch-size 4 --shard-index 0 --num-shards 2 >> "$LOG" 2>&1 &
eval_pid_0=$!
CUDA_VISIBLE_DEVICES=6 python "$ROOT/experiments/evaluation/common/evaluate.py" --model "$ROOT/outputs/sft_overnight/best" --state sft_overnight --eval-file "$ROOT/data/eval/frozen_eval.jsonl" --output "$EVAL_OUT" --batch-size 4 --shard-index 1 --num-shards 2 >> "$LOG" 2>&1 &
eval_pid_1=$!
wait "$eval_pid_0"
wait "$eval_pid_1"
python "$ROOT/experiments/evaluation/common/merge_eval_shards.py" --output "$EVAL_OUT" --num-shards 2 2>&1 | tee -a "$LOG"

printf '%s frozen evaluation completed; verified GRPO: physical GPU 7 (CUDA logical 6)\n' "$(date -Is)" | tee -a "$LOG"
"$ROOT/experiments/scripts/run_grpo.sh" 2>&1 | tee -a "$LOG"

printf '%s completed SFT evaluation, GRPO, and GRPO evaluation\n' "$(date -Is)" | tee -a "$LOG"
