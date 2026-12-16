#!/usr/bin/env bash
# Stop only after checkpoint-400 is durable, then run two-way frozen C-Eval.
set -euo pipefail

ROOT=/disk/yaningtian/CyberQwen
LOG="$ROOT/experiments/logs/step400_ceval.log"
CHECKPOINT="$ROOT/outputs/grpo_overnight/checkpoint-400/trainer_state.json"
OUT="$ROOT/experiments/results/grpo_step400_ceval"
cd "$ROOT"
exec 9>"$ROOT/experiments/step400_ceval.lock"
flock -n 9 || { echo "$(date -Is) step-400 evaluation already active"; exit 1; }
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp"
export HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export PYTHONPATH=/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}

while [ ! -s "$CHECKPOINT" ]; do sleep 10; done
python - <<'PY'
import json
p='/disk/yaningtian/CyberQwen/outputs/grpo_overnight/checkpoint-400/trainer_state.json'
if json.load(open(p)).get('global_step') != 400:
    raise SystemExit('checkpoint-400 trainer state is not at global step 400')
PY
printf '%s checkpoint-400 verified; stopping RL session\n' "$(date -Is)" | tee -a "$LOG"
tmux send-keys -t cyberqwen-rl C-c
while pgrep -f 'torchrun.*experiments/scripts/run_grpo.py' >/dev/null; do sleep 5; done
printf '%s RL stopped; preparing frozen C-Eval subset\n' "$(date -Is)" | tee -a "$LOG"
python experiments/scripts/prepare_ceval_subset.py | tee -a "$LOG"
if [ -e "$OUT/summary.json" ]; then
  echo 'Refusing to overwrite an existing step-400 C-Eval summary.' >&2
  exit 1
fi
mkdir -p "$OUT"
printf '%s launching C-Eval shards on physical GPUs 6 and 7\n' "$(date -Is)" | tee -a "$LOG"
CUDA_VISIBLE_DEVICES=5 python experiments/evaluation/common/evaluate.py --model "$ROOT/outputs/grpo_overnight/checkpoint-400" --state grpo_step400_ceval --eval-file "$ROOT/experiments/evaluation/sets/c_eval_frozen.jsonl" --output "$OUT" --batch-size 4 --shard-index 0 --num-shards 2 >> "$LOG" 2>&1 &
pid0=$!
CUDA_VISIBLE_DEVICES=6 python experiments/evaluation/common/evaluate.py --model "$ROOT/outputs/grpo_overnight/checkpoint-400" --state grpo_step400_ceval --eval-file "$ROOT/experiments/evaluation/sets/c_eval_frozen.jsonl" --output "$OUT" --batch-size 4 --shard-index 1 --num-shards 2 >> "$LOG" 2>&1 &
pid1=$!
wait "$pid0"
wait "$pid1"
python experiments/evaluation/common/merge_eval_shards.py --output "$OUT" --num-shards 2 | tee -a "$LOG"
printf '%s step-400 C-Eval completed\n' "$(date -Is)" | tee -a "$LOG"
