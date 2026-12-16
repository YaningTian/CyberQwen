#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
state="$1"; model="$2"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"; export PYTHONUNBUFFERED=1
python "$ROOT/experiments/evaluation/common/evaluate.py" --model "$model" --state "$state" --eval-file "$ROOT/data/eval/frozen_eval.jsonl" --output "$ROOT/experiments/results/$state" --batch-size 4
