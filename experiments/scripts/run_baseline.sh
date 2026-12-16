#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
export PATH=/home/yaningtian/.local/bin:$PATH
# GPU 3 is driver-faulted; PyTorch exposes physical GPU 7 as logical index 6.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-6}"
export PYTHONUNBUFFERED=1
mkdir -p experiments/results/baseline
python experiments/scripts/prepare_data.py
python experiments/scripts/record_environment.py
python experiments/evaluation/common/evaluate.py --model /disk/yaningtian/Qwen3-8B --state base --eval-file data/eval/frozen_eval.jsonl --output experiments/results/baseline --batch-size 4
