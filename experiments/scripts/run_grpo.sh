#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
exec 9>"$ROOT/experiments/grpo.lock"
flock -n 9 || { echo 'GRPO already running or completed lock held'; exit 0; }
export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1 TMPDIR="$ROOT/cache/tmp" HF_HOME="$ROOT/cache/huggingface" HF_DATASETS_CACHE="$ROOT/cache/huggingface/datasets"
export PYTHONPATH=/disk/yaningtian/trl-compat:/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}
# CUDA logical 5,6 map to physical GPUs 6,7 because physical GPU 3 is faulty.
export CUDA_VISIBLE_DEVICES=5,6
test -e outputs/sft_overnight/best
python experiments/scripts/prepare_verified_grpo.py
torchrun --standalone --nnodes=1 --nproc_per_node=2 experiments/scripts/run_grpo.py
# RL evaluation is intentionally single-card after the distributed workers exit.
CUDA_VISIBLE_DEVICES=6 ./experiments/scripts/run_eval.sh grpo_overnight "$ROOT/outputs/grpo_overnight/best"
