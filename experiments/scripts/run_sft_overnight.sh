#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
export PATH=/home/yaningtian/.local/bin:$PATH
export PYTHONUNBUFFERED=1
export TMPDIR=/disk/yaningtian/CyberQwen/cache/tmp
export DISABLE_VERSION_CHECK=1
export PYTHONPATH=/disk/yaningtian/bnb-only${PYTHONPATH:+:$PYTHONPATH}
export HF_HOME=/disk/yaningtian/CyberQwen/cache/huggingface
export HF_DATASETS_CACHE=/disk/yaningtian/CyberQwen/cache/huggingface/datasets
export TRANSFORMERS_CACHE=/disk/yaningtian/CyberQwen/cache/huggingface/transformers
# CUDA renumbered after physical GPU 3 fault: logical 3,5,6 map to free physical GPUs 4,6,7.
export CUDA_VISIBLE_DEVICES=3,5,6
python experiments/scripts/prepare_fast_sft.py
# YAML selects gloo because NCCL queries the unrelated faulty GPU 3 globally.
llamafactory-cli train experiments/configs/sft_overnight.yaml
best=$(find outputs/sft_overnight -type d -name 'checkpoint-*' | sort -V | tail -1)
test -n "$best"; ln -sfn "$best" outputs/sft_overnight/best
ln -sfn "$best" outputs/sft_overnight/last
CUDA_VISIBLE_DEVICES=6 ./experiments/scripts/run_eval.sh sft_overnight "$ROOT/outputs/sft_overnight/best"
./experiments/scripts/run_grpo.sh
