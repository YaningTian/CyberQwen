#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"; export PATH=/home/yaningtian/.local/bin:$PATH; export PYTHONUNBUFFERED=1
python experiments/scripts/prepare_data.py
llamafactory-cli train experiments/configs/sft.yaml
best=$(find outputs/sft -type d -name 'checkpoint-*' | sort -V | tail -1)
test -n "$best"; ln -sfn "$best" outputs/sft/best
ln -sfn "$best" outputs/sft/last
./experiments/scripts/run_eval.sh sft "$ROOT/outputs/sft/best"
