#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"; export PATH=/home/yaningtian/.local/bin:$PATH; export PYTHONUNBUFFERED=1
test -e outputs/sft/best
llamafactory-cli train experiments/configs/dpo.yaml
best=$(find outputs/dpo -type d -name 'checkpoint-*' | sort -V | tail -1)
test -n "$best"; ln -sfn "$best" outputs/dpo/best
ln -sfn "$best" outputs/dpo/last
./experiments/scripts/run_eval.sh dpo "$ROOT/outputs/dpo/best"
