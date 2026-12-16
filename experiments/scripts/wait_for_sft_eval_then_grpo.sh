#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
LOG="$ROOT/experiments/logs/rl_handoff.log"
while [ ! -s "$ROOT/experiments/results/sft_overnight/summary.json" ]; do
  sleep 60
done
printf '%s SFT evaluation complete; starting verified GRPO\n' "$(date -Is)" >> "$LOG"
exec "$ROOT/experiments/scripts/run_grpo.sh" >> "$LOG" 2>&1
