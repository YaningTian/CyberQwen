#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
cd "$ROOT"
./experiments/scripts/run_grpo_v2_ablation.sh
./experiments/scripts/run_grpo_v2_full.sh
