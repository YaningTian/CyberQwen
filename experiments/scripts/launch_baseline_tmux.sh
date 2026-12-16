#!/usr/bin/env bash
set -euo pipefail
ROOT=/disk/yaningtian/CyberQwen
SOCKET=/home/yaningtian/.tmux/cyberqwen.sock
SESSION=cyberqwen-e0
mkdir -p /home/yaningtian/.tmux "$ROOT/experiments/logs"
if tmux -S "$SOCKET" has-session -t "$SESSION" 2>/dev/null; then
  echo "session already exists: $SESSION"; exit 0
fi
tmux -S "$SOCKET" new-session -d -s "$SESSION" -c "$ROOT" 'CUDA_VISIBLE_DEVICES=6 bash experiments/scripts/run_baseline.sh 2>&1 | tee experiments/logs/e0_baseline.log'
echo "started $SESSION (socket: $SOCKET; physical GPU: 7, PyTorch logical GPU: 6)"
