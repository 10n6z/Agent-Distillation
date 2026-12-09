#!/usr/bin/env bash
# One APPS train run, unattended: setup, run, collect, grade, report. Log: <run dir>/chain.log
#   plan 1 (done):  tmux new -d -s train 'bash ~/apps-train/scripts/chain.sh; exec bash'
#   plan 2:         tmux new -d -s seq 'APPS_RUN=seq bash ~/apps-train/scripts/chain.sh; exec bash'
# Slots, GPUs and backend per run are in settings.RUNS (plan 1: 4 slots per server, chosen by the user).
set -uo pipefail
cd "$(dirname "$0")"
DIR=$(python3 -c 'import settings; print(settings.FULL)') || exit 1
mkdir -p "$DIR"
step() { echo "$(date -Is) == $*"; "$@"; }
retry() { for i in 1 2 3; do step "$@" && return 0; echo "$(date -Is) attempt $i failed: $*"; sleep 60; done; return 1; }
{
  echo "$(date -Is) APPS_RUN=${APPS_RUN:-full} -> $DIR"
  step python3 run.py setup || exit 1
  retry python3 run.py run || exit 1
  step python3 run.py collect || exit 1
  step python3 run.py grade || exit 1
  step python3 run.py report
  echo "$(date -Is) CHAIN DONE"
} 2>&1 | tee -a "$DIR/chain.log"
