#!/usr/bin/env bash
# The evaluation runs, one after another (order: settings.EVAL_RUNS), each: run (resumable, retried 3x) then grade;
# then the report over all runs. Logs: <run dir>/chain.log, report: /gpt-lab/long/apps-eval/REPORT.md
#   tmux new -d -s eval 'bash ~/apps-train/scripts/eval_chain.sh; exec bash'
#   bash eval_chain.sh qa t                  # only these runs (no argument: every run, also the finished ones)
#   APPS_STEPS=30 bash eval_chain.sh         # at most 30 model calls per opencode session (default: no cap)
#   APPS_SMOKE=1 bash eval_chain.sh          # smoke test: 5 problems, results under apps-eval/smoke
#   APPS_GPU=1 APPS_PORT=11510 bash eval_chain.sh coder3b-qa   # a second chain beside another one: own GPU and port
set -uo pipefail
cd "$(dirname "$0")"
step() { echo "$(date -Is) == $*"; "$@"; }
retry() { for i in 1 2 3; do step "$@" && return 0; echo "$(date -Is) attempt $i failed: $*"; sleep 60; done; return 1; }
for r in ${*:-$(python3 -c 'import settings; print(*settings.EVAL_RUNS)')}; do
  export APPS_RUN=$r
  DIR=$(python3 -c 'import settings; print(settings.FULL)') || exit 1
  mkdir -p "$DIR"
  {
    echo "$(date -Is) APPS_RUN=$r -> $DIR"
    retry python3 run.py run && step python3 run.py grade && echo "$(date -Is) RUN DONE $r"
  } 2>&1 | tee -a "$DIR/chain.log"
  [ "${PIPESTATUS[0]}" = 0 ] || { echo "$(date -Is) CHAIN STOPPED at $r"; exit 1; }
done
step python3 eval_report.py && echo "$(date -Is) CHAIN DONE"
