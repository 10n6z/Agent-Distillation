#!/bin/bash
# retrain-t: the last stages, unattended, after eval_t.sh: wait for it to end, check that all 500 sessions are graded,
# write the report numbers (eval/report_stats.json), stop this run's servers and release GPU 3.
# Progress and a final DONE or FAILED line go to logs/chain.log.
#   tmux new -d -s rt-finish "bash scripts/finish_t.sh"
B=/gpt-lab/long/retrain-t
cd $B
log() { echo "$(date -Is) $*" >> logs/chain.log; }
log "waiting for eval_t.sh (sessions + grading)"
while pgrep -f "[b]ash scripts/eval_t.sh" >/dev/null; do sleep 300; done
ok=1
n=$(cat eval/runs/t-tf/grades.jsonl 2>/dev/null | wc -l)
if grep -q "RUN DONE t-tf" logs/eval-t.log && [ "$n" -eq 500 ]; then
  log "eval done, $n graded"
  if python3 -I analysis/report_stats.py > logs/report_stats.out 2>&1; then log "eval/report_stats.json written"
  else log "report_stats.py failed, see logs/report_stats.out"; ok=0; fi
else
  log "eval incomplete: RUN DONE missing or $n of 500 graded (eval_t.sh resumes: done sessions are skipped)"; ok=0
fi
tmux kill-session -t rt-vllm 2>/dev/null; tmux kill-session -t rt-shim 2>/dev/null
docker rm -f rt-proxy >/dev/null 2>&1; docker network rm rt-internal >/dev/null 2>&1
echo "$(date -u +%FT%TZ) gpu004 GPU 3: released by retrain-t (scripts/finish_t.sh; vLLM, shim, rt-proxy stopped)" >> GPUS.txt
log "GPU 3 released"
[ $ok = 1 ] && log "DONE" || log "FAILED"
