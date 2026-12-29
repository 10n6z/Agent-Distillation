#!/bin/bash
# retrain-t: move the running evaluation from GPU 3 to all 4 GPUs of gpu004 once the other experiments have freed
# GPUs 0-2 (captain, 2026-12-29: one experiment at a time). Speed only, as distill8b/scripts/t_widen.sh did for the
# earlier T student: same adapter, vLLM build, shim, harness and settings, 12 sessions per GPU. Sessions already
# done are kept (run_student skips status=done); the ones in flight are stopped and rerun from the start.
#   tmux new -d -s rt-widen "bash scripts/widen_t.sh"        log: logs/chain.log
B=/gpt-lab/long/retrain-t
cd $B
log() { echo "$(date -Is) $*" >> logs/chain.log; }
busy() {  # any compute process on GPUs 0,1,2 (ours is on 3)
  local u; u=$(nvidia-smi --query-gpu=uuid -i 0,1,2 --format=csv,noheader | paste -sd'|')
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -qE "$u"
}
log "widen: waiting for gpu004 GPUs 0-2 to be free"
while busy; do
  grep -q "RUN DONE t-tf" logs/eval-t.log && { log "widen: eval already finished, nothing to do"; exit 0; }
  sleep 60
done
pgrep -f "[r]un_student.py run .*eval/runs/t-tf" >/dev/null || { log "widen: runner not running (grading or ended), not widening"; exit 0; }
echo "$(date -u +%FT%TZ) gpu004 GPUs 0,1,2,3: retrain-t evaluation widened (tmux rt-widen -> rt-vllm DP 4, rt-shim; docker rt-proxy, rt-t-tf-*). Released when DONE/FAILED in logs/chain.log." >> GPUS.txt
log "widen: GPUs 0-2 free; done so far: $(grep -c ' s0 done ' eval/runs/t-tf/progress.log)"
# stop the 1-GPU chain: eval_t.sh first (so it never goes on to grade a partial run), then the runner, its sessions
for p in $(pgrep -f "[b]ash scripts/eval_t.sh"); do kill $p; done
for p in $(pgrep -f "[r]un_student.py run .*eval/runs/t-tf"); do kill $p; done
sleep 10
C=$(docker ps -aq --filter name=^rt-t-tf-); [ -n "$C" ] && docker rm -f $C >/dev/null
tmux kill-session -t rt-eval 2>/dev/null; tmux kill-session -t rt-vllm 2>/dev/null
sleep 30
log "widen: resuming on gpu004 GPUs 0-3, concurrency 48"
echo "$(date -Is) widened to gpu004 GPUs 0-3 (DP 4, CONC 48); resumed" >> logs/eval-t.log
GPUS=0,1,2,3 CONC=48 bash scripts/eval_t.sh >> logs/eval-t.log 2>&1
log "widen: eval_t.sh ended"
