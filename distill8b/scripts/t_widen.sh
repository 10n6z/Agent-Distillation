#!/bin/bash
# When the R evaluation is graded, move the T evaluation from 1 GPU to all 4 (speed only; same harness/config).
# Finished T episodes are kept (run_student skips status=done); in-flight ones rerun from scratch.
B=/gpt-lab/long/distill8b
cd $B
until grep -q "RUN DONE r" logs/eval-r.log; do sleep 60; done
echo "$(date -Is) R graded; widening T to 4 GPUs. T done so far: $(grep -c ' s0 ' eval/runs/t/progress.log)"
tmux kill-session -t d8-steval          # student_eval_chain.sh -> eval_chain t -> run_student (ours)
sleep 5
C=$(docker ps -aq --filter name=^d8-t-); [ -n "$C" ] && docker rm -f $C >/dev/null
tmux kill-session -t d8-vllm-t; tmux kill-session -t d8-vllm
sleep 30
tmux new -d -s d8-vllm-t "DP=4 PORT=18101 LORAS='t=$B/outputs/trajectory/final_adapter' bash scripts/serve_vllm.sh 2>&1 | tee logs/vllm-t4.log"
for i in $(seq 1 60); do curl -s 127.0.0.1:18101/v1/models >/dev/null && break; sleep 10; done
curl -s 127.0.0.1:18101/v1/models >/dev/null || { echo "$(date -Is) vLLM t4 did not come up"; exit 1; }
echo "$(date -Is) T resumes on 4 GPUs"
echo "$(date -Is) widened to 4 GPUs (CONC 48); resumed" >> logs/eval-t.log
CONC=48 bash scripts/eval_chain.sh t:qwen3-8b-t >> logs/eval-t.log 2>&1
echo "$(date -Is) T eval finished"
