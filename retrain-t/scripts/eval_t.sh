#!/bin/bash
# retrain-t: evaluate the new T student on the 500 APPS test problems with the distill8b harness and grader.
# Waits for the training, then: vLLM (adapter served as "t", so the OpenCode model id stays qwen3-8b-t and every
# request is rendered exactly as for the earlier T student), shim, docker network + proxy, 500 sessions, grading.
#   GPUS=3 CONC=12 bash scripts/eval_t.sh        log: logs/eval-t.log
# Resumable: episodes with status done are skipped, so it can be restarted with more GPUs (same harness/config).
B=/gpt-lab/long/retrain-t
D=/gpt-lab/long/distill8b
RUN=t-tf
VPORT=18300 SPORT=18380
GPUS=${GPUS:-3}
cd $B
until grep -q "TRAIN DONE" logs/train-t.log 2>/dev/null; do
  grep -qE "SMOKE FAILED|TRAIN FAILED" logs/train-t.log && { echo "$(date -Is) training FAILED, not evaluating"; exit 1; }
  sleep 60
done
up() { for i in $(seq 1 90); do curl -s 127.0.0.1:$1/v1/models >/dev/null && return 0; sleep 10; done; return 1; }

ndp=$(echo $GPUS | tr , '\n' | wc -l)
echo "$(date -Is) serving t on GPUs $GPUS (DP $ndp)"
tmux kill-session -t rt-vllm 2>/dev/null
tmux new -d -s rt-vllm "CUDA_VISIBLE_DEVICES=$GPUS DP=$ndp PORT=$VPORT LORAS='t=$B/outputs/trajectory/final_adapter' bash scripts/serve_vllm.sh 2>&1 | tee -a logs/vllm-t.log"
up $VPORT || { echo "$(date -Is) vLLM did not come up"; exit 1; }
if ! curl -s 127.0.0.1:$SPORT/v1/models >/dev/null; then
  tmux new -d -s rt-shim "HF_HOME=$D/hf HF_HUB_OFFLINE=1 $D/.venv-train/bin/python scripts/student_shim.py --port $SPORT --vllm 127.0.0.1:$VPORT --n-ctx 65536 2>&1 | tee -a logs/shim.log"
  up $SPORT || { echo "$(date -Is) shim did not come up"; exit 1; }
fi
# network + proxy, as run_student.py setup does (the OpenCode home template was copied, not re-made)
docker network ls --format '{{.Name}}' | grep -qx rt-internal || docker network create --internal rt-internal
if ! docker ps --format '{{.Names}}' | grep -qx rt-proxy; then
  mkdir -p runtime/student-proxy-logs
  docker run -d --name rt-proxy --restart unless-stopped --add-host=host.docker.internal:host-gateway \
      --user $(id -u):$(id -g) -v $B/scripts:/s:ro -v $B/runtime/student-proxy-logs:/logs python:3.12-slim \
      python -I /s/ollama_proxy.py --listen 0.0.0.0:11434 --upstream host.docker.internal:$SPORT --log /logs/requests.jsonl
  docker network connect rt-internal rt-proxy
fi
echo "$(date -Is) RUN START $RUN (qwen3-8b-t, conc ${CONC:-12})"
$D/.venv-train/bin/python -I scripts/run_student.py run --problems eval/prepared500/problems.jsonl \
    --workspaces eval/workspaces500 --runs eval/runs/$RUN --model qwen3-8b-t --concurrency ${CONC:-12}
echo "$(date -Is) GRADE $RUN"
docker run --rm --network none --user $(id -u):$(id -g) --memory 32g -v /gpt-lab/long:/gpt-lab/long \
    python:3.12-slim python -I $B/scripts/grade500.py --run $B/eval/runs/$RUN
echo "$(date -Is) RUN DONE $RUN"
