#!/bin/bash
# distill8b day 3: evaluate the three students as soon as their adapters exist.
#  - QA + R: when both trainings are done, vLLM on GPUs 0,1,3 (port 18100, adapters qa + r), both runs at once.
#  - T: when its training is done, its own vLLM on GPU 2 (port 18101, adapter t); the shim routes qwen3-8b-t there.
# Same harness, config (compaction off, 64k) and grading as the baseline.
B=/gpt-lab/long/distill8b
cd $B
waitfor() { until grep -q "TRAIN DONE $1" logs/train-$1.log 2>/dev/null; do
  grep -q "FAILED" logs/train-$1.log 2>/dev/null && { echo "$(date -Is) training $1 FAILED, not evaluating"; return 1; }
  sleep 60; done; }
up() { for i in $(seq 1 60); do curl -s 127.0.0.1:$1/v1/models >/dev/null && return 0; sleep 10; done; return 1; }

qa_r() {
  waitfor qa && waitfor reasoning || return
  echo "$(date -Is) serving qa + r on GPUs 0,1,3"
  tmux new -d -s d8-vllm "CUDA_VISIBLE_DEVICES=0,1,3 DP=3 PORT=18100 LORAS='qa=$B/outputs/qa/final_adapter r=$B/outputs/reasoning/final_adapter' bash scripts/serve_vllm.sh 2>&1 | tee logs/vllm-qa-r.log"
  up 18100 || { echo "$(date -Is) vLLM qa/r did not come up"; return; }
  tmux new -d -s d8-shim "HF_HOME=$B/hf HF_HUB_OFFLINE=1 .venv-train/bin/python scripts/student_shim.py --port 18180 --vllm 127.0.0.1:18100 --host qwen3-8b-t=127.0.0.1:18101 --n-ctx 65536 2>&1 | tee logs/shim-students.log"
  sleep 20
  CONC=18 bash scripts/eval_chain.sh qa:qwen3-8b-qa >> logs/eval-qa.log 2>&1 &
  CONC=18 bash scripts/eval_chain.sh r:qwen3-8b-r >> logs/eval-r.log 2>&1 &
  wait
}
t() {
  waitfor trajectory || return
  echo "$(date -Is) serving t on GPU 2"
  tmux new -d -s d8-vllm-t "CUDA_VISIBLE_DEVICES=2 DP=1 PORT=18101 LORAS='t=$B/outputs/trajectory/final_adapter' bash scripts/serve_vllm.sh 2>&1 | tee logs/vllm-t.log"
  up 18101 || { echo "$(date -Is) vLLM t did not come up"; return; }
  until curl -s 127.0.0.1:18180/v1/models >/dev/null; do sleep 60; done  # shim is started by qa_r
  CONC=12 bash scripts/eval_chain.sh t:qwen3-8b-t >> logs/eval-t.log 2>&1
}
qa_r & t &
wait
echo "$(date -Is) ALL STUDENT EVALS FINISHED"; grep -h "RUN DONE" logs/eval-qa.log logs/eval-r.log logs/eval-t.log
