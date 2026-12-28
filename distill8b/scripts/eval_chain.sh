#!/bin/bash
# distill8b: run one or more models on our 500 APPS test problems through Aidul's harness, then grade.
#   bash scripts/eval_chain.sh <run-name>:<model-id> [...]      e.g. base:qwen3-8b-base  qa:qwen3-8b-qa
# Needs: vLLM (scripts/serve_vllm.sh), shim on :18180, `run_student.py setup` done. CONC = sessions at once.
B=/gpt-lab/long/distill8b
cd $B
for spec in "$@"; do
  run=${spec%%:*}; model=${spec#*:}
  echo "$(date -Is) RUN START $run ($model)"
  .venv-train/bin/python -I scripts/run_student.py run --problems eval/prepared500/problems.jsonl \
      --workspaces eval/workspaces500 --runs eval/runs/$run --model $model --concurrency ${CONC:-64}
  echo "$(date -Is) GRADE $run"
  docker run --rm --network none --user $(id -u):$(id -g) --memory 32g -v /gpt-lab/long:/gpt-lab/long \
      python:3.12-slim python -I $B/scripts/grade500.py --run $B/eval/runs/$run
  echo "$(date -Is) RUN DONE $run"
done
