#!/bin/bash
# Track B post-processing (plan step 6): hidden-test verification in the sandbox, then the three SFT files.
set -x
T=$HOME/apps-train-tests
cd $T
mkdir -p verify sft
( cd verify && PATH=/usr/sbin:$PATH SANDBOX_RW=$PWD SANDBOX_RO=$T/runs:$T/prepared:$T/workspaces:$T/scripts \
  ../scripts/sandbox.sh python3 -I $T/scripts/verify_runs.py --runs $T/runs --out $PWD \
  --hidden $T/prepared/hidden_tests.jsonl --workspaces $T/workspaces --workers 16 ) || { echo VERIFY FAILED; exit 1; }
python3 -I scripts/build_sft.py --runs runs --verify verify --out sft --problems prepared/problems.jsonl \
  --proxy-logs runtime/proxy-logs || { echo BUILD_SFT FAILED; exit 1; }
python3 -I scripts/build_qa_reasoning.py --traj sft/trajectory_train.jsonl --runs runs --problems prepared/problems.jsonl \
  --out-qa sft/qa_train.jsonl --out-reasoning sft/reasoning_train.jsonl || { echo BUILD_QA FAILED; exit 1; }
cat verify/summary.json sft/summary.json
wc -l sft/*.jsonl
echo POST DONE
