#!/bin/bash
# distill8b day 2: wait for the baseline evaluation, free the GPUs, then train QA / R / T (one GPU each).
# Each format: 2-step smoke on 8 examples first, then the full run. Logs in logs/train-<fmt>.log.
B=/gpt-lab/long/distill8b
cd $B
export HF_HOME=$B/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
until grep -q "RUN DONE base" logs/eval-chain.log; do sleep 60; done
echo "$(date -Is) baseline done; stopping vLLM + shim"
tmux kill-session -t d8-shim 2>/dev/null; tmux kill-session -t d8-vllm 2>/dev/null
sleep 30
train() {  # fmt gpu
  local f=$1 g=$2
  {
    echo "$(date -Is) SMOKE $f on GPU $g"
    CUDA_VISIBLE_DEVICES=$g .venv-train/bin/python train.py --config configs/qwen3-8b_$f.yaml \
        --max-examples 8 --max-steps 2 --output-dir outputs/smoke_$f || { echo "$(date -Is) SMOKE FAILED $f"; return 1; }
    echo "$(date -Is) FULL $f on GPU $g"
    CUDA_VISIBLE_DEVICES=$g .venv-train/bin/python train.py --config configs/qwen3-8b_$f.yaml \
        && echo "$(date -Is) TRAIN DONE $f" || echo "$(date -Is) TRAIN FAILED $f"
  } > logs/train-$f.log 2>&1
}
train qa 0 & train reasoning 1 & train trajectory 2 &
wait
echo "$(date -Is) ALL TRAINING FINISHED"; grep -h "TRAIN DONE\|FAILED" logs/train-*.log
