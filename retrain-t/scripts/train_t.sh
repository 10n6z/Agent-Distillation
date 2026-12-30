#!/bin/bash
# retrain-t: train the T student on the tests-full data with the distill8b training code, venv and recipe.
# Dry run (all masks and lengths), 2-step smoke on 8 examples, then the full run, on one GPU.
#   GPU=<index> bash scripts/train_t.sh      log: logs/train-t.log
B=/gpt-lab/long/retrain-t
D=/gpt-lab/long/distill8b    # training code (train.py, src/), venv and Hugging Face cache, used unchanged
cd $B
export HF_HOME=$D/hf HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CFG=$B/configs/qwen3-8b_trajectory.yaml
{
  echo "$(date -Is) DRY RUN"
  $D/.venv-train/bin/python $D/train.py --config $CFG --dry-run --output-dir $B/outputs/dryrun \
      || { echo "$(date -Is) DRY RUN FAILED"; exit 1; }
  echo "$(date -Is) SMOKE on GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU $D/.venv-train/bin/python $D/train.py --config $CFG \
      --max-examples 8 --max-steps 2 --output-dir $B/outputs/smoke || { echo "$(date -Is) SMOKE FAILED"; exit 1; }
  echo "$(date -Is) FULL on GPU $GPU"
  CUDA_VISIBLE_DEVICES=$GPU $D/.venv-train/bin/python $D/train.py --config $CFG \
      && echo "$(date -Is) TRAIN DONE" || echo "$(date -Is) TRAIN FAILED"
} >> logs/train-t.log 2>&1
