#!/usr/bin/env bash
# How the Qwen2.5-Coder models of the evaluation were put into our own Ollama store (done once, 2026-12-08).
# Aidul's server (port 11435) and his files are only read. Model names are the ones on his server; each
# Modelfile is FROM his weight blob (same sha256 in our store) with his four parameters. Unlike his Qwen3
# baseline, these baselines carry a chat template, so no file is changed.
set -euo pipefail
E=/gpt-lab/long/apps-eval
ROOT=$(cd "$(dirname "$0")/.." && pwd)
MODELS=$(for s in 1.5B 3B 7B; do for m in distilled-gptoss120B-QA distilled-gptoss120B-R distilled-gptoss120B-T baseline; do
  echo Qwen2.5-Coder-$s-$m; done; done)
for m in $MODELS; do
  { OLLAMA_HOST=127.0.0.1:11435 ollama show --modelfile $m | grep "^FROM /"
    printf 'PARAMETER num_ctx 16384\nPARAMETER num_predict 4096\nPARAMETER temperature 0\nPARAMETER seed 42\n'
  } > "$ROOT/ollama/Modelfile.$m"
done
export OLLAMA_HOST=127.0.0.1:11520 OLLAMA_MODELS=$E/ollama-models
OLLAMA_VULKAN=0 CUDA_VISIBLE_DEVICES=0 ollama serve > $E/ollama-create-coder.log 2>&1 &
PID=$!
trap 'kill $PID' EXIT   # by PID only: other `ollama serve` processes on this machine belong to other services
sleep 5
for m in $MODELS; do ollama create $m -f "$ROOT/ollama/Modelfile.$m"; done
ollama list
