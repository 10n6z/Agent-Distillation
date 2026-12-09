#!/usr/bin/env bash
# Output limit of the Qwen models raised from 4,096 to 8,192 tokens per model call (user, 2026-12-08): the
# Modelfiles in ollama/ carry `num_predict 8192`, and this registers them again in our own Ollama store (the
# weight blobs are already there; only the parameter changes). Aidul's server and files are not touched.
set -euo pipefail
E=/gpt-lab/long/apps-eval
ROOT=$(cd "$(dirname "$0")/.." && pwd)
export OLLAMA_HOST=127.0.0.1:11540 OLLAMA_MODELS=$E/ollama-models
OLLAMA_VULKAN=0 CUDA_VISIBLE_DEVICES=0 ollama serve > $E/ollama-create-limit.log 2>&1 &
PID=$!
trap 'kill $PID' EXIT   # by PID only: other `ollama serve` processes on this machine belong to other services
sleep 5
for f in "$ROOT"/ollama/Modelfile.Qwen*; do
  grep -q "^PARAMETER num_predict 8192$" "$f"
  ollama create "${f##*/Modelfile.}" -f "$f"
done
for f in "$ROOT"/ollama/Modelfile.Qwen*; do ollama show --parameters "${f##*/Modelfile.}" | grep num_predict; done
