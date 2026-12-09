#!/usr/bin/env bash
# How the Qwen3 models of the evaluation were put into our own Ollama store (done once, 2026-12-04).
# Aidul's server (port 11435) and his files are only read. Model names are the ones on his server.
#   - the three distilled models: FROM his weight blobs (same sha256 in our store), his parameters.
#   - the baseline: his GGUF has no chat template, so Ollama cannot chat with it. Our copy has the same tensors
#     (checked: 310 tensors, identical bytes) plus the chat template the distilled GGUFs carry
#     (outputs/*/final_adapter/chat_template.jinja, sha256 1907918f...), so only the weights differ.
set -euo pipefail
A=/gpt-lab/aidul/agent-distillation
E=/gpt-lab/long/apps-eval
ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -e $E/ollama-models/manifests ] || [ -e $E/ollama-models/manifests-v2 ] && { echo "$E/ollama-models already holds models"; exit 1; }
mkdir -p $E/models $E/ollama-models
(cd /tmp && PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$A/tools/llama.cpp/gguf-py $A/.venv-gguf/bin/python \
  $A/tools/llama.cpp/gguf-py/gguf/scripts/gguf_new_metadata.py --chat-template "$(cat $A/outputs/qa/final_adapter/chat_template.jinja)" \
  $A/ollama_models/blobs/sha256-a6ecc2396208c8789a92b11d25b01a4c4ea28dd0e90c4c463dd93779b8b45c20 \
  $E/models/Qwen3-1.7B-baseline-bf16-with-chat-template.gguf)
export OLLAMA_HOST=127.0.0.1:11520 OLLAMA_MODELS=$E/ollama-models
OLLAMA_VULKAN=0 CUDA_VISIBLE_DEVICES=0 ollama serve > $E/ollama-create.log 2>&1 &
PID=$!
trap 'kill $PID' EXIT   # by PID only: other `ollama serve` processes on this machine belong to other services
sleep 5
for m in baseline distilled-gptoss120B-QA distilled-gptoss120B-R distilled-gptoss120B-T; do
  ollama create Qwen3-1.7B-$m -f "$ROOT/ollama/Modelfile.Qwen3-1.7B-$m"
done
ollama list
