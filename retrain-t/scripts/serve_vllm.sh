#!/bin/bash
# vLLM for retrain-t (copy of distill8b/scripts/serve_vllm.sh; only the compile cache folder differs): Qwen3-8B BF16, one engine per GPU (data parallel), 64k context via YaRN factor 2
# (user, 2026-12-25: smoke showed thinking filling 32k).
# LoRA adapters (qa, r, t) are added with: LORAS="qa=/path r=/path t=/path" bash scripts/serve_vllm.sh
B=/gpt-lab/long/distill8b
export HF_HOME=$B/hf HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT=/gpt-lab/long/retrain-t/.vllm-cache
REV=b968826d9c46dd6066d109eabc6255188de91218
MODEL=$B/hf/hub/models--Qwen--Qwen3-8B/snapshots/$REV
ARGS=(--served-model-name Qwen/Qwen3-8B --port ${PORT:-18100} --host 127.0.0.1
      --data-parallel-size ${DP:-4} --max-model-len 65536 --seed 42 --gpu-memory-utilization 0.90
      --hf-overrides '{"rope_parameters":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768,"rope_theta":1000000},"max_position_embeddings":65536}'
      --enable-prefix-caching --generation-config vllm)
if [ -n "$LORAS" ]; then ARGS+=(--enable-lora --max-lora-rank 64 --max-loras 3 --lora-modules $LORAS); fi
exec $B/.venv-vllm/bin/vllm serve $MODEL "${ARGS[@]}"
