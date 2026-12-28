#!/bin/bash
# distill8b environment setup: training venv (Aidul's lock), vLLM venv, Qwen3-8B weights. Logs in $B/logs.
B=/gpt-lab/long/distill8b
export UV_CACHE_DIR=$B/.uv-cache UV_PYTHON_INSTALL_DIR=$B/.uv-python HF_HOME=$B/hf
mkdir -p $B/logs
cd $B
( $B/bin/uv venv -q -p 3.12 .venv-train && \
  VIRTUAL_ENV=$B/.venv-train $B/bin/uv pip install -q -r requirements-lock.txt --index-strategy unsafe-best-match \
     --extra-index-url https://download.pytorch.org/whl/cu128 && \
  .venv-train/bin/python -c "import torch,transformers,trl,peft;print('TRAIN OK',torch.__version__,transformers.__version__,trl.__version__,peft.__version__,torch.cuda.is_available())" ) > logs/venv-train.log 2>&1 &
( $B/bin/uv venv -q -p 3.12 .venv-vllm && \
  VIRTUAL_ENV=$B/.venv-vllm $B/bin/uv pip install -q vllm && \
  .venv-vllm/bin/python -c "import vllm,torch;print('VLLM OK',vllm.__version__,torch.__version__)" ) > logs/venv-vllm.log 2>&1 &
( $B/bin/uv run -q -p 3.12 --with huggingface-hub python -c "
from huggingface_hub import snapshot_download, HfApi
info = HfApi().model_info('Qwen/Qwen3-8B'); print('REVISION', info.sha)
p = snapshot_download('Qwen/Qwen3-8B', revision=info.sha); print('MODEL OK', p)" ) > logs/download.log 2>&1 &
wait
tail -2 logs/venv-train.log logs/venv-vllm.log logs/download.log
