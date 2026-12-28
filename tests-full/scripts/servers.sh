#!/usr/bin/env bash
# Our own Ollama servers on gpu003 (the system service on 11434 is not touched) + Aidul's logging proxy per server.
#   servers.sh store   private model store: gpt-oss-120b-ctx32k = gpt-oss:120b (symlinked from /gpt-lab/ollama/models)
#                      + params from configs/Modelfile.gpt-oss-120b-ctx32k (scripts/make_model.py)
#   servers.sh start   server i on GPUs (0,1 | 2,3), CPUs of NUMA node i, CUDA forced, 4 slots, port 1145{1,2};
#                      proxy i on 127.0.0.1:1146{1,2} -> server i, logs to runtime/proxy-logs/requests-<i>.jsonl
#   servers.sh stop    stop exactly the PIDs in runtime/pids (process groups started here)
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
STORE=$ROOT/ollama-models SHARED=/gpt-lab/ollama/models RT=$ROOT/runtime
MODEL=gpt-oss-120b-ctx32k
mkdir -p "$RT/proxy-logs"
GPUS=(0,1 2,3)

serve_env() {  # serve_env <i>: run the rest with server i's environment
  local i=$1; shift
  env -u OLLAMA_HOST -u OLLAMA_MODELS OLLAMA_HOST=127.0.0.1:$((11451 + i)) OLLAMA_MODELS="$STORE" \
    OLLAMA_NOPRUNE=1 OLLAMA_NUM_PARALLEL=4 OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=-1 OLLAMA_SCHED_SPREAD=1 \
    OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=f16 OLLAMA_VULKAN=0 CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$@"
}

case ${1:-} in
store)
  python3 -I "$ROOT/scripts/make_model.py" "$STORE" "$SHARED" "$ROOT/configs/Modelfile.gpt-oss-120b-ctx32k"
  ;;
start)
  [ ! -s "$RT/pids" ] || { echo "already running? $RT/pids"; exit 1; }
  loads=()
  for i in 0 1; do
    cpus=$(cat /sys/devices/system/node/node$i/cpulist)
    setsid bash -c "$(declare -f serve_env); GPUS=(${GPUS[*]}); STORE='$STORE'; serve_env $i taskset -c $cpus ollama serve" \
      >> "$RT/server-$i.log" 2>&1 < /dev/null & echo $! >> "$RT/pids"
    setsid python3 -I "$ROOT/scripts/ollama_proxy.py" --listen 127.0.0.1:$((11461 + i)) \
      --upstream 127.0.0.1:$((11451 + i)) --log "$RT/proxy-logs/requests-$i.jsonl" \
      >> "$RT/proxy-$i.log" 2>&1 < /dev/null & echo $! >> "$RT/pids"
  done
  for i in 0 1; do
    for _ in $(seq 60); do curl -sf http://127.0.0.1:$((11451 + i))/api/version >/dev/null && break; sleep 1; done
    curl -sf http://127.0.0.1:$((11451 + i))/api/generate -d "{\"model\":\"$MODEL\"}" >/dev/null & loads+=($!)
  done
  wait "${loads[@]}"  # not a bare `wait`: that would also wait for the servers
  for i in 0 1; do curl -s http://127.0.0.1:$((11461 + i))/api/ps; echo; done
  ;;
stop)
  [ -s "$RT/pids" ] || exit 0
  for p in $(cat "$RT/pids"); do kill -TERM -- -"$p" 2>/dev/null || true; done
  rm -f "$RT/pids"
  ;;
*) sed -n 2,8p "$0"; exit 1 ;;
esac
