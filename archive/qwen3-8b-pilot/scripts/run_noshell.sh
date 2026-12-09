#!/usr/bin/env bash
# Run OpenCode once per workspace (sequentially) and export the session next to solution.py.
# Usage: scripts/run_noshell.sh runs/noshell/test_0316 [more dirs...]
set -u
OC=/home/long/.opencode/bin/opencode
for d in "$@"; do
  (
    cd "$d" || exit 1
    echo "=== $d start $(date -Is)"
    $OC run --model ollama/qwen3:8b "$(python3 -c 'import sys;print(open(sys.argv[1]).read().replace("{question}",open(sys.argv[2]).read()))' ../../../prompt_noshell.txt question.txt)"
    echo "exit=$?"
    sid=$($OC session list --format json -n 1 | python3 -c 'import json,sys;print(json.load(sys.stdin)[0]["id"])')
    $OC session export "$sid" > "session-$sid.json"
    echo "=== $d done $(date -Is) session=$sid solution=$([ -f solution.py ] && echo yes || echo no)"
  )
done
