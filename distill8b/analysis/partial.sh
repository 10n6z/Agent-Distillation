#!/bin/bash
# Partial grade of a running eval (copy of finished episodes), compared with the baseline on the same problems.
B=/gpt-lab/long/distill8b; R=$1; T=/tmp/d8-part-$R
cd $B; rm -rf $T; mkdir -p $T
for d in eval/runs/$R/*/; do [ -f $d/s0/run.json ] && cp -r $d $T/; done
docker run --rm --network none --user $(id -u):$(id -g) --memory 32g -v /gpt-lab/long:/gpt-lab/long -v $T:$T python:3.12-slim python -I $B/scripts/grade500.py --run $T > /dev/null 2>&1
python3 - $T <<'PY'
import json, sys
T = sys.argv[1]
b = {json.loads(l)["problem_id"]: json.loads(l)["resolved"] for l in open("/gpt-lab/long/distill8b/eval/runs/base/grades.jsonl")}
g = [json.loads(l) for l in open(T + "/grades.jsonl")]
import collections
by = collections.defaultdict(lambda: [0, 0, 0])
for x in g:
    by[x["difficulty"]][0] += x["resolved"]; by[x["difficulty"]][1] += b[x["problem_id"]]; by[x["difficulty"]][2] += 1
print("finished", len(g), "student", sum(x["resolved"] for x in g), "base_same", sum(b[x["problem_id"]] for x in g))
print({k: tuple(v) for k, v in by.items()}, collections.Counter(x["source"] for x in g))
PY
rm -rf $T
