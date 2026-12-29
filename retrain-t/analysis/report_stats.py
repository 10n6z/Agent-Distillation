"""Numbers for retrain-t/README.md: the new T student (t-tf) against untuned Qwen3-8B (base) and the earlier T student
(t), all on the same 500 problems, harness and grader. Same measures as distill8b/analysis/report_stats.py.

  python3 -I analysis/report_stats.py        (on gpu004; writes eval/report_stats.json)
"""
import collections, glob, json, statistics
from math import comb

D, B = "/gpt-lab/long/distill8b", "/gpt-lab/long/retrain-t"
RUNS = {"base": f"{D}/eval/runs/base", "t": f"{D}/eval/runs/t", "t-tf": f"{B}/eval/runs/t-tf"}
SHIM = {"base": (f"{D}/eval/shim_requests.jsonl", "qwen3-8b-base"), "t": (f"{D}/eval/shim_requests.jsonl", "qwen3-8b-t"),
        "t-tf": (f"{B}/eval/shim_requests.jsonl", "qwen3-8b-t")}


def mcnemar(b: int, c: int) -> float:
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def paired(g: dict, ref: dict) -> dict:
    assert g.keys() == ref.keys()
    ro = sum(ref[p]["resolved"] and not g[p]["resolved"] for p in ref)
    so = sum(g[p]["resolved"] and not ref[p]["resolved"] for p in ref)
    return {"ref_only": ro, "student_only": so, "mcnemar_exact_p": mcnemar(ro, so)}


G = {r: {g["problem_id"]: g for g in map(json.loads, open(f"{d}/grades.jsonl"))} for r, d in RUNS.items()}
out = {}
for r, d in RUNS.items():
    g = G[r]; by = collections.defaultdict(lambda: [0, 0])
    for x in g.values():
        by[x["difficulty"]][0] += x["resolved"]; by[x["difficulty"]][1] += 1
    ans = [x for x in g.values() if x["status"] != "no_solution"]
    secs = sorted(x["seconds"] for x in g.values())
    ran = n = 0
    for e in glob.glob(f"{d}/*/s0/events.jsonl"):
        n += 1; ran += "run_tests" in open(e).read()
    o = {"resolved": sum(x["resolved"] for x in g.values()), "n": len(g), "by_difficulty": dict(by),
         "source": dict(collections.Counter(str(x["source"]) for x in g.values())),
         "status": dict(collections.Counter(x["status"] for x in g.values())),
         "answered": len(ans), "precision": round(sum(x["resolved"] for x in ans) / len(ans), 3),
         "session_seconds_median": round(statistics.median(secs)), "session_seconds_max": round(secs[-1]),
         "sessions_ran_run_tests": [ran, n]}
    if r != "base":
        o["vs_base"] = paired(g, G["base"])
    if r == "t-tf":
        o["vs_t"] = paired(g, G["t"])
    log, mid = SHIM[r]
    x = [y for y in map(json.loads, open(log)) if y["model"] == mid]
    turns = sorted(y["n_gen"] for y in x if y["n_prompt"] >= 1200)  # conversation turns, not session-title calls
    o["shim"] = {"requests": len(x), "status": dict(collections.Counter(y["status"] for y in x)),
                 "median_gen_tokens_per_turn": turns[len(turns) // 2] if turns else None,
                 "max_prompt_tokens": max((y["n_prompt"] for y in x), default=None)}
    out[r] = o
json.dump(out, open(f"{B}/eval/report_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
