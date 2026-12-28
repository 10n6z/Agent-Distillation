import json, collections, glob, statistics
from math import comb
B = "/gpt-lab/long/distill8b"
RUNS = ["base", "qa", "r", "t"]
MODEL = {"base": "qwen3-8b-base", "qa": "qwen3-8b-qa", "r": "qwen3-8b-r", "t": "qwen3-8b-t"}
G = {r: {g["problem_id"]: g for g in map(json.loads, open(f"{B}/eval/runs/{r}/grades.jsonl"))} for r in RUNS}
out = {}
for r in RUNS:
    g = G[r]; d = collections.defaultdict(lambda: [0, 0])
    for x in g.values():
        d[x["difficulty"]][0] += x["resolved"]; d[x["difficulty"]][1] += 1
    ans = [x for x in g.values() if x["status"] != "no_solution"]
    secs = sorted(x["seconds"] for x in g.values())
    ran = n = 0
    for e in glob.glob(f"{B}/eval/runs/{r}/*/s0/events.jsonl"):
        n += 1; ran += "run_tests" in open(e).read()
    o = {"resolved": sum(x["resolved"] for x in g.values()), "n": len(g),
         "by_difficulty": {k: v for k, v in d.items()},
         "source": dict(collections.Counter(str(x["source"]) for x in g.values())),
         "status": dict(collections.Counter(x["status"] for x in g.values())),
         "answered": len(ans), "precision": round(sum(x["resolved"] for x in ans) / len(ans), 3),
         "session_seconds_median": round(statistics.median(secs)), "session_seconds_max": round(secs[-1]),
         "sessions_ran_run_tests": [ran, n]}
    if r != "base":
        b = G["base"]
        bo = sum(b[p]["resolved"] and not g[p]["resolved"] for p in b)
        so = sum(g[p]["resolved"] and not b[p]["resolved"] for p in b)
        m = bo + so
        o["vs_base"] = {"base_only": bo, "student_only": so,
                        "mcnemar_exact_p": min(1.0, 2 * sum(comb(m, i) for i in range(min(bo, so) + 1)) / 2 ** m)}
    out[r] = o
rows = [json.loads(l) for l in open(f"{B}/eval/shim_requests.jsonl")]
print("shim keys", sorted(rows[0].keys()))
for r in RUNS:
    x = [y for y in rows if y["model"] == MODEL[r]]
    turns = sorted(y["n_gen"] for y in x if y["n_prompt"] >= 1200)
    out[r]["shim"] = {"requests": len(x), "status": dict(collections.Counter(y["status"] for y in x)),
                      "median_gen_tokens_per_turn": turns[len(turns) // 2] if turns else None,
                      "max_prompt_tokens": max((y["n_prompt"] for y in x), default=None),
                      "requests_over_60s": sum(y["secs"] > 60 for y in x),
                      "max_request_secs": max((y["secs"] for y in x), default=None)}
p = [json.loads(l) for l in open(f"{B}/eval/prepared500/problems.jsonl")]
print("problem keys", sorted(p[0].keys()))
json.dump(out, open(f"{B}/eval/report_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
