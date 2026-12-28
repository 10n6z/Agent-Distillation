import json, collections, glob
B = "/gpt-lab/long/distill8b/eval/runs"
def grades(r):
    return {g["problem_id"]: g for g in map(json.loads, open(f"{B}/{r}/grades.jsonl"))}
base, qa, r = grades("base"), grades("qa"), grades("r")
for name, g in (("base", base), ("qa", qa), ("r", r)):
    ans = [x for x in g.values() if x["status"] != "no_solution"]
    print(f"{name}: answered {len(ans)}, correct when answered {sum(x['resolved'] for x in ans)/len(ans):.0%}, no answer {500-len(ans)}")
for name, g in (("qa", qa), ("r", r)):
    both = sum(base[p]["resolved"] and g[p]["resolved"] for p in g)
    lost = sum(base[p]["resolved"] and not g[p]["resolved"] for p in g)
    won = sum(g[p]["resolved"] and not base[p]["resolved"] for p in g)
    print(f"{name} vs base: both {both}, base-only {lost}, student-only {won}")
# did the baseline run the public tests?
ran = 0; n = 0
for d in glob.glob(f"{B}/base/*/s0"):
    try: ev = open(d + "/events.jsonl").read()
    except Exception: continue
    n += 1; ran += "run_tests" in ev
print(f"base sessions that ran run_tests.py: {ran}/{n}")
# thinking length (generated tokens per request) from shim log
rows = [json.loads(l) for l in open("/gpt-lab/long/distill8b/eval/shim_requests.jsonl")]
for m in ("qwen3-8b-base", "qwen3-8b-r", "qwen3-8b-t"):
    x = sorted(y["n_gen"] for y in rows if y["model"] == m and y["n_prompt"] >= 1200)
    print(m, "median gen tokens per turn", x[len(x)//2], "truncated", sum(y["status"] == "truncated_think" for y in rows if y["model"] == m))
