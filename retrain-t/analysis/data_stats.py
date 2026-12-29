"""Compare the earlier T training set (distill8b) with the tests-full one: size, problems, difficulty, and how long
the supervised assistant turns are (reasoning and visible text, in characters).

  python3 -I analysis/data_stats.py        (on gpu004; writes data/data_stats.json)
"""
import collections, json, statistics

SETS = {"t": "/gpt-lab/long/distill8b/data/opencode_trajectory_train.jsonl",
        "t-tf": "/gpt-lab/long/retrain-t/data/trajectory_train.jsonl"}
out, pids = {}, {}
for k, path in SETS.items():
    rows = [json.loads(l) for l in open(path)]
    pids[k] = {r["meta"]["problem_id"] for r in rows}
    turns = [m for r in rows for m in r["messages"] if m["role"] == "assistant"]
    rs = [len(m.get("reasoning_content") or "") for m in turns]
    med = lambda xs: statistics.median(xs) if xs else None  # noqa: E731
    out[k] = {"records": len(rows), "problems": len(pids[k]),
              "by_difficulty": dict(collections.Counter(r["meta"]["difficulty"] for r in rows)),
              "ran_tests": sum(bool(r["meta"].get("ran_tests")) for r in rows),
              "assistant_turns_per_record_median": med([sum(m["role"] == "assistant" for m in r["messages"]) for r in rows]),
              "tool_calls_per_record_median": med([r["meta"]["n_tool_calls"] for r in rows]),
              "turns_with_reasoning": sum(x > 0 for x in rs), "turns": len(turns),
              "reasoning_chars_per_turn_median": med([x for x in rs if x]),
              "reasoning_chars_per_record_median": med([sum(len(m.get("reasoning_content") or "") for m in r["messages"]
                                                            if m["role"] == "assistant") for r in rows])}
out["shared_problems"] = len(pids["t"] & pids["t-tf"])
json.dump(out, open("/gpt-lab/long/retrain-t/data/data_stats.json", "w"), indent=1)
print(json.dumps(out, indent=1))
