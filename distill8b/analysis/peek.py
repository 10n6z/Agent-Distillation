import json, glob, sys, re, collections
for r in ("qa", "r"):
    eps = sorted(glob.glob(f"/gpt-lab/long/distill8b/eval/runs/{r}/*/s0"))
    c = collections.Counter()
    for d in eps:
        try: ex = json.load(open(d + "/export.json"))
        except Exception: c["no_export"] += 1; continue
        msgs = ex.get("messages", [])
        asst = [m for m in msgs if m.get("info", {}).get("role") == "assistant"]
        texts = ["".join(p.get("text", "") for p in m.get("parts", []) if p.get("type") == "text") for m in asst]
        tools = sum(1 for m in asst for p in m.get("parts", []) if p.get("type") == "tool")
        last = next((t for t in reversed(texts) if t.strip()), "")
        c["has_code_block" if "```" in last else ("empty" if not last else "text_no_block")] += 1
        c[f"tools_{min(tools,3)}"] += 1
    print(r, len(eps), dict(c))
    d = eps[0]; ex = json.load(open(d + "/export.json"))
    for m in ex["messages"][-2:]:
        for p in m.get("parts", []):
            if p.get("type") in ("text", "reasoning"): print("  ", m["info"]["role"], p["type"], repr(p.get("text", "")[:400]))
