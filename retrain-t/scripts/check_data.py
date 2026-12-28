#!/usr/bin/env python3
"""Check that the tests-full trajectory SFT set has the same prompt and tool format as the distill8b T data.

Compares, over every record: the system prompt, the user message with the problem text cut out, the tool list,
and the message field layout. The student is evaluated with the distill8b harness, so these must match the old
data for "evaluation matches training" to hold for the new student too.

  python3 -I scripts/check_data.py --old <distill8b T jsonl> --new <tests-full T jsonl>
"""
import argparse, collections, hashlib, json

ap = argparse.ArgumentParser()
ap.add_argument("--old", required=True)
ap.add_argument("--new", required=True)
a = ap.parse_args()


def h(x) -> str:
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]


def profile(path: str) -> dict:
    c = collections.defaultdict(collections.Counter)
    n = 0
    for line in open(path):
        r = json.loads(line)
        m = r["messages"]
        n += 1
        c["system"][h(m[0]["content"]) if m[0]["role"] == "system" else "none"] += 1
        u = m[1]["content"]
        c["user_template"][h(u[: u.index("# Problem")])] += 1
        c["tools"][h(r["tools"])] += 1
        c["roles_after_user"][" ".join(sorted({x["role"] for x in m[2:]}))] += 1
        for x in m[2:]:
            c[f"keys_{x['role']}"][" ".join(sorted(x))] += 1
        c["ran_tests"][r["meta"].get("ran_tests")] += 1
        c["last_role"][m[-1]["role"]] += 1
    return {"records": n, **{k: dict(v) for k, v in c.items()}}


old, new = profile(a.old), profile(a.new)
print(json.dumps({"old": old, "new": new}, indent=1, default=str))
for k in ("system", "user_template", "tools"):
    same = len(old[k]) == 1 and old[k].keys() == new[k].keys()
    print(f"{k}: {'SAME' if same else 'DIFFERENT'}")
