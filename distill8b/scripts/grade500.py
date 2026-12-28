#!/usr/bin/env python3
"""Grade one evaluation run on our 500 APPS test problems.

For every episode runs/<pid>/s0: the graded solution is work/solution.py ("tool"); without one, the code of the
last non-empty assistant text reply in export.json ("chat"; last fenced Python block, else last fenced block,
else the whole reply: extract_code from ~/apps-train/scripts/harness.py, rule of 2026-12-04). Strict: every test.
stdin problems are graded with our evaluate.py (the grader of the 17 earlier runs); the 2 call-based problems
with Aidul's judge.py, because in this harness solution.py defines the function (it is not a program).

Runs model-written code: start it inside a container without network, e.g.
  docker run --rm --network none --user $(id -u):$(id -g) -v /gpt-lab/long:/gpt-lab/long python:3.12-slim \
    python -I /gpt-lab/long/distill8b/scripts/grade500.py --run /gpt-lab/long/distill8b/eval/runs/base

Writes <run>/graded/<pid>.py, <run>/grades.jsonl and <run>/grades_summary.json.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures as cf, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate  # noqa: E402  (copy of ~/apps-train/scripts/evaluate.py)
import judge     # noqa: E402  (Aidul's)


def extract_code(reply: str) -> str:
    for tag in (r"(?:python3?|py)", r"[^\n`]*"):
        blocks = re.findall(r"```" + tag + r"[ \t]*\n(.*?)```", reply, re.S | re.I)
        if blocks:
            return blocks[-1]
    return reply


def last_reply(export: Path) -> str | None:
    """Last non-empty assistant text of the session: from export.json, or (export failed) from the
    `opencode run --format json` event stream, whose "text" events carry the same text parts."""
    if export.exists():
        msgs = json.loads(export.read_text()).get("messages", [])
        texts = ["".join(p.get("text", "") for p in m.get("parts", []) if p.get("type") == "text")
                 for m in msgs if m.get("info", {}).get("role") == "assistant"]
    else:
        events = export.parent / "events.jsonl"
        if not events.exists():
            return None
        texts = []
        for line in events.open(errors="replace"):
            try:
                e = json.loads(line)
            except Exception:
                continue
            if e.get("type") == "text":
                texts.append(e.get("part", {}).get("text", ""))
    texts = [t for t in texts if t.strip()]
    return texts[-1] if texts else None


def grade(ep: Path, prob: dict, hidden: dict, problems_dir: Path, out_dir: Path) -> dict:
    pid = prob["problem_id"]
    meta = json.loads((ep / "run.json").read_text()) if (ep / "run.json").exists() else {}
    res = {"problem_id": pid, "difficulty": prob["difficulty"], "mode": prob["mode"],
           "run_status": meta.get("status"), "seconds": meta.get("seconds")}
    sol = ep / "work" / "solution.py"
    dest = out_dir / f"{pid}.py"
    if sol.exists():
        res["source"] = "tool"; dest.write_text(sol.read_text(errors="replace"))
    else:
        reply = last_reply(ep / "export.json")
        if reply is None:
            return res | {"source": None, "status": "no_solution", "resolved": False}
        res["source"] = "chat"; dest.write_text(extract_code(reply))
    if prob["mode"] == "stdio":
        r = evaluate.evaluate(problems_dir / f"test_{pid:04d}", solution=dest)
        return res | {"status": r["status"], "passed": r["num_passed"], "n_tests": r["num_tests"],
                      "resolved": r["status"] == "resolved"}
    h = hidden[pid]
    out = judge.run_all(dest, h["mode"], h["tests"], h["fn_name"], timeout=6.0, stop_on_fail=False)
    ok = sum(x["ok"] for x in out)
    return res | {"status": "resolved" if ok == len(out) else "failed", "passed": ok, "n_tests": len(out),
                  "resolved": ok == len(out)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--prepared", type=Path, default=HERE.parent / "eval/prepared500")
    ap.add_argument("--problems-dir", type=Path, default=Path("/gpt-lab/long/apps-eval/problems"))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    probs = [json.loads(l) for l in (a.prepared / "problems.jsonl").open()]
    hidden = {h["problem_id"]: h for h in map(json.loads, (a.prepared / "hidden_tests.jsonl").open())}
    out_dir = a.run / "graded"; out_dir.mkdir(exist_ok=True)
    todo = [p for p in probs if (a.run / str(p["problem_id"]) / "s0" / "run.json").exists()]
    with cf.ThreadPoolExecutor(a.workers) as ex:
        rows = list(ex.map(lambda p: grade(a.run / str(p["problem_id"]) / "s0", p, hidden, a.problems_dir, out_dir), todo))
    with (a.run / "grades.jsonl").open("w") as f:
        for r in sorted(rows, key=lambda r: r["problem_id"]):
            f.write(json.dumps(r) + "\n")
    by = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["difficulty"]][0] += r["resolved"]; by[r["difficulty"]][1] += 1
    summary = {"finished": len(rows), "of": len(probs), "resolved": sum(r["resolved"] for r in rows),
               "resolved_pct_of_500": round(100 * sum(r["resolved"] for r in rows) / len(probs), 1),
               "by_difficulty": {k: {"resolved": v[0], "n": v[1], "pct": round(100 * v[0] / v[1], 1)} for k, v in sorted(by.items())},
               "source": dict(collections.Counter(str(r["source"]) for r in rows)),
               "run_status": dict(collections.Counter(str(r["run_status"]) for r in rows)),
               "status": dict(collections.Counter(r["status"] for r in rows))}
    (a.run / "grades_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
