"""Report over the evaluation runs -> EVAL/REPORT.md (and stdout), with the two tables also as
REPORT_runs.csv and REPORT_pairs.csv.   python3 scripts/eval_report.py

Per run: resolved rate (all official tests pass) overall and per difficulty, share of problems with a solution
file (and how many of those were taken from the chat reply because no tool call wrote one), problems where a
model call was cut at the output limit, output tokens, summed session time.
Paired: each student vs the untuned baseline of its own model and vs the teacher, each baseline vs the teacher,
with an exact McNemar test.
The denominator is always the drawn problems; a problem without a finished session counts as not resolved.
"""
import csv, json
from math import comb

from settings import EVAL, EVAL_RUNS


def mcnemar(b, c):
    """Exact two-sided McNemar p-value for b and c discordant pairs."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(run, problems):
    """{problem dir name: row} for one run, or None if it has not been graded."""
    ev = EVAL / run / "evaluation_results.json"
    if not ev.exists():
        return None
    status = {e["problem"]: e["status"] for e in json.loads(ev.read_text())}
    rows = {}
    for name in problems:
        h = EVAL / run / "workspaces" / name / "harness.json"
        h = json.loads(h.read_text()) if h.exists() else {}
        rows[name] = {"done": name in status, "resolved": status.get(name) == "resolved",
                      "solution": bool(h.get("wrote_file")), "chat": h.get("solution_from") == "chat",
                      "cap": bool(h.get("cap_hits")),
                      "tokens": h.get("output_tokens") or 0, "wall": h.get("wall_s") or 0}
    return rows


def write_csv(path, lines):
    """The Markdown table in lines as a CSV file."""
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows([c.strip() for c in l.strip("|").split("|")]
                                for l in lines if l.startswith("|") and not l.startswith("|---"))


def baseline_of(run):
    """The untuned model a student run is compared with: coder3b-qa -> coder3b-baseline, qa -> baseline."""
    return run.rsplit("-", 1)[0] + "-baseline" if "-" in run else "baseline"


def pct(rows, key="resolved"):
    return f"{100 * sum(r[key] for r in rows) / len(rows):.1f}%" if rows else "-"


def main():
    sel = json.loads((EVAL / "problems" / "selection.json").read_text())
    diff = {p["dir"]: p["difficulty"] for p in sel["problems"]}
    levels = list(dict.fromkeys(diff.values()))
    runs = {r: load(r, diff) for r in EVAL_RUNS}
    out = [f"# APPS test evaluation ({len(diff)} problems, every model in opencode)\n",
           "| Run | Model | Thinking | Finished | Resolved | " + " | ".join(levels) +
           " | Has solution | of which from chat | Cut at output limit | Output tokens | Session time |",
           "|---|---|---|---|---|" + "---|" * len(levels) + "---|---|---|---|---|"]
    for run, (model, think) in EVAL_RUNS.items():
        rows = runs[run]
        think = "no such mode" if think is None else think
        if rows is None:
            out.append(f"| {run} | {model} | {think} | not graded |" + " |" * (len(levels) + 6))
            continue
        v = list(rows.values())
        out.append(f"| {run} | {model} | {think} | {sum(r['done'] for r in v)} | {pct(v)} | "
                   + " | ".join(pct([rows[n] for n in rows if diff[n] == lv]) for lv in levels)
                   + f" | {pct(v, 'solution')} | {sum(r['chat'] for r in v)} | {sum(r['cap'] for r in v)} | "
                     f"{sum(r['tokens'] for r in v):,} | "
                     f"{sum(r['wall'] for r in v) / 3600:.1f} h |")
    out += ["", "## Paired comparisons (same problems)\n",
            "| A | B | Both | Only A | Only B | Neither | A - B | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    baselines = [r for r in EVAL_RUNS if r.endswith("baseline")]
    students = [r for r in EVAL_RUNS if r != "teacher" and r not in baselines]
    for a, b in ([(x, baseline_of(x)) for x in students] + [(x, "teacher") for x in students]
                 + [(x, "teacher") for x in baselines]):
        if runs[a] is None or runs[b] is None:
            continue
        ra, rb = runs[a], runs[b]
        both = sum(ra[n]["resolved"] and rb[n]["resolved"] for n in diff)
        only_a = sum(ra[n]["resolved"] and not rb[n]["resolved"] for n in diff)
        only_b = sum(rb[n]["resolved"] and not ra[n]["resolved"] for n in diff)
        out.append(f"| {a} | {b} | {both} | {only_a} | {only_b} | {len(diff) - both - only_a - only_b} | "
                   f"{100 * (only_a - only_b) / len(diff):+.1f} pts | {mcnemar(only_a, only_b):.2g} |")
    text = "\n".join(out) + "\n"
    (EVAL / "REPORT.md").write_text(text)
    split = out.index("")
    write_csv(EVAL / "REPORT_runs.csv", out[:split])
    write_csv(EVAL / "REPORT_pairs.csv", out[split:])
    print(text)


if __name__ == "__main__":
    main()
