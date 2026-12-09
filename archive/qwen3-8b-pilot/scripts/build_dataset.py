"""Convert exported OpenCode sessions into Open-SWE-Traces-style records (dataset.json, a JSON array).

Usage:
  python3 scripts/build_dataset.py problems/test_*/question         # or runs/noshell/test_*
  python3 scripts/build_dataset.py runs/shell/test_* --out dataset_shell.json

Each workspace dir must contain exactly one exported session (`opencode session export <id> > session-*.json`)
and, if the agent wrote one, solution.py. The problem is taken from the `test_<id>` component of the path and
graded against problems/test_<id>/tests with scripts/evaluate.py.

Message schema (Open-SWE-Traces superset): every message has
  role, content, reasoning_content, tool_calls, tool_call_id, name
Open-SWE-Traces has no tool_call_id/name on tool messages; they are added so tool responses link to their call.
"""
import argparse, json, re, shutil, sqlite3, sys, tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import evaluate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = Path.home() / ".local/share/opencode/opencode.db"


def msg(role, content="", reasoning=None, tool_calls=None, tool_call_id=None, name=None):
    return {"role": role, "content": content, "reasoning_content": reasoning,
            "tool_calls": tool_calls, "tool_call_id": tool_call_id, "name": name}


def tool_output(state):
    if state.get("status") == "error":
        return str(state.get("error", "")), True
    if state.get("status") != "completed":
        return f"[tool did not complete: status={state.get('status')}]", True
    parts = state.get("content") or []
    text = "".join(p["text"] if p.get("type") == "text" else json.dumps(p) for p in parts)
    return text, False


def convert_messages(raw, notes):
    out = []
    for m in raw:
        t = m.get("type")
        if t == "user":
            if m.get("files"):
                notes["warnings"].append(f"user message {m['id']} has attached files not inlined")
            out.append(msg("user", m.get("text", "")))
        elif t == "assistant":
            reasoning, text, calls, results = [], [], [], []
            for p in m.get("content", []):
                pt = p.get("type")
                if pt == "reasoning":
                    reasoning.append(p.get("text", ""))
                elif pt == "text":
                    text.append(p.get("text", ""))
                elif pt == "tool":
                    calls.append({"id": p["id"], "type": "function",
                                  "function": {"name": p["name"],
                                               "arguments": json.dumps(p.get("state", {}).get("input", {}))}})
                    content, is_err = tool_output(p.get("state", {}))
                    if is_err:
                        notes["tool_errors"].append({"tool_call_id": p["id"], "name": p["name"], "error": content})
                    if (p.get("state", {}).get("metadata") or {}).get("truncated"):
                        notes["truncated_tool_outputs"].append(p["id"])
                    results.append(msg("tool", content, tool_call_id=p["id"], name=p["name"]))
                else:
                    notes["warnings"].append(f"unconverted assistant part type {pt!r} in {m['id']}")
            if m.get("error"):
                notes["assistant_errors"].append({"message_id": m["id"], "error": m["error"]})
                if not m.get("content"):
                    continue  # aborted before any output: nothing reached the model context
            out.append(msg("assistant", "".join(text), "".join(reasoning) or None, calls or None))
            out.extend(results)
        elif t == "synthetic":
            # Harness-injected notice (e.g. server restart) sent to the model as a user turn; keep it, flag it.
            notes["harness_notices"].append({"message_id": m["id"], "notice": (m.get("metadata") or {}).get("notice"),
                                             "text": m.get("text", "")})
            out.append(msg("user", m.get("text", "")))
        elif t == "compaction":
            # OpenCode replaced earlier context with this summary; later turns saw it instead of full history.
            notes["compactions"].append({"message_id": m["id"], "reason": m.get("reason"), "status": m.get("status"),
                                         "keep_id": (m.get("metadata") or {}).get("keepID"),
                                         "summarizer_tokens": m.get("tokens")})
            out.append(msg("user", m.get("summary", "")))
        elif t != "idle":  # idle = end-of-session marker, kept in metadata.harness.session_outcome
            notes["warnings"].append(f"unconverted message type {t!r} ({m.get('id')})")
    return out


JSON_TYPES = {str: "string", bool: "boolean", int: "integer", float: "number", list: "array", dict: "object"}


def tools_from_calls(messages):
    """Tools the agent called in this session: names and argument types seen in its calls.
    The export has no tool descriptions or full schemas, so only observed fields are recorded."""
    tools = {}
    for m in messages:
        for tc in m["tool_calls"] or []:
            f = tc["function"]
            props = tools.setdefault(f["name"], {})
            for k, v in json.loads(f["arguments"]).items():
                props.setdefault(k, {"type": JSON_TYPES.get(type(v), "null")})
    return [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": p}}}
            for n, p in sorted(tools.items())]


def harness_version(session_id):
    """OpenCode version that ran the session (stored in its DB, not in the export)."""
    if not DB.exists():
        return None
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    ver = c.execute("select version from session_v2 where id=?", (session_id,)).fetchone()
    return ver[0] if ver else None


def first_passing_reference(pdir):
    """First APPS reference solution that passes all official tests under our grader, or None."""
    refs = json.loads((pdir / "tests" / "solutions.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "ref.py"
        for code in refs:
            f.write_text(code, encoding="utf-8")
            if evaluate(pdir, solution=f)["status"] == "resolved":
                return code
    return None


def build(ws):
    ws = Path(ws)
    m = re.search(r"test_\d+", str(ws.resolve()))
    if not m:
        sys.exit(f"{ws}: no test_<id> in path")
    pdir = ROOT / "problems" / m.group(0)
    sessions = sorted(ws.glob("session-*.json"))
    if len(sessions) != 1:
        sys.exit(f"{ws}: expected exactly 1 session-*.json, found {len(sessions)}")
    raw = json.loads(sessions[0].read_text(encoding="utf-8"))
    info = raw["info"]
    pmeta = json.loads((pdir / "tests" / "metadata.json").read_text(encoding="utf-8"))

    notes = {"tool_errors": [], "assistant_errors": [], "harness_notices": [], "compactions": [],
             "truncated_tool_outputs": [], "warnings": []}
    messages = convert_messages(raw["messages"], notes)
    for w in notes["warnings"]:  # not stored in the record; surfaced so nothing is dropped silently
        print(f"warning: {ws}: {w}", file=sys.stderr)

    sol_path = ws / "solution.py"
    solution = sol_path.read_text(encoding="utf-8") if sol_path.is_file() else None
    ev = evaluate(pdir, solution=sol_path)
    counts = {}
    for t in ev["tests"]:
        counts[t["status"]] = counts.get(t["status"], 0) + 1

    # Keep raw session and solution next to the dataset, untouched.
    (ROOT / "raw_sessions").mkdir(exist_ok=True)
    shutil.copy2(sessions[0], ROOT / "raw_sessions" / f"{info['id']}.json")
    if solution is not None:
        (ROOT / "solutions").mkdir(exist_ok=True)
        shutil.copy2(sol_path, ROOT / "solutions" / f"{pdir.name}_{info['id']}.py")

    assistants = [x for x in raw["messages"] if x.get("type") == "assistant"]
    t = info.get("time", {})
    record = {
        "problem_id": pmeta["problem_id"],
        "programming_language": "python",
        "trajectory_id": info["id"],
        "question": (pdir / "question" / "question.txt").read_text(encoding="utf-8"),
        "messages": messages,
        "tools": tools_from_calls(messages),
        "metadata": {
            "benchmark": {"split": pmeta["split"], "difficulty": pmeta["difficulty"], "url": pmeta["url"]},
            "teacher_model": {"name": info["model"]["id"], "provider": info["model"]["providerID"],
                              "variant": info["model"].get("variant")},
            "harness": {"name": "opencode", "version": harness_version(info["id"]),
                        "agent": sorted({x.get("agent") for x in assistants if x.get("agent")}),
                        "session_outcome": info.get("outcome"), "export_file": sessions[0].name},
            "timing": {"created_ms": t.get("created"), "idle_ms": t.get("idle"),
                       "duration_s": round((t["idle"] - t["created"]) / 1000, 3)
                       if t.get("idle") and t.get("created") else None},
            "tokens": {**info.get("tokens", {}), "num_model_calls": len(assistants)},
            "test_stats": {"status": ev["status"], "num_tests": ev["num_tests"], "num_passed": ev["num_passed"],
                           "by_status": counts, "timeout_s": ev["timeout_s"], "memory_mb": ev["memory_mb"]},
        },
        "resolved": int(ev["status"] == "resolved"),
        "solution": first_passing_reference(pdir),  # APPS reference; agent's solution.py is in solutions/
    }
    return record, {**ev, "problem_id": pmeta["problem_id"], "trajectory_id": info["id"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workspaces", nargs="+")
    ap.add_argument("--out", default=str(ROOT / "dataset.json"))
    ap.add_argument("--eval-out", default=str(ROOT / "evaluation_results.json"))
    a = ap.parse_args()
    pairs = sorted((build(w) for w in a.workspaces), key=lambda p: p[0]["problem_id"])
    Path(a.out).write_text(json.dumps([r for r, _ in pairs], ensure_ascii=False, indent=2), encoding="utf-8")
    Path(a.eval_out).write_text(json.dumps([e for _, e in pairs], indent=2), encoding="utf-8")
    for rec, _ in pairs:
        print(f"{rec['problem_id']} {rec['trajectory_id']} resolved={rec['resolved']} messages={len(rec['messages'])}")
    if len(pairs) != 10:
        print(f"warning: {len(pairs)} records (spec expects 10)", file=sys.stderr)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
