"""Convert exported OpenCode sessions into Open-SWE-Traces-style records (dataset.json, a JSON array).

Usage:
  python3 scripts/build_dataset.py pilot-10/problems/test_*/question --problems pilot-10/problems --out-dir pilot-10/qwen3-8b
  python3 scripts/build_dataset.py pilot-10/runs/gpt-oss-120b/test_* --problems pilot-10/problems --out-dir pilot-10/runs/gpt-oss-120b

Each workspace dir must contain exactly one exported session (`opencode session export <id> > session-*.json`)
and, if the agent wrote one, solution.py. The problem is taken from the `test_<id>` component of the path and
graded against <--problems>/test_<id>/tests with scripts/evaluate.py.

Message schema (Open-SWE-Traces superset): every message has
  role, content, reasoning_content, tool_calls, tool_call_id, name
Open-SWE-Traces has no tool_call_id/name on tool messages; they are added so tool responses link to their call.
"""
import argparse, csv, json, os, re, shutil, sqlite3, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import as_program, evaluate  # noqa: E402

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


def tools_from_calls(messages, notes):
    """Tools the agent called in this session: names and argument types seen in its calls.
    The export has no tool descriptions or full schemas, so only observed fields are recorded.
    Calls the harness rejected as unknown tools (e.g. a hallucinated `exec`) are left out: never offered."""
    unknown = {e["tool_call_id"] for e in notes["tool_errors"] if "No tool named" in e["error"]}
    # Harness rejected the arguments: the tool exists, but these argument names are not its parameters.
    bad_args = {e["tool_call_id"] for e in notes["tool_errors"] if "Invalid arguments for tool" in e["error"]}
    tools = {}
    for m in messages:
        for tc in m["tool_calls"] or []:
            if tc["id"] in unknown:
                continue
            f = tc["function"]
            props = tools.setdefault(f["name"], {})
            if tc["id"] in bad_args:
                continue
            for k, v in json.loads(f["arguments"]).items():
                props.setdefault(k, {"type": JSON_TYPES.get(type(v), "null")})
    return [{"type": "function", "function": {"name": n, "parameters": {"type": "object", "properties": p}}}
            for n, p in sorted(tools.items())]


def plugin_snapshots(session_id, ws=None):
    """Snapshots saved by scripts/opencode-plugin/capture-tool-schemas: one per model call, in call order.
    apps-train: the runner copies them from each session's private DB to <workspace>/tool-snapshots.json."""
    if ws is not None and (Path(ws) / "tool-snapshots.json").exists():
        return json.loads((Path(ws) / "tool-snapshots.json").read_text(encoding="utf-8"))
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    rows = c.execute("select key, value from kv where key like ?", (f"plugin:%:tool-snapshots/{session_id}/%",)).fetchall()
    snaps = [json.loads(v) for _, v in rows]
    return sorted(snaps, key=lambda x: x["request_index"])


# ponytail: a scan of the command text only (the sandbox leaves the network open); block it in sandbox.sh if a
# run shows sessions that fetch solutions.
NETWORK = re.compile(r"\b(curl|wget|pip3?|git|ssh|scp|nc|urllib|requests|socket|http\.client)\b|https?://")


def outside_paths(command):
    """Paths in a shell command that start at /, ~ or .. (system programs and /dev left out).
    ponytail: a scan of the command text only; a path that a script builds at run time is not seen. Runs with
    settings.SANDBOX do not depend on it: there the other paths do not exist."""
    out = []
    for tok in re.split(r"""[\s'"=<>|;&()`]+""", command):
        if (re.match(r"(/[\w.]|~(/|$)|\.\.(/|$))", tok) and not tok.startswith(("/dev/", "/usr/", "/bin/"))
                and tok not in out):
            out.append(tok)
    return out


def isolation_events(raw, ws):
    """Tool calls that were denied as external, or aimed at a path outside the workspace folder. Tool runs: also
    shell commands that name such a path."""
    ws = ws.resolve()
    roots = [ws]  # the folder now, and the one the session ran in (seq and tool runs are moved after the run)
    if (ws / "harness.json").exists():
        ran_in = json.loads((ws / "harness.json").read_text()).get("workspace_root")
        if ran_in:
            roots.append(Path(ran_in))

    def inside(v, base):
        target = Path(os.path.normpath(v if os.path.isabs(v) else base / v))
        return any(target == r or r in target.parents for r in roots)

    events = []
    for m in raw["messages"]:
        if m.get("type") != "assistant":
            continue
        for p in m.get("content", []):
            if p.get("type") != "tool":
                continue
            st = p.get("state", {})
            err = json.dumps(st.get("error")) if st.get("error") else ""
            args = st.get("input") or {}
            for key in ("path", "filePath", "workdir"):
                v = args.get(key)
                if isinstance(v, str) and v and not inside(v, ws):
                    events.append({"tool_call_id": p["id"], "name": p["name"], "reason": "path outside workspace",
                                   "path": v, "status": st.get("status")})
            if p["name"] == "shell" and isinstance(args.get("command"), str):
                if NETWORK.search(args["command"]):
                    events.append({"tool_call_id": p["id"], "name": p["name"], "status": st.get("status"),
                                   "reason": "shell command names a network tool or URL",
                                   "match": NETWORK.search(args["command"]).group(0)})
                for v in outside_paths(args["command"]):
                    if not inside(os.path.expanduser(v), ws):
                        events.append({"tool_call_id": p["id"], "name": p["name"], "status": st.get("status"),
                                       "reason": "shell command names a path outside workspace", "path": v})
            if "external_directory" in err:
                events.append({"tool_call_id": p["id"], "name": p["name"], "reason": "denied: external_directory",
                               "status": st.get("status")})
    return events


def harness_version(session_id, ws=None):
    """OpenCode version that ran the session (stored in its DB, not in the export).
    apps-train: read from <workspace>/harness.json, written by the runner."""
    if ws is not None and (Path(ws) / "harness.json").exists():
        return json.loads((Path(ws) / "harness.json").read_text())["opencode"]
    if not DB.exists():
        return None
    c = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    ver = c.execute("select version from session_v2 where id=?", (session_id,)).fetchone()
    return ver[0] if ver else None


def first_passing_reference(pdir):
    """First APPS reference solution that passes all official tests under our grader, or None."""
    refs = json.loads((pdir / "tests" / "solutions.json").read_text(encoding="utf-8"))
    fn = json.loads((pdir / "tests" / "metadata.json").read_text(encoding="utf-8")).get("fn_name")  # apps-train
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "ref.py"
        for code in refs:
            f.write_text(as_program(code, fn) if fn else code, encoding="utf-8")  # apps-train: graded as a program
            if evaluate(pdir, solution=f)["status"] == "resolved":
                return code
    return None


def build(ws, problems, outdir, use_plugin=False):
    ws = Path(ws)
    m = re.search(r"(?:test|train)_\d+", str(ws.resolve()))  # apps-train: train_<id> too
    if not m:
        sys.exit(f"{ws}: no test_<id> in path")
    pdir = problems / m.group(0)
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
    (outdir / "raw_sessions").mkdir(parents=True, exist_ok=True)
    shutil.copy2(sessions[0], outdir / "raw_sessions" / f"{info['id']}.json")
    if solution is not None:
        (outdir / "solutions").mkdir(parents=True, exist_ok=True)
        shutil.copy2(sol_path, outdir / "solutions" / f"{pdir.name}_{info['id']}.py")

    assistants = [x for x in raw["messages"] if x.get("type") == "assistant"]
    t = info.get("time", {})
    tools = tools_from_calls(messages, notes)
    extra = {}
    if use_plugin:
        snaps = plugin_snapshots(info["id"], ws)
        if not snaps:
            raise SystemExit(f"{ws}: no plugin snapshot for session {info['id']}")
        tools = snaps[0]["tools"]
        changed = [s["request_index"] for s in snaps[1:] if s["tools"] != tools]
        if changed:
            print(f"warning: {ws}: tool list changed at model calls {changed}", file=sys.stderr)
        system = "\n".join(p["text"] for p in snaps[0]["system"] if p.get("type") == "text")
        messages = [msg("system", system)] + messages
        events = isolation_events(raw, ws)
        extra = {"capture": {"snapshots": len(snaps), "tool_list_changed_at": changed,
                             "system_prompt_changed": any(s["system"] != snaps[0]["system"] for s in snaps[1:])},
                 "isolation": {"flagged": bool(events), "events": events}}
    record = {
        "problem_id": pmeta["problem_id"],
        "programming_language": "python",
        "trajectory_id": info["id"],
        "question": (pdir / "question" / "question.txt").read_text(encoding="utf-8"),
        "messages": messages,
        "tools": tools,
        "metadata": {
            "benchmark": {"split": pmeta["split"], "difficulty": pmeta["difficulty"], "url": pmeta["url"]},
            "teacher_model": {"name": info["model"]["id"], "provider": info["model"]["providerID"],
                              "variant": info["model"].get("variant")},
            "harness": {"name": "opencode", "version": harness_version(info["id"], ws),
                        "agent": sorted({x.get("agent") for x in assistants if x.get("agent")}),
                        "session_outcome": info.get("outcome"), "export_file": sessions[0].name},
            "timing": {"created_ms": t.get("created"), "idle_ms": t.get("idle"),
                       "duration_s": round((t["idle"] - t["created"]) / 1000, 3)
                       if t.get("idle") and t.get("created") else None},
            "tokens": {**info.get("tokens", {}), "num_model_calls": len(assistants)},
            "test_stats": {"status": ev["status"], "num_tests": ev["num_tests"], "num_passed": ev["num_passed"],
                           "by_status": counts, "timeout_s": ev["timeout_s"], "memory_mb": ev["memory_mb"]},
            **extra,
        },
        "resolved": int(ev["status"] == "resolved"),  # generated_ans against the official tests
        # Field names since 2026-12-09 (user); datasets built before have the reference under "solution" and the
        # model's file only in solutions/.
        "generated_ans": solution,  # the session's final solution.py; None if it wrote none
        "reference_ans": first_passing_reference(pdir),  # first APPS reference that passes our grader, or None
    }
    return record, {**ev, "problem_id": pmeta["problem_id"], "trajectory_id": info["id"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("workspaces", nargs="+")
    ap.add_argument("--problems", required=True, help="folder holding test_XXXX/{question,tests} (hidden tests)")
    ap.add_argument("--out-dir", required=True,
                    help="where dataset.json, evaluation_results.json, raw_sessions/ and solutions/ go")
    ap.add_argument("--plugin-snapshots", action="store_true",
                    help="tools + system message from the capture plugin, isolation flags, dataset.csv (full run)")
    ap.add_argument("--jobs", type=int, default=1, help="build/grade this many workspaces in parallel")
    a = ap.parse_args()
    out = Path(a.out_dir)
    args = [(w, Path(a.problems), out, a.plugin_snapshots) for w in a.workspaces]
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            pairs = list(ex.map(build, *zip(*args)))
    else:
        pairs = [build(*x) for x in args]
    pairs.sort(key=lambda p: p[0]["problem_id"])
    (out / "dataset.json").write_text(json.dumps([r for r, _ in pairs], ensure_ascii=False, indent=2), encoding="utf-8")
    if a.plugin_snapshots:
        with open(out / "dataset.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            cols = list(pairs[0][0]) if pairs else []
            w.writerow(cols)
            for r, _ in pairs:  # nested fields as JSON text
                w.writerow([v if isinstance(v, (str, int)) or v is None else json.dumps(v, ensure_ascii=False)
                            for v in (r[c] for c in cols)])
    (out / "evaluation_results.json").write_text(json.dumps([e for _, e in pairs], indent=2), encoding="utf-8")
    for rec, _ in pairs:
        print(f"{rec['problem_id']} {rec['trajectory_id']} resolved={rec['resolved']} messages={len(rec['messages'])}")
    print(f"resolved {sum(r['resolved'] for r, _ in pairs)}/{len(pairs)}")
    print(f"wrote {out / 'dataset.json'}")


if __name__ == "__main__":
    main()
