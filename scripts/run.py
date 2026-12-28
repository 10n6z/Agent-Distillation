"""APPS train run on gpu004: opencode + gpt-oss-120b, two Ollama servers (GPUs 0,1 and 2,3), continuous queue.
Layout as gpu003 ~/Agent-Distillation. APPS_RUN=full (plan 1, default), seq (plan 2), or a tool run (six tools: tools50, tools-smoke, tools50-test,
tools50-box, box-smoke, tools-full), see settings.py; <run dir> is settings.FULL.

    python3 scripts/run.py setup     # once: private Ollama store, full/problems from raw_dataset/APPS/train
    python3 scripts/run.py slots     # optional slot test: 2,4,6,8 slots per server -> <run dir>/slots.json
    python3 scripts/run.py run       # the train run (slots from settings, or --slots); resumable
    python3 scripts/run.py collect   # seq, tool runs: move the workspaces from plan1/workspaces into <run dir>/workspaces
    python3 scripts/run.py grade     # build_dataset.py -> <run dir>/{dataset.json,dataset.csv,evaluation_results.json,...}
    python3 scripts/run.py config    # <run dir>/experiment_config.json (gpu003's format); also written by `run`
    python3 scripts/run.py report    # <run dir>/REPORT.md

A problem is done when its workspace holds session-<id>.json; anything else is wiped and rerun. `run` exits 1
if it was halted (server died, disk below MIN_FREE_GB, workspace root wrong), so chain.sh can retry it.

Evaluation runs (APPS_RUN=qa, r, t, teacher, baseline; see settings.EVAL_RUNS) use run, grade and config only; their
problems come from sample_test.py, their Qwen3 models from eval_models.sh, the whole sequence is eval_chain.sh.
"""
import argparse, hashlib, json, queue, random, shutil, subprocess, sys, threading, time
from pathlib import Path

from harness import now, opencode_version, run_session, sh, start_servers
from settings import (EFFORT, OC_MODEL, EVALUATING, FORCE_CUDA, FULL, GROUPS, RAN_IN, RUN, ONLY, SAMPLE, SANDBOX, SLOTS, SPLIT, STEPS, STUCK_S, SYSTEM, THINK, TOOL_NAMES, WORKSPACES, OPENCODE, HERE, HOME, LOOP_FLAG_TOKENS, MIN_FREE_GB, MODEL, MODELFILE, MODELS,
                      PARAMS, PLUGIN, PROBLEMS, RAW, ROOT, SHARED_MODELS, TEMPLATE, SLOT_CANDIDATES, SLOT_TEST_S, SLOT_TIE, SLOT_WARMUP_S,
                      WORKSPACE_CONFIG)


def plan_dir():
    if not OPENCODE.exists():
        raise SystemExit(f"{OPENCODE} missing; copy it from gpu003: "
                         "ssh gpu003 'cat ~/.opencode/bin/opencode' > {OPENCODE} && chmod +x {OPENCODE}")
    FULL.mkdir(parents=True, exist_ok=True)
    return FULL


def train_problems():
    """Run order: stdin problems first, then call-based (fn_name) ones; by problem id within each group.
    Runs with a sample (settings.SAMPLE) take a seeded draw from all of them."""
    def call_based(d):
        return bool(json.loads((d / "tests" / "metadata.json").read_text())["fn_name"])
    probs = sorted(PROBLEMS.glob(f"{SPLIT}_*"))
    if SAMPLE:
        probs = random.Random(SAMPLE[1]).sample(probs, SAMPLE[0])
    if ONLY:
        probs = [p for p in probs if p.name in ONLY]
    return sorted(probs, key=lambda d: (call_based(d), d.name))


def env_info():
    return {"opencode": opencode_version(), "ollama": sh("ollama", "--version"),
            "nvidia_smi": sh("nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader")}


# ---------------------------------------------------------------- setup

def setup():
    """gpt-oss:120b + PARAMS in a private store (blobs symlinked: the shared ones belong to user ollama, so
    `ollama create` fails), and the train problems."""
    if EVALUATING:
        raise SystemExit("evaluation runs: problems come from sample_test.py, Qwen3 models from eval_models.sh")
    lib = "manifests/registry.ollama.ai/library"
    base = json.loads((SHARED_MODELS / lib / "gpt-oss/120b").read_text())
    (MODELS / "blobs").mkdir(parents=True, exist_ok=True)
    for d in [base["config"]["digest"]] + [l["digest"] for l in base["layers"]]:
        link = MODELS / "blobs" / d.replace(":", "-")
        if not link.is_symlink():
            link.symlink_to(SHARED_MODELS / "blobs" / d.replace(":", "-"))
    blob = json.dumps(PARAMS, separators=(",", ":"), sort_keys=True).encode()  # as Ollama writes it
    digest = "sha256:" + hashlib.sha256(blob).hexdigest()
    (MODELS / "blobs" / digest.replace(":", "-")).write_bytes(blob)
    layers = [l for l in base["layers"] if l["mediaType"] != "application/vnd.ollama.image.params"]
    layers.append({"mediaType": "application/vnd.ollama.image.params", "digest": digest, "size": len(blob)})
    (MODELS / lib / MODEL).mkdir(parents=True, exist_ok=True)
    (MODELS / lib / MODEL / "latest").write_text(json.dumps({**base, "layers": layers}))
    print(f"{MODEL} in {MODELS}: {blob.decode()}")
    if not PROBLEMS.exists():
        subprocess.run([sys.executable, HERE / "prepare_problems.py", RAW, "--all", "--out", PROBLEMS], check=True)
    print(f"{len(train_problems())} train problems in {PROBLEMS}")


# ---------------------------------------------------------------- queue

def run_queue(servers, problems, ws_root, workers, seconds=None, steps=None, progress=None):
    """Run every problem dir (with question/question.txt) in ws_root/<name>, skipping finished ones.
    workers: {server index: worker threads}; each worker runs one session at a time on its server.
    Stops after `seconds`, or halts if a server dies, /home runs low, opencode used a wrong workspace root, a CLAUDE.md or
    AGENTS.md got into the system prompt, or
    (tool runs) the tools sent to the model are not exactly settings.TOOL_NAMES.
    Returns (summaries, halt reason or None)."""
    ws_root.mkdir(parents=True, exist_ok=True)
    if subprocess.run(["git", "-C", str(ws_root), "rev-parse"], capture_output=True).returncode == 0:
        raise SystemExit(f"{ws_root} is inside a git repo; OpenCode would widen the workspace root")
    (ws_root / "opencode.json").write_text(json.dumps(WORKSPACE_CONFIG))
    todo = queue.Queue()
    for p in problems:
        if not any((ws_root / p.name).glob("session-*.json")):
            todo.put(p)
    total, stop, lock, summaries, reason = todo.qsize(), threading.Event(), threading.Lock(), [], []

    def halt(why):
        with lock:
            reason.append(why)
        stop.set()

    def note(line):
        print(line, flush=True)
        if progress:
            with open(progress, "a") as f:
                f.write(line + "\n")

    def worker(srv):
        while not stop.is_set():
            if shutil.disk_usage(ws_root).free < MIN_FREE_GB * 1e9:
                return halt(f"less than {MIN_FREE_GB} GB free on the disk of {ws_root}")
            try:
                pdir = todo.get_nowait()
            except queue.Empty:
                return
            ws = ws_root / pdir.name
            shutil.rmtree(ws, ignore_errors=True)
            ws.mkdir()
            shutil.copy(pdir / "question" / "question.txt", ws / "question.txt")
            stuck = threading.Timer(STUCK_S, note, [f"{now()} STUCK? {ws.name} has run for over {STUCK_S} s "
                                                    f"on server {srv.i}; nothing is killed"])
            stuck.start()
            try:
                s = run_session(ws, srv, stop, steps)
            finally:
                stuck.cancel()
            if not srv.alive():
                return halt(f"server {srv.i} (GPUs {srv.gpus}) died, see its server log")
            if s is None:
                return
            if s["workspace_root"] and s["workspace_root"] != str(ws):
                for f in ws.glob("session-*.json"):
                    f.unlink()
                return halt(f"{ws.name}: workspace root is {s['workspace_root']!r}, expected {str(ws)!r}")
            if s.get("instruction_files"):
                for f in ws.glob("session-*.json"):
                    f.unlink()
                return halt(f"{ws.name}: the system prompt holds {s['instruction_files']}; remove these files")
            if TOOL_NAMES and s.get("tools") != sorted(TOOL_NAMES):
                for f in ws.glob("session-*.json"):
                    f.unlink()
                return halt(f"{ws.name}: tools sent were {s.get('tools')}, expected {sorted(TOOL_NAMES)}")
            with lock:
                summaries.append(s)
                line = (f"{now()} {len(summaries)}/{total} {ws.name} server={srv.i} {s['wall_s']}s "
                        f"rc={s['returncode']} session={s['session_id']} solution={s['wrote_file']} "
                        f"out_tokens={s['output_tokens']}"
                        + (" LONG" if (s["output_tokens"] or 0) > LOOP_FLAG_TOKENS else "")
                        + (" CAP" if s.get("cap_hits") else "") + (" CHAT" if s.get("solution_from") == "chat" else "")
                        + ("" if s["workspace_root"] or SYSTEM else " root=?"))  # a replaced system prompt names no root
                note(line)

    def guarded(srv):
        try:
            worker(srv)
        except Exception as e:  # never lose a worker silently
            halt(f"worker on server {srv.i} crashed: {e!r}")
            raise

    threads = [threading.Thread(target=guarded, args=(servers[i],)) for i, n in workers.items() for _ in range(n)]
    timer = threading.Timer(seconds, stop.set) if seconds else None
    for t in threads:
        t.start()
    if timer:
        timer.start()
    try:
        for t in threads:
            t.join()
    except KeyboardInterrupt:
        halt("interrupted")
        for t in threads:
            t.join()
    if timer:
        timer.cancel()
    return summaries, (reason[0] if reason else None)


# ---------------------------------------------------------------- commands

def slots():
    """For each N in SLOT_CANDIDATES: start both servers with N slots; the whole model must be on GPU;
    run train problems (fixed shuffled order) for SLOT_TEST_S and measure output tokens/s of the model calls that finished
    between SLOT_WARMUP_S and SLOT_TEST_S.
    Stops at the first N that does not fit. Picks the best tok/s, or the smallest N within SLOT_TIE of it."""
    plan = plan_dir()
    out = plan / "slots.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    probs = train_problems()
    random.Random(42).shuffle(probs)
    for n in SLOT_CANDIDATES:
        if str(n) in res:
            if not res[str(n)]["fits"]:
                break
            continue
        try:
            servers = start_servers(n, plan)
        except SystemExit as e:
            res[str(n)] = {"fits": False, "error": str(e)}
            break
        ws_root = plan / "slot-test" / f"N{n}"
        try:
            sizes = [s.load() for s in servers]
            row = {"fits": all(v >= sz for sz, v in sizes), "size_gb": [round(sz / 1e9, 1) for sz, _ in sizes]}
            row["gpu_memory"] = sh("nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader")
            if row["fits"]:
                steps, t0 = [], time.time()
                done, why = run_queue(servers, probs, ws_root, {i: n for i in range(len(servers))},
                                      SLOT_TEST_S, steps)
                if why:  # e.g. a server ran out of memory under load
                    row.update(fits=False, error=why)
                else:
                    lo, hi = (t0 + SLOT_WARMUP_S) * 1000, (t0 + SLOT_TEST_S) * 1000  # model calls finished in the window
                    row.update(tok_s=round(sum(n for t, n in steps if lo <= t < hi) / (hi - lo) * 1000, 1),
                               sessions_finished=len(done))
        finally:
            for s in servers:
                s.stop()
            shutil.rmtree(ws_root, ignore_errors=True)
        res[str(n)] = row
        out.write_text(json.dumps(res, indent=1))
        print(f"{n} slots/server: {row}", flush=True)
        if not row["fits"]:
            break
    ok = {int(k): v["tok_s"] for k, v in res.items() if k.isdigit() and v.get("tok_s")}
    if not ok:
        out.write_text(json.dumps(res, indent=1))
        raise SystemExit(f"no slot count worked, see {out}")
    best = max(ok.values())
    res["chosen"] = min(k for k, v in ok.items() if v >= best * (1 - SLOT_TIE))
    out.write_text(json.dumps(res, indent=1))
    print(f"chosen: {res['chosen']} slots per server ({ok})")


def chosen_slots():
    f = plan_dir() / "slots.json"
    if not f.exists() or "chosen" not in json.loads(f.read_text()):
        raise SystemExit("run `run.py slots` first (or pass --slots)")
    return json.loads(f.read_text())["chosen"]


def run(n_slots):
    plan = plan_dir()
    n_slots = n_slots or SLOTS
    with open(plan / "run.jsonl", "a") as f:  # one line per start or resume
        f.write(json.dumps({"start": now(), "engine": "ollama", "run": RUN, "slots_per_server": n_slots, "groups": GROUPS,
                            "workspaces": str(WORKSPACES),
                            "params": PARAMS, **env_info()}) + "\n")
    config(n_slots)
    servers = start_servers(n_slots, plan)
    try:
        _, why = run_queue(servers, train_problems(), WORKSPACES, {i: n_slots for i in range(len(servers))},
                           progress=plan / "progress.log")
    finally:
        for s in servers:
            s.stop()
    left = [p.name for p in train_problems() if not any((WORKSPACES / p.name).glob("session-*.json"))]
    with open(plan / "progress.log", "a") as f:
        f.write(f"{now()} {'HALTED: ' + why if why else 'queue empty'}; {len(left)} problems without a session\n")
    print(f"{'HALTED: ' + why if why else 'done'}; {len(left)} without a session: {left[:20]}")
    if why:
        raise SystemExit(1)


def collect():
    """seq and the tool runs: the sessions ran in plan1/workspaces (plan 1's path); move them into
    <run dir>/workspaces."""
    dest = FULL / "workspaces"
    if WORKSPACES == dest:
        return print("nothing to collect")
    if dest.exists():
        raise SystemExit(f"{dest} exists; remove it first")
    shutil.move(str(WORKSPACES), str(dest))
    for d in (WORKSPACES.parent,):  # plan1/ is only the run location; drop it once empty
        if d.exists() and not any(d.iterdir()):
            d.rmdir()
    print(f"moved {WORKSPACES} -> {dest}")


def grade():
    plan = plan_dir()
    done = sorted(str(w) for w in (plan / "workspaces").glob(f"{SPLIT}_*") if any(w.glob("session-*.json")))
    with open(plan / "build.log", "w") as log:
        subprocess.run([sys.executable, HERE / "build_dataset.py", *done, "--problems", PROBLEMS,
                        "--out-dir", plan, "--plugin-snapshots", "--jobs", "100"],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    print((plan / "build.log").read_text().splitlines()[-2])


def config(n_slots=None):
    """full/experiment_config.json in gpu003's format, plus the servers block of this run."""
    if n_slots is None:
        n_slots = json.loads((FULL / "run.jsonl").read_text().splitlines()[-1])["slots_per_server"]
    sel = json.loads((PROBLEMS / "selection.json").read_text())
    cfg = {
        "problems": {"source": sel["dataset"] if EVALUATING else "raw_dataset/APPS/train", "dir": str(PROBLEMS),
                     "count": len(sel["problems"]), "skipped": sel["skipped"],
                     **({"sample": {"count": SAMPLE[0], "seed": SAMPLE[1],
                                    "problems": [p.name for p in train_problems()]}} if SAMPLE else {})},
        "model": {"opencode_model": OC_MODEL,
                  "ollama_model": f"{MODEL} (FROM gpt-oss:120b)" if MODEL == "gpt-oss-120b-apps" else MODEL,
                  "modelfile": MODELFILE.read_text(), "reasoning_effort": EFFORT, "context": PARAMS["num_ctx"],
                  "max_output_tokens_sent": 128000 if not EVALUATING else None},
        "harness": {"opencode_version": opencode_version(),
                    "mode": (f"{len(GROUPS)} Ollama servers, {n_slots} slots each, continuous queue" if len(GROUPS) > 1
                             else f"1 Ollama server, {n_slots} slot, one problem at a time"),
                    "workspace_config": json.loads(json.dumps(WORKSPACE_CONFIG)),
                    "plugin": "scripts/opencode-plugin/capture-tool-schemas",
                    "system_prompt": SYSTEM or "OpenCode default; plugin removes ~/.claude/CLAUDE.md and pins the date",
                    "pinned_date": json.loads((PLUGIN / "config.json").read_text())["pinned_date"]},
        "servers": {"ollama": sh("ollama", "--version"), "slots_per_server": n_slots,
                    "gpu_groups": [{"gpus": g, "numa_node": n} for g, n in GROUPS],
                    "env": {**({"OLLAMA_VULKAN": "0", "CUDA_VISIBLE_DEVICES": "per group"} if FORCE_CUDA else {}),
                            "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "f16", "OLLAMA_SCHED_SPREAD": "1"},
                    "backend": "CUDA (forced)" if FORCE_CUDA else "not forced; Ollama 0.40.4 picks CUDA (all GPUs visible)"},
        "prompt_template": TEMPLATE,
        **({"evaluation": {"run": RUN, "thinking": THINK, "store": str(MODELS),
                           "harness": "opencode, system prompt replaced by the trajectory student's training one "
                                      "through the capture plugin",
                           "solution": "solution.py written by a tool call; if the session wrote none, the code of "
                                       "the last non-empty chat reply (last fenced Python block, else the whole "
                                       "reply)"}} if EVALUATING else {}),
        "workspaces": str(RAN_IN),  # where the sessions ran (the path the model saw), as gpu003 records it
        "runs": {"attempts": 1, "time_limit": None, "retries": None, "max_model_calls": STEPS or None},
        **({"tools": list(TOOL_NAMES)} if TOOL_NAMES else {}),
        **({"sandbox": "scripts/sandbox.sh: own mount, PID and user namespaces per session; visible are the "
                       "workspace, opencode's files and the system directories (read-only); network shared"}
           if SANDBOX else {}),
        "grader": {"script": "scripts/evaluate.py", "timeout_s": 4.0, "memory_mb": 2048},
    }
    (FULL / "experiment_config.json").write_text(json.dumps(cfg, indent=2))
    print("wrote", FULL / "experiment_config.json")


def report():
    lines = [f"# APPS train run on gpu004\n\nWritten {now()}.\n"]
    for name, plan in ((FULL.name, FULL),):
        if not (plan / "run.jsonl").exists():
            continue
        starts = [json.loads(l) for l in (plan / "run.jsonl").read_text().splitlines()]
        ws = plan / "workspaces" if (plan / "workspaces").exists() else WORKSPACES
        rows = [json.loads(h.read_text()) for h in ws.glob(f"{SPLIT}_*/harness.json")]
        ev = plan / "evaluation_results.json"
        ev = json.loads(ev.read_text()) if ev.exists() else []
        tokens = sum(r["output_tokens"] or 0 for r in rows)
        span = ((max(time.mktime(time.strptime(r["end"][:19], "%Y-%m-%dT%H:%M:%S")) for r in rows)
                 - min(time.mktime(time.strptime(r["start"][:19], "%Y-%m-%dT%H:%M:%S")) for r in rows))
                if rows else 0)
        slots_res = json.loads((plan / "slots.json").read_text()) if (plan / "slots.json").exists() else {}
        lines += [f"## {name}: {starts[0]['engine']}, {starts[-1]['slots_per_server']} slots per server\n",
                  f"- problems with a session: {len(rows)} of {len(train_problems())}; starts/resumes: {len(starts)}",
                  f"- resolved: {sum(e['status'] == 'resolved' for e in ev)} of {len(ev)} graded",
                  f"- wrote solution.py: {sum(r['wrote_file'] for r in rows)}",
                  f"- output tokens: {tokens:,}; first start to last end: {span / 3600:.1f} h; "
                  f"{tokens / span if span else 0:.0f} output tok/s overall",
                  f"- sessions over {LOOP_FLAG_TOKENS:,} output tokens: "
                  f"{sum((r['output_tokens'] or 0) > LOOP_FLAG_TOKENS for r in rows)}",
                  f"- slot test (tok/s per slots/server): "
                  f"{ {k: v.get('tok_s', 'does not fit') for k, v in slots_res.items() if k.isdigit()} }"]
        lines.append("")
    (FULL / "REPORT.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "slots", "run", "collect", "grade", "config", "report"])
    ap.add_argument("--slots", type=int, help="run: slots per server (default: settings.RUNS)")
    a = ap.parse_args()
    if a.cmd == "run":
        run(a.slots)
    else:
        globals()[a.cmd]()


if __name__ == "__main__":
    main()
