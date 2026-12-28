"""Ollama servers (one per GPU pair) and one opencode session."""
import functools, hashlib, json, os, re, shutil, signal, socket, sqlite3, subprocess, tempfile, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

from settings import (OC_MODEL, EVALUATING, FORCE_CUDA, GROUPS, MODEL, MODELS, OC_CACHE, OC_TMPDIR, OPENCODE, PLUGIN, PORT, SANDBOX, SYSTEM, TOOL_NAMES,
                      global_config, make_prompt)


def now():
    return datetime.now(timezone.utc).isoformat()


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


@functools.cache
def opencode_version():
    return sh(str(OPENCODE), "--version")


def numa_cpus(node):
    return Path(f"/sys/devices/system/node/node{node}/cpulist").read_text().strip()


# ---------------------------------------------------------------- servers

class Server:
    """One Ollama server on GPU group i, CPUs pinned to that group's NUMA node (if any). Output goes to `log`."""

    def __init__(self, slots, i, log):
        self.engine, self.slots, self.i, self.port = "ollama", slots, i, PORT + i
        self.gpus, node = GROUPS[i]
        self.name = f"ollama-{i}"
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", self.port)) == 0:
                raise SystemExit(f"port {self.port} already in use")
        self.log = open(log, "a")
        self.log.write(f"===== {now()} start ollama slots={slots} gpus={self.gpus}\n")
        self.log.flush()
        env = {k: v for k, v in os.environ.items() if not k.startswith("OLLAMA_")}
        env.update(OLLAMA_HOST=f"127.0.0.1:{self.port}", OLLAMA_MODELS=str(MODELS), OLLAMA_NOPRUNE="1",
                   OLLAMA_NUM_PARALLEL=str(slots), OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_KEEP_ALIVE="-1",
                   OLLAMA_SCHED_SPREAD="1",  # layers over every GPU the server sees
                   OLLAMA_FLASH_ATTENTION="1", OLLAMA_KV_CACHE_TYPE="f16")  # Ollama 0.40.4's defaults, pinned
        if FORCE_CUDA:
            # Without OLLAMA_VULKAN=0, Ollama 0.40.4 shows the GPUs that CUDA_VISIBLE_DEVICES hides as Vulkan
            # devices and runs gpt-oss on Vulkan over all 4 GPUs. With every GPU visible it picks CUDA by itself.
            env.update(OLLAMA_VULKAN="0", CUDA_VISIBLE_DEVICES=self.gpus)
        pin = ["taskset", "-c", numa_cpus(node)] if node is not None else []
        cmd, ready, timeout = [*pin, "ollama", "serve"], "/api/version", 60
        self.proc = subprocess.Popen(cmd, env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(timeout * 2):
            if self.proc.poll() is not None:
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}{ready}", timeout=2)
                break
            except OSError:
                time.sleep(0.5)
        else:
            self.stop()
            raise SystemExit(f"{self.name} did not come up in {timeout}s, see {log}")
        if self.proc.poll() is not None:
            self.stop()
            raise SystemExit(f"{self.name} exited at start-up, see {log}")

    def alive(self):
        return self.proc.poll() is None

    def load(self):
        """Load the model now and return (size, size on GPU) in bytes."""
        urllib.request.urlopen(urllib.request.Request(
            f"http://127.0.0.1:{self.port}/api/generate", json.dumps({"model": MODEL}).encode(),
            {"Content-Type": "application/json"}))
        m = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/api/ps"))["models"][0]
        return m["size"], m["size_vram"]

    def stop(self):
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
            self.proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait()
        except ProcessLookupError:
            pass
        self.log.write(f"===== {now()} stopped (exit {self.proc.returncode})\n")
        self.log.close()


def start_servers(slots, log_dir):
    """One server per GPU group; if one fails, stop the ones already started."""
    servers = []
    try:
        for i in range(len(GROUPS)):
            servers.append(Server(slots, i, log_dir / f"server-{i}.log"))
    except BaseException:
        for s in servers:
            s.stop()
        raise
    return servers


# ---------------------------------------------------------------- one opencode session

def trajectory_sha(session):
    """gpu003 parallel_test/bench.py: reasoning, text and tool calls, without ids or timestamps."""
    parts = []
    for m in session["messages"]:
        for c in m.get("content", []):
            if c["type"] in ("reasoning", "text"):
                parts.append([c["type"], c.get("text", "")])
            elif c["type"] == "tool":
                parts.append(["tool", c.get("name"), c.get("state", {}).get("input")])
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def plugin_records(db, sid):
    """The capture plugin's snapshots for session `sid` (one per model call, in order) and the opencode version
    that ran it, from that session's private opencode DB."""
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        rows = c.execute("select value from kv where key like ?", (f"plugin:%:tool-snapshots/{sid}/%",)).fetchall()
        ver = c.execute("select version from session_v2 where id=?", (sid,)).fetchone()
    finally:
        c.close()
    return sorted((json.loads(v) for (v,) in rows), key=lambda s: s["request_index"]), (ver[0] if ver else None)


def extract_code(reply):
    """The last fenced Python block of a reply; without one the last fenced block of any kind; without any
    fence the whole reply."""
    for tag in (r"(?:python3?|py)", r"[^\n`]*"):
        blocks = re.findall(r"```" + tag + r"[ \t]*\n(.*?)```", reply, re.S | re.I)
        if blocks:
            return blocks[-1]
    return reply


def chat_solution(ws, calls):
    """Evaluation runs (user, 2026-12-04): a session that ended without solution.py is graded on the code of the
    model's last non-empty chat reply, because the QA and R students were never trained to call tools.
    Returns where solution.py came from: "tool", "chat" or None."""
    if (ws / "solution.py").exists():
        return "tool"
    replies = ["".join(c.get("text", "") for c in m.get("content", []) if c["type"] == "text") for m in calls]
    replies = [r for r in replies if r.strip()]
    if not EVALUATING or not replies:
        return None
    (ws / "solution.py").write_text(extract_code(replies[-1]))
    return "chat"


def run_session(ws, server, stop, steps=None):
    """Run opencode in workspace `ws` (holding question.txt) against `server`. On success, write
    session-<sid>.json, tool-snapshots.json (capture plugin records) and harness.json into ws; return a summary.
    If `stop` is set while it runs, opencode is killed, nothing is written and None is returned.
    `steps` (a list) collects (completed time ms, output tokens) of every finished model call, killed or not."""
    prompt = make_prompt((ws / "question.txt").read_text())
    home = tempfile.mkdtemp(prefix=f"oc-{ws.name}-")  # opencode config/data/state, deleted after export
    os.makedirs(f"{home}/config/opencode")
    with open(f"{home}/config/opencode/opencode.json", "w") as f:
        json.dump(global_config(f"http://127.0.0.1:{server.port}/v1"), f)
    env = {**os.environ, "PWD": str(ws), "XDG_CONFIG_HOME": f"{home}/config", "XDG_DATA_HOME": f"{home}/data",
           "XDG_STATE_HOME": f"{home}/state", "XDG_CACHE_HOME": str(OC_CACHE), "TMPDIR": OC_TMPDIR}
    if SYSTEM:  # evaluation: the capture plugin replaces OpenCode's system prompt with the training one
        env["APPS_SYSTEM_PROMPT"] = SYSTEM
    if TOOL_NAMES:  # tool runs: the capture plugin drops every other tool from the request
        env["APPS_TOOLS"] = ",".join(TOOL_NAMES)
    cmd = [str(OPENCODE), "run", "--standalone", "--format", "json", "--title", ws.name,
           "--model", OC_MODEL, prompt]
    if SANDBOX:  # the session sees its workspace, opencode's own files and the system directories, nothing else
        env["SANDBOX_RW"] = ":".join([str(ws), home, str(OC_CACHE)])
        env["SANDBOX_RO"] = ":".join([str(OPENCODE), str(PLUGIN), str(ws.parent / "opencode.json")])
        cmd = [str(SANDBOX), *cmd]
    start, t0, killed = now(), time.monotonic(), False
    try:
        # gpu003 full run: one attempt, no retries, no time limit.
        p = subprocess.Popen(cmd, cwd=ws, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, start_new_session=True)
        while True:
            try:
                out, err = p.communicate(timeout=5)
                break
            except subprocess.TimeoutExpired:
                if stop.is_set():
                    os.killpg(p.pid, signal.SIGKILL)
                    out, err = p.communicate()
                    killed = True
                    break
        wall = round(time.monotonic() - t0, 2)
        try:  # tool runs: a command the model left in the background must not outlive its session
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        sid = next((json.loads(l)["sessionID"] for l in out.splitlines() if '"sessionID"' in l), None)
        session, snaps, version = None, [], None
        if sid:
            exp = subprocess.run([str(OPENCODE), "session", "export", "--standalone", sid], cwd=ws, env=env,
                                 capture_output=True, text=True, stdin=subprocess.DEVNULL)
            try:
                session = json.loads(exp.stdout)
            except ValueError:
                pass
            db = Path(home) / "data" / "opencode" / "opencode.db"
            if db.exists():
                snaps, version = plugin_records(db, sid)
    finally:
        shutil.rmtree(home, ignore_errors=True)
    calls = [m for m in session["messages"] if m.get("type") == "assistant"] if session else []
    if steps is not None:
        steps.extend((m["time"]["completed"], m["tokens"]["output"]) for m in calls
                     if m.get("time", {}).get("completed") and m.get("tokens"))
    if killed or not server.alive():
        return None  # unfinished (stopped, or the server died under it): rerun on resume
    solution_from = chat_solution(ws, calls)
    system = "\n".join(x["text"] for x in (snaps[0]["system"] if snaps else []) if x.get("type") == "text")
    root = re.search(r"Workspace root folder: (.*)", system)
    summary = {
        "problem": ws.name, "engine": server.engine, "slots": server.slots, "server": server.i,
        "server_gpus": server.gpus, "start": start, "end": now(), "wall_s": wall, "returncode": p.returncode,
        "session_id": sid, "wrote_file": (ws / "solution.py").exists(), "solution_from": solution_from,
        "model_calls": len(calls), "snapshots": len(snaps),
        "tools": sorted({t["function"]["name"] for s in snaps for t in s["tools"]}),  # every tool sent in the session
        "output_tokens": session["info"]["tokens"]["output"] if session else None,
        # OpenCode adds every CLAUDE.md / AGENTS.md it finds above the workspace to the system prompt (it did so
        # with ~/apps-train/CLAUDE.md in the unsandboxed tool pilots of 2026-12-09/10); run_queue halts on it
        "instruction_files": re.findall(r"Instructions from: (.*)", system),
        "cap_hits": sum(m.get("finish") == "length" for m in calls),  # model calls cut at the output limit
        "trajectory_sha": trajectory_sha(session) if session else None,
        "workspace_root": root.group(1).strip() if root else None}
    if session is None:
        summary["stderr_tail"] = err[-2000:]
        return summary  # no session file: the problem counts as unfinished and is rerun on resume
    (ws / "tool-snapshots.json").write_text(json.dumps(snaps))
    (ws / "harness.json").write_text(json.dumps({**summary, "opencode": version, "opencode_binary": opencode_version(),
                                                 "model": OC_MODEL}, indent=1))
    (ws / f"session-{sid}.json").write_text(json.dumps(session))  # last: its presence marks the problem done
    return summary

