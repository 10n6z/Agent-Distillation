"""Paths, servers, and the settings copied from gpu003:~/Agent-Distillation (full run).

APPS_RUN picks the run (default full):
  full  plan 1: two Ollama servers on GPU pairs 0,1 / 2,3, forced to CUDA, 4 slots each.      -> full/
  seq   plan 2: one Ollama server, backend not forced (Ollama picks CUDA when CUDA sees every GPU),
        model over all 4 GPUs, 1 slot, one session at a time. Runs in plan1/workspaces, the path plan 1 ran in, so the system
        prompt is byte-identical to plan 1's; `run.py collect` then moves it to full-seq/.  -> full-seq/
  tools50      (agreed 2026-12-09) plan 1's servers and prompt, but the model gets six tools (TOOL_NAMES) and a cap
               of 50 model calls per session; 50 train problems drawn with seed 42.              -> tools50/
  tools-smoke  the same on 3 problems (seed 7), to check the tool list and the record fields.    -> tools-smoke/
  tools50-test tools50 with prompt_tools.txt (one more line: run solution.py on the samples).     -> apps-eval/tools50-test/
  tools50-box  tools50-test with every session inside sandbox.sh; box-smoke: its first 3 problems. -> apps-eval/tools50-box/
  tools-full   (agreed 2026-12-10) the sandbox and the six tools with plan 1's prompt, all train problems. -> apps-eval/tools-full/
Evaluation runs (agreed 2026-12-04), APPS test sample, one server, one slot, one after another -> EVAL/<run>/:
  qa, r, t, teacher, baseline (Qwen3-1.7B), coder{1.5b,3b,7b}-{qa,r,t,baseline} (Qwen2.5-Coder)   (see EVAL_RUNS)
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent              # scripts/
ROOT = HERE.parent                                  # ~/apps-train, laid out like gpu003 ~/Agent-Distillation
HOME = Path.home()
RAW = ROOT / "raw_dataset" / "APPS" / "train"       # copied from gpu003 raw_dataset/APPS/train
PROBLEMS = ROOT / "full" / "problems"               # train_XXXX/{question,tests}, shared by both runs
RUNS = {  # groups: (CUDA devices, NUMA node or None for no CPU pinning), one Ollama server per group
    "full": {"dir": "full", "ran_in": "plan1/workspaces", "groups": [("0,1", 0), ("2,3", 1)], "slots": 4,
             "force_cuda": True},
    "seq": {"dir": "full-seq", "ran_in": "plan1/workspaces", "groups": [("0,1,2,3", None)], "slots": 1,
            "force_cuda": False},
}
# sample: (problems drawn from the train problems, seed). tools: the model gets TOOL_NAMES instead of plan 1's list.
for _name, _sample in (("tools50", (50, 42)), ("tools-smoke", (3, 7))):
    RUNS[_name] = {**RUNS["full"], "dir": _name, "sample": _sample, "tools": True, "steps": 50}
RUNS["tools50"]["dir"] = "/gpt-lab/long/apps-eval/tools50"  # moved there by the user after the run
# prompt: the run's prompt file (default prompt_noshell.txt). prompt_tools.txt adds gpu003's line that tells the
# model to run solution.py on the samples (pilot agreed 2026-12-10: tools50 used the shell in 5 of 50 sessions).
RUNS["tools50-test"] = {**RUNS["tools50"], "dir": "/gpt-lab/long/apps-eval/tools50-test", "prompt": "prompt_tools.txt"}
# sandbox (user, 2026-12-10): every session runs through sandbox.sh and sees only its own workspace, so nothing is
# forbidden inside it any more (external_directory: allow). box-smoke: the first 3 problems of the same draw.
RUNS["tools50-box"] = {**RUNS["tools50-test"], "dir": "/gpt-lab/long/apps-eval/tools50-box", "sandbox": True}
# The sandbox with plan 1's prompt, on 20 problems (user, 2026-12-10: pilots of 20). tools50-box was stopped after
# 36 sessions; these are the first 20 of the draw that it had finished (14 stdin, 6 call-based).
RUNS["tools20-box-plain"] = {**RUNS["tools50-box"], "dir": "/gpt-lab/long/apps-eval/tools20-box-plain",
                             "prompt": "prompt_noshell.txt",
                             "only": [f"train_{i:04d}" for i in (53, 205, 218, 245, 261, 713, 768, 840, 913, 1144, 1308,
                                                                 1629, 2102, 2139, 2216, 2317, 2565, 2588, 2590, 3102)]}
RUNS["box-smoke"] = {**RUNS["tools50-box"], "dir": "/gpt-lab/long/apps-eval/box-smoke", "sample": (3, 42)}
# tools-full (user, 2026-12-10): the sandbox and the six tools with plan 1's prompt. A first start with
# prompt_tools.txt was stopped after 49 sessions (kept in apps-eval/tools-testline-partial): 29% of them failed with
# "OpenAI Chat stream ended without finish_reason". Cause: when the model tests with a heredoc it writes the shell
# arguments as {"command":"python3 - << 'PY' ... PY"]} - the closing bracket of the list form it was trained on - so
# Ollama cannot parse the tool call and ends the reply without a finish reason; every retry repeats it.
RUNS["tools-full"] = {**RUNS["tools50-box"], "dir": "/gpt-lab/long/apps-eval/tools-full", "sample": None,
                      "prompt": "prompt_noshell.txt"}

# --- evaluation of the students and the teacher --------------------------------------------------------
EVAL = Path("/gpt-lab/long/apps-eval")           # problems/, one dir per run, the Qwen3 Ollama store
STORE = EVAL / "ollama-models"
if os.environ.get("APPS_SMOKE"):                 # smoke test: 5 problems outside the draw, results under EVAL/smoke
    EVAL = EVAL / "smoke"
TEACHER, QWEN = "gpt-oss-120b-apps", "Qwen3-1.7B-"  # Qwen3 names as on Aidul's server (port 11435), see eval_models.sh
# Every evaluation run is the model inside opencode (user, 2026-12-04). OpenCode's system prompt is replaced by the
# one Aidul's trajectory student was trained with (/gpt-lab/aidul/agent-distillation/data/trajectory_train.jsonl;
# test_eval.py checks it); the user message is prompt_noshell.txt and the tool list OpenCode's, as in plan 1.
EVAL_SYSTEM = ("You are a coding agent. Solve the programming task in the current directory. Use only the supplied "
               "tools. Create or edit ./solution.py. The program must read stdin and write stdout; no extra output.")
# run: (model, thinking), in run order. Thinking as in training (Aidul's token_prep.py): off for QA and T, on for
# R; teacher medium. With thinking on, the QA student ends its reply after 1-3 tokens (chain of 2026-12-04, stopped).
# The untuned baseline is last: without a step cap (APPS_STEPS) it repeats the same tool call without end.
EVAL_RUNS = {
    "qa": (QWEN + "distilled-gptoss120B-QA", False), "r": (QWEN + "distilled-gptoss120B-R", True),
    "t": (QWEN + "distilled-gptoss120B-T", False), "teacher": (TEACHER, "medium"),
    "baseline": (QWEN + "baseline", False),
}
# Qwen2.5-Coder students and their untuned baselines (Aidul, 2026-12-07; see eval_models_coder.sh). The model has
# no thinking mode (None: nothing is sent); his reasoning student writes "Reasoning: ... Final solution: ..." as text.
for _size in ("1.5B", "3B", "7B"):
    for _kind, _suffix in (("qa", "distilled-gptoss120B-QA"), ("r", "distilled-gptoss120B-R"),
                           ("t", "distilled-gptoss120B-T"), ("baseline", "baseline")):
        EVAL_RUNS[f"coder{_size.lower()}-{_kind}"] = (f"Qwen2.5-Coder-{_size}-{_suffix}", None)
# APPS_GPU and APPS_PORT let several evaluation chains run side by side, one GPU and one server each (user,
# 2026-12-08, for the Qwen2.5-Coder runs). Default: GPU 0, as the Qwen3 runs. GPUs 0,1 sit on NUMA node 0, 2,3 on 1.
_GPU = os.environ.get("APPS_GPU", "0")
for _name, (_model, _think) in EVAL_RUNS.items():
    RUNS[_name] = {"dir": EVAL / _name, "slots": 1, "model": _model, "think": _think,
                   # teacher: as plan 2. Others: one GPU only, forced to CUDA (see harness.Server), own store.
                   **({"groups": [("0,1,2,3", None)], "force_cuda": False} if _model == TEACHER else
                      {"groups": [(_GPU, int(_GPU) // 2)], "force_cuda": True, "store": STORE})}

RUN = os.environ.get("APPS_RUN", "full")
EVALUATING = RUN in EVAL_RUNS
FULL = ROOT / RUNS[RUN]["dir"]                      # the run: workspaces, dataset, logs, config
RAN_IN = ROOT / RUNS[RUN]["ran_in"] if "ran_in" in RUNS[RUN] else FULL / "workspaces"  # path the model sees
WORKSPACES = FULL / "workspaces" if RUN == "full" else RAN_IN  # plan 1 was already moved into full/
GROUPS, SLOTS, FORCE_CUDA = RUNS[RUN]["groups"], RUNS[RUN]["slots"], RUNS[RUN]["force_cuda"]
SHARED_MODELS = Path("/gpt-lab/ollama/models")
MODELS = RUNS[RUN].get("store", ROOT / "ollama-models")  # private Ollama store (train: built by `run.py setup`)
if EVALUATING:
    PROBLEMS = EVAL / "problems"                    # test_XXXX/{question,tests}, drawn by sample_test.py
SPLIT = "test" if EVALUATING else "train"
SYSTEM = EVAL_SYSTEM if EVALUATING else None       # None: OpenCode's own system prompt (the train runs)
THINK = RUNS[RUN].get("think", "medium")            # False/True for Qwen3, an effort for gpt-oss, None: no such mode
OC_CACHE = HOME / ".cache" / "opencode-apps"
# opencode names its temp dir (<TMPDIR>/opencode) in the system prompt. Plan 1 ran from a login shell with this TMPDIR,
# so every run pins it: the system prompt must not depend on how the run was started.
OC_TMPDIR = "/gpt-lab/long/tmp"
OPENCODE = HOME / ".opencode/bin/opencode-2.3.2"   # gpu003's version, copied next to the default binary
MODEL = RUNS[RUN].get("model", TEACHER)
EFFORT = {False: "none", True: None}.get(THINK, THINK)  # opencode variant; Ollama reads reasoning_effort none as
OC_MODEL = f"ollama/{MODEL}" + (f"#{EFFORT}" if EFFORT else "")  # thinking off; no variant = Qwen3's default, on
PORT = int(os.environ.get("APPS_PORT", 11500))   # server i listens on PORT + i


SLOT_CANDIDATES = (2, 4, 6, 8)    # slots per server tried by `run.py slots` (optional; the run used 4)
SLOT_TEST_S, SLOT_WARMUP_S = 900, 120
SLOT_TIE = 0.05                   # within 5% of the best tok/s -> take the smaller slot count
MIN_FREE_GB = 10                  # stop if the disk holding the workspaces has less free space
STUCK_S = 3600                    # a session running longer is flagged in the progress log; nothing is killed
LOOP_FLAG_TOKENS = 50_000         # flag sessions with more output tokens in the progress log

# --- the run's prompt and model parameters live in files, as on gpu003 -------------------------------
# prompt_noshell.txt (agreed 2026-11-28) differs from gpu003's: the stdin line is reworded, the function-task line is
# new (call-based problems are graded through stdin as JSON lines), and "Stop once solution.py is written." is gone.
PROMPT_FILE = ROOT / RUNS[RUN].get("prompt", "prompt_noshell.txt")
# gpt-oss: gpu003's with temperature 0. Qwen: Aidul's parameters, but num_predict 8192 where his is 4096 (user,
# 2026-12-08). The longest answer in his training data is 6,412 tokens. OpenCode reserves the output limit inside
# the context window, so a higher limit also moves the point where it compacts a long session.
MODELFILE = ROOT / "ollama" / f"Modelfile.{MODEL}"
TEMPLATE = PROMPT_FILE.read_text()
PARAMS = {k: (float(v) if "." in v else int(v)) for k, v in
          (l.split()[1:3] for l in MODELFILE.read_text().splitlines() if l.startswith("PARAMETER "))}
PLUGIN = HERE / "opencode-plugin" / "capture-tool-schemas"  # gpu003's: drops CLAUDE.md, pins the date, captures
SAMPLE = RUNS[RUN].get("sample")
ONLY = RUNS[RUN].get("only")  # a list of problem names: the run takes only these from its sample
SANDBOX = HERE / "sandbox.sh" if RUNS[RUN].get("sandbox") else None  # see sandbox.sh for what a session sees
# Tool runs: the six tools the model gets (user, 2026-12-09). `shell` is OpenCode 2.3.2's name for the bash tool;
# its permission is still called bash, and write + edit share the edit permission. The permissions alone leave
# `skill` and `opencode_worktree_remove` in the request, so the capture plugin drops every other tool (APPS_TOOLS).
# None: plan 1's list (edit, write, skill, opencode_worktree_remove).
TOOL_NAMES = ("shell", "read", "write", "edit", "glob", "grep") if RUNS[RUN].get("tools") else None
WORKSPACE_CONFIG = {"$schema": "https://opencode.ai/config.json",  # tools + system prompt into opencode's DB
                    "permission": {"*": "deny", "edit": "allow",
                                   **({p: "allow" for p in ("bash", "read", "glob", "grep")} if TOOL_NAMES else {}),
                                   # under "*": "deny" the entry cannot just be left out: it would stay denied
                                   "external_directory": "allow" if SANDBOX else "deny"},
                    "plugin": [str(PLUGIN)]}
# Cap on the model calls of one opencode session (OpenCode agent `steps`): APPS_STEPS, else the run's own (tool
# runs: 50), else none. At the cap OpenCode tells the model that tools are disabled and takes one last text answer.
STEPS = int(os.environ.get("APPS_STEPS") or RUNS[RUN].get("steps") or 0)
if STEPS:
    WORKSPACE_CONFIG["agent"] = {"build": {"steps": STEPS}}


def global_config(base_url):
    """gpu003 ~/.config/opencode/opencode.json model entry, pointed at one server. Qwen3: its own limits."""
    teacher = MODEL == TEACHER
    return {"$schema": "https://opencode.ai/config.json",
            "provider": {"ollama": {
                "npm": "@ai-sdk/openai-compatible", "name": "Ollama (local)", "options": {"baseURL": base_url},
                "models": {MODEL: {
                    "name": "gpt-oss 120B (APPS, 131k ctx)" if teacher else MODEL, "tools": True, "reasoning": THINK is not None,
                    "limit": {"context": PARAMS["num_ctx"], "output": PARAMS.get("num_predict", PARAMS["num_ctx"])},
                    "variants": {e: {"reasoningEffort": e} for e in (("low", "medium", "high") if teacher else ("none",) if THINK is not None else ())}}}}}}


def make_prompt(question):
    return TEMPLATE.replace("{question}", question).rstrip("\n")  # run_full.sh's $(...) strips trailing newlines
