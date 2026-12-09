"""Paths, servers, and the settings copied from gpu003:~/Agent-Distillation (full run).

APPS_RUN picks the run (default full):
  full  plan 1: two Ollama servers on GPU pairs 0,1 / 2,3, forced to CUDA, 4 slots each.      -> full/
  seq   plan 2: one Ollama server, backend not forced (Ollama picks CUDA when CUDA sees every GPU),
        model over all 4 GPUs, 1 slot, one session at a time. Runs in plan1/workspaces, the path plan 1 ran in, so the system
        prompt is byte-identical to plan 1's; `run.py collect` then moves it to full-seq/.  -> full-seq/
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
WORKSPACES = RAN_IN if RUN == "seq" else FULL / "workspaces"  # plan 1 was already moved into full/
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
PROMPT_FILE = ROOT / "prompt_noshell.txt"
# gpt-oss: gpu003's with temperature 0. Qwen: Aidul's parameters, but num_predict 8192 where his is 4096 (user,
# 2026-12-08). The longest answer in his training data is 6,412 tokens. OpenCode reserves the output limit inside
# the context window, so a higher limit also moves the point where it compacts a long session.
MODELFILE = ROOT / "ollama" / f"Modelfile.{MODEL}"
TEMPLATE = PROMPT_FILE.read_text()
PARAMS = {k: (float(v) if "." in v else int(v)) for k, v in
          (l.split()[1:3] for l in MODELFILE.read_text().splitlines() if l.startswith("PARAMETER "))}
PLUGIN = HERE / "opencode-plugin" / "capture-tool-schemas"  # gpu003's: drops CLAUDE.md, pins the date, captures
WORKSPACE_CONFIG = {"$schema": "https://opencode.ai/config.json",  # tools + system prompt into opencode's DB
                    "permission": {"*": "deny", "edit": "allow", "external_directory": "deny"},
                    "plugin": [str(PLUGIN)]}
# Off unless set: cap on the model calls of one opencode session (OpenCode agent `steps`). At the cap OpenCode
# tells the model that tools are disabled and takes one last text answer.
if os.environ.get("APPS_STEPS"):
    WORKSPACE_CONFIG["agent"] = {"build": {"steps": int(os.environ["APPS_STEPS"])}}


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
