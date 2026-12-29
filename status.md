# Agent-Distillation: gpt-oss-120b on APPS in opencode

gpt-oss-120b (Ollama) inside the opencode agent harness on APPS, in two parts:

- **Train run**: agent trajectories of the teacher on the APPS train split, the source of the distillation data.
  The code is here; the collected data is not in this repository.
- **Evaluation**: the distilled Qwen3-1.7B and Qwen2.5-Coder students, their untuned baselines and the teacher on
  the same 500 APPS test problems. Summary in [Results](#results-2026-12-09), files in `results/`.
- **Qwen3-8B** (2026-12-28): untuned 49.0%, best distilled student (trajectory) 42.8% on the same 500 problems.
  See `distill8b/README.md`.

| Path | Content |
|---|---|
| `scripts/`, `ollama/`, `prompt_noshell.txt` | the pipeline, as it runs on gpu004 in `~/apps-train/` |
| `reports/` | gpu003 vs gpu004 comparison of the train run |
| `results/` | evaluation report and per-run results (compressed) |
| `archive/qwen3-8b-pilot/` | the earlier Qwen3-8B pilot, unchanged |
| `distill8b/` | Qwen3-8B students (QA / R / T) trained and evaluated in OpenCode with vLLM (2026-12-28): report in `distill8b/README.md` |
| `program.md` | standing program for the research agent that proposes and rates new ideas |
| `tests-full/` | teacher run on gpu003 in which gpt-oss-120b runs the public tests in a sandbox (2026-12-27) |

## APPS train run on gpu004

Agent trajectories of gpt-oss-120b in opencode on the APPS **train** split, with gpu003 `~/Agent-Distillation`
settings, served on two GPU pairs at once: two Ollama servers, GPUs 0,1 and 2,3. Each pair sits on one CPU socket
(`nvidia-smi topo -m`: NODE inside a pair, SYS across), and each server is pinned to its socket's CPUs.

Laid out like gpu003 `~/Agent-Distillation`:
```
prompt_noshell.txt                  the prompt template (one for every problem)
ollama/Modelfile.gpt-oss-120b-apps  model parameters (gpu003's, with temperature 0)
raw_dataset/APPS/train/             the original APPS train split, copied from gpu003
scripts/
  settings.py          paths, GPU pairs; reads prompt_noshell.txt and the Modelfile
  harness.py           Ollama servers (one per GPU pair), one opencode session + its capture-plugin records
  run.py               setup | slots | run | grade | config | report   (see its docstring)
  chain.sh             the whole unattended sequence: setup, run (4 slots per server), grade, report
  prepare_problems.py  gpu003's, split from the source folder (train_XXXX), call-based problems kept
  build_dataset.py     gpu003's, reading train_XXXX and tool-snapshots.json / harness.json from the workspace
  evaluate.py          gpu003's grader + call-based (fn_name) tests through stdin as JSON lines
  opencode-plugin/     gpu003's capture-tool-schemas plugin
  test_queue.py        self-check of the queue: python3 scripts/test_queue.py
full/                  the run
  problems/train_XXXX/{question,tests}, selection.json
  workspaces/train_XXXX/
  dataset.json, dataset.csv, evaluation_results.json, raw_sessions/, solutions/, build.log
  experiment_config.json, run.jsonl, progress.log, server-<i>.log, chain.log, REPORT.md
full-seq/              plan 2, same contents as full/ (problems stay in full/problems)
tools50/, tools-smoke/ the tool runs, same contents (see "Tool run" below)
ollama-models/         private Ollama store built by `run.py setup` (gpu004 only: shared blobs symlinked)
```

A workspace holds `question.txt`, `solution.py`, `session-<id>.json`, `tool-snapshots.json` and `harness.json`.
The run executed in `~/apps-train/plan1/workspaces/` before the folder was reorganised (2026-11-29). Sessions,
snapshots and `dataset.json` keep that path, because it is what the model saw in its system prompt; gpu003's records
likewise name `~/apps-runs/full/`, where its sessions ran.

**Two runs** (`APPS_RUN`, `scripts/settings.py` `RUNS`):
- `full` (plan 1, done): two Ollama servers on GPU pairs 0,1 / 2,3, forced to CUDA, 4 slots each, 8 sessions at once.
  Output in `full/`.
- `seq` (plan 2): one Ollama server, backend not forced (Ollama picks CUDA when CUDA sees every GPU), model over all
  4 GPUs, 1 slot, one session at a time. Sessions run in `plan1/workspaces/`, the path plan 1 ran in, so the system prompt is
  byte-identical to plan 1's. `run.py collect` then moves them to `full-seq/workspaces`. Output in `full-seq/`.
  Start: `tmux new -d -s seq 'APPS_RUN=seq bash ~/apps-train/scripts/chain.sh; exec bash'`.

**Settings** (both runs):
- Sampling: temperature 0 and seed 42 in `ollama/Modelfile.gpt-oss-120b-apps`; opencode sends none.
- From gpu003: 131k context, `#medium` reasoning, `prompt_noshell.txt`, edit-only permissions, and the date
  pinned to Fri Nov 27 2026 with CLAUDE.md stripped.
- opencode 2.3.2 (`~/.opencode/bin/opencode-2.3.2`).
- Ollama with flash attention and an f16 KV cache, both pinned. Plan 1 forces CUDA (`OLLAMA_VULKAN=0`): when
  `CUDA_VISIBLE_DEVICES` hides GPUs, Ollama 0.40.4 sees them as Vulkan devices and runs on Vulkan over all 4 GPUs.
- opencode's `TMPDIR` is pinned to `/gpt-lab/long/tmp` (plan 1's), because opencode names it in the system prompt.

**Run:**
- One attempt per problem, no retries, no time limit, no step cap (as gpu003's full run). Sessions with more than 50k output tokens are marked `LONG` in `progress.log`.
- 4 slots per server (8 sessions at once), chosen by the user. `run.py slots` is an optional slot test (2, 4, 6 and
  8 slots per server, 15 minutes each); the run did not use it.
- Problems go through a continuous queue (stdin problems first, then call-based; by id within each), and each
  server is started once.
- A problem is done when its workspace has a `session-*.json`. On resume, anything else is wiped and rerun.
- The run halts if a server dies, if `/home` has less than 10 GB free, or if opencode used a wrong workspace root.
  `chain.sh` retries a halted run up to 3 times.

**Problems:** 4,436 of the 5,000 train problems: 1,736 stdin + 2,700 call-based (`fn_name`). Skipped
(`full/problems/selection.json`): 551 without tests, and 13 problems whose references fail the grader
(`DROPPED` in `scripts/prepare_problems.py`: broken tests, a hidden preloaded global, integer dict keys lost in JSON, or
references that need numpy, print extra output, or exceed Python's int-to-str limit). Many problems have one test only.

**Prompt** (`prompt_noshell.txt`, one for every problem): gpu003's `prompt_noshell.txt` with three changes. The
stdin line is reworded. A new line says that function-style tasks read each argument as one JSON value per line and
print the return value as JSON. "Stop once solution.py is written." is removed. The workspace holds `question.txt`
only.

**Grading** (`evaluate.py`): every `solution.py` runs as a program.
- Stdin problems: as gpu003.
- Call-based problems: each test's arguments go to stdin as JSON lines; stdout is parsed as JSON and compared as APPS
  testing_util does (tuples count as lists, a single expected value may be wrapped in a list, floats are compared
  approximately).
- `as_program()` turns an APPS reference function into such a program. Over every reference, each kept call-based
  problem has at least one that passes.
- `build_dataset.py` grades the references through `as_program()` too, so call-based records keep their `solution`.

## Tool run on 50 train problems (2026-12-09)

Plan 1 again (two servers, 4 slots each, same prompt, model and sampling), with three changes:

- **Tools:** the model gets six tools: `shell`, `read`, `write`, `edit`, `glob`, `grep`. `shell` is OpenCode 2.3.2's
  name for the bash tool. Plan 1 sent `edit`, `write`, `skill` and `opencode_worktree_remove`. The permissions
  (`settings.WORKSPACE_CONFIG`) allow the six, and the capture plugin removes every other tool from the request
  (`APPS_TOOLS`), because OpenCode sends `skill` and `opencode_worktree_remove` whatever the permissions say. A fake
  model server confirmed that the request body carries exactly the six, and the run halts if a session sent
  anything else.
- **Cap:** 50 model calls per session (OpenCode `steps`). No session reached it; the most was 13.
- **Record fields** (every dataset built from now on): `generated_ans` is the session's final `solution.py` (null
  if it wrote none), `reference_ans` is the first APPS reference that passes the grader (the former `solution`).
  The datasets built before keep `solution`.

Problems: 50 drawn from the 4,436 with seed 42 (26 stdin, 24 call-based; `experiment_config.json` lists them).
Sessions run in `plan1/workspaces/` and are moved to `tools50/workspaces/` afterwards, as in plan 2.
Start: `tmux new -d -s tools50 'APPS_RUN=tools50 bash ~/apps-train/scripts/chain.sh; exec bash'`
(`APPS_RUN=tools-smoke`: 3 problems).

**No sandbox.** Commands run under the account that runs the chain, with its file and network access. The prompt
tells the model to stay in its folder, `external_directory: deny` stops the file tools, and `build_dataset.py`
flags every tool call or shell command that names a path outside the workspace (`metadata.isolation`). The flag
reads the command text only: a path that a script builds at run time is not seen. No session was flagged.

**Result** (one run; plan 1 figures are for the same 50 problems):

| | Tool run | Plan 1 |
|---|---|---|
| Whole chain (servers, run, grading) | 10 min 19 s | |
| Sum of session times | 3,556 s | 3,096 s |
| Output tokens | 144,715 | 149,507 |
| Model calls per session, mean (max) | 2.6 (13) | |
| Resolved | 28 | 31 |
| Sessions without `solution.py` | 16 | 10 |

- The model rarely used the new tools: 30 sessions called `write` only, 13 called no tool and answered in the chat,
  5 called `shell` (14 calls), 1 called `glob` and `read`. The prompt does not ask it to test its code.
- Its shell calls often had the wrong shape: in 4 of the 5 sessions the first call passed `cmd` as a list where the
  tool takes `command` as a string, and 2 sessions called a tool named `exec`, which does not exist.
- Two sessions failed (`train_0768`, `train_2116`): after an `exec` call and a malformed `shell` call, every further
  model call ended with "OpenAI Chat stream ended without finish_reason", and OpenCode gave up after 11 tries. One
  of them ran 436 s, the longest of the run. Plan 1 had no failed session in 4,436. The cause is not established.
- The differences in resolved problems (9 gained, 12 lost) and in missing files (8 gained, 14 lost) are within what
  two runs of plan 1 differ by; neither is significant in an exact McNemar test (p = 0.66 and p = 0.29).

## Evaluation on APPS test (2026-12-04)

Five runs that score the three distilled Qwen3-1.7B students, the untuned Qwen3-1.7B baseline and the teacher on
the same APPS **test** problems. Every run is the model inside opencode, with the controls of the train run
(temperature 0, seed 42, one attempt, no retries, no time limit, pinned opencode 2.3.2). Everything is written to
`/gpt-lab/long/apps-eval/`; the code is this folder's `scripts/`.

**Runs** (`settings.EVAL_RUNS`, in run order; one after another, one problem at a time):

| Run | Model | Thinking |
|---|---|---|
| `qa` | Qwen3-1.7B-distilled-gptoss120B-QA | off |
| `r` | Qwen3-1.7B-distilled-gptoss120B-R | on |
| `t` | Qwen3-1.7B-distilled-gptoss120B-T | off |
| `teacher` | gpt-oss-120b-apps | medium |
| `baseline` | Qwen3-1.7B-baseline | off |
| `coder{1.5b,3b,7b}-{qa,r,t}` | Qwen2.5-Coder-{1.5B,3B,7B}-distilled-gptoss120B-{QA,R,T} | no such mode |
| `coder{1.5b,3b,7b}-baseline` | Qwen2.5-Coder-{1.5B,3B,7B}-baseline | no such mode |

The twelve Qwen2.5-Coder runs were added on 2026-12-08 (models deployed by Aidul on 2026-12-07) with the same
problems, harness, limits and 30-call cap as the first chain. Qwen2.5-Coder has no thinking mode, so nothing is sent
for it; his reasoning student was trained to write "Reasoning: ... Final solution: ..." as plain text, and the chat
fallback takes the last fenced Python block of that. `eval_models_coder.sh` records how these models were put into
our store (FROM his weight blobs; these baselines carry a chat template, so nothing was changed). In the report
each student is compared with the untuned baseline of its own model and size.

The Qwen2.5-Coder runs went as four chains side by side (user, 2026-12-08), one GPU, one server and one problem at
a time each: GPU 0 the 1.5B runs, GPU 1 the 3B runs, GPU 2 the 7B runs, GPU 3 the three trajectory runs
(`APPS_GPU`, `APPS_PORT`). The Qwen3 runs had the machine to themselves, so session times of the two sets are not
comparable.

Known before the run (5-problem smoke test and direct probes of the model files, 2026-12-08): the Qwen2.5-Coder
trajectory students never produce a tool call. Where `<tool_call>` should come, their next-token distribution is
almost flat (most likely token 0.2-0.3%), so a random token is written (often `<|im_start|>`, which is not shown),
followed by the call as plain JSON text. OpenCode sees a chat reply, and the chat fallback grades that text. This is
in the trained weights (token ids read straight from the llama-server runner), not in Ollama or OpenCode. The
`coder*-t` runs are last in the chain for that reason. The Qwen2.5-Coder baselines do not call tools either; they
answer with code in the chat.

- Same harness for all five: opencode as in the train run, except that the capture plugin replaces OpenCode's whole
  system prompt with the 198-character one Aidul's trajectory student was trained with (`settings.EVAL_SYSTEM`,
  passed as `APPS_SYSTEM_PROMPT`). The user message (`prompt_noshell.txt`) and the tool list are plan 1's.
  `test_eval.py` checks all three against his 2,531 trajectory training records.
- Thinking follows training (Aidul's `token_prep.py`): QA and T were trained with thinking off (an empty think block
  given as prefix), R with the teacher's reasoning inside the think block. A chain with thinking on for every model
  was started and stopped on 2026-12-04: the QA student ended every reply after 1-3 tokens.
- Only the trajectory student was trained on tool calls; the QA and R students answer with code in the chat. So
  when a session ends without `solution.py`, the harness writes it from the model's last non-empty chat reply (last
  fenced Python block, else the whole reply; `harness.chat_solution`). `harness.json` records `solution_from`
  (`tool`, `chat` or none), `progress.log` marks such problems `CHAT`, and the report counts them. The train runs
  have no such fallback.
- No step cap by default. The untuned baseline repeats the same tool call without end (checked 2026-12-04: 650
  identical `write` calls in 11 minutes on one problem), so it runs last. `APPS_STEPS=30` caps every opencode
  session of a chain at 30 model calls (OpenCode's agent `steps`); the teacher's maximum in plan 1 was 22.

**Models and servers:**
- Aidul's server (port 11435) and files are only read. `eval_models.sh` records how the four Qwen3 models were put
  into our own store (`/gpt-lab/long/apps-eval/ollama-models`) under the same names: the distilled ones from his
  weight blobs (same sha256), the baseline from a copy of his GGUF with the distilled models' chat template added
  (his has none, so Ollama cannot chat with it; tensors identical).
- Qwen runs: one Ollama server on one GPU, forced to CUDA, one slot; 16,384 context (his Modelfile parameter) and
  8,192 output tokens per model call. His output limit is 4,096; the user raised it on 2026-12-08 because it cut
  255 of the 500 sessions of the Qwen3 reasoning student (`eval_models_limit.sh`). Qwen3 `r`, `t` and `baseline`
  were rerun at 8,192; their 4,096 results and the first report are kept in `apps-eval/output-4096/`. Qwen3 `qa` was
  not rerun: one model call per session, at most 4,453 tokens of prompt plus answer, so the limit plays no part. Teacher run: plan 2's server (all four GPUs, one slot, 131k context, no output cap).
- Known difference from training: Ollama 0.40.4 drops `additionalProperties` and `minLength` from the tool schemas
  and puts `required` before `properties`, so the tool block is 29 tokens shorter than in the training prompts.
  Everything else was token-identical when checked on 5 problems with the T student and thinking off. It is the
  same for every Qwen3 run.

**Problems** (`sample_test.py`): filter first, as for train: usable tests, and one of the first 5 reference
solutions passes the grader. That leaves 694 introductory, 2,522 interview and 269 competition problems (690
competition problems have no reference solution). The draw is 167 introductory, 167 interview and 166 competition
problems with seed 42: 500 problems in `/gpt-lab/long/apps-eval/problems`.

**Commands** (gpu004):
```bash
tmux new -d -s eval 'bash ~/apps-train/scripts/eval_chain.sh; exec bash'                # all five runs, then the report
tmux new -d -s eval 'APPS_STEPS=30 bash ~/apps-train/scripts/eval_chain.sh; exec bash'  # same, 30 model calls per session at most
bash scripts/eval_chain.sh qa t                                           # only these runs
APPS_SMOKE=1 bash scripts/eval_chain.sh t                                 # 5 problems outside the draw -> apps-eval/smoke
APPS_RUN=qa python3 scripts/run.py run|grade|config                       # one step of one run
python3 scripts/eval_report.py                                            # apps-eval/REPORT.md
python3 scripts/test_eval.py                                              # self-checks (training prompt, chat fallback, McNemar)
```
A session that runs for over an hour is flagged `STUCK?` in `<run>/progress.log`; nothing is killed. `CAP` marks
a problem where a model call was cut at the output limit.

**Output:** `/gpt-lab/long/apps-eval/<run>/` has the layout of `full/`: `workspaces/test_XXXX/`, `dataset.json`,
`dataset.csv`, `evaluation_results.json`, `raw_sessions/`, `solutions/`, `experiment_config.json`, `progress.log`,
`server-0.log`, `chain.log`. `REPORT.md` (tables also as `REPORT_runs.csv` and `REPORT_pairs.csv`) has the per-run table and the paired comparisons (each student vs baseline
and vs teacher, baseline vs teacher, exact McNemar test). `smoke/first-design/` keeps the smoke results of an
earlier design (plain-chat runs for the QA and R formats), dropped the same day.

## Results (2026-12-09)

500 APPS test problems (167 introductory, 167 interview, 166 competition), every model inside opencode, temperature
0, seed 42, one attempt, at most 30 model calls per session. Output limit per model call: 8,192 tokens for the Qwen
models, none for the teacher. A problem is resolved when `solution.py` passes every hidden test. Full tables:
`results/REPORT.md` (also `REPORT_runs.csv`, `REPORT_pairs.csv`).

Resolved, of 500 (teacher gpt-oss-120b: 422, 84.4%):

| Family | Baseline | QA | R | T |
|---|---|---|---|---|
| Qwen3-1.7B | 21 (4.2%) | 36 (7.2%) | 62 (12.4%) | 37 (7.4%) |
| Qwen2.5-Coder-1.5B | 16 (3.2%) | 15 (3.0%) | 9 (1.8%) | 0 (0.0%) |
| Qwen2.5-Coder-3B | 41 (8.2%) | 40 (8.0%) | 36 (7.2%) | 4 (0.8%) |
| Qwen2.5-Coder-7B | 71 (14.2%) | 54 (10.8%) | 60 (12.0%) | 1 (0.2%) |

Each student against the untuned baseline of its own model and size, on the same problems (exact McNemar test):

| Family | QA | R | T |
|---|---|---|---|
| Qwen3-1.7B | +3.0 pts, p=0.011 | +8.2 pts, p=2.3e-09 | +3.2 pts, p=0.0037 |
| Qwen2.5-Coder-1.5B | -0.2 pts, p=1 | -1.4 pts, p=0.14 | -3.2 pts, p=3.1e-05 |
| Qwen2.5-Coder-3B | -0.2 pts, p=1 | -1.0 pts, p=0.55 | -7.4 pts, p=1.5e-10 |
| Qwen2.5-Coder-7B | -3.4 pts, p=0.019 | -2.2 pts, p=0.14 | -14.0 pts, p=1.7e-21 |

**Findings**

- Distillation improved Qwen3-1.7B (all three students, each significant) and did not improve Qwen2.5-Coder at any
  size. The Coder QA and R students are level with their baseline at 1.5B and 3B; at 7B the QA student is
  significantly worse. The untuned Qwen2.5-Coder-7B is the best small model in the test.
- Every student is 70 to 84 points below the teacher, and no model resolves a problem the teacher misses.
- The Qwen2.5-Coder trajectory students cannot emit a tool call (see "Known before the run" above), so their
  answers are taken from chat, where the call appears as JSON text. Their scores measure that fault, not what the
  models learned.
- Many solutions parse plain-text input as JSON and crash. The evaluation prompt has a rule for function-style
  tasks ("read each argument as one JSON value per line"), but only 2 of the 500 problems are function-style. In
  the teacher's training answers 1,274 of 2,531 use `json.load(s)`. Solutions to the 498 plain-input problems that
  call `json.load(s)`:

  | Family | Baseline | QA | R |
  |---|---|---|---|
  | Qwen3-1.7B | 0 | 97 | 56 |
  | Qwen2.5-Coder-1.5B | 81 | 276 | 213 |
  | Qwen2.5-Coder-3B | 55 | 25 | 95 |
  | Qwen2.5-Coder-7B | 1 | 36 | 23 |

  This accounts for much of the Coder-1.5B result, not for the 7B drop: of the 32 problems the 7B baseline resolves
  and the 7B QA student loses, 25 fail with a wrong answer and only 4 of the lost solutions parse JSON.
- The reasoning students often run into the output limit: 184 (Qwen3) and 280 / 192 / 186 (Coder 1.5B / 3B / 7B)
  of 500 problems had a model call cut at 8,192 tokens. Raising the limit from 4,096 to 8,192 moved Qwen3 R from
  53 to 62 resolved; Qwen3 T (37) and the Qwen3 baseline (21) did not change (`results/output-4096/`).

**Limits of these results**

- One run per model, fixed seed. Differences of one or two points are within noise.
- Every run uses one harness: the trajectory student's system prompt, plan 1's user message and the tool list.
  The QA and R students were trained with their own system and user prompts and without tools, so they are measured
  off their training prompt.
- The cause of the missing gain on Qwen2.5-Coder is not isolated. The two families differ in base model, size and
  the way reasoning is written (a think block for Qwen3, plain text for Qwen2.5-Coder).
- The teacher never ran its code: its trajectories are one or two `write`/`edit` calls and a success message.

**Files in `results/`**

```
REPORT.md, REPORT_runs.csv, REPORT_pairs.csv   the report over all 17 runs
selection.json                                 the 500 problems and how they were drawn
<run>/experiment_config.json                   settings of the run
<run>/progress.log                             one line per session
<run>/dataset.json.gz                          one record per problem, with the session
<run>/evaluation_results.json.gz               per-test grading of every solution.py
<run>/solutions.tar.gz                         the graded solution.py files
output-4096/                                   first chain: Qwen3 r, t, baseline at 4,096 output tokens, and its report
```

In `dataset.json` the `solution` field is the APPS reference solution; the model's code is in `solutions.tar.gz`,
and `metadata.teacher_model` names the evaluated model. Raw sessions, workspaces, server logs and the problem files
are not in the repository; `prepare_problems.py` and `sample_test.py` rebuild the problems from APPS.
