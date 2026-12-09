# Agent-Distillation: APPS + OpenCode + Qwen3-8B

Collects agent trajectories of **Qwen3-8B** (via **Ollama**) solving **APPS** competitive-programming problems
inside the **OpenCode** agent harness, grades each final solution against the official APPS tests, and packs
everything into an Open-SWE-Traces-style dataset (`dataset.json`).

## Setup

| Component | Version / setting |
|---|---|
| Benchmark | `codeparrot/apps`, split `test`, revision `21e74ddf8de1a21436da12e3e653065c5213e9d1` |
| Model | `qwen3:8b` on Ollama (Q4_K_M; temperature 0.6, top_k 20, top_p 0.95 from the Ollama Modelfile) |
| Harness | OpenCode 2.3.2, provider `ollama` (OpenAI-compatible, `http://localhost:11434/v1`) |
| Context | 40960 tokens, max output 8192 (`~/.config/opencode/opencode.json`) |
| Permissions | `opencode.json`: everything denied except `edit` (the agent can only write files; no shell, no reads, no web) |
| Prompt | `prompt_noshell.txt`, with `{question}` replaced by the problem statement |

## Layout

```
problems/
  selection.json                  # how problems were sampled (seed, revision, extra batches, dropped ids)
  test_XXXX/
    question/                     # agent workspace: OpenCode runs here
      question.txt                # problem statement (the only thing the agent sees)
      solution.py                 # written by the agent
      session-<id>.json           # `opencode session export <id>`
    tests/                        # hidden from the agent
      input_output.json           # official APPS tests
      solutions.json              # APPS reference solutions
      metadata.json               # difficulty, url, fn_name, starter_code, num_tests
scripts/
  prepare_problems.py             # sample APPS problems into problems/
  run_noshell.sh                  # run OpenCode on workspaces and export the sessions
  evaluate.py                     # grade a solution.py against the official tests
  build_dataset.py                # sessions + grades -> dataset.json
prompt_noshell.txt                # prompt used for the dataset runs (no shell)
prompt.txt                        # prompt for a shell-enabled condition (asks the agent to test with bash)
opencode.json                     # project OpenCode config (permissions)
ollama/                           # Modelfile for an alternative qwen3-8b-apps model (not used by the runs)
dataset.json                      # the dataset (JSON array, 10 records)
evaluation_results.json           # per-test grading results for every record
raw_sessions/                     # copy of each exported session, named <session id>.json
solutions/                        # copy of each agent solution, named test_XXXX_<session id>.py
```

The dataset uses `test_0204, 0316, 0712, 0839, 1143, 1184, 2352, 3385, 3825, 4837`. Other `problems/test_*`
folders (`0912, 1828, 2006, 2253, 4467`) hold runs that were interrupted by an OpenCode server restart and
were replaced; they are not in the dataset.

## Reproduce

1. **Sample problems** (APPS `test.jsonl` downloaded at the pinned revision):
   ```
   python3 scripts/prepare_problems.py test.jsonl --revision 21e74ddf8de1a21436da12e3e653065c5213e9d1 --n 10 --seed 42
   # add more later, excluding ones already present:
   python3 scripts/prepare_problems.py test.jsonl --revision ... --append --n 5 --seed 43 --reason "..."
   ```
   Only stdin/stdout problems are sampled; call-based problems (`fn_name`) are skipped.

2. **Run the agent** in each workspace (sequentially; Ollama serves one request at a time):
   ```
   scripts/run_noshell.sh problems/test_0204/question problems/test_0316/question ...
   ```
   Per workspace this runs
   `opencode run --model ollama/qwen3:8b "<prompt_noshell.txt with {question} filled in>"`,
   then exports the newest session to `session-<id>.json`. After editing `opencode.json`, run
   `opencode service restart` (the background service caches config), but never during a run.

3. **Grade** (optional on its own; step 4 grades too):
   ```
   python3 scripts/evaluate.py problems/test_0204     # one problem, detailed
   python3 scripts/evaluate.py --all                  # all problems -> evaluation_results.json
   ```

4. **Build the dataset**:
   ```
   python3 scripts/build_dataset.py problems/test_{0204,0712,0839,1143,4837,0316,1184,2352,3385,3825}/question
   ```
   Writes `dataset.json`, `evaluation_results.json`, `raw_sessions/` and `solutions/`.

## Evaluation

`scripts/evaluate.py` runs `python -I solution.py` once per official test in a fresh empty temp directory,
with the test input on stdin, a 4 s timeout and a 2 GB memory limit.

- Output check: whitespace-separated tokens must match; otherwise numbers may differ by up to 1e-6.
  This approximates APPS's checker but is not a copy of it.
- Per-test status: `pass`, `wrong_answer`, `runtime_error`, `timeout`.
- Problem status: `resolved` (every test passes), `failed`, `no_solution` (no `solution.py`),
  `infra_error` (bad test data or grader failure, not the solution's fault).
- The agent never sees `tests/`: OpenCode denies every action except `edit`, so it cannot read files.
- Solutions are not sandboxed beyond the temp directory and the time and memory limits.

## Dataset schema

`dataset.json` is a JSON array; each record has these fields, in this order:

| Field | Content |
|---|---|
| `problem_id` | APPS test id (int) |
| `programming_language` | `"python"` |
| `trajectory_id` | OpenCode session id |
| `question` | full problem statement (`question.txt`) |
| `messages` | the session in order (see below) |
| `tools` | tools the agent called in this session, with the argument names and types seen in those calls |
| `metadata` | see below |
| `resolved` | `1` if the agent's `solution.py` passed every official test, else `0` |
| `solution` | the first APPS reference solution that passes every test under this grader, or `null` |

**`messages`**: each message has `role`, `content`, `reasoning_content`, `tool_calls`, `tool_call_id`, `name`.
- `user`: the prompt. Harness notices (server restart) and context-compaction summaries also appear as
  `user` messages, because that is how the model received them.
- `assistant`: `reasoning_content` is Qwen3's thinking text as recorded by OpenCode; `content` is the visible
  text; `tool_calls` uses the OpenAI format (`{id, type: "function", function: {name, arguments}}`,
  where `arguments` is a JSON string).
- `tool`: tool output, or the error text if the call failed. `tool_call_id` and `name` link it to its call.
  Open-SWE-Traces tool messages do not have these two fields; they are an addition.
- Assistant steps that were aborted before producing any output are left out.

**`metadata`**:
- `benchmark`: `split`, `difficulty`, `url`
- `teacher_model`: `name`, `provider`, `variant`
- `harness`: `name`, `version` (from OpenCode's DB), `agent`, `session_outcome`, `export_file`
- `timing`: `created_ms`, `idle_ms`, `duration_s`
- `tokens`: OpenCode's token counts for the session plus `num_model_calls`
- `test_stats`: `status`, `num_tests`, `num_passed`, `by_status`, `timeout_s`, `memory_mb`

## Results

6 of 10 resolved.

| Problem | Difficulty | Resolved | Tests passed | `solution` |
|---|---|---|---|---|
| 204 | interview | 1 | 75/75 | reference #0 |
| 316 | interview | 1 | 60/60 | reference #0 |
| 712 | interview | 0 | 8/35 | reference #0 |
| 839 | interview | 1 | 31/31 | reference #0 |
| 1143 | interview | 1 | 23/23 | `null`: all 20 references read `input.txt` instead of stdin |
| 1184 | interview | 1 | 22/22 | reference #0 |
| 2352 | interview | 0 | 0/4 | reference #1 (#0 fails one test) |
| 3385 | competition | 0 | 1/2 | `null`: APPS has no reference solution |
| 3825 | competition | 0 | 5/42 | reference #0 |
| 4837 | introductory | 1 | 3/3 | `null`: APPS has no reference solution |

All four failures are wrong answers (well-formed output, wrong values), not format or runtime errors.

## Limitations

- **Tool definitions are incomplete.** `opencode session export` does not contain the tool list OpenCode
  offered the model, or the system prompt. `tools` is rebuilt from the calls in each session, so it has no
  descriptions, no required-argument info, and no tools that were offered but never called. To record the
  full list, put a logging proxy between OpenCode and Ollama during the runs.
- **System prompt not recorded**, for the same reason. OpenCode also adds `~/.claude/CLAUDE.md` to its
  instructions, so the agent's context included that file.
- **Not validated against the Open-SWE-Traces schema.** The record layout follows its field meanings,
  but byte-for-byte compatibility has not been checked.
- The grader approximates APPS's checker; it does not copy it exactly.
- Problem 3066 was sampled and then dropped (it accepts any valid output and has no reference solution);
  see `problems/selection.json`.
