# CLAUDE.md

Guidance for Claude Code in this repository.

## Goal

Show that a small language model (< 10B parameters) inside the OpenCode agent harness solves APPS well after agent
distillation from gpt-oss-120b (also run inside OpenCode). Three distillation formats, each trained from the same
base model on the same problems:

- **QA**: input = system prompt + problem, target = the teacher's final code.
- **Reasoning (R)**: same input, target = the teacher's reasoning (Qwen3 `<think>` channel) + final code.
- **Trajectory (T)**: the whole OpenCode session as a tool-calling conversation; target = assistant turns (tool
  calls + final text), tool outputs masked.

`status.md` is the full account of runs, settings and results. Read it before changing the pipeline.

## Layout

| Path | What |
|---|---|
| `scripts/` | Teacher train run and student evaluation pipeline (`run.py`, `settings.py`, `evaluate.py`, `build_dataset.py`, `chain.sh`, `eval_chain.sh`, `sandbox.sh`) |
| `ollama/`, `prompt_noshell.txt` | Modelfiles and the system prompt used by the runs |
| `results/` | 500-problem APPS test evaluation of students, baselines and teacher (`REPORT.md`) |
| `reports/` | Train-run comparison between the two GPU hosts |
| `distill8b/` | Qwen3-8B students (QA / R / T) trained and evaluated with vLLM; own `README.md` |
| `tests-full/` | Teacher run in which gpt-oss-120b runs the public tests in a sandbox; own `README.md` |
| `archive/` | Earlier pilots, unchanged |

Datasets (`dataset.json.gz`, SFT files) are not in this repository.

## Rules

- **Never put a `CLAUDE.md` or `AGENTS.md` where an OpenCode session can see it.** OpenCode adds every such file
  above a session's workspace to its system prompt, which changes the prompt and spoils the dataset. Do not sync
  this file to the run host; sync `scripts/`, `ollama/` and `prompt_noshell.txt` only.
- **System prompt reproducibility.** The teacher's system prompt must stay byte-identical across runs: sessions run
  in the original workspace path, `TMPDIR` and the date are pinned (see `status.md`, "Settings").
- **Evaluation matches training.** Evaluation prompt, user message and tool list must equal the student's training
  data. Qwen3 thinking follows the training format: off for QA and T, on for R.
- **Results are records.** Do not edit files under `results/`, `reports/`, `archive/` or the per-run `results/`
  folders in place; add new runs as new folders.
- **Public repository.** Keep host credentials, personal names, home paths and anything private out of commits.

## Checks

```bash
python3 scripts/test_queue.py   # problem queue
python3 scripts/test_eval.py    # training-prompt match, chat fallback, McNemar
bash scripts/test_sandbox.sh    # sandbox isolation (run host only)
```

## Remote run host

- Long runs go in `tmux`. The host is shared: stop only processes you started, by PID (bracket one character of a
  `pgrep -f` pattern so it does not match itself). Stop chains via the `chain.sh` / `eval_chain.sh` PIDs, not the
  tmux wrapper.
- Ollama 0.40.4 switches to Vulkan when `CUDA_VISIBLE_DEVICES` hides GPUs; GPU-pair servers need `OLLAMA_VULKAN=0`.
- An ssh timeout usually means the network connection dropped, not that the remote run failed.
