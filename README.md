# Agent-Distillation

Can a small language model (< 10B parameters) inside the OpenCode agent harness solve APPS after agent distillation
from gpt-oss-120b, also run inside OpenCode? Students are trained from the same base model on the same problems in
three formats: QA (final code), reasoning (R: reasoning + final code) and trajectory (T: the whole tool-calling
session).

## Headline results

Strict pass@1 (all hidden tests pass) on the same 500 APPS test problems, one attempt per problem:

| Model | Resolved |
|---|---|
| gpt-oss-120b (teacher) | 422 (84.4%) |
| Qwen3-8B, untuned | 245 (49.0%) |
| Qwen3-8B, trajectory student (T) | 214 (42.8%) |
| Qwen2.5-Coder-7B, untuned | 71 (14.2%) |
| Qwen3-1.7B, reasoning student (R) | 62 (12.4%) |
| Qwen3-1.7B, untuned | 21 (4.2%) |

Distillation helped Qwen3-1.7B; no Qwen2.5-Coder or Qwen3-8B student beat its untuned base model.
Sources: `results/REPORT.md` and `distill8b/README.md`.

## Layout

| Path | Content |
|---|---|
| `status.md` | full account of runs, settings and results |
| `scripts/`, `ollama/`, `prompt_noshell.txt` | the pipeline, as it runs on gpu004 in `~/apps-train/` |
| `reports/` | gpu003 vs gpu004 comparison of the train run |
| `results/` | evaluation report and per-run results (compressed) |
| `archive/qwen3-8b-pilot/` | the earlier Qwen3-8B pilot, unchanged |
| `distill8b/` | Qwen3-8B students (QA / R / T) trained and evaluated in OpenCode with vLLM (2026-12-28) |
| `retrain-t/` | Qwen3-8B trajectory student retrained on the `tests-full` teacher data (issue #2) |
| `program.md` | standing program for the research agent that proposes and rates new ideas |
| `tests-full/` | teacher run on gpu003 in which gpt-oss-120b runs the public tests in a sandbox (2026-12-27) |

## Details

- [`status.md`](status.md): train run, settings, tool runs and the full evaluation.
- [`results/REPORT.md`](results/REPORT.md): evaluation of the 1.7B to 7B students, baselines and teacher.
- [`distill8b/README.md`](distill8b/README.md): Qwen3-8B students and why they lost to the untuned model.
- [`tests-full/README.md`](tests-full/README.md): teacher run that executes the public tests.
- [`reports/`](reports/): train-run comparison between the two GPU hosts.

Datasets are not in this repository.
