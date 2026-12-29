# retrain-t: Qwen3-8B trajectory student retrained on the tests-full teacher data

Date: 2026-12-28 to RESULT_DATE. Work folder: gpu004 `/gpt-lab/long/retrain-t`. Issue #2.

Question: does the trajectory (T) student get better when its training sessions are the gpu003 `tests-full` teacher
sessions, in which gpt-oss-120b almost always runs the public tests? Only the data changes; recipe, harness and
grader are those of `distill8b/`.

## Result

RESULT_PENDING

## Data

| | Earlier T (`distill8b`) | New T (`tests-full`) |
|---|---|---|
| Source | round-2 SFT files (colleague's run) | `tests-full` passing sessions (gpu003) |
| Records / distinct problems | 4,774 / 2,444 | 3,989 / 3,989 |
| Intro / interview / competition records | 2,701 / 1,871 / 202 | 2,201 / 1,554 / 234 |
| Records that ran the public tests | 4,741 | 3,970 |
| Median assistant turns / tool calls per record | 3 / 2 | 3 / 2 |
| Median reasoning characters per record | 1,245 | 1,367 |
| Problems in both sets | 2,384 | 2,384 |

The new set has one session per problem and more distinct problems, but its reasoning is as short as before: the
teacher's thinking style is the same.

`scripts/check_data.py` compared every record with the earlier T data: system prompt, user message (problem text
cut out) and tool list are the same, so the `distill8b` evaluation harness matches the new training data.

## Setup

- Student: Qwen3-8B, revision `b968826d9c46dd6066d109eabc6255188de91218`, LoRA, with the `distill8b` T recipe
  (`configs/qwen3-8b_trajectory.yaml`): r = 64, alpha = 128, all linear layers, LR 1e-4, 2 epochs, batch 1 ×
  grad-accum 16, max length 32,768, assistant turns supervised including reasoning, tool outputs masked, seed 42.
  The only change: one record of 37,129 tokens is longer than the maximum length and was skipped (`oversize_policy:
  skip`; the earlier data had none). 3,988 examples, 500 optimizer steps, mean train loss 0.608 (earlier T: 4,774
  examples, 598 steps, 0.720). 6.1 h on one L40S.
- Evaluation: the `distill8b` harness, copied into its own folder with its own docker network, proxy and ports
  (`scripts/setup_harness.sh`): OpenCode 1.19.6 in one Docker container per session, tools read / write / edit /
  bash, no wall clock or step limit, context 65,536 (YaRN), compaction off, vLLM 0.36.0 at temperature 0 and seed 42
  behind the shim that renders the training chat template, thinking on. The adapter is served under the same model
  name as the earlier T student, so every request is rendered the same way. 12 sessions per L40S: GPU 3 alone for
  the first 59 sessions, then all 4 GPUs of gpu004 once the other experiments had stopped (`scripts/widen_t.sh`, as
  the earlier T evaluation was widened; sessions in flight were rerun from the start, finished ones kept).
- Grading: strict, public + hidden tests, `evaluate.py` via `grade500.py`, on the same 500 APPS test problems.
  Paired exact McNemar against untuned Qwen3-8B and against the earlier T student (`analysis/report_stats.py`).

## Files

| Path | What |
|---|---|
| `results/grades.jsonl`, `results/report_stats.json` | Per-problem verdicts and the numbers in this report |
| `training/` | `training_result.json`, `trainer_state.json`, `preflight.json` |
| `configs/qwen3-8b_trajectory.yaml` | Training recipe |
| `scripts/` | Harness setup, training, serving, evaluation and the unattended finish chain (`finish_t.sh`) |
| `analysis/` | Data and report statistics |

Not included: the training code, shim, session runner, workspace builder and judge (they live on the hosts, as for
`distill8b`), and the training data. The LoRA adapter and session transcripts stay on gpu004.
