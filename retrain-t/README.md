# retrain-t: Qwen3-8B trajectory student retrained on the tests-full teacher data

Date: 2026-12-28 to 2026-12-30. Work folder: gpu004 `/gpt-lab/long/retrain-t`. Issue #2.

Question: does the trajectory (T) student get better when its training sessions are the gpu003 `tests-full` teacher
sessions, in which gpt-oss-120b almost always runs the public tests? Only the data changes; recipe, harness and
grader are those of `distill8b/`.

## Result

No gain. The new T student solves 202 of 500 (40.4%): significantly worse than untuned Qwen3-8B (245, 49.0%;
exact McNemar p = 0.0001) and not significantly different from the earlier T student (214, 42.8%; p = 0.25). Data in
which the teacher almost always runs the public tests did not close the gap to the untuned model.

| Run | Resolved | Intro (167) | Interview (167) | Competition (166) |
|---|---|---|---|---|
| Qwen3-8B, untuned, thinking on | **245 (49.0%)** | 117 (70.1%) | 83 (49.7%) | 45 (27.1%) |
| Earlier T student (`distill8b`), thinking on | 214 (42.8%) | 112 (67.1%) | 66 (39.5%) | 36 (21.7%) |
| New T student (`tests-full` data), thinking on | 202 (40.4%) | 108 (64.7%) | 67 (40.1%) | 27 (16.3%) |

Paired on the same 500 problems:

| Comparison | Solved only by the reference | Solved only by the new T student | Exact McNemar p |
|---|---|---|---|
| vs untuned | 83 | 40 | 0.0001 |
| vs earlier T | 51 | 39 | 0.25 |

How the sessions ended:

| Run | Resolved | Wrong | No solution | Solution came from (tool / chat / none) | Correct when it answered | Sessions that ran `run_tests.py` | Median generated tokens per turn | Session time median / max |
|---|---|---|---|---|---|---|---|---|
| Untuned | 245 | 72 | 183 | 316 / 1 / 183 | 77% | 294 | 293 | 58 min / 11.7 h |
| Earlier T | 214 | 175 | 111 | 388 / 1 / 111 | 55% | 389 | 134 | 58 min / 18.1 h |
| New T | 202 | 177 | 121 | 377 / 2 / 121 | 53% | 377 | 63 | 87 min / 22.9 h |

What changed with the new data: the student still runs the public tests in most sessions (377 of 500), as the
earlier T student did, so test use was not what it lacked. It thinks even less per turn (median 63 generated tokens
vs 134 for the earlier T student and 293 untuned), and its answers are correct about as rarely (53% vs 55%, untuned
77%). The losses are on competition problems (27 vs 36 earlier T, 45 untuned). This fits the reading in
`distill8b/README.md`: training on the teacher's short reasoning pulls the student away from the longer reasoning
of the RL-trained base model, and more test-running in the data does not make up for it. That is interpretation; it
was not tested directly.

The shim numbers of the new run also count the requests of the sessions that were stopped when the evaluation was
moved from one GPU to four (see Setup) and then rerun.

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
| `results/grades.jsonl`, `results/grades_summary.json` | Per-problem verdicts and their summary |
| `results/report_stats.json` | Numbers in this report (from `analysis/report_stats.py`; also covers untuned and earlier T) |
| `training/` | `training_result.json`, `trainer_state.json`, `preflight.json` |
| `configs/qwen3-8b_trajectory.yaml` | Training recipe |
| `scripts/` | Harness setup, training, serving, evaluation and the unattended finish chain (`finish_t.sh`) |
| `analysis/` | Data and report statistics |

Not included: the training code, shim, session runner, workspace builder and judge (they live on the hosts, as for
`distill8b`), and the training data. The LoRA adapter and session transcripts stay on gpu004.
