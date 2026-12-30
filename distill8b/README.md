# Qwen3-8B students distilled from gpt-oss-120b, evaluated in OpenCode on 500 APPS test problems

Date: 2026-12-28. Work folder: gpu004 `/gpt-lab/long/distill8b`.

## Result

No distilled student reached the goal (≥ 50% strict pass@1 and better than untuned Qwen3-8B). The untuned model
scored 49.0%. The best student, trajectory distillation, scored 42.8%, and it is significantly worse than the
untuned model on the same problems (exact McNemar p = 0.005).

| Run | Resolved | Intro (167) | Interview (167) | Competition (166) |
|---|---|---|---|---|
| Qwen3-8B, untuned, thinking on | **245 (49.0%)** | 117 (70.1%) | 83 (49.7%) | 45 (27.1%) |
| Trajectory student (T), thinking on | 214 (42.8%) | 112 (67.1%) | 66 (39.5%) | 36 (21.7%) |
| Reasoning student (R), thinking on | 150 (30.0%) | 86 (51.5%) | 45 (26.9%) | 19 (11.4%) |
| QA student, thinking off | 98 (19.6%) | 67 (40.1%) | 27 (16.2%) | 4 (2.4%) |

Paired against the untuned model (same 500 problems):

| Student | Solved only by untuned | Solved only by student | Exact McNemar p |
|---|---|---|---|
| T | 73 | 42 | 0.005 |
| R | 123 | 28 | 2e-15 |
| QA | 158 | 11 | 2e-34 |

How the sessions ended:

| Run | Resolved | Wrong | No solution | Solution came from (tool / chat / none) | Correct when it answered | Sessions that ran `run_tests.py` |
|---|---|---|---|---|---|---|
| Untuned | 245 | 72 | 183 | 316 / 1 / 183 | 77% | 294 |
| T | 214 | 175 | 111 | 388 / 1 / 111 | 55% | 389 |
| R | 150 | 264 | 86 | 2 / 412 / 86 | 36% | 0 |
| QA | 98 | 402 | 0 | 2 / 498 / 0 | 20% | 0 |

"Chat" means the session wrote no `solution.py` and was graded on the last code block of its final reply.

## Why fine-tuning made the model worse

1. **QA and R answer without tools.** Their training targets are one reply with code. In OpenCode they never write
   `solution.py` and never run the public tests (0 of 500 sessions). The untuned model ran the public tests in 294
   sessions and fixed its code until they passed; that is why its answers are correct 77% of the time.
2. **QA runs with thinking off.** Qwen3-8B loses more than half its coding accuracy without thinking (LiveCodeBench
   v5: 57.5 thinking vs 22.8 non-thinking, Qwen3 technical report). The QA format has no reasoning to train on.
3. **R learns the teacher's reasoning as plain text.** The target is gpt-oss's terse "Reasoning: ..." text followed
   by code. The student writes longer turns (median 802 generated tokens per turn vs 293 untuned) and 86 sessions
   ran out of room while thinking.
4. **T keeps the test-and-fix loop but thinks less.** Median 134 generated tokens per turn vs 293 for the untuned
   model. It runs the tests more often (389 sessions) and gives up less often (111 vs 183 without a solution), but
   its solutions are wrong more often (55% vs 77% correct when it answered). The drop is largest on interview
   problems (−10 points).
5. **Small data against a strong base.** About 4.7k examples, trained with LoRA, pull the model away from the
   reasoning Qwen trained with large-scale RL. Published work reports the same effect (MoTCoder: plain SFT 32.2 →
   27.7). Points 3–5 are interpretation that fits the numbers; they were not tested directly.

## Setup

Student: Qwen3-8B (BF16, Hugging Face `Qwen/Qwen3-8B`, revision `b968826d9c46dd6066d109eabc6255188de91218`).

Training data: round-2 SFT files from gpt-oss-120b in OpenCode with bash and public tests (built by a colleague):

| Format | Examples | Optimizer steps | Mean train loss | Supervised |
|---|---|---|---|---|
| QA | 4,774 | 598 | 0.381 | final code, empty think |
| R | 4,669 | 584 | 0.824 | reasoning text + code |
| T | 4,774 | 598 | 0.720 | assistant turns incl. reasoning; tool outputs masked |

SFT: LoRA r = 64, alpha = 128, all linear layers, LR 1e-4, 2 epochs, batch 1 × grad-accum 16, max length 32,768,
no packing, assistant-only loss, seed 42, one L40S per format.

Harness (same as the training data):
- One Docker container per session, OpenCode 1.19.6, tools read / write / edit / bash.
- Workspace holds `problem.md`, `run_tests.py` and public tests. Hidden tests never enter the workspace.
- One session per problem, no wall clock and no step limit.
- Context 65,536 tokens (YaRN factor 2 from 32,768). Automatic compaction off.
- Serving: vLLM 0.36.0, data-parallel over 4 L40S, LoRA adapters by name, temperature 0, seed 42, behind a shim that
  renders the training chat template. Batching makes runs not byte-reproducible.

Grading: strict, all tests (public + hidden), with `evaluate.py`, the grader of the 17 earlier runs. Sessions without
`solution.py` are graded on the last code block of their final reply and counted as "chat". Re-grading 15 old
teacher solutions with this path gave the same 15 verdicts.

Test problems: 500 APPS test problems (167 intro, 167 interview, 166 competition). None matches a training problem
exactly; one has token overlap ≥ 0.5 with a training problem. Every problem has hidden tests.

## Running notes

- The first baseline run used OpenCode's automatic compaction. After 5.5 h it had 90 of 500 done: sessions looped
  through think → compact cycles. It was stopped and restarted from zero with compaction off (kept as
  `eval/runs/base-compaction-on-aborted`, not graded).
- OpenCode sends a tool-less request at session start to make a session title. The shim renders it with thinking
  off; at temperature 0 it often repeats until the context is full (some ran over 2 h). Titles never enter the
  conversation, so they do not affect scores, but they took GPU time and KV cache. No cap was applied.
- Session time (median / max): untuned 58 min / 11.7 h; T 58 min / 18.1 h; R 46 s / 1.7 h; QA 11 s / 1.3 h.
- No session was stopped; all 500 sessions of every run ended on their own.

## Track B: a new teacher dataset that runs the public tests (gpu003)

gpt-oss-120b (`#medium`, temperature 0, seed 42, context 32,768) in the same harness, sandboxed, on 4,431 APPS
train problems:

| Outcome on hidden tests | Sessions |
|---|---|
| pass | 4,003 (90.3%) |
| wrong | 281 |
| no solution | 91 |
| error | 42 |
| timeout | 14 |

No session tampered with the tests. SFT sets built from the passing sessions: trajectory 3,989 (3,970 of them ran
the tests), QA 3,989, reasoning 3,932. The trajectory set trains the `retrain-t/` student (Next options, item 2);
QA and reasoning are not yet used for training.

## Next options

1. **Self-distillation (rejection sampling).** Run untuned Qwen3-8B on APPS train in OpenCode and fine-tune on its
   own sessions that pass the hidden tests. It keeps its own reasoning style and test-and-fix loop, the two things
   that make the untuned model strong.
2. **Retrain T on the Track B data.** 3,989 sessions in which the teacher almost always runs the tests. Still the
   teacher's short thinking style, so the gain is uncertain. Done: no gain (202/500, 40.4%); see
   [`retrain-t/README.md`](../retrain-t/README.md).
3. **RL on the untuned model.** Reward: passing the tests, inside OpenCode. Likely the largest gain and the most work.

## Files

| Path | What |
|---|---|
| `results/{base,qa,r,t}/grades.jsonl`, `grades_summary.json` | Per-problem verdicts and summaries |
| `results/report_stats.json` | Numbers in this report (from `analysis/report_stats.py`) |
| `training/{qa,reasoning,trajectory}/` | `training_result.json`, `trainer_state.json`, `preflight.json` |
| `configs/qwen3-8b_*.yaml`, `cfg/opencode.json` | Training recipes and the OpenCode config used in evaluation |
| `scripts/` | Serving, evaluation and grading chain |
| `analysis/` | Monitoring and analysis helpers |

Not included: the training code (`train.py`, `src/`), the shim, the session runner, the workspace builder, the judge
and the prompts, which come from a colleague's harness and training code, and the training data. LoRA adapters
(4.6 GB each) and session transcripts stay on gpu004.
