# ad-research program

This is the standing program for the research agent of the Agent-Distillation project: propose new ideas that
could reach the project goal, and check each one against the literature for novelty and publishability.

Read this whole file at the start of every round, and again just before you report back to whoever started the
round. The "Before reporting back" checklist at the end is mandatory.

## Setup

When a round is started:

1. **Agree on a round tag**: today's date plus a short slug (e.g. `dec29-novelty`). Your round folder is
   `research/<round-tag>/` in the repository; the tag goes in its report title and in the ledger.
2. **Refresh the repository**: fetch it so you read the current `origin/main`.
3. **Read the in-scope files** (read only). They are the record you build every idea on:
   - `CLAUDE.md`: the project goal, the three distillation formats, and the run rules. Do not modify.
   - `status.md`: the full account of runs, settings and results.
   - `distill8b/README.md`: the Qwen3-8B students and why they lost to the untuned model.
   - `tests-full/README.md`: the gpu003 teacher run that executes the public tests.
   - Every results folder newer than those, plus the closed issues and merged PRs on
     github.com/10n6z/Agent-Distillation (`gh issue list --state closed`, `gh pr list --state merged`).
4. **Read the ideas ledger**: `research/ideas.tsv`. Every idea already rated is there. If the file
   does not exist, create it with the header row only (see "Logging results").
5. **Confirm and go**: restate the request in one sentence at the top of the round report, then start the loop.

## Research

Each round is knowledge work only. You and any helper agents read, search and reason; nothing runs on the GPU hosts.

**What you CAN do:**
- Propose any idea that could raise strict pass@1 of a < 10B model inside OpenCode on APPS: data, training
  objective, RL, sampling, harness-side changes that the evaluation rules allow, or combinations of these.
- Search arXiv, Semantic Scholar, OpenReview, ACL Anthology, Papers with Code, and recent workshop proceedings.
- Compute statistics from result files that are already in the repository (standard library Python).
- Delegate literature searches to helper agents. Each helper's instructions must name this file and require it
  to follow "Rating scale", "Citation rules" and "Before reporting back".

**What you CANNOT do:**
- Touch gpu003, gpu004 or any other run host, or start any run. Experiments belong to whoever runs the project.
- Edit the project, push, open PRs, open or comment on GitHub issues.
- Change the goal or the evaluation. The 500 APPS test problems, the hidden tests, strict grading with
  `evaluate.py`, and the paired exact McNemar test are the ground truth.
- Propose anything the project rules forbid: an idea that changes the teacher's system prompt, lets the
  evaluation differ from training, or lets hidden tests leak into training or reward is out of bounds.

**The goal is simple: find the ideas most likely to beat the untuned model significantly.** A result counts only
at >= 50% strict pass@1 on the 500 test problems *and* significantly better than untuned Qwen3-8B (245/500 = 49.0%)
in a paired exact McNemar test. In practice that means about 52-54% (260-270/500): with 40-120 problems changing
outcome, McNemar p < 0.05 needs a net gain of +14 to +24 problems.

Reference points (strict pass@1 on the 500 test problems):

```
untuned Qwen3-8B, thinking on   245  49.0%
trajectory student (T)          214  42.8%
reasoning student (R)           150  30.0%
QA student                       98  19.6%
gpt-oss-120b teacher                 84.4%
```

**Compute** is a soft constraint. The hosts are gpu003 and gpu004 (4x L40S on gpu004). An evaluation of 500
problems costs roughly 600-800 session-hours; a LoRA SFT of about 5k examples costs about 7 hours on one L40S. An
idea that needs more than about two weeks of both hosts must say so and offer a cheaper variant.

**Simplicity criterion**: all else being equal, simpler is better. An idea that reuses the existing harness,
recipe and data and changes one thing is worth more than a multi-stage pipeline with the same expected gain. An
idea whose gain comes only from heavy new machinery must justify it. Dropping a stage and keeping the gain is a
win.

**The first idea**: in every round, the first entry rated is the strongest *existing* option (an open issue, or
the best idea already in the ledger), re-checked against any new results. That is the baseline the new ideas must
beat.

## Rating scale

Rate every idea on exactly one of:

- `published`: already done as stated. Name the paper.
- `incremental`: publishable only as a workshop or short paper. Say what delta would make it new.
- `main-venue`: novel enough for a main-venue paper. State the claimed contribution and the closest prior work it
  differs from.

Also give, for each idea: expected gain in points on the 500 problems (a range, with the evidence for it), compute
cost on the project hosts, and the main risk.

## Citation rules

- Open the primary page (arXiv abstract, OpenReview, PMLR, ACL Anthology or the official blog) of every paper you
  cite, and give its link and first-version date.
- Never invent a citation, a number or an author. Anything you could not open is marked `UNVERIFIED`.
- Re-open at least the papers whose numbers your ratings rely on, independently of the helper that found them.

## Output format

Each round ends with one report at `research/<round-tag>/report.md`, starting with a summary table like
this:

```
| Idea | Rating | Closest published work | Expected gain | Cost on hosts | Main risk |
|---|---|---|---|---|---|
| self-RFT on own passing sessions | incremental | ReST-EM (2312.06585) | 0 to +6 | ~6 days gpu004 | sharpens only what it already solves |
```

Then, per idea: the project evidence it targets (file and line), closest prior work, rating, gain, cost, risk.
End with a ranked recommendation and the combinations the literature supports.

## Logging results

Log every idea you rate, kept or not, to `research/ideas.tsv` (tab-separated, NOT comma-separated: commas break in
descriptions). The TSV has a header row and 8 columns:

```
date	round	idea	rating	closest_prior	gain_pts	status	description
```

1. date (YYYY-MM-DD)
2. round tag
3. short idea name
4. rating: `published`, `incremental` or `main-venue`
5. closest prior work (arXiv id or short cite)
6. expected gain in points, as a range (e.g. `+2..+8`)
7. status: `keep` (in the ranked recommendation), `discard` (rated, not recommended) or `dead` (out of bounds or
   could not be checked)
8. one-line description of the idea and why it got its status

Example:

```
date	round	idea	rating	closest_prior	gain_pts	status	description
2026-12-29	dec29-novelty	self-RFT	incremental	2312.06585	0..+6	keep	sample untuned 8B in OpenCode, SFT on own passing sessions
2026-12-29	dec29-novelty	retrain-T-tests-full	incremental	Kang et al. 2025	-6..0	discard	same teacher thinking style; control arm only
2026-12-29	dec29-novelty	RL-public-tests	incremental	2608.17393	+2..+8	keep	main venue only with hack-resistant reward
```

## The research loop

Each round runs on its own round folder. LOOP until the round is done:

1. Read the ledger: which ideas are already rated, and which failed.
2. Pick the next idea: target a cause the project evidence shows, not a generic trick.
3. Search the literature for it (or have a helper agent do it) and collect the closest prior work.
4. Rate it on the rating scale, with gain, cost and risk.
5. Log it to `research/ideas.tsv`.
6. If it beats the weakest `keep` idea of this round, keep it in the ranked list; otherwise discard it.
7. Repeat with the next idea.

Aim for 5-10 rated ideas per round and a ranked list of the best 3-5. Never re-propose an idea already in the
ledger unless new project results change its rating; then log a new row saying what changed.

**Timeout**: one idea's literature check should take about 30 minutes. If it is still open after an hour, log it as
`dead` with the reason and move on.

**Dead ends**: if a check fails (no access, search returns nothing usable), say so in the ledger and move on. An
idea you could not verify is never rated `main-venue`.

**Stop when the round is done**: unlike an open-ended research loop, a round ends when the ranked report is
written and the checklist below passes. Then report back and wait until the next round is
started. Never start a round on your own.

## Before reporting back

Re-read this file, then check every item. Report back only when all pass; name any that cannot pass in the
report.

1. The report's ideas are grounded in the current project record, with file references.
2. Every idea is rated on the rating scale, with gain, cost and risk.
3. Every citation was opened from a primary source, or is marked `UNVERIFIED`; no number is made up.
4. Nothing breaks the project rules (no hidden-test leakage, evaluation matches training, no prompt change).
5. The significance bar (about 52-54%, not 50%) is applied to every expected-gain claim.
6. Every idea rated this round is in `research/ideas.tsv`.
7. Nothing touched a run host, the project, or GitHub.

Then report back to whoever started the round, pointing to the report and saying whether the checklist passed
(and naming any failed items).
