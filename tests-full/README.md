# tests-full: gpt-oss-120b teacher run that runs the public tests (gpu003, 2026-12-25 to 2026-12-27)

gpt-oss-120b (`#medium`, temperature 0, seed 42, context 32,768, Ollama 0.40.16) in OpenCode 1.19.6 with tools
read / write / edit / bash, one sandboxed session per problem (`scripts/sandbox_teacher.sh`, unshare), on 4,431 APPS
train problems. The workspace holds `problem.md`, `run_tests.py` and the public tests; hidden tests stay outside.
No time or step limit. Two Ollama servers × 4 slots (`scripts/servers.sh`).

| Outcome on hidden tests | Sessions |
|---|---|
| pass | 4,003 (90.3%) |
| wrong | 281 |
| no solution | 91 |
| error | 42 |
| timeout | 14 |

No session tampered with the tests. SFT sets built from passing sessions: trajectory 3,989 (3,970 ran the tests),
QA 3,989, reasoning 3,932. The datasets are not in this repository.

| Path | What |
|---|---|
| `results/run_config.json` | settings and file hashes of the run |
| `results/verify_summary.json`, `results/post.log` | hidden-test verification and SFT build |
| `scripts/` | servers, sandbox, model file and post-processing written for this run |
| `configs/` | Modelfile and the problem id list |

Not included: the runner, workspace builder, judge and SFT builders, which come from a colleague's harness.
