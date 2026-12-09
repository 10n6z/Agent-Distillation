"""Self-checks of the evaluation setup.   python3 test_eval.py          (on gpu004: also checks Aidul's files)

1. What an evaluation session sends equals what the trajectory student was trained on
   (/gpt-lab/aidul/agent-distillation/data/trajectory_train.jsonl), for every training problem: the system prompt,
   the user message built from prompt_noshell.txt, and the tool list (plan 1's, which opencode sends again).
2. Code extraction from a chat reply, and the McNemar test.
"""
import json, os
from pathlib import Path

os.environ["APPS_RUN"] = "t"
import settings as s
from eval_report import baseline_of, mcnemar
from harness import chat_solution, extract_code

DATA = Path("/gpt-lab/aidul/agent-distillation/data")
TRAIN_PROBLEMS = Path.home() / "apps-train" / "full" / "problems"

if DATA.exists():
    ids = [int(l.split(",")[0]) for l in (DATA / "split_manifest.csv").read_text().splitlines()[1:]]
    plan1 = {r["problem_id"]: r for r in json.loads((TRAIN_PROBLEMS.parent / "dataset.json").read_text())}
    rows = [json.loads(l) for l in open(DATA / "trajectory_train.jsonl")]
    assert len(rows) == len(ids) == 2531
    for pid, rec in zip(ids, rows):
        q = (TRAIN_PROBLEMS / f"train_{pid:04d}" / "question" / "question.txt").read_text()
        assert rec["messages"][0] == {"role": "system", "content": s.SYSTEM}, pid
        assert rec["messages"][1]["content"] == s.make_prompt(q), pid
        assert rec["tools"] == plan1[pid]["tools"], pid
    print(f"{len(rows)} training prompts reproduced exactly")
else:
    print(f"{DATA} not here: prompt check skipped")

assert extract_code("x\n```python\na=1\n```\ntext\n```\nsample\n```\n") == "a=1\n"   # Python block wins over a later plain one
assert extract_code("```python\na\n```\n```Python\nc=3\n```") == "c=3\n"            # last Python block
assert extract_code("```\nb=2\n```") == "b=2\n" and extract_code("print(1)\n") == "print(1)\n"
import tempfile
with tempfile.TemporaryDirectory() as td:
    ws = Path(td)
    said = lambda *texts: [{"content": [{"type": "reasoning", "text": "hm"}, {"type": "text", "text": t}]} for t in texts]
    assert chat_solution(ws, said("", " ")) is None and not (ws / "solution.py").exists()      # nothing said
    assert chat_solution(ws, said("```python\nx=1\n```", "")) == "chat" and (ws / "solution.py").read_text() == "x=1\n"
    assert chat_solution(ws, said("print(2)")) == "tool" and (ws / "solution.py").read_text() == "x=1\n"  # a file wins
assert baseline_of("qa") == "baseline" and baseline_of("coder1.5b-r") == "coder1.5b-baseline"
assert all(baseline_of(r) in s.EVAL_RUNS for r in s.EVAL_RUNS if r != "teacher")
assert mcnemar(0, 0) == 1 and mcnemar(5, 5) == 1 and abs(mcnemar(10, 0) - 2 / 2 ** 10) < 1e-12
assert abs(mcnemar(1, 6) - 0.125) < 1e-12
print("ok")
