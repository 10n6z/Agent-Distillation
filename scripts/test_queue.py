"""Self-check of run.run_queue with a fake session runner: resume skips finished problems, every problem runs
once, a dead server halts the queue and its in-flight problem stays unfinished.   python3 test_queue.py"""
import json, tempfile, threading, time
from pathlib import Path

import run


class FakeServer:
    def __init__(self, i):
        self.i, self.gpus, self.dead = i, "x", False

    def alive(self):
        return not self.dead


def fake_session(ws, srv, stop, steps=None):
    time.sleep(0.01)
    if ws.name == "train_0007" and srv.i == 0 and not srv.dead:
        srv.dead = True  # the server dies while running this problem
        return None
    (ws / "session-x.json").write_text("{}")
    return {"problem": ws.name, "wall_s": 0, "returncode": 0, "session_id": "x", "wrote_file": True,
            "output_tokens": 1, "workspace_root": str(ws)}


run.run_session = fake_session
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    probs = []
    for i in range(20):
        (td / "p" / f"train_{i:04d}" / "question").mkdir(parents=True)
        (td / "p" / f"train_{i:04d}" / "question" / "question.txt").write_text("q")
        probs.append(td / "p" / f"train_{i:04d}")
    (td / "ws" / "train_0003").mkdir(parents=True)
    (td / "ws" / "train_0003" / "session-old.json").write_text("{}")  # finished before: must be skipped

    done, why = run.run_queue([FakeServer(0), FakeServer(1)], probs[:7], td / "ws", {0: 1, 1: 2})
    assert why is None and sorted(s["problem"] for s in done) == [f"train_{i:04d}" for i in range(7) if i != 3], done
    assert (td / "ws" / "train_0003" / "session-old.json").exists()

    s0 = FakeServer(0)
    done, why = run.run_queue([s0, FakeServer(1)], probs, td / "ws", {0: 1})  # only server 0: dies on train_0007
    assert why and "server 0" in why, why
    assert not any((td / "ws" / "train_0007").glob("session-*.json"))

# Tool runs: paths outside the workspace that a shell command names (build_dataset.isolation_events).
from build_dataset import outside_paths as o
assert o("python3 solution.py < in.txt > /dev/null") == []
assert o("cat ../train_0002/solution.py; ls ~ /home/long/x") == ["../train_0002/solution.py", "~", "/home/long/x"]
assert o("python3 - <<'PY'\nprint(7//2, 1 / 2, a/b)\nPY") == []
assert o("/usr/bin/python3 ./solution.py && cd ..") == [".."]
assert o("echo 1 | python3 solution.py>/tmp/out") == ["/tmp/out"]
from build_dataset import NETWORK
assert all(NETWORK.search(c) for c in ("curl -s x.org", "pip install numpy", "python3 -c 'import urllib.request'",
                                       "cat https://a.b/c"))
assert not NETWORK.search("python3 solution.py << EOF\n3\n1 2 3\nEOF")
print("ok")
