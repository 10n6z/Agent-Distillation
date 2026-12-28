#!/usr/bin/env python3
"""Our 500 APPS test problems (/gpt-lab/long/apps-eval/problems, the set of the 17 earlier runs) in the format of
prep_eval.py: prepared500/problems.jsonl (public tests only) + hidden_tests.jsonl (all tests) + summary.json.

Unlike prep_eval.py nothing is dropped, so results stay comparable with the earlier runs. Instead every problem is
flagged: weak_verification (all tests public), overlap with APPS train (13-gram fraction, as prep_apps.py), image.
Tests come from our own input_output.json (what the earlier runs were graded on); the question must equal the raw
APPS test row of the same id.

  python -I scripts/make_eval500.py --raw-dir <dir with train.jsonl, test.jsonl> --ours <problems dir> --out-dir prepared500
"""
from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prep_apps import IMAGE_RE, build_tests, exact_key, ngram_hashes, parse_io, pick_public  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", type=Path, required=True)
ap.add_argument("--ours", type=Path, required=True)
ap.add_argument("--out-dir", type=Path, required=True)
ap.add_argument("--public-max-bytes", type=int, default=16_000)
a = ap.parse_args()
a.out_dir.mkdir(parents=True, exist_ok=True)

raw = {int(r["id"]): r for r in map(json.loads, (a.raw_dir / "test.jsonl").open())}
tr_ng, tr_ex = set(), set()
for line in (a.raw_dir / "train.jsonl").open():
    q = json.loads(line)["question"]
    tr_ng |= ngram_hashes(q); tr_ex.add(exact_key(q))

ids = sorted(int(d.name.split("_")[1]) for d in a.ours.glob("test_*"))
assert len(ids) == 500, len(ids)
c = Counter()
with (a.out_dir / "problems.jsonl").open("w") as fp, (a.out_dir / "hidden_tests.jsonl").open("w") as fh:
    for pid in ids:
        d, r = a.ours / f"test_{pid:04d}", raw[pid]
        q = (d / "question/question.txt").read_text()
        assert q.strip() == r["question"].strip(), f"question differs: {pid}"
        ours_io = (d / "tests/input_output.json").read_text()
        io, reason = parse_io(ours_io)
        assert reason is None, (pid, reason)
        assert json.loads(ours_io) == json.loads(r["input_output"]), f"tests differ: {pid}"
        mode, tests = build_tests(io)
        pub = pick_public(tests, a.public_max_bytes)
        g = ngram_hashes(q)
        overlap = round(len(g & tr_ng) / len(g), 3) if g else 0.0
        flags = {"weak_verification": len(tests) == len(pub), "train_overlap": overlap,
                 "train_exact": exact_key(q) in tr_ex, "has_image": bool(IMAGE_RE.search(q))}
        c[r["difficulty"]] += 1; c[mode] += 1
        c["weak"] += flags["weak_verification"]; c["overlap>=0.5"] += overlap >= 0.5
        c["train_exact"] += flags["train_exact"]; c["image"] += flags["has_image"]
        fp.write(json.dumps({"problem_id": pid, "difficulty": r["difficulty"], "url": r["url"],
            "source": urlparse(r["url"]).netloc.replace("www.", ""), "mode": mode,
            "fn_name": io.get("fn_name"), "starter_code": r["starter_code"] or "", "question": r["question"],
            "public_tests": [tests[i] for i in pub], "n_tests": len(tests),
            "n_hidden_unseen": len(tests) - len(pub), "in_prev_dataset": False, **flags}, ensure_ascii=False) + "\n")
        fh.write(json.dumps({"problem_id": pid, "mode": mode, "fn_name": io.get("fn_name"),
            "public_idx": pub, "tests": tests}, ensure_ascii=False) + "\n")
(a.out_dir / "summary.json").write_text(json.dumps({"n": len(ids), "counts": dict(c), "source": str(a.ours)}, indent=2))
print(json.dumps(dict(c), indent=1))
