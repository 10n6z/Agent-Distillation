"""Draw the evaluation problems (agreed 2026-12-04): APPS test, filter first, then a seeded draw that is even
over the three difficulty levels. Every evaluation run uses the same problems.

    python3 scripts/sample_test.py          # EVAL/raw/test -> EVAL/pool (all usable) -> EVAL/problems (the draw)

Filter, as for the train split: the tests parse and are non-empty (prepare_problems.py), and one of the first
5 APPS reference solutions passes every test under our grader (evaluate.py; call-based ones through as_program).
"""
import json, random, shutil, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from evaluate import as_program, evaluate
from settings import EVAL, HERE

RAW_TEST, POOL, OUT = EVAL / "raw" / "test", EVAL / "pool", EVAL / "problems"
# 500 problems, even over the levels, drawn in this order (user, 2026-12-04). Only 269 competition problems pass
# the filter (690 of the 1,000 have no reference solution at all), so 1,000 even problems were not possible.
QUOTA = {"introductory": 167, "interview": 167, "competition": 166}
SEED, REFERENCES = 42, 5


def reference_passes(pdir):
    refs = json.loads((pdir / "tests" / "solutions.json").read_text())
    meta = json.loads((pdir / "tests" / "metadata.json").read_text())
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "ref.py"
        for code in refs[:REFERENCES]:
            f.write_text(as_program(code, meta["fn_name"]) if meta["fn_name"] else code)
            if evaluate(pdir, solution=f)["status"] == "resolved":
                return pdir.name, meta["difficulty"], True, len(refs)
    return pdir.name, meta["difficulty"], False, len(refs)


def main():
    if OUT.exists():
        sys.exit(f"{OUT} exists; refusing to draw again")
    if not POOL.exists():
        subprocess.run([sys.executable, HERE / "prepare_problems.py", RAW_TEST, "--all", "--out", POOL], check=True)
    checked = POOL / "validation.json"
    if not checked.exists():
        with ProcessPoolExecutor(100) as ex:
            rows = list(ex.map(reference_passes, sorted(POOL.glob("test_*"))))
        checked.write_text(json.dumps(rows))
    rows = json.loads(checked.read_text())
    rng, picked = random.Random(SEED), []
    for diff, n in QUOTA.items():
        ok = sorted(name for name, d, passed, _ in rows if d == diff and passed)
        picked += rng.sample(ok, n)
    for name in sorted(picked):
        shutil.copytree(POOL / name, OUT / name)
    meta = {name: (d, passed, nrefs) for name, d, passed, nrefs in rows}
    prep = json.loads((POOL / "selection.json").read_text())
    sel = {"dataset": str(RAW_TEST), "split": "test", "seed": SEED, "quota": QUOTA,
           "filter": f"{prep['filter']}; one of the first {REFERENCES} reference solutions passes evaluate.py",
           "raw_problems": len(prep["problems"]) + len(prep["skipped"]),
           "pool": {d: {"usable_tests": sum(v[0] == d for v in meta.values()),
                        "reference_passes": sum(v[0] == d and v[1] for v in meta.values())} for d in QUOTA},
           "skipped": prep["skipped"] + [{"problem_id": int(n.split("_")[1]), "reason":
                                          "no reference solution" if not v[2] else "no reference passes the grader"}
                                         for n, v in sorted(meta.items()) if not v[1]],
           "problems": [{"dir": n, "problem_id": int(n.split("_")[1]), "difficulty": meta[n][0]} for n in sorted(picked)]}
    (OUT / "selection.json").write_text(json.dumps(sel, indent=2))
    print(json.dumps({k: sel[k] for k in ("raw_problems", "pool", "quota")}), "->", len(picked), "problems in", OUT)


if __name__ == "__main__":
    main()
