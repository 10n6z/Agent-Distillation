"""Sample N random APPS test problems and split each into an agent-visible part and a hidden part.

Layout per problem:
  problems/<problem_id>/question/question.txt   <- agent workspace (run opencode here)
  problems/<problem_id>/tests/input_output.json <- hidden: official APPS tests
  problems/<problem_id>/tests/solutions.json    <- hidden: reference solutions
  problems/<problem_id>/tests/metadata.json     <- hidden: difficulty, url, fn_name, starter_code
"""
import argparse, json, random, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("test_jsonl")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "problems"))
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--revision", required=True)
ap.add_argument("--append", action="store_true",
                help="add N more problems to an existing --out, excluding problems already there")
ap.add_argument("--reason", default="", help="why this batch was added (stored in selection.json)")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.test_jsonl)]
def usable(r):
    try:
        io = json.loads(r["input_output"])
    except Exception:
        return False
    # Call-based problems (fn_name) need a function signature the agent never sees; keep stdin/stdout only.
    return bool(io.get("inputs")) and len(io["inputs"]) == len(io.get("outputs", [])) and not io.get("fn_name")

out = Path(a.out)
existing = {int(d.name[5:]) for d in out.glob("test_*")} if out.exists() else set()
if existing and not a.append:
    sys.exit(f"{out} is not empty; refusing to overwrite (use --append to add problems)")
pool = [r for r in rows if usable(r) and r["id"] not in existing]
picked = sorted(random.Random(a.seed).sample(pool, a.n), key=lambda r: r["id"])
for r in picked:
    io = json.loads(r["input_output"])
    pdir = out / f"test_{r['id']:04d}"
    (pdir / "question").mkdir(parents=True)
    (pdir / "tests").mkdir()
    (pdir / "question" / "question.txt").write_text(r["question"])
    (pdir / "tests" / "input_output.json").write_text(json.dumps(io))
    sols = json.loads(r["solutions"]) if r["solutions"] else []
    (pdir / "tests" / "solutions.json").write_text(json.dumps(sols))
    meta = {"problem_id": r["id"], "split": "test", "difficulty": r["difficulty"], "url": r["url"],
            "fn_name": io.get("fn_name"), "starter_code": r["starter_code"], "num_tests": len(io["inputs"])}
    (pdir / "tests" / "metadata.json").write_text(json.dumps(meta, indent=2))

batch = {"seed": a.seed, "pool_size": len(pool), "reason": a.reason,
         "filter": "input_output parses, non-empty inputs, len(inputs)==len(outputs), no fn_name, not already selected",
         "problems": [{"dir": f"test_{r['id']:04d}", "problem_id": r["id"], "difficulty": r["difficulty"]}
                      for r in picked]}
sel = out / "selection.json"
if a.append:
    manifest = json.loads(sel.read_text())
    manifest.setdefault("additional_batches", []).append(batch)
else:
    manifest = {"dataset": "codeparrot/apps", "revision": a.revision, "split": "test", **batch}
sel.write_text(json.dumps(manifest, indent=2))
print(json.dumps(batch, indent=2))
