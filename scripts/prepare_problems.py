"""Sample N random APPS test problems (or take all with --all) and split each into an agent-visible part and a hidden part.

Source: the Hugging Face codeparrot/apps test.jsonl, or a split folder of the original APPS release
(raw_dataset/APPS/test with NNNN/{question.txt,input_output.json,solutions.json,metadata.json}).
  python3 scripts/prepare_problems.py raw_dataset/APPS/test --all --out full/problems

Layout per problem:
  problems/<problem_id>/question/question.txt   <- agent workspace (run opencode here)
  problems/<problem_id>/tests/input_output.json <- hidden: official APPS tests
  problems/<problem_id>/tests/solutions.json    <- hidden: reference solutions
  problems/<problem_id>/tests/metadata.json     <- hidden: difficulty, url, fn_name, starter_code
"""
import argparse, json, random, sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("source", help="test.jsonl or an APPS split folder such as raw_dataset/APPS/test")
ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "full" / "problems"))
ap.add_argument("--n", type=int, default=10)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--revision", help="dataset revision (required for a .jsonl source)")
ap.add_argument("--all", action="store_true", help="take every usable problem instead of sampling --n")
ap.add_argument("--append", action="store_true",
                help="add N more problems to an existing --out, excluding problems already there")
ap.add_argument("--reason", default="", help="why this batch was added (stored in selection.json)")
a = ap.parse_args()
# apps-train: the split (and the folder prefix) comes from the source folder name, e.g. raw/train -> train_XXXX
SPLIT = Path(a.source).name if Path(a.source).is_dir() else "test"

def read_split_dir(d):
    """Rows in the same shape as the codeparrot jsonl, from the original APPS folder layout."""
    rows = []
    for p in sorted(Path(d).iterdir()):
        if not p.name.isdigit():
            continue
        md = json.loads((p / "metadata.json").read_text())
        rd = lambda f: (p / f).read_text() if (p / f).exists() else ""
        rows.append({"id": int(p.name), "question": rd("question.txt"), "solutions": rd("solutions.json"),
                     "input_output": rd("input_output.json"), "difficulty": md.get("difficulty"),
                     "url": md.get("url"), "starter_code": rd("starter_code.py")})
    return rows

src = Path(a.source)
if src.is_dir():
    rows = read_split_dir(src)
else:
    if not a.revision:
        ap.error("--revision is required for a .jsonl source")
    rows = [json.loads(l) for l in open(src)]
def usable_io(r):
    try:
        return json.loads(r["input_output"])
    except Exception:
        return {}


# apps-train: call-based problems where no APPS reference solution passes evaluate.py (checked 2026-11-28 with
# as_program() over every reference), so the tests or the task cannot be trusted.
DROPPED = {
    151: "references print extra output", 2754: "references print extra output", 3001: "references print extra output",
    1673: "corrupt test input (empty matrix rows)", 1674: "expected output disagrees with 31 of 40 references",
    3147: "only reference needs numpy", 3561: "references exceed Python's int-to-str digit limit",
    4499: "references exceed Python's int-to-str digit limit", 3841: "integer dict keys lost in JSON tests",
    4077: "integer dict keys lost in JSON tests", 4120: "integer dict keys lost in JSON tests",
    4998: "needs CodeWars' preloaded WORD_LIST",
    4493: "a reference exceeds Python's int-to-str digit limit",  # scan of every problem, up to 5 references each
}


def usable(r):
    io = usable_io(r)
    if not io:
        return False
    # apps-train: call-based problems (fn_name) are kept; the prompt shows their starter code.
    if SPLIT == "train" and r["id"] in DROPPED:
        return False
    return bool(io.get("inputs")) and len(io["inputs"]) == len(io.get("outputs", []))

out = Path(a.out)
existing = {int(d.name.split("_")[1]) for d in out.glob(f"{SPLIT}_*")} if out.exists() else set()
if existing and not a.append:
    sys.exit(f"{out} is not empty; refusing to overwrite (use --append to add problems)")
pool = [r for r in rows if usable(r) and r["id"] not in existing]
picked = sorted(pool if a.all else random.Random(a.seed).sample(pool, a.n), key=lambda r: r["id"])
for r in picked:
    io = json.loads(r["input_output"])
    pdir = out / f"{SPLIT}_{r['id']:04d}"
    (pdir / "question").mkdir(parents=True)
    (pdir / "tests").mkdir()
    (pdir / "question" / "question.txt").write_text(r["question"])
    (pdir / "tests" / "input_output.json").write_text(json.dumps(io))
    sols = json.loads(r["solutions"]) if r["solutions"] else []
    (pdir / "tests" / "solutions.json").write_text(json.dumps(sols))
    meta = {"problem_id": r["id"], "split": SPLIT, "difficulty": r["difficulty"], "url": r["url"],
            "fn_name": io.get("fn_name"), "starter_code": r["starter_code"], "num_tests": len(io["inputs"])}
    (pdir / "tests" / "metadata.json").write_text(json.dumps(meta, indent=2))

skipped = [{"problem_id": r["id"], "reason": DROPPED[r["id"]] if SPLIT == "train" and r["id"] in DROPPED else "bad or empty tests"}
           for r in rows if not usable(r) and r["id"] not in existing]
batch = {"seed": None if a.all else a.seed, "all": a.all, "pool_size": len(pool), "reason": a.reason, "skipped": skipped,
         "filter": "input_output parses, non-empty inputs, len(inputs)==len(outputs), not already selected",
         "problems": [{"dir": f"{SPLIT}_{r['id']:04d}", "problem_id": r["id"], "difficulty": r["difficulty"]}
                      for r in picked]}
sel = out / "selection.json"
if a.append:
    manifest = json.loads(sel.read_text())
    manifest.setdefault("additional_batches", []).append(batch)
else:
    manifest = {"dataset": str(src) if src.is_dir() else "codeparrot/apps", "revision": a.revision,
                "split": SPLIT, **batch}
sel.write_text(json.dumps(manifest, indent=2))
print(f"wrote {len(picked)} problems to {out}; skipped {len(skipped)}")
