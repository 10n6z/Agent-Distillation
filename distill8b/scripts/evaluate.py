"""Grade solution.py files against the official APPS tests in tests/input_output.json.

Usage:
  python3 scripts/evaluate.py full/problems/test_0204                     # one problem
  python3 scripts/evaluate.py --all --problems full/problems --out r.json  # every problem in a folder
  python3 scripts/evaluate.py full/problems/test_0204 --solution path/to/other.py
  python3 scripts/evaluate.py --all --problems full/problems --workspace <ws dir> --out r.json

Every problem runs solution.py as a program. Call-based problems (fn_name; apps-train addition) are fed through
stdin too: each argument as one JSON value per line; stdout is parsed as one JSON value and compared with the
expected return value as APPS testing_util does.

Per-test status: pass | wrong_answer | runtime_error | timeout.
Problem status:  resolved | failed | no_solution | infra_error  (infra_error = grader broke, not the solution).
"""
import argparse, json, math, resource, subprocess, sys, tempfile, time, traceback
from pathlib import Path

def as_text(x):
    # APPS stores stdin/stdout as a string, or occasionally as a list of lines.
    return "\n".join(map(str, x)) if isinstance(x, list) else str(x)


def outputs_match(got, expected):
    # shortcut: approximates APPS testing_util stdio checks (token match, then float tolerance);
    # vendor hendrycks/apps testing_util.py if exact APPS parity is needed.
    g, e = got.split(), expected.split()
    if g == e:
        return True
    if len(g) != len(e):
        return False
    try:
        return all(math.isclose(float(a), float(b), rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(g, e))
    except ValueError:
        return False


# For grading APPS reference solutions of call-based problems, which are bare functions: the import header APPS
# testing_util gives them (minus numpy), then a main that reads JSON-line arguments and prints the JSON result.
REFERENCE_HEADER = """import sys, time, itertools, collections, math, fractions, random, heapq
from itertools import accumulate, product, permutations, combinations
from collections import Counter, OrderedDict, deque, defaultdict, ChainMap
from functools import lru_cache
from math import sqrt, sin, cos, tan, ceil, fabs, floor, gcd, exp, log, log2
from typing import *
from heapq import *
"""


def as_program(code, fn_name):
    """A call-based reference solution as a program following the prompt's JSON-lines rule."""
    return REFERENCE_HEADER + code + f"""

if __name__ == "__main__":
    import json as _json, sys as _sys
    _args = [_json.loads(_l) for _l in _sys.stdin.read().splitlines() if _l.strip()]
    _f = getattr(Solution(), {fn_name!r}) if {fn_name!r} not in globals() and "Solution" in globals() else globals()[{fn_name!r}]
    print(_json.dumps(_f(*_args)))
"""


def json_matches(stdout, expected):
    try:
        return values_match(json.loads(stdout), expected)
    except ValueError:
        return False


def values_match(got, expected):
    # APPS testing_util: tuples count as lists; a single expected value may be wrapped in a list; floats approx.
    if got == expected or (isinstance(expected, list) and len(expected) == 1 and got == expected[0]):
        return True
    if isinstance(got, (int, float)) and isinstance(expected, (int, float)) and not isinstance(got, bool):
        return math.isclose(got, expected, rel_tol=1e-6, abs_tol=1e-6)
    if isinstance(got, list) and isinstance(expected, list) and len(got) == len(expected):
        return all(values_match(g, e) for g, e in zip(got, expected))
    return isinstance(expected, list) and len(expected) == 1 and isinstance(got, list) and values_match(got, expected[0])


def limit_memory(mb):
    def f():
        resource.setrlimit(resource.RLIMIT_AS, (mb << 20, mb << 20))
    return f


def run_test(solution, stdin, timeout, mem_mb, workdir):
    t0 = time.monotonic()
    try:
        p = subprocess.run([sys.executable, "-I", str(solution)], input=stdin, capture_output=True,
                           text=True, timeout=timeout, cwd=workdir, preexec_fn=limit_memory(mem_mb))
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "time_s": timeout}
    r = {"time_s": round(time.monotonic() - t0, 3)}
    if p.returncode != 0:
        r.update(status="runtime_error", returncode=p.returncode, stderr=p.stderr[-2000:])
    else:
        r.update(status="pass", stdout=p.stdout)
    return r


def evaluate(problem_dir, solution=None, timeout=4.0, mem_mb=2048, workspace=None):
    problem_dir = Path(problem_dir)
    if solution:
        solution = Path(solution)
    elif workspace:
        solution = Path(workspace) / problem_dir.name / "solution.py"
    else:
        solution = problem_dir / "question" / "solution.py"
    res = {"problem": problem_dir.name, "solution": str(solution), "timeout_s": timeout, "memory_mb": mem_mb,
           "num_tests": 0, "num_passed": 0, "tests": [], "infra_error": None}
    try:
        io = json.loads((problem_dir / "tests" / "input_output.json").read_text(encoding="utf-8"))
        ins, outs = io["inputs"], io["outputs"]
        fn = io.get("fn_name")
        if not ins or len(ins) != len(outs):
            raise ValueError(f"bad test data: {len(ins)} inputs, {len(outs)} outputs")
        res["num_tests"] = len(ins)
    except Exception:
        res.update(status="infra_error", infra_error=traceback.format_exc())
        return res
    if not solution.is_file():
        res["status"] = "no_solution"
        return res
    try:
        # Fresh empty cwd so the solution cannot touch the test files via relative paths.
        with tempfile.TemporaryDirectory() as wd:
            for i, (stdin, expected) in enumerate(zip(ins, outs)):
                if fn:  # call-based: arguments as JSON lines in, return value as JSON out
                    r = run_test(solution.resolve(), "".join(json.dumps(a) + "\n" for a in stdin), timeout, mem_mb, wd)
                    if r["status"] == "pass" and not json_matches(r["stdout"], expected):
                        r["status"] = "wrong_answer"
                        r["stdout"] = r["stdout"][-2000:]
                    else:
                        r.pop("stdout", None)
                    res["tests"].append({"index": i, **r})
                    continue
                r = run_test(solution.resolve(), as_text(stdin), timeout, mem_mb, wd)
                if r["status"] == "pass" and not outputs_match(r["stdout"], as_text(expected)):
                    r["status"] = "wrong_answer"
                    r["stdout"] = r["stdout"][-2000:]
                else:
                    r.pop("stdout", None)
                res["tests"].append({"index": i, **r})
    except Exception:
        res.update(status="infra_error", infra_error=traceback.format_exc())
        return res
    res["num_passed"] = sum(t["status"] == "pass" for t in res["tests"])
    res["status"] = "resolved" if res["num_passed"] == res["num_tests"] else "failed"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("problem_dir", nargs="?")
    ap.add_argument("--all", action="store_true", help="grade every <--problems>/test_* dir")
    ap.add_argument("--problems", help="problems folder for --all")
    ap.add_argument("--solution", help="override solution path (single problem only)")
    ap.add_argument("--workspace", help="grade <workspace>/<problem>/solution.py, e.g. runs/shell")
    ap.add_argument("--timeout", type=float, default=4.0, help="seconds per test (APPS default 4)")
    ap.add_argument("--memory-mb", type=int, default=2048)
    ap.add_argument("--out", help="results file for --all")
    a = ap.parse_args()
    if a.all == bool(a.problem_dir):
        ap.error("give exactly one of problem_dir or --all")
    if a.all and not (a.problems and a.out):
        ap.error("--all needs --problems and --out")

    dirs = sorted(Path(a.problems).glob("test_*")) if a.all else [Path(a.problem_dir)]
    results = [evaluate(d, a.solution, a.timeout, a.memory_mb, a.workspace) for d in dirs]
    for r in results:
        r["resolved"] = int(r["status"] == "resolved")
        print(f"{r['problem']}: {r['status']} {r['num_passed']}/{r['num_tests']}")
    if a.all:
        Path(a.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")
    else:
        print(json.dumps(results[0], indent=2))


if __name__ == "__main__":
    main()
