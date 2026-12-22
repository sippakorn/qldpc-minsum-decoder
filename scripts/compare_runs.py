#!/usr/bin/env python
"""Compare the results in results/gate1/ with those committed at a git revision.

  python scripts/compare_runs.py              # against HEAD
  python scripts/compare_runs.py --rev aa189ea

Written for run R1: a re-run of steps 1-6 of scripts/gate1_all.sh must
reproduce every count of the committed run of 2026-12-14. Checks:

  validation       results/gate1/run.log (the output of the run, saved with
                   tee): no [FAIL] line and an ALL PASS line
  summary.csv      every row, ignoring the run-time column `seconds` and
                   the row order
  radius_table.md  identical (generated from summary.csv; holds no timings)
  failures_T{d}    the failure records as a multiset of lines (the committed
                   T7 and T9 logs are the .gz files)

Exit status 0 when everything matches. Written by Claude (disclosed).
"""

from __future__ import annotations

import argparse
import csv
import difflib
import gzip
import io
import os
import subprocess
import sys
from collections import Counter

OUT = "results/gate1"
SHOW = 8  # differences listed per file


def git_show(rev: str, path: str) -> bytes | None:
    r = subprocess.run(["git", "show", f"{rev}:{path}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def read_local(path: str) -> bytes | None:
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return f.read()


def label(key) -> str:
    d, w, decoder, mode = key
    return f"T{d} w{w} {decoder}" + (f" [{mode}]" if mode and mode != "representatives" else "")


def load_summary(data: bytes):
    reader = csv.DictReader(io.StringIO(data.decode("utf-8")))
    fields = [f for f in (reader.fieldnames or []) if f != "seconds"]
    rows, seen = {}, Counter()
    for r in reader:
        key = (int(r["d"]), int(r["w"]), r["decoder"], r.get("mode", ""))
        seen[key] += 1
        rows[key] = {f: r[f] for f in fields}  # the last row wins, as in make_tables.py
    return fields, rows, {k: n for k, n in seen.items() if n > 1}


def report(name: str, problems: list[str], ok_text: str) -> bool:
    if not problems:
        print(f"{name:16s} same: {ok_text}")
        return True
    print(f"{name:16s} DIFFERENT ({len(problems)} difference{'' if len(problems) == 1 else 's'})")
    for p in problems[:SHOW]:
        print(f"    {p}")
    if len(problems) > SHOW:
        print(f"    ... and {len(problems) - SHOW} more")
    return False


def check_validation() -> bool:
    data = read_local(f"{OUT}/run.log")
    if data is None:
        print(f"{'validation':16s} {OUT}/run.log not found, not checked")
        return True
    lines = data.decode("utf-8", "replace").splitlines()
    n = {tag: sum(1 for x in lines if x.startswith(f"[{tag}]")) for tag in ("PASS", "FAIL", "SKIP")}
    all_pass = any(x.startswith("ALL PASS") for x in lines)
    ok = n["FAIL"] == 0 and all_pass
    print(f"{'validation':16s} {'passes' if ok else 'FAILS'}: {n['PASS']} PASS, {n['FAIL']} FAIL, {n['SKIP']} SKIP"
          + ("" if all_pass else "; no ALL PASS line"))
    for x in lines:
        if x.startswith("[FAIL]") or x.startswith("[SKIP]"):
            print(f"    {x}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rev", default="HEAD", help="git revision holding the reference results (default HEAD)")
    args = ap.parse_args()
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    ok = check_validation()

    # summary.csv
    ref, new = git_show(args.rev, f"{OUT}/summary.csv"), read_local(f"{OUT}/summary.csv")
    if ref is None or new is None:
        print(f"{'summary.csv':16s} missing {'at ' + args.rev if ref is None else 'in your results'}")
        return 1
    f_ref, r_ref, _ = load_summary(ref)
    f_new, r_new, dup = load_summary(new)
    problems = []
    if f_ref != f_new:
        problems.append(f"columns differ: {f_ref} vs {f_new}")
    for k in sorted(set(r_ref) - set(r_new)):
        problems.append(f"{label(k)}: missing in yours")
    for k in sorted(set(r_new) - set(r_ref)):
        problems.append(f"{label(k)}: only in yours")
    for k in sorted(set(r_ref) & set(r_new)):
        diffs = [f"{f} {r_ref[k][f]} -> {r_new[k].get(f)}" for f in f_ref if r_ref[k][f] != r_new[k].get(f)]
        if diffs:
            problems.append(f"{label(k)}: " + ", ".join(diffs))
    for k, n in sorted(dup.items()):
        problems.append(f"{label(k)}: {n} rows in yours (results of an earlier run were not cleared)")
    ok &= report("summary.csv", problems, f"{len(r_ref)} rows, every count")

    # radius_table.md
    ref, new = git_show(args.rev, f"{OUT}/radius_table.md"), read_local(f"{OUT}/radius_table.md")
    if ref is None or new is None:
        problems = [f"missing {'at ' + args.rev if ref is None else 'in your results'}"]
    elif ref == new:
        problems = []
    else:
        diff = difflib.unified_diff(ref.decode().splitlines(), new.decode().splitlines(), "committed", "yours", lineterm="", n=0)
        problems = [x[:160] for x in diff if x[:1] in "+-" and x[:3] not in ("+++", "---")]
    ok &= report("radius_table.md", problems, "identical")

    # failure logs
    for d in sorted({k[0] for k in r_ref}):
        name = f"failures_T{d}"
        ref = git_show(args.rev, f"{OUT}/{name}.jsonl")
        if ref is None:
            gz = git_show(args.rev, f"{OUT}/{name}.jsonl.gz")
            ref = gzip.decompress(gz) if gz is not None else None
        new = read_local(f"{OUT}/{name}.jsonl")
        if ref is None or new is None:
            ok &= report(name, [f"missing {'at ' + args.rev if ref is None else 'in your results'}"], "")
            continue
        c_ref, c_new = Counter(ref.decode().splitlines()), Counter(new.decode().splitlines())
        only_ref, only_new = c_ref - c_new, c_new - c_ref
        problems = [f"missing in yours: {x[:140]}" for x in only_ref.elements()]
        problems += [f"only in yours: {x[:140]}" for x in only_new.elements()]
        ok &= report(name, problems, f"{sum(c_ref.values())} records")

    print("ALL MATCH" if ok else "MISMATCH: see the lines above")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
