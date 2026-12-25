#!/usr/bin/env python
"""The long runs of the sprint plan: R3 (T11 up to weight 5), then R6 (T13).
Claude-written, disclosed.

  python scripts/long_runs.py R3 R6 --workers 8     # what scripts/r3_r6.sh starts
  python scripts/long_runs.py T9:4                  # any T_d up to any weight, same rows

Rows: MS, MS-D_k with R_loc and R_loc clamp-to-1 (k <= 3) and with R_guess
(k <= 2), worst and best case over ties, and for R_guess the number of min-sum
runs per decode (stretch S6).

R6 is T13 up to weight 5, and one weight-6 error made of three separated
L-shapes, decoded before the enumeration starts. Two-day rule: if R3 took more
than 48 hours of running time, R6 stops at weight 4 (--r6-wmax overrides it).

Stopping and resuming: every finished unit of work is on disk
(results/long/journal/). Start the same command again after a stop, a crash or
a reboot and it goes on from there; finished weights are skipped.

Outputs in results/long/, rewritten after every finished weight: summary.csv
(the columns of results/gate1/summary.csv), runs.csv (min-sum runs per
decode), failures_T{d}.jsonl, three_L_T13.json and radius_table.md.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from msd.enum.decoders import decode_ms, decode_msd  # noqa: E402
from msd.enum.longrun import JournalMismatch, LongRun, write_results  # noqa: E402
from msd.enum.ms import JIT_ENABLED, MSEngine  # noqa: E402
from msd.enum.toric import OUTCOME_NAMES, ToricCode  # noqa: E402
from msd.toric import hedge_index, vedge_index  # noqa: E402

RUNS = {"R3": (11, 5), "R6": (13, 5)}
DECODERS = ["MS", "MSDloc@3", "MSDloc1@3", "MSDguess@2"]
TWO_DAYS = 48 * 3600
KNOWN_ORBITS = {(11, 5): 6863512}   # Burnside count, study log 2026-11-09


def log(msg: str):
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {msg}", flush=True)


def lock(out: str):
    """One process per output folder. Waits a few seconds, which the workers of
    a killed run need to notice that their parent is gone."""
    f = open(os.path.join(out, ".lock"), "w")
    for _ in range(15):
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return f
        except OSError:
            time.sleep(1)
    sys.exit(f"{out} is in use: the runs are already going. Nothing was started.")


def three_separated_L(out: str, d: int = 13):
    """One weight-6 error on T_d: L-shapes h(x,y)+v(x,y) at (0,0), (4,4), (9,9).
    Three obstructed clusters should need three clamps under R_guess; if two
    clamps fail on it, rho(MS-D_2, R_guess) <= 5 on T_d."""
    path = os.path.join(out, f"three_L_T{d}.json")
    code = ToricCode(d)
    eng = MSEngine(code, 100)
    sup = sorted(q for x, y in ((0, 0), (4, 4), (9, 9)) for q in (hedge_index(d, x, y), vedge_index(d, x, y)))
    e = code.vector(sup)
    s = code.syndrome(e)
    t = time.time()
    ms = decode_ms(eng, code, s, e)
    o = decode_msd(eng, code, s, e, 3, "guess")
    res = {"d": d, "w": len(sup), "support": sup, "desc": code.describe(sup), "max_iter": 100,
           "MS": OUTCOME_NAMES[ms.info["cls"]], "ms_status": ms.status,
           "outcome": {c: OUTCOME_NAMES[v] for c, v in o.info["cols"].items()},
           "results": {k: [[w, bool(ok)] for w, ok in v] for k, v in o.info["results"].items()},
           "runs_by_k": o.info["runs_by_k"], "budget_exceeded": o.info["budget_exceeded"]}
    with open(path + ".tmp", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(path + ".tmp", path)
    log(f"T{d} weight 6, {res['desc']}: MS {res['MS']}; R_guess "
        + ", ".join(f"k={k} {res['outcome'][f'MSD{k}guess']} ({res['runs_by_k'][k]} runs)" for k in (1, 2, 3))
        + f"  [{time.time() - t:.0f}s]")


def finished_on_disk(out: str) -> dict:
    """Every finished weight that an earlier start left in results/long/journal/,
    so that the tables keep it whichever runs this command names."""
    found = {}
    folder = os.path.join(out, "journal")
    for name in sorted(os.listdir(folder)) if os.path.isdir(folder) else []:
        m = re.fullmatch(r"T(\d+)_w(\d+)\.jsonl", name)
        if m:
            run = LongRun(int(m[1]), int(m[2]), DECODERS, out)
            run.journal.read(accept_new_code=True)
            if run.finished:
                found[(run.d, run.w)] = run
    return found


def write_tables(out: str, finished: dict):
    write_results(out, list(finished.values()))
    r = subprocess.run([sys.executable, "scripts/make_tables.py", "--out", out,
                        "--title", "Long runs: certified decoding radii on T_d"])
    if r.returncode:   # never stop a run of many hours for a table
        log("make_tables.py failed; the counts in summary.csv and runs.csv are complete")


def report(run: LongRun):
    for r in run.summary_rows():
        log(f"  {r['decoder']:10s} fail orbits {r['fail_orbits']:8d} patterns {r['fail_patterns']:12d}"
            f"  nondeg orbits {r['fail_orbits_nondeg']:7d}  logical orbits {r['logical_orbits']:7d}")
    for r in run.run_rows():
        log(f"  {r['decoder']:10s} min-sum runs per decode: at most {r['runs_max']}, mean {r['runs_mean']}, "
            f"mean when plain MS fails to converge {r['runs_mean_branched'] or '-'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="R3, R6, or T<d>:<largest weight>")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", default="results/long")
    ap.add_argument("--r6-wmax", type=int, default=None, help="largest weight of R6, instead of the two-day rule")
    ap.add_argument("--accept-new-code", action="store_true",
                    help="resume although msd/enum has changed since the journal was started")
    args = ap.parse_args()
    if not JIT_ENABLED:
        sys.exit("numba is missing or switched off (MSD_NO_JIT): these runs would take months. pip install numba")
    specs = []
    for name in args.runs:
        m = re.fullmatch(r"T(\d+):(\d+)", name)
        if name not in RUNS and not m:
            sys.exit(f"unknown run {name}: use R3, R6 or T<d>:<weight>, e.g. T9:4")
        specs.append((name, *(RUNS[name] if name in RUNS else (int(m[1]), int(m[2])))))
    os.chdir(ROOT)
    os.makedirs(args.out, exist_ok=True)
    held = lock(args.out)   # noqa: F841  (released when the process ends)

    def stop(*_):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop)

    try:
        finished = finished_on_disk(args.out)
        for name, d, wmax in specs:
            if name == "R6":
                three_separated_L(args.out, d)
                r3_seconds = sum(run.journal.seconds for (dd, _), run in finished.items() if dd == RUNS["R3"][0])
                if args.r6_wmax is not None:
                    wmax = args.r6_wmax
                elif r3_seconds > TWO_DAYS:
                    wmax = 4
                    log(f"R6 stops at weight 4: R3 took {r3_seconds / 3600:.1f} h, more than two days")
            log(f"{name}: T{d}, weights 1 to {wmax}")
            for w in range(1, wmax + 1):
                run = LongRun(d, w, DECODERS, args.out)
                run.run(args.workers, log=log, accept_new_code=args.accept_new_code)
                known = KNOWN_ORBITS.get((d, w))
                if known and run.journal.counts["orbits"] != known:
                    raise AssertionError(f"T{d} w{w}: {run.journal.counts['orbits']} orbits, expected {known}")
                finished[(d, w)] = run
                report(run)
                write_tables(args.out, finished)
            seconds = sum(finished[(d, w)].journal.seconds for w in range(1, wmax + 1))
            log(f"{name} finished: {seconds / 3600:.2f} h of running time")
    except KeyboardInterrupt:
        log("stopped. The same command resumes from here")
        sys.exit(130)
    except JournalMismatch as exc:
        sys.exit(f"{exc}\nNothing was changed. To start over, move {args.out}/journal away; to go on although "
                 "only msd/enum changed, add --accept-new-code.")
    log("ALL RUNS FINISHED")


if __name__ == "__main__":
    main()
