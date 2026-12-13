#!/usr/bin/env python
"""Gate 1 enumeration runs (Claude-written, disclosed).

Examples (from the repository root):

  # E2, H1: one clamp (and two, three), weight <= 3, T7-T11
  python scripts/gate1_run.py --d 7 9 11 --wmax 3 --decoders MS MSDloc MSDloc1 MSDguess SB

  # E3: T9 up to weight 5, k <= 3, every rule (R_guess k=3 is the slow one;
  # --nondeg-only certifies rho_nd at weight 5 at a fraction of the cost)
  python scripts/gate1_run.py --d 9 --wmax 5 --decoders MS MSDloc MSDloc1 MSDguess SC
  python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MSDguess --nondeg-only

  # E4: splitter ensembles and SB on T9 up to weight 4
  python scripts/gate1_run.py --d 9 --wmax 4 --decoders SPL1 SPL2 SPL3 SPL1rand SPL2rand SPL3rand SB

The MSD specs run k = 1..--kmax (default 3) in one tree walk and give the
columns MSD{k}loc, MSD{k}loc1, MSD{k}guess.

Columns: every decoder gives one row per (d, w); the tie-broken decoders
(MS-D_k, SPL, SC) give two, NAME = worst case over the tie-break choices and
NAME+ = best case (both Aut(T_d)-invariant; they bracket every deterministic
tie-break rule). --full-orbit decodes every member of every orbit (exact for
the index-based SB and SPL-adjacent rules; 8 d^2 times the work).

Outputs (appended): results/gate1/summary.csv (one row per d, w, column) and
results/gate1/failures_T{d}.jsonl (every failing representative with its
clamp / tie information). Orbit representatives are cached in results/orbits/.
Then run scripts/make_tables.py to render results/gate1/radius_table.md.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msd.enum.run import evaluate, summary_rows, write_failures, write_rows  # noqa: E402
from msd.enum.symmetry import orbit_representatives  # noqa: E402

ALL = ["MS", "MSDloc", "MSDloc1", "MSDguess",
       "SPL1", "SPL2", "SPL3", "SPL1rand", "SPL2rand", "SPL3rand", "SC", "SB"]


def cached_orbits(d: int, w: int, cache_dir: str):
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"T{d}_w{w}.npz")
    if os.path.exists(path):
        z = np.load(path)
        return z["reps"], z["sizes"]
    reps, sizes = orbit_representatives(d, w)
    np.savez_compressed(path, reps=reps, sizes=sizes)
    return reps, sizes


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, nargs="+", required=True)
    ap.add_argument("--wmin", type=int, default=1)
    ap.add_argument("--wmax", type=int, required=True)
    ap.add_argument("--decoders", nargs="+", default=["MS"], help=f"any of {ALL}")
    ap.add_argument("--max-iter", type=int, default=100, help="ell_max, the certification bound")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0, help="seed for the random splitter rows")
    ap.add_argument("--out", default="results/gate1")
    ap.add_argument("--orbits", default="results/orbits")
    ap.add_argument("--fail-limit", type=int, default=None, help="max failure records per decoder and weight")
    ap.add_argument("--keep-deg", type=int, default=None,
                    help="degenerate failing representatives recorded per chunk of 2000 (default: all up to "
                         "weight 4, 50 above; non-degenerate failures are always recorded)")
    ap.add_argument("--tag", default="", help="suffix for the output file names")
    ap.add_argument("--kmax", type=int, default=3, help="largest k for the MSD specs")
    ap.add_argument("--nondeg-only", action="store_true",
                    help="enumerate only the non-degenerate representatives (certifies rho_nd, not rho)")
    ap.add_argument("--full-orbit", action="store_true",
                    help="decode every member of every orbit (exact counts for the non-equivariant "
                         "index-based rules SB and SPL-adjacent; 8 d^2 times the work)")
    args = ap.parse_args()
    for name in args.decoders:
        if name not in ALL:
            sys.exit(f"unknown decoder {name}; choose from {ALL}")
    os.makedirs(args.out, exist_ok=True)
    summary = os.path.join(args.out, f"summary{args.tag}.csv")
    for d in args.d:
        for w in range(args.wmin, args.wmax + 1):
            t = time.time()
            reps, sizes = cached_orbits(d, w, args.orbits)
            print(f"T{d} w{w}: {len(reps)} orbits ({int(sizes.sum())} patterns), decoders {args.decoders}"
                  + (" [non-degenerate only]" if args.nondeg_only else "") + (" [full orbits]" if args.full_orbit else ""), flush=True)
            keep_deg = args.keep_deg if args.keep_deg is not None else (2000 if w <= 4 else 50)
            res = evaluate(d, w, args.decoders, max_iter=args.max_iter, workers=args.workers,
                           seed=args.seed, reps=reps, sizes=sizes, full_orbit=args.full_orbit,
                           nondeg_only=args.nondeg_only, kmax=args.kmax, keep_deg=keep_deg)
            rows = summary_rows(res)
            write_rows(summary, rows)
            write_failures(os.path.join(args.out, f"failures_T{d}{args.tag}.jsonl"), res, limit=args.fail_limit)
            for r in rows:
                print(f"  {r['decoder']:10s} fail orbits {r['fail_orbits']:7d} patterns {r['fail_patterns']:10d}"
                      f"  nondeg orbits {r['fail_orbits_nondeg']:6d}  logical orbits {r['logical_orbits']:6d}", flush=True)
            print(f"  {time.time() - t:.1f}s", flush=True)


if __name__ == "__main__":
    main()
