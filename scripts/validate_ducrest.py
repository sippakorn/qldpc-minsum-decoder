#!/usr/bin/env python
"""E1: validate the enumerator against du Crest-Mhalla-Savin (arXiv:2406.14968)
and the planning-script numbers in the study log. Nothing from the
enumerator counts until every line here says PASS.

Checks
  V1  Aut(T_d) orbit counts: T9 weight <= 4 has 44,825 orbits and T11
      weight 5 has 6,863,512 (Burnside, study log 2026-11-09); orbit sizes
      sum to C(n, w) (asserted inside). The T11 count is read from the
      cache results/orbits/T11_w5.npz when present (7 min to compute;
      --t11 forces it).
  V2  T5, MS: all 50 single errors corrected; exactly 150 weight-2
      failures = the 25 x 6 half-plaquette pairs, all invalid (none logical),
      first witness (0, 5); the failing set equals the degenerate set
      (study log 2026-11-30, NB2 reference run).
  V3  The two weight-2 failure types (App. A, Fig. 11): on T5, T7, T9 the
      weight-2 MS failures are exactly 2 orbits (L-shape, parallel pair),
      6 d^2 patterns, and every one of them is certified PERIODIC.
  V4  Theorem 2: on T9 every non-degenerate error of weight <= 3 is
      corrected and the 4-string eps^4 = h(0,0)+h(1,0)+h(2,0)+h(3,0) is a
      non-degenerate weight-4 failure, so rho_nd(MS) = 3; rho(MS) = 1.
  V5  Theorem 3: SB+MS corrects every error of weight <= 3 on T7 and T9,
      and fails on eps^4 at weight 4 (radius exactly 3).
  V6  L-shape dynamics: the four plaquette edges share Lambda with period 4
      (study log 2026-11-11); the single clamps of the Nov 11 notes: any
      plaquette edge, either value, succeeds; the outward edge at a corner
      clamped to 1 succeeds and clamped to 0 fails.

Run:  python scripts/validate_ducrest.py        (about a minute)
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msd.enum.decoders import decode_ms  # noqa: E402
from msd.enum.degeneracy import degenerate_batch, is_degenerate  # noqa: E402
from msd.enum.ms import PERIODIC, MSEngine  # noqa: E402
from msd.enum.sb import decode_sb  # noqa: E402
from msd.enum.symmetry import canonical_form, orbit_representatives  # noqa: E402
from msd.enum.toric import INVALID, SUCCESS, ToricCode  # noqa: E402
from msd.toric import hedge_index as h, vedge_index as u  # noqa: E402

FAILS = 0


def report(name: str, ok: bool, detail: str = ""):
    global FAILS
    FAILS += 0 if ok else 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)


def ms_fail_orbits(code, eng, reps):
    fails = []
    for i, rep in enumerate(reps):
        e = code.vector(rep)
        r = eng.run(code.syndrome(e))
        cls = code.classify(e, r.e_hat if r.converged else None)
        if cls != SUCCESS:
            fails.append((i, cls, r.status))
    return fails


def main():
    t0 = time.time()
    # V1
    reps9 = {w: orbit_representatives(9, w) for w in range(1, 5)}
    n_orb = sum(len(r) for r, _ in reps9.values())
    report("V1 T9 orbits of weight <= 4 = 44,825", n_orb == 44825, f"found {n_orb}")
    cache = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "orbits", "T11_w5.npz")
    if os.path.exists(cache) or "--t11" in sys.argv:
        if os.path.exists(cache):
            z = np.load(cache)
            reps11, sizes11 = z["reps"], z["sizes"]
        else:
            reps11, sizes11 = orbit_representatives(11, 5)
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez_compressed(cache, reps=reps11, sizes=sizes11)
        from math import comb
        report("V1 T11 orbits of weight 5 = 6,863,512 and sizes sum to C(242, 5)",
               len(reps11) == 6863512 and int(sizes11.sum()) == comb(242, 5), f"found {len(reps11)}")
    else:
        print("[SKIP] V1 T11 weight-5 orbit count (run with --t11, about 7 minutes)")

    # V2
    code = ToricCode(5)
    eng = MSEngine(code, 100)
    singles = all(code.classify(code.vector([q]), eng.run(code.syndrome(code.vector([q]))).e_hat) == SUCCESS
                  for q in range(code.n))
    report("V2 T5: all 50 single errors corrected", singles)
    import itertools
    bad = []
    for sup in itertools.combinations(range(code.n), 2):
        e = code.vector(sup)
        r = eng.run(code.syndrome(e))
        cls = code.classify(e, r.e_hat if r.converged else None)
        if cls != SUCCESS:
            bad.append((sup, cls, r.status))
    deg = [sup for sup in itertools.combinations(range(code.n), 2) if is_degenerate(sup, 5)]
    report("V2 T5: 150 weight-2 failures, all invalid, first witness (0, 5)",
           len(bad) == 150 and all(c == INVALID for _, c, _ in bad) and bad[0][0] == (0, 5),
           f"{len(bad)} failures, first {bad[0][0] if bad else None}")
    report("V2 T5: failing set == degenerate set (Def. 2)", set(b[0] for b in bad) == set(deg) and len(deg) == 150)

    # V3
    for d in (5, 7, 9):
        code = ToricCode(d)
        eng = MSEngine(code, 100)
        reps, sizes = orbit_representatives(d, 2)
        fails = ms_fail_orbits(code, eng, reps)
        npat = int(sizes[[f[0] for f in fails]].sum())
        periodic = all(st == PERIODIC for _, _, st in fails)
        descs = sorted(code.describe(reps[i]) for i, _, _ in fails)
        report(f"V3 T{d}: weight-2 MS failures = 2 orbits, {6 * d * d} patterns, all periodic",
               len(fails) == 2 and npat == 6 * d * d and periodic, f"{descs}, {npat} patterns")

    # V4
    code = ToricCode(9)
    eng = MSEngine(code, 100)
    ok_nd = True
    for w in (1, 2, 3):
        reps, sizes = reps9[w]
        deg = degenerate_batch(reps, 9)
        fails = ms_fail_orbits(code, eng, reps)
        if any(not deg[i] for i, _, _ in fails):
            ok_nd = False
    report("V4 T9: every non-degenerate error of weight <= 3 corrected by MS", ok_nd)
    eps4 = [h(9, 0, 0), h(9, 1, 0), h(9, 2, 0), h(9, 3, 0)]
    e = code.vector(eps4)
    r = eng.run(code.syndrome(e))
    cls = code.classify(e, r.e_hat if r.converged else None)
    report("V4 T9: eps^4 is non-degenerate and MS fails on it (rho_nd = 3)",
           (not is_degenerate(eps4, 9)) and cls != SUCCESS, f"status {r.status}, period {r.period}")
    reps4, sizes4 = reps9[4]
    deg4 = degenerate_batch(reps4, 9)
    fails4 = ms_fail_orbits(code, eng, reps4)
    nd4 = [i for i, _, _ in fails4 if not deg4[i]]
    report("V4 T9: non-degenerate weight-4 MS failures exist", len(nd4) > 0,
           f"{len(nd4)} orbits, e.g. {code.describe(reps4[nd4[0]]) if nd4 else '-'}")

    # V5
    for d in (7, 9):
        code = ToricCode(d)
        eng = MSEngine(code, 100)
        ok = True
        for w in (1, 2, 3):
            reps, _ = orbit_representatives(d, w)
            for rep in reps:
                e = code.vector(rep)
                o = decode_sb(eng, code, code.syndrome(e))
                if code.classify(e, o.e_hat) != SUCCESS:
                    ok = False
                    break
            if not ok:
                break
        e = code.vector([h(d, 0, 0), h(d, 1, 0), h(d, 2, 0), h(d, 3, 0)])
        o = decode_sb(eng, code, code.syndrome(e))
        report(f"V5 T{d}: SB+MS corrects every error of weight <= 3 and fails on eps^4 (radius 3)",
               ok and code.classify(e, o.e_hat) != SUCCESS)

    # V6
    code = ToricCode(7)
    eng = MSEngine(code, 100)
    L = [h(7, 0, 0), u(7, 1, 0)]
    e = code.vector(L)
    s = code.syndrome(e)
    r = eng.run(s)
    report("V6 T7 L-shape: MS periodic with period 4", r.status == PERIODIC and r.period == 4,
           f"status {r.status}, t0 {r.t0}, period {r.period}")
    plaq = [h(7, 0, 0), u(7, 1, 0), h(7, 0, 1), u(7, 0, 0)]
    ok = all(code.classify(e, (lambda rr: rr.e_hat if rr.converged else None)(eng.run(s, [q], [v]))) == SUCCESS
             for q in plaq for v in (0, 1))
    report("V6 T7 L-shape: any plaquette edge clamped to either value succeeds", ok)
    outward = h(7, -1, 0)  # points away from the corner v(0,0)
    r1 = eng.run(s, [outward], [1])
    r0 = eng.run(s, [outward], [0])
    report("V6 T7 L-shape: outward corner edge clamped to 1 succeeds, to 0 fails",
           code.classify(e, r1.e_hat if r1.converged else None) == SUCCESS and not r0.converged,
           f"to 1: {r1.status}, to 0: {r0.status}")

    print(f"\n{'ALL PASS' if FAILS == 0 else f'{FAILS} FAILED'} in {time.time() - t0:.0f}s")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
