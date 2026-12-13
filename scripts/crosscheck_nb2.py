#!/usr/bin/env python
"""Cross-check: Sippakorn's NB2 min-sum (msd/ms.py) against the enumerator's
engine (msd/enum/ms.py) on every error of weight <= 2 on T_5 and weight <= 3
on T_7 (and the L-shape, parallel pair and eps^4 on T_9).

The two must agree on (a) whether they converge, (b) the stopping iteration
t, and (c) the output e_hat. They share the conventions of the Lesson 2
notes (prior 1, flooding, value-based decision, stop at the first t >= 1
with H e_hat = s), so any disagreement is a bug on one side.

Needs NB2 TODOs 1-4 (check_node, variable_update, hard_decision,
flooding_decode). Until they are written this script says so and exits 2.

Run:  python scripts/crosscheck_nb2.py          (about a minute with numba)
"""

from __future__ import annotations

import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msd.enum.ms import MSEngine  # noqa: E402
from msd.enum.toric import ToricCode  # noqa: E402
from msd.toric import hedge_index as h  # noqa: E402


def main():
    try:
        from msd.ms import min_sum, tanner_graph
    except Exception as exc:  # pragma: no cover
        print(f"cannot import msd.ms: {exc}")
        sys.exit(2)
    code5 = ToricCode(5)
    try:
        min_sum(tanner_graph(code5.H_Z()), code5.syndrome(code5.vector([0])), llr=1, max_iter=10)
    except NotImplementedError as exc:
        print(f"NB2 is not finished yet ({exc}); nothing to cross-check.")
        sys.exit(2)

    total = 0
    bad = []
    for d, wmax in ((5, 2), (7, 3)):
        code = ToricCode(d)
        eng = MSEngine(code, 100)
        g = tanner_graph(code.H_Z())
        for w in range(1, wmax + 1):
            for sup in itertools.combinations(range(code.n), w):
                e = code.vector(sup)
                s = code.syndrome(e)
                a = eng.run(s)
                b = min_sum(g, s, llr=1, max_iter=100)
                total += 1
                a_conv = a.converged
                b_conv = bool(b.converged)
                same = (a_conv == b_conv) and (not a_conv or (a.iterations == b.iterations
                                                               and np.array_equal(a.e_hat, b.e_hat)))
                if not same:
                    bad.append((d, sup, (a.status_name, a.iterations), (b_conv, b.iterations)))
    code = ToricCode(9)
    eng = MSEngine(code, 100)
    g = tanner_graph(code.H_Z())
    for sup in ([h(9, 0, 0), h(9, 0, 1)], [h(9, 0, 0), 81], [h(9, 0, 0), h(9, 1, 0), h(9, 2, 0), h(9, 3, 0)]):
        e = code.vector(sup)
        s = code.syndrome(e)
        a = eng.run(s)
        b = min_sum(g, s, llr=1, max_iter=100)
        total += 1
        if a.converged != bool(b.converged):
            bad.append((9, tuple(sup), (a.status_name, a.iterations), (bool(b.converged), b.iterations)))
    print(f"{total} errors compared, {len(bad)} disagreements")
    for row in bad[:20]:
        print("  ", row)
    print("AGREE" if not bad else "DISAGREE")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
