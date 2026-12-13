"""Tests for the Gate 1 enumerator (msd/enum). Fast: T5 and T7 only.
Run: pytest tests/test_enum.py -q
"""

import itertools
from math import comb

import numpy as np
import pytest

from msd.enum.decoders import decode_ms, decode_msd, decode_single_clamps, decode_splitter
from msd.enum.degeneracy import degenerate_batch, is_degenerate
from msd.enum.ms import CONVERGED, PERIODIC, MSEngine
from msd.enum.sb import build_blowup_graph, choose_blowups, decode_sb, map_back
from msd.enum.symmetry import _OPS, _map_edge, canonical_form, orbit_of, orbit_representatives
from msd.enum.toric import INVALID, LOGICAL, SUCCESS, ToricCode
from msd.toric import hedge_index as h, vedge_index as u


# ---------------------------------------------------------------- toric

def test_checks_match_nb1_conventions():
    code = ToricCode(5)
    HZ, HX = code.H_Z(), code.H_X()
    assert HZ.shape == (25, 50) and HX.shape == (25, 50)
    assert HZ.sum(axis=1).tolist() == [4] * 25 and HZ.sum(axis=0).tolist() == [2] * 50
    assert not ((HZ.astype(int) @ HX.T.astype(int)) % 2).any()   # CSS condition
    # boundary of f(0,0) = h(0,0) + u(1,0) + h(0,1) + u(0,0)
    assert set(np.flatnonzero(HX[0])) == {h(5, 0, 0), u(5, 1, 0), h(5, 0, 1), u(5, 0, 0)}


def test_classify():
    code = ToricCode(5)
    e = code.vector([h(5, 0, 0), u(5, 1, 0)])
    twin = code.vector([h(5, 0, 1), u(5, 0, 0)])
    assert code.classify(e, e) == SUCCESS
    assert code.classify(e, twin) == SUCCESS
    loop = code.vector([h(5, x, 0) for x in range(5)])
    assert code.classify(e, e ^ loop) == LOGICAL
    assert code.classify(e, code.vector([0])) == INVALID
    assert code.classify(e, None) == INVALID


# ---------------------------------------------------------------- symmetry

def test_point_ops_are_incidence_preserving_bijections():
    code = ToricCode(5)
    for op in range(8):
        imgs = [int(_map_edge(_OPS[op], e, 5)) for e in range(code.n)]
        assert sorted(imgs) == list(range(code.n))
        for v in range(code.m):
            ends = [set(code.q_chk[imgs[e]]) for e in code.chk_q[v]]
            assert len(set.intersection(*ends)) == 1


@pytest.mark.parametrize("w", [1, 2, 3])
def test_orbits_against_brute_force_T5(w):
    d, n = 5, 50
    seen, orbits = set(), 0
    for sup in itertools.combinations(range(n), w):
        if sup in seen:
            continue
        orb = orbit_of(sup, d)
        seen |= orb
        orbits += 1
        cf, stab = canonical_form(sup, d)
        assert cf == min(orb)
        assert stab * len(orb) == 200
    reps, sizes = orbit_representatives(d, w)
    assert len(reps) == orbits and int(sizes.sum()) == comb(n, w)


def test_orbit_count_T7_w4_sum():
    reps, sizes = orbit_representatives(7, 4)
    assert len(reps) == 9613 and int(sizes.sum()) == comb(98, 4)


# ---------------------------------------------------------------- degeneracy

def test_degenerate_weight2_is_six_per_plaquette():
    for d in (5, 7):
        code = ToricCode(d)
        reps, sizes = orbit_representatives(d, 2)
        deg = degenerate_batch(reps, d)
        assert int(sizes[deg.astype(bool)].sum()) == 6 * d * d
        assert sorted(code.describe(r) for r, f in zip(reps, deg) if f) == ["h(0,0)+h(0,1)", "h(0,0)+v(0,0)"]


def test_degenerate_examples():
    # U-shape (three sides of a plaquette) has a weight-1 twin
    assert is_degenerate([h(7, 0, 0), u(7, 1, 0), h(7, 0, 1)], 7)
    # straight 3-path is non-degenerate; eps^4 is non-degenerate on T9
    assert not is_degenerate([h(7, 0, 0), h(7, 1, 0), h(7, 2, 0)], 7)
    assert not is_degenerate([h(9, 0, 0), h(9, 1, 0), h(9, 2, 0), h(9, 3, 0)], 9)
    # on T7, four edges of a weight-7 loop are degenerate (the other three edges)
    assert is_degenerate([h(7, 0, 0), h(7, 1, 0), h(7, 2, 0), h(7, 3, 0)], 7)
    # bent 3-path: three min-weight paths
    assert is_degenerate([h(7, 0, 0), h(7, 1, 0), u(7, 2, 0)], 7)


# ---------------------------------------------------------------- min-sum

def test_ms_T5_reference_run():
    code = ToricCode(5)
    eng = MSEngine(code, 100)
    for q in range(code.n):
        e = code.vector([q])
        r = eng.run(code.syndrome(e))
        assert r.converged and code.classify(e, r.e_hat) == SUCCESS
    bad = []
    for sup in itertools.combinations(range(code.n), 2):
        e = code.vector(sup)
        r = eng.run(code.syndrome(e))
        if code.classify(e, r.e_hat if r.converged else None) != SUCCESS:
            bad.append((sup, r.status))
    assert len(bad) == 150 and bad[0][0] == (0, 5)
    assert all(st == PERIODIC for _, st in bad)


def test_L_shape_period_and_clamps():
    code = ToricCode(7)
    eng = MSEngine(code, 100)
    e = code.vector([h(7, 0, 0), u(7, 1, 0)])
    s = code.syndrome(e)
    r = eng.run(s)
    assert r.status == PERIODIC and r.period == 4
    for q in (h(7, 0, 0), u(7, 1, 0), h(7, 0, 1), u(7, 0, 0)):
        for v in (0, 1):
            rr = eng.run(s, [q], [v])
            assert rr.converged and code.classify(e, rr.e_hat) == SUCCESS
    r1 = eng.run(s, [h(7, -1, 0)], [1])
    assert r1.converged and code.classify(e, r1.e_hat) == SUCCESS
    assert not eng.run(s, [h(7, -1, 0)], [0]).converged


def test_zero_syndrome_and_infeasible_clamp():
    code = ToricCode(5)
    eng = MSEngine(code, 100)
    r = eng.run(np.zeros(code.m, dtype=np.uint8))
    assert r.status == CONVERGED and r.iterations == 0 and not r.e_hat.any()
    # clamp all four edges of vertex 0 to 0 while its syndrome is 1: infeasible
    e = code.vector([h(5, 0, 0)])
    s = code.syndrome(e)
    r = eng.run(s, list(code.chk_q[0]), [0, 0, 0, 0])
    assert r.status == 3


# ---------------------------------------------------------------- decoders

def test_msd_and_ensembles_fix_L_shape():
    code = ToricCode(7)
    eng = MSEngine(code, 100)
    e = code.vector([h(7, 0, 0), u(7, 1, 0)])
    s = code.syndrome(e)
    assert not decode_ms(eng, code, s).valid
    for rule in ("loc", "loc1", "guess"):
        o = decode_msd(eng, code, s, e, 1, rule)
        assert o.info["cols"] == {f"MSD1{rule}": SUCCESS, f"MSD1{rule}+": SUCCESS}
        assert o.info["results"][1] == [(2, True)]
    o = decode_single_clamps(eng, code, s, e)
    assert o.valid and o.info["cls"] == SUCCESS
    for delta in (1, 2, 3):
        o = decode_splitter(eng, code, s, e, delta, "adjacent")
        assert o.valid and o.info["cls"] == SUCCESS


def test_msd_worst_best_on_eps4_T9():
    code = ToricCode(9)
    eng = MSEngine(code, 100)
    e = code.vector([h(9, 0, 0), h(9, 1, 0), h(9, 2, 0), h(9, 3, 0)])
    s = code.syndrome(e)
    o = decode_msd(eng, code, s, e, 1, "loc")
    assert o.info["cols"]["MSD1loc"] == INVALID and o.info["cols"]["MSD1loc+"] == SUCCESS  # depends on the tie-break
    o = decode_msd(eng, code, s, e, 1, "guess")
    assert o.info["cols"]["MSD1guess"] == SUCCESS and o.info["results"][1] == [(4, True)]  # every tie-break
    # two far L-shapes need two clamps under R_guess, one is never enough
    e = code.vector([h(9, 0, 0), u(9, 0, 0), h(9, 4, 0), u(9, 5, 0)])
    s = code.syndrome(e)
    o = decode_msd(eng, code, s, e, 2, "guess")
    assert o.info["cols"]["MSD1guess+"] == INVALID and o.info["cols"]["MSD2guess"] == SUCCESS


def test_msd_is_ms_when_ms_converges():
    code = ToricCode(7)
    eng = MSEngine(code, 100)
    e = code.vector([h(7, 0, 0), h(7, 1, 0), h(7, 2, 0)])
    s = code.syndrome(e)
    a = decode_ms(eng, code, s)
    b = decode_msd(eng, code, s, e, 3, "guess")
    assert a.valid and b.info["runs"] == 1 and b.info["results"][3] == [(int(a.e_hat.sum()), True)]


# ---------------------------------------------------------------- SB

def test_sb_blowup_graph_and_map_back():
    code = ToricCode(7)
    g, active, removed = build_blowup_graph(code, [0])
    assert g.n == code.n + 4 and g.m == code.m + 1
    assert len(removed) == 4 and active.sum() == code.n
    # corner checks have degree 3, the middle check degree 4
    deg = np.diff(g.chk_ptr)
    assert deg[code.m] == 4 and sorted(deg[list(code.chk_q[0][:0])] ) == []
    corners = [0, 1, 8, 7]  # v(0,0), v(1,0), v(1,1), v(0,1) on T7
    assert all(deg[c] == 3 for c in corners)
    # map back: the L-shape h(0,0)+u(1,0) has syndrome at c1 = v(0,0) and
    # c3 = v(1,1), so x = (1,0,1,0); map_back must return an equivalent L
    x = np.array([1, 0, 1, 0], dtype=np.uint8)
    e_hat = map_back(code, [0], x, np.zeros(code.n, dtype=np.uint8))
    assert e_hat.sum() == 2
    assert code.classify(code.vector([h(7, 0, 0), u(7, 1, 0)]), e_hat) == SUCCESS
    # and x = (0,1,0,1) is the other diagonal, the L-shape h(0,0)+u(0,0)
    e_hat = map_back(code, [0], np.array([0, 1, 0, 1], dtype=np.uint8), np.zeros(code.n, dtype=np.uint8))
    assert code.classify(code.vector([h(7, 0, 0), u(7, 0, 0)]), e_hat) == SUCCESS


def test_sb_triggers_and_theorem3_T7():
    code = ToricCode(7)
    eng = MSEngine(code, 100)
    # L-shape on f(0,0): pass (i)/(ii) blows up f(0,0)
    s = code.syndrome(code.vector([h(7, 0, 0), u(7, 1, 0)]))
    assert choose_blowups(code, s) == [0]
    # bent 3-path: pass (iii) blows up exactly one plaquette
    e = code.vector([h(7, 0, 0), h(7, 1, 0), u(7, 0, 0)])
    assert len(choose_blowups(code, code.syndrome(e))) == 1
    for w in (1, 2, 3):
        reps, _ = orbit_representatives(7, w)
        for rep in reps:
            e = code.vector(rep)
            o = decode_sb(eng, code, code.syndrome(e))
            assert o.valid and code.classify(e, o.e_hat) == SUCCESS, code.describe(rep)
