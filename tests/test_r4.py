"""Tests for scripts/r4_symmetry.py (run R4). Claude-written, disclosed.

The script has its own lattice, its own symmetry group and its own F_2 solver;
nothing in it comes from msd/enum. These tests compare it with msd/enum (read
only), with dense linear algebra written in a different form, with a brute-force
count of the automorphisms, and with the committed failure log.
"""

from __future__ import annotations

import gzip
import importlib.util
import itertools
import json
import os
import random

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("r4_symmetry", os.path.join(ROOT, "scripts", "r4_symmetry.py"))
r4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(r4)

NO_INV, WRONG_COSET, IN_COSET = r4.CLASSES


@pytest.fixture(scope="module")
def tori():
    return {d: r4.Torus(d) for d in (5, 6, 7, 9)}


# -- dense references -----------------------------------------------------------
def gf2_solvable(A, b) -> bool:
    """Is A x = b solvable over F_2? Plain Gaussian elimination on a dense matrix."""
    M = np.concatenate([np.asarray(A, dtype=np.uint8) % 2, np.asarray(b, dtype=np.uint8).reshape(-1, 1) % 2], axis=1)
    rows, cols = M.shape
    r = 0
    for c in range(cols - 1):
        piv = next((i for i in range(r, rows) if M[i, c]), None)
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        for i in range(rows):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return not any(M[i, -1] and not M[i, :-1].any() for i in range(rows))


def dense_class(T, support, G):
    """The class from the definitions: x invariant means x[g(q)] = x[q] for all g, q.
    Test 2 is written with face boundaries (x = e + sum of faces), not with cuts."""
    H = T.H()
    e = np.zeros(T.n, dtype=np.uint8)
    e[list(support)] = 1
    s = H @ e % 2
    inv = []
    for g in G:
        P = np.zeros((T.n, T.n), dtype=np.uint8)
        for q in range(T.n):
            P[q, q] ^= 1
            P[q, g.ep[q]] ^= 1
        inv.append(P)
    inv = np.concatenate(inv)
    if not gf2_solvable(np.concatenate([H, inv]), np.concatenate([s, np.zeros(len(inv), dtype=np.uint8)])):
        return NO_INV
    B = np.zeros((T.n, T.m), dtype=np.uint8)  # column f = boundary of face f
    for f, edges in enumerate(T.faces):
        B[list(edges), f] = 1
    # x = e + B z invariant  <=>  inv (B z) = inv e
    return IN_COSET if gf2_solvable(inv @ B % 2, inv @ e % 2) else WRONG_COSET


# -- the lattice and the group --------------------------------------------------
def test_indexing_is_the_projects(tori):
    from msd.enum.toric import ToricCode
    for d in (5, 7):
        T, code = tori[d], ToricCode(d)
        assert np.array_equal(T.H(), code.H_Z())
        for f in range(T.m):
            assert sorted(T.faces[f]) == sorted(int(q) for q in code.face_q[f])
        assert sorted(T.cut_h) == [int(q) for q in np.flatnonzero(code.cut_h)]
        assert sorted(T.cut_v) == [int(q) for q in np.flatnonzero(code.cut_v)]
        assert T.describe((0, d * d), vertical="v") == code.describe((0, d * d))


def test_group_elements_are_distinct_automorphisms(tori):
    for d in (5, 6, 7):
        T = tori[d]
        H = T.H()
        assert len(T.group) == 8 * d * d
        assert len({g.ep for g in T.group}) == 8 * d * d
        for g in T.group:
            vp, ep = np.array(g.vp), np.array(g.ep)
            assert sorted(g.vp) == list(range(T.m)) and sorted(g.ep) == list(range(T.n))
            # H[g(v), g(q)] = H[v, q]
            assert np.array_equal(H[np.ix_(vp, ep)], H)


def test_the_lattice_maps_are_all_the_automorphisms():
    """Count the automorphisms of the d x d torus graph by search: 8 d^2 for d = 5, 6."""
    for d in (5, 6):
        T = r4.Torus(d)
        adj = [set() for _ in range(T.m)]
        for a, b in T.ends:
            adj[a].add(b)
            adj[b].add(a)
        order, seen = [0], {0}
        for u in order:  # breadth-first order: every later vertex has an earlier neighbour
            for w in sorted(adj[u]):
                if w not in seen:
                    seen.add(w)
                    order.append(w)

        def count(i, image, used):
            if i == len(order):
                return 1
            u = order[i]
            earlier = [w for w in adj[u] if w in image]
            total = 0
            for cand in adj[image[earlier[0]]]:
                if cand in used or any(cand not in adj[image[w]] for w in earlier):
                    continue
                image[u] = cand
                used.add(cand)
                total += count(i + 1, image, used)
                del image[u]
                used.discard(cand)
            return total

        assert sum(count(1, {0: v0}, {v0}) for v0 in range(T.m)) == 8 * d * d


def test_group_agrees_with_the_enumerator(tori):
    from msd.enum.symmetry import apply_group_element, canonical_form
    rng = random.Random(4)
    for d in (5, 7):
        T = tori[d]
        for _ in range(5):
            sup = tuple(sorted(rng.sample(range(T.n), 3)))
            mine = {tuple(sorted(g.ep[q] for q in sup)) for g in T.group}
            theirs = {apply_group_element(sup, d, op, tx, ty) for op in range(8) for tx in range(d) for ty in range(d)}
            assert mine == theirs
            assert T.support_stabiliser_order(sup) * len(mine) == 8 * d * d
            assert canonical_form(sup, d)[1] == T.support_stabiliser_order(canonical_form(sup, d)[0])


def test_parse_and_describe(tori):
    T = tori[5]
    assert T.parse("h(0,0)+u(0,0)") == (0, 25) == T.parse("h(0,0) + v(0,0)")
    assert T.parse("u(-1,5)") == (25 + 4,)
    assert T.describe(T.parse("h(1,2)+u(3,4)")) == "h(1,2)+u(3,4)"
    assert T.syndrome((0, 25)) == frozenset({1, 5})


# -- the classes ----------------------------------------------------------------
def test_weight_two_types(tori):
    for d in (5, 7, 9):
        T = tori[d]
        L = r4.classify(T, T.parse("h(0,0)+u(0,0)"))
        assert (L["group_order"], L["cls"]) == (4, NO_INV)
        assert sorted(L["local_witnesses"]) == sorted(L["syndrome"])
        pair = r4.classify(T, T.parse("h(0,0)+h(0,1)"))
        assert (pair["group_order"], pair["cls"]) == (8, NO_INV)
        assert len(pair["local_witnesses"]) == 4


def test_l_shape_one_map_at_a_time(tori):
    """Of the four maps that fix the L-shape syndrome, only one forbids every solution."""
    T = tori[5]
    sup = T.parse("h(0,0)+u(0,0)")
    G = r4.classify(T, sup)["group"]
    verdicts = [r4.classify(T, sup, syms=[g])["cls"] for g in G]
    assert sorted(verdicts) == sorted([IN_COSET, IN_COSET, IN_COSET, NO_INV])
    bad = G[verdicts.index(NO_INV)]
    assert all(bad.vp[v] == v for v in T.syndrome(sup))  # it fixes both unsatisfied vertices


def test_errors_min_sum_corrects_are_not_obstructed(tori):
    T = tori[9]
    assert r4.classify(T, T.parse("h(0,0)"))["cls"] == IN_COSET
    assert r4.classify(T, T.parse("h(0,0)+h(4,4)"))["cls"] == IN_COSET


def test_straight_four_string_is_not_explained_by_symmetry(tori):
    T = tori[9]
    res = r4.classify(T, T.parse("h(0,0)+h(1,0)+h(2,0)+h(3,0)"), want_solution=True)
    assert (res["group_order"], res["cls"]) == (4, IN_COSET)


def test_lightest_solutions_on_t5(tori):
    T = tori[5]
    sup = T.parse("h(0,0)+u(0,0)")
    G = r4.classify(T, sup)["group"]
    half_turn = next(g for g in G if r4.POINT_OPS[g.op][1] == "half-turn")
    res = r4.classify(T, sup, syms=[half_turn], want_solution=True)
    for edges, exact in (res["solution"], res["solution_in_coset"]):
        assert exact is True and T.syndrome(edges) == T.syndrome(sup)
        assert {half_turn.ep[q] for q in edges} == set(edges)
    assert len(res["solution"][0]) == 5 and not r4.same_coset(T, res["solution"][0], sup)
    assert len(res["solution_in_coset"][0]) == 10 and r4.same_coset(T, res["solution_in_coset"][0], sup)


def test_classes_agree_with_dense_linear_algebra(tori):
    """Orbit variables and cuts (the script) against x[g(q)] = x[q] and face boundaries (here)."""
    rng = random.Random(28)
    seen = set()
    T = tori[5]
    cases = [(T, sup) for sup in itertools.combinations(range(T.n), 2) if sup[0] == 0]
    cases += [(T, tuple(sorted(rng.sample(range(T.n), w)))) for w in (3, 4, 5, 6) for _ in range(12)]
    # clustered errors, whose syndromes keep some symmetry, on T5, the even size T6, and T7
    for d in (5, 6, 7):
        Td = tori[d]
        near = [q for q in range(Td.n) if set(Td.ends[q]) & {0, 1, d, d + 1}]
        cases += [(Td, tuple(sorted(rng.sample(near, w)))) for w in (2, 3, 4) for _ in range(12)]
    # two L-shapes half a torus apart on the even size T6: invariant solutions exist, all in other cosets
    cases.append((tori[6], tori[6].parse("h(0,0)+h(3,0)+u(0,0)+u(3,0)")))
    assert r4.classify(*cases[-1])["cls"] == WRONG_COSET
    for Td, sup in cases:
        res = r4.classify(Td, sup)
        assert res["cls"] == dense_class(Td, sup, res["group"]), (Td.d, sup)
        seen.add(res["cls"])
        for g in res["group"][:3]:
            assert r4.classify(Td, sup, syms=[g])["cls"] == dense_class(Td, sup, [g]), (Td.d, sup)
    assert seen == set(r4.CLASSES)  # all three classes were exercised


def test_gf2_system():
    sysm = r4.GF2System(3)
    assert sysm.add(0b0011 | 1 << 3, 0) is None      # x0 + x1 = 1
    assert sysm.add(0b0110, 1) is None               # x1 + x2 = 0
    assert sysm.add(0b0101 | 1 << 3, 2) is None      # x0 + x2 = 1, the sum of the first two
    x = sysm.solution()
    assert (x ^ x >> 1) & 1 == 1 and (x >> 1 ^ x >> 2) & 1 == 0
    assert sysm.add(0b0101, 3) == 0b1011             # x0 + x2 = 0: equations 0, 1 and 3 sum to 0 = 1


# -- the committed log ------------------------------------------------------------
def test_first_records_of_the_t9_log(tori):
    T = tori[9]
    recs, path = r4.read_ms_failures(os.path.join(ROOT, "results", "gate1", "failures_T9.jsonl"), 3)
    assert path.endswith(".gz") and [int(r["w"]) for r in recs].count(2) == 2 and len(recs) == 126
    for r in recs:
        sup = tuple(r["support"])
        assert T.describe(sup, vertical="v") == r["desc"]
        assert T.syndrome(sup) == frozenset(x + 9 * y for x, y in r["syndrome"])
        assert T.support_stabiliser_order(sup) * r["orbit_size"] == 648
    assert all(r4.classify(T, tuple(r["support"]))["cls"] == NO_INV for r in recs[:2])


def test_run_is_reproducible(tmp_path):
    a = r4.run(9, 3, os.path.join(ROOT, "results", "gate1"), str(tmp_path / "a"), lemma=False, max_iter=10)
    b = r4.run(9, 3, os.path.join(ROOT, "results", "gate1"), str(tmp_path / "b"), lemma=False, max_iter=10)
    assert a == b
    for name in ("classes_T9.csv", "summary_T9.md"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert "| 2 | 2 (486) | 2 (486) |" in a and "complete" in a


# -- Lemma 1 on the first author's decoder ------------------------------------------
def test_lemma_check_on_msd_ms(tori):
    from msd import ms
    T = tori[5]
    items = []
    for text in ("h(0,0)+u(0,0)", "h(0,0)+h(0,1)", "h(0,0)", "h(0,0)+h(2,0)"):
        sup = T.parse(text)
        items.append((sup, r4.classify(T, sup)["group"]))
    outputs, violations = r4.lemma_check(T, items, 12)
    assert violations == []
    assert outputs == [None, None, T.parse("h(0,0)"), T.parse("h(0,0)+h(2,0)")]
    # the check can fail: a map that does not fix the syndrome is caught
    sup = T.parse("h(0,0)+u(0,0)")
    wrong = [g for g in T.group if g.vp[1] not in T.syndrome(sup)][:1]
    assert r4.lemma_check(T, [(sup, wrong)], 12)[1]
    assert isinstance(ms.JIT_ENABLED, bool)
