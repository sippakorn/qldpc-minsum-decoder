"""Tests for msd/ms.py (NB2, Lesson 2).

Run:  pytest tests/test_ms.py -q
Each group tests one TODO, so you can work through them in order:
    pytest tests/test_ms.py -q -k plumbing   # supplied code: passes before you start
    pytest tests/test_ms.py -q -k check      # TODO 1  check_node
    pytest tests/test_ms.py -q -k variable   # TODO 2  variable_update
    pytest tests/test_ms.py -q -k decision   # TODO 3  hard_decision
    pytest tests/test_ms.py -q -k flooding   # TODO 4  flooding_decode (uses 1-3)
    pytest tests/test_ms.py -q -k toric      # TODO 4 on T5; skipped until NB1 TODO 1 works
    pytest tests/test_ms.py -q -k serial     # TODO 5 (optional); skipped until written
Debug a kernel as plain Python (print and breakpoints work):
    MSD_NO_JIT=1 pytest tests/test_ms.py -q -x -k check

Expected numbers come from the hand computations in the Lesson 2 notes; the
notes say which section each one belongs to.
"""

import itertools
from fractions import Fraction

import numpy as np
import pytest

from msd import ms
from msd.ms import (
    all_solutions,
    block_map,
    bowtie5,
    check_node,
    flooding_decode,
    hamming74,
    hard_decision,
    make_ms_decoder,
    min_marginals,
    min_sum,
    min_weight_solutions,
    posterior_marginals,
    regular36,
    square4,
    sum_product_dense,
    tanner_graph,
    variable_update,
)
from msd.toric import gf2_rank, hedge_index, syndrome_of, vedge_index


def vec(n, support):
    e = np.zeros(n, dtype=np.uint8)
    e[list(support)] = 1
    return e


def syn(H, support):
    return syndrome_of(H, vec(H.shape[1], support))


def support(v):
    return tuple(int(i) for i in np.flatnonzero(v))


def random_tree_code(seed):
    """A random Tanner graph that is a tree, all check degrees in 2..4."""
    rng = np.random.default_rng(seed)
    rows = [list(range(int(rng.integers(2, 5))))]
    n = len(rows[0])
    for _ in range(int(rng.integers(1, 5))):
        anchor = int(rng.integers(0, n))
        new = list(range(n, n + int(rng.integers(1, 4))))
        n += len(new)
        rows.append([anchor] + new)
    H = np.zeros((len(rows), n), dtype=np.uint8)
    for c, r in enumerate(rows):
        H[c, r] = 1
    return H


# ---------------------------------------------------------------------------
# Supplied plumbing (should pass before you write anything)
# ---------------------------------------------------------------------------


def test_plumbing_tanner_graph_of_b5():
    g = tanner_graph(bowtie5())
    assert (g.n, g.m, g.E) == (5, 2, 6)
    assert g.chk_ptr.tolist() == [0, 3, 6]
    assert list(zip(g.edge_chk.tolist(), g.edge_var.tolist())) == [(0, 0), (0, 1), (0, 2), (1, 2), (1, 3), (1, 4)]
    assert g.var_ptr.tolist() == [0, 1, 2, 4, 5, 6]
    assert g.var_edges.tolist() == [0, 1, 2, 3, 4, 5]
    with pytest.raises(ValueError):
        tanner_graph(np.array([[1, 0], [1, 1]], dtype=np.uint8))


def test_plumbing_example_codes():
    H = hamming74()
    assert H.shape == (3, 7) and gf2_rank(H) == 3
    for j in range(7):
        assert int(sum(int(H[i, j]) << i for i in range(3))) == j + 1
    S = square4()
    assert (S.sum(0) == 2).all() and (S.sum(1) == 2).all() and gf2_rank(S) == 3
    R = regular36()
    assert R.shape == (15, 30) and (R.sum(0) == 3).all() and (R.sum(1) == 6).all()
    overlap = R.T.astype(int) @ R.astype(int)
    np.fill_diagonal(overlap, 0)
    assert overlap.max() == 1, "no 4-cycles"
    assert gf2_rank(R) == 11


def test_plumbing_brute_force_on_b5():
    B = bowtie5()
    assert all_solutions(B, (1, 1)).shape == (8, 5)
    assert block_map(B, (1, 1)) == [(2,)]
    assert block_map(B, (1, 0)) == [(0,), (1,)]
    pm = posterior_marginals(B, (1, 1), 0.25)
    assert np.allclose(pm, [4 / 13, 4 / 13, 25 / 52, 4 / 13, 4 / 13])
    W0, W1 = min_marginals(B, (1, 1))
    assert W0.tolist() == [1, 1, 2, 1, 1] and W1.tolist() == [2, 2, 1, 2, 2]
    assert min_weight_solutions(hamming74(), [1, 1, 1], 2) == [(6,)]


def test_plumbing_sum_product_is_exact_on_the_tree_b5():
    B = bowtie5()
    lam = sum_product_dense(B, (1, 1), 0.25, 3)
    # Notes section 4: Lambda_0 = ln(9/5) after t = 1, ln(9/4) from t = 2; Lambda_2 = ln(27/25).
    assert np.isclose(lam[1, 0], np.log(9 / 5)) and np.isclose(lam[2, 0], np.log(9 / 4))
    assert np.isclose(lam[1, 2], np.log(27 / 25)) and np.isclose(lam[3, 2], np.log(27 / 25))
    assert np.allclose(1 / (1 + np.exp(lam[2])), posterior_marginals(B, (1, 1), 0.25))


# ---------------------------------------------------------------------------
# TODO 1: check_node
# ---------------------------------------------------------------------------

CHECK_CASES = [
    # (incoming v2c, s, expected c2v), notes section 6
    ([3, -1, 2], 0, [-1, 2, -1]),
    ([3, -1, 2], 1, [1, -2, 1]),
    ([0, 5, -2], 0, [-2, 0, 0]),          # a zero input zeroes every other output
    ([2, 2, -3], 0, [-2, -2, 2]),         # tied minima
    ([4, -7], 1, [7, -4]),                # degree 2: pass the other message on
    ([1, 1, 1], 1, [-1, -1, -1]),         # B5, check c0, iteration 1
    ([-4, -6, -3, -3, 5, 5], 0, [-3, -3, -3, -3, 3, 3]),
    ([7, -2, 9, 4, -5, 3], 1, [-2, 3, -2, -2, 2, -2]),
]


@pytest.mark.parametrize("v2c, s, expected", CHECK_CASES)
def test_check_node_cases(v2c, s, expected):
    v = np.array(v2c, dtype=np.int64)
    out = np.zeros(len(v), dtype=np.int64)
    check_node(v, 0, len(v), s, out)
    assert out.tolist() == expected
    assert v.tolist() == v2c, "check_node must not change its input"


def test_check_node_touches_only_its_own_edges():
    v = np.array([9, 9, 3, -1, 2, 9], dtype=np.int64)
    out = np.full(6, 123, dtype=np.int64)
    check_node(v, 2, 5, 0, out)
    assert out.tolist() == [123, 123, -1, 2, -1, 123]


def test_check_node_flipping_s_flips_every_output():
    rng = np.random.default_rng(0)
    for _ in range(50):
        deg = int(rng.integers(2, 8))
        v = rng.integers(-9, 10, size=deg).astype(np.int64)
        a = np.zeros(deg, dtype=np.int64)
        b = np.zeros(deg, dtype=np.int64)
        check_node(v, 0, deg, 0, a)
        check_node(v, 0, deg, 1, b)
        assert (a == -b).all()

def test_check_node_ignores_other_checks():
    v = np.array([1, 1, 2, 0, 1, 1], dtype=np.int64)   # c0: edges 0-2, c1: edges 3-5
    out = np.zeros(6, dtype=np.int64)
    check_node(v, 0, 3, 1, out)
    check_node(v, 3, 6, 0, out)
    assert out.tolist() == [-1, -1, -1, 1, 0, 0]

# ---------------------------------------------------------------------------
# TODO 2: variable_update
# ---------------------------------------------------------------------------


def test_variable_update_b5_after_one_check_update():
    g = tanner_graph(bowtie5())
    llr = np.ones(5, dtype=np.int64)
    c2v = np.full(6, -1, dtype=np.int64)        # notes section 6: s = (1, 1), t = 1
    v2c = np.zeros(6, dtype=np.int64)
    lam = np.zeros(5, dtype=np.int64)
    variable_update(g, llr, c2v, v2c, lam)
    assert lam.tolist() == [0, 0, -1, 0, 0]
    assert v2c.tolist() == [1, 1, 0, 0, 1, 1]


def test_variable_update_degree_three_and_degree_zero():
    # bit 0 in three checks, bits 1-3 in one each, bit 4 in none
    H = np.array([[1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [1, 0, 0, 1, 0]], dtype=np.uint8)
    g = tanner_graph(H)
    llr = np.array([2, 2, 2, 2, 5], dtype=np.int64)
    c2v = np.array([-3, 1, 4, 0, 1, -2], dtype=np.int64)  # edges (0,0),(0,1),(1,0),(1,2),(2,0),(2,3)
    v2c = np.zeros(6, dtype=np.int64)
    lam = np.zeros(5, dtype=np.int64)
    variable_update(g, llr, c2v, v2c, lam)
    assert lam.tolist() == [4, 3, 2, 0, 5]
    assert v2c.tolist() == [7, 2, 0, 2, 3, 2]


# ---------------------------------------------------------------------------
# TODO 3: hard_decision
# ---------------------------------------------------------------------------


def test_decision_is_value_based():
    lam = np.array([-2, 0, 3, -1, 0, 7], dtype=np.int64)
    e_hat = np.full(6, 9, dtype=np.uint8)
    hard_decision(lam, e_hat)
    assert e_hat.tolist() == [1, 0, 0, 1, 0, 0]
    assert e_hat.dtype == np.uint8


# ---------------------------------------------------------------------------
# TODO 4: flooding_decode (through the min_sum front end)
# ---------------------------------------------------------------------------


def test_flooding_zero_syndrome_stops_at_t0():
    r = min_sum(hamming74(), [0, 0, 0], log=True)
    assert r.converged and r.iterations == 0 and not r.e_hat.any()
    assert r.lam_log.tolist() == [[1] * 7]


def test_flooding_b5_s11_message_log():
    r = min_sum(bowtie5(), (1, 1), max_iter=4, log=True, stop=False)
    assert r.lam_log.tolist() == [[1, 1, 1, 1, 1], [0, 0, -1, 0, 0], [1, 1, -1, 1, 1],
                                  [1, 1, -1, 1, 1], [1, 1, -1, 1, 1]]
    assert r.c2v_log[0].tolist() == [0] * 6
    assert r.c2v_log[1].tolist() == [-1] * 6
    assert r.c2v_log[2].tolist() == [0, 0, -1, -1, 0, 0]
    stopped = min_sum(bowtie5(), (1, 1), log=True)
    assert stopped.converged and stopped.iterations == 1 and support(stopped.e_hat) == (2,)
    assert stopped.lam_log.shape == (2, 5)


def test_flooding_b5_s10_is_a_tie():
    r = min_sum(bowtie5(), (1, 0), max_iter=4, log=True, stop=False)
    assert r.lam_log.tolist() == [[1, 1, 1, 1, 1], [0, 0, 1, 2, 2], [0, 0, 1, 1, 1],
                                  [0, 0, 1, 1, 1], [0, 0, 1, 1, 1]]
    stopped = min_sum(bowtie5(), (1, 0), max_iter=30)
    assert stopped.e_hat is None and not stopped.converged and stopped.iterations == 30
    assert not stopped.last.any()


@pytest.mark.parametrize("seed", range(12))
def test_flooding_on_trees_gives_min_marginals(seed):
    """Exercise E2 in code: on a tree, Lambda_v -> W1 - W0 (lambda = 1)."""
    H = random_tree_code(seed)
    m, n = H.shape
    for bits in itertools.product((0, 1), repeat=m):
        s = np.array(bits, dtype=np.uint8)
        W0, W1 = min_marginals(H, s)
        r = min_sum(H, s, max_iter=n + 2, stop=False, log=True)
        assert r.lam_log[-1].tolist() == (W1 - W0).astype(int).tolist(), (seed, bits)


@pytest.mark.parametrize("H, s", [(bowtie5(), (1, 1)), (hamming74(), (1, 0, 1)), (square4(), (1, 0, 1, 0))])
def test_flooding_scale_invariance(H, s):
    one = min_sum(H, s, llr=1, max_iter=8, stop=False, log=True)
    seven = min_sum(H, s, llr=7, max_iter=8, stop=False, log=True)
    assert np.array_equal(seven.lam_log, 7 * one.lam_log)
    assert np.array_equal(seven.c2v_log, 7 * one.c2v_log)


def test_flooding_hamming_single_flips():
    H = hamming74()
    expected = {0: (2, (0,)), 1: (2, (1,)), 2: (1, (2,)), 3: (2, (3,)),
                4: (1, (4,)), 5: (1, (5,)), 6: (1, (2, 4, 5, 6))}   # notes section 8
    for j, (t, sup) in expected.items():
        r = min_sum(H, syn(H, (j,)), max_iter=20)
        assert r.converged and r.iterations == t and support(r.e_hat) == sup, j


def test_flooding_regular36_against_ml():
    H = regular36()
    g = tanner_graph(H)
    for j in range(30):
        r = min_sum(g, syn(H, (j,)), max_iter=20)
        assert r.converged and r.iterations == 1 and support(r.e_hat) == (j,)
    unique = 0
    for sup in itertools.combinations(range(30), 2):
        s = syn(H, sup)
        ml = min_weight_solutions(H, s, 2)
        if len(ml) == 1:
            unique += 1
            r = min_sum(g, s, max_iter=20)
            assert r.converged and support(r.e_hat) == ml[0] == sup
    assert unique == 210


def test_flooding_square_never_settles():
    r = min_sum(square4(), (1, 0, 1, 0), max_iter=40, log=True)
    assert not r.converged and r.e_hat is None
    assert (r.lam_log == r.lam_log[:, :1]).all(), "all four edges stay equal"
    assert r.lam_log[:9, 0].tolist() == [1, 1, -1, -1, 1, 1, -1, -1, 1]


def test_flooding_decoder_wrapper():
    dec = make_ms_decoder(hamming74())
    assert support(dec(np.array([1, 0, 0], dtype=np.uint8))) == (0,)
    assert make_ms_decoder(bowtie5(), max_iter=10)(np.array([1, 0], dtype=np.uint8)) is None

def test_flooding_logs_the_iteration_it_stops_on():
    r = min_sum(bowtie5(), (1, 1), log=True)
    assert r.iterations == 1
    assert r.lam_log.tolist() == [[1, 1, 1, 1, 1], [0, 0, -1, 0, 0]]
    assert r.c2v_log.tolist() == [[0] * 6, [-1] * 6]


def test_flooding_never_runs_more_than_max_iter():
    H = hamming74()
    r = min_sum(H, syn(H, (0,)), max_iter=1)    # this flip needs 2 iterations
    assert not r.converged and r.iterations == 1

# ---------------------------------------------------------------------------
# TODO 4 on the toric code (needs NB1 TODO 1, toric_checks)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def t5():
    from msd.toric import toric_checks
    try:
        H_Z, H_X = toric_checks(5)
    except NotImplementedError:
        pytest.skip("needs NB1 TODO 1 (toric_checks)")
    return H_Z, H_X


def test_toric_t5_lshape_oscillates(t5):
    H_Z, _ = t5
    d = 5
    four = [hedge_index(d, 0, 0), vedge_index(d, 1, 0), hedge_index(d, 0, 1), vedge_index(d, 0, 0)]
    r = min_sum(H_Z, syn(H_Z, four[:2]), max_iter=100, log=True)
    assert not r.converged and r.iterations == 100
    pattern = [1, 1, -1, -1] * 4
    for v in four:
        assert r.lam_log[:16, v].tolist() == pattern
    others = np.delete(r.lam_log, four, axis=1)
    assert others.min() >= 1, "only the four plaquette edges ever go negative"


def test_toric_t5_weight_one_and_two(t5):
    H_Z, H_X = t5
    g = tanner_graph(H_Z)
    n = 50
    for j in range(n):
        r = min_sum(g, syn(H_Z, (j,)), max_iter=50)
        assert r.converged and support(r.e_hat) == (j,)
    rank_x = gf2_rank(H_X)
    half_plaquettes = {tuple(sorted(p)) for f in range(25)
                       for p in itertools.combinations(np.flatnonzero(H_X[f]).tolist(), 2)}
    failures = []
    for sup in itertools.combinations(range(n), 2):
        e = vec(n, sup)
        r = min_sum(g, syndrome_of(H_Z, e), max_iter=100)
        if r.e_hat is None or gf2_rank(np.vstack([H_X, e ^ r.e_hat])) != rank_x:
            failures.append(sup)
    assert len(failures) == 150
    assert set(failures) == half_plaquettes


# ---------------------------------------------------------------------------
# TODO 5 (optional): serial_decode
# ---------------------------------------------------------------------------


def serial_or_skip(*args, **kwargs):
    try:
        return min_sum(*args, schedule="serial", **kwargs)
    except NotImplementedError:
        pytest.skip("TODO 5 (optional) not written yet")


def test_serial_square_orders():
    s = (1, 0, 1, 0)
    r = serial_or_skip(square4(), s, max_iter=20, order=[0, 1, 2, 3], log=True)
    assert r.converged and r.iterations == 2 and support(r.e_hat) == (2, 3)
    assert r.lam_log.tolist() == [[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, -1, -1]]
    r = serial_or_skip(square4(), s, max_iter=20, order=[1, 0, 2, 3])
    assert r.converged and r.iterations == 1 and support(r.e_hat) == (2, 3)
    r = serial_or_skip(square4(), s, max_iter=20, order=[0, 2, 1, 3], log=True)
    assert not r.converged and (r.lam_log[1:] == 0).all()


def test_serial_on_trees_lands_on_a_minimum_weight_solution():
    """Where flooding has a tie (W1 = W0) a serial sweep can still settle:
    the schedule breaks the tie, and what it settles on has minimum weight."""
    settled_on_a_tie = 0
    for seed in range(6):
        H = random_tree_code(seed)
        m, n = H.shape
        for bits in itertools.product((0, 1), repeat=m):
            s = np.array(bits, dtype=np.uint8)
            W0, W1 = min_marginals(H, s)
            r = serial_or_skip(H, s, max_iter=n + 2)
            if r.converged:
                assert r.e_hat.sum() == all_solutions(H, s).sum(1).min()
                settled_on_a_tie += int((W1 == W0).any())
    assert settled_on_a_tie == 5
