"""Stabiliser-blowup (SB) pre-processing + MS, after du Crest-Mhalla-Savin,
"A blindness property of the Min-Sum decoding for the toric code",
arXiv:2406.14968v2, Sec. IV-B and Theorem 3 (reference row of the table).

Construction (their Fig. 6, in our conventions). For a plaquette p = f(x, y)
with corners c1 = v(x,y), c2 = v(x+1,y), c3 = v(x+1,y+1), c4 = v(x,y+1) and
edges q1 = h(x,y) [c1-c2], q2 = u(x+1,y) [c2-c3], q3 = h(x,y+1) [c4-c3],
q4 = u(x,y) [c1-c4]:

  * remove q1..q4 from the Tanner graph (they become inactive variables);
  * add four new variables x1..x4, x_i attached to corner c_i, standing for
    the parity of the two removed edges at c_i:
        x1 = q1 + q4,  x2 = q1 + q2,  x3 = q2 + q3,  x4 = q3 + q4;
  * add one new check m_p in the middle of p, joined to x1..x4, with
    syndrome 0 (x1 + x2 + x3 + x4 = 0 always).

MS runs on the modified graph with the same syndrome on the old checks. A
valid output (x1..x4 with even sum) is mapped back to the plaquette edges by
solving q_{i} + q_{i+1} = x_{i+1} cyclically: the two solutions differ by
the plaquette stabiliser, and we take the lighter one (q1 = 0 on a tie).
This gives a valid error on the original graph, unique up to the
stabiliser, as the paper states.

Greedy choice of plaquettes (their Sec. IV-B): three passes over the
plaquettes in lexicographic (index) order; a plaquette is blown up when its
syndrome pattern matches the pass and no edge-adjacent plaquette is already
blown up. The patterns:

  (i)   weight-2 degenerate syndromes with a guard: all four corners
        unsatisfied; or one diagonal pair unsatisfied, the other two corners
        satisfied, and an even number of unsatisfied checks among four
        outer checks (the paper's "diagonal condition", a corner case in
        which blowing up this plaquette would block the right one).
  (ii)  one diagonal pair unsatisfied, the other two corners satisfied,
        with no guard.
  (iii) weight-3 patterns: exactly one corner unsatisfied together with a
        specific outer check.

The text of the paper lists the conditions on checks c1..c16 of its Fig. 9
but the figure's labelling could not be read from the text, so the outer
checks in (i) and (iii) were RECONSTRUCTED here from the weight-3 failures
of MS (see README, "SB reconstruction") and validated against Theorem 3:
SB+MS corrects every error of weight <= 3 on T_7, T_9 and T_11. Where the
reconstruction differs from the paper, the weight-4 behaviour may differ
too; the row is a reference, not a result of ours.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from msd.toric import hedge_index, vedge_index, vertex_index

from .decoders import Outcome, _weight
from .ms import MSEngine, STATUS_NAMES
from .toric import ToricCode


class _Graph:
    """CSR Tanner graph built from an edge list (check, var)."""

    def __init__(self, n: int, m: int, pairs: Sequence[Tuple[int, int]]):
        pairs = sorted(pairs)
        chk = np.array([c for c, _ in pairs], dtype=np.int64)
        var = np.array([v for _, v in pairs], dtype=np.int64)
        self.n, self.m = n, m
        deg_c = np.bincount(chk, minlength=m)
        self.chk_ptr = np.zeros(m + 1, dtype=np.int64)
        self.chk_ptr[1:] = np.cumsum(deg_c)
        self.edge_var = var
        deg_v = np.bincount(var, minlength=n)
        self.var_ptr = np.zeros(n + 1, dtype=np.int64)
        self.var_ptr[1:] = np.cumsum(deg_v)
        self.var_edges = np.argsort(var, kind="stable").astype(np.int64)


def plaquette_data(code: ToricCode, f: int):
    d = code.d
    x, y = f % d, f // d
    corners = (vertex_index(d, x, y), vertex_index(d, x + 1, y),
               vertex_index(d, x + 1, y + 1), vertex_index(d, x, y + 1))
    edges = (hedge_index(d, x, y), vedge_index(d, x + 1, y),
             hedge_index(d, x, y + 1), vedge_index(d, x, y))
    return corners, edges


def _S(s: np.ndarray, d: int, x: int, y: int) -> int:
    return int(s[vertex_index(d, x, y)])


def _patterns(s: np.ndarray, d: int, f: int) -> Tuple[bool, bool, bool]:
    """(matches pass i, matches pass ii, matches pass iii) for plaquette f."""
    x, y = f % d, f // d
    c1, c2, c3, c4 = _S(s, d, x, y), _S(s, d, x + 1, y), _S(s, d, x + 1, y + 1), _S(s, d, x, y + 1)
    ncorner = c1 + c2 + c3 + c4
    diag_a = c2 and c4 and not c1 and not c3   # lower-right / upper-left
    diag_b = c1 and c3 and not c2 and not c4   # lower-left / upper-right
    # outer ring, relative coordinates (i, j) in {-1..2}^2 minus the corners
    # guard for the diagonal corner case: the four outer checks that extend
    # the diagonal's two "arms" beyond the plaquette (reconstructed)
    if diag_a:
        guard = (_S(s, d, x + 2, y) + _S(s, d, x + 1, y - 1) + _S(s, d, x - 1, y + 1) + _S(s, d, x, y + 2)) % 2 == 0
    elif diag_b:
        guard = (_S(s, d, x - 1, y) + _S(s, d, x, y - 1) + _S(s, d, x + 2, y + 1) + _S(s, d, x + 1, y + 2)) % 2 == 0
    else:
        guard = False
    pass_i = (ncorner == 4) or ((diag_a or diag_b) and guard)
    pass_ii = bool(diag_a or diag_b)
    # pass iii: one corner unsatisfied and the outer check two steps away
    # along the plaquette edge through that corner's opposite side
    pass_iii = False
    if ncorner == 1:
        pass_iii = _pass_iii(s, d, x, y, c1, c2, c3, c4)
    return pass_i, pass_ii, pass_iii


def _pass_iii(s, d, x, y, c1, c2, c3, c4) -> bool:
    """Weight-3 patterns (the bent 3-path, whose two syndrome vertices sit at
    a knight's-move offset (2, 1)): exactly one corner c_i of p unsatisfied,
    the target outer check at offset (2, 1) from c_i across p unsatisfied,
    and the guard, the outer check next to the target on p's side, satisfied.

    The paper's transcribed rules are of this form: c1 & ~c11 & c12,
    c4 & c11 & ~c12, c1 & ~c15 & c14, c2 & c15 & ~c14, i.e. the pairs
    (c11, c12) = ((2,0), (2,1)) and (c14, c15) = ((1,2), (0,2)) relative to
    c1, one of each pair the target and the other the guard. We use the
    same rule for all four corners (D_4-symmetric); the adjacency rule
    keeps the two plaquettes of the 2 x 1 box from both being blown up."""
    if c1:
        return bool((_S(s, d, x + 2, y + 1) and not _S(s, d, x + 2, y)) or
                    (_S(s, d, x + 1, y + 2) and not _S(s, d, x, y + 2)))
    if c2:
        return bool((_S(s, d, x - 1, y + 1) and not _S(s, d, x - 1, y)) or
                    (_S(s, d, x, y + 2) and not _S(s, d, x + 1, y + 2)))
    if c3:
        return bool((_S(s, d, x - 1, y) and not _S(s, d, x - 1, y + 1)) or
                    (_S(s, d, x, y - 1) and not _S(s, d, x + 1, y - 1)))
    if c4:
        return bool((_S(s, d, x + 2, y) and not _S(s, d, x + 2, y + 1)) or
                    (_S(s, d, x + 1, y - 1) and not _S(s, d, x, y - 1)))
    return False


def choose_blowups(code: ToricCode, s: np.ndarray, passes: Tuple[bool, bool, bool] = (True, True, True)) -> List[int]:
    """Greedy plaquette selection, three passes in order."""
    d = code.d
    chosen: List[int] = []
    blown = np.zeros(code.m, dtype=np.uint8)
    if not s.any():
        return chosen
    # candidate plaquettes: those with at least one unsatisfied vertex in
    # their 4x4 block (everything else cannot match)
    unsat = np.flatnonzero(s)
    cand = set()
    for v in unsat:
        vx, vy = int(v) % d, int(v) // d
        for i in range(-2, 2):
            for j in range(-2, 2):
                cand.add(((vx + i) % d) + d * ((vy + j) % d))
    cand = sorted(cand)
    pats = {f: _patterns(s, d, f) for f in cand}

    def adjacent_blown(f: int) -> bool:
        x, y = f % d, f // d
        for (i, j) in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            if blown[((x + i) % d) + d * ((y + j) % d)]:
                return True
        return False

    for p_idx in range(3):
        if not passes[p_idx]:
            continue
        for f in cand:
            if pats[f][p_idx] and not blown[f] and not adjacent_blown(f):
                blown[f] = 1
                chosen.append(f)
    return chosen


def build_blowup_graph(code: ToricCode, plaquettes: Sequence[int]):
    """(graph, active, syn_extension_len, mapping) for the blown-up Tanner graph.

    Variables 0..n-1 are the original qubits (the removed plaquette edges are
    inactive); variables n + 4 b + i are the new x_{i+1} of blow-up b. Checks
    0..m-1 are the vertices; check m + b is the middle check of blow-up b.
    """
    n, m = code.n, code.m
    B = len(plaquettes)
    pairs: List[Tuple[int, int]] = []
    removed = set()
    for f in plaquettes:
        _, edges = plaquette_data(code, f)
        removed.update(int(q) for q in edges)
    for c in range(m):
        for q in code.chk_q[c]:
            if int(q) not in removed:
                pairs.append((c, int(q)))
    for b, f in enumerate(plaquettes):
        corners, _ = plaquette_data(code, f)
        for i in range(4):
            xv = n + 4 * b + i
            pairs.append((int(corners[i]), xv))
            pairs.append((m + b, xv))
    g = _Graph(n + 4 * B, m + B, pairs)
    active = np.ones(n + 4 * B, dtype=np.uint8)
    for q in removed:
        active[q] = 0
    return g, active, removed


def map_back(code: ToricCode, plaquettes: Sequence[int], x_vals: np.ndarray, e_hat: np.ndarray) -> np.ndarray:
    """Fill the removed plaquette edges of e_hat from the new variables."""
    out = e_hat.copy()
    for b, f in enumerate(plaquettes):
        _, (q1, q2, q3, q4) = plaquette_data(code, f)
        x1, x2, x3, x4 = (int(x_vals[4 * b + i]) for i in range(4))
        assert (x1 + x2 + x3 + x4) % 2 == 0
        # x2 = q1 + q2, x3 = q2 + q3, x4 = q3 + q4, x1 = q4 + q1
        sols = []
        for a in (0, 1):
            qq1 = a
            qq2 = qq1 ^ x2
            qq3 = qq2 ^ x3
            qq4 = qq3 ^ x4
            assert (qq4 ^ qq1) == x1
            sols.append((qq1 + qq2 + qq3 + qq4, (qq1, qq2, qq3, qq4)))
        sols.sort()
        qq1, qq2, qq3, qq4 = sols[0][1]
        out[q1], out[q2], out[q3], out[q4] = qq1, qq2, qq3, qq4
    return out


def decode_sb(engine: MSEngine, code: ToricCode, s: np.ndarray,
              passes: Tuple[bool, bool, bool] = (True, True, True), e=None) -> Outcome:
    out = _decode_sb(engine, code, s, passes)
    if e is not None:
        cls = code.classify(e, out.e_hat)
        out.info["cols"] = {"SB": cls}
        out.info["cls"] = cls
    return out


def _decode_sb(engine, code, s, passes):
    plaquettes = choose_blowups(code, s, passes)
    if not plaquettes:
        r = engine.run(s)
        info = {"blowups": [], "iterations": r.iterations, "ms_status": STATUS_NAMES[r.status]}
        return Outcome(r.e_hat if r.converged else None, STATUS_NAMES[r.status], info)
    g, active, removed = build_blowup_graph(code, plaquettes)
    eng2 = MSEngine(g, engine.max_iter)
    syn = np.concatenate([np.asarray(s, dtype=np.uint8), np.zeros(len(plaquettes), dtype=np.uint8)])
    cq = sorted(removed)
    cv = [0] * len(cq)   # removed edges: inactive, value irrelevant (syndrome unchanged)
    r = eng2.run(syn, cq, cv)
    info = {"blowups": list(plaquettes), "iterations": r.iterations, "ms_status": STATUS_NAMES[r.status]}
    if not r.converged:
        return Outcome(None, STATUS_NAMES[r.status], info)
    e_hat = map_back(code, plaquettes, r.e_hat[code.n:], r.e_hat[:code.n])
    return Outcome(e_hat, "converged", info)
