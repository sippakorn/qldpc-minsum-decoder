"""NB2 / Lesson 2: integer syndrome-based min-sum with a flooding schedule.

Conventions, fixed for the whole project (Lesson 2 notes, sections 6 and 9;
study log, Standing rules):

    LLR        Lambda_v = log P(e_v = 0 | ...) / P(e_v = 1 | ...): positive means
               "no error", negative means "flip".
    prior      lambda_v = log((1 - p) / p). With a uniform prior min-sum does not
               depend on the value (scale invariance, notes section 7), so we use
               lambda_v = 1 and every message is an integer.
    syndrome   s_c in {0, 1}; check c holds for e iff sum_{v in c} e_v = s_c mod 2.
    check      mu_{c->v} = (-1)^{s_c} * prod_{v' != v} sgn(mu_{v'->c})
                                      * min_{v' != v} |mu_{v'->c}|
    variable   Lambda_v = lambda_v + sum_{c ∋ v} mu_{c->v}
               mu_{v->c} = Lambda_v - mu_{c->v}      (all checks of v except c)
    decision   e_hat_v = 1 iff Lambda_v < 0. Lambda_v = 0 means "no error"
               (value-based, notes section 9).
    schedule   flooding: every check from the old variable messages, then
               every variable. Stop at the first iteration t >= 1 with
               H e_hat = s (t = 0 when s = 0).

The Tanner graph is stored as edge arrays (see `tanner_graph`): edge k joins
check edge_chk[k] and variable edge_var[k]; the edges of check c are
chk_ptr[c] .. chk_ptr[c+1]-1, and the edges of variable v are
var_edges[var_ptr[v] .. var_ptr[v+1]-1]. Messages live on edges:
v2c[k] = mu_{v->c}, c2v[k] = mu_{c->v}, both int64.

The functions marked TODO are written by Sippakorn (IEEE AI policy: core
research functions are the author's own). Everything else is supplied
plumbing. Run `pytest tests/test_ms.py -q` until it is green.

Debugging tip: `MSD_NO_JIT=1 pytest tests/test_ms.py -q -x` runs every kernel as
plain Python, so print() and breakpoints work inside them.
"""

from __future__ import annotations

import itertools
import os
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

Decoder = Callable[[np.ndarray], Optional[np.ndarray]]

# ---------------------------------------------------------------------------
# numba, with a plain-Python fallback (supplied)
# ---------------------------------------------------------------------------

_NO_JIT = os.environ.get("MSD_NO_JIT", "") not in ("", "0")
try:  # pragma: no cover - depends on the environment
    if _NO_JIT:
        raise ImportError
    import numba

    def jit(f):
        """numba.njit(cache=True), or the plain function when numba is off."""
        return numba.njit(cache=True)(f)

    JIT_ENABLED = True
except ImportError:  # pragma: no cover

    def jit(f):
        return f

    JIT_ENABLED = False


# ---------------------------------------------------------------------------
# The Tanner graph as edge arrays (supplied)
# ---------------------------------------------------------------------------


class Tanner(NamedTuple):
    n: int                 # variables (bits, qubits)
    m: int                 # checks
    E: int                 # edges = number of ones in H
    chk_ptr: np.ndarray    # int64[m+1]: edges of check c are chk_ptr[c] .. chk_ptr[c+1]-1
    edge_chk: np.ndarray   # int64[E]:   check of edge k
    edge_var: np.ndarray   # int64[E]:   variable of edge k
    var_ptr: np.ndarray    # int64[n+1]: var_edges[var_ptr[v] .. var_ptr[v+1]-1] are v's edges
    var_edges: np.ndarray  # int64[E]:   edge ids grouped by variable, checks ascending


def tanner_graph(H: np.ndarray) -> Tanner:
    """Edge arrays of the Tanner graph of a 0/1 matrix H (m x n).

    Edges are numbered in row-major order of the ones of H: check by check, and
    within a check by increasing variable. Every check must have degree >= 2
    (a degree-1 check would send an infinite message).
    """
    H = np.asarray(H) % 2
    m, n = H.shape
    rows, cols = np.nonzero(H)  # row-major order
    deg_c = np.bincount(rows, minlength=m)
    if m and deg_c.min() < 2:
        bad = [int(c) for c in np.flatnonzero(deg_c < 2)]
        raise ValueError(f"checks {bad} have degree < 2")
    chk_ptr = np.zeros(m + 1, dtype=np.int64)
    chk_ptr[1:] = np.cumsum(deg_c)
    order = np.lexsort((rows, cols))  # by variable, then check
    deg_v = np.bincount(cols, minlength=n)
    var_ptr = np.zeros(n + 1, dtype=np.int64)
    var_ptr[1:] = np.cumsum(deg_v)
    return Tanner(
        n=int(n), m=int(m), E=int(rows.size),
        chk_ptr=chk_ptr,
        edge_chk=rows.astype(np.int64),
        edge_var=cols.astype(np.int64),
        var_ptr=var_ptr,
        var_edges=order.astype(np.int64),
    )


@jit
def syndrome_matches(g, e_hat, syn):
    """True iff H e_hat = syn (mod 2)."""
    for c in range(g.m):
        par = 0
        for k in range(g.chk_ptr[c], g.chk_ptr[c + 1]):
            par ^= e_hat[g.edge_var[k]]
        if par != syn[c]:
            return False
    return True


# ---------------------------------------------------------------------------
# TODO 1: the check-node rule for one check
# ---------------------------------------------------------------------------


@jit
def check_node(v2c, a, b, s, c2v):
    """Syndrome-based min-sum rule for ONE check, whose edges are a .. b-1.

    For every edge k in a .. b-1 write
        c2v[k] = (-1)^s * prod_{j != k} sgn(v2c[j]) * min_{j != k} |v2c[j]|,
    with j running over a .. b-1. Leave every other entry of c2v alone.
    Take sgn(0) = +1; it cannot matter, because a 0 among the inputs makes the
    min 0 for every other edge (notes section 9).

    Integers in, integers out (int64). One pass for the two smallest
    magnitudes and the sign parity is enough; a double loop is also fine.
    """
    for k in range(a,b):
        prod = 1
        y = np.zeros(b-a-1, dtype=np.int64)
        for j in range(a,b):
            if k != j:
                x = np.delete(v2c[a:b],k-a)
                y = np.abs(x)
                prod = prod * np.sign(v2c[j]) 

        #print("prod")
        #print(prod)
        if s == 0:
            c2v[k] = prod * y.min()
        else:
            c2v[k] = -1 * prod * y.min()


@jit
def check_update(g, syn, v2c, c2v):
    """Flooding check half-iteration: check_node on every check (supplied)."""
    for c in range(g.m):
        check_node(v2c, g.chk_ptr[c], g.chk_ptr[c + 1], syn[c], c2v)


# ---------------------------------------------------------------------------
# TODO 2: the variable-node rule
# ---------------------------------------------------------------------------


@jit
def variable_update(g, llr, c2v, v2c, lam):
    """Variable half-iteration, for every variable v:
        lam[v]  = llr[v] + sum of c2v over the edges of v
        v2c[k]  = lam[v] - c2v[k]          for each edge k of v
    (the second line is lambda_v plus the messages from all OTHER checks).
    Use g.var_ptr and g.var_edges to find the edges of v.
    """
    for v in range(g.n):
        sum_c2v_k = 0
        for i in g.var_edges[g.var_ptr[v]:g.var_ptr[v+1]]:
            sum_c2v_k = sum_c2v_k + c2v[i]
        lam[v] = llr[v] + sum_c2v_k

        for k in g.var_edges[g.var_ptr[v]:g.var_ptr[v+1]]:
            v2c[k] = lam[v] - c2v[k]
            

# ---------------------------------------------------------------------------
# TODO 3: the value-based hard decision
# ---------------------------------------------------------------------------


@jit
def hard_decision(lam, e_hat):
    """e_hat[v] = 1 if lam[v] < 0 else 0 (uint8). An LLR of exactly 0 is "no error"."""
    e_hat[:] = [1 if l < 0 else 0 for l in lam]


# ---------------------------------------------------------------------------
# TODO 4: the flooding decoder with the stopping rule and logging
# ---------------------------------------------------------------------------


@jit
def flooding_decode(g, syn, llr, max_iter, stop, lam_log, c2v_log):
    """Flooding min-sum. Returns (e_hat, t, converged).

    syn      uint8[m]   the syndrome
    llr      int64[n]   the prior LLRs lambda_v (all 1 for a uniform prior)
    lam_log  int64[max_iter + 1, n] or shape (0, n): if it has rows, write
             lam_log[t] = Lambda after iteration t, with row 0 = llr
    c2v_log  int64[max_iter + 1, E] or shape (0, E): the same for c2v,
             with row 0 = all zeros
    stop     True: the stopping rule below. False: run all max_iter
             iterations (to watch Lambda settle on a tree), then return
             (e_hat, max_iter, syndrome_matches(...)).

    1. e_hat = 0 (uint8[n]); lam = llr; v2c[k] = llr[edge_var[k]]; c2v = 0.
       Log row 0. If e_hat already matches syn, return (e_hat, 0, True).
    2. For t = 1 .. max_iter: check_update, variable_update, hard_decision,
       log row t, and (if stop) return (e_hat, t, True) as soon as
       syndrome_matches.
    3. Otherwise return (e_hat, max_iter, syndrome_matches(...)): with stop
       = True that is False, the last decision, not converged.
    """
    t = 0
    e_hat = np.zeros(g.n , dtype=np.uint8)
    lam = np.copy(llr)
    v2c = [llr[g.edge_var[k]] for k in range(g.E)]
    c2v = np.zeros(g.E, dtype=np.int64)
    if lam_log.shape[0] > 0:
        lam_log[0] = lam
    if c2v_log.shape[0] > 0:
        c2v_log[0] = c2v

    if stop and syndrome_matches(g,e_hat,syn):     # new
        return e_hat, t, True                      # new

    while t < max_iter:
        check_update(g,syn,v2c,c2v)
        variable_update(g,llr,c2v,v2c,lam)
        hard_decision(lam, e_hat)
        t = t + 1
        if lam_log.shape[0] > 0:
            lam_log[t] = lam
        if c2v_log.shape[0] > 0:
            c2v_log[t] = c2v
        if stop and syndrome_matches(g,e_hat,syn): 
            return e_hat, t, True

    return e_hat, t, syndrome_matches(g,e_hat,syn)


# ---------------------------------------------------------------------------
# TODO 5 (optional, Exercise E5): a serial schedule
# ---------------------------------------------------------------------------


@jit
def serial_decode(g, syn, llr, max_iter, order, lam_log):
    """Serial (check-by-check) min-sum. Returns (e_hat, t, converged).

    One iteration = one sweep over the checks in the sequence `order`
    (int64 array, a permutation of 0..m-1). For each check c in turn:
        1. for its edges k:   v2c[k] = lam[edge_var[k]] - c2v[k]
        2. check_node(v2c, chk_ptr[c], chk_ptr[c+1], syn[c], c2v)
        3. for its edges k:   lam[edge_var[k]] += new c2v[k] - old c2v[k]
    so later checks in the same sweep already see the new values. Start from
    lam = llr and c2v = 0. After each sweep: hard_decision, log lam_log[t]
    (row 0 = llr, as in flooding_decode), and stop if the syndrome matches.
    """
    raise NotImplementedError("TODO 5 (NB2, optional): the serial decoder")


# ---------------------------------------------------------------------------
# Python front end (supplied)
# ---------------------------------------------------------------------------


class MSResult(NamedTuple):
    e_hat: Optional[np.ndarray]  # the correction, or None if not converged
    iterations: int              # t at which it stopped
    converged: bool
    last: np.ndarray             # the last hard decision (also when not converged)
    lam_log: Optional[np.ndarray]  # (iterations + 1, n) when log=True
    c2v_log: Optional[np.ndarray]  # (iterations + 1, E) when log=True (flooding only)


_OVERFLOW = 2**60


def _as_graph(H_or_g) -> Tanner:
    return H_or_g if isinstance(H_or_g, Tanner) else tanner_graph(H_or_g)


def _prior(g: Tanner, llr) -> np.ndarray:
    if np.isscalar(llr):
        return np.full(g.n, int(llr), dtype=np.int64)
    out = np.asarray(llr, dtype=np.int64)
    if out.shape != (g.n,):
        raise ValueError(f"llr must be a scalar or have shape ({g.n},)")
    return out.copy()


def min_sum(H_or_g, s, llr=1, max_iter: int = 100, log: bool = False,
            schedule: str = "flooding", order: Optional[Sequence[int]] = None,
            stop: bool = True) -> MSResult:
    """Run min-sum on syndrome s. H_or_g is a 0/1 matrix or a Tanner graph.

    llr       a positive integer (uniform prior) or an int array of length n
    schedule  "flooding" (TODO 4) or "serial" (TODO 5, checks in `order`,
              default 0..m-1)
    log       keep Lambda (and, for flooding, c2v) after every iteration
    stop      False: no stopping rule, run all max_iter iterations (flooding)
    """
    g = _as_graph(H_or_g)
    syn = np.asarray(s, dtype=np.uint8) % 2
    prior = _prior(g, llr)
    rows = max_iter + 1 if log else 0
    lam_log = np.zeros((rows, g.n), dtype=np.int64)
    if schedule == "flooding":
        c2v_log = np.zeros((rows, g.E), dtype=np.int64)
        e_hat, t, ok = flooding_decode(g, syn, prior, max_iter, stop, lam_log, c2v_log)
    elif schedule == "serial":
        c2v_log = None
        perm = np.arange(g.m, dtype=np.int64) if order is None else np.asarray(order, dtype=np.int64)
        e_hat, t, ok = serial_decode(g, syn, prior, max_iter, perm, lam_log)
    else:
        raise ValueError("schedule must be 'flooding' or 'serial'")
    t = int(t)
    if log:
        lam_log = lam_log[: t + 1]
        if np.abs(lam_log).max(initial=0) > _OVERFLOW:
            raise OverflowError("messages above 2^60: lower max_iter (notes section 7)")
        if c2v_log is not None:
            c2v_log = c2v_log[: t + 1]
    e_hat = np.asarray(e_hat, dtype=np.uint8)
    return MSResult(e_hat if ok else None, t, bool(ok), e_hat,
                    lam_log if log else None, c2v_log if log else None)


def make_ms_decoder(H, llr=1, max_iter: int = 100, schedule: str = "flooding") -> Decoder:
    """Wrap min-sum as a decoder s -> e_hat or None, for NB1's coset_test and
    decoding_radius. The Tanner graph is built once."""
    g = tanner_graph(H)
    return lambda s: min_sum(g, s, llr=llr, max_iter=max_iter, schedule=schedule).e_hat


# ---------------------------------------------------------------------------
# Example codes (supplied)
# ---------------------------------------------------------------------------


def bowtie5() -> np.ndarray:
    """B5, the notes' tree code: two weight-3 checks sharing bit 2 (0-based).
    c0 = e0 + e1 + e2, c1 = e2 + e3 + e4."""
    return np.array([[1, 1, 1, 0, 0],
                     [0, 0, 1, 1, 1]], dtype=np.uint8)


def square4() -> np.ndarray:
    """The Square: one plaquette's 4 edges a, b, c, d = bits 0..3 in order
    around it; the 4 corners are the checks. Corner k touches bits k-1 and k
    (mod 4), so bit k joins corners k and k+1."""
    H = np.zeros((4, 4), dtype=np.uint8)
    for k in range(4):
        H[k, k] = 1
        H[k, (k - 1) % 4] = 1
    return H


def hamming74() -> np.ndarray:
    """Hamming [7, 4]: column j is the binary expansion of j + 1, least
    significant bit in row 0 (the convention of the Python detour, W1.1), so
    the syndrome of a single flip at position j reads j + 1 in binary."""
    j = np.arange(1, 8)
    return ((j[None, :] >> np.arange(3)[:, None]) & 1).astype(np.uint8)


# The 15 points and 30 lines of the projective space PG(3, 2) left after removing
# one spread (5 disjoint lines). Row = point = check, column = line = bit.
# Two lines meet in at most one point, so the Tanner graph has no 4-cycles.
_REG36_ROWS = [(0, 1, 2, 3, 4, 5), (6, 7, 8, 9, 10, 11), (12, 13, 14, 15, 16, 17), (0, 6, 12, 18, 19, 20), (0, 7, 13, 21, 22, 23), (1, 6, 13, 24, 25, 26), (1, 7, 12, 27, 28, 29), (2, 8, 14, 21, 24, 27), (2, 9, 15, 18, 22, 25), (3, 8, 15, 19, 26, 28), (3, 9, 14, 20, 23, 29), (4, 10, 16, 22, 26, 29), (4, 11, 17, 18, 21, 28), (5, 10, 17, 19, 23, 24), (5, 11, 16, 20, 25, 27)]


def regular36() -> np.ndarray:
    """A (3,6)-regular code with n = 30, m = 15 and girth 6: every bit in 3
    checks, every check on 6 bits, no 4-cycles. rank H = 11, so k = 19.
    Built from PG(3, 2) (see the comment above); fixed, so results are
    reproducible."""
    H = np.zeros((15, 30), dtype=np.uint8)
    for c, row in enumerate(_REG36_ROWS):
        H[c, list(row)] = 1
    return H


# ---------------------------------------------------------------------------
# Brute force (supplied): exact answers on codes with n <= 24
# ---------------------------------------------------------------------------


def all_solutions(H: np.ndarray, s, max_free: int = 20) -> np.ndarray:
    """Every e with H e = s (mod 2), as rows of a uint8 array (2^k rows,
    k = n - rank H): one particular solution plus every combination of a
    null-space basis, found by Gaussian elimination over GF(2).
    Refuses k > max_free (2^20 rows is about 10^6)."""
    A = np.array(H, dtype=np.uint8) % 2
    b = np.array(s, dtype=np.uint8).reshape(-1) % 2
    m, n = A.shape
    pivots = []
    r = 0
    for col in range(n):
        if r == m:
            break
        hit = np.flatnonzero(A[r:, col])
        if hit.size == 0:
            continue
        p = r + int(hit[0])
        A[[r, p]] = A[[p, r]]
        b[[r, p]] = b[[p, r]]
        others = np.flatnonzero(A[:, col])
        others = others[others != r]
        A[others] ^= A[r]
        b[others] ^= b[r]
        pivots.append(col)
        r += 1
    if b[r:].any():
        return np.zeros((0, n), dtype=np.uint8)
    free = [j for j in range(n) if j not in set(pivots)]
    k = len(free)
    if k > max_free:
        raise ValueError(f"2^{k} solutions: too many to list (max_free = {max_free})")
    x0 = np.zeros(n, dtype=np.uint8)
    for i, col in enumerate(pivots):
        x0[col] = b[i]
    basis = np.zeros((k, n), dtype=np.uint8)
    for i, f in enumerate(free):
        basis[i, f] = 1
        for row, col in enumerate(pivots):
            basis[i, col] = A[row, f]
    combos = ((np.arange(1 << k)[:, None] >> np.arange(k)) & 1).astype(np.int64)
    return ((combos @ basis.astype(np.int64)) % 2).astype(np.uint8) ^ x0


def min_weight_solutions(H: np.ndarray, s, w_max: int) -> List[Tuple[int, ...]]:
    """All solutions of H e = s of the smallest weight w <= w_max, as sorted
    supports in itertools.combinations order ([] if none has weight <= w_max).
    For codes too big for all_solutions, e.g. ML decoding on regular36()."""
    H = np.asarray(H, dtype=np.int64) % 2
    target = np.asarray(s, dtype=np.int64) % 2
    n = H.shape[1]
    for w in range(w_max + 1):
        found = [sup for sup in itertools.combinations(range(n), w)
                 if ((H[:, list(sup)].sum(1) if w else np.zeros(H.shape[0], np.int64)) % 2 == target).all()]
        if found:
            return found
    return []


def posterior_marginals(H: np.ndarray, s, p: float) -> np.ndarray:
    """Exact P(e_v = 1 | s) for i.i.d. flips with probability p (bitwise MAP's input)."""
    sols = all_solutions(H, s)
    if sols.shape[0] == 0:
        raise ValueError("syndrome not reachable")
    w = sols.sum(1)
    n = sols.shape[1]
    prob = p**w * (1 - p) ** (n - w)
    return (prob[:, None] * sols).sum(0) / prob.sum()


def min_marginals(H: np.ndarray, s) -> Tuple[np.ndarray, np.ndarray]:
    """(W0, W1): W_x[v] = the smallest weight of an e with H e = s and e_v = x
    (np.inf if there is none). Min-sum on a tree computes Lambda_v = W1 - W0."""
    sols = all_solutions(H, s)
    n = H.shape[1]
    w = sols.sum(1).astype(float)
    W0 = np.full(n, np.inf)
    W1 = np.full(n, np.inf)
    for v in range(n):
        on = sols[:, v] == 1
        if (~on).any():
            W0[v] = w[~on].min()
        if on.any():
            W1[v] = w[on].min()
    return W0, W1


def block_map(H: np.ndarray, s) -> List[Tuple[int, ...]]:
    """All minimum-weight solutions of H e = s, as supports (the block-MAP set
    for any p < 1/2). One element means block MAP is unique."""
    sols = all_solutions(H, s)
    w = sols.sum(1)
    best = sols[w == w.min()]
    return sorted(tuple(int(i) for i in np.flatnonzero(r)) for r in best)


def sum_product_dense(H: np.ndarray, s, p: float, iters: int) -> np.ndarray:
    """Floating-point syndrome-based sum-product (the tanh rule), flooding,
    written densely with numpy masks. A reference to compare with, not the
    project decoder. Returns Lambda after iterations 0..iters, shape (iters+1, n).
    """
    H = np.asarray(H) % 2
    mask = H.astype(bool)
    sign_s = 1.0 - 2.0 * (np.asarray(s) % 2)
    lam0 = np.log((1 - p) / p)
    V = np.where(mask, lam0, 0.0)          # mu_{v->c}, stored at [c, v]
    out = [np.full(H.shape[1], lam0)]
    for _ in range(iters):
        T = np.where(mask, np.tanh(V / 2), 1.0)
        T = np.where(np.abs(T) < 1e-300, 1e-300, T)
        prod_all = T.prod(axis=1, keepdims=True)
        ext = np.clip(prod_all / T * sign_s[:, None], -1 + 1e-15, 1 - 1e-15)
        C = np.where(mask, 2 * np.arctanh(ext), 0.0)  # mu_{c->v}
        lam = lam0 + C.sum(axis=0)
        V = np.where(mask, lam[None, :] - C, 0.0)
        out.append(lam)
    return np.array(out)


# ---------------------------------------------------------------------------
# Plots (supplied)
# ---------------------------------------------------------------------------


def plot_tanner(H: np.ndarray, ax=None, var_labels=None, chk_labels=None,
                highlight_edges=(), title=None):
    """Draw the Tanner graph: variables as circles on top, checks as squares below.
    highlight_edges: (c, v) pairs drawn thick (e.g. a 4-cycle)."""
    import matplotlib.pyplot as plt

    H = np.asarray(H) % 2
    m, n = H.shape
    if ax is None:
        _, ax = plt.subplots(figsize=(max(4, 0.8 * n + 1), 2.8))
    xv = np.linspace(0, 1, n) if n > 1 else np.array([0.5])
    xc = np.linspace(0.08, 0.92, m) if m > 1 else np.array([0.5])
    hl = set(map(tuple, highlight_edges))
    for c, v in zip(*np.nonzero(H)):
        thick = (int(c), int(v)) in hl
        ax.plot([xv[v], xc[c]], [1, 0], color="tab:red" if thick else "0.6",
                lw=2.6 if thick else 1.0, zorder=1)
    ax.scatter(xv, np.ones(n), s=260, facecolor="white", edgecolor="0.2", zorder=2)
    ax.scatter(xc, np.zeros(m), s=260, marker="s", facecolor="0.92", edgecolor="0.2", zorder=2)
    for v in range(n):
        ax.text(xv[v], 1, var_labels[v] if var_labels else f"{v}", ha="center", va="center", fontsize=8, zorder=3)
    for c in range(m):
        ax.text(xc[c], 0, chk_labels[c] if chk_labels else f"c{c}", ha="center", va="center", fontsize=8, zorder=3)
    ax.set_ylim(-0.35, 1.35)
    ax.set_xlim(-0.08, 1.08)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def plot_lambda(lam_log: np.ndarray, vars_: Sequence[int], labels=None, ax=None, title=None):
    """Lambda_v against the iteration t for the chosen variables."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(6, 3.4))
    t = np.arange(lam_log.shape[0])
    for i, v in enumerate(vars_):
        ax.plot(t, lam_log[:, v], marker="o", ms=3, lw=1.2,
                label=labels[i] if labels else f"v{v}")
    ax.axhline(0, color="0.5", lw=0.8)
    ax.set_xlabel("iteration t")
    ax.set_ylabel("Λ_v")
    ax.legend(fontsize=8, ncol=2)
    if title:
        ax.set_title(title, fontsize=10)
    return ax


def message_table(H: np.ndarray, c2v_log: np.ndarray, t: int) -> Dict[Tuple[int, int], int]:
    """{(c, v): mu_{c->v} after iteration t}, for reading logs by hand."""
    g = tanner_graph(H)
    return {(int(g.edge_chk[k]), int(g.edge_var[k])): int(c2v_log[t, k]) for k in range(g.E)}
