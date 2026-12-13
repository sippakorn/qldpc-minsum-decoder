"""Integer flooding min-sum with clamps, for the enumerator.

The decoder is exactly the one NB2 specifies (``msd/ms.py`` docstring):

    prior      lambda_v = 1 for every qubit (uniform i.i.d. X noise; scale
               invariance makes every message an integer)
    check      mu_{c->v} = (-1)^{s_c} * prod_{v' != v} sgn(mu_{v'->c})
                                      * min_{v' != v} |mu_{v'->c}|,  sgn(0) = +1
    variable   Lambda_v = lambda_v + sum_c mu_{c->v};  mu_{v->c} = Lambda_v - mu_{c->v}
    decision   e_hat_v = 1 iff Lambda_v < 0  (Lambda_v = 0 means "no error")
    schedule   flooding; iteration t = all checks, then all variables, then
               the decision; stop at the first t >= 1 with H e_hat = s
               (t = 0 when s = 0); give up after max_iter iterations.

Two additions that NB2 does not need:

  * clamps ("decimation", "unit splitter rows"): a clamped qubit is removed
    from the graph (``active[v] = 0``) and, if clamped to 1, the syndrome bits
    of its two checks are flipped by the caller (``clamped_syndrome``). This is
    exactly setting its prior to +/- infinity and never revising it. A check
    left with one active neighbour sends it the "infinite" message +/- INF
    (INF = 2^40, far above any finite message); a check left with no active
    neighbour and syndrome 1 makes the instance INFEASIBLE.

  * periodicity: the state after a check half-iteration is the vector c2v,
    and the rest of the run is a deterministic function of it. If a state
    repeats, the run is periodic from then on and can never converge, which
    is a statement independent of max_iter. Status PERIODIC reports it.

Statuses:  CONVERGED (H e_hat = s at iteration t),  MAXITER (no match after
max_iter iterations),  PERIODIC (state repeated; t0 = first index of the
cycle, period = its length),  INFEASIBLE (a clamp-emptied check with s = 1).
"""

from __future__ import annotations

import os
from typing import NamedTuple, Optional

import numpy as np

_NO_JIT = os.environ.get("MSD_NO_JIT", "") not in ("", "0")
try:  # pragma: no cover
    if _NO_JIT:
        raise ImportError
    import numba

    def jit(f):
        return numba.njit(cache=True)(f)

    JIT_ENABLED = True
except ImportError:  # pragma: no cover
    def jit(f):
        return f

    JIT_ENABLED = False

CONVERGED, MAXITER, PERIODIC, INFEASIBLE = 0, 1, 2, 3
STATUS_NAMES = {CONVERGED: "converged", MAXITER: "max_iter", PERIODIC: "periodic", INFEASIBLE: "infeasible"}
INF = np.int64(1) << np.int64(40)


@jit
def _syndrome_ok(chk_ptr, edge_var, active, syn, e_hat):
    m = chk_ptr.size - 1
    for c in range(m):
        par = 0
        for k in range(chk_ptr[c], chk_ptr[c + 1]):
            v = edge_var[k]
            if active[v]:
                par ^= e_hat[v]
        if par != syn[c]:
            return False
    return True


@jit
def ms_kernel(chk_ptr, edge_var, var_ptr, var_edges, syn, active, llr, max_iter,
              c2v, v2c, lam, e_hat, hist, hashes):
    """Run flooding min-sum. Returns (status, t, t0, period).

    Work arrays (allocated once by the caller, overwritten here):
        c2v, v2c  int64[E];  lam int64[n];  e_hat uint8[n];
        hist int64[max_iter, E];  hashes int64[max_iter].
    On return e_hat holds the last decision on the active qubits (the
    converged one if status == CONVERGED) and lam the last Lambda.
    """
    m = chk_ptr.size - 1
    n = var_ptr.size - 1
    E = edge_var.size
    for k in range(E):
        v = edge_var[k]
        v2c[k] = llr[v] if active[v] else 0
        c2v[k] = 0
    for v in range(n):
        lam[v] = llr[v]
        e_hat[v] = 0
    # a clamp-emptied check with syndrome 1 can never be satisfied
    for c in range(m):
        cnt = 0
        for k in range(chk_ptr[c], chk_ptr[c + 1]):
            if active[edge_var[k]]:
                cnt += 1
        if cnt == 0 and syn[c] == 1:
            return INFEASIBLE, 0, 0, 0
    if _syndrome_ok(chk_ptr, edge_var, active, syn, e_hat):
        return CONVERGED, 0, 0, 0
    for t in range(1, max_iter + 1):
        # ---- check half-iteration
        for c in range(m):
            a = chk_ptr[c]
            b = chk_ptr[c + 1]
            neg = 0
            min1 = INF
            min2 = INF
            k1 = -1
            for k in range(a, b):
                if not active[edge_var[k]]:
                    continue
                x = v2c[k]
                if x < 0:
                    neg ^= 1
                    x = -x
                if x < min1:
                    min2 = min1
                    min1 = x
                    k1 = k
                elif x < min2:
                    min2 = x
            for k in range(a, b):
                if not active[edge_var[k]]:
                    c2v[k] = 0
                    continue
                sk = neg
                if v2c[k] < 0:
                    sk ^= 1
                mag = min2 if k == k1 else min1
                if (sk ^ syn[c]) == 1:
                    c2v[k] = -mag
                else:
                    c2v[k] = mag
        # ---- variable half-iteration and decision
        for v in range(n):
            if not active[v]:
                continue
            tot = llr[v]
            for j in range(var_ptr[v], var_ptr[v + 1]):
                tot += c2v[var_edges[j]]
            lam[v] = tot
            for j in range(var_ptr[v], var_ptr[v + 1]):
                k = var_edges[j]
                v2c[k] = tot - c2v[k]
            e_hat[v] = 1 if tot < 0 else 0
        if _syndrome_ok(chk_ptr, edge_var, active, syn, e_hat):
            return CONVERGED, t, 0, 0
        # ---- periodicity: hash of c2v, then exact comparison on a hit
        h = np.int64(1469598103934665603)
        for k in range(E):
            h = h * np.int64(1099511628211) + c2v[k]
        for t0 in range(t - 1):
            if hashes[t0] == h:
                same = True
                for k in range(E):
                    if hist[t0, k] != c2v[k]:
                        same = False
                        break
                if same:
                    return PERIODIC, t, t0 + 1, t - 1 - t0
        hashes[t - 1] = h
        for k in range(E):
            hist[t - 1, k] = c2v[k]
    return MAXITER, max_iter, 0, 0


class MSResult(NamedTuple):
    status: int
    iterations: int
    e_hat: np.ndarray        # uint8[n], clamps filled in; the converged decision if status == CONVERGED
    lam: np.ndarray          # int64[n], last Lambda (clamped qubits: +/-INF by their value)
    t0: int                  # PERIODIC: first iteration of the cycle
    period: int              # PERIODIC: its length

    @property
    def converged(self) -> bool:
        return self.status == CONVERGED

    @property
    def status_name(self) -> str:
        return STATUS_NAMES[self.status]


class MSEngine:
    """Min-sum on one Tanner graph (CSR arrays), with preallocated work arrays.

    ``graph`` needs chk_ptr, edge_var, var_ptr, var_edges (as in ToricCode or
    ``msd.ms.Tanner``). ``max_iter`` is the certification bound ell_max.
    """

    def __init__(self, graph, max_iter: int = 100):
        self.chk_ptr = np.ascontiguousarray(graph.chk_ptr, dtype=np.int64)
        self.edge_var = np.ascontiguousarray(graph.edge_var, dtype=np.int64)
        self.var_ptr = np.ascontiguousarray(graph.var_ptr, dtype=np.int64)
        self.var_edges = np.ascontiguousarray(graph.var_edges, dtype=np.int64)
        self.n = self.var_ptr.size - 1
        self.m = self.chk_ptr.size - 1
        self.E = self.edge_var.size
        self.max_iter = int(max_iter)
        self.llr = np.ones(self.n, dtype=np.int64)
        self._c2v = np.zeros(self.E, dtype=np.int64)
        self._v2c = np.zeros(self.E, dtype=np.int64)
        self._lam = np.zeros(self.n, dtype=np.int64)
        self._ehat = np.zeros(self.n, dtype=np.uint8)
        self._hist = np.zeros((self.max_iter, self.E), dtype=np.int64)
        self._hashes = np.zeros(self.max_iter, dtype=np.int64)
        self._all_active = np.ones(self.n, dtype=np.uint8)

    def clamped_syndrome(self, syn: np.ndarray, clamp_q, clamp_v) -> np.ndarray:
        """s' = s + H (clamp vector): flip the checks of every qubit clamped to 1."""
        s = np.array(syn, dtype=np.uint8)
        for q, v in zip(clamp_q, clamp_v):
            if v:
                for k in range(self.var_ptr[q], self.var_ptr[q + 1]):
                    s[self._edge_chk(self.var_edges[k])] ^= 1
        return s

    def _edge_chk(self, k: int) -> int:
        # check of Tanner edge k (CSR by check): binary search in chk_ptr
        return int(np.searchsorted(self.chk_ptr, k, side="right") - 1)

    def run(self, syn: np.ndarray, clamp_q=(), clamp_v=(), max_iter: Optional[int] = None) -> MSResult:
        """Decode syndrome ``syn`` with the given clamps (qubits and values)."""
        syn = np.asarray(syn, dtype=np.uint8)
        if len(clamp_q):
            active = self._all_active.copy()
            active[np.asarray(clamp_q, dtype=np.int64)] = 0
            syn = self.clamped_syndrome(syn, clamp_q, clamp_v)
        else:
            active = self._all_active
        T = self.max_iter if max_iter is None else int(max_iter)
        if T > self._hist.shape[0]:
            self._hist = np.zeros((T, self.E), dtype=np.int64)
            self._hashes = np.zeros(T, dtype=np.int64)
        status, t, t0, period = ms_kernel(
            self.chk_ptr, self.edge_var, self.var_ptr, self.var_edges,
            syn, active, self.llr, T,
            self._c2v, self._v2c, self._lam, self._ehat, self._hist, self._hashes)
        e_hat = self._ehat.copy()
        lam = self._lam.copy()
        for q, v in zip(clamp_q, clamp_v):
            e_hat[q] = v
            lam[q] = -INF if v else INF
        return MSResult(int(status), int(t), e_hat, lam, int(t0), int(period))
