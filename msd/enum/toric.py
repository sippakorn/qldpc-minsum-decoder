"""The toric code T_d for the enumerator, in the project's fixed conventions.

Same indexing as ``msd/toric.py`` (NB1):

    vertex          v(x, y)                              index x + d*y
    horizontal edge h(x, y)  from v(x, y) to v(x+1, y)   index x + d*y
    vertical edge   u(x, y)  from v(x, y) to v(x, y+1)   index d*d + x + d*y
    face            f(x, y)  boundary h(x,y) + u(x+1,y) + h(x,y+1) + u(x,y)
                                                         index x + d*y

We decode X errors e on the n = 2 d^2 edges. Checks are the d^2 vertices
(H_Z): s_v = parity of the error edges at v. Stabilisers are the face
boundaries (H_X). A correction e_hat succeeds iff H_Z e_hat = s and
e + e_hat is a sum of face boundaries, i.e. e + e_hat is a cycle with even
intersection with both cuts (L_Z of NB1: h(0, y) for all y, and u(x, 0) for
all x).

Nothing here depends on the NB1 TODOs; only the index helpers of
``msd.toric`` are reused.
"""

from __future__ import annotations

from typing import Iterable, Sequence, Tuple

import numpy as np

from msd.toric import edge_coords, face_index, hedge_index, vedge_index, vertex_index

Support = Tuple[int, ...]

SUCCESS, LOGICAL, INVALID = 0, 1, 2
OUTCOME_NAMES = {SUCCESS: "success", LOGICAL: "logical", INVALID: "invalid"}


class ToricCode:
    """T_d as arrays. All arrays are int64 unless stated."""

    def __init__(self, d: int):
        if d < 3:
            raise ValueError("need d >= 3")
        self.d = int(d)
        d = self.d
        self.n = 2 * d * d
        self.m = d * d
        # the four edges at each vertex, ascending edge index
        chk_q = np.zeros((self.m, 4), dtype=np.int64)
        for y in range(d):
            for x in range(d):
                v = vertex_index(d, x, y)
                chk_q[v] = sorted([
                    hedge_index(d, x, y), hedge_index(d, x - 1, y),
                    vedge_index(d, x, y), vedge_index(d, x, y - 1),
                ])
        self.chk_q = chk_q
        # the two endpoints of each edge
        q_chk = np.zeros((self.n, 2), dtype=np.int64)
        for e in range(self.n):
            kind, x, y = edge_coords(d, e)
            if kind == "h":
                q_chk[e] = (vertex_index(d, x, y), vertex_index(d, x + 1, y))
            else:
                q_chk[e] = (vertex_index(d, x, y), vertex_index(d, x, y + 1))
        self.q_chk = q_chk
        # face boundaries
        face_q = np.zeros((self.m, 4), dtype=np.int64)
        for y in range(d):
            for x in range(d):
                face_q[face_index(d, x, y)] = (
                    hedge_index(d, x, y), vedge_index(d, x + 1, y),
                    hedge_index(d, x, y + 1), vedge_index(d, x, y),
                )
        self.face_q = face_q
        # cuts (NB1's L_Z) as 0/1 masks over edges
        cut_h = np.zeros(self.n, dtype=np.uint8)
        cut_v = np.zeros(self.n, dtype=np.uint8)
        for y in range(d):
            cut_h[hedge_index(d, 0, y)] = 1
        for x in range(d):
            cut_v[vedge_index(d, x, 0)] = 1
        self.cut_h = cut_h
        self.cut_v = cut_v
        # CSR Tanner graph (checks = vertices), edges in row-major order of H_Z
        self.chk_ptr = np.arange(0, 4 * self.m + 1, 4, dtype=np.int64)
        self.edge_var = chk_q.reshape(-1).copy()
        var_ptr = np.zeros(self.n + 1, dtype=np.int64)
        var_ptr[1:] = 2 * np.arange(1, self.n + 1)
        self.var_ptr = var_ptr
        # var_edges: for each qubit, its two Tanner edges, checks ascending
        order = np.argsort(self.edge_var, kind="stable")
        self.var_edges = order.astype(np.int64)

    # -- dense matrices for tests and the NB2 cross-check ----------------
    def H_Z(self) -> np.ndarray:
        H = np.zeros((self.m, self.n), dtype=np.uint8)
        for c in range(self.m):
            H[c, self.chk_q[c]] = 1
        return H

    def H_X(self) -> np.ndarray:
        H = np.zeros((self.m, self.n), dtype=np.uint8)
        for f in range(self.m):
            H[f, self.face_q[f]] = 1
        return H

    # -- vectors and syndromes --------------------------------------------
    def vector(self, support: Iterable[int]) -> np.ndarray:
        v = np.zeros(self.n, dtype=np.uint8)
        for i in support:
            v[i] ^= 1
        return v

    def syndrome(self, e: np.ndarray) -> np.ndarray:
        s = np.zeros(self.m, dtype=np.uint8)
        for q in np.flatnonzero(e):
            s[self.q_chk[q, 0]] ^= 1
            s[self.q_chk[q, 1]] ^= 1
        return s

    def syndrome_of_support(self, support: Sequence[int]) -> np.ndarray:
        s = np.zeros(self.m, dtype=np.uint8)
        for q in support:
            s[self.q_chk[q, 0]] ^= 1
            s[self.q_chk[q, 1]] ^= 1
        return s

    def homology(self, cycle: np.ndarray) -> Tuple[int, int]:
        """(parity of crossings of the cut h(0, .), parity of crossings of u(., 0))."""
        c = np.asarray(cycle, dtype=np.int64)
        return int(np.dot(c, self.cut_h) % 2), int(np.dot(c, self.cut_v) % 2)

    def classify(self, e: np.ndarray, e_hat) -> int:
        """NB1's coset test: SUCCESS, LOGICAL or INVALID."""
        if e_hat is None:
            return INVALID
        if not np.array_equal(self.syndrome(e_hat), self.syndrome(e)):
            return INVALID
        return SUCCESS if self.homology((e ^ e_hat) & 1) == (0, 0) else LOGICAL

    # -- pretty printing -----------------------------------------------------
    def describe(self, support: Iterable[int]) -> str:
        """'h(0,0)+u(1,0)' style description of a support."""
        parts = []
        for e in sorted(support):
            kind, x, y = edge_coords(self.d, e)
            parts.append(f"{kind}({x},{y})")
        return "+".join(parts) if parts else "0"

    def vertex_coords(self, v: int) -> Tuple[int, int]:
        return v % self.d, v // self.d
