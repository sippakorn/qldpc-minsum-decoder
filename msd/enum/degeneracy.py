"""du Crest-Mhalla-Savin, Definition 2: e is degenerate iff some e' != e with
|e'| <= |e| has the same syndrome.

Exact test for small weights. e' has the same syndrome iff e + e' = C is a
cycle (every vertex even), and |e'| = |e| + |C| - 2 |C ∩ e|. A cycle is an
edge-disjoint union of simple cycles C_i, and the inequality |e'| <= |e|
forces |C_i| <= 2 |C_i ∩ e| for at least one of them. So:

    e is degenerate  iff  some simple cycle C with |C| <= 2|e| has
                          2 |C ∩ e| >= |C|.

Simple cycles of length <= 2|e| on T_d:

  * contractible ones bound a simply connected polyomino of perimeter
    <= 2|e|, i.e. of area <= 6 when |e| <= 5. There are 38 fixed polyominoes
    of perimeter <= 10; we place each so that one of its boundary edges lands
    on an edge of e (otherwise |C ∩ e| = 0).
  * non-contractible ones have length >= d, and length d means a straight
    line of d parallel edges (the winding-(1,0) loops have length == d mod 2
    and the next length is d + 2). We allow 2|e| < d + 2, i.e. w <= (d+1)/2,
    which covers T_5 w <= 3, T_7 w <= 4, T_9 w <= 5, T_11 w <= 6.

``is_degenerate`` is exact under that restriction and raises otherwise.
For |e| < d/2 "same syndrome" and "differs by a stabiliser" coincide; at
2|e| >= d an e' in the wrong coset also counts, exactly as in the paper.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Set, Tuple

import numpy as np

from .ms import jit

Cell = Tuple[int, int]


def _normalize(cells: Set[Cell]) -> Tuple[Cell, ...]:
    mx = min(x for x, _ in cells)
    my = min(y for _, y in cells)
    return tuple(sorted((x - mx, y - my) for x, y in cells))


@lru_cache(maxsize=None)
def fixed_polyominoes(max_area: int) -> List[Tuple[Cell, ...]]:
    """All fixed polyominoes (up to translation only) of area 1..max_area."""
    out: List[Tuple[Cell, ...]] = []
    level = {((0, 0),)}
    for area in range(1, max_area + 1):
        out.extend(sorted(level))
        nxt = set()
        for shape in level:
            cells = set(shape)
            for (x, y) in shape:
                for nb in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                    if nb not in cells:
                        nxt.add(_normalize(cells | {nb}))
        level = nxt
    return out


def _boundary(shape: Sequence[Cell]) -> List[Tuple[int, int, int]]:
    """Boundary edges of a polyomino as (kind, x, y) with kind 0 = h, 1 = u,
    in the plane (no wrap). Edge h(x, y) is the bottom of cell (x, y), h(x, y+1)
    its top, u(x, y) its left side, u(x+1, y) its right side."""
    edges: Set[Tuple[int, int, int]] = set()
    for (x, y) in shape:
        for e in ((0, x, y), (0, x, y + 1), (1, x, y), (1, x + 1, y)):
            edges ^= {e}
    return sorted(edges)


@lru_cache(maxsize=None)
def boundary_table(max_perimeter: int) -> Tuple[np.ndarray, np.ndarray]:
    """(bnd int64[S, Lmax, 3], blen int64[S]) for every fixed polyomino whose
    perimeter is <= max_perimeter. Area <= max_perimeter // 2 + 1 suffices
    (perimeter >= 2*ceil(2*sqrt(area)) > 2*area/... ; we just over-generate)."""
    max_area = max(1, max_perimeter // 2 + 1)
    shapes = fixed_polyominoes(max_area)
    bnds = [b for b in (_boundary(s) for s in shapes) if len(b) <= max_perimeter]
    if not bnds:
        return np.zeros((0, 0, 3), dtype=np.int64), np.zeros(0, dtype=np.int64)
    Lmax = max(len(b) for b in bnds)
    arr = np.zeros((len(bnds), Lmax, 3), dtype=np.int64)
    blen = np.zeros(len(bnds), dtype=np.int64)
    for i, b in enumerate(bnds):
        blen[i] = len(b)
        for j, (k, x, y) in enumerate(b):
            arr[i, j] = (k, x, y)
    return arr, blen


@jit
def _edge_index(kind, x, y, d):
    x %= d
    y %= d
    if kind == 0:
        return x + d * y
    return d * d + x + d * y


@jit
def _degenerate_jit(sup, w, d, bnd, blen, loops):
    """True iff a cycle of length <= 2w has 2|C ∩ e| >= |C|."""
    dd = d * d
    S = blen.size
    for si in range(S):
        L = blen[si]
        if L > 2 * w:
            continue
        for bi in range(L):
            bk = bnd[si, bi, 0]
            for pi in range(w):
                p = sup[pi]
                pk = 0 if p < dd else 1
                if pk != bk:
                    continue
                if pk == 0:
                    px = p % d
                    py = p // d
                else:
                    px = (p - dd) % d
                    py = (p - dd) // d
                tx = px - bnd[si, bi, 1]
                ty = py - bnd[si, bi, 2]
                hits = 0
                for bj in range(L):
                    f = _edge_index(bnd[si, bj, 0], bnd[si, bj, 1] + tx, bnd[si, bj, 2] + ty, d)
                    for pj in range(w):
                        if sup[pj] == f:
                            hits += 1
                            break
                if 2 * hits >= L:
                    return True
    if loops:
        # straight non-contractible loops of length d
        for y in range(d):
            hits = 0
            for pj in range(w):
                p = sup[pj]
                if p < dd and p // d == y:
                    hits += 1
            if 2 * hits >= d:
                return True
        for x in range(d):
            hits = 0
            for pj in range(w):
                p = sup[pj]
                if p >= dd and (p - dd) % d == x:
                    hits += 1
            if 2 * hits >= d:
                return True
    return False


def _check_scope(d: int, w: int) -> bool:
    """Returns whether straight loops must be considered; raises if out of scope."""
    if 2 * w >= d + 2:
        raise NotImplementedError(
            f"degeneracy test needs non-straight non-contractible cycles for w={w} on T_{d}")
    return 2 * w >= d


def is_degenerate(support: Sequence[int], d: int) -> bool:
    sup = np.array(sorted(int(e) for e in support), dtype=np.int64)
    w = sup.size
    if w == 0:
        return False
    loops = _check_scope(d, w)
    bnd, blen = boundary_table(2 * w)
    return bool(_degenerate_jit(sup, w, d, bnd, blen, loops))


@jit
def _degenerate_batch(reps, w, d, bnd, blen, loops, out):
    for i in range(reps.shape[0]):
        out[i] = 1 if _degenerate_jit(reps[i], w, d, bnd, blen, loops) else 0


def degenerate_batch(reps: np.ndarray, d: int) -> np.ndarray:
    """uint8[N]: 1 for each degenerate row of reps (int64[N, w])."""
    reps = np.ascontiguousarray(reps, dtype=np.int64)
    N, w = reps.shape
    out = np.zeros(N, dtype=np.uint8)
    if N == 0 or w == 0:
        return out
    loops = _check_scope(d, w)
    bnd, blen = boundary_table(2 * w)
    _degenerate_batch(reps, w, d, bnd, blen, loops, out)
    return out
