"""Aut(T_d) = translations x D_4 (order 8 d^2 for d >= 5), canonical forms, orbits.

The group acts on edges. A point operation is a 2 x 2 integer matrix M with
det +/-1 (the eight symmetries of the square lattice fixing the origin); it
maps the segment {p, p + dir} to {M p, M p + M dir}. A translation adds
(tx, ty) to both endpoints. Everything is mod d.

Canonical form of a support P (a sorted tuple of edge indices): the
lexicographically smallest sorted image g(P) over the whole group. Since D_4
contains the 90-degree rotation, every edge can be moved to edge 0 = h(0, 0),
so the canonical form always contains 0 and it is enough to try the 4 w
group elements that send some edge of P to h(0, 0): for each edge e in P and
each of the 4 point operations r with r(e) horizontal, the translation is
forced. A pattern is a canonical representative iff it equals its own
canonical form. The stabiliser order |G_P| is the number of those candidates
whose image equals P (valid when 0 in P), so the orbit size is 8 d^2 / |G_P|.

For d = 4 the automorphism group is larger (384); we only use d >= 5.

Orbit enumeration of weight w: run over all w-subsets containing edge 0
(C(n-1, w-1) of them, in numba) and keep the canonical ones. The sum of the
orbit sizes must equal C(n, w); ``orbit_representatives`` checks it.
"""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import List, Sequence, Tuple

import numpy as np

from .ms import jit

# the eight point operations as (a, b, c, d) with M = [[a, b], [c, d]]:
# rotations by 0, 90, 180, 270 degrees, then each composed with the
# reflection (x, y) -> (x, -y)
_OPS = np.array([
    [1, 0, 0, 1], [0, -1, 1, 0], [-1, 0, 0, -1], [0, 1, -1, 0],
    [1, 0, 0, -1], [0, 1, 1, 0], [-1, 0, 0, 1], [0, -1, -1, 0],
], dtype=np.int64)


def group_order(d: int) -> int:
    if d < 5:
        raise ValueError("Aut(T_d) = translations x D_4 holds for d >= 5 only")
    return 8 * d * d


@jit
def _map_edge(op, e, d):
    """Image of edge e under point operation op (row of _OPS), mod d.

    Returns the edge index. h(x, y) is the segment (x, y)-(x+1, y); u(x, y) is
    (x, y)-(x, y+1). The image segment {M p, M p + M dir} is re-read as an
    edge from its lower-left endpoint.
    """
    dd = d * d
    a = op[0]
    b = op[1]
    c = op[2]
    dcoef = op[3]
    if e < dd:
        x = e % d
        y = e // d
        dx = 1
        dy = 0
    else:
        r = e - dd
        x = r % d
        y = r // d
        dx = 0
        dy = 1
    px = a * x + b * y
    py = c * x + dcoef * y
    vx = a * dx + b * dy
    vy = c * dx + dcoef * dy
    if vy == 0:  # horizontal image
        if vx < 0:
            px -= 1
        return (px % d) + d * (py % d)
    else:        # vertical image
        if vy < 0:
            py -= 1
        return dd + (px % d) + d * (py % d)


@jit
def _translate(e, tx, ty, d):
    dd = d * d
    if e < dd:
        x = (e % d + tx) % d
        y = (e // d + ty) % d
        return x + d * y
    r = e - dd
    x = (r % d + tx) % d
    y = (r // d + ty) % d
    return dd + x + d * y


@jit
def _sort_small(a, w):
    # insertion sort of a[:w]
    for i in range(1, w):
        x = a[i]
        j = i - 1
        while j >= 0 and a[j] > x:
            a[j + 1] = a[j]
            j -= 1
        a[j + 1] = x


@jit
def _lex_cmp(a, b, w):
    # -1 if a < b, 0 if equal, 1 if a > b (both sorted, length w)
    for i in range(w):
        if a[i] < b[i]:
            return -1
        if a[i] > b[i]:
            return 1
    return 0


@jit
def canonical_form_jit(sup, w, d, ops, best, img, stab_out):
    """best[:w] <- canonical form of sup[:w]; stab_out[0] <- number of
    candidate group elements fixing sup (the stabiliser order when 0 in sup).
    Returns True iff sup is already canonical."""
    dd = d * d
    for i in range(w):
        best[i] = sup[i]
    is_canon = True
    nfix = 0
    for i in range(w):
        e = sup[i]
        for o in range(8):
            f = _map_edge(ops[o], e, d)
            if f >= dd:
                continue  # r(e) vertical: no translation brings it to h(0,0)
            tx = -(f % d)
            ty = -(f // d)
            for j in range(w):
                img[j] = _translate(_map_edge(ops[o], sup[j], d), tx, ty, d)
            _sort_small(img, w)
            cmp_sup = _lex_cmp(img, sup, w)
            if cmp_sup == 0:
                nfix += 1
            if cmp_sup < 0:
                is_canon = False
            if _lex_cmp(img, best, w) < 0:
                for j in range(w):
                    best[j] = img[j]
    stab_out[0] = nfix
    return is_canon


def canonical_form(support: Sequence[int], d: int) -> Tuple[Tuple[int, ...], int]:
    """(canonical form, stabiliser order) of a support on T_d."""
    sup = np.array(sorted(int(e) for e in support), dtype=np.int64)
    w = sup.size
    if w == 0:
        return (), group_order(d)
    best = np.zeros(w, dtype=np.int64)
    img = np.zeros(w, dtype=np.int64)
    stab = np.zeros(1, dtype=np.int64)
    canonical_form_jit(sup, w, d, _OPS, best, img, stab)
    if sup[0] != 0:
        # stabiliser must be computed on the canonical representative
        canonical_form_jit(best.copy(), w, d, _OPS, best, img, stab)
    return tuple(int(x) for x in best), int(stab[0])


@jit
def _enumerate_canonical(n, w, d, ops, out, out_stab, cap):
    """All canonical w-subsets of {0..n-1} containing 0. Returns the count
    (may exceed cap, in which case only cap rows were written)."""
    sup = np.zeros(w, dtype=np.int64)
    best = np.zeros(w, dtype=np.int64)
    img = np.zeros(w, dtype=np.int64)
    stab = np.zeros(1, dtype=np.int64)
    count = 0
    if w == 1:
        sup[0] = 0
        canonical_form_jit(sup, 1, d, ops, best, img, stab)
        out[0, 0] = 0
        out_stab[0] = stab[0]
        return 1
    # odometer over sup[1..w-1] strictly increasing in 1..n-1
    sup[0] = 0
    for i in range(1, w):
        sup[i] = i
    while True:
        if canonical_form_jit(sup, w, d, ops, best, img, stab):
            if count < cap:
                for j in range(w):
                    out[count, j] = sup[j]
                out_stab[count] = stab[0]
            count += 1
        # advance
        i = w - 1
        while i >= 1 and sup[i] == n - w + i:
            i -= 1
        if i < 1:
            break
        sup[i] += 1
        for j in range(i + 1, w):
            sup[j] = sup[j - 1] + 1
    return count


def orbit_representatives(d: int, w: int, check: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Canonical representatives of the Aut(T_d)-orbits of weight-w supports.

    Returns (reps int64[N, w], orbit_sizes int64[N]). With check=True verifies
    sum(orbit_sizes) == C(n, w).
    """
    n = 2 * d * d
    G = group_order(d)
    if w == 0:
        return np.zeros((1, 0), dtype=np.int64), np.array([1], dtype=np.int64)
    # upper bound on the number of orbits: ceil(C(n,w) / G) * safety; grow if needed
    cap = max(16, int(comb(n, w) / G * 1.6) + 64)
    while True:
        out = np.zeros((cap, w), dtype=np.int64)
        out_stab = np.zeros(cap, dtype=np.int64)
        count = _enumerate_canonical(n, w, d, _OPS, out, out_stab, cap)
        if count <= cap:
            break
        cap = count + 16
    reps = out[:count].copy()
    stab = out_stab[:count]
    if np.any(G % stab):
        raise AssertionError("stabiliser order does not divide the group order")
    sizes = (G // stab).astype(np.int64)
    if check and int(sizes.sum()) != comb(n, w):
        raise AssertionError(f"orbit sizes sum to {int(sizes.sum())}, expected C({n},{w}) = {comb(n, w)}")
    return reps, sizes


@jit
def _enumerate_canonical_prefix(n, w, d, ops, prefix, p, out, out_stab):
    """Canonical w-subsets whose first p elements are prefix[:p] (prefix[0] = 0),
    in the same lexicographic order as ``_enumerate_canonical``. ``out`` must
    have room for C(n - 1 - prefix[p-1], w - p) rows. Returns the count."""
    sup = np.zeros(w, dtype=np.int64)
    best = np.zeros(w, dtype=np.int64)
    img = np.zeros(w, dtype=np.int64)
    stab = np.zeros(1, dtype=np.int64)
    for i in range(p):
        sup[i] = prefix[i]
    for i in range(p, w):
        sup[i] = sup[i - 1] + 1
    if sup[w - 1] > n - 1:
        return 0
    count = 0
    while True:
        if canonical_form_jit(sup, w, d, ops, best, img, stab):
            for j in range(w):
                out[count, j] = sup[j]
            out_stab[count] = stab[0]
            count += 1
        i = w - 1
        while i >= p and sup[i] == n - w + i:
            i -= 1
        if i < p:
            break
        sup[i] += 1
        for j in range(i + 1, w):
            sup[j] = sup[j - 1] + 1
    return count


def orbit_prefixes(d: int, w: int) -> List[Tuple[int, ...]]:
    """The prefixes that split the weight-w enumeration into independent units,
    in enumeration order: all but the last two elements of the support (just
    (0,) for w <= 3). Every representative belongs to exactly one unit, and
    joining the units in this order gives ``orbit_representatives(d, w)``."""
    n = 2 * d * d
    p = max(1, w - 2)
    return [(0,) + rest for rest in combinations(range(1, n), p - 1)
            if (rest[-1] if rest else 0) + (w - p) <= n - 1]


def representatives_with_prefix(d: int, w: int, prefix: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
    """(reps int64[N, w], orbit_sizes int64[N]) of one unit of ``orbit_prefixes``."""
    n = 2 * d * d
    G = group_order(d)
    p = len(prefix)
    cap = comb(n - 1 - int(prefix[-1]), w - p)
    out = np.zeros((cap, w), dtype=np.int64)
    out_stab = np.zeros(cap, dtype=np.int64)
    count = _enumerate_canonical_prefix(n, w, d, _OPS, np.asarray(prefix, dtype=np.int64), p, out, out_stab)
    stab = out_stab[:count]
    if np.any(G % stab):
        raise AssertionError("stabiliser order does not divide the group order")
    return out[:count].copy(), (G // stab).astype(np.int64)


def apply_group_element(support: Sequence[int], d: int, op: int, tx: int, ty: int) -> Tuple[int, ...]:
    """Image of a support under point operation ``op`` (0..7) then translation."""
    return tuple(sorted(int(_translate(_map_edge(_OPS[op], int(e), d), tx, ty, d)) for e in support))


def orbit_of(support: Sequence[int], d: int) -> set:
    """The whole orbit of a support (for tests on small d)."""
    out = set()
    for op in range(8):
        for tx in range(d):
            for ty in range(d):
                out.add(apply_group_element(support, d, op, tx, ty))
    return out
