#!/usr/bin/env python
"""Run R4: which min-sum failures does the symmetry of the syndrome explain?

Claude-written, disclosed (paper/ack.tex). It imports nothing from msd/enum and
changes nothing there, so it can run while R3 and R6 are going.

  python scripts/r4_symmetry.py              the run: T7 and T9 up to weight 4, T11 up to weight 3
                                             (about 5 minutes on one core; 10 seconds with --no-lemma)
  python scripts/r4_symmetry.py --d 9        one size
  python scripts/r4_symmetry.py --d 5 --explain "h(0,0)+u(1,0)"
                                             one pattern in detail, for the hand check: here the
                                             L-shape of the review page, tab 7. It reads no log.
                                             Add --solutions to see, for each symmetry that has
                                             one, an invariant solution.

For every failing orbit representative of plain min-sum in
results/gate1/failures_T{d}.jsonl[.gz], with error e and syndrome s = H e:

  G_s     the automorphisms of the Tanner graph of T_d that fix s. For d >= 5
          the automorphisms are the 8 d^2 lattice maps p -> M p + t (M one of
          the eight symmetries of the square, t a translation); G_s is the
          subset that maps the set of unsatisfied vertices onto itself.
  test 1  is there x with H x = s and g(x) = x for every g in G_s?
  test 2  is there such an x in the coset of e (x + e a sum of face boundaries)?

Classes, one per failure:

  no_invariant_solution       test 1 fails. Corollary 1 applies: every decision
                              of min-sum is G_s-invariant, so none satisfies
                              the syndrome, for any number of iterations.
  invariant_only_wrong_coset  test 1 passes, test 2 fails. Corollary 1 as stated
                              does not apply, but no G_s-invariant solution
                              lies in the coset of e: min-sum cannot succeed.
  invariant_in_coset          test 2 passes. The symmetry of the syndrome does
                              not forbid success; the failure needs another
                              explanation. (G_s trivial is the extreme case.)

How the tests are decided. x is G_s-invariant iff it is constant on the orbits
of G_s on the edges, so x is one bit per orbit. The check at vertex v then
reads: sum over orbits O of (|O meets the four edges at v| mod 2) x_O = s_v.
Test 1 is the solvability of these equations over F_2. Test 2 adds two
equations: x and e cross each of the two cuts h(0, .) and u(., 0) with the same
parity. An unsolvable system comes with a certificate, a set of vertices whose
equations sum to 0 = 1. The certificate is called "local" when one unsatisfied
vertex is enough: every orbit meets its four edges an even number of times.

Checks made on every record (the run stops if one fails):
  the syndrome in the log equals H e computed here;
  the orbit size in the log equals 8 d^2 / (number of lattice maps fixing e);
  the outcome in the log agrees with the class (no_invariant_solution must
  be "invalid"; invariant_only_wrong_coset must not be a success);
  the number of records equals fail_orbits in results/gate1/summary.csv
  (if it does not, the log is a sample and the counts are labelled so).

With --lemma (on by default when msd.ms imports and numba is on) the run also
decodes every failure with the first author's min-sum (msd/ms.py). It checks
that the decoder's outcome is the one in the log, and it checks Lemma 1 on the
decoder's log: beliefs, check-to-qubit messages and decisions are G_s-invariant
after every iteration. This is a numerical check on these inputs, not a proof.

Output: results/r4/classes_T{d}.csv (one row per failing orbit) and
results/r4/summary_T{d}.md. The files carry no date or machine name, so a
second run on another computer must reproduce them byte for byte:
`git status results/r4` is the comparison.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CLASSES = ("no_invariant_solution", "invariant_only_wrong_coset", "invariant_in_coset")

# The eight symmetries of the square lattice that fix the origin, as (a, b, c, e):
# (x, y) -> (a x + b y, c x + e y).
POINT_OPS = (
    ((1, 0, 0, 1), "translation"),
    ((0, -1, 1, 0), "quarter-turn"),
    ((-1, 0, 0, -1), "half-turn"),
    ((0, 1, -1, 0), "quarter-turn"),
    ((1, 0, 0, -1), "reflection, axis parallel to x"),
    ((-1, 0, 0, 1), "reflection, axis parallel to y"),
    ((0, 1, 1, 0), "reflection, axis parallel to x = y"),
    ((0, -1, -1, 0), "reflection, axis parallel to x = -y"),
)


class Sym:
    """One lattice map: vp[v] is the image of vertex v, ep[q] the image of edge q."""

    __slots__ = ("op", "tx", "ty", "vp", "ep")

    def __init__(self, op, tx, ty, vp, ep):
        self.op, self.tx, self.ty, self.vp, self.ep = op, tx, ty, vp, ep


class Torus:
    """T_d in the project's indexing (README, Conventions).

    vertex v(x, y)              index x + d*y
    edge   h(x, y)              index x + d*y,        from v(x, y) to v(x+1, y)
    edge   u(x, y)              index d*d + x + d*y,  from v(x, y) to v(x, y+1)
                                (the enumerator's logs print u(x, y) as v(x, y))
    face   f(x, y)              boundary h(x, y) + u(x+1, y) + h(x, y+1) + u(x, y)
    Checks are the vertices: s_v is the parity of the error edges at v.
    """

    def __init__(self, d: int):
        if d < 5:
            raise ValueError("need d >= 5: the Tanner graph of T_4 has 384 automorphisms, not 8 d^2")
        self.d, self.m, self.n = d, d * d, 2 * d * d
        dd = d * d

        def V(x, y):
            return (x % d) + d * (y % d)

        self.ends = [None] * self.n
        for y in range(d):
            for x in range(d):
                self.ends[x + d * y] = (V(x, y), V(x + 1, y))
                self.ends[dd + x + d * y] = (V(x, y), V(x, y + 1))
        self.edge_of = {frozenset(p): q for q, p in enumerate(self.ends)}
        self.star = [[] for _ in range(self.m)]  # the four edges at each vertex
        for q, (a, b) in enumerate(self.ends):
            self.star[a].append(q)
            self.star[b].append(q)
        self.cut_h = [d * y for y in range(d)]        # h(0, y) for all y
        self.cut_v = [dd + x for x in range(d)]       # u(x, 0) for all x
        self.faces = [(x + d * y, dd + V(x + 1, y), V(x, y + 1), dd + x + d * y)
                      for y in range(d) for x in range(d)]
        self.group = []
        for op, ((a, b, c, e), _) in enumerate(POINT_OPS):
            for ty in range(d):
                for tx in range(d):
                    vp = tuple(V(a * x + b * y + tx, c * x + e * y + ty) for y in range(d) for x in range(d))
                    ep = tuple(self.edge_of[frozenset((vp[p], vp[q]))] for p, q in self.ends)
                    self.group.append(Sym(op, tx, ty, vp, ep))

    # -- names ------------------------------------------------------------
    def vname(self, v: int) -> str:
        return f"v({v % self.d},{v // self.d})"

    def ename(self, q: int, vertical: str = "u") -> str:
        r = q % self.m
        return f"{'h' if q < self.m else vertical}({r % self.d},{r // self.d})"

    def describe(self, support, vertical: str = "u") -> str:
        return "+".join(self.ename(q, vertical) for q in sorted(support)) or "0"

    def parse(self, text: str):
        """'h(0,0)+u(0,0)' -> sorted tuple of edge indices. 'v(x,y)' is accepted for u(x,y)."""
        sup = set()
        for kind, x, y in re.findall(r"([huv])\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)", text):
            q = (int(x) % self.d) + self.d * (int(y) % self.d) + (0 if kind == "h" else self.m)
            sup ^= {q}
        if not sup:
            raise ValueError(f"no edges in {text!r}")
        return tuple(sorted(sup))

    # -- the code ---------------------------------------------------------
    def syndrome(self, support) -> frozenset:
        s = set()
        for q in support:
            s ^= {self.ends[q][0]}
            s ^= {self.ends[q][1]}
        return frozenset(s)

    def stabiliser(self, vertices) -> list:
        """The lattice maps that send the vertex set onto itself (G_s for a syndrome)."""
        S = frozenset(vertices)
        return [g for g in self.group if all(g.vp[v] in S for v in S)]

    def support_stabiliser_order(self, support) -> int:
        P = frozenset(support)
        return sum(1 for g in self.group if all(g.ep[q] in P for q in P))

    def edge_orbits(self, syms):
        """(orb, k): orb[q] in 0..k-1 is the orbit of edge q under the group generated by syms."""
        parent = list(range(self.n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for g in syms:
            ep = g.ep
            for q in range(self.n):
                a, b = find(q), find(ep[q])
                if a != b:
                    parent[a] = b
        label, orb = {}, [0] * self.n
        for q in range(self.n):
            orb[q] = label.setdefault(find(q), len(label))
        return orb, len(label)

    def H(self):
        """H as a 0/1 uint8 matrix (vertices x edges), for the decoder in msd/ms.py."""
        import numpy as np
        H = np.zeros((self.m, self.n), dtype=np.uint8)
        for q, (a, b) in enumerate(self.ends):
            H[a, q] = H[b, q] = 1
        return H


class GF2System:
    """Linear equations over F_2 in k unknowns. A row is an integer: bit j is the
    coefficient of unknown j, bit k the right-hand side. add() returns None while
    the system stays solvable, else the set of equation tags that sum to 0 = 1."""

    def __init__(self, k: int):
        self.k = k
        self.mask = (1 << k) - 1
        self.pivots = {}  # leading bit -> (row, tags)

    def copy(self) -> "GF2System":
        other = GF2System(self.k)
        other.pivots = dict(self.pivots)
        return other

    def add(self, row: int, tag: int):
        tags = 1 << tag
        while row & self.mask:
            p = (row & self.mask).bit_length() - 1
            if p not in self.pivots:
                self.pivots[p] = (row, tags)
                return None
            r, t = self.pivots[p]
            row ^= r
            tags ^= t
        return tags if row >> self.k else None

    def solution(self, free: int = 0) -> int:
        """The solution whose free unknowns take the bits of `free`. A pivot row has
        its leading bit p and otherwise only lower bits, so the pivots are solved
        from the lowest up."""
        x = free
        for p in sorted(self.pivots):
            row, _ = self.pivots[p]
            bit = (row >> self.k) & 1
            bit ^= bin(row & x & ((1 << p) - 1)).count("1") & 1
            if bit:
                x |= 1 << p
        return x

    def free_unknowns(self):
        return [j for j in range(self.k) if j not in self.pivots]


def _bits(x: int):
    out = []
    while x:
        low = x & -x
        out.append(low.bit_length() - 1)
        x ^= low
    return out


def classify(T: Torus, support, syms=None, want_solution: bool = False) -> dict:
    """The two tests for one error. syms=None uses the whole G_s; a list of maps uses the
    group they generate (each must fix the syndrome)."""
    S = T.syndrome(support)
    G = T.stabiliser(S) if syms is None else syms
    orb, k = T.edge_orbits(G)
    system = GF2System(k)
    local, certificate = [], None
    for v in range(T.m):
        lhs = 0
        for q in T.star[v]:
            lhs ^= 1 << orb[q]
        if v in S and lhs == 0:
            local.append(v)
        bad = system.add(lhs | ((v in S) << k), v)
        if bad is not None and certificate is None:
            certificate = bad
    out = {"syndrome": S, "group": G, "group_order": len(G), "edge_orbits": k,
           "local_witnesses": local, "certificate": [], "solution": None, "solution_in_coset": None}
    if certificate is not None:
        out["cls"] = CLASSES[0]
        out["certificate"] = _bits(certificate)
        return out
    P = set(support)
    any_coset = system.copy()
    in_coset = True
    for j, cut in enumerate((T.cut_h, T.cut_v)):
        lhs = 0
        for q in cut:
            lhs ^= 1 << orb[q]
        rhs = sum(1 for q in cut if q in P) & 1
        if system.add(lhs | (rhs << k), T.m + j) is not None:
            in_coset = False
    out["cls"] = CLASSES[2] if in_coset else CLASSES[1]
    if want_solution:
        e_invariant = all(g.ep[q] in P for g in G for q in P)
        out["solution"] = _lightest(T, any_coset, orb, k)
        if in_coset:
            out["solution_in_coset"] = _lightest(T, system, orb, k)
            if not out["solution_in_coset"][1] and e_invariant:
                out["solution_in_coset"] = (sorted(P), "e")
    return out


def _lightest(T: Torus, system: GF2System, orb, k: int, max_free: int = 18):
    """(edges, exact): an invariant solution of the system. With at most max_free free
    unknowns every solution is tried and the lightest returned (exact = True)."""
    size = Counter(orb)
    members = defaultdict(list)
    for q, o in enumerate(orb):
        members[o].append(q)

    def weight(x):
        return sum(size[o] for o in _bits(x))

    best = system.solution()
    free = system.free_unknowns()
    exact = len(free) <= max_free
    if exact and free:
        homog = GF2System(k)
        homog.pivots = {p: (row & system.mask, t) for p, (row, t) in system.pivots.items()}
        basis = [homog.solution(1 << f) for f in free]
        x, wbest = best, weight(best)
        for i in range(1, 1 << len(free)):
            x ^= basis[(i & -i).bit_length() - 1]  # Gray code: one basis vector per step
            w = weight(x)
            if w < wbest:
                best, wbest = x, w
    edges = sorted(q for o in _bits(best) for q in members[o])
    return edges, exact


def same_coset(T: Torus, a, b) -> bool:
    """True iff a + b crosses both cuts an even number of times (a, b with one syndrome)."""
    diff = set(a) ^ set(b)
    return all(sum(1 for q in cut if q in diff) % 2 == 0 for cut in (T.cut_h, T.cut_v))


# -- describing a symmetry ---------------------------------------------------
def _coord(coeffs, const, d):
    a, b = coeffs
    c = ((const + d // 2) % d) - d // 2  # centred representative
    var, sign = ("x", a) if a else ("y", b)
    if sign > 0:
        return var if c == 0 else f"{var} {'+' if c > 0 else '-'} {abs(c)}"
    return f"-{var}" if c == 0 else f"{c} - {var}"


def describe_sym(T: Torus, g: Sym) -> str:
    (a, b, c, e), kind = POINT_OPS[g.op]
    formula = f"(x, y) -> ({_coord((a, b), g.tx, T.d)}, {_coord((c, e), g.ty, T.d)})"
    twice = all(g.vp[g.vp[v]] == v for v in range(T.m))
    if g.op == 0:
        kind = "identity" if (g.tx, g.ty) == (0, 0) else "translation"
    elif g.op >= 4 and not twice:
        kind = "glide " + kind
    fixed_v = sum(1 for v in range(T.m) if g.vp[v] == v)
    fixed_e = sum(1 for q in range(T.n) if g.ep[q] == q)
    return f"{formula:<34} {kind}; fixed vertices: {fixed_v}, fixed edges: {fixed_e}"


def _solution_lines(T: Torus, res: dict, support, indent: str):
    """Lines for --solutions. A solution is (edges, how): how is True for the lightest
    (every invariant solution was tried), "e" for e itself, False for an arbitrary one."""
    L = []
    best, mine = res["solution"], res["solution_in_coset"]
    if mine is not None:
        edges, how = mine
        if how == "e":
            L.append(f"{indent}e itself is invariant (too many invariant solutions on this size to search for the lightest)")
        elif how:
            L.append(f"{indent}lightest invariant solution in the coset of e: {T.describe(edges)}  (weight {len(edges)})")
        else:
            L.append(f"{indent}(too many invariant solutions on this size to search for the lightest; try a smaller d)")
    if best is not None and best[1] is True and (mine is None or len(best[0]) < len(mine[0])):
        edges, _ = best
        L.append(f"{indent}lightest invariant solution in any coset: {T.describe(edges)}  (weight {len(edges)}, "
                 f"{'the coset of e' if same_coset(T, edges, support) else 'another coset'})")
    return L


def explain(T: Torus, support, solutions: bool = False) -> str:
    res = classify(T, support, want_solution=solutions)
    S = sorted(res["syndrome"])
    L = [f"T{T.d}, error e = {T.describe(support)}  (weight {len(support)})",
         f"unsatisfied vertices: {' '.join(T.vname(v) for v in S)}",
         f"|G_s| = {res['group_order']} of the {len(T.group)} lattice maps; G_s has {res['edge_orbits']} orbits on the {T.n} edges",
         ""]
    verdicts = {CLASSES[0]: "NO solution is invariant under this map alone",
                CLASSES[1]: "invariant solutions exist, none in the coset of e",
                CLASSES[2]: "an invariant solution exists in the coset of e"}
    for i, g in enumerate(res["group"], 1):
        one = classify(T, support, syms=[g], want_solution=solutions)
        moved = ", ".join(f"{T.vname(v)}->{T.vname(g.vp[v])}" for v in S if g.vp[v] != v) or "each one fixed"
        L.append(f"  g{i}: {describe_sym(T, g)}")
        L.append(f"      unsatisfied vertices: {moved}")
        L.append(f"      {verdicts[one['cls']]}")
        if one["local_witnesses"] and one["cls"] == CLASSES[0]:
            v = one["local_witnesses"][0]
            parts = defaultdict(list)
            for q in T.star[v]:
                parts[one_orbit(T, [g], q)].append(T.ename(q))
            L.append(f"      at {T.vname(v)} it joins the four edges as " + "  ".join("{" + ", ".join(p) + "}" for p in parts.values()))
        if solutions:
            L += _solution_lines(T, one, support, "      ")
    L.append("")
    L.append(f"class: {res['cls']}")
    if res["cls"] == CLASSES[0]:
        if res["local_witnesses"]:
            L.append("local certificate: under G_s every edge orbit meets the four edges at "
                     + ", ".join(T.vname(v) for v in res["local_witnesses"])
                     + " an even number of times, so a G_s-invariant x has even parity there, while s = 1 there")
        else:
            L.append("certificate (no single vertex is enough): the equations at "
                     + " ".join(T.vname(v) for v in res["certificate"]) + " sum to 0 = 1")
    elif solutions:
        L += _solution_lines(T, res, support, "")
    return "\n".join(L)


def one_orbit(T: Torus, syms, q: int) -> frozenset:
    seen, stack = {q}, [q]
    while stack:
        x = stack.pop()
        for g in syms:
            y = g.ep[x]
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return frozenset(seen)


# -- the run -------------------------------------------------------------------
def read_ms_failures(path_base: str, wmax: int):
    # the committed log first: T7 and T9 are committed gzipped, and a plain copy left by a
    # local re-run is ignored by git
    path = path_base + ".gz" if os.path.exists(path_base + ".gz") else path_base
    if not os.path.exists(path):
        raise FileNotFoundError(f"no failure log {path_base}[.gz]")
    opener = gzip.open if path.endswith(".gz") else open
    recs = []
    with opener(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            if r.get("decoder") == "MS" and int(r["w"]) <= wmax and r["outcome"].get("MS", "success") != "success":
                recs.append(r)
    recs.sort(key=lambda r: (int(r["w"]), tuple(r["support"])))
    return recs, os.path.relpath(path, ROOT)


def summary_counts(d: int, summary_csv: str) -> dict:
    out = {}
    if os.path.exists(summary_csv):
        with open(summary_csv) as f:
            for row in csv.DictReader(f):
                if row["decoder"] == "MS" and int(row["d"]) == d and row["mode"] == "representatives":
                    out[int(row["w"])] = (int(row["fail_orbits"]), int(row["fail_patterns"]))
    return out


def lemma_check(T: Torus, items, max_iter: int):
    """Decode each (support, G_s) with msd.ms.min_sum and check Lemma 1 on the log:
    for every g in G_s the beliefs, the check-to-qubit messages and the decisions are
    unchanged by g after every iteration. Returns (outputs, violations): outputs[i] is
    the decoder's answer for item i as a sorted tuple of edges, or None if it did not
    converge; violations lists (support, map) pairs."""
    import numpy as np
    from msd import ms
    graph = ms.tanner_graph(T.H())
    index = {(int(c), int(q)): j for j, (c, q) in enumerate(zip(graph.edge_chk, graph.edge_var))}
    cache, violations, outputs = {}, [], []
    for support, G in items:
        s = np.zeros(T.m, dtype=np.uint8)
        s[list(T.syndrome(support))] = 1
        res = ms.min_sum(graph, s, llr=1, max_iter=max_iter, log=True)
        outputs.append(tuple(int(q) for q in np.flatnonzero(res.e_hat)) if res.converged else None)
        for g in G:
            key = (g.op, g.tx, g.ty)
            if key not in cache:
                ep = np.array(g.ep, dtype=np.int64)
                me = np.array([index[(g.vp[int(c)], g.ep[int(q)])]
                               for c, q in zip(graph.edge_chk, graph.edge_var)], dtype=np.int64)
                cache[key] = (ep, me)
            ep, me = cache[key]
            ok = (np.array_equal(res.lam_log[:, ep], res.lam_log)
                  and np.array_equal(res.c2v_log[:, me], res.c2v_log)
                  and np.array_equal(res.last[ep], res.last))
            if not ok:
                violations.append((support, key))
    return outputs, violations


def run(d: int, wmax: int, results: str, out: str, lemma: bool, max_iter: int) -> str:
    T = Torus(d)
    recs, log_path = read_ms_failures(os.path.join(results, f"failures_T{d}.jsonl"), wmax)
    expected = summary_counts(d, os.path.join(results, "summary.csv"))
    G = len(T.group)
    rows, lemma_items, problems = [], [], []
    for r in recs:
        sup = tuple(int(q) for q in r["support"])
        res = classify(T, sup)
        S = res["syndrome"]
        logged = frozenset((int(x) % d) + d * (int(y) % d) for x, y in r["syndrome"])
        if logged != S:
            problems.append(f"{r['desc']}: the syndrome in the log is not H e")
        if G % int(r["orbit_size"]) or T.support_stabiliser_order(sup) != G // int(r["orbit_size"]):
            problems.append(f"{r['desc']}: orbit size {r['orbit_size']} does not match the stabiliser of e")
        outcome = r["outcome"]["MS"]
        if (res["cls"] == CLASSES[0] and outcome != "invalid") or (res["cls"] == CLASSES[1] and outcome == "success"):
            problems.append(f"{r['desc']}: outcome {outcome} contradicts class {res['cls']}")
        witness = "-"
        if res["cls"] == CLASSES[0]:
            witness = "local" if res["local_witnesses"] else "combined"
        wv = res["local_witnesses"] or res["certificate"]
        rows.append({
            "d": d, "w": int(r["w"]), "support": " ".join(map(str, sup)), "error": T.describe(sup),
            "orbit_size": int(r["orbit_size"]), "degenerate": int(bool(r["degenerate"])),
            "outcome": outcome, "ms_status": r.get("status", ""),
            "syndrome_weight": len(S), "group_order": res["group_order"], "edge_orbits": res["edge_orbits"],
            "class": res["cls"], "certificate": witness,
            "certificate_vertices": " ".join(T.vname(v) for v in wv) if res["cls"] == CLASSES[0] else "",
        })
        lemma_items.append((sup, res["group"]))
    if problems:
        raise SystemExit("R4 STOPPED, a check failed:\n  " + "\n  ".join(problems[:20]))

    os.makedirs(out, exist_ok=True)
    csv_path = os.path.join(out, f"classes_T{d}.csv")
    with open(csv_path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)

    weights = sorted({x["w"] for x in rows})
    L = [f"# R4 on T{d}: plain min-sum failures of weight <= {wmax}, classified by the symmetry of the syndrome",
         "",
         f"Made by `python scripts/r4_symmetry.py --d {d} --wmax {wmax}` from `{log_path}`, which holds failures of "
         f"weight {weights[0]} to {weights[-1]} in that range. "
         f"One row per failing orbit in `classes_T{d}.csv`. Definitions: the head of the script.",
         "",
         "| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e | of these, G_s trivial | log |",
         "|---|---|---|---|---|---|---|"]

    def cell(sel):
        return f"{len(sel)} ({sum(x['orbit_size'] for x in sel)})"

    for w in weights + ["all"]:
        sel = [x for x in rows if w == "all" or x["w"] == w]
        parts = [cell([x for x in sel if x["class"] == c]) for c in CLASSES]
        trivial = cell([x for x in sel if x["class"] == CLASSES[2] and x["group_order"] == 1])
        if w == "all":
            note = ""
        elif w in expected:
            got = (len(sel), sum(x["orbit_size"] for x in sel))
            note = "complete" if got == expected[w] else f"SAMPLE: summary.csv has {expected[w][0]} ({expected[w][1]})"
        else:
            note = "not in summary.csv"
        L.append(f"| {w} | {cell(sel)} | " + " | ".join(parts) + f" | {trivial} | {note} |")
    L += ["", "Entries are orbits, with patterns in brackets. \"Complete\": the log holds every failing orbit that "
              "`results/gate1/summary.csv` counts at that weight.", ""]

    obstructed = [x for x in rows if x["class"] == CLASSES[0]]
    L += ["## Where Corollary 1 applies", "",
          "| weight | no invariant solution | local certificate (one unsatisfied vertex) | needs several vertices | degenerate | non-degenerate |",
          "|---|---|---|---|---|---|"]
    for w in weights:
        sel = [x for x in obstructed if x["w"] == w]
        L.append(f"| {w} | {cell(sel)} | {cell([x for x in sel if x['certificate'] == 'local'])} | "
                 f"{cell([x for x in sel if x['certificate'] == 'combined'])} | "
                 f"{cell([x for x in sel if x['degenerate']])} | {cell([x for x in sel if not x['degenerate']])} |")
    L += ["", "## Failures by the order of G_s", "",
          "| order of G_s | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |",
          "|---|---|---|---|---|"]
    for order in sorted({x["group_order"] for x in rows}):
        sel = [x for x in rows if x["group_order"] == order]
        L.append(f"| {order} | {cell(sel)} | " + " | ".join(cell([x for x in sel if x["class"] == c]) for c in CLASSES) + " |")
    nondeg = [x for x in rows if not x["degenerate"]]
    L += ["", "## Non-degenerate failures (du Crest et al., Def. 2)", ""]
    if nondeg:
        L.append("| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |")
        L.append("|---|---|---|---|---|")
        for w in sorted({x["w"] for x in nondeg}):
            sel = [x for x in nondeg if x["w"] == w]
            L.append(f"| {w} | {cell(sel)} | " + " | ".join(cell([x for x in sel if x["class"] == c]) for c in CLASSES) + " |")
    else:
        L.append("None at these weights.")
    L += ["", "## The weight-2 failures", ""]
    for x in rows:
        if x["w"] == 2:
            L.append(f"- `{x['error']}`: |G_s| = {x['group_order']}, {x['class']}, certificate {x['certificate']}"
                     f" at {x['certificate_vertices'] or '-'}; orbit of {x['orbit_size']} patterns")
    L += ["", "## Checks", "",
          f"- {len(rows)} records: the logged syndrome equals H e; the logged orbit size equals {G} / |stabiliser of e| "
          "computed here; the logged outcome agrees with the class."]
    if lemma:
        print(f"T{d}: classified {len(rows)} failures. Now decoding each with msd.ms.min_sum, {max_iter} iterations "
              f"(the slow part: about 30 ms each on T9) ...", file=sys.stderr, flush=True)
        outputs, violations = lemma_check(T, lemma_items, max_iter)
        if violations:
            raise SystemExit("R4 STOPPED: Lemma 1 fails on msd.ms.min_sum for " + "; ".join(
                f"{T.describe(s)} under map {k}" for s, k in violations[:10]))
        disagree = []
        for x, (sup, _), e_hat in zip(rows, lemma_items, outputs):
            mine = "invalid" if e_hat is None else ("success" if same_coset(T, e_hat, sup) else "logical")
            if mine != x["outcome"]:
                disagree.append(f"{x['error']}: log {x['outcome']}, msd.ms {mine}")
        if disagree:
            raise SystemExit("R4 STOPPED: msd.ms.min_sum and the failure log disagree:\n  " + "\n  ".join(disagree[:20]))
        L.append(f"- `msd.ms.min_sum` (prior 1, flooding, {max_iter} iterations) on each of the {len(rows)} failing "
                 "representatives: its outcome is the one in the log (invalid: no convergence; logical: an answer in "
                 "another coset). Lemma 1 on its log: for every g in G_s the beliefs, the check-to-qubit messages and "
                 "the decisions are unchanged by g after every iteration. Violations: 0.")
    else:
        L.append("- Lemma 1 was not checked on the decoder in this run (`--no-lemma`, or numba off).")
    md_path = os.path.join(out, f"summary_T{d}.md")
    text = "\n".join(L) + "\n"
    with open(md_path, "w") as f:
        f.write(text)
    return text


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, nargs="+", default=[7, 9, 11])
    ap.add_argument("--wmax", type=int, default=4)
    ap.add_argument("--results", default=os.path.join(ROOT, "results", "gate1"), help="folder with failures_T{d}.jsonl[.gz] and summary.csv")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "r4"))
    ap.add_argument("--lemma", dest="lemma", action="store_true", default=None, help="check Lemma 1 on msd.ms.min_sum (default: on if numba is on)")
    ap.add_argument("--no-lemma", dest="lemma", action="store_false")
    ap.add_argument("--lemma-iter", type=int, default=100, help="iterations of each decode in the Lemma 1 check")
    ap.add_argument("--explain", metavar="PATTERN", help="one pattern in detail, e.g. \"h(0,0)+u(0,0)\"; give one --d (default 9)")
    ap.add_argument("--solutions", action="store_true", help="with --explain: print an invariant solution where one exists")
    args = ap.parse_args(argv)

    if args.explain:
        T = Torus(args.d[0] if len(args.d) == 1 else 9)
        print(explain(T, T.parse(args.explain), solutions=args.solutions))
        return 0

    lemma = args.lemma
    if lemma is None or lemma:
        sys.path.insert(0, ROOT)
        try:
            from msd import ms
            jit_on = bool(ms.JIT_ENABLED)
        except Exception as exc:  # pragma: no cover
            if lemma:
                raise SystemExit(f"--lemma needs msd.ms: {exc}")
            jit_on = False
        if lemma is None:
            lemma = jit_on
            if not jit_on:
                print("numba is off or msd.ms does not import: the Lemma 1 check is skipped (force it with --lemma).")
    for d in args.d:
        print(run(d, args.wmax, args.results, args.out, lemma, args.lemma_iter))
    shown = os.path.relpath(args.out, ROOT)
    print(f"Written: {args.out if shown.startswith('..') else shown}/classes_T*.csv and summary_T*.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
