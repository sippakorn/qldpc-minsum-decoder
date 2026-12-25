"""The decoders of the Gate 1 table, each as a function (engine, code, s) -> Outcome.

All of them call the same integer min-sum (``ms.MSEngine``) with the
certification bound ell_max = engine.max_iter. "Valid" means H e_hat = s.
"Lightest" means minimum Hamming weight, ties broken by the order in which
candidates were produced (documented per decoder). Every rule below is
deterministic; symmetry is broken only by the explicit index tie-breaks.

MS           plain min-sum.

MS-D_k R_loc (local belief-based decimation, k clamps at most)
             1. run MS for ell_max iterations (periodic runs are phase-aligned
                to ell_max, see ``_final_state``); if H e_hat = s stop.
             2. candidates = the unclamped qubits next to a check c with
                (H e_hat)_c != s_c (a "stuck" check).
             3. q = the candidate with the smallest |Lambda_q| (the most
                ambiguous). Exact ties are the only tie-break: the table
                reports the worst and the best case over the tied set.
             4. clamp q to 1 if Lambda_q < 0, else to 0 (the sign of its
                bias, as in BPGD; Lambda_q = 0 clamps to "no error"). A
                clamp deletes q from the graph and, if 1, flips the syndrome
                of its two checks (``MSEngine.run``). Never revised.
             5. rerun from scratch on the reduced graph; repeat up to k times.

MS-D_k R_loc1  as R_loc but step 4 always clamps to 1: an unsatisfied check
             has an odd number of error edges, so "error" is the natural guess
             for its most ambiguous qubit (variant added after the eps^4 log
             showed the sign rule clamping the true error edge to 0).

MS-D_k R_guess (local branching decimation)
             as R_loc for steps 1-2, then branch on every candidate qubit
             and both values, recursing with k-1; the output is the
             lightest valid output over all branches (Wursthorn's selection
             rule). No tie-break except among lightest candidates in
             different cosets (worst / best case reported; impossible when
             2|e| < d).

SPL_Delta    unit-splitter ensemble (Wursthorn et al., non-adaptive): choose
             Delta unit rows = qubits, run MS once for each of the 2^Delta
             value assignments (each is Delta clamps), output the lightest
             valid result (ties to the first assignment in binary order).
             Row choice 'adjacent': the first Delta distinct qubits taken
             from the unsatisfied checks of s in ascending check order, edges
             ascending within a check. Row choice 'random': Delta distinct
             qubits from a seeded RNG (seed = base seed xor a hash of s).

SC           all-single-clamps ensemble (impulse-style, Branch 6): run MS;
             if it converges that is the output. Otherwise run the 2n copies
             clamping one qubit q to one value v and output the lightest
             valid result (ties to the smallest (q, v)).

SB           stabiliser-blowup pre-processing + MS (du Crest-Mhalla-Savin
             Sec. IV-B, reference row); see ``sb.py`` for the construction
             and the greedy trigger, which was reconstructed from the text
             and validated against their Theorem 3.
"""

from __future__ import annotations

import itertools
from typing import Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .ms import CONVERGED, INF, INFEASIBLE, MAXITER, PERIODIC, MSEngine, MSResult, STATUS_NAMES
from .toric import INVALID, LOGICAL, SUCCESS, ToricCode


class Outcome(NamedTuple):
    e_hat: Optional[np.ndarray]   # valid correction, or None
    status: str                   # how it ended (see each decoder)
    info: Dict                    # clamps, ties, candidate counts, ...

    @property
    def valid(self) -> bool:
        return self.e_hat is not None


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _final_state(engine: MSEngine, s: np.ndarray, cq: Sequence[int], cv: Sequence[int]) -> MSResult:
    """MS result whose e_hat / Lambda are those after exactly ell_max
    iterations (for a periodic run the detector stops early; rerun to the
    iteration with the same phase as ell_max)."""
    r = engine.run(s, cq, cv)
    if r.status == PERIODIC:
        T = engine.max_iter
        t_eff = r.t0 + ((T - r.t0) % r.period)
        if t_eff != r.iterations:
            r2 = engine.run(s, cq, cv, max_iter=max(t_eff, 1))
            # keep the periodic status and cycle data, take the aligned state
            r = MSResult(PERIODIC, T, r2.e_hat, r2.lam, r.t0, r.period)
    return r


def _unsatisfied(engine: MSEngine, s_eff: np.ndarray, e_hat: np.ndarray, active: np.ndarray) -> np.ndarray:
    """Checks c with (H e_hat)_c != s'_c, counting active qubits only."""
    par = np.zeros(engine.m, dtype=np.uint8)
    for c in range(engine.m):
        p = 0
        for k in range(engine.chk_ptr[c], engine.chk_ptr[c + 1]):
            v = engine.edge_var[k]
            if active[v]:
                p ^= e_hat[v]
        par[c] = p
    return np.flatnonzero(par != s_eff)


def _check_qubits(engine: MSEngine, c: int) -> np.ndarray:
    return engine.edge_var[engine.chk_ptr[c]:engine.chk_ptr[c + 1]]


def _weight(e: np.ndarray) -> int:
    return int(e.sum())


# ---------------------------------------------------------------------------
# MS
# ---------------------------------------------------------------------------


def decode_ms(engine: MSEngine, code: ToricCode, s: np.ndarray, e: Optional[np.ndarray] = None) -> Outcome:
    r = engine.run(s)
    info = {"iterations": r.iterations, "ms_status": STATUS_NAMES[r.status], "t0": r.t0, "period": r.period}
    e_hat = r.e_hat if r.converged else None
    if e is not None:
        cls = code.classify(e, e_hat)
        info["cols"] = {"MS": cls}
        info["cls"] = cls
    return Outcome(e_hat, STATUS_NAMES[r.status], info)


# ---------------------------------------------------------------------------
# MS-D_k: worst case and best case over the tie-breaks
# ---------------------------------------------------------------------------
#
# Result of one tie-break path: None (no valid output) or (weight, ok) with
# ok = the valid output is equivalent to e (SUCCESS); ok = False means LOGICAL.
# A decoder evaluation returns the SET of results reachable over all choices
# at the tie-breaks (R_loc: the tied most-ambiguous qubits; R_guess: ties
# among lightest candidates). Both "every result is a success" (worst case)
# and "some result is a success" (best case) are invariant under Aut(T_d), so
# one representative per orbit certifies them, and they bracket every
# deterministic tie-break rule.


def _results_to_cls(results, best: bool) -> int:
    valid = [r for r in results if r is not None]
    if best:
        if any(r[1] for r in valid):
            return SUCCESS
        return LOGICAL if valid else INVALID
    if None in results:
        return INVALID
    if any(not r[1] for r in valid):
        return LOGICAL
    return SUCCESS


def decode_msd(engine: MSEngine, code: ToricCode, s: np.ndarray, e: np.ndarray, kmax: int,
               rule: str = "loc", run_budget: int = 2_000_000) -> Outcome:
    """MS-D_k for every k = 1..kmax in one tree walk, with rule 'loc'
    (belief-based, sign of the bias), 'loc1' (belief-based, clamp to 1) or
    'guess' (branch on every unclamped qubit of the stuck check, lightest
    valid output). Returns an Outcome whose info carries 'cols' =
    {MSD{k}{rule}: worst-case class, MSD{k}{rule}+: best-case class},
    'results' (the reachable (weight, ok) results per k), 'runs' and the
    root trace.

    Run counter. info['runs_by_k'][k] is the number of min-sum runs made with
    at most k clamps: the plain run plus one run per distinct clamp set. For
    'guess' this is the price of decoding this syndrome once with MS-D_k: the
    rule tries every branch before it picks the lightest output, so the count
    does not depend on luck, and it does not depend on kmax. Two clamps chosen
    in either order give the same reduced graph and count once. For 'loc' and
    'loc1' the walk follows every tie-break path, so the count is NOT the
    price of one decode (that is at most k + 1 runs)."""
    if rule not in ("loc", "loc1", "guess"):
        raise ValueError("rule must be 'loc', 'loc1' or 'guess'")
    memo: Dict = {}
    stats = {"runs": 0, "budget": run_budget, "trace": None, "by_size": [0] * (kmax + 1)}
    S = _msd_rec(engine, code, s, e, kmax, rule, frozenset(), memo, stats)
    cols = {}
    results = {}
    for k in range(1, kmax + 1):
        cols[f"MSD{k}{rule}"] = _results_to_cls(S[k], best=False)
        cols[f"MSD{k}{rule}+"] = _results_to_cls(S[k], best=True)
        results[k] = sorted((r if r is not None else (-1, False)) for r in S[k])
    cls = cols[f"MSD{kmax}{rule}"]
    best = cols[f"MSD{kmax}{rule}+"]
    runs_by_k = {k: sum(stats["by_size"][:k + 1]) for k in range(1, kmax + 1)}
    info = {"cols": cols, "cls": cls, "best_cls": best, "results": results, "runs": stats["runs"],
            "runs_by_k": runs_by_k,
            "root": stats["trace"], "budget_exceeded": stats["runs"] >= run_budget}
    status = "converged" if cls == SUCCESS else ("ambiguous" if best == SUCCESS else "no_valid" if cls == INVALID else "logical")
    return Outcome(None, status, info)


def _msd_rec(engine, code, s, e, kmax, rule, clamps: frozenset, memo, stats):
    """Returns S, a list of result sets: S[j] = results reachable with j
    more clamps allowed, j = 0..kmax - |clamps|."""
    if clamps in memo:
        return memo[clamps]
    budget = kmax - len(clamps)
    cl = sorted(clamps)
    cq = [q for q, _ in cl]
    cv = [v for _, v in cl]
    r = _final_state(engine, s, cq, cv)   # one run (the phase re-run is the periodicity detector's, not the decoder's)
    stats["runs"] += 1
    stats["by_size"][len(clamps)] += 1
    if r.converged:
        ok = code.classify(e, r.e_hat) == SUCCESS
        S = [{(int(r.e_hat.sum()), ok)} for _ in range(budget + 1)]
        memo[clamps] = S
        return S
    S = [{None} for _ in range(budget + 1)]
    if r.status == INFEASIBLE or budget == 0 or stats["runs"] >= stats["budget"]:
        memo[clamps] = S
        return S
    for j in range(1, budget + 1):
        S[j] = set()   # filled from the children; None only if a path has no valid output
    active = np.ones(engine.n, dtype=np.uint8)
    if cq:
        active[np.asarray(cq, dtype=np.int64)] = 0
    s_eff = engine.clamped_syndrome(s, cq, cv) if cq else s
    unsat = _unsatisfied(engine, s_eff, r.e_hat, active)
    # candidates: every unclamped qubit next to an unsatisfied check
    cand_set = []
    trace = []
    for c in unsat:
        c = int(c)
        cands = [int(q) for q in _check_qubits(engine, c) if active[q]]
        trace.append({"check": c, "candidates": cands, "lam": [int(r.lam[q]) for q in cands]})
        for q in cands:
            if q not in cand_set:
                cand_set.append(q)
    if cand_set:
        if rule in ("loc", "loc1"):
            mmin = min(abs(int(r.lam[q])) for q in cand_set)
            tied = [q for q in cand_set if abs(int(r.lam[q])) == mmin]
            if not clamps:
                stats["tied"] = tied
            for q in tied:
                v = 1 if (rule == "loc1" or r.lam[q] < 0) else 0
                Sc = _msd_rec(engine, code, s, e, kmax, rule, clamps | {(q, v)}, memo, stats)
                for j in range(1, budget + 1):
                    S[j] |= Sc[j - 1]
        else:
            sets = [_msd_rec(engine, code, s, e, kmax, rule, clamps | {(q, v)}, memo, stats)
                    for q in cand_set for v in (0, 1)]
            for j in range(1, budget + 1):
                S[j] |= _lightest_over_branches([Sb[j - 1] for Sb in sets])
    for j in range(1, budget + 1):
        if not S[j]:   # no stuck check with an unclamped qubit: nothing to clamp
            S[j] = {None}
    if not clamps:
        stats["trace"] = {"ms_status": STATUS_NAMES[r.status], "t0": r.t0, "period": r.period,
                          "unsat": [int(c) for c in unsat], "per_check": trace,
                          "candidates": cand_set, "tied": stats.get("tied")}
    memo[clamps] = S
    return S


def _lightest_over_branches(sets):
    """Results reachable as 'the lightest valid output over the branches'
    when each branch b can produce any result of sets[b] (ties among the
    lightest: either side)."""
    out = set()
    if all(None in S for S in sets):
        out.add(None)
    for b, S in enumerate(sets):
        for res in S:
            if res is None:
                continue
            w = res[0]
            if all(any(r2 is None or r2[0] >= w for r2 in S2) for b2, S2 in enumerate(sets) if b2 != b):
                out.add(res)
    return out


# ---------------------------------------------------------------------------
# unit-splitter ensemble
# ---------------------------------------------------------------------------


def splitter_rows(code: ToricCode, s: np.ndarray, delta: int, rule: str = "adjacent",
                  seed: int = 0) -> List[int]:
    if rule == "adjacent":
        rows: List[int] = []
        for c in np.flatnonzero(s):
            for q in code.chk_q[int(c)]:
                q = int(q)
                if q not in rows:
                    rows.append(q)
                    if len(rows) == delta:
                        return rows
        return rows  # fewer than delta if s is tiny (s = 0 gives [])
    if rule == "random":
        h = int(np.frombuffer(np.packbits(s).tobytes().ljust(8, b"\0")[:8], dtype=np.uint64)[0])
        rng = np.random.default_rng((seed ^ h) & 0xFFFFFFFFFFFF)
        return [int(q) for q in rng.choice(code.n, size=delta, replace=False)]
    raise ValueError("rule must be 'adjacent' or 'random'")


def _lightest_outcome(code: ToricCode, e: np.ndarray, cands: List[np.ndarray], info: Dict) -> Outcome:
    """Lightest valid candidate; worst/best case over the tie among the
    lightest (info['cls'], info['best_cls'])."""
    if not cands:
        info.update({"cls": INVALID, "best_cls": INVALID, "candidates": 0})
        info["cols"] = {info["name"]: INVALID, info["name"] + "+": INVALID}
        return Outcome(None, "no_valid", info)
    ws = [_weight(c) for c in cands]
    wmin = min(ws)
    light = [c for c, w in zip(cands, ws) if w == wmin]
    oks = [code.classify(e, c) == SUCCESS for c in light]
    cls = SUCCESS if all(oks) else LOGICAL
    best = SUCCESS if any(oks) else LOGICAL
    info.update({"cls": cls, "best_cls": best, "candidates": len(cands), "lightest": len(light), "weight": wmin})
    info["cols"] = {info["name"]: cls, info["name"] + "+": best}
    status = "converged" if cls == SUCCESS else ("ambiguous" if best == SUCCESS else "logical")
    return Outcome(light[0], status, info)


def decode_splitter(engine: MSEngine, code: ToricCode, s: np.ndarray, e: np.ndarray, delta: int,
                    rule: str = "adjacent", seed: int = 0) -> Outcome:
    name = f"SPL{delta}" + ("rand" if rule == "random" else "")
    if not s.any():
        z = np.zeros(code.n, dtype=np.uint8)
        return Outcome(z, "converged", {"rows": [], "cls": SUCCESS, "best_cls": SUCCESS, "candidates": 1,
                                        "cols": {name: SUCCESS, name + "+": SUCCESS}})
    rows = splitter_rows(code, s, delta, rule, seed)
    cands = []
    for bits in itertools.product((0, 1), repeat=len(rows)):
        r = engine.run(s, rows, list(bits))
        if r.converged:
            cands.append(r.e_hat)
    return _lightest_outcome(code, e, cands, {"rows": rows, "name": name})


# ---------------------------------------------------------------------------
# all-single-clamps ensemble (impulse-style)
# ---------------------------------------------------------------------------


def decode_single_clamps(engine: MSEngine, code: ToricCode, s: np.ndarray, e: np.ndarray) -> Outcome:
    r = engine.run(s)
    if r.converged:
        cls = code.classify(e, r.e_hat)
        return Outcome(r.e_hat, "converged", {"clamp": None, "candidates": 1, "cls": cls, "best_cls": cls,
                                              "cols": {"SC": cls, "SC+": cls}})
    cands = []
    for q in range(code.n):
        for v in (0, 1):
            rr = engine.run(s, [q], [v])
            if rr.converged:
                cands.append(rr.e_hat)
    return _lightest_outcome(code, e, cands, {"clamp": "ensemble", "name": "SC"})


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------


def split_spec(name: str, kmax: int = 3) -> Tuple[str, int]:
    """'MSDguess@2' -> ('MSDguess', 2): a decoder spec may carry its own kmax,
    so that one run can use k <= 3 for R_loc and k <= 2 for R_guess."""
    base, _, k = name.partition("@")
    return base, (int(k) if k else kmax)


def decoder_columns(name: str, kmax: int = 3) -> List[str]:
    """Table columns produced by decoder spec ``name``: 'MS' and 'SB' one
    column; 'MSDloc', 'MSDloc1', 'MSDguess' the columns MSD{k}{rule} and
    MSD{k}{rule}+ for k = 1..kmax; SPL/SC the column and its '+' twin."""
    name, kmax = split_spec(name, kmax)
    if name in ("MS", "SB"):
        return [name]
    if name.startswith("MSD"):
        rule = name[3:]
        if rule not in ("loc", "loc1", "guess"):
            raise ValueError(f"unknown decoder {name}")
        cols = []
        for k in range(1, kmax + 1):
            cols += [f"MSD{k}{rule}", f"MSD{k}{rule}+"]
        return cols
    if name.startswith("SPL") or name == "SC":
        return [name, name + "+"]
    raise ValueError(f"unknown decoder {name}")


def make_decoder(name: str, kmax: int = 3, **kw) -> Callable[[MSEngine, ToricCode, np.ndarray, np.ndarray], Outcome]:
    """Decoder by spec name: 'MS', 'MSDloc', 'MSDloc1', 'MSDguess' (k = 1..kmax
    at once), 'SPL{delta}', 'SPL{delta}rand', 'SC', 'SB'. Every decoder is
    called as decoder(engine, code, s, e); e is used only to classify the
    outputs of the tie-break paths (worst / best case). The Outcome's
    info['cols'] maps every column of decoder_columns(name) to its class."""
    name, kmax = split_spec(name, kmax)
    if name == "MS":
        return decode_ms
    if name.startswith("MSD"):
        rule = name[3:]
        if rule not in ("loc", "loc1", "guess"):
            raise ValueError(f"unknown decoder {name}")
        return lambda eng, code, s, e, rule=rule: decode_msd(eng, code, s, e, kmax, rule)
    if name.startswith("SPL"):
        rand = name.endswith("rand")
        delta = int(name[3:-4]) if rand else int(name[3:])
        seed = kw.get("seed", 0)
        return lambda eng, code, s, e: decode_splitter(eng, code, s, e, delta, "random" if rand else "adjacent", seed)
    if name == "SC":
        return decode_single_clamps
    if name == "SB":
        from .sb import decode_sb
        return lambda eng, code, s, e: decode_sb(eng, code, s, e=e)
    raise ValueError(f"unknown decoder {name}")

