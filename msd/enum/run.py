"""Enumeration driver: decoders x orbit representatives -> outcome tables.

For each weight w the orbit representatives of T_d (``symmetry``) are
decoded and classified with NB1's coset test (success / logical / invalid).
Counts are reported per orbit and per pattern (orbit size = number of
weight-w errors in the orbit). The decoding radius rho is the largest w
with no failing pattern of weight <= w; rho_nd is the same over
non-degenerate errors (du Crest Def. 3).

Columns. Every decoder gives one column; the tie-broken decoders (MS-D_k,
SPL, SC) give two: ``NAME`` is the worst case over the tie-break choices
and ``NAME+`` the best case (see ``decoders``). Both are Aut(T_d)-invariant,
so one representative certifies the orbit; they bracket every deterministic
tie-break rule.

MS-first decoders (MS-D_k, SC) coincide with MS whenever MS converges, so
their fallbacks run only on the MS failures. SPL and SB change the graph
and run on every representative.

Full-orbit mode (``full_orbit=True``) decodes every member of every orbit
instead of the representative. It is the exact count for the index-based
reference rows (SB's lexicographic greedy scan, the adjacent-row splitters),
which are not equivariant, at 8 d^2 times the cost; use it at small weight.

Results are written as CSV rows (``summary_rows``) and a JSON-lines failure
log with failing representatives (canonical support, description,
syndrome, degenerate flag, outcome, decoder status, clamp/tie trace): every
non-degenerate failure, and the first ``keep_deg`` degenerate failing
representatives of every chunk of ``chunk`` representatives (the counts in
the summary are always complete; the records are examples). Use
``keep_deg=chunk`` to keep everything (fine up to weight 4 on T_9).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .decoders import Outcome, decode_ms, decoder_columns, make_decoder, split_spec
from .degeneracy import degenerate_batch
from .ms import MSEngine
from .symmetry import orbit_of, orbit_representatives
from .toric import INVALID, LOGICAL, OUTCOME_NAMES, SUCCESS, ToricCode

MS_FIRST = ("MS", "MSD", "SC")   # name prefixes of decoders that start with plain MS

_G: Dict = {}   # per-worker globals


def columns_for(decoders: Sequence[str], kmax: int = 3) -> List[str]:
    cols = []
    for name in decoders:
        cols += decoder_columns(name, kmax)
    return cols


def run_columns_for(decoders: Sequence[str], kmax: int = 3) -> List[str]:
    """Columns with a run counter: the branching rule only. A decode with
    R_loc uses at most k + 1 runs, and its tree walk counts every tie-break
    path, which is not the price of one decode (see ``decode_msd``)."""
    cols = []
    for name in decoders:
        if split_spec(name)[0] == "MSDguess":
            cols += decoder_columns(name, kmax)[::2]   # worst and best case share the runs
    return cols


def _init_worker(d: int, max_iter: int, decoders: Sequence[str], seed: int, full_orbit: bool, kmax: int,
                 keep_deg: int = 50, sample: int = 0, always_k: int = 0):
    """``keep_deg``, ``sample`` and ``always_k`` choose which degenerate
    failures get a record (see ``_keep_record``)."""
    _G["keep_deg"] = keep_deg
    _G["sample"] = sample
    _G["always_k"] = always_k
    code = ToricCode(d)
    _G["code"] = code
    _G["engine"] = MSEngine(code, max_iter)
    _G["decoders"] = {name: make_decoder(name, kmax=kmax, seed=seed) for name in decoders}
    _G["names"] = list(decoders)
    _G["kmax"] = kmax
    _G["columns"] = columns_for(decoders, kmax)
    _G["run_columns"] = run_columns_for(decoders, kmax)
    _G["full_orbit"] = full_orbit


def _is_ms_first(name: str) -> bool:
    return name.startswith(MS_FIRST)


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set, frozenset)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


def _decode_one(code, engine, names, decs, rep, kmax):
    """Classes per column for one pattern, plus the Outcome per decoder."""
    e = code.vector(rep)
    s = code.syndrome(e)
    ms_out = decode_ms(engine, code, s, e)
    ms_cls = int(ms_out.info["cls"])
    classes = []
    outs = {}
    for name in names:
        cols = decoder_columns(name, kmax)
        if name == "MS" or (_is_ms_first(name) and ms_out.valid):
            out = ms_out
            cl = [ms_cls] * len(cols)
        else:
            out = decs[name](engine, code, s, e)
            cl = [int(out.info["cols"][c]) for c in cols]
        classes += cl
        outs[name] = (out, cl, s)
    return classes, outs


def _runs_of(names, outs, kmax) -> List[int]:
    """Min-sum runs per run column for one decoded pattern (1 when plain
    min-sum converged, since the branching rule then never starts)."""
    runs = []
    for name in names:
        base, k = split_spec(name, kmax)
        if base == "MSDguess":
            by_k = outs[name][0].info.get("runs_by_k")   # absent on the plain-MS outcome
            runs += [by_k[j] if by_k else 1 for j in range(1, k + 1)]
    return runs


def _sampled(rep: Sequence[int], every: int) -> bool:
    """A fixed pseudo-random 1-in-``every`` choice that depends on the pattern only."""
    h = 0
    for q in rep:
        h = (h * 1000003 + int(q) + 1) % 2305843009213693951
    return h % every == 0


def _keep_record(r: int, rep: Sequence[int], degenerate: bool, name: str, failed: Dict[str, bool]) -> bool:
    """Whether a failing representative gets a record in the failure log. The
    counts in the summary are complete either way. Kept: every non-degenerate
    failure; the first ``keep_deg`` rows of a chunk; a 1-in-``sample`` choice
    of the rest; and every failure of the branching rule with ``always_k`` or
    more clamps (0 switches the last two off)."""
    if not degenerate or r < _G["keep_deg"]:
        return True
    if _G["sample"] and _sampled(rep, _G["sample"]):
        return True
    base, k = split_spec(name, _G["kmax"])
    return bool(_G["always_k"]) and base == "MSDguess" and any(
        failed[f"MSD{j}guess"] for j in range(_G["always_k"], k + 1))


def _work(args):
    """Decode a chunk of representatives with every decoder.

    Returns (idx, fail_counts int64[len, C], logical_counts int64[len, C],
    runs int64[len, K], fails). In representative mode the counts are
    orbit_size * (cls != SUCCESS); in full-orbit mode they are exact counts
    over the orbit. ``runs`` is the number of min-sum runs per run column for
    the representative; it is the same on the whole orbit.
    """
    idx, reps, sizes, deg = args
    code: ToricCode = _G["code"]
    engine: MSEngine = _G["engine"]
    names: List[str] = _G["names"]
    cols: List[str] = _G["columns"]
    decs = _G["decoders"]
    C = len(cols)
    fail_counts = np.zeros((len(idx), C), dtype=np.int64)
    logical_counts = np.zeros((len(idx), C), dtype=np.int64)
    runs = np.zeros((len(idx), len(_G["run_columns"])), dtype=np.int64)
    fails = []
    for r, rep in enumerate(reps):
        rep_t = tuple(int(q) for q in rep)
        members = sorted(orbit_of(rep_t, code.d)) if _G["full_orbit"] else [rep_t]
        if _G["full_orbit"]:
            assert len(members) == int(sizes[r])
        weight = int(sizes[r]) if not _G["full_orbit"] else 1
        rep_outs = None
        for mem in members:
            classes, outs = _decode_one(code, engine, names, decs, mem, _G["kmax"])
            if mem == rep_t:
                rep_outs = (classes, outs)
            for j, cls in enumerate(classes):
                if cls != SUCCESS:
                    fail_counts[r, j] += weight
                if cls == LOGICAL:
                    logical_counts[r, j] += weight
        classes, outs = rep_outs
        runs[r] = _runs_of(names, outs, _G["kmax"])
        for name in names:
            out, cl, s = outs[name]
            dcols = decoder_columns(name, _G["kmax"])
            js = [cols.index(c) for c in dcols]
            failed = {c: fail_counts[r, j] > 0 for c, j in zip(dcols, js)}
            if not any(failed.values()) or not _keep_record(r, rep_t, bool(deg[r]), name, failed):
                continue
            rec = {
                "support": list(rep_t),
                "desc": code.describe(rep_t),
                "syndrome": [tuple(int(t) for t in code.vertex_coords(int(v))) for v in np.flatnonzero(s)],
                "outcome": {c: OUTCOME_NAMES[x] for c, x in zip(dcols, cl)},
                "status": out.status,
                "e_hat": [int(q) for q in np.flatnonzero(out.e_hat)] if out.e_hat is not None else None,
                "info": _jsonable({k: v for k, v in out.info.items() if k != "runs_by_k"}),
                "fail_in_orbit": {c: int(fail_counts[r, j]) for c, j in zip(dcols, js)},
            }
            fails.append((int(idx[r]), name, rec))
    return idx, fail_counts, logical_counts, runs, fails


def evaluate(d: int, w: int, decoders: Sequence[str], max_iter: int = 100, workers: Optional[int] = None,
             seed: int = 0, reps: Optional[np.ndarray] = None, sizes: Optional[np.ndarray] = None,
             chunk: int = 2000, full_orbit: bool = False, nondeg_only: bool = False, kmax: int = 3,
             keep_deg: int = 50, log=print):
    """Run every decoder on every weight-w orbit representative of T_d.

    Returns dict with reps, sizes, degenerate (uint8[N]), fail_counts and
    logical_counts (int64[N, C]), runs (int64[N, K], min-sum runs per
    representative for the K columns run_columns), failures (list of (rep
    index, decoder name, record)), names, columns, seconds.

    Everything is held in memory and lost if the process stops. For the long
    runs (T_11 and T_13 at weight 5) use ``longrun``, which gives the same
    rows and can be stopped and resumed.
    """
    t0 = time.time()
    if reps is None:
        reps, sizes = orbit_representatives(d, w)
    deg = degenerate_batch(reps, d)
    if nondeg_only:
        keep = deg == 0
        reps, sizes, deg = reps[keep], sizes[keep], deg[keep]
    N = reps.shape[0]
    names = list(decoders)
    cols = columns_for(names, kmax)
    workers = workers or max(1, os.cpu_count() or 1)
    fail_counts = np.zeros((N, len(cols)), dtype=np.int64)
    logical_counts = np.zeros((N, len(cols)), dtype=np.int64)
    run_cols = run_columns_for(names, kmax)
    runs = np.zeros((N, len(run_cols)), dtype=np.int64)
    failures: List[Tuple[int, str, dict]] = []
    if full_orbit:
        chunk = max(1, chunk // (8 * d * d))
    chunks = [(np.arange(a, min(a + chunk, N)), reps[a:min(a + chunk, N)], sizes[a:min(a + chunk, N)],
               deg[a:min(a + chunk, N)]) for a in range(0, N, chunk)]
    if workers == 1 or len(chunks) < 2:
        _init_worker(d, max_iter, names, seed, full_orbit, kmax, keep_deg)
        results = map(_work, chunks)
        for idx, fc, lc, rc, fails in results:
            fail_counts[idx] = fc
            logical_counts[idx] = lc
            runs[idx] = rc
            failures.extend(fails)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(d, max_iter, names, seed, full_orbit, kmax, keep_deg)) as pool:
            done = 0
            next_log = 50000
            for idx, fc, lc, rc, fails in pool.imap_unordered(_work, chunks):
                fail_counts[idx] = fc
                logical_counts[idx] = lc
                runs[idx] = rc
                failures.extend(fails)
                done += len(idx)
                if log and done >= next_log:
                    log(f"  T{d} w{w}: {done}/{N} reps, {time.time() - t0:.0f}s")
                    next_log += 50000
    order = {name: i for i, name in enumerate(names)}
    failures.sort(key=lambda t: (order[t[1]], t[0]))
    return {"d": d, "w": w, "reps": reps, "sizes": sizes, "degenerate": deg, "fail_counts": fail_counts,
            "logical_counts": logical_counts, "failures": failures, "names": names, "columns": cols,
            "runs": runs, "run_columns": run_cols,
            "seconds": time.time() - t0, "max_iter": max_iter, "full_orbit": full_orbit,
            "mode": "full_orbit" if full_orbit else ("nondeg" if nondeg_only else "representatives")}


# Counts that add up over chunks, one entry per column. ``summary_rows`` uses
# them on the whole weight at once, ``longrun`` adds them up unit by unit.
COUNT_FIELDS = ("fail_orbits", "fail_patterns", "fail_orbits_nondeg", "fail_patterns_nondeg",
                "logical_orbits", "logical_patterns", "invalid_orbits", "invalid_patterns")
SIZE_FIELDS = ("orbits", "patterns", "orbits_nondeg", "patterns_nondeg")


def count_chunk(sizes, deg, fail_counts, logical_counts) -> Dict:
    """SIZE_FIELDS as ints and COUNT_FIELDS as lists (one int per column)."""
    nd = ~np.asarray(deg).astype(bool)
    sizes = np.asarray(sizes)
    fc, lc = fail_counts, logical_counts
    out = {"orbits": int(len(sizes)), "patterns": int(sizes.sum()),
           "orbits_nondeg": int(nd.sum()), "patterns_nondeg": int(sizes[nd].sum())}
    per_col = {
        "fail_orbits": (fc > 0).sum(axis=0), "fail_patterns": fc.sum(axis=0),
        "fail_orbits_nondeg": (fc[nd] > 0).sum(axis=0), "fail_patterns_nondeg": fc[nd].sum(axis=0),
        "logical_orbits": (lc > 0).sum(axis=0), "logical_patterns": lc.sum(axis=0),
        "invalid_orbits": ((fc - lc) > 0).sum(axis=0), "invalid_patterns": (fc - lc).sum(axis=0),
    }
    out.update({k: [int(x) for x in v] for k, v in per_col.items()})
    return out


def rows_from_counts(d: int, w: int, columns: Sequence[str], counts: Dict, max_iter: int, mode: str,
                     seconds: float) -> List[dict]:
    rows = []
    for j, col in enumerate(columns):
        row = {"d": d, "w": w, "decoder": col, "max_iter": max_iter, "mode": mode}
        row.update({k: counts[k] for k in SIZE_FIELDS})
        row.update({k: counts[k][j] for k in COUNT_FIELDS})
        row["seconds"] = round(seconds, 1)
        rows.append(row)
    return rows


def summary_rows(res) -> List[dict]:
    """One CSV row per column for this (d, w)."""
    counts = count_chunk(res["sizes"], res["degenerate"], res["fail_counts"], res["logical_counts"])
    return rows_from_counts(res["d"], res["w"], res["columns"], counts, res["max_iter"], res["mode"], res["seconds"])


def count_runs_chunk(sizes, runs) -> Dict:
    """Run counter of a chunk, one entry per run column: the largest number of
    min-sum runs of any pattern, the total over all patterns (orbit size x
    runs), and both the patterns and the total restricted to the errors on
    which plain min-sum does not converge ("branched": runs > 1)."""
    sizes = np.asarray(sizes)
    out = {"runs_max": [], "runs_total": [], "branched_patterns": [], "branched_runs_total": []}
    for j in range(runs.shape[1]):
        r = runs[:, j]
        b = r > 1
        out["runs_max"].append(int(r.max()) if len(r) else 0)
        out["runs_total"].append(int((sizes * r).sum()))
        out["branched_patterns"].append(int(sizes[b].sum()))
        out["branched_runs_total"].append(int((sizes[b] * r[b]).sum()))
    return out


def run_rows_from_counts(d: int, w: int, run_columns: Sequence[str], counts: Dict, max_iter: int, mode: str,
                         patterns: int) -> List[dict]:
    rows = []
    for j, col in enumerate(run_columns):
        b = counts["branched_patterns"][j]
        rows.append({
            "d": d, "w": w, "decoder": col, "max_iter": max_iter, "mode": mode, "patterns": patterns,
            "runs_max": counts["runs_max"][j], "runs_total": counts["runs_total"][j],
            "runs_mean": round(counts["runs_total"][j] / patterns, 4),
            "branched_patterns": b, "branched_runs_total": counts["branched_runs_total"][j],
            "runs_mean_branched": round(counts["branched_runs_total"][j] / b, 4) if b else "",
        })
    return rows


def run_rows(res) -> List[dict]:
    """One row per run column for this (d, w): what a decode costs in min-sum
    runs, worst case and mean over all errors of weight w (stretch S6)."""
    return run_rows_from_counts(res["d"], res["w"], res["run_columns"], count_runs_chunk(res["sizes"], res["runs"]),
                                res["max_iter"], res["mode"], int(np.asarray(res["sizes"]).sum()))


def write_rows(path: str, rows: Iterable[dict]):
    import csv
    rows = list(rows)
    if not rows:
        return
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if not exists:
            wr.writeheader()
        wr.writerows(rows)


def write_failures(path: str, res, decoder_names: Optional[Sequence[str]] = None, limit: Optional[int] = None):
    """Append failure records as JSON lines (one per (decoder, representative))."""
    sizes = res["sizes"]
    deg = res["degenerate"]
    keep = set(decoder_names) if decoder_names else set(res["names"])
    count: Dict[str, int] = {}
    with open(path, "a") as f:
        for i, name, rec in res["failures"]:
            if name not in keep:
                continue
            count[name] = count.get(name, 0) + 1
            if limit is not None and count[name] > limit:
                continue
            rec = dict(rec)
            rec.update({"d": res["d"], "w": res["w"], "decoder": name, "orbit_size": int(sizes[i]),
                        "degenerate": bool(deg[i]), "rep_index": int(i), "mode": res["mode"]})
            f.write(json.dumps(rec) + "\n")


def radius_from_rows(rows: Sequence[dict], d: int, decoder: str) -> Tuple[Optional[int], Optional[int], int, int]:
    """(rho, rho_nd, w_max for rho, w_max for rho_nd) from summary rows. A
    radius equal to its w_max means 'at least'. Rows in mode 'nondeg' (only
    non-degenerate errors enumerated) count for rho_nd only."""
    rs = sorted([r for r in rows if int(r["d"]) == d and r["decoder"] == decoder], key=lambda r: int(r["w"]))
    if not rs:
        return None, None, 0, 0

    def contiguous(sub):
        ws = sorted({int(r["w"]) for r in sub})
        n = 0
        while n < len(ws) and ws[n] == n + 1:
            n += 1
        return n

    full = [r for r in rs if r.get("mode", "representatives") != "nondeg"]
    w_all = contiguous(full)
    w_nd = contiguous(rs)
    rho = w_all
    for r in full:
        if int(r["w"]) <= w_all and int(r["fail_patterns"]) > 0:
            rho = min(rho, int(r["w"]) - 1)
    rho_nd = w_nd
    for r in rs:
        if int(r["w"]) <= w_nd and int(r["fail_patterns_nondeg"]) > 0:
            rho_nd = min(rho_nd, int(r["w"]) - 1)
    return (rho if w_all else None), (rho_nd if w_nd else None), w_all, w_nd
