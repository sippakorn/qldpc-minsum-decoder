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

from .decoders import Outcome, decode_ms, decoder_columns, make_decoder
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


def _init_worker(d: int, max_iter: int, decoders: Sequence[str], seed: int, full_orbit: bool, kmax: int,
                 keep_deg: int = 50):
    _G["keep_deg"] = keep_deg
    code = ToricCode(d)
    _G["code"] = code
    _G["engine"] = MSEngine(code, max_iter)
    _G["decoders"] = {name: make_decoder(name, kmax=kmax, seed=seed) for name in decoders}
    _G["names"] = list(decoders)
    _G["kmax"] = kmax
    _G["columns"] = columns_for(decoders, kmax)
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


def _work(args):
    """Decode a chunk of representatives with every decoder.

    Returns (idx, fail_counts int64[len, C], logical_counts int64[len, C], fails).
    In representative mode the counts are orbit_size * (cls != SUCCESS); in
    full-orbit mode they are exact counts over the orbit.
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
        # failure records: every non-degenerate failure, and the first
        # keep_deg degenerate failing representatives of the chunk (the
        # counts are complete in the summary; the records are examples)
        if deg[r] and r >= _G["keep_deg"]:
            continue
        for name in names:
            out, cl, s = outs[name]
            dcols = decoder_columns(name, _G["kmax"])
            js = [cols.index(c) for c in dcols]
            if all(fail_counts[r, j] == 0 for j in js):
                continue
            rec = {
                "support": list(rep_t),
                "desc": code.describe(rep_t),
                "syndrome": [tuple(int(t) for t in code.vertex_coords(int(v))) for v in np.flatnonzero(s)],
                "outcome": {c: OUTCOME_NAMES[x] for c, x in zip(dcols, cl)},
                "status": out.status,
                "e_hat": [int(q) for q in np.flatnonzero(out.e_hat)] if out.e_hat is not None else None,
                "info": _jsonable(out.info),
                "fail_in_orbit": {c: int(fail_counts[r, j]) for c, j in zip(dcols, js)},
            }
            fails.append((int(idx[r]), name, rec))
    return idx, fail_counts, logical_counts, fails


def evaluate(d: int, w: int, decoders: Sequence[str], max_iter: int = 100, workers: Optional[int] = None,
             seed: int = 0, reps: Optional[np.ndarray] = None, sizes: Optional[np.ndarray] = None,
             chunk: int = 2000, full_orbit: bool = False, nondeg_only: bool = False, kmax: int = 3,
             keep_deg: int = 50, log=print):
    """Run every decoder on every weight-w orbit representative of T_d.

    Returns dict with reps, sizes, degenerate (uint8[N]), fail_counts and
    logical_counts (int64[N, C]), failures (list of (rep index, decoder name,
    record)), names, columns, seconds.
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
    failures: List[Tuple[int, str, dict]] = []
    if full_orbit:
        chunk = max(1, chunk // (8 * d * d))
    chunks = [(np.arange(a, min(a + chunk, N)), reps[a:min(a + chunk, N)], sizes[a:min(a + chunk, N)],
               deg[a:min(a + chunk, N)]) for a in range(0, N, chunk)]
    if workers == 1 or len(chunks) < 2:
        _init_worker(d, max_iter, names, seed, full_orbit, kmax, keep_deg)
        results = map(_work, chunks)
        for idx, fc, lc, fails in results:
            fail_counts[idx] = fc
            logical_counts[idx] = lc
            failures.extend(fails)
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_init_worker, initargs=(d, max_iter, names, seed, full_orbit, kmax, keep_deg)) as pool:
            done = 0
            next_log = 50000
            for idx, fc, lc, fails in pool.imap_unordered(_work, chunks):
                fail_counts[idx] = fc
                logical_counts[idx] = lc
                failures.extend(fails)
                done += len(idx)
                if log and done >= next_log:
                    log(f"  T{d} w{w}: {done}/{N} reps, {time.time() - t0:.0f}s")
                    next_log += 50000
    order = {name: i for i, name in enumerate(names)}
    failures.sort(key=lambda t: (order[t[1]], t[0]))
    return {"d": d, "w": w, "reps": reps, "sizes": sizes, "degenerate": deg, "fail_counts": fail_counts,
            "logical_counts": logical_counts, "failures": failures, "names": names, "columns": cols,
            "seconds": time.time() - t0, "max_iter": max_iter, "full_orbit": full_orbit,
            "mode": "full_orbit" if full_orbit else ("nondeg" if nondeg_only else "representatives")}


def summary_rows(res) -> List[dict]:
    """One CSV row per column for this (d, w)."""
    sizes = res["sizes"]
    deg = res["degenerate"].astype(bool)
    rows = []
    for j, col in enumerate(res["columns"]):
        fc = res["fail_counts"][:, j]
        lc = res["logical_counts"][:, j]
        fail = fc > 0
        rows.append({
            "d": res["d"], "w": res["w"], "decoder": col, "max_iter": res["max_iter"],
            "mode": res["mode"],
            "orbits": int(len(sizes)), "patterns": int(sizes.sum()),
            "orbits_nondeg": int((~deg).sum()), "patterns_nondeg": int(sizes[~deg].sum()),
            "fail_orbits": int(fail.sum()), "fail_patterns": int(fc.sum()),
            "fail_orbits_nondeg": int((fail & ~deg).sum()), "fail_patterns_nondeg": int(fc[~deg].sum()),
            "logical_orbits": int((lc > 0).sum()), "logical_patterns": int(lc.sum()),
            "invalid_orbits": int(((fc - lc) > 0).sum()), "invalid_patterns": int((fc - lc).sum()),
            "seconds": round(res["seconds"], 1),
        })
    return rows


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
