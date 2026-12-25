"""Resumable enumeration for the long runs (R3 on T_11, R6 on T_13).

``run.evaluate`` holds a whole weight in memory and loses it if the process
stops. Here a weight is cut into units (``symmetry.orbit_prefixes``: the
representatives that share all but their last two edges) and each unit into
slices of at most SLICE representatives. A worker generates the
representatives of a unit, decodes one slice with ``run._work`` and returns
the counts; the parent appends them to a journal, one JSON line per slice.
Starting the same run again reads the journal and decodes only the slices that
are not in it. A stop costs the slices in flight, a minute per worker
at most. The units are taken in a fixed shuffled order: the enumeration starts
with tightly clustered errors, which cost ten times the average, and in its
own order the first hours would say nothing about the time left.

The rows are those of ``run.evaluate`` (tests/test_enum.py compares the two),
and a weight counts as finished only when every slice of every unit is in the
journal and the orbit sizes sum to C(n, w).

Journal T{d}_w{w}.jsonl:
    line 1   {"header": {d, w, decoders, max_iter, ..., "code": hash}}
    session  {"session": start time, "workers": W, "code": hash}
    slice    {"u": unit, "j": slice, "of": slices in the unit, "n":
              representatives, "t": seconds since the session started,
              "counts": {...}, "runs": {...}, "fails": [...]}
A line cut short by a crash is dropped on the next start. A journal written
with other parameters, or with other enumerator code, is refused.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import signal
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from math import comb
from multiprocessing import get_context
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import run as _run
from .degeneracy import degenerate_batch
from .decoders import split_spec
from .symmetry import orbit_prefixes, representatives_with_prefix

SLICE = 500   # representatives per journal line: about 5 s of work on T_11 and T_13, up to a minute for clustered errors

CODE_FILES = ("toric.py", "ms.py", "symmetry.py", "degeneracy.py", "decoders.py", "sb.py", "run.py", "longrun.py")


class JournalMismatch(RuntimeError):
    """The journal on disk belongs to a different run."""


def code_hash() -> str:
    h = hashlib.sha256()
    here = os.path.dirname(os.path.abspath(__file__))
    for name in CODE_FILES:
        with open(os.path.join(here, name), "rb") as f:
            h.update(name.encode() + b"\0" + f.read() + b"\0")
    return h.hexdigest()[:16]


def record_policy(w: int, kmax_guess: int) -> Dict[str, int]:
    """Which degenerate failures get a record (non-degenerate ones always do;
    the counts are complete either way). Weight <= 3: all. Weight 4: every
    failure of R_guess, 1 in 20 of the others. Weight 5 and up: every failure
    of R_guess with its largest k, 1 in 2000 of the others."""
    if w <= 3:
        return {"sample": 1, "always_k": 1}
    if w == 4:
        return {"sample": 20, "always_k": 1}
    return {"sample": 2000, "always_k": kmax_guess}


# ---------------------------------------------------------------------------
# workers
# ---------------------------------------------------------------------------


def _die_with_parent(parent: int):
    # a worker whose parent was killed would wait for work forever
    while os.getppid() == parent:
        time.sleep(2)
    os._exit(1)


def _init(parent: int, params: Dict):
    signal.signal(signal.SIGINT, signal.SIG_IGN)      # Ctrl-C is handled by the parent
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    threading.Thread(target=_die_with_parent, args=(parent,), daemon=True).start()
    _setup(params)


def _setup(p: Dict):
    _run._init_worker(p["d"], p["max_iter"], p["decoders"], 0, False, p["kmax"], keep_deg=0,
                      sample=p["sample"], always_k=p["always_k"])


_last_unit: Dict = {}   # per worker: the unit it generated last


def _slice(d: int, w: int, u: int, prefix: Sequence[int], j: int) -> Dict:
    if _last_unit.get("key") != (d, w, u):
        reps, sizes = representatives_with_prefix(d, w, prefix)
        _last_unit.update(key=(d, w, u), reps=reps, sizes=sizes, deg=degenerate_batch(reps, d))
    a, b = j * SLICE, (j + 1) * SLICE
    total = len(_last_unit["reps"])
    reps, sizes, deg = _last_unit["reps"][a:b], _last_unit["sizes"][a:b], _last_unit["deg"][a:b]
    out = {"u": u, "j": j, "of": max(1, -(-total // SLICE)), "n": len(reps)}
    if len(reps) == 0:
        return out
    _, fc, lc, runs, fails = _run._work((np.arange(len(reps)), reps, sizes, deg))
    for i, _, rec in fails:
        rec.update({"orbit_size": int(sizes[i]), "degenerate": bool(deg[i])})
    out.update({"counts": _run.count_chunk(sizes, deg, fc, lc), "runs": _run.count_runs_chunk(sizes, runs),
                "fails": fails})
    return out


# ---------------------------------------------------------------------------
# journal
# ---------------------------------------------------------------------------


def _add_counts(total: Dict, part: Dict):
    for k, v in part.items():
        if k == "runs_max":
            total[k] = [max(a, b) for a, b in zip(total[k], v)] if k in total else list(v)
        elif isinstance(v, list):
            total[k] = [a + b for a, b in zip(total[k], v)] if k in total else list(v)
        else:
            total[k] = total.get(k, 0) + v


class Journal:
    """The finished slices of one (d, w). ``read`` restores the state from
    disk; ``open`` drops a line cut short and makes the file ready for more.
    One process at a time: scripts/long_runs.py holds a lock on the folder."""

    def __init__(self, path: str, header: Dict):
        self.path = path
        self.header = header
        self.f = None

    def _reset(self):
        self.done: Dict[tuple, tuple] = {}   # (unit, slice) -> (byte offset of its line, representatives)
        self.of: Dict[int, int] = {}         # unit -> number of slices, known once one of them is done
        self.counts: Dict = {}
        self.runs: Dict = {}
        self.sessions: List[float] = []    # seconds worked in each session
        self.good_bytes = 0                # length of the readable part of the file
        self.has_header = False

    def read(self, accept_new_code: bool = False) -> "Journal":
        self._reset()
        if not os.path.exists(self.path):
            return self
        size = os.path.getsize(self.path)
        with open(self.path, "rb") as f:
            while True:
                pos = f.tell()
                line = f.readline()
                if not line:
                    break
                try:
                    rec = json.loads(line)
                    if not line.endswith(b"\n"):
                        raise ValueError("incomplete line")
                except ValueError:
                    if f.tell() >= size:   # cut short by a crash: drop it
                        break
                    raise JournalMismatch(f"{self.path}: unreadable line at byte {pos}, not at the end of the file")
                self._take(rec, pos, accept_new_code)
                self.good_bytes = f.tell()
        return self

    def _take(self, rec: Dict, pos: int, accept_new_code: bool):
        if "header" in rec:
            old, new = dict(rec["header"]), dict(self.header)
            if accept_new_code:
                old.pop("code"), new.pop("code")
            if old != new:
                diff = [f"{k}: {old.get(k)} in the journal, {new.get(k)} now"
                        for k in sorted(set(old) | set(new)) if old.get(k) != new.get(k)]
                raise JournalMismatch(f"{self.path} belongs to a different run ({'; '.join(diff)})")
            self.has_header = True
        elif "session" in rec:
            self.sessions.append(0.0)
        else:
            key = (rec["u"], rec["j"])
            if key in self.done or self.of.setdefault(rec["u"], rec["of"]) != rec["of"]:
                raise JournalMismatch(f"{self.path}: slice {key} is there twice or does not fit its unit")
            self.done[key] = (pos, rec["n"])
            if self.sessions:
                self.sessions[-1] = max(self.sessions[-1], rec["t"])
            if rec["n"]:
                _add_counts(self.counts, rec["counts"])
                _add_counts(self.runs, rec["runs"])

    def open(self, workers: int, accept_new_code: bool = False) -> "Journal":
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.f = open(self.path, "ab")
        self.read(accept_new_code)
        self.f.truncate(self.good_bytes)
        if not self.has_header:
            self._write({"header": self.header})
        self._write({"session": time.strftime("%Y-%m-%d %H:%M:%S"), "workers": workers, "code": self.header["code"]})
        self.sessions.append(0.0)
        self._sync = time.time()
        return self

    def _write(self, rec: Dict) -> int:
        self.f.seek(0, os.SEEK_END)
        pos = self.f.tell()
        self.f.write(json.dumps(rec, separators=(",", ":")).encode() + b"\n")
        self.f.flush()
        return pos

    def add(self, rec: Dict):
        pos = self._write(rec)
        self._take(rec, pos, True)
        if time.time() - self._sync > 5:   # survive a power cut, not only a killed process
            os.fsync(self.f.fileno())
            self._sync = time.time()

    def close(self):
        if self.f:
            os.fsync(self.f.fileno())
            self.f.close()
            self.f = None

    @property
    def seconds(self) -> float:
        return sum(self.sessions)

    def records(self):
        """(representatives in the slice, failure records), in enumeration order."""
        with open(self.path, "rb") as f:
            for key in sorted(self.done):
                pos, n = self.done[key]
                if n:
                    f.seek(pos)
                    yield n, json.loads(f.readline())["fails"]


# ---------------------------------------------------------------------------
# one weight
# ---------------------------------------------------------------------------


class LongRun:
    """One weight on one T_d: the decoders, its units and its journal."""

    def __init__(self, d: int, w: int, decoders: Sequence[str], out: str, max_iter: int = 100, kmax: int = 3):
        self.d, self.w = d, w
        self.decoders = list(decoders)
        self.columns = _run.columns_for(self.decoders, kmax)
        self.run_columns = _run.run_columns_for(self.decoders, kmax)
        self.max_iter = max_iter
        self.units = orbit_prefixes(d, w)
        kg = max([split_spec(n, kmax)[1] for n in self.decoders if n.startswith("MSDguess")], default=0)
        self.params = {"d": d, "w": w, "decoders": self.decoders, "kmax": kmax, "max_iter": max_iter,
                       **record_policy(w, kg)}
        self.journal = Journal(os.path.join(out, "journal", f"T{d}_w{w}.jsonl"),
                               {**self.params, "units": len(self.units), "slice": SLICE, "code": code_hash()})

    @property
    def total_patterns(self) -> int:
        return comb(2 * self.d * self.d, self.w)

    @property
    def finished(self) -> bool:
        return len(self.journal.of) == len(self.units) and len(self.journal.done) == sum(self.journal.of.values())

    def todo(self) -> List[tuple]:
        """The slices to decode. A unit never touched counts as its slice 0,
        whose result says how many more there are."""
        j = self.journal
        units = list(range(len(self.units)))
        random.Random(0).shuffle(units)
        return [(u, k) for u in units for k in range(j.of.get(u, 1)) if (u, k) not in j.done]

    def check(self):
        got = self.journal.counts.get("patterns", 0)
        if not self.finished or got != self.total_patterns:
            raise AssertionError(f"T{self.d} w{self.w}: {len(self.journal.of)} of {len(self.units)} units, "
                                 f"orbit sizes sum to {got}, expected {self.total_patterns}")

    def run(self, workers: int, log=print, accept_new_code: bool = False, log_every: float = 300.0):
        """Decode every slice that is not in the journal yet."""
        j = self.journal.read(accept_new_code)
        name = f"T{self.d} w{self.w}"
        if self.finished:
            self.check()
            log(f"{name}: already finished ({j.counts['orbits']} orbits, {j.seconds:.0f}s)")
            return
        j.open(workers, accept_new_code)
        try:
            before = j.counts.get("patterns", 0)
            log(f"{name}: " + (f"resuming at {before / self.total_patterns:.1%}, " if j.done else "starting, ")
                + f"{workers} workers")
            t0 = time.time()
            state = {"next_log": t0 + min(60.0, log_every)}

            def take(rec):
                rec["t"] = round(time.time() - t0, 1)
                j.add(rec)
                now = time.time()
                if now >= state["next_log"]:
                    state["next_log"] = now + log_every
                    have = j.counts.get("patterns", 0)
                    eta = (now - t0) * (self.total_patterns - have) / max(1, have - before)
                    log(f"  {name}: {have / self.total_patterns:6.1%}  {j.counts.get('orbits', 0)} orbits, "
                        f"{(now - t0) / 3600:.2f} h in this session, about {eta / 3600:.1f} h left")

            _setup(self.params)   # compiles the kernels once, before the workers are forked
            _slice(self.d, 1, 0, (0,), 0)
            self._loop(workers, take, log)
            self.check()
            log(f"{name}: finished, {j.counts['orbits']} orbits, {j.seconds:.0f}s")
        finally:
            j.close()

    def _loop(self, workers: int, take, log):
        for attempt in range(5):
            queue = deque(self.todo())
            if not queue:
                return

            def finish(rec):
                if rec["u"] not in self.journal.of:   # the first slice of a unit tells how many follow
                    queue.extendleft((rec["u"], k) for k in range(rec["of"] - 1, 0, -1))
                take(rec)

            if workers == 1:
                while queue:
                    u, k = queue.popleft()
                    finish(_slice(self.d, self.w, u, self.units[u], k))
                return
            pool = ProcessPoolExecutor(workers, mp_context=get_context("fork"), initializer=_init,
                                       initargs=(os.getpid(), self.params))
            try:
                pending = set()
                while queue or pending:
                    while queue and len(pending) < 2 * workers:
                        u, k = queue.popleft()
                        pending.add(pool.submit(_slice, self.d, self.w, u, self.units[u], k))
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for fut in done:
                        finish(fut.result())
                pool.shutdown()
                return
            except BrokenProcessPool:
                log(f"  a worker process died (out of memory?); restarting the workers ({attempt + 1} of 5)")
                pool.shutdown(cancel_futures=True)
            except BaseException:
                for p in list((pool._processes or {}).values()):
                    p.terminate()
                pool.shutdown(cancel_futures=True)
                raise
        raise RuntimeError("the workers keep dying; start the same command again with fewer workers")

    # -- results ---------------------------------------------------------------
    def summary_rows(self) -> List[dict]:
        self.check()
        return _run.rows_from_counts(self.d, self.w, self.columns, self.journal.counts, self.max_iter,
                                     "representatives", self.journal.seconds)

    def run_rows(self) -> List[dict]:
        self.check()
        return _run.run_rows_from_counts(self.d, self.w, self.run_columns, self.journal.runs, self.max_iter,
                                         "representatives", self.total_patterns)

    def failure_records(self):
        """Records as ``run.write_failures`` writes them, sorted by decoder, then representative."""
        order = {n: i for i, n in enumerate(self.decoders)}
        recs = []
        start = 0
        for n, fails in self.journal.records():
            for i, name, rec in fails:
                recs.append((order[name], start + i, name, rec))
            start += n
        recs.sort(key=lambda t: t[:2])
        for _, i, name, rec in recs:
            yield {**rec, "d": self.d, "w": self.w, "decoder": split_spec(name)[0], "rep_index": i,
                   "mode": "representatives"}


def _write_csv(path: str, rows: Sequence[dict]):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    os.replace(tmp, path)


def write_results(out: str, finished: Sequence[LongRun]):
    """summary.csv, runs.csv and failures_T{d}.jsonl from the finished weights.
    Everything is rebuilt from the journals, so writing twice changes nothing."""
    finished = sorted(finished, key=lambda r: (r.d, r.w))
    if not finished:
        return
    _write_csv(os.path.join(out, "summary.csv"), [row for r in finished for row in r.summary_rows()])
    rows = [row for r in finished for row in r.run_rows()]
    if rows:
        _write_csv(os.path.join(out, "runs.csv"), rows)
    for d in sorted({r.d for r in finished}):
        path = os.path.join(out, f"failures_T{d}.jsonl")
        with open(path + ".tmp", "w") as f:
            for r in finished:
                if r.d == d:
                    for rec in r.failure_records():
                        f.write(json.dumps(rec) + "\n")
        os.replace(path + ".tmp", path)
