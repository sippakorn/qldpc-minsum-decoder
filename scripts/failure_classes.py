#!/usr/bin/env python
"""Group the failing orbits of a decoder column by structure, for the memo.

  python scripts/failure_classes.py --d 9 --w 4 --cols MSD1guess MSD1loc SC SB

For every requested column and the given (d, w): the failing canonical
representatives from results/gate1/failures_T{d}.jsonl, grouped by

  clusters     connected components of the error edges (edges sharing a vertex)
  syn_clusters connected components of the unsatisfied vertices under
               "within lattice distance 2" (du Crest's blindness threshold is 5)
  degenerate   du Crest Def. 2
  best         best-case outcome over tie-breaks (for the tie-broken decoders)
  sep          minimum lattice distance between distinct syndrome clusters

with the number of orbits and patterns in each group and up to three
examples. Patterns with two or more separated clusters are Theorem S's
kappa(e) = m case (one clamp per obstructed cluster).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from msd.enum.toric import ToricCode  # noqa: E402


def components(items, adjacent):
    seen = set()
    comps = 0
    for it in items:
        if it in seen:
            continue
        comps += 1
        stack = [it]
        seen.add(it)
        while stack:
            x = stack.pop()
            for y in items:
                if y not in seen and adjacent(x, y):
                    seen.add(y)
                    stack.append(y)
    return comps


def tdist(d, a, b):
    dx = abs(a[0] - b[0]) % d
    dy = abs(a[1] - b[1]) % d
    return min(dx, d - dx) + min(dy, d - dy)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, required=True)
    ap.add_argument("--w", type=int, required=True)
    ap.add_argument("--cols", nargs="+", required=True)
    ap.add_argument("--out", default="results/gate1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()
    code = ToricCode(args.d)
    d = args.d
    recs = []
    with open(os.path.join(args.out, f"failures_T{d}{args.tag}.jsonl")) as f:
        for line in f:
            r = json.loads(line)
            if int(r["w"]) == args.w:
                recs.append(r)
    for col in args.cols:
        groups = defaultdict(list)
        for r in recs:
            oc = r["outcome"].get(col)
            if oc is None or oc == "success":
                continue
            sup = r["support"]
            ends = {q: tuple(int(v) for v in code.q_chk[q]) for q in sup}
            ncl = components(sup, lambda a, b: bool(set(ends[a]) & set(ends[b])))
            syn = [tuple(v) for v in r["syndrome"]]
            nsyn = components(syn, lambda a, b: tdist(d, a, b) <= 2)
            # separation between syndrome clusters: min distance between vertices in different clusters
            sep = None
            if nsyn > 1:
                # label clusters
                lab = {}
                cur = 0
                for v in syn:
                    if v in lab:
                        continue
                    stack = [v]
                    lab[v] = cur
                    while stack:
                        x = stack.pop()
                        for y in syn:
                            if y not in lab and tdist(d, x, y) <= 2:
                                lab[y] = cur
                                stack.append(y)
                    cur += 1
                sep = min(tdist(d, a, b) for a in syn for b in syn if lab[a] != lab[b])
            key = (ncl, nsyn, sep, bool(r["degenerate"]), r["outcome"].get(col + "+"), oc)
            groups[key].append(r)
        print(f"\n== T{d}, weight {args.w}, column {col}: {sum(len(v) for v in groups.values())} failing orbits, "
              f"{sum(x['orbit_size'] for v in groups.values() for x in v)} patterns")
        print("clusters | syn clusters | sep | degenerate | best | outcome | orbits | patterns | examples")
        for key in sorted(groups, key=lambda k: (-sum(x['orbit_size'] for x in groups[k]), k)):
            rs = groups[key]
            ncl, nsyn, sep, deg, best, oc = key
            ex = ", ".join(f"`{x['desc']}`" for x in rs[:args.examples])
            print(f"{ncl} | {nsyn} | {sep if sep is not None else '-'} | {'yes' if deg else 'no'} | {best or '-'} | {oc} | "
                  f"{len(rs)} | {sum(x['orbit_size'] for x in rs)} | {ex}")


if __name__ == "__main__":
    main()
