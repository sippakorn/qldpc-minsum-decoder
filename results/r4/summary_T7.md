# R4 on T7: plain min-sum failures of weight <= 4, classified by the symmetry of the syndrome

Made by `python scripts/r4_symmetry.py --d 7 --wmax 4` from `results/gate1/failures_T7.jsonl.gz`, which holds failures of weight 2 to 4 in that range. One row per failing orbit in `classes_T7.csv`. Definitions: the head of the script.

| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e | of these, G_s trivial | log |
|---|---|---|---|---|---|---|
| 2 | 2 (294) | 2 (294) | 0 (0) | 0 (0) | 0 (0) | complete |
| 3 | 74 (26166) | 0 (0) | 0 (0) | 74 (26166) | 59 (23128) | complete |
| 4 | 2964 (1118768) | 80 (27342) | 0 (0) | 2884 (1091426) | 2648 (1038016) | complete |
| all | 3040 (1145228) | 82 (27636) | 0 (0) | 2958 (1117592) | 2707 (1061144) |  |

Entries are orbits, with patterns in brackets. "Complete": the log holds every failing orbit that `results/gate1/summary.csv` counts at that weight.

## Where Corollary 1 applies

| weight | no invariant solution | local certificate (one unsatisfied vertex) | needs several vertices | degenerate | non-degenerate |
|---|---|---|---|---|---|
| 2 | 2 (294) | 2 (294) | 0 (0) | 2 (294) | 0 (0) |
| 3 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| 4 | 80 (27342) | 80 (27342) | 0 (0) | 80 (27342) | 0 (0) |

## Failures by the order of G_s

| order of G_s | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |
|---|---|---|---|---|
| 1 | 2707 (1061144) | 0 (0) | 0 (0) | 2707 (1061144) |
| 2 | 280 (76244) | 60 (23520) | 0 (0) | 220 (52724) |
| 4 | 48 (7252) | 17 (3528) | 0 (0) | 31 (3724) |
| 8 | 5 (588) | 5 (588) | 0 (0) | 0 (0) |

## Non-degenerate failures (du Crest et al., Def. 2)

| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |
|---|---|---|---|---|
| 4 | 8 (2352) | 0 (0) | 0 (0) | 8 (2352) |

## The weight-2 failures

- `h(0,0)+h(0,1)`: |G_s| = 8, no_invariant_solution, certificate local at v(0,0) v(1,0) v(0,1) v(1,1); orbit of 98 patterns
- `h(0,0)+u(0,0)`: |G_s| = 4, no_invariant_solution, certificate local at v(1,0) v(0,1); orbit of 196 patterns

## Checks

- 3040 records: the logged syndrome equals H e; the logged orbit size equals 392 / |stabiliser of e| computed here; the logged outcome agrees with the class.
- `msd.ms.min_sum` (prior 1, flooding, 100 iterations) on each of the 3040 failing representatives: its outcome is the one in the log (invalid: no convergence; logical: an answer in another coset). Lemma 1 on its log: for every g in G_s the beliefs, the check-to-qubit messages and the decisions are unchanged by g after every iteration. Violations: 0.
