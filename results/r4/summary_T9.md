# R4 on T9: plain min-sum failures of weight <= 4, classified by the symmetry of the syndrome

Made by `python scripts/r4_symmetry.py --d 9 --wmax 4` from `results/gate1/failures_T9.jsonl.gz`, which holds failures of weight 2 to 4 in that range. One row per failing orbit in `classes_T9.csv`. Definitions: the head of the script.

| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e | of these, G_s trivial | log |
|---|---|---|---|---|---|---|
| 2 | 2 (486) | 2 (486) | 0 (0) | 0 (0) | 0 (0) | complete |
| 3 | 124 (74358) | 0 (0) | 0 (0) | 124 (74358) | 105 (68040) | complete |
| 4 | 8752 (5550120) | 118 (68526) | 0 (0) | 8634 (5481594) | 8222 (5327856) | complete |
| all | 8878 (5624964) | 120 (69012) | 0 (0) | 8758 (5555952) | 8327 (5395896) |  |

Entries are orbits, with patterns in brackets. "Complete": the log holds every failing orbit that `results/gate1/summary.csv` counts at that weight.

## Where Corollary 1 applies

| weight | no invariant solution | local certificate (one unsatisfied vertex) | needs several vertices | degenerate | non-degenerate |
|---|---|---|---|---|---|
| 2 | 2 (486) | 2 (486) | 0 (0) | 2 (486) | 0 (0) |
| 3 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |
| 4 | 118 (68526) | 118 (68526) | 0 (0) | 118 (68526) | 0 (0) |

## Failures by the order of G_s

| order of G_s | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |
|---|---|---|---|---|
| 1 | 8327 (5395896) | 0 (0) | 0 (0) | 8327 (5395896) |
| 2 | 486 (213192) | 94 (60912) | 0 (0) | 392 (152280) |
| 4 | 60 (14904) | 21 (7128) | 0 (0) | 39 (7776) |
| 8 | 5 (972) | 5 (972) | 0 (0) | 0 (0) |

## Non-degenerate failures (du Crest et al., Def. 2)

| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |
|---|---|---|---|---|
| 4 | 9 (4050) | 0 (0) | 0 (0) | 9 (4050) |

## The weight-2 failures

- `h(0,0)+h(0,1)`: |G_s| = 8, no_invariant_solution, certificate local at v(0,0) v(1,0) v(0,1) v(1,1); orbit of 162 patterns
- `h(0,0)+u(0,0)`: |G_s| = 4, no_invariant_solution, certificate local at v(1,0) v(0,1); orbit of 324 patterns

## Checks

- 8878 records: the logged syndrome equals H e; the logged orbit size equals 648 / |stabiliser of e| computed here; the logged outcome agrees with the class.
- `msd.ms.min_sum` (prior 1, flooding, 100 iterations) on each of the 8878 failing representatives: its outcome is the one in the log (invalid: no convergence; logical: an answer in another coset). Lemma 1 on its log: for every g in G_s the beliefs, the check-to-qubit messages and the decisions are unchanged by g after every iteration. Violations: 0.
