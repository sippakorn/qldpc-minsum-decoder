# R4 on T11: plain min-sum failures of weight <= 4, classified by the symmetry of the syndrome

Made by `python scripts/r4_symmetry.py --d 11 --wmax 4` from `results/gate1/failures_T11.jsonl`, which holds failures of weight 2 to 3 in that range. One row per failing orbit in `classes_T11.csv`. Definitions: the head of the script.

| weight | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e | of these, G_s trivial | log |
|---|---|---|---|---|---|---|
| 2 | 2 (726) | 2 (726) | 0 (0) | 0 (0) | 0 (0) | complete |
| 3 | 186 (169158) | 0 (0) | 0 (0) | 186 (169158) | 163 (157784) | complete |
| all | 188 (169884) | 2 (726) | 0 (0) | 186 (169158) | 163 (157784) |  |

Entries are orbits, with patterns in brackets. "Complete": the log holds every failing orbit that `results/gate1/summary.csv` counts at that weight.

## Where Corollary 1 applies

| weight | no invariant solution | local certificate (one unsatisfied vertex) | needs several vertices | degenerate | non-degenerate |
|---|---|---|---|---|---|
| 2 | 2 (726) | 2 (726) | 0 (0) | 2 (726) | 0 (0) |
| 3 | 0 (0) | 0 (0) | 0 (0) | 0 (0) | 0 (0) |

## Failures by the order of G_s

| order of G_s | failing orbits (patterns) | no invariant solution | invariant, wrong coset only | invariant in the coset of e |
|---|---|---|---|---|
| 1 | 163 (157784) | 0 (0) | 0 (0) | 163 (157784) |
| 2 | 19 (10164) | 0 (0) | 0 (0) | 19 (10164) |
| 4 | 5 (1694) | 1 (484) | 0 (0) | 4 (1210) |
| 8 | 1 (242) | 1 (242) | 0 (0) | 0 (0) |

## Non-degenerate failures (du Crest et al., Def. 2)

None at these weights.

## The weight-2 failures

- `h(0,0)+h(0,1)`: |G_s| = 8, no_invariant_solution, certificate local at v(0,0) v(1,0) v(0,1) v(1,1); orbit of 242 patterns
- `h(0,0)+u(0,0)`: |G_s| = 4, no_invariant_solution, certificate local at v(1,0) v(0,1); orbit of 484 patterns

## Checks

- 188 records: the logged syndrome equals H e; the logged orbit size equals 968 / |stabiliser of e| computed here; the logged outcome agrees with the class.
- `msd.ms.min_sum` (prior 1, flooding, 100 iterations) on each of the 188 failing representatives: its outcome is the one in the log (invalid: no convergence; logical: an answer in another coset). Lemma 1 on its log: for every g in G_s the beliefs, the check-to-qubit messages and the decisions are unchanged by g after every iteration. Violations: 0.
