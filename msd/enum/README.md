# `msd/enum` — the Gate 1 enumerator

Exact, computer-certified decoding radii of min-sum and its decimated,
split and ensemble variants on the toric code T_d. Written by Claude in the
sprint chat "Sprint: Gate 1 enumerator" (Dec 14–15, 2026) under the
integrity amendment of 2026-12-14 (study log, Standing rules): this
package, `scripts/gate1_run.py`, `scripts/validate_ducrest.py`,
`scripts/make_tables.py`, `tests/test_enum.py` and the tables in
`results/gate1/` are Claude's and are disclosed in the acknowledgments.
Sippakorn's NB2 min-sum (`msd/ms.py`) is the independent cross-check
(`scripts/crosscheck_nb2.py`); proofs and paper text are his.

Do not run Python from inside this directory (the package name `enum`
would shadow the standard-library module). Run everything from the
repository root.

## Files

| file | contents |
|---|---|
| `toric.py` | `ToricCode(d)`: vertex checks, face stabilisers, cuts, syndromes, NB1's coset test (`classify`), the same edge indexing as `msd/toric.py` |
| `ms.py` | `MSEngine`: integer flooding min-sum (numba) with clamps and periodicity detection; statuses `CONVERGED / MAXITER / PERIODIC / INFEASIBLE` |
| `symmetry.py` | Aut(T_d) = translations ⋊ D₄ (order 8d², d ≥ 5) acting on edges; canonical forms; orbit representatives with orbit sizes; Burnside-style sum check |
| `degeneracy.py` | du Crest Def. 2 (degenerate error), exact for w ≤ (d+1)/2 via small cycles |
| `decoders.py` | MS, MS-D_k (R_loc, R_loc clamp-to-1, R_guess), unit-splitter ensemble, all-single-clamps ensemble; `make_decoder(name)` |
| `sb.py` | stabiliser-blowup pre-processing + MS (du Crest Sec. IV-B), reference row |
| `run.py` | parallel driver: decoders × orbit representatives → outcome arrays, run counts, CSV rows, JSON-lines failure log |
| `longrun.py` | the same counts for the long runs (T₁₁ and T₁₃ at weight 5): little memory, every finished slice on disk, can be stopped and resumed |

Scripts: `scripts/validate_ducrest.py` (E1, must pass first),
`scripts/gate1_run.py` (E2–E6 runs), `scripts/make_tables.py`
(renders `results/gate1/radius_table.md`), `scripts/crosscheck_nb2.py`
(agreement with NB2 on T₅ and T₇), `scripts/long_runs.py` and
`scripts/r3_r6.sh` (runs R3 and R6, below). Tests:
`pytest tests/test_enum.py -q` (27 tests, a few seconds; `MSD_NO_JIT=1` runs
the kernels as plain Python, about a minute).

## Conventions (identical to NB1/NB2)

Edges `h(x,y) = x + d·y`, `u(x,y) = d² + x + d·y`, vertices `v(x,y) = x + d·y`,
faces `f(x,y) = x + d·y` with boundary `h(x,y)+u(x+1,y)+h(x,y+1)+u(x,y)`. We
decode X errors; the checks are the d² vertices; a correction succeeds iff
it reproduces the syndrome and differs from the error by a sum of face
boundaries (even intersection with both cuts). Outcomes: `success`,
`logical` (valid but wrong coset), `invalid` (no valid output).

## The decoders, rule by rule

**MS.** Prior λ_q = 1 for every qubit. Check rule
μ_{c→q} = (−1)^{s_c} ∏_{q'≠q} sgn(μ_{q'→c}) · min_{q'≠q} |μ_{q'→c}| with sgn(0) = +1;
variable rule Λ_q = 1 + Σ_c μ_{c→q}, μ_{q→c} = Λ_q − μ_{c→q}; decision
ê_q = 1 iff Λ_q < 0 (Λ_q = 0 is "no error"); flooding schedule (all checks,
then all variables, then the decision); stop at the first t ≥ 1 with
H ê = s (t = 0 when s = 0); give up after ℓ_max = 100 iterations. Messages
are integers (int64).

**Clamps.** A clamp (q, v) deletes q from the graph and, if v = 1, flips
the syndrome bits of q's two checks; the run restarts from scratch on the
reduced graph (this is a ±∞ prior that is never revised). A check left with
one unclamped neighbour sends it ±INF (2⁴⁰); a check left with none and
syndrome 1 makes the branch `infeasible`.

**MS-D_k, R_loc** (local, belief-based). Run MS; if H ê ≠ s after ℓ_max
iterations: the candidates are the unclamped qubits next to a *stuck* check
(a check c with (H ê)_c ≠ s_c); q = the candidate with the smallest |Λ_q|
(the most ambiguous); clamp q to 1 if Λ_q < 0, else to 0 (the sign of its
bias, as in BPGD; Λ_q = 0 clamps to "no error"). Repeat up to k times.
Exact ties in |Λ| are the only tie-break, and the table reports the **worst
and the best case over the tied set** (`MSD{k}loc`, `MSD{k}loc+`). For a
periodic run the state used is the one after exactly ℓ_max iterations (the
detector stops early; the state is re-aligned to the phase of ℓ_max), so
the rule does not depend on the detector.

**MS-D_k, R_loc clamp-to-1** (`MSD{k}loc1`). As R_loc but the chosen qubit
is always clamped to 1 (a stuck check has an odd number of error edges).
Added after the ε⁴ log showed the sign rule clamping the true error edge
to 0 at a tie.

**MS-D_k, R_guess** (local branching). Same candidates as R_loc; branch on
every candidate and both values, recurse with k − 1; output the lightest
valid result over all branches (Wursthorn's selection rule). No tie-break
except among lightest candidates in different cosets (`MSD{k}guess` worst,
`MSD{k}guess+` best; they cannot differ when 2|e| < d).

All three are evaluated for k = 1..kmax in one tree walk (`decode_msd`),
with memoisation over clamp sets; the reachable results of every tie-break
path are recorded as (weight, success) pairs.

**SPL_Δ, unit-splitter ensemble** (Wursthorn et al., non-adaptive). Δ unit
rows = Δ qubits; one MS run per value assignment (2^Δ runs, each a set of Δ
clamps); output the lightest valid result (`SPL{Δ}` / `SPL{Δ}+`: worst /
best over a tie among lightest candidates). Rows `adjacent`: the first Δ
distinct qubits read off the unsatisfied checks of s in ascending check
order, edges ascending within a check (index-based, see below). Rows
`random` (`SPL{Δ}rand`): Δ distinct qubits from a seeded RNG (seed ⊕
hash(s); `--seed`). The unclamped run is not a member of the ensemble.

**SC, all-single-clamps** (Branch 6, impulse-style). Run MS; if it
converges that is the output. Otherwise run the 2n copies clamping one
qubit to one value and output the lightest valid result (`SC` / `SC+`:
worst / best over a tie among lightest candidates in different cosets).

**SB, stabiliser-blowup + MS** (du Crest Sec. IV-B, Theorem 3). Greedy
pre-processing, then MS on the modified graph, then the map back; see
`sb.py` and "SB reconstruction" below.

MS-D_k and SC start with the plain MS run, so they coincide with MS on every
error MS decodes; the driver runs their fallbacks only on the MS failures.
SPL and SB change the graph and are run on every representative.

## What a row of the table certifies

For each weight w the driver decodes one representative of every
Aut(T_d)-orbit of weight-w supports (8d² group elements; canonical form =
lexicographically smallest image, computed from the 4w group elements that
move an edge of the support to h(0,0)). Orbit sizes come from the
stabiliser order and are checked against C(n, w) (and against the Burnside
counts 44,825 on T₉ for w ≤ 4 and 6,863,512 on T₁₁ for w = 5).

One representative certifies its whole orbit only for an **equivariant**
decoder. MS is equivariant (uniform prior, flooding, value-based decision).
The clamp rules are not: any deterministic tie-break (lowest index, …)
breaks the symmetry, which is the whole point of decimation (Theorem S).
So the table does not fix a tie-break; it evaluates every tie-break path
and reports, per decoder, the **worst case** (every path succeeds) and the
**best case** (some path succeeds), both of which are Aut(T_d)-invariant
and therefore exactly certified by representatives. Every deterministic
tie-break rule has a radius between the two. For R_guess the only tie is
among lightest candidates in different cosets, impossible when 2|e| < d, so
its row is a single exact number on T₉ up to weight 4 and on T₁₁ up to
weight 5.

The two index-based reference rules — SB's lexicographic greedy scan and
SPL with adjacent rows — are certified on the canonical representative
only ("the rule as run on the canonical form"). `--full-orbit` decodes
every member of every orbit and gives their exact counts at 8d² times the
cost (T₉ w ≤ 3 in minutes; w = 4 a few hours on a laptop).

ℓ_max = 100. Failures reported as `periodic` are ℓ-independent: the
message state repeated, so the run can never converge. `max_iter` failures
(none seen on T₇–T₁₁ for plain MS) would depend on ℓ_max.

Degeneracy is du Crest Def. 2 exactly ("some e′ ≠ e with |e′| ≤ |e| and the
same syndrome", no coset condition), decided by the small-cycle criterion
in `degeneracy.py`; exact for w ≤ (d+1)/2, which covers every run planned.
`--nondeg-only` enumerates the non-degenerate representatives only: it
certifies ρ_nd (du Crest's object in Theorem 2) at a fraction of the cost
and is how the weight-5 row of R_guess k = 3 is obtained on T₉.

Counts per weight: `fail_patterns` = F_w, the exact coefficients of the
low-p expansion P_L(p) = Σ_w F_w p^w (1−p)^{n−w} (E9, no extra cost).
On T₉ at weight 5 every lightest-output decoder fails on the degenerate
errors "5 edges of a length-9 loop" (the 4-edge complement is lighter and
in the wrong coset), so ρ ≤ 4 on T₉ for every row; weight 5 on T₉ is about
ρ_nd and about F₅.

## Validation (E1): `python scripts/validate_ducrest.py`

V1 orbit count 44,825 (T₉, w ≤ 4); V2 the NB2 reference run on T₅ (50
singles corrected, 150 weight-2 failures = the degenerate set, all invalid,
first witness (0, 5)); V3 the two weight-2 failure types (L-shape `h(0,0)+v(0,0)`
and parallel pair `h(0,0)+h(0,1)`), 6d² patterns on T₅, T₇, T₉, all
periodic; V4 Theorem 2 (ρ_nd(MS) = 3 on T₉, ε⁴ fails and is non-degenerate);
V5 Theorem 3 (SB+MS corrects every weight ≤ 3 on T₇, T₉, radius exactly 3);
V6 the L-shape dynamics and single clamps of the Nov 11 notes. All pass
(about 3 s).

## Running the Gate 1 experiments

```
sh scripts/gate1_all.sh 8          # the whole sequence E1-E4 with 8 workers; or step by step:
python scripts/gate1_run.py --d 7 9 11 --wmax 3 --decoders MS MSDloc MSDloc1 MSDguess SB         # E2 (H1), minutes
python scripts/gate1_run.py --d 9 --wmin 4 --wmax 4 --decoders MS MSDloc MSDloc1 MSDguess SC SB   # E3 at weight 4
python scripts/gate1_run.py --d 9 --wmin 5 --wmax 5 --decoders MSDguess --kmax 3 --nondeg-only    # rho_nd at weight 5
python scripts/gate1_run.py --d 9 --wmax 4 --decoders SPL1 SPL2 SPL3 SPL1rand SPL2rand SPL3rand    # E4
python scripts/make_tables.py
```

Decoder specs: `MS`, `MSDloc`, `MSDloc1`, `MSDguess` (each gives the
columns for k = 1..`--kmax`, default 3, and their `+` twins), `SPL1..3`,
`SPL1rand..3rand`, `SC`, `SB`.

Outputs: `results/gate1/summary.csv` (one row per d, w, decoder: orbits,
patterns, failing orbits/patterns, non-degenerate part, logical/invalid
split, seconds), `results/gate1/failures_T{d}.jsonl` (every failing
representative: canonical support, description, syndrome vertices,
degenerate flag, outcome, decoder status, and the clamp trace — for R_loc
the stuck check, its candidates, their Λ, the tied set and the choice; for
R_guess every branch tried), `results/gate1/radius_table.md`. Orbit
representatives are cached in `results/orbits/T{d}_w{w}.npz`.

Measured on the sprint machine (2 cores, numba), per MS failure of weight 4
on T₉: R_loc k ≤ 3 (all tie-break paths) 3.4 ms, R_loc clamp-to-1 7.9 ms,
R_guess k ≤ 3 154 ms (about 1,300 MS runs: every candidate at every level),
SC 16 ms, SB 0.2 ms, SPL 0.4–0.7 ms per pattern. Hence T₉ w ≤ 4 with every
decoder about 30 min on 2 cores (R_guess k = 3 dominates); T₉ w = 5
(1,352,152 orbits, about 340k MS failures): the cheap rows 1 h, R_guess
k ≤ 2 about 40 min, R_guess k = 3 on all errors about 8 h (run it
`--nondeg-only` instead: minutes), SPL ×6 and SC about 1.5 h. Orbit
generation: T₉ w = 5 in 80 s, T₁₁ w = 5 (6,863,512 orbits) a few minutes.
Per plain-MS decode 15 µs on T₅, 40 µs on T₉. A laptop with 8 cores divides
all of this by about 4.

## Min-sum runs per decode (stretch S6)

What does branching cost? For R_guess the enumerator counts the min-sum runs
of one decode: the plain run, plus one run for every distinct set of clamps
tried. The rule tries every branch before it picks the lightest output, so the
count is fixed by the error. Details that matter when quoting it:

* Clamping q₁ then q₂ or q₂ then q₁ gives the same graph and counts once. A
  decoder that does not remember what it tried would need more.
* A branch that converges is not refined further; every other branch is, even
  if a sibling has already converged.
* The count for k clamps does not depend on `--kmax`, and it is the same on a
  whole Aut(T_d)-orbit, so worst case and mean over all errors of a weight are
  exact.
* The second run that `_final_state` makes to align the phase of a periodic
  state belongs to the periodicity detector and is not counted.
* R_loc needs at most k + 1 runs. The `runs` field in its failure records
  counts all tie-break paths together and is not the price of one decode.

`runs.csv` has one row per (d, w, k): `runs_max`; `runs_mean` over all errors
of the weight; `runs_mean_branched` over those on which plain min-sum does not
converge (`branched_patterns` of them); and the exact totals behind the means.

## The long runs R3 and R6

```
sh scripts/r3_r6.sh              # start, or resume; optional argument: number of workers
tail -f results/long/run.log     # watch
sh scripts/r3_r6.sh stop         # stop
```

The script runs the tests and the validation, then starts
`scripts/long_runs.py R3 R6` in the background. R3 is T₁₁ and R6 is T₁₃, both
from weight 1 to 5, with MS, R_loc and R_loc clamp-to-1 (k ≤ 3) and R_guess
(k ≤ 2). Before T₁₃ it decodes one weight-6 error made of three separated
L-shapes. If R3 took more than 48 hours of running time, R6 stops at weight 4
(`--r6-wmax` overrides this).

Each weight is cut into slices of at most 500 representatives, and each
finished slice is appended to `results/long/journal/T{d}_w{w}.jsonl`. After a
stop, a crash or a reboot the same command goes on from there; what is lost is
the slice each worker was on. A weight is reported only when every slice is
there and the orbit sizes sum to C(n, w). A journal started with other
settings, or before a change in `msd/enum`, is refused rather than mixed
(`--accept-new-code` of `long_runs.py` overrides the second).

Outputs in `results/long/`, rewritten after every finished weight:
`summary.csv` (same columns as Gate 1), `runs.csv`, `radius_table.md`,
`three_L_T13.json`, and `failures_T{d}.jsonl` (not committed). The counts are
complete; the failure log is not. It has every failure up to weight 3, every
non-degenerate failure, every failure of R_guess at weight 4 and of R_guess
with k = 2 at weight 5, and a fixed sample of the rest (1 in 20 at weight 4,
1 in 2,000 at weight 5).

`python scripts/long_runs.py T9:4` runs the same rows on any T_d up to any
weight. On T₇ (w ≤ 4), T₉ (w ≤ 4) and T₁₁ (w ≤ 3) all 187 rows equal the Gate 1
summary.

Cost, measured on random weight-5 errors (Dec 25, one core of the sprint
machine): 10 ms per orbit on T₁₁ and 8 ms on T₁₃, so about 20 core-hours for
R3 and 60 for R6. The time left in the log is rough until a few percent are
done.

## SB reconstruction (please check against the paper's Fig. 9)

The graph modification is exactly the paper's (remove the four plaquette
edges, four new variables = parities at the corners, one new middle check).
The greedy trigger patterns are given in the paper in terms of the 16
checks c1..c16 of its Fig. 9, whose labelling could not be read from the
text. What was reconstructed and how it was fixed:

* corners c1..c4 = v(x,y), v(x+1,y), v(x+1,y+1), v(x,y+1);
* pass (i): all four corners; or a diagonal pair with the guard "even
  number of unsatisfied checks among the four outer neighbours of the two
  diagonal corners" — these are {(2,0),(1,−1),(−1,1),(0,2)} for the
  c2–c4 diagonal and {(−1,0),(0,−1),(2,1),(1,2)} for c1–c3 (coordinates
  relative to c1), the only choice consistent with the paper's
  `c9+c11+c5+c15` / `c6+c8+c12+c14` once c11 = (2,0), c12 = (2,1),
  c14 = (1,2), c15 = (0,2) are fixed by pass (iii);
* pass (ii): a diagonal pair, no guard;
* pass (iii): one corner c_i unsatisfied, the outer check at the
  knight's-move offset across the plaquette unsatisfied (target) and the
  outer check next to it on the plaquette's side satisfied (guard): this is
  the syndrome of the bent 3-path, the only weight-3 syndrome class that
  MS fails and passes (i)–(ii) miss. The paper's transcribed rules
  `c1∧¬c11∧c12`, `c4∧c11∧¬c12`, `c1∧¬c15∧c14`, `c2∧c15∧¬c14` are of this
  form; we apply it to all four corners (D₄-symmetric).

Validated: SB+MS corrects every error of weight ≤ 3 on T₇, T₉, T₁₁ and
fails on ε⁴ (Theorem 3's radius 3). The weight-4 counts of the SB row may
differ from the paper's heuristic where the labelling differs; the row is
a reference point, not a claim of ours.

## Cross-check with NB2

`python scripts/crosscheck_nb2.py` runs NB2's `msd.ms.min_sum` and this
engine on every error of weight ≤ 2 on T₅ and weight ≤ 3 on T₇ and
reports any pattern where the outputs or the stopping iteration differ. It
needs NB2 TODOs 1–4; until then it says so and exits. Agreement there is
the gate before any radius from this package goes into the paper.
