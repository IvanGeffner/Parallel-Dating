# Fallback model — independent replica

Independent implementation of `SPEC.md` (this folder), written from that text alone.
Every number is **simulated** unless marked **derived** (k = 1 closed forms; k' = 0 deviation).
Nothing here is conjectured.

## Environment

Windows 11, Python 3.12.10, numpy 2.5.5, scipy 1.18.1, numba 0.68.1, llvmlite 0.50.0
(numba lives in the local venv `.venv`):

    python -m venv .venv
    .venv/Scripts/python -m pip install numba numpy scipy

All commands below are run from this folder with `.venv/Scripts/python` (written `py` below), bash syntax.
Master seed `MASTER = 20261203` (`model.py`). Every simulation seed is
`numpy.random.SeedSequence([MASTER, stage, version, 1000*delta, 100000*c, k, ...]).generate_state(1)[0]`
(`core.seed_of`), so results do not depend on the number of worker processes or on scheduling.
The checks use their own fixed keys (777, 778, 779 in `checks.py`).

## Files

| file | content |
|---|---|
| `core.py` | graph generation, live edges, greedy (A), deferred acceptance (B, either side proposing), statistics, paired deviation simulator |
| `model.py` | fixed point r = delta V; unpaired deviation payoff |
| `run_eq.py`, `run_dev.py`, `run_paired.py` | parallel drivers (append JSON lines to `out/`) |
| `tables.py` | builds `results_main.csv`, `results_deviations.csv`, `results_summary.csv`, `out/tables.md` |
| `checks.py`, `misc_checks.py`, `show_rdev.py`, `show_paired.py`, `report_blocks.py` | sanity checks and small reports |
| `results_main.csv` | one row per (version, delta, c, k): r, V, p, D with s.e., gains to k+1 / k-1 from every estimator, equilibrium status |
| `results_deviations.csv` | every deviation gain W(k'|k) - V(k) estimated (all k', all estimators) |
| `results_summary.csv` | k_opt, k*, V(k_opt)/V(k*) per (version, delta, c) |
| `results_wp_vs_mp.csv`, `results_k1_check.csv`, `results_rdev.csv`, `results_fixed_point_starts.csv` | checks |
| `out/*.jsonl` | raw per-job output; `out/*.txt`, `out/tables.md` printed reports |

## What is simulated

One period, N = 200000 agents per side (the market is stationary: matched agents are replaced by
clones, unmatched agents get fresh dates, so every period is a fresh N-by-N draw).

* Graph: each agent has k stubs; men stubs are paired with a uniform random permutation of women
  stubs (configuration model). Multi-edges are kept as separate dates with independent values.
* Values: A one U[0,1] per edge; B two independent U[0,1] per edge.
* Live edge: both endpoint values >= r (one common threshold r).
* A: greedy over live edges in decreasing x. B: men-proposing deferred acceptance, each agent
  ranking his/her live edges by own value.
* p = matched/N, G = sum of own values of matched agents / N (both sides pooled),
  V = (G - c k)/(1 - delta (1 - p)).
* Fixed point r = delta V: pilot (N = 50000, 4 reps) iterated to |change| < 1e-6, then 10 independent
  batches of 3 graphs (N = 200000), each iterated with common random numbers to its own fixed point
  (|change| < 2e-6, plain iteration, damping 1/2 after 15 steps). Reported value = mean over the
  10 batches, s.e. = sd/sqrt(10) (a 9-d.o.f. s.e.). Largest final residual in r: 6e-6.
* D = k/p.

### Deviation in k

Agents 0..eps*N-1 on **each** side are deviators with k' dates, all others have k. Both sides then
have the same number of stubs, eps*N*k' + (1-eps)*N*k, so the degree sequences balance with no
adjustment and the stubs are paired uniformly. Everybody uses the incumbents' threshold r(k);
unmatched agents get U = delta V(k). W(k'|k) = -c k' + G' + (1-p') U, G', p' measured on deviators
of both sides pooled. Two estimators of the gain W(k'|k) - V(k):

* **unpaired** (`run_dev.py`, labels U02, U10: eps = 0.02, 0.10): W_dev - V_hat; s.e. combines the
  rep-to-rep s.e. of W_dev with (1 - delta(1-p')) * s.e.(V_hat).
* **paired** (`run_paired.py`, labels P005, P02: eps = 0.005, 0.02): simulate the all-k graph, then
  turn it into the mixed-degree graph by exact stub insertions / deletions (see docstring of
  `core.paired_once`; both operations map a uniform stub pairing to a uniform stub pairing of the
  new degree sequence), re-match, and average W_dev(i, modified graph) - W_base(i, base graph)
  over the deviators, minus c (k'-k). E[W_base] - c k = V(k), so this estimates the same quantity
  with about 10x smaller variance and without the V_hat error. s.e. is rep-to-rep.

`tables.py` uses, for each (k, k'), P005 if available, else P02, else U02 ("best").
k' = 0 is **derived**: W(0|k) = U = delta V(k), gain = -(1-delta) V(k).
Status of k: `no` = some scanned k' has gain > 2 s.e.; `yes` = every scanned k' (including k-1 and
k+1) has gain < -2 s.e.; `unresolved` otherwise.

## Commands (run in this order; `pm1` modes act on the k present in `out/eq.jsonl` at that time)

    # sanity checks
    py checks.py > out/checks.txt

    # 1. equilibrium thresholds
    py run_eq.py out/eq.jsonl 0.9  0,0.01,0.05 1 16
    py run_eq.py out/eq.jsonl 0.5  0,0.01      1 16
    py run_eq.py out/eq.jsonl 0.99 0,0.001     1 16
    py run_eq.py out/eq.jsonl 0.99 0.001 17 28 AB 14
    for d in 0.5 0.9 0.99; do py run_eq.py out/eq.jsonl $d 0 20 32 AB 12 4; done      # k = 32,28,24,20

    # 2. unpaired deviations k' = k +- 1, eps = 0.02 (60 reps) and 0.10 (30 reps)
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.9 0,0.01,0.05 0.02 60               # DEVTAG unset
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.9 0,0.01,0.05 0.1 30
    export DEVTAG=1
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.5 0,0.01 0.02 60
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.5 0,0.01 0.1 30
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.99 0 0.02 60
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.99 0 0.1 30
    py run_eq.py  out/eq.jsonl 0.5 0.01 17 24 AB 14
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.5 0.01 0.02 60 17:24
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.5 0.01 0.1 30 17:24
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.99 0.001 0.02 60
    py run_dev.py out/eq.jsonl out/dev.jsonl pm1 0.99 0.001 0.1 30
    DEVTAG=3 py run_dev.py out/eq.jsonl out/null.jsonl null 0.9 0.01 0.02 40           # W(k|k) = V(k) check

    # 3. paired deviations near the sign change (PTAG unset = 1)
    P="py run_paired.py out/eq.jsonl out/paired.jsonl"
    L(){ k=$1; shift; s=""; for x in "$@"; do s="$s,$k>$x"; done; echo "${s#,}"; }
    $P pm1 0.9 0.01 0.005 300 8:12 A
    $P pm1 0.9 0.01 0.005 300 9:14 B
    $P pm1 0.9 0.05 0.005 300 1:4 AB
    $P pm1 0.5 0.01 0.005 200 14:20 A
    $P pm1 0.5 0.01 0.005 200 15:21 B
    py run_eq.py out/eq.jsonl 0.99 0.001 30 40 B 12 2                                  # k = 40,38,...,30
    $P pm1 0.99 0.001 0.02 100 16:28 A
    $P pm1 0.99 0.001 0.02 100 22:40 B
    # wide k' scans at the candidates
    $P list 0.9 0.01 0.005 40 "$(L 10 1 2 4 6 7 8 12 13 14 16 20)" A
    $P list 0.9 0.01 0.005 40 "$(L 12 1 2 4 6 8 9 10 14 15 16 20 24)" B
    $P list 0.9 0.05 0.005 40 "$(L 3 1 5 6 8)" AB
    $P list 0.5 0.01 0.005 40 "$(L 17 1 2 5 9 13 14 15 19 20 21 25 34),$(L 18 1 2 5 9 14 15 16 20 21 22 26 36)" A
    $P list 0.5 0.01 0.005 40 "$(L 18 1 2 5 9 14 15 16 20 21 22 26 36)" B
    $P list 0.99 0.001 0.02 40 "$(L 21 1 5 10 15 17 18 19 23 24 25 30 42),$(L 22 1 5 10 16 18 19 20 24 25 26 30 44)" A
    PTAG=2 $P list 0.5 0.01 0.005 400 "18>17" A
    # eps = 0.02 paired check of the critical pairs
    $P pm1 0.9 0.01 0.02 75 9:11 A
    $P pm1 0.9 0.01 0.02 75 11:13 B
    $P pm1 0.9 0.05 0.02 75 2:3 AB
    $P pm1 0.5 0.01 0.02 60 17:18 A
    $P pm1 0.5 0.01 0.02 60 17:19 B
    # more reps where still unresolved
    PTAG=2 $P list 0.99 0.001 0.02 400 "20>21,21>22,22>21,23>22" A
    $P pm1 0.99 0.001 0.02 40 20:21 B
    py run_eq.py out/eq.jsonl 0.99 0.001 33 35 B 12 2                                  # k = 35, 33
    PTAG=2 $P pm1 0.99 0.001 0.02 250 32:36 B
    $P list 0.99 0.001 0.02 30 "$(L 34 1 8 17 26 30 31 32 36 37 38 44 68)" B

    # 4. other checks
    DEVTAG=2 py run_dev.py out/eq.jsonl out/rdev.jsonl rdev 0.9 0.01 0.02 100 1,4,10 AB
    py show_rdev.py > out/rdev.txt
    py misc_checks.py > out/misc_checks.txt

    # 5. tables
    py tables.py --md > out/tables.md
    py report_blocks.py > out/report_blocks.txt

Longest single run: 6.3 minutes.

## Results (summary; full tables in the CSV files and `out/tables.md`)

| version | delta | c | k grid | k_opt (V) | k* | V(k_opt)/V(k*) |
|---|---|---|---|---|---|---|
| A | 0.9 | 0 | 1..16,20,24,28,32 | none on grid: V still rising at 32 (0.94660) | none on grid: gain to k+1 > 0 at every k | – |
| A | 0.9 | 0.01 | 1..16 | 6 (0.77685) | 10 | 1.01426 ± 0.00008 |
| A | 0.9 | 0.05 | 1..16 | 2 (0.59890) | 3 | 1.03551 ± 0.00019 |
| A | 0.5 | 0 | 1..16,20..32 | none on grid (V(32) = 0.91346, rising) | none on grid | – |
| A | 0.5 | 0.01 | 1..24 | 10 (0.71779) | 17; 18 unresolved (W(17|18)-V(18) = -0.00004 ± 0.00006) | 1.03420 ± 0.00007 (k=17); 1.04251 (k=18) |
| A | 0.99 | 0 | 1..16,20..32 | none on grid (V(32) = 0.97833, rising) | none on grid | – |
| A | 0.99 | 0.001 | 1..28 | 14 (0.93612) | 21 or 22, unresolved: W(22|21)-V(21) = +0.000003 ± 0.000003, W(21|22)-V(22) = +0.000003 ± 0.000004; 20 and 23 are not equilibria | 1.00168 (k=21), 1.00208 (k=22), ± 0.00002 |
| B | 0.9 | 0 | as A | none on grid (V(32) = 0.85936, rising) | none on grid | – |
| B | 0.9 | 0.01 | 1..16 | 7 (0.65527) | 12 | 1.01853 ± 0.00010 |
| B | 0.9 | 0.05 | 1..16 | 2 (0.47306) | 3 | 1.03938 ± 0.00021 |
| B | 0.5 | 0 | as A | none on grid (V(32) = 0.83079, rising) | none on grid | – |
| B | 0.5 | 0.01 | 1..24 | 11 (0.62095); 10 within 2 s.e. (0.62082) | 18 | 1.03504 ± 0.00014 |
| B | 0.99 | 0 | as A | none on grid (V(32) = 0.92093, rising) | none on grid | – |
| B | 0.99 | 0.001 | 1..28,30,32..36,38,40 | 22 (0.85101); 20..23 within 2 s.e. | unresolved, in 33..36 (38 weakly): all k+-1 gains there are within ±0.00002, s.e. 0.000007; 32 and 40 are not equilibria | 1.0029 (k=33) … 1.0042 (k=36), ± 0.00005 |

Gains were scanned over k' = k ± 1 for every k, and over 6–14 values of k' between 1 and 2k for the
candidates (see `results_summary.csv`, column `detail`).

### eps sensitivity

Not insensitive at the 1e-4 level. Unpaired, eps = 0.10 vs 0.02: gains are on average 2.3% smaller in
absolute value at eps = 0.10 (median ratio 0.977 over 429 pairs with |gain| > 10 s.e.; rms z of the
difference 2.9). Example A, delta 0.9, c 0.01, paired estimator: W(10|9)-V(9) = +0.00022 (eps 0.005),
+0.00016 (0.02), -0.00007 (0.10), s.e. 0.00005; W(9|10)-V(10) = -0.00048, -0.00032, -0.00004.
Paired eps = 0.02 vs 0.005 (30 pairs): rms z of the difference 1.18, mean |difference| 0.00013.
The sign calls for delta = 0.9 and 0.5 use eps = 0.005; for delta = 0.99, c = 0.001 they use eps = 0.02
(eps = 0.005 was not run there).

### Sanity checks

* Brute force, N = 6 per side, mixed degrees, 434 instances (`out/checks.txt`): A — greedy matching has no
  blocking live pair, equals the unique stable matching (168 instances) and equals DA from either side.
  B — men- and women-proposing DA stable; MP is men-optimal and women-pessimal among all stable matchings
  (enumerated), WP the reverse; 41 of 266 instances had more than one stable matching.
  N = 2000: no blocking live pair in A-greedy, B-MP, B-WP.
* k = 1 at fixed r (derived: A p = 1-r, G = (1-r^2)/2; B p = (1-r)^2, G = (1-r)(1-r^2)/2): all eight
  comparisons within 1.1 s.e. (`out/checks.txt`).
* k = 1 equilibrium vs closed-form fixed point, 14 cells (`results_k1_check.csv`): all |z| <= 2.5;
  mean z of V is -0.6 for A and -0.4 for B (s.e. from 10 batches).
* W(k|k) = V(k) with fresh seeds (`out/null.jsonl`): 32 cells, mean z -0.1 (A), -0.3 (B), rms z 0.8.
* Paired estimator: base-graph payoff of the deviators minus V_hat over 257 estimates: mean z -0.12, rms z 1.06.
  Paired vs unpaired at the same eps = 0.02 (74 pairs): mean z 0.00, rms z 1.07.
* Threshold-only deviation (`results_rdev.csv`; delta 0.9, c 0.01, k = 1, 4, 10, eps 0.02, dr = ±0.02, ±0.05):
  no significant gain; dr = +0.05 loses 0.0005 to 0.0014 (s.e. 0.00015) in both versions; dr = -0.05
  loses 0.0006 to 0.0011 in B; in A a lower threshold changes nothing (the partner's threshold binds),
  measured -0.0002 to +0.0002.
* Fixed point from starts r0 = 0, 0.45, 0.98 (`results_fixed_point_starts.csv`, 24 cells): same r to 1e-6.
* Women- vs men-proposing DA in B at the equilibrium r (`results_wp_vs_mp.csv`, 42 cells, same graphs):
  p identical (the matched set is the same); fraction of men with a different partner between 0 and
  4.1e-5; |change in G| <= 8.4e-6 (men lose, women gain under WP), i.e. below every s.e. in the tables.

## Ambiguities in SPEC.md and the readings used

1. **Threshold in B.** With men-proposing DA the two sides are not symmetric by construction, but the spec
   speaks of one r with r = delta V. Reading: one common r = delta * (V_men + V_women)/2. Since MP and WP
   matchings differ for < 5e-5 of agents, V_men - V_women is zero within noise. A side-specific iteration
   (r_m, r_w) <- delta (V_m, V_w) was tried first and dropped: it converged slowly in the antisymmetric
   direction (up to 65 iterations) and produced r_m != r_w differences of the size of the noise even at k = 1,
   where the sides are exactly symmetric.
2. **Multi-edges** of the configuration model are kept as separate dates with independent values.
3. **Deviation horizon.** W(k'|k) is a one-period deviation (U = delta V(k) afterwards), as the formula says.
4. **eps.** The spec says "small"; gains depend on eps at the 1e-4 level (above). eps = 0.005 is used where
   the sign matters and was affordable; no extrapolation to eps = 0 is applied.
5. **No outside option.** V can be negative (B, delta 0.9, c 0.05, k = 16: V = -0.035); then r < 0, every edge is
   live, and k' = 0 is a profitable deviation. k' = 0 is included in the equilibrium test (derived).
6. **Range of k'.** "No k'" is tested on k ± 1 for all k and on a scan up to about 2k at the candidates.
7. **Grid.** Only the seven (delta, c) pairs requested were run, not the full 3 x 4 grid of the spec.
8. **No carry-over (spec step 5).** The argument holds under the stated assumptions: after a stable
   resolution every live edge has a matched endpoint, matched agents leave, and non-live edges stay
   non-live under stationary thresholds, so an unmatched agent has no past date that could be recalled.
   It relies on the replacing clone not inheriting the leaver's dates and on thresholds not changing
   between periods (true also for the one-period deviator, who keeps the same r).

## Limits

* s.e. of the equilibrium quantities come from 10 batches (9 d.o.f.).
* delta = 0.99, c = 0.001: gains near the sign change are about 1e-5, the same size as the s.e.; k* is
  bracketed, not pinned. B was computed only at even k above 28 plus 33 and 35.
* c = 0: the grid stops at k = 32; neither k_opt nor k* exists on it.
* The deviators' continuation value uses the estimated V(k) and r(k); their s.e. (about 5e-5 at
  delta 0.9, 2e-5 at delta 0.99) enters the unpaired gains explicitly and the paired gains only through r and U.
