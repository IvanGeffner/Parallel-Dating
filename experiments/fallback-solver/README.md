# Fallback model solver (SPEC.md)

Everything here was produced and checked by one agent only ("self-checked").
Labels: **derived** = continuum-limit formula obtained by a tree (local weak limit)
argument, not a refereed proof; **simulated** = finite-N Monte Carlo, a feasible value
with a standard error, not a theorem; **conjectured** = pattern seen numerically only.

## Environment

Windows 11, Python 3.12.10, virtual env in `.venv`:
numpy 2.5.5, scipy 1.18.1, numba 0.68.1 (sympy 1.14.0 installed, not used).

    python -m venv .venv
    .venv/Scripts/python -m pip install numpy scipy sympy numba

## Commands (run from this folder; every run < 5 min on 16 cores)

    .venv/Scripts/python theory.py                    # closed forms vs quadrature
    .venv/Scripts/python verify_symmetric.py A        # out/sim_symmetric_A.csv  (77 s)
    .venv/Scripts/python verify_symmetric.py B        # out/sim_symmetric_B.csv  (281 s)
    .venv/Scripts/python retest.py                    # fresh-seed re-test of the two largest z-scores
    .venv/Scripts/python tables.py                    # out/tables.md, tables_full.csv, summary.csv,
                                                      # monotone_c0.csv, externality.csv, scan_c.csv (25 s)
    .venv/Scripts/python verify_deviations.py kdev A  # out/sim_kdev_A.csv (54 s)
    .venv/Scripts/python verify_deviations.py kdev B  # out/sim_kdev_B.csv (83 s)
    .venv/Scripts/python verify_deviations.py rdev    # out/sim_rdev.csv   (47 s)
    .venv/Scripts/python verify_deviations.py carry   # out/sim_carry.csv  (6 s)
    .venv/Scripts/python extras.py                    # out/externality_decomp.csv, ratio_scan.csv, asymptotics.csv

Seeds: `numpy.random.default_rng([20261203, stream, ...])` with the stream/k/rep indices
written in each script (`retest.py` uses base seed 777).  Simulation sizes:
symmetric A: N=200,000 per side, 20 replications; symmetric B: N=100,000, 10 replications
(both proposing sides run on the same graph); deviations: N=400,000, 20 replications,
eps in {0.02, 0.05}; carry-over: N=100,000, 40 periods.  Standard errors are the standard
deviation of replication means / sqrt(#replications).

## Derived formulas (continuum limit, k-regular locally tree-like graph)

**Version A.**  Greedy in decreasing x.  A vertex is unmatched above level x through a
set of j edges iff none of them has value y > x with its far endpoint "available at y"
(not matched above y through its own other k-1 edges); these events are independent on
a tree.  With b(y) = P(far endpoint available at y) and F(x) = 1 - int_x^1 b:
b = F^(k-1), i.e.

    F' = F^(k-1), F(1) = 1   =>   F_k(x) = (1 + (k-2)(1-x))^(-1/(k-2))   (k=2: e^(x-1); k=1: x)
    p(k,r) = 1 - F_k(r)^k = 1 - (1+(k-2)(1-r))^(-k/(k-2))
    G(k,r) = k int_r^1 x F_k(x)^(2k-2) dx                  (closed form: theory.I_A)
    deviator with k' dates:  p' = 1 - F_k(r)^k',  G' = k' int_r^1 x F_k(x)^(k'+k-2) dx
    deviator with threshold r' >= r: replace r by r' in p, G (r' < r changes nothing: the
        partner's threshold binds, value is common).

**Version B.**  On a tree the stable matching is unique and a vertex obtains its best
live child among the children who prefer it to what they get in their own subtree.
With H(y) = P(own-subtree value <= y) for a vertex with k-1 children and
a = int_r^1 H:  H(y) = (1-(1-y)a)^(k-1), hence

    k a^2 = 1 - (1-(1-r)a)^k            (unique root a in (0, 1-r]; the map has no 2-cycle,
                                         so boundary conditions = proposing side do not matter)
    P(own value <= y) = (1-(1-y)a)^k  for y >= r ;   p = 1-(1-(1-r)a)^k = k a^2
    G = p + s z^k - (1-z^(k+1))/((k+1)a),  s = 1-r, z = 1-s a
    deviator with k' dates and own threshold r': same with k -> k', s -> 1-r', a unchanged.

Mixed populations (share eps with k', both sides): A: F' = (1-w)F^(k-1) + w F^(k'-1),
w = eps k'/((1-eps)k + eps k'); B: a = (1-w)Phi_k(a) + w Phi_k'(a),
Phi_d(a) = (1-(1-sa)^d)/(d a).  (`theory.mixed_A`, `theory.mixed_B`.)

Large k (leading order, derived heuristically from the formulas, checked numerically in
out/asymptotics.csv): A: 1-p ~ 1/(k(1-r)), gross private value of one more date
~ ln^2(k(1-r))/(2k^2), per-capita social value ~ (ln(k(1-r))-1)/k^2.
B: a ~ k^(-1/2), 1-p ~ exp(-(1-r) sqrt(k)), 1-G ~ k^(-1/2), private value of one more
date ~ k^(-3/2), social ~ k^(-3/2)/2, so k* ~ c^(-2/3), k_opt ~ (2c)^(-2/3).

## Files in out/

`tables.md` (SPEC tables, k=1..12 and selected larger k), `tables_full.csv` (all k
computed), `summary.csv`, `scan_c.csv`, `ratio_scan.csv`, `monotone_c0.csv`,
`externality.csv`, `externality_decomp.csv`, `asymptotics.csv` are **derived**.
`sim_*.csv` are **simulated**, each row carrying the derived value next to it.

## Notes

* k* is searched over all deviations k' in 0..3k+39, not only k +- 1.
* Multi-edges of the configuration model are kept as separate dates.
* V standard errors in sim_symmetric_*.csv use the delta method ignoring cov(p,G).
* In verify_deviations.py the thresholds are the fixed points for delta=0.9, c=0.01.
