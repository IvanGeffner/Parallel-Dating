# Parallel vs sequential dating — viability check (2026-12-03)

No brief.md: the researcher asked only for a viability check (interest, crisp results, novelty, optimistic score at EC/AAAI/IJCAI/JET).

## Card v1 (attacked)
Two-sided market, unit masses, clones replace matched agents, discount δ, each agent goes on k dates per period at cost c each, random k-regular meetings, one proposal per period, match iff mutual, no recall.
(A) common pair value x~U[0,1]; (B) independent private values.
Headline: parallel is individually better, socially wasteful; want k* vs k_opt, PoA, cap.

## Claims (all from one skeptic agent; self-checked, formulas vs its own Monte Carlo, same model — one check)
- C1 derived: threshold r = δV; (A) p = k(1−r^{2k−1})/(2k−1), G = (1−r^{2k})/2; (B) p = (1−r^k)²/k; V = −ck + G + (1−p)δV; D = k/p.
- C2 derived at fixed r: dates per match D(k) increasing in k. With endogenous r: numerical only.
- C3 witness: symmetric parallel does NOT shorten time to match ((A), δ=.5, c=.01: p = .738, .651, .599 for k=1,2,3). Only the unilateral deviator gains time.
- C4 derived: at c=0 deviation to higher k always profitable, k*=∞.
- C5 (A): c=0 no dilemma, V increasing in k (numerical k≤60; limit 1/(2−δ) derived). c>0: Tullock contest for large k, c·k* = (1−U)/4, V* → 1/(4−3δ) as c→0; PoA → (4−3δ)/(2−δ) < 2 (limit derived; "PoA ≤ 2 for all c" numerical, grid max 1.94).
- C6 (B): dilemma even at c=0; k* ~ c^{−1/3}; PoA unbounded as c→0 (derived asymptotically, numerically confirmed); pure symmetric integer equilibrium can fail (δ=.9, c=.001: BR(9)=10, BR(10)=9).
- C7: cap at k_opt Pareto-improves trivially under homogeneity.
- C8 by argument only (open objection): inefficiency is driven by the one-proposal-per-period protocol; recall / within-period stable assignment expected to remove much of it (Kircher 2009 logic). Not computed.
- Mechanism: dilution of reciprocation probability, not the partner's wasted date cost.
Scripts: scratchpad\skeptic\toy.py, mc.py (session temp folder; not durable).

## Literature (two search agents, ~47 searches; depth as reported by them)
- Sarne & Kraus, AIJ 172 (2008) "Managing parallel inquiries in agents' two-sided search" — full text. One side chooses batch N; Thm 5 deviation from sequential to parallel; no planner, no PoA, no cap, no discounting. §4.2 leaves both-sides case open, existence not guaranteed.
- Sarne & Arponen, AAMAS 2007 — full text (garbled equations). Symmetric population, all choose (N, x); equilibrium N characterised and bounded; no optimum comparison.
- Sarne & Kraus, AMEC 2004 (dual parallel search) — abstract only, paywalled. MAIN UNREAD RISK.
- Antler, Bird & Fershtman, "Learning in the marriage market: the economics of dating" — full text of DP. Exclusive dating assumed; Prop. 1 dating too long vs optimum; remark that relaxing exclusivity leaves results qualitatively unchanged, unproved.
- Arnosti, Johari & Kanoria, MSOM 2021 — theorem level. One side chooses number of applications; cap raises welfare; Thm 7 cap ≡ wage.
- Kanoria & Saban, Mgmt Sci 2021 — draft full text skimmed. Concurrency not a choice.
- Skancke, interviews JMP — theorem level. Static; over-interviewing; restriction helps.
- Vohra & Yoder 2024 WP — theorem level. Sequential hiring regime more efficient than simultaneous interviews (market regime, not individual choice).
- Abstract only: Albrecht–Gautier–Vroman 2006; Galenianos–Kircher 2009; Kircher 2009; Gautier–Holzner 2017; Gautier–Moraga-González–Wolthoff 2016; Albrecht–Cai–Gautier–Vroman 2020; Manjunath–Morrill 2023; Halaburda–Piskorski–Yildirim 2018; Lee–Schwarz 2017; Beyhaghi–Tardos 2021. Kadam: not accessed.
Novelty open against: AMEC 2004, Gautier–Holzner, Kircher 2009, forward citations of Sarne–Kraus.

## Leads
- Version (A) is exactly a Tullock contest (half-dissipation, V* = 1/(4−3δ)).
- Non-existence of pure symmetric equilibrium in (B): k is a strategic substitute.
- Correlated values (common + private) interpolate bounded/unbounded PoA; threshold computable.
- ABF's unproved exclusivity remark; Sarne–Kraus open both-sides existence; Immorlica et al. list costly screening as future work; Bowers & Waggoner say no general PoA results for two-sided matching.
- Journal simultaneous-submission analogue: no published equilibrium-vs-planner model found (snippets only).

## Assessment
v1 headline: not killed as false, deflated to short derivation + partially known pieces. Rebuilt candidate (v2): symmetric two-sided NTU model with endogenous concurrency; results that must be robust to the proposal protocol; heterogeneous types so that a cap has winners and losers; bounded/unbounded PoA dichotomy by value correlation.
First experiment: redo (A)/(B) with within-period deferred acceptance among the k dates; does k* > k_opt survive?

## Card v2 — fallback model (2026-12-03, researcher's intended model)
What died from v1: the one-blind-proposal, no-fallback rule was the coordinator's choice, not the researcher's. C1–C8 are results about v1 only. Researcher's choices: fallbacks can disappear (be taken by others); holding a fallback is free.
Spec: see experiments/fallback-solver/SPEC.md (identical copy in fallback-replica).
Two independent agents: solver (derivation + simulation) and replica (simulation from spec alone).

## Fallback model results (2026-12-03)
Sources: experiments/fallback-solver (derived continuum formulas + simulation), experiments/fallback-replica (independent simulation from SPEC alone). Same model family for both agents; the replica is a second implementation, not a second derivation.

Claims v2 (standing):
- F1 formulas (derived by solver via tree argument, not a refereed proof; agree with solver's simulation to ~1e-3 and with replica's simulated tables to 3-4 decimals on the 7 shared (δ,c) cells): A: F' = F^(k-1), F(1)=1, p = 1 − F_k(r)^k, G = k∫_r^1 x F_k(x)^(2k−2) dx. B: k a² = 1 − (1−(1−r)a)^k, p = k a².
- F2 c=0: V(k) increasing in k, both versions. Numerical from formula up to k=1e5 (solver); simulated to k=32 (replica). Not proved.
- F3 c>0: k* ≥ k_opt in every cell computed. Replicated on 8 cells (k_opt, k*, ratio agree; near-ties in k* at δ=.99 unresolved by simulation but consistent with solver's values). Not proved.
- F4 inefficiency ratio 1.002–1.11 on SPEC grid (replicated where shared); → 1 as c→0 and max ≈ 2.1 (B, δ=0) over solver's c-scan: solver only, not replicated; bound conjectured.
- F5 large-k asymptotics: B k* ≈ c^(−2/3), k_opt ≈ (2c)^(−2/3), k*/k_opt → 2^(2/3); A k*/k_opt ~ sqrt(ln k / 2). Heuristic derivation, solver only.
- F6 externality on unchanged-k agents negative in every cell (solver; one cell simulated).
- F7 D = k/p increasing in k (both). p falls from k=1 to 2 at low δ (solver only).
- F8 multiple Pareto-ranked equilibria k=1 and k=2 for some c (A, δ=.5, c≈.156, ratio 1.30): solver only, not replicated.
- F9 no carry-over needed under stationary thresholds: argument checked by both; solver simulated explicit carry-over (0 live recalled dates).
- F10 r = δV best response in r: both. Caveat (solver): in A a continuum of weak threshold equilibria above the fixed point; tables use the least picky.
- Replica notes: deviation gains are O(ε)-sensitive (sign can flip at ε=0.10 near the equilibrium); V<0 possible with no outside option at high c·k.
What died from v1: the common/private dichotomy at c=0 and unbounded inefficiency were artefacts of the one-proposal rule.
Open: proofs of F2, F3, F4; AMEC 2004 paper unread; heterogeneous types; holding-cost variant (researcher: "free first").

## k_opt map (2026-12-03) — experiments/kopt-map/kopt.py, kopt_map.csv
k_opt(δ,c) and k*(δ,c) on δ ∈ {0,.25,.5,.75,.9,.95,.99}, c ∈ [1e-4, 0.1], from the solver's continuum formulas (F1). Computed by coordinator; optimum over integer k; k* = smallest k ≥ k_opt with no profitable +1 deviation. Agrees with solver/replica tables on shared cells.
Patterns (numerical): k_opt decreasing in c and in δ. B, δ ≤ .5: k_opt ≈ (2c)^(−2/3), k* ≈ c^(−2/3) accurate to ~1% at c ≤ 1e-3; fails for patient agents (δ=.99, c=1e-4: 141 vs 292). A, δ=0: k_opt solves (ln k − 1)/k² ≈ c. No δ-corrected closed form yet.
