# Parallel vs. sequential dating

Status: exploratory, 3 December 2026. Target venue: IJCAI 2027 (Kyoto). Nothing here is proved yet; see "How solid is each claim".

## The question

In dating apps (and job applications and other matching markets) a person can search in two ways:

- **Sequentially:** date one person, then another, until committing.
- **In parallel:** date several people at once and eventually commit to one.

Sequential dating wastes less of everyone's time, in the sense that fewer dates are needed per couple formed. Parallel dating is better for the individual: a larger pool to choose from and less calendar time until commitment. The project models this tradeoff and asks how far the equilibrium amount of parallel dating is from the amount that would be best for everyone.

## The model

Two-sided market with equal large populations of men and women. Time is discrete; agents discount with factor δ (patience).

Each period:

1. **Dates.** Every active agent goes on k dates with random partners from the other side. k = 1 is sequential dating, k > 1 is parallel dating. Each date costs c ≥ 0 to each participant.
2. **Values.** Each date reveals how good the match would be. Two versions:
   - **A (common values):** one draw x ~ U[0,1] per pair, received by both if they match.
   - **B (private values):** independent draws for each side, each ~ U[0,1].
3. **Threshold.** A date is acceptable to an agent if its value is at least the agent's threshold r. In equilibrium r = δV, the value of continuing to search.
4. **Fallback.** Couples form as a stable matching on the mutually acceptable dates of that period: if your first choice goes elsewhere you fall back on your next acceptable date, who may already have been taken by someone else. Holding options is free; only dates cost.
5. **Exit.** Matched agents leave with their value and are replaced by fresh agents. Unmatched agents continue next period with new dates.

With p the per-period match probability and G the expected match value per period, the payoff under a symmetric profile is

    V = (G − c·k) / (1 − δ(1 − p)),   with r = δV.

- **Optimal k (k_opt):** the k that maximises V when everyone uses it.
- **Equilibrium k (k\*):** a k such that no single agent gains by using a different number of dates.
- **Inefficiency ratio:** V(k_opt) / V(k\*).

The exact specification used for the computations is `experiments/fallback-solver/SPEC.md`.

## Findings

1. **Free dates: no dilemma.** With c = 0, V rises with k in both versions. Everyone dating in parallel is better for everyone.
2. **Costly dates: over-dating.** With c > 0, k\* ≥ k_opt in every case computed. At the optimum each individual gains by adding a date, so everyone does and all end up worse off. Example (δ = 0.9, c = 0.01): optimum 6, equilibrium 10 in version A; optimum 7, equilibrium 12 in version B.
3. **The externality is the wasted date.** When some agents add a date, the payoff of everyone else falls in every case computed. Dates per couple formed, k/p, rises with k throughout.
4. **The welfare loss is limited.** The inefficiency ratio is 1.002–1.11 on the main grid, tends to 1 as c → 0, and its largest computed value is about 2.1 (version B, δ = 0).
5. **Exclusivity can be a self-enforcing norm.** For some costs both "everyone dates one at a time" and "everyone dates two at a time" are equilibria, and the first is better for everyone (version A, δ = 0.5, c ≈ 0.156: ratio 1.30).
6. **Patient agents should date less in parallel.** k_opt falls as c rises and as δ rises.

### Formulas (large-market limit)

Version A. Let F_k(x) = (1 + (k−2)(1−x))^(−1/(k−2)), with F_2(x) = e^(x−1) and F_1(x) = x (the solution of F′ = F^(k−1), F(1) = 1). Then

    p = 1 − F_k(r)^k,    G = k ∫_r^1 x F_k(x)^(2k−2) dx.

Version B. Let a solve k·a² = 1 − (1 − (1−r)a)^k. With s = 1 − r and z = 1 − s·a,

    p = k·a²,    G = p + s·z^k − (1 − z^(k+1)) / ((k+1)·a).

Large-k behaviour (heuristic):

- Version B, impatient agents: k_opt ≈ (2c)^(−2/3), k\* ≈ c^(−2/3), so k\*/k_opt → 2^(2/3) ≈ 1.59.
- Version A, δ = 0: k_opt solves (ln k − 1)/k² ≈ c; k\*/k_opt grows slowly.
- Neither holds for patient agents (δ = 0.99, c = 0.0001, version B: the formula gives 292, the optimum is 141). A closed form including patience is open.

### Optimal k / equilibrium k

Version A (common values):

| c | δ = 0 | δ = 0.5 | δ = 0.9 | δ = 0.99 |
|---|---|---|---|---|
| 0.1 | 1 / 3 | 1 / 2 | 1 / 1 | 1 / 1 |
| 0.05 | 3 / 6 | 3 / 5 | 2 / 3 | 1 / 1 |
| 0.01 | 11 / 21 | 10 / 17 | 6 / 10 | 3 / 4 |
| 0.001 | 52 / 102 | 46 / 86 | 32 / 53 | 14 / 22 |
| 0.0001 | 204 / 425 | 187 / 371 | 141 / 250 | 73 / 114 |

Version B (private values):

| c | δ = 0 | δ = 0.5 | δ = 0.9 | δ = 0.99 |
|---|---|---|---|---|
| 0.1 | 1 / 3 | 1 / 2 | 1 / 1 | 1 / 1 |
| 0.05 | 1 / 5 | 2 / 5 | 2 / 3 | 1 / 1 |
| 0.01 | 11 / 20 | 11 / 18 | 7 / 12 | 3 / 5 |
| 0.001 | 61 / 98 | 60 / 98 | 47 / 77 | 21 / 34 |
| 0.0001 | 290 / 463 | 290 / 463 | 266 / 431 | 141 / 227 |

Full grid: `experiments/kopt-map/kopt_map.csv`.

## How solid is each claim

All computations were done by AI agents (Claude). No claim has a written proof.

| Claim | Evidence |
|---|---|
| Formulas for p and G | Derived by one agent from a tree argument in the large-market limit; agree with that agent's simulations to about 0.001 and with an independent simulation written from the specification alone to 3–4 decimals |
| 1. V increasing in k at c = 0 | Formula evaluated up to k = 100,000; independent simulation up to k = 32. Not proved |
| 2. k\* ≥ k_opt | All cells of the formula-based grids; independently simulated on 8 cells (same k_opt, k\*, ratio; near-ties at δ = 0.99 only bracketed) |
| Dates per match rising in k | Both implementations |
| 3. Others always lose | One agent's formulas; one cell simulated |
| 4. Ratio → 1 and maximum ≈ 2.1 | One agent only; a bound is conjectured |
| 5. Two Pareto-ranked equilibria | One agent only |
| 6. k_opt map | Computed from the formulas; matches both implementations on shared cells |
| Large-k laws | Heuristic derivation by one agent, checked against the exact formulas |

Known caveats:

- In version A any common threshold above the fixed point with r ≥ δV is also a (weak) equilibrium. All tables use the least picky one.
- Past dates are not carried across periods. Under stationary thresholds no mutually acceptable pair is left unmatched after a stable resolution, so nobody would recall an old date; this was checked by argument and by a simulation with explicit carry-over. It would fail with non-stationary thresholds.
- Deviation gains depend on the fraction ε of deviators at order ε; near the equilibrium the sign can flip for ε = 0.10.
- With no outside option, V can be negative when c·k is large.
- Asymmetric and mixed equilibria in k were not examined.

## An earlier variant that was discarded

The first toy model had one blind proposal per period and no fallback: a couple formed only if two people named each other. That rule, not the economics, produced several striking results: a dilemma even with free dates under private values, a Tullock-contest equivalence under common values, and unbounded inefficiency. None of these survives fallback. Details are in `notes.md` (claims C1–C8).

## Related work

Two literature searches (about 47 searches) found no paper posing this question as a whole. Several of the nearest papers were read only at abstract level, so novelty is not settled.

- **Sarne & Kraus, Artificial Intelligence 2008; Sarne & Arponen, AAMAS 2007.** Closest object: agents in two-sided search choose how many partners to screen in parallel. No planner benchmark, no inefficiency bound, no cap, no discounting. The case where both sides choose is left open. **Sarne & Kraus, AMEC 2004** treats both sides searching in parallel and has not been read (paywalled): the main unread risk.
- **Antler, Bird & Fershtman, "Learning in the Marriage Market: The Economics of Dating".** Welfare analysis of dating with exclusivity assumed.
- **Multiple applications in labor search:** Albrecht, Gautier & Vroman (2006); Galenianos & Kircher (2009); Kircher (2009); Gautier & Holzner (2017). One-sided, with wages. Kircher shows efficiency can be restored with recall.
- **Platform congestion and interviews:** Arnosti, Johari & Kanoria (2021); Kanoria & Saban (2021); Skancke; Manjunath & Morrill (2023); Vohra & Yoder (2024); Halaburda, Piskorski & Yildirim (2018).

Reading depth for each source is recorded in `notes.md`.

## Open questions

1. Prove the formulas for p and G rigorously (local limit of random regular bipartite graphs).
2. Prove V is increasing in k at c = 0, and k\* ≥ k_opt for c > 0.
3. Bound the inefficiency ratio.
4. A formula for k_opt(δ, c) that includes patience.
5. Confirm the two-equilibria result independently.
6. Costly holding: each ongoing partner takes a slot each period.
7. Heterogeneous agents, so that a cap on k has winners and losers.
8. Read Sarne & Kraus (2004).

## Files

- `notes.md`: working record with every claim, its standing and its checks.
- `experiments/fallback-solver/`: formulas (`theory.py`), simulation, tables; `README.md` there has the commands and seeds.
- `experiments/fallback-replica/`: independent simulation written from `SPEC.md` alone.
- `experiments/kopt-map/`: the optimal-k grid (imports `theory.py` from the solver folder).

Each experiment folder was run in a local Python virtual environment (numpy, scipy, numba), which is not included here.
