# Fallback model — specification

Two-sided market, equal large populations of men and women (continuum limit; simulate with N per side large). Discrete periods, discount factor δ.

Each period:
1. Meetings. Every active agent goes on k dates with partners drawn uniformly at random from the other side: a fresh random bipartite graph in which every agent has degree k (configuration model; symmetric profile). Each date costs c >= 0 to each of its two participants. k = 1 is "sequential dating", k > 1 "parallel dating".
2. Values. Each date (edge) reveals values.
   Version A (common): one draw x ~ U[0,1] per edge, received by both if they match.
   Version B (private): independent draws x_m, x_w ~ U[0,1] per edge; each side gets its own.
3. Acceptability. Each agent has a threshold r. An edge is live iff each endpoint's value on it is >= that endpoint's threshold.
4. Resolution with fallback. A stable matching forms on the live graph, each agent ranking live edges by own value: an agent rejected by the first choice falls back on the next live choice, who may meanwhile have been taken by someone else. Holding options is free.
   Version A: the stable matching is unique = greedy in decreasing x.
   Version B: men-proposing deferred acceptance (also report how much women-proposing differs).
5. Exit. Matched agents leave with their value and are replaced by fresh clones. Unmatched agents continue to the next period with fresh dates. (No carry-over of past dates: after a stable resolution no mutually acceptable pair is left with both unmatched, so under stationary thresholds past dates are never recalled. Check this argument and say if it is wrong.)

Payoff under a symmetric profile (k, r): p = per-period match probability, G = E[value * 1{matched}] per period. V = (G - c k) / (1 - δ (1 - p)).
Equilibrium threshold: r = δ V (fixed point). Check by simulation that deviating in r alone is not profitable (at least locally).
Dates per match formed: D = k / p.

Deviation in k: a small fraction ε of agents on both sides use k' dates (others k), same threshold r, continuation value U = δ V(k). W(k'|k) = -c k' + G' + (1 - p') U. Symmetric equilibrium k*: no k' with W(k'|k*) > V(k*). Welfare optimum k_opt = argmax_k V(k) with r at its fixed point. Inefficiency ratio = V(k_opt)/V(k*).

Report, for δ in {0.5, 0.9, 0.99} and c in {0, 0.001, 0.01, 0.05}, versions A and B, k = 1..K (K large enough to see the pattern): r, V, p, D, deviation gains to k+1 and k-1, k_opt, k*, ratio. State Monte Carlo standard errors. Label every number: derived / simulated (feasible value) / conjectured.
