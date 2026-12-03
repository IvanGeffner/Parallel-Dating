"""Simulation of the symmetric profile (k, r), versions A and B, at the fixed-point
thresholds r*(delta, c, k) (computed from the derived formulas) and on a coarse r grid.
Writes out/sim_symmetric_{A,B}.csv with simulated p, G (+ standard errors over
independent replications) next to the derived values.

usage: python verify_symmetric.py A|B
"""
import sys, time, csv, os
import numpy as np
from multiprocessing import Pool
import theory as T
import sim

KS = [1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 32]
DELTAS = [0.5, 0.9, 0.99]
CS = [0.0, 0.001, 0.01, 0.05]
RGRID = [0.0, 0.5]
N_A, REPS_A = 200_000, 20
N_B, REPS_B = 100_000, 10
SEED = 20261203


def rlist(ver, k):
    out = [("grid", None, None, r) for r in RGRID]
    for d in DELTAS:
        for c in CS:
            out.append(("fp", d, c, T.fixed_point(ver, k, d, c)[0]))
    return out


def run_A(k):
    rs = rlist("A", k)
    N = N_A
    acc = np.zeros((REPS_A, len(rs), 2))
    deg = np.full(N, k, dtype=np.int64)
    zero = np.zeros(N)
    for rep in range(REPS_A):
        rng = np.random.default_rng([SEED, 1, k, rep])
        m, w = sim.make_graph(rng, deg, deg)
        x = rng.random(len(m))
        # one greedy run with r=0 gives the outcome for every r: an agent is matched
        # under threshold r iff its r=0 match value is >= r (greedy is nested in r).
        vm, vw = sim.greedy_A(m, w, x, zero, zero)
        v = np.concatenate([vm, vw])
        for j, (_, _, _, r) in enumerate(rs):
            ok = v >= r
            acc[rep, j] = ok.mean(), (v * ok).mean()
    return k, rs, acc


def run_B(k):
    rs = rlist("B", k)
    N = N_B
    acc = np.zeros((REPS_B, len(rs), 8))
    deg = np.full(N, k, dtype=np.int64)
    for rep in range(REPS_B):
        rng = np.random.default_rng([SEED, 2, k, rep])
        m, w = sim.make_graph(rng, deg, deg)
        xm = rng.random(len(m))
        xw = rng.random(len(m))
        for j, (_, _, _, r) in enumerate(rs):
            thr = np.full(N, r)
            eM, eW = sim.da_B(m, w, xm, xw, thr, thr, "M")
            fM, fW = sim.da_B(m, w, xm, xw, thr, thr, "W")
            blk, both = sim.count_blocking_B(m, w, xm, xw, thr, thr, eM, eW)
            gm = np.where(eM >= 0, xm[np.maximum(eM, 0)], 0.0)
            gw = np.where(eW >= 0, xw[np.maximum(eW, 0)], 0.0)
            gm2 = np.where(fM >= 0, xm[np.maximum(fM, 0)], 0.0)
            gw2 = np.where(fW >= 0, xw[np.maximum(fW, 0)], 0.0)
            acc[rep, j] = ((eM >= 0).mean(), gm.mean(), gw.mean(),
                           (eM != fM).mean(),            # share of men with a different partner
                           gm.mean() - gm2.mean(),       # men's gain from proposing
                           gw2.mean() - gw.mean(),       # women's gain from proposing
                           blk, both)
    return k, rs, acc


if __name__ == "__main__":
    ver = sys.argv[1]
    t0 = time.time()
    os.makedirs("out", exist_ok=True)
    with Pool(11) as pool:
        res = pool.map(run_A if ver == "A" else run_B, KS)
    rows = []
    for k, rs, acc in res:
        R = acc.shape[0]
        mean = acc.mean(0)
        se = acc.std(0, ddof=1) / np.sqrt(R)
        for j, (kind, d, c, r) in enumerate(rs):
            p_th, G_th = (float(z) for z in T.PG[ver](k, r))
            row = dict(version=ver, k=k, kind=kind, delta=d, c=c, r=r, p_derived=p_th, G_derived=G_th)
            if ver == "A":
                row.update(p_sim=mean[j, 0], p_se=se[j, 0], G_sim=mean[j, 1], G_se=se[j, 1])
            else:
                # G: average of the two sides (men-proposing DA); sides reported separately too
                gboth = acc[:, j, 1:3].mean(1)
                row.update(p_sim=mean[j, 0], p_se=se[j, 0], G_sim=gboth.mean(),
                           G_se=gboth.std(ddof=1) / np.sqrt(R),
                           G_men=mean[j, 1], G_men_se=se[j, 1], G_women=mean[j, 2], G_women_se=se[j, 2],
                           share_men_diff_partner_MvsW=mean[j, 3], share_diff_se=se[j, 3],
                           men_gain_from_proposing=mean[j, 4], men_gain_se=se[j, 4],
                           women_gain_from_proposing=mean[j, 5], women_gain_se=se[j, 5],
                           blocking_pairs_total=acc[:, j, 6].sum(),
                           live_pairs_both_unmatched_total=acc[:, j, 7].sum())
            if kind == "fp":
                V = lambda p, G: (G - c * k) / (1 - d * (1 - p))
                row["V_derived"] = V(p_th, G_th)
                row["V_sim"] = V(row["p_sim"], row["G_sim"])
                # delta-method s.e. ignoring the (positive) p-G covariance => conservative-ish
                den = 1 - d * (1 - row["p_sim"])
                row["V_se"] = np.hypot(row["G_se"] / den, row["V_sim"] * d * row["p_se"] / den)
            row["z_p"] = (row["p_sim"] - p_th) / row["p_se"] if row["p_se"] > 0 else 0.0
            row["z_G"] = (row["G_sim"] - G_th) / row["G_se"] if row["G_se"] > 0 else 0.0
            rows.append(row)
    keys = []
    for r_ in rows:
        for kk in r_:
            if kk not in keys:
                keys.append(kk)
    with open(f"out/sim_symmetric_{ver}.csv", "w", newline="") as f:
        wri = csv.DictWriter(f, keys)
        wri.writeheader()
        wri.writerows(rows)
    zp = np.array([r_["z_p"] for r_ in rows])
    zG = np.array([r_["z_G"] for r_ in rows])
    print(f"version {ver}: {len(rows)} (k,r) cells; N={N_A if ver=='A' else N_B}, reps={REPS_A if ver=='A' else REPS_B}")
    print("max |p_sim-p_derived| = %.2e, max |G_sim-G_derived| = %.2e" % (
        max(abs(r_["p_sim"] - r_["p_derived"]) for r_ in rows),
        max(abs(r_["G_sim"] - r_["G_derived"]) for r_ in rows)))
    print("max s.e.: p %.2e  G %.2e" % (max(r_["p_se"] for r_ in rows), max(r_["G_se"] for r_ in rows)))
    print("z-scores p: mean %.2f rms %.2f max|z| %.2f ; G: mean %.2f rms %.2f max|z| %.2f" % (
        zp.mean(), np.sqrt((zp ** 2).mean()), abs(zp).max(), zG.mean(), np.sqrt((zG ** 2).mean()), abs(zG).max()))
    if ver == "B":
        print("blocking pairs (total over all runs):", sum(r_["blocking_pairs_total"] for r_ in rows),
              " live pairs with both unmatched:", sum(r_["live_pairs_both_unmatched_total"] for r_ in rows))
        print("max share of men whose partner differs M- vs W-proposing: %.2e" % max(r_["share_men_diff_partner_MvsW"] for r_ in rows))
        print("max men's gain from proposing: %.2e ; max women's: %.2e" % (
            max(r_["men_gain_from_proposing"] for r_ in rows), max(r_["women_gain_from_proposing"] for r_ in rows)))
    print("time %.0fs" % (time.time() - t0))
