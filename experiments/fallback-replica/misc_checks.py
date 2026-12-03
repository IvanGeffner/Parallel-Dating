"""Extra checks -> out/misc_*.csv and stdout.
 (a) version B: women-proposing vs men-proposing DA at the equilibrium threshold (same graphs)
 (c) k=1 closed forms vs simulated equilibrium
 (e) fixed point from different starting thresholds
"""
import json, csv, math, sys
import numpy as np
from multiprocessing import Pool
from scipy.optimize import brentq
from core import sim_mp_wp, seed_of
from model import MASTER, key, fixed_point

N = 200000


def load_eq():
    eq = {}
    for line in open("out/eq.jsonl"):
        r = json.loads(line)
        eq[(r["version"], r["delta"], r["c"], r["k"])] = r
    return eq


def wp_job(e):
    d, c, k, r = e["delta"], e["c"], e["k"], e["rm"]
    reps = 10
    rows = []
    for i in range(reps):
        a, b, diff = sim_mp_wp(seed_of(MASTER, 5, *key("B", d, c, k), i), N, k, r, r)
        rows.append([a[0, 0, 0] / N, b[0, 0, 0] / N, (b[0, 0, 1] - a[0, 0, 1]) / N,
                     (b[1, 0, 1] - a[1, 0, 1]) / N, diff / N, (a[0, 0, 1] - a[1, 0, 1]) / N])
    x = np.array(rows); m = x.mean(0); s = x.std(0, ddof=1) / math.sqrt(reps)
    den = 1 - d * (1 - m[0])
    return dict(delta=d, c=c, k=k, r=r, N=N, reps=reps, p_MP=m[0], p_WP=m[1], p_WP_minus_MP=m[1] - m[0],
                dG_men_WP_minus_MP=m[2], dG_men_se=s[2], dG_women_WP_minus_MP=m[3], dG_women_se=s[3],
                dV_men=m[2] / den, dV_women=m[3] / den,
                frac_men_with_different_partner=m[4], frac_se=s[4],
                Gm_minus_Gw_under_MP=m[5], Gm_minus_Gw_se=s[5])


def k1_formula(version, d, c):
    if version == "A":      # edge matches iff x >= r:  p = 1-r, G = (1-r^2)/2
        V = lambda r: ((1 - r * r) / 2 - c) / (1 - d * r)
        P = lambda r: 1 - r
    else:                   # iff both values >= r: p = (1-r)^2, G = (1-r)(1-r^2)/2
        V = lambda r: ((1 - r) * (1 - r * r) / 2 - c) / (1 - d * (1 - (1 - r) ** 2))
        P = lambda r: (1 - r) ** 2
    r = brentq(lambda r: d * V(r) - r, 0.0, 0.999999)
    return r, V(r), P(r)


def fp_job(a):
    v, d, c, k, r0 = a
    sd = [seed_of(MASTER, 6, *key(v, d, c, k), i) for i in range(4)]
    o = fixed_point(v, d, c, k, sd, 100000, (r0, r0), 200, 1e-6)
    return dict(version=v, delta=d, c=c, k=k, r_start=r0, r_end=o["rm"], V=o["vm"], residual=o["res"], iterations=o["its"])


def dump(name, rows):
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    eq = load_eq()
    with Pool(14) as pool:
        es = [e for (v, d, c, k), e in sorted(eq.items()) if v == "B" and k in (1, 2, 4, 8, 12, 16)]
        rows = pool.map(wp_job, es)
        dump("results_wp_vs_mp.csv", rows)
        print("(a) women-proposing minus men-proposing, version B, at equilibrium r")
        for r in rows:
            print(f" d={r['delta']} c={r['c']} k={r['k']:>2}: dp={r['p_WP_minus_MP']:.1e} dG_men={r['dG_men_WP_minus_MP']:+.2e}({r['dG_men_se']:.1e}) "
                  f"dG_women={r['dG_women_WP_minus_MP']:+.2e}({r['dG_women_se']:.1e}) frac men w/ different partner={r['frac_men_with_different_partner']:.2e} "
                  f"Gm-Gw(MP)={r['Gm_minus_Gw_under_MP']:+.1e}({r['Gm_minus_Gw_se']:.1e})")
        print("(c) k=1: simulated equilibrium vs closed form")
        rows = []
        for (v, d, c, k), e in sorted(eq.items()):
            if k == 1:
                r, V, p = k1_formula(v, d, c)
                rows.append(dict(version=v, delta=d, c=c, r_sim=e["rm"], r_se=e["rm_se"], r_formula=r,
                                 V_sim=e["vm"], V_se=e["vm_se"], V_formula=V, z_V=(e["vm"] - V) / e["vm_se"],
                                 p_sim=e["p"], p_se=e["p_se"], p_formula=p, z_p=(e["p"] - p) / e["p_se"]))
                x = rows[-1]
                print(f" {v} d={d} c={c}: r {x['r_sim']:.5f} vs {r:.5f} | V {x['V_sim']:.5f}({x['V_se']:.5f}) vs {V:.5f} z={x['z_V']:+.1f} | "
                      f"p {x['p_sim']:.5f}({x['p_se']:.5f}) vs {p:.5f} z={x['z_p']:+.1f}")
        dump("results_k1_check.csv", rows)
        print("(e) fixed point from different starts (N=100000, 4 reps, common random numbers)")
        jobs = [(v, d, c, k, r0) for v in "AB" for (d, c) in ((0.9, 0.01), (0.5, 0.01), (0.99, 0.001), (0.9, 0.05))
                for k in (1, 4, 12) for r0 in (0.0, 0.45, 0.98)]
        rows = pool.map(fp_job, jobs)
        dump("results_fixed_point_starts.csv", rows)
        for i in range(0, len(rows), 3):
            a = rows[i:i + 3]
            print(f" {a[0]['version']} d={a[0]['delta']} c={a[0]['c']} k={a[0]['k']}: r_end from starts 0/0.45/0.98 = "
                  + ", ".join(f"{x['r_end']:.6f}" for x in a) + f"  (its {[x['iterations'] for x in a]})")
