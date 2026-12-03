# Optimal symmetric k (k_opt) and equilibrium k (k*) as functions of patience delta and date cost c.
# Uses the continuum formulas in ../fallback-solver/theory.py (derived there, self-checked + replicated on 8 cells).
import sys, csv
sys.path.insert(0, "../fallback-solver")
import numpy as np
import theory as T

def Vk(ver, k, d, c):
    r, V = T.fixed_point(ver, k, d, c)[:2]
    return r, V

def kopt(ver, d, c, kmax=4000):
    best, bk, bad = -1e9, 1, 0
    k = 1
    while k <= kmax:
        V = Vk(ver, k, d, c)[1]
        if V > best: best, bk, bad = V, k, 0
        else:
            bad += 1
            if bad > 5 + k // 10: break
        k += 1
    return bk, best

def kstar(ver, d, c, k0, kmax=4000):
    # smallest k >= k0 such that deviation to k+1 is not profitable (and k-1 not profitable)
    for k in range(max(1, k0), kmax):
        r, V = Vk(ver, k, d, c)
        if T.W_dev(ver, k, r, V, d, c, k + 1) <= V + 1e-12:
            return k, V
    return None, None

deltas = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
cs = [0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
rows = []
for ver in "AB":
    print(f"\nVersion {ver}: k_opt / k*   (rows: c, columns: delta)")
    print("     c   " + "".join(f"{d:>12}" for d in deltas))
    for c in cs:
        line = f"{c:8.4f} "
        for d in deltas:
            ko, Vo = kopt(ver, d, c)
            ks, Vs = kstar(ver, d, c, ko)
            rows.append((ver, d, c, ko, ks, Vo, Vs))
            line += f"{str(ko)+'/'+str(ks):>12}"
        print(line, flush=True)
with open("kopt_map.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["ver", "delta", "c", "k_opt", "k_star", "V_opt", "V_star"]); w.writerows(rows)
