"""Threshold-only deviation check: fraction eps=0.02 of agents use r+dr (same k). Writes results_rdev.csv."""
import json, math, csv
from collections import defaultdict
g = defaultdict(list)
for l in open("out/rdev.jsonl"):
    r = json.loads(l); g[(r["version"], r["delta"], r["c"], r["k"], r["drm"])].append(r)
rows = []
for kk in sorted(g):
    rs = g[kk]; n = sum(r["reps"] for r in rs)
    W = sum(r["reps"] * r["W_dev"] for r in rs) / n
    se = math.sqrt(sum((r["reps"] * r["W_dev_se"]) ** 2 for r in rs)) / n
    p = sum(r["reps"] * r["p_dev"] for r in rs) / n
    V, Vse = rs[0]["V"], rs[0]["V_se"]
    gse = math.hypot(se, (1 - kk[1] * (1 - p)) * Vse)
    rows.append(dict(version=kk[0], delta=kk[1], c=kk[2], k=kk[3], dr=kk[4], eps=0.02, reps=n, gain=W - V, gain_se=gse))
    print(f"{kk[0]} d={kk[1]} c={kk[2]} k={kk[3]:>2} dr={kk[4]:+.2f}: W(r+dr) - V = {W-V:+.6f} +- {gse:.6f}")
with open("results_rdev.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
