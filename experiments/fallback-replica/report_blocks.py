"""Compact side-by-side tables (A | B) for the report + eps-sensitivity statistics."""
import csv, math
rows = list(csv.DictReader(open("results_main.csv")))
R = {(r["version"], float(r["delta"]), float(r["c"]), int(r["k"])): r for r in rows}
f = lambda x, n=4: "   .   " if x == "" else f"{float(x):+.{n}f}"
for (d, c) in ((0.9, 0.0), (0.9, 0.01), (0.9, 0.05), (0.5, 0.0), (0.5, 0.01), (0.99, 0.0), (0.99, 0.001)):
    print(f"\ndelta={d}, c={c}   (r = delta*V)\n k |   A: V      p      D    g(k+1)   g(k-1)  |   B: V      p      D    g(k+1)   g(k-1)")
    ks = sorted({k for (v, dd, cc, k) in R if (dd, cc) == (d, c)})
    for k in ks:
        s = f"{k:>2} |"
        for v in "AB":
            r = R.get((v, d, c, k))
            if r is None:
                s += "      .        .      .       .        .     |"; continue
            n = 5 if d == 0.99 else 4
            s += f" {float(r['V']):.5f} {float(r['p']):.4f} {float(r['D']):6.2f} {f(r['gain_up'], n)} {f(r['gain_down'], n)} |"
        print(s)
# eps sensitivity
dev = list(csv.DictReader(open("results_deviations.csv")))
D = {(r["version"], r["delta"], r["c"], r["k"], r["kprime"], r["estimator"]): r for r in dev}
for a, b in (("P005", "P02"), ("U02", "U10"), ("P02", "U02"), ("P005", "U02")):
    z = []; dif = []; rel = []
    for kk, r in D.items():
        if kk[5] == a and kk[:5] + (b,) in D:
            q = D[kk[:5] + (b,)]
            dd = float(q["gain"]) - float(r["gain"]); se = math.hypot(float(q["gain_se"]), float(r["gain_se"]))
            z.append(dd / se); dif.append(dd)
            if abs(float(r["gain"])) > 10 * float(r["gain_se"]): rel.append(float(q["gain"]) / float(r["gain"]))
    if z:
        print(f"{b} minus {a}: n={len(z)}, mean z={sum(z)/len(z):+.2f}, rms z={math.sqrt(sum(x*x for x in z)/len(z)):.2f}, "
              f"mean |diff|={sum(abs(x) for x in dif)/len(dif):.6f}, max |diff|={max(abs(x) for x in dif):.6f}"
              + (f", median ratio {b}/{a} (where |gain|>10se, n={len(rel)}) = {sorted(rel)[len(rel)//2]:.3f}" if rel else ""))
