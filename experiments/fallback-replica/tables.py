"""Compile out/eq.jsonl, out/dev.jsonl (unpaired deviations) and out/paired.jsonl (paired
deviations) into results_main.csv, results_deviations.csv, results_summary.csv.
usage: tables.py [--md]      (--md prints markdown tables)

Estimators of the deviation gain  W(k'|k) - V(k):
  P005 / P02 : paired (common random numbers) estimator, eps = 0.005 / 0.02
  U02  / U10 : unpaired estimator W_dev - V_hat, eps = 0.02 / 0.10
"best" = P005 if available, else P02, else U02.   Everything is simulated, except
k' = 0 (W = U = delta V, derived).  Sign calls use |gain| > 2 s.e.
"""
import json, csv, sys, math
from collections import defaultdict

ZSIG = 2.0
PREF = ["P005", "P02", "U02"]


def load():
    eq = {}
    for line in open("out/eq.jsonl"):
        r = json.loads(line)
        eq[(r["version"], r["delta"], r["c"], r["k"])] = r
    est = {}          # (v,d,c,k,kdev,label) -> dict(gain, se, reps)
    # ---- unpaired
    raw = {}
    for line in open("out/dev.jsonl"):
        r = json.loads(line)
        if r["drm"] != 0.0 or r["kdev"] == r["k"]:
            continue
        kk = (r["version"], r["delta"], r["c"], r["k"], r["kdev"], r["eps"], r["tag"])
        if kk not in raw or raw[kk]["reps"] < r["reps"]:      # same tag = same seeds: keep longest
            raw[kk] = r
    grp = defaultdict(list)
    for kk, r in raw.items():
        grp[kk[:-1]].append(r)
    for kk, rs in grp.items():
        lab = {0.02: "U02", 0.1: "U10"}.get(kk[5])
        if lab is None:
            continue
        n = sum(r["reps"] for r in rs)
        W = sum(r["reps"] * r["W_dev"] for r in rs) / n
        se = math.sqrt(sum((r["reps"] * r["W_dev_se"]) ** 2 for r in rs)) / n
        p = sum(r["reps"] * r["p_dev"] for r in rs) / n
        e = eq[kk[:4]]
        # W = -c k' + G' + (1-p') delta V  =>  d(gain)/dV = delta (1-p') - 1
        gse = math.hypot(se, (1 - kk[1] * (1 - p)) * e["vm_se"])
        est[kk[:5] + (lab,)] = dict(gain=W - e["vm"], se=gse, reps=n, eps=kk[5], estimator="unpaired")
    # ---- paired
    acc = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0.0])
    seen = set()
    try:
        lines = open("out/paired.jsonl").readlines()
    except FileNotFoundError:
        lines = []
    for line in lines:
        r = json.loads(line)
        kk = (r["version"], r["delta"], r["c"], r["k"], r["kdev"], r["eps"])
        if kk + (r["tag"],) in seen:
            continue
        seen.add(kk + (r["tag"],))
        a = acc[kk]
        a[0] += r["reps"]; a[1] += r["sum_gain"]; a[2] += r["sumsq_gain"]
        a[3] += r["sum_wbase_minus_V"]; a[4] += r["sumsq_wbase_minus_V"]
    for kk, (n, s, ss, w, ww) in acc.items():
        lab = {0.005: "P005", 0.02: "P02"}.get(kk[5])
        if lab is None:
            continue
        m = s / n
        wm = w / n
        est[kk[:5] + (lab,)] = dict(gain=m, se=math.sqrt(max(ss / n - m * m, 0) / (n - 1)), reps=n, eps=kk[5],
                                    estimator="paired", wbase_minus_V=wm,
                                    wbase_se=math.sqrt(max(ww / n - wm * wm, 0) / (n - 1)))
    return eq, est


def best(est, v, d, c, k, kd, eq):
    if kd == 0:
        e = eq[(v, d, c, k)]
        return dict(gain=-(1 - d) * e["vm"], se=(1 - d) * e["vm_se"], reps=0, eps=0.0), "derived"
    for lab in PREF:
        x = est.get((v, d, c, k, kd, lab))
        if x:
            return x, lab
    return None, ""


def sign(g, se):
    return "+" if g > ZSIG * se else ("-" if g < -ZSIG * se else "0")


def main():
    eq, est = load()
    cells = sorted({k[:3] for k in eq})
    scanned = defaultdict(set)
    for (v, d, c, k, kd, lab) in est:
        if lab in PREF:
            scanned[(v, d, c, k)].add(kd)
    # ---------- classification of each k
    status = {}
    for (v, d, c, k), e in eq.items():
        kds = sorted(scanned[(v, d, c, k)] | {0})
        items = [(kd,) + best(est, v, d, c, k, kd, eq) for kd in kds]
        if not scanned[(v, d, c, k)]:
            status[(v, d, c, k)] = ("untested", None, 0)
            continue
        sg = [sign(x["gain"], x["se"]) for _, x, _ in items]
        top = max(items, key=lambda it: it[1]["gain"] / it[1]["se"])
        full = (k + 1 in kds) and (k - 1 in kds)
        if any(q == "+" for q in sg):
            st = "no"
        elif all(q == "-" for q in sg) and full:
            st = "yes"
        else:
            st = "unresolved"
        status[(v, d, c, k)] = (st, top, len(kds) - 1)
    # ---------- main table
    rows = []
    for (v, d, c, k), e in sorted(eq.items()):
        st, top, nk = status[(v, d, c, k)]
        row = dict(version=v, delta=d, c=c, k=k, label="simulated", N=e["N"], batches=e["nbatch"],
                   reps_per_batch=e["reps"], r=e["rm"], r_se=e["rm_se"], V=e["vm"], V_se=e["vm_se"],
                   p=e["p"], p_se=e["p_se"], D=e["D"], D_se=e["D_se"], G=0.5 * (e["gm"] + e["gw"]),
                   Gm_minus_Gw=e["gm_minus_gw"], Gm_minus_Gw_se=e["gm_minus_gw_se"],
                   fixed_point_residual=e["max_res"])
        for kd, nm in ((k + 1, "up"), (k - 1, "down")):
            x, lab = best(est, v, d, c, k, kd, eq)
            row[f"gain_{nm}"] = x["gain"] if x else ""
            row[f"gain_{nm}_se"] = x["se"] if x else ""
            row[f"gain_{nm}_source"] = lab
        row["symmetric_equilibrium_k"] = st
        row["n_kprime_scanned"] = nk
        row["most_profitable_kprime"] = (f"k'={top[0]}: {top[1]['gain']:+.6f} +- {top[1]['se']:.6f} [{top[2]}]" if top else "")
        for lab in ("P005", "P02", "U02", "U10"):
            for kd, nm in ((k + 1, "up"), (k - 1, "down")):
                x = est.get((v, d, c, k, kd, lab))
                row[f"gain_{nm}_{lab}"] = x["gain"] if x else ""
                row[f"gain_{nm}_{lab}_se"] = x["se"] if x else ""
                row[f"gain_{nm}_{lab}_reps"] = x["reps"] if x else ""
        rows.append(row)
    with open("results_main.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    # ---------- all deviations
    drows = []
    for (v, d, c, k, kd, lab), x in sorted(est.items()):
        drows.append(dict(version=v, delta=d, c=c, k=k, kprime=kd, estimator=lab, eps=x["eps"], reps=x["reps"],
                          N=200000, gain=x["gain"], gain_se=x["se"], sign=sign(x["gain"], x["se"]),
                          paired_Wbase_minus_V=x.get("wbase_minus_V", ""), paired_Wbase_se=x.get("wbase_se", "")))
    with open("results_deviations.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(drows[0].keys())); w.writeheader(); w.writerows(drows)
    # ---------- summary
    srows = []
    for (v, d, c) in cells:
        ks = sorted(k for (a, b, cc, k) in eq if (a, b, cc) == (v, d, c))
        V = {k: eq[(v, d, c, k)]["vm"] for k in ks}
        S = {k: eq[(v, d, c, k)]["vm_se"] for k in ks}
        kopt = max(ks, key=lambda k: V[k])
        tied = [k for k in ks if V[kopt] - V[k] <= ZSIG * math.hypot(S[k], S[kopt])]
        kstar = [k for k in ks if status[(v, d, c, k)][0] == "yes"]
        unres = [k for k in ks if status[(v, d, c, k)][0] == "unresolved"]
        row = dict(version=v, delta=d, c=c,
                   k_grid=f"{ks[0]}..{ks[-1]}" + ("" if len(ks) == ks[-1] - ks[0] + 1 else " (gaps above 16)"),
                   k_opt=kopt, V_kopt=V[kopt], V_kopt_se=S[kopt],
                   k_opt_candidates_within_2se=" ".join(map(str, tied)),
                   kopt_at_grid_edge=(kopt == ks[-1]),
                   k_star=" ".join(map(str, kstar)), k_unresolved=" ".join(map(str, unres)),
                   k_untested=" ".join(str(k) for k in ks if status[(v, d, c, k)][0] == "untested"))
        det = ""
        for k in kstar + unres:
            st, top, nk = status[(v, d, c, k)]
            kds = sorted(scanned[(v, d, c, k)])
            det += (f"k={k} [{st}]: k' scanned {kds[0]}..{kds[-1]} ({nk} values); weakest rejection (largest gain/se): "
                    f"k'={top[0]}: {top[1]['gain']:+.6f} +- {top[1]['se']:.6f} [{top[2]}]. ")
        row["detail"] = det
        for i, ksx in enumerate((kstar + unres)[:4]):
            ratio = V[kopt] / V[ksx]
            rse = ratio * math.hypot(S[kopt] / V[kopt], S[ksx] / V[ksx]) if ksx != kopt else 0.0
            row[f"cand{i+1}_k"] = ksx; row[f"cand{i+1}_status"] = status[(v, d, c, ksx)][0]
            row[f"cand{i+1}_V"] = V[ksx]; row[f"cand{i+1}_V_se"] = S[ksx]
            row[f"cand{i+1}_ratio_Vopt_over_V"] = ratio; row[f"cand{i+1}_ratio_se"] = rse
        srows.append(row)
    keys = []
    for r in srows:
        keys += [k for k in r if k not in keys]
    with open("results_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(srows)
    # ---------- paired control-variate diagnostic
    zs = [x["wbase_minus_V"] / math.hypot(x["wbase_se"], eq[k[:4]]["vm_se"]) for k, x in est.items() if "wbase_minus_V" in x]
    if zs:
        print(f"paired base check: {len(zs)} estimates of W_base - V, mean z = {sum(zs)/len(zs):+.2f}, "
              f"rms z = {math.sqrt(sum(z*z for z in zs)/len(zs)):.2f}")
    for r in srows:
        print(f"{r['version']} d={r['delta']} c={r['c']}: grid {r['k_grid']}; k_opt={r['k_opt']} (within 2se: {r['k_opt_candidates_within_2se']}"
              f"{', AT GRID EDGE' if r['kopt_at_grid_edge'] else ''}); k*={r['k_star'] or '-'}; unresolved={r['k_unresolved'] or '-'}; "
              + "; ".join(f"V(kopt)/V({r[f'cand{i}_k']})={r[f'cand{i}_ratio_Vopt_over_V']:.5f}+-{r[f'cand{i}_ratio_se']:.5f}"
                          for i in range(1, 5) if f"cand{i}_k" in r))
        if r["detail"]:
            print("     ", r["detail"])
    if "--md" in sys.argv:
        f5 = lambda a, n=5: "" if a == "" else f"{a:+.{n}f}"
        for (v, d, c) in cells:
            print(f"\n**Version {v}, delta={d}, c={c}**\n\n| k | r | V (se) | p | D | gain k+1 (se) | gain k-1 (se) | src | eq? |\n|---|---|---|---|---|---|---|---|---|")
            for row in rows:
                if (row["version"], row["delta"], row["c"]) == (v, d, c):
                    print(f"| {row['k']} | {row['r']:.4f} | {row['V']:.5f} ({row['V_se']*1e5:.0f}e-5) | {row['p']:.4f} | {row['D']:.2f} | "
                          f"{f5(row['gain_up'])} ({row['gain_up_se']:.5f}) | {f5(row['gain_down'])} ({row['gain_down_se']:.5f}) | "
                          f"{row['gain_up_source']}/{row['gain_down_source']} | {row['symmetric_equilibrium_k']} |")


if __name__ == "__main__":
    main()
