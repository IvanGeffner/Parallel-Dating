"""Tables requested in SPEC.md, computed from the DERIVED continuum formulas
(theory.py).  Writes out/tables_full.csv, out/summary.csv, out/externality.csv,
out/scan_c.csv, out/monotone_c0.csv and out/tables.md.

usage: python tables.py
"""
import csv, os, time
import numpy as np
import theory as T

DELTAS = [0.5, 0.9, 0.99]
CS = [0.0, 0.001, 0.01, 0.05]
EPS_EQ = 1e-12


def profile(ver, delta, c, kmax_hard=4000, stop_run=40, kmin=60):
    """Rows for k = 1..K where K is chosen adaptively (c>0): stop after V has been falling
    and the gain to k+1 has been negative for `stop_run` consecutive k."""
    rows = []
    run = 0
    k = 1
    while k <= kmax_hard:
        r, V, p, G = T.fixed_point(ver, k, delta, c)
        kp = np.arange(0, 3 * k + 40)
        W = T.W_dev(ver, k, r, V, delta, c, kp)
        br = int(np.argmax(W))
        row = dict(version=ver, delta=delta, c=c, k=k, r=r, V=V, p=p, G=G, D=k / p,
                   gain_up=float(W[k + 1] - V), gain_down=float(W[k - 1] - V),
                   best_response=br, best_gain=float(W[br] - V),
                   is_eq=bool(W[br] - V <= EPS_EQ), W_self_err=float(W[k] - V))
        rows.append(row)
        if c > 0:
            falling = len(rows) > 1 and V < rows[-2]["V"]
            run = run + 1 if (row["gain_up"] < 0 and falling) else 0
            if run >= stop_run and k >= kmin:
                break
        elif k >= 200:
            break
        k += 1
    return rows


def summarize(rows):
    ver, delta, c = rows[0]["version"], rows[0]["delta"], rows[0]["c"]
    V = np.array([r["V"] for r in rows])
    s = dict(version=ver, delta=delta, c=c, K_computed=len(rows))
    if c == 0:
        s.update(k_opt="none (V increasing on grid; sup=1 as k->inf)", V_opt=1.0,
                 k_star="none (gain_up>0 for all k)", V_star="", ratio="",
                 gain_up_at_kopt="", n_eq=0, V_monotone=bool(np.all(np.diff(V) > 0)))
        return s
    ko = int(np.argmax(V)) + 1
    eq = [r["k"] for r in rows if r["is_eq"]]
    s.update(k_opt=ko, V_opt=V[ko - 1], k_star=";".join(map(str, eq)) if eq else "NONE",
             V_star=";".join("%.6f" % V[k - 1] for k in eq),
             ratio=";".join("%.5f" % (V[ko - 1] / V[k - 1]) for k in eq),
             gain_up_at_kopt=rows[ko - 1]["gain_up"], n_eq=len(eq),
             V_single_peaked=bool(np.all(np.diff(V[:ko]) > 0) and np.all(np.diff(V[ko - 1:]) < 0)))
    return s


def write_csv(path, rows):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    t0 = time.time()
    os.makedirs("out", exist_ok=True)
    full, summ = [], []
    md = ["# Fallback model: tables from the derived continuum formulas\n",
          "All numbers below are DERIVED (closed forms in theory.py; formulas self-checked against "
          "simulation, see out/sim_*.csv).  gain_up = W(k+1|k)-V(k), gain_down = W(k-1|k)-V(k).  "
          "`eq` marks k with no profitable deviation to any k' in 0..3k+39.\n"]
    for ver in "AB":
        for d in DELTAS:
            for c in CS:
                rows = profile(ver, d, c)
                s = summarize(rows)
                full += rows
                summ.append(s)
                md.append(f"\n## Version {ver}, delta={d}, c={c}\n")
                md.append(f"k_opt = {s['k_opt']}, k* = {s['k_star']}, V(k_opt) = {s['V_opt']}, "
                          f"V(k*) = {s['V_star']}, ratio V(k_opt)/V(k*) = {s['ratio']}\n")
                md.append("| k | r | V | p | D=k/p | gain_up | gain_down | best response | eq |")
                md.append("|---|---|---|---|---|---|---|---|---|")
                show = set(range(1, 13)) | {16, 24, 32, 48, 64, 100, 150, 200}
                if c > 0:
                    show |= {s["k_opt"]} | {r["k"] for r in rows if r["is_eq"]}
                for r in rows:
                    if r["k"] in show:
                        md.append("| %d | %.5f | %.5f | %.5f | %.4f | %+.6f | %+.6f | %d | %s |" % (
                            r["k"], r["r"], r["V"], r["p"], r["D"], r["gain_up"], r["gain_down"],
                            r["best_response"], "eq" if r["is_eq"] else ""))
    write_csv("out/tables_full.csv", full)
    write_csv("out/summary.csv", summ)
    print("=== summary (derived) ===")
    for s in summ:
        print(s)

    # ---- Q1: monotonicity of V(k) at c=0 on a long grid
    mono = []
    for ver in "AB":
        for d in [0.0, 0.1, 0.5, 0.9, 0.99, 0.999, 0.9999]:
            ks = list(range(1, 400)) + [int(x) for x in np.unique(np.round(np.logspace(np.log10(400), 5, 120)))]
            V = np.array([T.fixed_point(ver, k, d, 0.0)[1] for k in ks])
            p = np.array([T.fixed_point(ver, k, d, 0.0)[2] for k in ks])
            mono.append(dict(version=ver, delta=d, kmax=ks[-1], V_strictly_increasing=bool(np.all(np.diff(V) > 0)),
                             p_strictly_increasing=bool(np.all(np.diff(p) > 0)),
                             min_increment=float(np.diff(V).min()), V1=V[0], V2=V[1], V_kmax=V[-1],
                             D_increasing=bool(np.all(np.diff(np.array(ks) / p) > 0))))
    write_csv("out/monotone_c0.csv", mono)
    print("=== c=0 monotonicity (derived formula, numerical check) ===")
    for m in mono:
        print(m)

    # ---- Q3: externality table
    ext = []
    for ver in "AB":
        for d in DELTAS:
            for c in [0.0, 0.01]:
                for k in [1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128]:
                    e = T.externality(ver, k, d, c)
                    r, V, p, G = T.fixed_point(ver, k, d, c)
                    V1 = T.fixed_point(ver, k + 1, d, c)[1]
                    ext.append(dict(version=ver, delta=d, c=c, k=k, r=e["r"], V=e["V"],
                                    g_gross_private_gain=e["g"],
                                    recipient_gain_gross=e["g"],
                                    bystander_loss_per_date_2ell=2 * e["ell"],
                                    ell=e["ell"], dp_reg_deps=e["dp_reg"], dG_reg_deps=e["dG_reg"],
                                    net_externality_per_date_gross=e["g"] - 2 * e["ell"],
                                    social_minus_private_incl_c=e["g"] - c - 2 * e["ell"],
                                    stealing_share=2 * e["ell"] / e["g"],
                                    dV_actual=V1 - V,
                                    private_gain_net=e["g"] - c))
    write_csv("out/externality.csv", ext)

    # ---- Q2/Q5: scan over c
    scan = []
    cgrid = np.unique(np.round(np.logspace(np.log10(3e-4), np.log10(0.45), 70), 6))
    for ver in "AB":
        for d in [0.5, 0.9, 0.99]:
            for c in cgrid:
                rows = profile(ver, d, float(c))
                s = summarize(rows)
                V = np.array([r["V"] for r in rows])
                eq = [r["k"] for r in rows if r["is_eq"]]
                ko = s["k_opt"]
                scan.append(dict(version=ver, delta=d, c=float(c), k_opt=ko, V_opt=s["V_opt"],
                                 k_star_all=s["k_star"], n_eq=len(eq),
                                 k_star_min=min(eq) if eq else "", k_star_max=max(eq) if eq else "",
                                 ratio_worst=(V[ko - 1] / min(V[k - 1] for k in eq)) if eq else "",
                                 ratio_best=(V[ko - 1] / max(V[k - 1] for k in eq)) if eq else "",
                                 gain_up_at_kopt=s["gain_up_at_kopt"], V_single_peaked=s["V_single_peaked"]))
    write_csv("out/scan_c.csv", scan)
    print("=== scan over c: existence / ratio ===")
    for ver in "AB":
        for d in [0.5, 0.9, 0.99]:
            S = [x for x in scan if x["version"] == ver and x["delta"] == d]
            none = [x["c"] for x in S if x["n_eq"] == 0]
            multi = [x["c"] for x in S if x["n_eq"] > 1]
            rw = [(x["ratio_worst"], x["c"]) for x in S if x["n_eq"] > 0]
            under = [x["c"] for x in S if x["n_eq"] > 0 and x["k_star_min"] < x["k_opt"]]
            over = [x["c"] for x in S if x["n_eq"] > 0 and x["k_star_max"] > x["k_opt"]]
            print(ver, d, "no-eq c:", none, "| multi-eq #:", len(multi), "| max ratio (ratio,c):", max(rw),
                  "| #c with k*<k_opt:", len(under), under[:5], "| #c with k*>k_opt:", len(over),
                  "| gain_up at k_opt >0 for #c:", sum(x["gain_up_at_kopt"] > 0 for x in S), "of", len(S))
    with open("out/tables.md", "w") as f:
        f.write("\n".join(md) + "\n")
    print("time %.0fs" % (time.time() - t0))
