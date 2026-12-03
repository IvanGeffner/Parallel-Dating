"""Extra derived computations (no simulation):
  out/externality_decomp.csv : bystander loss split into direct (my date has one more
        competing option) and indirect (feedback through everybody else's availability)
  out/ratio_scan.csv         : sup over c of V(k_opt)/V(k*) for several delta
  out/asymptotics.csv        : exact k_opt, k* against the large-k approximations
usage: python extras.py
"""
import numpy as np, csv, time
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import theory as T
from tables import profile, summarize, write_csv


def reg_payoff_direct(ver, k, eps, r, U):
    """Payoff (gross of c) of a k-agent when a share eps has k+1 dates but the
    availability of everybody's partners-of-partners is frozen at the eps=0 value."""
    kp = k + 1
    w = eps * kp / ((1 - eps) * k + eps * kp)
    if ver == "A":
        def rhs(t, y):
            x = 1 - t
            F = T.F_A(x, k)
            beta = (1 - w) * F ** (k - 1) + w * F ** (kp - 1)
            return [-beta, x * y[0] ** (k - 1) * beta]
        sol = solve_ivp(rhs, [0, 1 - r], [1.0, 0.0], rtol=1e-12, atol=1e-14, method="DOP853")
        P, J = sol.y[:, -1]
        return k * J + P ** k * U
    s = 1 - r
    a0 = T.a_B(k, r)
    phi = lambda a, d: (1 - (1 - s * a) ** d) / (d * a)
    a = (1 - w) * phi(a0, k) + w * phi(a0, kp)
    z = 1 - s * a
    p = 1 - z ** k
    G = p + s * z ** k - (1 - z ** (k + 1)) / ((k + 1) * a)
    return G + (1 - p) * U


if __name__ == "__main__":
    t0 = time.time()
    rows = []
    h = 1e-5
    for ver in "AB":
        for d in (0.5, 0.9, 0.99):
            for c in (0.0, 0.01):
                for k in (1, 2, 3, 4, 6, 8, 12, 16, 32, 64, 128):
                    e = T.externality(ver, k, d, c)
                    U = d * e["V"]
                    S0 = reg_payoff_direct(ver, k, 0.0, e["r"], U)
                    dS = (-3 * S0 + 4 * reg_payoff_direct(ver, k, h, e["r"], U)
                          - reg_payoff_direct(ver, k, 2 * h, e["r"], U)) / (2 * h)
                    rows.append(dict(version=ver, delta=d, c=c, k=k, r=e["r"], V=e["V"],
                                     g_value_of_extra_date_gross=e["g"],
                                     ell_total=e["ell"], ell_direct=-dS, ell_indirect=e["ell"] + dS,
                                     dp_others=e["dp_reg"], dG_others=e["dG_reg"],
                                     private_gain_net=e["g"] - c, social_gain_per_capita_static=e["g"] - c - e["ell"],
                                     one_sided_net_externality=e["g"] - c - 2 * e["ell"]))
    write_csv("out/externality_decomp.csv", rows)
    print("ver delta c k | g | ell_total = direct + indirect | dp_others dG_others | g-2ell")
    for r_ in rows:
        if r_["c"] == 0.01 and r_["k"] in (1, 2, 4, 8, 16, 64):
            print("%s %.2f %.2f %3d | %.5f | %.5f = %.5f + %+.5f | %+.4f %+.4f | %+.5f" % (
                r_["version"], r_["delta"], r_["c"], r_["k"], r_["g_value_of_extra_date_gross"], r_["ell_total"],
                r_["ell_direct"], r_["ell_indirect"], r_["dp_others"], r_["dG_others"],
                r_["g_value_of_extra_date_gross"] - 2 * r_["ell_total"]))

    # ---- ratio scan
    rs = []
    cgrid = np.unique(np.round(np.linspace(0.01, 0.5, 246), 4))
    for ver in "AB":
        for d in (0.0, 0.25, 0.5, 0.75, 0.9, 0.99):
            best = (0, None)
            noeq = 0
            for c in cgrid:
                rw = profile(ver, d, float(c), stop_run=6, kmin=8)
                V = np.array([x["V"] for x in rw])
                eq = [x["k"] for x in rw if x["is_eq"]]
                if not eq:
                    noeq += 1
                    continue
                ko = int(np.argmax(V)) + 1
                if V[ko - 1] <= 0:
                    continue
                for ke in eq:
                    if V[ke - 1] > 0 and V[ko - 1] / V[ke - 1] > best[0]:
                        best = (V[ko - 1] / V[ke - 1], dict(c=float(c), k_opt=ko, k_star=ke, V_opt=V[ko - 1],
                                                           V_star=V[ke - 1], all_eq=";".join(map(str, eq))))
            rs.append(dict(version=ver, delta=d, max_ratio=best[0], n_c_without_eq=noeq, **best[1]))
            print("ratio scan", rs[-1])
    write_csv("out/ratio_scan.csv", rs)

    # ---- asymptotics: exact k_opt, k* vs large-k approximations
    asy = []
    for ver in "AB":
        for d in (0.5, 0.9):
            for c in (3e-3, 1e-3, 3e-4, 1e-4, 3e-5):
                rw = profile(ver, d, c, kmax_hard=6000, stop_run=5, kmin=5)
                s = summarize(rw)
                eq = [x["k"] for x in rw if x["is_eq"]]
                ko = s["k_opt"]
                S = 1 - rw[ko - 1]["r"]
                if ver == "A":
                    # private: ln(kS)^2/(2k^2)=c ; social: (ln(kS)-1)/k^2=c
                    try:   # the approximations need k(1-r) >> 1
                        ks = brentq(lambda k: np.log(k * S) ** 2 / (2 * k * k) - c, 8 / S, 1e7)
                        kopt = brentq(lambda k: (np.log(k * S) - 1) / (k * k) - c, 8 / S, 1e7)
                    except ValueError:
                        ks = kopt = float("nan")
                else:
                    ks, kopt = c ** (-2 / 3), (2 * c) ** (-2 / 3)
                asy.append(dict(version=ver, delta=d, c=c, k_opt=ko, k_star_min=min(eq), k_star_max=max(eq),
                                k_opt_asym=kopt, k_star_asym=ks, ratio_kstar_kopt=min(eq) / ko,
                                V_opt=s["V_opt"], V_star=rw[min(eq) - 1]["V"],
                                ineff_ratio=s["V_opt"] / rw[max(eq) - 1]["V"]))
                print("asym", {kk: (round(vv, 5) if isinstance(vv, float) else vv) for kk, vv in asy[-1].items()})
    write_csv("out/asymptotics.csv", asy)
    print("time %.0fs" % (time.time() - t0))
