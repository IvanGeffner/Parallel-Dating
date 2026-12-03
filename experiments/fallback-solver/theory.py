"""Continuum-limit formulas for the fallback model (SPEC.md), versions A and B.

All formulas here are DERIVED (tree / local-weak-limit argument, self-checked
against simulation in verify_*.py).  See README.md for the derivations.

Version A (common value, greedy):  F_k(x) solves F' = F^(k-1), F(1)=1
    F_k(x) = (1+(k-2)(1-x))^(-1/(k-2))   (k=2: exp(x-1); k=1: x)
    agent with k' dates among k-regular others, threshold r:
        P(unmatched) = F_k(r)^k'
        G' = k' * int_r^1 x F_k(x)^(k'+k-2) dx
Version B (private values, stable matching): a = a(k,r) solves
        k a^2 = 1 - (1-(1-r)a)^k
    agent with k' dates, own threshold r' (others k, r):
        P(own value <= y) = (1-(1-max(y,r'))a)^k'
"""
import numpy as np
from scipy.optimize import brentq
from scipy.integrate import solve_ivp


# ----------------------------------------------------------------- version A
def F_A(x, k):
    if k == 2:
        return np.exp(x - 1.0)
    return (1.0 + (k - 2) * (1.0 - x)) ** (-1.0 / (k - 2))


def I_A(n, k, r):
    """int_r^1 x F_k(x)^n dx, closed form; n may be an integer array."""
    n = np.asarray(n, dtype=np.int64)
    S = 1.0 - r
    if k == 2:
        nf = np.where(n == 0, 1, n).astype(float)
        e = np.exp(-nf * S)
        val = (1 - e) / nf - (1 - e * (1 + nf * S)) / nf ** 2
        return np.where(n == 0, S - S * S / 2, val)
    q = k - 2
    u1 = 1.0 + q * S
    m = n / q
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.log(u1) if u1 > 0 else 0.0
        A0 = np.where(n == q, lg, (u1 ** (1 - m) - 1) / np.where(n == q, 1, 1 - m))
        A1 = np.where(n == 2 * q, lg, (u1 ** (2 - m) - 1) / np.where(n == 2 * q, 1, 2 - m))
    return (A0 * (1 + 1.0 / q) - A1 / q) / q


def pG_A(k, r, kp=None):
    """(p, G) of an agent with kp dates when everybody else has k dates; threshold r."""
    if kp is None:
        kp = k
    kp = np.asarray(kp)
    p = 1.0 - F_A(r, k) ** kp
    G = kp * I_A(kp + k - 2, k, r)
    return p, G


# ----------------------------------------------------------------- version B
def a_B(k, r):
    s = 1.0 - r
    if s <= 0:
        return 0.0
    if k == 1:
        return s
    def f(a):
        with np.errstate(divide='ignore'):
            return k * a * a + np.expm1(k * np.log1p(-s * a))
    # f(a) ~ k a (a - s) < 0 for small a ; f(s) = k s^2 - (1-(1-s^2)^k) >= 0
    if f(s) <= 0:
        return s
    return brentq(f, s * 1e-9, s, xtol=1e-300, rtol=4e-15)


def pG_B(k, r, kp=None, rp=None):
    """(p, G) of an agent with kp dates and own threshold rp; others (k, r)."""
    if kp is None:
        kp = k
    if rp is None:
        rp = r
    kp = np.asarray(kp, dtype=float)
    a = a_B(k, r)
    if a == 0:
        return 0.0 * kp, 0.0 * kp
    s = 1.0 - rp
    z = 1 - s * a
    p = 1 - z ** kp
    G = p + s * z ** kp - (1 - z ** (kp + 1)) / ((kp + 1) * a)
    return p, G


PG = {"A": pG_A, "B": pG_B}


# ------------------------------------------------------- values, fixed point
def V_of_r(ver, k, r, delta, c):
    p, G = PG[ver](k, r)
    return float((G - c * k) / (1 - delta * (1 - p)))


def fixed_point(ver, k, delta, c):
    """r = max(0, delta V(k,r)).  Returns r, V, p, G."""
    h = lambda r: r - delta * V_of_r(ver, k, r, delta, c)
    if h(0.0) >= 0:
        r = 0.0
    else:
        r = brentq(h, 0.0, 1.0, xtol=1e-14, rtol=1e-14)
    p, G = PG[ver](k, r)
    V = float((G - c * k) / (1 - delta * (1 - p)))
    return r, V, float(p), float(G)


def W_dev(ver, k, r, V, delta, c, kp):
    """W(k'|k) = -c k' + G' + (1-p') delta V(k)."""
    p, G = PG[ver](k, r, kp)
    return -c * np.asarray(kp) + G + (1 - p) * delta * V


# ------------------------------------------------ mixed populations (two types)
def mixed_A(k, kp, eps, r):
    """Fraction eps of both sides has kp dates, the rest k.  Version A.
    Returns dict type -> (p, G) for 'reg' (k) and 'dev' (kp), exact in eps."""
    w = eps * kp / ((1 - eps) * k + eps * kp)

    def rhs(t, y):  # t = 1 - x ; y = [P, J_reg, J_dev]
        P = y[0]
        x = 1 - t
        beta = (1 - w) * P ** (k - 1) + w * P ** (kp - 1)
        return [-beta, x * P ** (k - 1) * beta, x * P ** (kp - 1) * beta]

    sol = solve_ivp(rhs, [0, 1 - r], [1.0, 0.0, 0.0], rtol=1e-12, atol=1e-14, method="DOP853")
    P, Jr, Jd = sol.y[:, -1]
    return {"reg": (1 - P ** k, k * Jr), "dev": (1 - P ** kp, kp * Jd)}


def mixed_B(k, kp, eps, r):
    w = eps * kp / ((1 - eps) * k + eps * kp)
    s = 1 - r
    phi = lambda a, d: (1 - (1 - s * a) ** d) / (d * a)
    f = lambda a: a - (1 - w) * phi(a, k) - w * phi(a, kp)
    a = brentq(f, 1e-14, 1.0, xtol=1e-15, rtol=1e-15)
    out = {}
    for name, d in (("reg", k), ("dev", kp)):
        z = 1 - s * a
        p = 1 - z ** d
        G = p + s * z ** d - (1 - z ** (d + 1)) / ((d + 1) * a)
        out[name] = (p, G)
    return out


MIXED = {"A": mixed_A, "B": mixed_B}


def externality(ver, k, delta, c, h=1e-5):
    """First-order effects of a fraction eps adding ONE date (k -> k+1), per unit eps,
    evaluated at the symmetric fixed point of k with continuation U = delta V(k).
      g    : gross private gain of the agent adding a date  (W(k+1|k)-V(k)+c)
      ell  : loss of each agent whose k is unchanged, per unit eps  (-dS_reg/d eps)
    One extra date has two participants (each gains g gross, pays c) and costs the
    2N bystanders 2*ell in total.
    """
    r, V, p, G = fixed_point(ver, k, delta, c)
    U = delta * V
    S = lambda pg: pg[1] + (1 - pg[0]) * U
    m1 = MIXED[ver](k, k + 1, h, r)
    m2 = MIXED[ver](k, k + 1, 2 * h, r)
    S0 = G + (1 - p) * U
    # second-order forward difference
    dS = (-3 * S0 + 4 * S(m1["reg"]) - S(m2["reg"])) / (2 * h)
    dp = (-3 * p + 4 * m1["reg"][0] - m2["reg"][0]) / (2 * h)
    dG = (-3 * G + 4 * m1["reg"][1] - m2["reg"][1]) / (2 * h)
    pd, Gd = PG[ver](k, r, k + 1)
    g = float(Gd + (1 - pd) * U - S0)
    return dict(r=r, V=V, g=g, ell=-dS, dp_reg=dp, dG_reg=dG)


if __name__ == "__main__":
    # self-test of the closed forms against quadrature
    from scipy.integrate import quad
    worst = 0
    for k in (1, 2, 3, 4, 7, 20):
        for n in (0, 1, 2, 3, k - 2, 2 * k - 4, 2 * k - 2, 5, 40):
            if n < 0:
                continue
            for r in (0.0, 0.3, 0.9):
                num = quad(lambda x: x * F_A(x, k) ** n, r, 1, epsabs=1e-13, epsrel=1e-13)[0]
                worst = max(worst, abs(num - float(I_A(n, k, r))))
    print("max |closed form - quad| for I_A:", worst)
    worst = 0
    for k in (1, 2, 3, 8, 30):
        for r in (0.0, 0.4, 0.9):
            a = a_B(k, r)
            for kp in (k, k + 1, max(k - 1, 1)):
                num = quad(lambda y: y * kp * a * (1 - (1 - y) * a) ** (kp - 1), r, 1, epsabs=1e-13)[0]
                worst = max(worst, abs(num - float(pG_B(k, r, kp)[1])))
            # mixed with eps=0 must reproduce the regular formulas
            for ver in "AB":
                m = MIXED[ver](k, k + 1, 0.0, r)
                pr, Gr = PG[ver](k, r)
                pd, Gd = PG[ver](k, r, k + 1)
                worst = max(worst, abs(m["reg"][0] - pr), abs(m["reg"][1] - Gr),
                            abs(m["dev"][0] - pd), abs(m["dev"][1] - Gd))
    print("max error B closed form / mixed(eps=0) consistency:", worst)
    for ver in "AB":
        for d in (0.5, 0.9, 0.99):
            print(ver, d, [round(fixed_point(ver, k, d, 0.0)[1], 5) for k in (1, 2, 3, 4, 6, 8, 16, 64, 512)])
