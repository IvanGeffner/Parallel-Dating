"""Equilibrium threshold (fixed point r = delta V) and deviation payoffs."""
import numpy as np
from core import sim_once, seed_of

VER = {"A": 0, "B": 1}
MASTER = 20261203          # master seed
SYMMETRIC = True           # False: side-specific thresholds r_m = delta V_m, r_w = delta V_w


def key(version, delta, c, k):
    return (VER[version], int(round(delta * 1000)), int(round(c * 100000)), int(k))


def pooled(version, k, rm, rw, seeds, N, mech=None):
    """Symmetric profile: p, G_men, G_women pooled over seeds."""
    v = VER[version]
    mech = v if mech is None else mech
    s = np.zeros((2, 2, 2))
    for sd in seeds:
        s += sim_once(sd, N, k, 0, k, v, mech, rm, rw, rm, rw)
    n = N * len(seeds)
    p = s[0, 0, 0] / n                       # matched men = matched women
    return p, s[0, 0, 1] / n, s[1, 0, 1] / n


def value_map(version, delta, c, k, rm, rw, seeds, N, mech=None):
    p, gm, gw = pooled(version, k, rm, rw, seeds, N, mech)
    den = 1.0 - delta * (1.0 - p)
    vm = (gm - c * k) / den
    vw = (gw - c * k) / den
    # Symmetric profile: ONE threshold r for everybody, r = delta * V with V the
    # average over the two sides.  (A: gm == gw exactly.  B: men- and women-
    # proposing DA give matchings that differ for ~1e-6 of agents, so the two
    # sides are symmetric up to that; gm - gw is reported separately.)
    if SYMMETRIC:
        vm = vw = 0.5 * (vm + vw)
    return p, gm, gw, vm, vw


def fixed_point(version, delta, c, k, seeds, N, r0, maxit, tol, mech=None):
    """Iterate (r_m, r_w) <- delta (V_m, V_w) with common random numbers.
    Plain iteration; switches to damping 1/2 after maxit//2 steps."""
    rm, rw = r0
    res = np.inf
    for it in range(maxit):
        p, gm, gw, vm, vw = value_map(version, delta, c, k, rm, rw, seeds, N, mech)
        nm, nw = delta * vm, delta * vw
        res = max(abs(nm - rm), abs(nw - rw))
        if res < tol:
            rm, rw = nm, nw
            break
        lam = 1.0 if it < maxit // 2 else 0.5
        rm, rw = rm + lam * (nm - rm), rw + lam * (nw - rw)
    # consistent evaluation at the final thresholds
    p, gm, gw, vm, vw = value_map(version, delta, c, k, rm, rw, seeds, N, mech)
    res = max(abs(delta * vm - rm), abs(delta * vw - rw))
    return dict(rm=rm, rw=rw, vm=vm, vw=vw, p=p, gm=gm, gw=gw, res=res, its=it + 1)


def equilibrium(version, delta, c, k, N=200000, nbatch=10, reps=3,
                pilotN=50000, pilot_reps=4, r0=None):
    kk = key(version, delta, c, k)
    ps = [seed_of(MASTER, 1, *kk, i) for i in range(pilot_reps)]
    start = (0.5 * delta, 0.5 * delta) if r0 is None else r0
    pil = fixed_point(version, delta, c, k, ps, pilotN, start, 120, 1e-6)
    out = []
    for b in range(nbatch):
        sd = [seed_of(MASTER, 2, *kk, b, i) for i in range(reps)]
        out.append(fixed_point(version, delta, c, k, sd, N, (pil["rm"], pil["rw"]), 30, 2e-6))
    res = dict(version=version, delta=delta, c=c, k=k, N=N, nbatch=nbatch, reps=reps,
               pilot_res=pil["res"], pilot_its=pil["its"],
               max_res=max(o["res"] for o in out), max_its=max(o["its"] for o in out))
    for f in ("rm", "rw", "vm", "vw", "p", "gm", "gw"):
        a = np.array([o[f] for o in out])
        res[f] = a.mean()
        res[f + "_se"] = a.std(ddof=1) / np.sqrt(nbatch)
    a = np.array([k / o["p"] for o in out])
    res["D"] = a.mean(); res["D_se"] = a.std(ddof=1) / np.sqrt(nbatch)
    a = np.array([o["gm"] - o["gw"] for o in out])
    res["gm_minus_gw"] = a.mean(); res["gm_minus_gw_se"] = a.std(ddof=1) / np.sqrt(nbatch)
    return res


def deviation(version, delta, c, k, kdev, eps, rm, rw, vm, vw, N=200000, reps=30,
              drm=0.0, drw=0.0, tag=0, mech=None):
    """Fraction eps of agents on both sides use kdev dates (and thresholds
    rm+drm, rw+drw); the rest use k and (rm, rw).  Continuation U = delta V(k).
    Returns per-side W of deviators and of incumbents with rep-to-rep s.e."""
    v = VER[version]
    mech = v if mech is None else mech
    ndev = int(round(eps * N))
    kk = key(version, delta, c, k)
    um, uw = delta * vm, delta * vw
    W = np.zeros((reps, 2, 2)); P = np.zeros((reps, 2, 2)); G = np.zeros((reps, 2, 2))
    cnt = np.array([N - ndev, ndev], float)
    for i in range(reps):
        sd = seed_of(MASTER, 3, *kk, kdev, int(round(eps * 10000)), tag, i)
        s = sim_once(sd, N, k, ndev, kdev, v, mech, rm, rw, rm + drm, rw + drw)
        for side, u in ((0, um), (1, uw)):
            for cls, kc in ((0, k), (1, kdev)):
                p = s[side, cls, 0] / cnt[cls]
                g = s[side, cls, 1] / cnt[cls]
                P[i, side, cls] = p; G[i, side, cls] = g
                W[i, side, cls] = -c * kc + g + (1 - p) * u
    se = lambda a: a.std(axis=0, ddof=1) / np.sqrt(reps)
    out = dict(version=version, delta=delta, c=c, k=k, kdev=kdev, eps=eps, N=N, reps=reps,
               drm=drm, drw=drw, ndev=ndev)
    Wm, Ws, Pm, Gm = W.mean(0), se(W), P.mean(0), G.mean(0)
    for side, nm in ((0, "m"), (1, "w")):
        out[f"W_dev_{nm}"] = Wm[side, 1]; out[f"W_dev_{nm}_se"] = Ws[side, 1]
        out[f"W_inc_{nm}"] = Wm[side, 0]; out[f"W_inc_{nm}_se"] = Ws[side, 0]
        out[f"p_dev_{nm}"] = Pm[side, 1]; out[f"G_dev_{nm}"] = Gm[side, 1]
    # both sides pooled (the natural statistic for A, where sides are symmetric)
    Wb = W.mean(axis=1)
    out["W_dev"] = Wb[:, 1].mean(); out["W_dev_se"] = Wb[:, 1].std(ddof=1) / np.sqrt(reps)
    out["W_inc"] = Wb[:, 0].mean(); out["W_inc_se"] = Wb[:, 0].std(ddof=1) / np.sqrt(reps)
    out["p_dev"] = P[:, :, 1].mean()
    return out
