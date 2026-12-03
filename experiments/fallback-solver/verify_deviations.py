"""Simulated deviations.
  kdev : a fraction eps of BOTH sides has k' dates, the rest k, common threshold r.
         Degree sequences balance because the number of deviators (round(eps*N)) is the
         same on both sides, so both sides have N*k + round(eps*N)*(k'-k) stubs.
  rdev : a fraction eps of both sides uses threshold r' (same k).
  carry: multi-period run with explicit carry-over of all past dates between agents
         who are both still unmatched; counts how often a carried date is live / used.
Thresholds: fixed point r*(k) for delta=0.9, c=0.01 (derived formula).
Writes out/sim_kdev.csv, out/sim_rdev.csv, out/sim_carry.csv.

usage: python verify_deviations.py kdev|rdev|carry
"""
import sys, os, csv, time
import numpy as np
from multiprocessing import Pool
import theory as T
import sim

DELTA, C = 0.9, 0.01
SEED = 20261203
N, REPS = 400_000, 20


def one_period(ver, rng, degM, degW, thrM, thrW):
    """returns matched value (own valuation; -1 if unmatched) per man and per woman"""
    m, w = sim.make_graph(rng, degM, degW)
    if ver == "A":
        x = rng.random(len(m))
        return sim.greedy_A(m, w, x, thrM, thrW)
    xm = rng.random(len(m))
    xw = rng.random(len(m))
    eM, eW = sim.da_B(m, w, xm, xw, thrM, thrW, "M")
    return (np.where(eM >= 0, xm[np.maximum(eM, 0)], -1.0), np.where(eW >= 0, xw[np.maximum(eW, 0)], -1.0))


def stats(v):
    ok = v >= 0
    return ok.mean(), (v * ok).mean()


def task_kdev(a):
    ver, k, kp, eps = a
    r, V, p, G = T.fixed_point(ver, k, DELTA, C)
    nd = int(round(eps * N))
    deg = np.full(N, k, dtype=np.int64)
    deg[:nd] = kp
    thr = np.full(N, r)
    out = np.zeros((REPS, 8))
    for rep in range(REPS):
        rng = np.random.default_rng([SEED, 3, ord(ver), k, kp, int(eps * 1000), rep])
        vm, vw = one_period(ver, rng, deg, deg, thr, thr)
        out[rep, 0:2] = stats(np.concatenate([vm[:nd], vw[:nd]]))      # deviators (both sexes)
        out[rep, 2:4] = stats(np.concatenate([vm[nd:], vw[nd:]]))      # regular agents
        out[rep, 4:6] = stats(vm[:nd])                                 # deviating men
        out[rep, 6:8] = stats(vw[:nd])                                 # deviating women
    U = DELTA * V
    Wd = out[:, 1] + (1 - out[:, 0]) * U - C * kp            # deviator payoff per rep
    Sr = out[:, 3] + (1 - out[:, 2]) * U - C * k             # regular payoff per rep
    WdM = out[:, 5] + (1 - out[:, 4]) * U - C * kp
    WdW = out[:, 7] + (1 - out[:, 6]) * U - C * kp
    mx = T.MIXED[ver](k, kp, eps, r)
    pd0, Gd0 = (float(z) for z in T.PG[ver](k, r, kp))
    se = lambda z: z.std(ddof=1) / np.sqrt(len(z))
    return dict(version=ver, k=k, kprime=kp, eps=eps, r=r, V_derived=V,
                p_dev_sim=out[:, 0].mean(), p_dev_se=se(out[:, 0]), p_dev_derived_eps0=pd0, p_dev_derived_eps=mx["dev"][0],
                G_dev_sim=out[:, 1].mean(), G_dev_se=se(out[:, 1]), G_dev_derived_eps0=Gd0, G_dev_derived_eps=mx["dev"][1],
                gain_sim=Wd.mean() - V, gain_se=se(Wd),
                gain_derived_eps0=Gd0 + (1 - pd0) * U - C * kp - V,
                gain_derived_eps=mx["dev"][1] + (1 - mx["dev"][0]) * U - C * kp - V,
                gain_sim_men=WdM.mean() - V, gain_sim_women=WdW.mean() - V, gain_sex_se=se(WdM),
                p_reg_sim=out[:, 2].mean(), p_reg_se=se(out[:, 2]), p_reg_derived_eps=mx["reg"][0],
                G_reg_sim=out[:, 3].mean(), G_reg_se=se(out[:, 3]), G_reg_derived_eps=mx["reg"][1],
                # effect on the agents whose k is unchanged, per unit eps
                others_change_per_eps_sim=(Sr.mean() - V) / eps, others_change_per_eps_se=se(Sr) / eps,
                others_change_per_eps_derived=(mx["reg"][1] + (1 - mx["reg"][0]) * U - C * k - V) / eps)


def task_rdev(a):
    ver, k, dr, eps = a
    r, V, p, G = T.fixed_point(ver, k, DELTA, C)
    rp = r + dr
    nd = int(round(eps * N))
    deg = np.full(N, k, dtype=np.int64)
    thr = np.full(N, r)
    thr[:nd] = rp
    out = np.zeros((REPS, 2))
    for rep in range(REPS):
        rng = np.random.default_rng([SEED, 4, ord(ver), k, int(round(1000 * (dr + 1))), rep])
        vm, vw = one_period(ver, rng, deg, deg, thr, thr)
        out[rep] = stats(np.concatenate([vm[:nd], vw[:nd]]))
    U = DELTA * V
    Wd = out[:, 1] + (1 - out[:, 0]) * U - C * k
    if ver == "A":
        re = max(rp, r)       # below r the partner's threshold binds
        pth = 1 - T.F_A(re, k) ** k
        Gth = k * float(T.I_A(2 * k - 2, k, re))
    else:
        pth, Gth = (float(z) for z in T.pG_B(k, r, k, rp))
    return dict(version=ver, k=k, r=r, r_dev=rp, eps=eps, V_derived=V,
                gain_sim=Wd.mean() - V, gain_se=Wd.std(ddof=1) / np.sqrt(REPS),
                gain_derived_eps0=Gth + (1 - pth) * U - C * k - V)


def task_carry(a):
    ver, k = a
    Nc, Tper = 100_000, 40
    r, V, p, G = T.fixed_point(ver, k, DELTA, C)
    rng = np.random.default_rng([SEED, 5, ord(ver), k])
    deg = np.full(Nc, k, dtype=np.int64)
    thr = np.full(Nc, r)
    cm = np.zeros(0, dtype=np.int64); cw = cm.copy(); cxm = np.zeros(0); cxw = np.zeros(0)
    tot = dict(carried_edges=0, carried_live=0, matches_on_carried=0, matches=0, agent_periods=0, value=0.0)
    for t in range(Tper):
        m, w = sim.make_graph(rng, deg, deg)
        xm = rng.random(len(m))
        xw = xm if ver == "A" else rng.random(len(m))
        nf = len(m)
        m = np.concatenate([m, cm]); w = np.concatenate([w, cw])
        xm = np.concatenate([xm, cxm]); xw = np.concatenate([xw, cxw])
        live = (xm >= r) & (xw >= r)
        if ver == "A":
            order = np.argsort(-xm, kind="stable")
            vm, vw = sim._greedy(order, m, w, xm, thr, thr, Nc, Nc)
            # edge used by man i: the live edge with value vm[i]; recover which edges are matched
            matched_edge = live & (vm[m] == xm) & (vw[w] == xm)
            um, uw = vm < 0, vw < 0
            val = vm[vm >= 0].sum() + vw[vw >= 0].sum()
        else:
            eM, eW = sim.da_B(m, w, xm, xw, thr, thr, "M")
            matched_edge = np.zeros(len(m), dtype=bool)
            matched_edge[eM[eM >= 0]] = True
            um, uw = eM < 0, eW < 0
            val = xm[eM[eM >= 0]].sum() + xw[eW[eW >= 0]].sum()
        tot["carried_edges"] += len(cm)
        tot["carried_live"] += int(live[nf:].sum())
        tot["matches_on_carried"] += int(matched_edge[nf:].sum())
        tot["matches"] += int((~um).sum())
        tot["agent_periods"] += Nc
        tot["value"] += val / 2
        # carry over every date (old or new) whose two participants are both still unmatched;
        # matched agents are replaced by clones without history.
        keep = um[m] & uw[w]
        cm, cw, cxm, cxw = m[keep], w[keep], xm[keep], xw[keep]
    return dict(version=ver, k=k, r=r, periods=Tper, N=Nc, **{kk: vv for kk, vv in tot.items() if kk != "value"},
                p_with_carry=tot["matches"] / tot["agent_periods"], p_derived_no_carry=p,
                G_with_carry=tot["value"] / tot["agent_periods"], G_derived_no_carry=G)


if __name__ == "__main__":
    mode = sys.argv[1]
    os.makedirs("out", exist_ok=True)
    t0 = time.time()
    if mode == "kdev":
        ver = sys.argv[2]
        tasks = [(ver, k, kp, eps) for k in (1, 2, 3, 4, 6, 8, 16) for kp in (k + 1, k - 1) if kp >= 1
                 for eps in (0.02, 0.05)]
        tasks.sort(key=lambda a: -a[1])
        with Pool(13) as pool:
            rows = pool.map(task_kdev, tasks, chunksize=1)
        rows.sort(key=lambda r_: (r_["k"], r_["kprime"], r_["eps"]))
        out = f"out/sim_kdev_{ver}.csv"
        for r_ in rows:
            print("%s k=%2d k'=%2d eps=%.2f | gain sim %+.5f (se %.5f) derived eps->0 %+.5f, at eps %+.5f | men %+.5f women %+.5f (se %.5f) | others/eps sim %+.4f (se %.4f) derived %+.4f" % (
                r_["version"], r_["k"], r_["kprime"], r_["eps"], r_["gain_sim"], r_["gain_se"], r_["gain_derived_eps0"],
                r_["gain_derived_eps"], r_["gain_sim_men"], r_["gain_sim_women"], r_["gain_sex_se"],
                r_["others_change_per_eps_sim"], r_["others_change_per_eps_se"], r_["others_change_per_eps_derived"]))
    elif mode == "rdev":
        tasks = [(ver, k, dr, 0.02) for ver in "AB" for k in (1, 3, 8)
                 for dr in (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)]
        with Pool(12) as pool:
            rows = pool.map(task_rdev, tasks, chunksize=1)
        out = "out/sim_rdev.csv"
        for r_ in rows:
            print("%s k=%d r=%.4f r'=%.4f | gain sim %+.5f (se %.5f) derived %+.5f" % (
                r_["version"], r_["k"], r_["r"], r_["r_dev"], r_["gain_sim"], r_["gain_se"], r_["gain_derived_eps0"]))
    else:
        tasks = [(ver, k) for ver in "AB" for k in (1, 2, 3, 6)]
        with Pool(8) as pool:
            rows = pool.map(task_carry, tasks, chunksize=1)
        out = "out/sim_carry.csv"
        for r_ in rows:
            print(r_)
    with open(out, "w", newline="") as f:
        wri = csv.DictWriter(f, list(rows[0].keys()))
        wri.writeheader()
        wri.writerows(rows)
    print("N=%d reps=%d time %.0fs" % (N, REPS, time.time() - t0))
