"""Stage 3: k-deviation gains with the paired (common random numbers) estimator.
usage: run_paired.py EQ.jsonl OUT.jsonl MODE DELTA CS EPS REPS KSPEC [VERSIONS] [procs]
 MODE pm1  : KSPEC = kmin:kmax      -> k' = k-1, k+1 for every k in range present in EQ
 MODE scan : KSPEC = k:kpmin:kpmax  -> all k' in kpmin..kpmax, k' != k
 MODE list : KSPEC = k>k',k>k',...  -> the listed (k, k') pairs
env PTAG (default 1): tag entering the seeds; use a new value to add independent reps.

gain(k'|k) = E over deviators [ W_dev(modified graph) - W_base(base graph) ] - c (k'-k),
with W = own value if matched, U = delta V(k) otherwise.  E[W_base] - c k = V(k), so this
estimates W(k'|k) - V(k) of the specification; the base graph only acts as a control variate.
"""
import sys, json, time, os
import numpy as np
from multiprocessing import Pool
from core import paired_once, seed_of
from model import MASTER, VER, key

N = 200000
CHUNK = 20


def load_eq(path):
    eq = {}
    for line in open(path):
        r = json.loads(line)
        eq[(r["version"], r["delta"], r["c"], r["k"])] = r
    return eq


def job(a):
    t = time.time()
    e, kdev, eps, reps, tag = a
    v, d, c, k = e["version"], e["delta"], e["c"], e["k"]
    nd = int(round(eps * N))
    g = np.zeros(reps); wb = np.zeros(reps); pm = np.zeros(reps); ch = np.zeros(reps)
    for i in range(reps):
        sd = seed_of(MASTER, 4, *key(v, d, c, k), kdev, int(round(eps * 100000)), tag, i)
        o, bad = paired_once(sd, N, k, nd, kdev - k, VER[v], VER[v], e["rm"], d * e["vm"])
        assert bad == 0
        g[i] = o[:, 0].sum() / (2 * nd) - c * (kdev - k)
        wb[i] = o[:, 1].sum() / (2 * nd) - c * k - e["vm"]
        pm[i] = o[:, 2].sum() / (2 * nd)
        ch[i] = o[:, 3].sum() / (2 * nd)
    return dict(version=v, delta=d, c=c, k=k, kdev=kdev, eps=eps, N=N, ndev=nd, tag=tag, reps=reps,
                sum_gain=g.sum(), sumsq_gain=(g * g).sum(), sum_wbase_minus_V=wb.sum(),
                sumsq_wbase_minus_V=(wb * wb).sum(), p_dev=pm.mean(), frac_changed=ch.mean(),
                secs=time.time() - t)


if __name__ == "__main__":
    eqf, out, mode, delta, cs, eps, reps, kspec = sys.argv[1:9]
    delta = float(delta); eps = float(eps); reps = int(reps)
    vers = sys.argv[9] if len(sys.argv) > 9 else "AB"
    procs = int(sys.argv[10]) if len(sys.argv) > 10 else 14
    T = int(os.environ.get("PTAG", "1"))
    eq = load_eq(eqf)
    pairs = []
    for (v, d, c, k), e in eq.items():
        if d != delta or v not in vers or c not in [float(x) for x in cs.split(",")]:
            continue
        if mode == "pm1":
            lo, hi = map(int, kspec.split(":"))
            if lo <= k <= hi:
                pairs += [(e, kd) for kd in (k - 1, k + 1) if kd >= 1]
        elif mode == "scan":
            k0, a, b = map(int, kspec.split(":"))
            if k == k0:
                pairs += [(e, kd) for kd in range(a, b + 1) if kd != k and kd >= 1]
        elif mode == "list":
            for it in kspec.split(","):
                k0, kd = map(int, it.split(">"))
                if k == k0:
                    pairs.append((e, kd))
    jobs = []
    for e, kd in pairs:
        rp = reps; j = 0
        while rp > 0:
            jobs.append((e, kd, eps, min(CHUNK, rp), T * 1000 + j)); rp -= CHUNK; j += 1
    jobs.sort(key=lambda a: -a[0]["k"])
    t0 = time.time()
    with Pool(procs) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
    print("done", len(jobs), "jobs in", round(time.time() - t0), "s")
