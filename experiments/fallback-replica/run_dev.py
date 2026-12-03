"""Stage 2: deviations.
usage: run_dev.py EQ.jsonl OUT.jsonl MODE DELTA CS EPS REPS [KSPEC] [VERSIONS] [procs]
 MODE pm1  : k' = k-1, k+1 for every k found in EQ (KSPEC = kmin:kmax, optional)
 MODE null : k' = k (check W(k|k) = V(k))
 MODE scan : KSPEC = k:kpmin:kpmax  -> all k' in kpmin..kpmax (k' != k)
 MODE rdev : KSPEC = k1,k2,..        -> k' = k, threshold shifted by +-0.02, +-0.05
"""
import sys, json, time, os
from multiprocessing import Pool
from model import deviation


def load_eq(path):
    eq = {}
    for line in open(path):
        r = json.loads(line)
        eq[(r["version"], r["delta"], r["c"], r["k"])] = r
    return eq


def job(a):
    t = time.time()
    e, kdev, eps, reps, dr, tag, mode = a
    r = deviation(e["version"], e["delta"], e["c"], e["k"], kdev, eps, e["rm"], e["rw"],
                  e["vm"], e["vw"], reps=reps, drm=dr, drw=dr, tag=tag)
    r["mode"] = mode; r["tag"] = tag; r["V"] = e["vm"]; r["V_se"] = e["vm_se"]; r["r"] = e["rm"]
    r["secs"] = time.time() - t
    return r


if __name__ == "__main__":
    eqf, out, mode, delta, cs, eps, reps = sys.argv[1:8]
    delta = float(delta); eps = float(eps); reps = int(reps)
    kspec = sys.argv[8] if len(sys.argv) > 8 else ""
    vers = sys.argv[9] if len(sys.argv) > 9 else "AB"
    procs = int(sys.argv[10]) if len(sys.argv) > 10 else 14
    eq = load_eq(eqf)
    T = int(os.environ.get('DEVTAG', '0'))   # distinct tag -> independent seeds (extra reps)
    jobs = []
    for (v, d, c, k), e in eq.items():
        if d != delta or v not in vers or c not in [float(x) for x in cs.split(",")]:
            continue
        if mode == "pm1":
            lo, hi = (map(int, kspec.split(":")) if kspec else (1, 10**9))
            if lo <= k <= hi:
                jobs += [(e, kd, eps, reps, 0.0, T, mode) for kd in (k - 1, k + 1) if kd >= 1]
        elif mode == "null":
            jobs.append((e, k, eps, reps, 0.0, T, mode))
        elif mode == "scan":
            k0, a, b = map(int, kspec.split(":"))
            if k == k0:
                jobs += [(e, kd, eps, reps, 0.0, T, mode) for kd in range(a, b + 1) if kd != k]
        elif mode == "rdev":
            if k in [int(x) for x in kspec.split(",")]:
                jobs += [(e, k, eps, reps, dr, int(round(dr * 1000)), mode)
                         for dr in (-0.05, -0.02, 0.02, 0.05)]
    # split into chunks of <= CHUNK reps, each with its own tag (independent seeds);
    # tables.py pools chunks.  DEVTAG=0 keeps the unchunked first-pass layout.
    CHUNK = 50
    if T > 0:
        new = []
        for (e, kd, ep, rp, dr, tag, md) in jobs:
            base = T * 1000 if md != "rdev" else T * 1000000 + (tag % 1000) * 1000
            j = 0
            while rp > 0:
                new.append((e, kd, ep, min(CHUNK, rp), dr, base + j, md)); rp -= CHUNK; j += 1
        jobs = new
    jobs.sort(key=lambda a: -a[0]["k"] * max(a[1], 1))
    t0 = time.time()
    with Pool(procs) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
    print("done", len(jobs), "jobs in", round(time.time() - t0), "s")
