"""Stage 1: equilibrium thresholds.  usage: run_eq.py OUT.jsonl DELTA C1,C2 KMIN KMAX [VERSIONS] [procs] [kstep, counted down from KMAX]"""
import sys, json, time
from multiprocessing import Pool
from model import equilibrium


def job(a):
    t = time.time()
    r = equilibrium(*a)
    r["secs"] = time.time() - t
    return r


if __name__ == "__main__":
    out, delta, cs, kmin, kmax = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    vers = sys.argv[6] if len(sys.argv) > 6 else "AB"
    procs = int(sys.argv[7]) if len(sys.argv) > 7 else 14
    step = int(sys.argv[8]) if len(sys.argv) > 8 else 1
    jobs = [(v, delta, float(c), k) for k in range(kmax, kmin - 1, -step) for c in cs.split(",") for v in vers]
    t0 = time.time()
    with Pool(procs) as pool, open(out, "a") as f:
        for r in pool.imap_unordered(job, jobs):
            f.write(json.dumps(r) + "\n"); f.flush()
    print("done", len(jobs), "cells in", round(time.time() - t0), "s")
