"""Independent re-test (fresh seeds) of the two cells with the largest z-scores in
verify_symmetric.py: B (k=2, r=0.5) and A (k=4, r=0.75).  usage: python retest.py"""
import numpy as np, theory as T, sim
N, R = 200_000, 40
deg = np.full(N, 2, dtype=np.int64); thr = np.full(N, 0.5)
ps, gs = [], []
for rep in range(R):
    rng = np.random.default_rng([777, 2, rep])
    m, w = sim.make_graph(rng, deg, deg); xm = rng.random(len(m)); xw = rng.random(len(m))
    eM, eW = sim.da_B(m, w, xm, xw, thr, thr, "M")
    ps.append((eM >= 0).mean())
    gs.append((np.where(eM >= 0, xm[np.maximum(eM, 0)], 0).mean() + np.where(eW >= 0, xw[np.maximum(eW, 0)], 0).mean()) / 2)
p, G = T.pG_B(2, 0.5)
print("B k=2 r=0.5: p_sim %.6f (se %.6f) derived %.6f | G_sim %.6f (se %.6f) derived %.6f" % (
    np.mean(ps), np.std(ps, ddof=1) / R ** .5, p, np.mean(gs), np.std(gs, ddof=1) / R ** .5, G))
deg = np.full(N, 4, dtype=np.int64); zero = np.zeros(N)
ps, gs = [], []
for rep in range(R):
    rng = np.random.default_rng([777, 4, rep])
    m, w = sim.make_graph(rng, deg, deg); x = rng.random(len(m))
    vm, vw = sim.greedy_A(m, w, x, zero, zero); v = np.concatenate([vm, vw]); ok = v >= 0.75
    ps.append(ok.mean()); gs.append((v * ok).mean())
p, G = T.pG_A(4, 0.75)
print("A k=4 r=0.75: p_sim %.6f (se %.6f) derived %.6f | G_sim %.6f (se %.6f) derived %.6f" % (
    np.mean(ps), np.std(ps, ddof=1) / R ** .5, p, np.mean(gs), np.std(gs, ddof=1) / R ** .5, G))
