"""Sanity checks: brute-force stability / optimality on small instances, k=1 formulas."""
import itertools, sys
import numpy as np
from core import (gen_graph, live_mask, match, sim_once, seed_of)


def blocking_pairs(em, ew, xm, xw, live, mm, mw):
    out = []
    for e in np.nonzero(live)[0]:
        a, b = em[e], ew[e]
        if mm[a] == e:
            continue
        ok_m = mm[a] < 0 or xm[e] > xm[mm[a]]
        ok_w = mw[b] < 0 or xw[e] > xw[mw[b]]
        if ok_m and ok_w:
            out.append(e)
    return out


def all_stable(em, ew, xm, xw, live, N):
    L = list(np.nonzero(live)[0])
    res = []
    for r in range(0, N + 1):
        for S in itertools.combinations(L, r):
            if len({em[e] for e in S}) < r or len({ew[e] for e in S}) < r:
                continue
            mm = -np.ones(N, np.int64); mw = -np.ones(N, np.int64)
            for e in S:
                mm[em[e]] = e; mw[ew[e]] = e
            if not blocking_pairs(em, ew, xm, xw, live, mm, mw):
                res.append((mm, mw))
    return res


def small_instance_checks(ninst=300):
    nA = nB = 0
    multiB = 0
    for t in range(ninst):
        for version in (0, 1):
            N = 6; k = 3; ndev = 2; kdev = 2 + 2 * (t % 2)   # mixed degrees too
            r = 0.2
            em, ew, xm, xw = gen_graph(seed_of(777, t, version), N, k, ndev, kdev, version)
            live = live_mask(em, ew, xm, xw, ndev, r, r, r, r)
            if live.sum() > 14:
                continue
            st = all_stable(em, ew, xm, xw, live, N)
            val = lambda mm, x: np.array([x[e] if e >= 0 else -1.0 for e in mm])
            if version == 0:
                mm, mw = match(em, ew, xm, xw, live, N, 0)
                assert not blocking_pairs(em, ew, xm, xw, live, mm, mw)
                assert len(st) == 1, "A: stable matching not unique"
                assert (st[0][0] == mm).all()
                # DA (either side) must give the same matching in A
                for mech in (1, 2):
                    m2, w2 = match(em, ew, xm, xw, live, N, mech)
                    assert (m2 == mm).all() and (w2 == mw).all()
                nA += 1
            else:
                mm, mw = match(em, ew, xm, xw, live, N, 1)
                m2, w2 = match(em, ew, xm, xw, live, N, 2)
                assert not blocking_pairs(em, ew, xm, xw, live, mm, mw)
                assert not blocking_pairs(em, ew, xm, xw, live, m2, w2)
                assert len(st) >= 1
                multiB += len(st) > 1
                for (sm, sw) in st:
                    # men-proposing: men-optimal, women-pessimal; WP the reverse
                    assert (val(mm, xm) >= val(sm, xm) - 1e-15).all()
                    assert (val(mw, xw) <= val(sw, xw) + 1e-15).all()
                    assert (val(w2, xw) >= val(sw, xw) - 1e-15).all()
                    assert (val(m2, xm) <= val(sm, xm) + 1e-15).all()
                    # same set of matched agents in every stable matching
                    assert ((sm >= 0) == (mm >= 0)).all() and ((sw >= 0) == (mw >= 0)).all()
                nB += 1
    print(f"brute force (N=6, degrees 3 with two agents/side of degree 2 or 4, r=0.2): "
          f"A instances {nA}: greedy stable, = unique stable matching, = DA(MP) = DA(WP).  "
          f"B instances {nB}: MP and WP DA stable, MP men-optimal/women-pessimal, WP reverse, "
          f"same matched set in all stable matchings; {multiB} instances had >1 stable matching.")


def medium_stability(N=2000):
    for version, mech in ((0, 0), (1, 1), (1, 2)):
        for k in (1, 3, 8):
            em, ew, xm, xw = gen_graph(seed_of(778, version, mech, k), N, k, 100, k + 2, version)
            live = live_mask(em, ew, xm, xw, 100, 0.3, 0.4, 0.3, 0.4)
            mm, mw = match(em, ew, xm, xw, live, N, mech)
            assert not blocking_pairs(em, ew, xm, xw, live, mm, mw)
            # consistency of the two sides' records
            assert (mm >= 0).sum() == (mw >= 0).sum()
            for i in range(N):
                if mm[i] >= 0:
                    assert em[mm[i]] == i and mw[ew[mm[i]]] == mm[i] and live[mm[i]]
    print("N=2000 (mixed degrees, r_m=0.3, r_w=0.4): no blocking live pair for A-greedy, B-MP, B-WP; records consistent.")


def k1_formulas(N=200000, reps=40):
    """k=1: A: edge matches iff x>=r: p=1-r, G=(1-r^2)/2.
            B: iff both >= r: p=(1-r)^2, G=(1-r)(1-r^2)/2."""
    print("k=1 at fixed r: simulated p, G (mean +- s.e.) vs formula")
    for version, mech in ((0, 0), (1, 1)):
        for r in (0.3, 0.7):
            ps = []; gs = []
            for i in range(reps):
                s = sim_once(seed_of(779, version, int(r * 10), i), N, 1, 0, 1, version, mech, r, r, r, r)
                ps.append(s[:, 0, 0].sum() / (2 * N)); gs.append(s[:, 0, 1].sum() / (2 * N))
            ps = np.array(ps); gs = np.array(gs)
            if version == 0:
                pf, gf = 1 - r, (1 - r * r) / 2
            else:
                pf, gf = (1 - r) ** 2, (1 - r) * (1 - r * r) / 2
            se = lambda a: a.std(ddof=1) / np.sqrt(len(a))
            print(f"  {'AB'[version]} r={r}: p={ps.mean():.6f}+-{se(ps):.6f} (formula {pf:.6f}); "
                  f"G={gs.mean():.6f}+-{se(gs):.6f} (formula {gf:.6f})")


if __name__ == "__main__":
    small_instance_checks()
    medium_stability()
    k1_formulas()
