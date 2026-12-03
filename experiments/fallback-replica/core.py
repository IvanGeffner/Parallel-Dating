"""Core simulation of the fallback model (SPEC.md), versions A and B.

One period of the market: N men, N women.  Agents 0..ndev-1 on EACH side are
"deviators" (degree kdev, thresholds rm_dev / rw_dev); the remaining agents are
incumbents (degree k, thresholds rm / rw).  Both sides therefore have the same
number of stubs E = ndev*kdev + (N-ndev)*k, and the graph is a uniform random
pairing of men stubs with women stubs (configuration model; multi-edges are
kept as separate dates with independent values).
"""
import numpy as np
from numba import njit


@njit(cache=True)
def gen_graph(seed, N, k, ndev, kdev, version):
    np.random.seed(seed)
    E = ndev * kdev + (N - ndev) * k
    em = np.empty(E, np.int64)
    ew = np.empty(E, np.int64)
    pos = 0
    for i in range(N):
        d = kdev if i < ndev else k
        for _ in range(d):
            em[pos] = i
            ew[pos] = i
            pos += 1
    np.random.shuffle(ew)          # uniform random pairing of stubs
    xm = np.random.random(E)
    if version == 0:               # A: common value
        xw = xm
    else:                          # B: private values
        xw = np.random.random(E)
    return em, ew, xm, xw


@njit(cache=True)
def live_mask(em, ew, xm, xw, ndev, rm, rw, rm_dev, rw_dev):
    E = em.shape[0]
    live = np.empty(E, np.bool_)
    for e in range(E):
        tm = rm_dev if em[e] < ndev else rm
        tw = rw_dev if ew[e] < ndev else rw
        live[e] = (xm[e] >= tm) and (xw[e] >= tw)
    return live


@njit(cache=True)
def greedy(em, ew, x, live, N):
    """Version A: scan live edges in decreasing x, match if both free."""
    idx = np.nonzero(live)[0]
    order = idx[np.argsort(-x[idx])]
    mm = -np.ones(N, np.int64)     # edge matched to man i, or -1
    mw = -np.ones(N, np.int64)
    for j in range(order.shape[0]):
        e = order[j]
        a = em[e]
        b = ew[e]
        if mm[a] < 0 and mw[b] < 0:
            mm[a] = e
            mw[b] = e
    return mm, mw


@njit(cache=True)
def deferred_acceptance(ep, er, xp, xr, live, N):
    """Proposer-side deferred acceptance on the live edges.
    ep/er: proposer / receiver endpoint of each edge; xp/xr their values.
    Returns (edge held by each proposer, edge held by each receiver), -1 = none."""
    E = ep.shape[0]
    cnt = np.zeros(N + 1, np.int64)
    for e in range(E):
        if live[e]:
            cnt[ep[e] + 1] += 1
    off = np.cumsum(cnt)
    fill = off[:-1].copy()
    adj = np.empty(off[N], np.int64)
    for e in range(E):
        if live[e]:
            adj[fill[ep[e]]] = e
            fill[ep[e]] += 1
    # sort each proposer's list by own value, decreasing (insertion sort)
    for i in range(N):
        lo = off[i]
        hi = off[i + 1]
        for a in range(lo + 1, hi):
            e = adj[a]
            v = xp[e]
            b = a - 1
            while b >= lo and xp[adj[b]] < v:
                adj[b + 1] = adj[b]
                b -= 1
            adj[b + 1] = e
    nxt = off[:-1].copy()
    mp = -np.ones(N, np.int64)
    mr = -np.ones(N, np.int64)
    for i in range(N):
        cur = i
        while True:
            if nxt[cur] >= off[cur + 1]:
                break                      # list exhausted: stays unmatched
            e = adj[nxt[cur]]
            nxt[cur] += 1
            w = er[e]
            h = mr[w]
            if h < 0:
                mr[w] = e
                mp[cur] = e
                break
            if xr[e] > xr[h]:
                mr[w] = e
                mp[cur] = e
                old = ep[h]
                mp[old] = -1
                cur = old                  # displaced proposer falls back
            # else rejected: fall back on next live choice
    return mp, mr


@njit(cache=True)
def match(em, ew, xm, xw, live, N, mech):
    """mech 0: greedy (A); 1: men-proposing DA; 2: women-proposing DA."""
    if mech == 0:
        return greedy(em, ew, xm, live, N)
    elif mech == 1:
        return deferred_acceptance(em, ew, xm, xw, live, N)
    else:
        mw, mm = deferred_acceptance(ew, em, xw, xm, live, N)
        return mm, mw


@njit(cache=True)
def stats(mm, mw, xm, xw, N, ndev):
    """out[side, cls, :] = (matched count, sum of own value over matched);
    side 0 men / 1 women, cls 0 incumbent / 1 deviator."""
    out = np.zeros((2, 2, 2))
    for i in range(N):
        c = 1 if i < ndev else 0
        e = mm[i]
        if e >= 0:
            out[0, c, 0] += 1.0
            out[0, c, 1] += xm[e]
        e = mw[i]
        if e >= 0:
            out[1, c, 0] += 1.0
            out[1, c, 1] += xw[e]
    return out


@njit(cache=True)
def sim_once(seed, N, k, ndev, kdev, version, mech, rm, rw, rm_dev, rw_dev):
    em, ew, xm, xw = gen_graph(seed, N, k, ndev, kdev, version)
    live = live_mask(em, ew, xm, xw, ndev, rm, rw, rm_dev, rw_dev)
    mm, mw = match(em, ew, xm, xw, live, N, mech)
    return stats(mm, mw, xm, xw, N, ndev)


@njit(cache=True)
def sim_mp_wp(seed, N, k, rm, rw):
    """Version B, same graph and values: men-proposing vs women-proposing DA.
    Returns (stats_MP, stats_WP, number of men whose matched edge differs)."""
    em, ew, xm, xw = gen_graph(seed, N, k, 0, k, 1)
    live = live_mask(em, ew, xm, xw, 0, rm, rw, rm, rw)
    mm1, mw1 = match(em, ew, xm, xw, live, N, 1)
    mm2, mw2 = match(em, ew, xm, xw, live, N, 2)
    diff = 0
    for i in range(N):
        if mm1[i] != mm2[i]:
            diff += 1
    return stats(mm1, mw1, xm, xw, N, 0), stats(mm2, mw2, xm, xw, N, 0), diff


def seed_of(*key):
    """Deterministic 32-bit seed from an integer key tuple."""
    return int(np.random.SeedSequence([int(a) for a in key]).generate_state(1)[0])


@njit(cache=True)
def paired_once(seed, N, k, ndev, dk, version, mech, r, U):
    """Common-random-numbers (control variate) version of the k-deviation.

    Base graph: everybody has k dates.  Modified graph: agents 0..ndev-1 on each
    side have k+dk dates, obtained from the base graph by |dk| rounds of exact
    stub insertion (dk>0) or stub deletion (dk<0); both operations map a uniform
    stub pairing to a uniform stub pairing of the new degree sequence, so the
    modified graph is a configuration-model graph with the deviators' degrees.
      insertion for the pair (man i, woman i): new man stub s, new woman stub q;
        with prob 1/(#edges+1) add edge (s,q); otherwise pick a uniform existing
        edge (s0,q0), delete it, add (s,q0) and (s0,q) with fresh values.
      deletion: remove stub s of man i and stub q of woman i; if they form one
        edge delete it; otherwise delete both edges and join the two orphaned
        partner stubs by a new edge with fresh values.
    Returns out[side] = (sum over deviators of W_mod - W_base, sum W_base,
    number matched in modified graph, number whose outcome changed), where
    W = own value if matched, U if not (date costs are added by the caller),
    and the realised degree check value."""
    np.random.seed(seed)
    E = N * k
    a = abs(dk)
    nadd = ndev * a
    capE = E + 2 * nadd + 1
    capS = E + nadd + 1
    perm = np.random.permutation(E)
    om = np.empty(capS, np.int64)
    ow = np.empty(capS, np.int64)
    for s in range(E):
        om[s] = s // k
        ow[s] = s // k
    esm = np.empty(capE, np.int64)
    esw = np.empty(capE, np.int64)
    mse = np.empty(capS, np.int64)
    wse = np.empty(capS, np.int64)
    em = np.zeros(capE, np.int64)
    ew = np.zeros(capE, np.int64)
    xm = np.zeros(capE)
    xw = np.zeros(capE)
    live = np.zeros(capE, np.bool_)
    for e in range(E):
        esm[e] = e
        esw[e] = perm[e]
        mse[e] = e
        wse[perm[e]] = e
        em[e] = om[e]
        ew[e] = ow[perm[e]]
        xm[e] = np.random.random()
        if version == 0:
            xw[e] = xm[e]
        else:
            xw[e] = np.random.random()
        live[e] = (xm[e] >= r) and (xw[e] >= r)
    mm, mw = match(em, ew, xm, xw, live, N, mech)
    wbm = np.empty(ndev)
    wbw = np.empty(ndev)
    for i in range(ndev):
        wbm[i] = xm[mm[i]] if mm[i] >= 0 else U
        wbw[i] = xw[mw[i]] if mw[i] >= 0 else U
    # ---- modify the graph
    dead = np.zeros(capE, np.bool_)
    ne = E
    ns = E
    nalive = E
    for t in range(a):
        for i in range(ndev):
            if dk < 0:
                s = i * k + t
                q = i * k + t
                e1 = mse[s]
                e2 = wse[q]
                if e1 == e2:
                    dead[e1] = True
                    nalive -= 1
                else:
                    q1 = esw[e1]
                    s2 = esm[e2]
                    dead[e1] = True
                    dead[e2] = True
                    esm[ne] = s2
                    esw[ne] = q1
                    mse[s2] = ne
                    wse[q1] = ne
                    ne += 1
                    nalive -= 1
            else:
                s = ns
                q = ns
                ns += 1
                om[s] = i
                ow[q] = i
                u = np.random.randint(0, nalive + 1)
                if u == nalive:
                    esm[ne] = s
                    esw[ne] = q
                    mse[s] = ne
                    wse[q] = ne
                    ne += 1
                else:
                    e0 = np.random.randint(0, ne)
                    while dead[e0]:
                        e0 = np.random.randint(0, ne)
                    s0 = esm[e0]
                    q0 = esw[e0]
                    dead[e0] = True
                    esm[ne] = s
                    esw[ne] = q0
                    mse[s] = ne
                    wse[q0] = ne
                    ne += 1
                    esm[ne] = s0
                    esw[ne] = q
                    mse[s0] = ne
                    wse[q] = ne
                    ne += 1
                nalive += 1
    for e in range(E, ne):
        em[e] = om[esm[e]]
        ew[e] = ow[esw[e]]
        xm[e] = np.random.random()
        if version == 0:
            xw[e] = xm[e]
        else:
            xw[e] = np.random.random()
    degm = np.zeros(N, np.int64)
    degw = np.zeros(N, np.int64)
    for e in range(ne):
        if dead[e]:
            live[e] = False
        else:
            live[e] = (xm[e] >= r) and (xw[e] >= r)
            degm[em[e]] += 1
            degw[ew[e]] += 1
    bad = 0
    for i in range(N):
        d = k + dk if i < ndev else k
        if degm[i] != d or degw[i] != d:
            bad += 1
    mm2, mw2 = match(em[:ne], ew[:ne], xm[:ne], xw[:ne], live[:ne], N, mech)
    out = np.zeros((2, 4))
    for i in range(ndev):
        v = xm[mm2[i]] if mm2[i] >= 0 else U
        out[0, 0] += v - wbm[i]
        out[0, 1] += wbm[i]
        out[0, 2] += 1.0 if mm2[i] >= 0 else 0.0
        out[0, 3] += 1.0 if v != wbm[i] else 0.0
        v = xw[mw2[i]] if mw2[i] >= 0 else U
        out[1, 0] += v - wbw[i]
        out[1, 1] += wbw[i]
        out[1, 2] += 1.0 if mw2[i] >= 0 else 0.0
        out[1, 3] += 1.0 if v != wbw[i] else 0.0
    return out, bad
