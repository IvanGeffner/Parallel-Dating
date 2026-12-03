"""Finite-N simulation of one period of the fallback model (SPEC.md).

Graph: bipartite configuration model.  Men stubs and women stubs are listed
(agent i repeated deg[i] times) and the women's stub list is uniformly permuted;
edge e joins men_stub[e] and women_stub[e].  Multi-edges (probability O(k^2/N)
per agent) are kept as separate dates with independent values.
"""
import numpy as np
from numba import njit


def make_graph(rng, degM, degW):
    assert degM.sum() == degW.sum()
    m = np.repeat(np.arange(len(degM), dtype=np.int64), degM)
    w = np.repeat(np.arange(len(degW), dtype=np.int64), degW)
    rng.shuffle(w)
    return m, w


@njit(cache=True)
def _greedy(order, m, w, x, thr_m, thr_w, nM, nW):
    """Greedy in decreasing x on edges that are live (x >= both thresholds).
    Returns matched value per man / woman (-1 = unmatched)."""
    vm = -np.ones(nM)
    vw = -np.ones(nW)
    for i in range(order.shape[0]):
        e = order[i]
        a = m[e]
        b = w[e]
        if vm[a] < 0 and vw[b] < 0 and x[e] >= thr_m[a] and x[e] >= thr_w[b]:
            vm[a] = x[e]
            vw[b] = x[e]
    return vm, vw


def greedy_A(m, w, x, thr_m, thr_w):
    order = np.argsort(-x, kind="stable")
    return _greedy(order, m, w, x, thr_m, thr_w, len(thr_m), len(thr_w))


@njit(cache=True)
def _da(start, lst, prop_of, recv_of, xrecv, nP, nR):
    """Proposer-optimal deferred acceptance.  start/lst: CSR of each proposer's
    live edges in decreasing own value.  Returns matched edge per proposer and
    receiver (-1 = unmatched), and the number of proposals."""
    held = -np.ones(nR, dtype=np.int64)
    mate = -np.ones(nP, dtype=np.int64)
    pos = start[:-1].copy()
    stack = np.arange(nP)
    top = nP
    nprop = 0
    while top > 0:
        top -= 1
        a = stack[top]
        while pos[a] < start[a + 1]:
            e = lst[pos[a]]
            pos[a] += 1
            nprop += 1
            b = recv_of[e]
            h = held[b]
            if h < 0:
                held[b] = e
                mate[a] = e
                break
            if xrecv[e] > xrecv[h]:
                held[b] = e
                mate[a] = e
                o = prop_of[h]
                mate[o] = -1
                stack[top] = o
                top += 1
                break
    return mate, held, nprop


def da_B(m, w, xm, xw, thr_m, thr_w, proposer="M"):
    """Stable matching on live edges (xm>=thr of the man AND xw>=thr of the woman).
    Returns (edge matched per man, edge matched per woman), -1 if unmatched;
    edge indices refer to the original edge arrays."""
    nM, nW = len(thr_m), len(thr_w)
    live = np.nonzero((xm >= thr_m[m]) & (xw >= thr_w[w]))[0]
    if proposer == "M":
        P, R, xP, xR, nP, nR = m[live], w[live], xm[live], xw[live], nM, nW
    else:
        P, R, xP, xR, nP, nR = w[live], m[live], xw[live], xm[live], nW, nM
    o = np.lexsort((-xP, P))
    P, R, xP, xR = P[o], R[o], xP[o], xR[o]
    start = np.zeros(nP + 1, dtype=np.int64)
    np.cumsum(np.bincount(P, minlength=nP), out=start[1:])
    lst = np.arange(len(P), dtype=np.int64)
    mate, held, nprop = _da(start, lst, P, R, xR, nP, nR)
    orig = live[o]
    mateP = np.where(mate >= 0, orig[np.maximum(mate, 0)], -1)
    mateR = np.where(held >= 0, orig[np.maximum(held, 0)], -1)
    return (mateP, mateR) if proposer == "M" else (mateR, mateP)


def count_blocking_B(m, w, xm, xw, thr_m, thr_w, eM, eW):
    """Number of live edges that block the matching (both strictly prefer each other
    to their current situation).  Must be 0 for a stable matching.  In particular no
    live edge is left with both endpoints unmatched (the SPEC 'no carry-over' claim)."""
    vm = np.where(eM >= 0, xm[np.maximum(eM, 0)], -1.0)
    vw = np.where(eW >= 0, xw[np.maximum(eW, 0)], -1.0)
    live = (xm >= thr_m[m]) & (xw >= thr_w[w])
    blk = live & (xm > vm[m]) & (xw > vw[w])
    both_un = live & (vm[m] < 0) & (vw[w] < 0)
    return int(blk.sum()), int(both_un.sum())
