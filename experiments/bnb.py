"""
Moore-Skelboe interval branch-and-bound for  min f(x) = x'Qx + c'x  over a box,
with lower bounds from AF2 (as in Messine & Touhami 2006, Sect. 6).

Lower bound of f on a box with center m and radius r (AF2, univariate squares):
    LB = f(m) - sum_i |g_i| r_i - E_low,   g = 2 Q m + c,
    E_low = sum_{Q'_ii < 0} |Q'_ii| r_i^2 + sum_{i<j} 2 |Q'_ij| r_i r_j + sum_{blocks, r=-1} alpha (r_i + r_j)^2
(the error of a convex square, in eps+, only affects the upper bound).

Bounding modes:
  'std'        : term-by-term evaluation (Q' = Q, no blocks)
  'greedy'     : Algorithm 1 recomputed on every box (it depends on the widths)
  'greedy_root': Algorithm 1 computed once with the root widths, the same rewriting reused on every box
  'ia'         : natural interval extension of x'Qx + c'x
"""
import heapq
import time

import numpy as np

import bilred as B


def _elow(Qr, r, blocks):
    d = np.diag(Qr)
    E = float(np.sum(np.where(d < 0, -d, 0.0) * r * r))
    E += float(r @ np.abs(np.triu(Qr, 1)) @ r) * 2.0
    for b in blocks:
        if b.r < 0:
            E += b.alpha * (r[b.i] + r[b.j]) ** 2
    return E


def _ia_lb(Q, c, lo, hi):
    d = np.diag(Q)
    sq_lo = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo ** 2, hi ** 2))
    sq_hi = np.maximum(lo ** 2, hi ** 2)
    lb = np.sum(np.where(d >= 0, d * sq_lo, d * sq_hi))
    iu, ju = np.nonzero(np.triu(Q, 1))
    if len(iu):
        cc = 2 * Q[iu, ju]
        P = np.stack([lo[iu] * lo[ju], lo[iu] * hi[ju], hi[iu] * lo[ju], hi[iu] * hi[ju]])
        lb += np.sum(np.where(cc >= 0, cc * P.min(0), cc * P.max(0)))
    lb += np.sum(np.where(c >= 0, c * lo, c * hi))
    return float(lb)


def solve(Q, c, lo, hi, mode='std', eps_abs=1e-4, eps_rel=1e-6, max_iter=200000, time_limit=600.0):
    Q = 0.5 * (Q + Q.T)
    f = lambda x: float(x @ Q @ x + c @ x)
    root_rewrite = None
    if mode == 'greedy_root':
        root_rewrite = B.greedy_reduction(Q, hi - lo)

    def lower(lo_, hi_):
        m = 0.5 * (lo_ + hi_); r = 0.5 * (hi_ - lo_)
        if mode == 'ia':
            return _ia_lb(Q, c, lo_, hi_), m
        g = 2.0 * Q @ m + c
        if mode == 'std':
            Qr, blocks = Q, ()
        elif mode == 'greedy':
            Qr, blocks = B.greedy_reduction(Q, 2 * r)
        else:
            Qr, blocks = root_rewrite
        return f(m) - float(np.abs(g) @ r) - _elow(Qr, r, blocks), m

    t0 = time.perf_counter()
    lb0, m0 = lower(lo, hi)
    ub = f(m0); heap = [(lb0, 0, lo, hi)]; cnt = 1; it = 0; max_list = 1
    status = 'optimal'
    while heap:
        lb, _, l, h = heap[0]
        if ub - lb <= max(eps_abs, eps_rel * abs(ub)):
            break
        if it >= max_iter or time.perf_counter() - t0 > time_limit:
            status = 'limit'; break
        heapq.heappop(heap); it += 1
        k = int(np.argmax(h - l)); mid = 0.5 * (l[k] + h[k])
        h1 = h.copy(); h1[k] = mid
        l2 = l.copy(); l2[k] = mid
        for cl, ch in ((l, h1), (l2, h)):
            clb, cm = lower(cl, ch)
            fv = f(cm)
            if fv < ub:
                ub = fv
            if clb <= ub - max(eps_abs, eps_rel * abs(ub)):
                heapq.heappush(heap, (clb, cnt, cl, ch)); cnt += 1
        max_list = max(max_list, len(heap))
    gap = ub - (heap[0][0] if heap else ub)
    return dict(status=status, ub=ub, gap=gap, iters=it, max_list=max_list, time=time.perf_counter() - t0)
