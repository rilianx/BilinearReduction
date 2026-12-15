"""
Greedy Bilinear Reduction via Diagonal Budgeting -- experiment library (revision 1).

All AF2 error widths are computed in closed form (Corollary 1 of the paper):
for a quadratic expression evaluated term by term with AF2 (or standard AA)
using a univariate (Chebyshev) square operator,

    E = sum_i |Q_ii| w_i^2/4 + sum_{i<j} |Q_ij| w_i w_j + sum_blocks alpha (w_i + w_j)^2 / 4

where w_i = wid(x_i).  `check_against_af2_library` verifies this formula against
the AF2 implementation used in the original notebook
(https://github.com/Aluzinus727/affine-arithmetic).
"""
import heapq
import math
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog


# ----------------------------------------------------------------------------
# Instance generators
# ----------------------------------------------------------------------------
def make_instance(n, density, diag_sign, diag_scale, rng,
                  center_range=(-10.0, 10.0), width_range=(0.1, 0.2), diag_mode='abs'):
    """Corrected generator (revision 1). Every call draws a NEW matrix.

    Off-diagonal entries are nonzero with probability `density`, uniform in [-1, 1].
    |Q_ii| ~ U[0, diag_scale]; sign +1 if diag_sign == '+', random +-1 if '+-'.
    Interval centers ~ U[center_range], widths ~ U[width_range].
    diag_mode='row': |Q_ii| ~ U[0, diag_scale * sum_{j!=i} |Q_ij|] (budget scales with
    the bilinear mass of the row, so that it does not vanish relatively as n grows).
    """
    Q = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    mask = rng.random(len(iu[0])) < density
    vals = rng.uniform(-1.0, 1.0, len(iu[0])) * mask
    Q[iu] = vals
    Q = Q + Q.T
    if diag_mode == 'row':
        d = rng.uniform(0.0, 1.0, n) * diag_scale * np.abs(Q).sum(1)
    else:
        d = rng.uniform(0.0, diag_scale, n)
    if diag_sign == '+-':
        d = d * rng.choice([-1.0, 1.0], n)
    Q[np.diag_indices(n)] = d
    m = rng.uniform(center_range[0], center_range[1], n)
    w = rng.uniform(width_range[0], width_range[1], n)
    return Q, m, w


def make_random_Q_original(n, density=0.5, diag_pos_ratio=0.5, max_diag=1.0):
    """Exact copy of the ORIGINAL notebook generator (make_random_Q), including its
    fixed seed: rng = np.random.default_rng(12345) on every call, so every call with
    the same arguments returns the SAME matrix."""
    rng = np.random.default_rng(12345)
    Q = np.zeros((n, n), dtype=float)
    if diag_pos_ratio <= 0:
        pos_idx, neg_idx = [], list(range(n))
    elif diag_pos_ratio >= 1:
        pos_idx, neg_idx = list(range(n)), []
    else:
        pos_count = int(round(diag_pos_ratio * n))
        pos_idx = list(rng.choice(np.arange(n), size=pos_count, replace=False))
        neg_idx = [i for i in range(n) if i not in pos_idx]
    for i in pos_idx:
        Q[i, i] = rng.uniform(0., max_diag)
    for j in neg_idx:
        Q[j, j] = -rng.uniform(0., max_diag)
    for i in range(n):
        for j in range(i + 1, n):
            val = rng.uniform(-1.0, 1.0) if rng.random() < density else 0.0
            Q[i, j] = val
            Q[j, i] = val
    return Q


def random_domains_original(n, min_val, max_val, min_width, max_width, pyrng):
    """Same logic as the original notebook's random_interval/random_domains."""
    m = np.empty(n); w = np.empty(n)
    for i in range(n):
        width = pyrng.uniform(min_width, max_width)
        start = pyrng.uniform(min_val, max_val - width)
        m[i] = start + width / 2; w[i] = width
    return m, w


# ----------------------------------------------------------------------------
# Greedy Diagonal Budgeting (copied from the original notebook,
# reduce_bilinears_double_knapsack, with bookkeeping not needed here removed)
# ----------------------------------------------------------------------------
@dataclass
class Block:
    r: float      # +1 (positive bag) or -1 (negative bag)
    alpha: float  # extracted budget (>0)
    i: int
    j: int
    inner: float  # inner sign = r * sign(Q_ij); block = r*alpha*(x_i + inner*x_j)^2


def greedy_reduction(Q_in: np.ndarray, w: np.ndarray, tol: Optional[float] = None):
    """Algorithm 1 with lazy max-heap. Returns (Q_residual, blocks)."""
    Q = 0.5 * (np.asarray(Q_in, float) + np.asarray(Q_in, float).T)
    n = Q.shape[0]
    if tol is None:
        tol = 1e-12 * max(1.0, np.linalg.norm(Q, 'fro'))
    pos_idx = [i for i in range(n) if Q[i, i] > tol]
    neg_idx = [i for i in range(n) if Q[i, i] < -tol]
    cap = np.zeros(n)
    cap[pos_idx] = Q[pos_idx, pos_idx]
    cap[neg_idx] = -Q[neg_idx, neg_idx]
    heap = []

    def push(i, j, sgn):
        mag = abs(Q[i, j])
        if mag > tol:
            de = 0.5 * min(mag, cap[i], cap[j]) * w[i] * w[j]
            if de > tol:
                heap.append((-de, i, j, sgn))

    for idx, sgn in ((pos_idx, 1.0), (neg_idx, -1.0)):
        sub = Q[np.ix_(idx, idx)] if idx else None
        for a in range(len(idx)):
            for b in range(a + 1, len(idx)):
                if sub[a, b] != 0.0:
                    push(idx[a], idx[b], sgn)
    heapq.heapify(heap)
    blocks: List[Block] = []
    n_pops = 0
    while heap:
        neg_de, i, j, r = heapq.heappop(heap); n_pops += 1
        mag = abs(Q[i, j])
        alpha = min(mag, cap[i], cap[j])
        cur = 0.5 * alpha * w[i] * w[j]
        if cur <= tol:
            continue
        if abs(cur + neg_de) <= 1e-15 * max(1.0, cur):
            s = math.copysign(1.0, Q[i, j])
            Q[i, j] -= s * alpha; Q[j, i] = Q[i, j]
            Q[i, i] -= r * alpha; Q[j, j] -= r * alpha
            cap[i] -= alpha; cap[j] -= alpha
            blocks.append(Block(r, alpha, i, j, r * s))
        else:
            heapq.heappush(heap, (-cur, i, j, r))
    greedy_reduction.last_pops = n_pops
    return Q, blocks


# ----------------------------------------------------------------------------
# Closed-form AF2 errors and enclosures
# ----------------------------------------------------------------------------
def af2_error(Qr: np.ndarray, w: np.ndarray, blocks: List[Block] = ()) -> float:
    """Width of the AF2 approximation error (Corollary 1)."""
    E = float(np.sum(np.abs(np.diag(Qr)) * w ** 2) / 4.0)
    off = np.abs(np.triu(Qr, 1))
    E += float(w @ off @ w)
    for b in blocks:
        E += b.alpha * (w[b.i] + w[b.j]) ** 2 / 4.0
    return E


def af2_error_product_squares(Q: np.ndarray, w: np.ndarray) -> float:
    """Standard AA with squares computed as products x*x (Stolfi's trivial rule:
    error rad(x)^2 in a symmetric noise symbol, width w^2/2)."""
    return float(np.sum(np.abs(np.diag(Q)) * w ** 2) / 2.0 + w @ np.abs(np.triu(Q, 1)) @ w)


def linear_part_width(Q, m, w):
    """Width contributed by the linear part of the AF2 form (identical for all
    rewritings, Corollary 1 item 3): 2 * sum_i |(2Qm)_i| * w_i/2."""
    g = 2.0 * Q @ m
    return float(np.sum(np.abs(g) * w))


def ia_width(Q, m, w):
    """Width of the natural interval extension of
    sum_i Q_ii x_i^2 + sum_{i<j} 2 Q_ij x_i x_j."""
    lo, hi = m - w / 2, m + w / 2
    # squares (exact)
    sq_lo = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(lo ** 2, hi ** 2))
    sq_hi = np.maximum(lo ** 2, hi ** 2)
    d = np.diag(Q)
    tot_lo = np.sum(np.where(d >= 0, d * sq_lo, d * sq_hi))
    tot_hi = np.sum(np.where(d >= 0, d * sq_hi, d * sq_lo))
    iu, ju = np.nonzero(np.triu(Q, 1))
    if len(iu):
        c = 2 * Q[iu, ju]
        P = np.stack([lo[iu] * lo[ju], lo[iu] * hi[ju], hi[iu] * lo[ju], hi[iu] * hi[ju]])
        plo, phi = P.min(0), P.max(0)
        tot_lo += np.sum(np.where(c >= 0, c * plo, c * phi))
        tot_hi += np.sum(np.where(c >= 0, c * phi, c * plo))
    return float(tot_hi - tot_lo)


def spectral_error(Q, w):
    """Rewriting x'Qx = sum_k lambda_k (v_k'x)^2 with univariate squares:
    error = sum_k |lambda_k| (sum_i |V_ik| w_i/2)^2."""
    lam, V = np.linalg.eigh(Q)
    R = np.abs(V).T @ (w / 2.0)
    return float(np.sum(np.abs(lam) * R ** 2))


# ----------------------------------------------------------------------------
# LP baselines
# ----------------------------------------------------------------------------
def lp_restricted(Q, w):
    """Optimal budget allocation with the SAME structure as the greedy algorithm
    (same-bag pairs, sign-consistent blocks, alpha within the budgets):
        max sum_e alpha_e w_i w_j / 2
        s.t. sum_{e ni i} alpha_e <= |Q_ii|,  0 <= alpha_e <= |Q_ij|.
    By Corollary 1 the error is E_std - optimum. Returns the error."""
    n = Q.shape[0]
    d = np.diag(Q)
    iu, ju = np.nonzero(np.triu(Q, 1))
    keep = (np.sign(d[iu]) == np.sign(d[ju])) & (d[iu] != 0)
    iu, ju = iu[keep], ju[keep]
    E_std = af2_error(Q, w)
    if len(iu) == 0:
        return E_std
    m = len(iu)
    gain = 0.5 * w[iu] * w[ju]
    rows = np.concatenate([iu, ju]); cols = np.concatenate([np.arange(m), np.arange(m)])
    A = sp.csr_matrix((np.ones(2 * m), (rows, cols)), shape=(n, m))
    res = linprog(-gain, A_ub=A, b_ub=np.abs(d), bounds=list(zip(np.zeros(m), np.abs(Q[iu, ju]))),
                  method='highs')
    assert res.status == 0, res.message
    return E_std + res.fun


def lp_unrestricted(Q, w):
    """Optimal decomposition x'Qx = x'Q'x + sum r*beta*(x_i + sigma x_j)^2 over all
    nonzero off-diagonal pairs and all four block types (no bag or budget
    restriction), minimizing the closed-form AF2 error. Returns the error."""
    n = Q.shape[0]
    iu, ju = np.nonzero(np.triu(Q, 1))
    m = len(iu)
    if m == 0:
        return af2_error(Q, w)
    types = [(1, 1), (1, -1), (-1, 1), (-1, -1)]  # (r, sigma)
    nb = 4 * m
    # variable layout: beta (nb) | u (n) | v (m)
    nv = nb + n + m
    c = np.zeros(nv)
    for t in range(4):
        c[t * m:(t + 1) * m] = (w[iu] + w[ju]) ** 2 / 4.0
    c[nb:nb + n] = w ** 2 / 4.0
    c[nb + n:] = w[iu] * w[ju]
    rows, cols, vals = [], [], []
    b = []
    r_ = 0
    d = np.diag(Q)
    # diagonal: D_i = sum_t r_t beta_{e,t} over e incident to i
    # u_i >= Q_ii - D_i  ->  -u_i - D_i <= -Q_ii ;  u_i >= D_i - Q_ii -> -u_i + D_i <= Q_ii
    for sgn in (+1, -1):
        for t, (r, s) in enumerate(types):
            for endpoint in (iu, ju):
                rows.append(r_ + endpoint); cols.append(t * m + np.arange(m)); vals.append(np.full(m, -sgn * r * 1.0))
        rows.append(r_ + np.arange(n)); cols.append(nb + np.arange(n)); vals.append(-np.ones(n))
        b.append(-sgn * d)
        r_ += n
    # off-diagonal: O_e = sum_t r_t s_t beta_{e,t};  v_e >= +-(Q_e - O_e)
    Qe = Q[iu, ju]
    for sgn in (+1, -1):
        for t, (r, s) in enumerate(types):
            rows.append(r_ + np.arange(m)); cols.append(t * m + np.arange(m)); vals.append(np.full(m, -sgn * r * s * 1.0))
        rows.append(r_ + np.arange(m)); cols.append(nb + n + np.arange(m)); vals.append(-np.ones(m))
        b.append(-sgn * Qe)
        r_ += m
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(r_, nv))
    res = linprog(c, A_ub=A, b_ub=np.concatenate(b), bounds=(0, None), method='highs')
    assert res.status == 0, res.message
    return float(res.fun)


# ----------------------------------------------------------------------------
# Exact ranges with SCIP
# ----------------------------------------------------------------------------
def scip_range(Q, c, lo, hi, tlim=60.0):
    """Exact range of g(x) = x'Qx - c'x over the box [lo, hi] (two global solves).
    Returns dict with primal/dual bounds and statuses. The true width W* satisfies
    W_inner <= W* <= W_outer."""
    from pyscipopt import Model, quicksum
    n = len(lo)
    out = {}
    iu, ju = np.nonzero(np.triu(Q, 1))
    for sense in ('min', 'max'):
        mdl = Model(); mdl.hideOutput()
        x = [mdl.addVar(lb=float(lo[i]), ub=float(hi[i])) for i in range(n)]
        t = mdl.addVar(lb=None, ub=None)
        expr = quicksum(float(Q[i, i]) * x[i] * x[i] for i in range(n) if Q[i, i] != 0) \
            + quicksum(2.0 * float(Q[i, j]) * x[i] * x[j] for i, j in zip(iu, ju)) \
            - quicksum(float(c[i]) * x[i] for i in range(n) if c[i] != 0)
        if sense == 'min':
            mdl.addCons(t >= expr); mdl.setObjective(t, 'minimize')
        else:
            mdl.addCons(t <= expr); mdl.setObjective(t, 'maximize')
        mdl.setParam('limits/time', tlim)
        mdl.setParam('limits/gap', 1e-9)
        mdl.setParam('limits/absgap', 1e-9)
        mdl.optimize()
        out[sense] = (mdl.getPrimalbound(), mdl.getDualbound(), mdl.getStatus(), mdl.getSolvingTime())
    W_inner = out['max'][0] - out['min'][0]
    W_outer = out['max'][1] - out['min'][1]
    ok = out['min'][2] == 'optimal' and out['max'][2] == 'optimal'
    return dict(W_inner=W_inner, W_outer=W_outer, exact=ok,
                t=out['min'][3] + out['max'][3])


# ----------------------------------------------------------------------------
# Verification against the AF2 library of the original notebook
# ----------------------------------------------------------------------------
def load_af2_library(path):
    import sys, types, importlib.util
    if 'pyibex' not in sys.modules:
        pyibex = types.ModuleType('pyibex')
        class Interval:  # only used by division, never called here
            def __init__(s, a, b): s.a, s.b = a, b
        pyibex.Interval = Interval; sys.modules['pyibex'] = pyibex
    solvers = types.ModuleType('solvers'); base = types.ModuleType('solvers.base')
    class Operable: pass
    base.Operable = Operable
    sys.modules.setdefault('solvers', solvers); sys.modules['solvers.base'] = base
    spec = importlib.util.spec_from_file_location('af2lib', path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.AF2


def af2_library_error(AF2, Qr, m, w, blocks=()):
    import io, contextlib
    n = len(w)
    X = [AF2(base=float(m[i]), epsilons={i + 1: float(w[i] / 2)}) for i in range(n)]
    tot = AF2(base=0.0, epsilons={})
    with contextlib.redirect_stdout(io.StringIO()):
        for i in range(n):
            if Qr[i, i] != 0:
                tot = tot + float(Qr[i, i]) * (X[i] ** 2)
            for j in range(i + 1, n):
                if Qr[i, j] != 0:
                    tot = tot + float(2 * Qr[i, j]) * (X[i] * X[j])
        for b in blocks:
            tot = tot + float(b.r * b.alpha) * ((X[b.i] + float(b.inner) * X[b.j]) ** 2)
    return 2 * tot.non_affine + tot.non_affine_p + tot.non_affine_n
