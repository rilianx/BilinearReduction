"""Thickness of the AF2 error term (linearization slab) of compositions of random quadratic forms,
term by term (std) and rewritten (rw), against the minimal thickness for the same linear part,
i.e. the exact range of f(x) - L(x) over the box (computed with SCIP).
Usage: python scope_linearization.py OUT.csv GROUP[,GROUP...] [TLIM]
"""
import sys, io, os, contextlib, math, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bilred as B, run as R
from pyscipopt import Model, quicksum, exp as sexp, sin as ssin, cos as scos

AF2 = B.load_af2_library("/home/claude/ext/affine-arithmetic/solvers/af2.py")
G = {g[0]: g for g in R.GROUPS}


def build(Qr, blocks, X):
    n = len(X); tot = AF2(base=0.0, epsilons={})
    for i in range(n):
        if Qr[i, i] != 0: tot = tot + float(Qr[i, i]) * (X[i] ** 2)
        for j in range(i + 1, n):
            if Qr[i, j] != 0: tot = tot + float(2 * Qr[i, j]) * (X[i] * X[j])
    for b in blocks: tot = tot + float(b.r * b.alpha) * ((X[b.i] + float(b.inner) * X[b.j]) ** 2)
    return tot


def qexpr(Q, x):
    n = len(x); iu, ju = np.nonzero(np.triu(Q, 1))
    return quicksum(float(Q[i, i]) * x[i] * x[i] for i in range(n) if Q[i, i] != 0) + \
        quicksum(2.0 * float(Q[i, j]) * x[i] * x[j] for i, j in zip(iu, ju))


def slab_opt(kind, Q1, Q2, lam, lo, hi, m, r, z, tlim):
    vals, ok = [], True
    for sense in ('min', 'max'):
        mdl = Model(); mdl.hideOutput(); n = len(lo)
        x = [mdl.addVar(lb=float(lo[i]), ub=float(hi[i])) for i in range(n)]
        u = mdl.addVar(lb=None, ub=None); mdl.addCons(u == qexpr(Q1, x)); t = mdl.addVar(lb=None, ub=None)
        if kind == 'q': f = u
        elif kind == 'prod':
            v = mdl.addVar(lb=None, ub=None); mdl.addCons(v == qexpr(Q2, x)); f = u * v
        elif kind == 'exp': f = sexp(lam * u)
        elif kind == 'sin': f = ssin(lam * u)
        else: f = scos(lam * u)
        L = quicksum(float(z.epsilons.get(i + 1, 0.0)) * (x[i] - float(m[i])) / float(r[i]) for i in range(n))
        if sense == 'min': mdl.addCons(t >= f - L); mdl.setObjective(t, 'minimize')
        else: mdl.addCons(t <= f - L); mdl.setObjective(t, 'maximize')
        mdl.setParam('limits/time', tlim); mdl.setParam('limits/gap', 1e-9); mdl.setParam('limits/absgap', 1e-9)
        mdl.optimize()
        vals.append((mdl.getPrimalbound(), mdl.getDualbound())); ok &= mdl.getStatus() == 'optimal'
    # inner (primal) and outer (dual) estimates of the exact width
    return vals[1][0] - vals[0][0], vals[1][1] - vals[0][1], ok


thick = lambda z: 2 * z.non_affine + z.non_affine_p + z.non_affine_n


def _crit(fname, alpha, a, b):
    """Points of [a, b] where the derivative of sin (cos) equals alpha."""
    if abs(alpha) > 1:
        return []
    if fname == 'sin':                       # cos u = alpha
        base = [math.acos(alpha), -math.acos(alpha)]
    else:                                    # -sin u = alpha
        base = [math.asin(-alpha), math.pi - math.asin(-alpha)]
    pts = []
    for u0 in base:
        k0 = math.ceil((a - u0) / (2 * math.pi))
        u = u0 + 2 * math.pi * k0
        while u <= b:
            pts.append(u); u += 2 * math.pi
    return pts


def af2_trig(z, fname):
    """AF2 evaluation of sin(z) or cos(z) with the secant slope on the range [a, b] of z:
    f(u) = alpha*u + c + e, where [c - r, c + r] is the exact range of f(u) - alpha*u on [a, b]
    (min-range style linearization, valid for any affine form z)."""
    f = math.sin if fname == 'sin' else math.cos
    a, b = z.get_range()
    if b - a < 1e-300:
        alpha = 0.0
    else:
        alpha = (f(b) - f(a)) / (b - a)
    pts = [a, b] + _crit(fname, alpha, a, b)
    g = [f(u) - alpha * u for u in pts]
    lo, hi = min(g), max(g)
    out = alpha * z + (0.5 * (lo + hi))
    out.non_affine += 0.5 * (hi - lo) * (1 + 1e-12) + 1e-15   # outward rounding margin
    return out


_sin = lambda z: af2_trig(z, 'sin')
_cos = lambda z: af2_trig(z, 'cos')


def main():
    out, groups = sys.argv[1], sys.argv[2].split(',')
    tlim = float(sys.argv[3]) if len(sys.argv) > 3 else 10.0
    done = set()
    if os.path.exists(out):
        d0 = pd.read_csv(out); done = set(zip(d0.group, d0.n, d0.k))
    for g in groups:
        _, d, s, sc = G[g]
        for n in (5, 10):
            for k in range(30):
                if (g, n, k) in done: continue
                t0 = time.time()
                rng = np.random.default_rng(R.seed_of('scope', g, n, k))
                Q1, m, w = B.make_instance(n, d, s, sc, rng, center_range=(-1, 1), width_range=(0.5, 2.0), diag_mode=R.diag_mode(g))
                Q2, _, _ = B.make_instance(n, d, s, sc, rng, diag_mode=R.diag_mode(g))
                lo, hi, r = m - w / 2, m + w / 2, w / 2; lam = 1.0 / max(1.0, float(np.abs(Q1).sum()))
                row = dict(group=g, n=n, k=k)
                for mode in ('std', 'rw'):
                    with contextlib.redirect_stdout(io.StringIO()):
                        X = [AF2(base=float(m[i]), epsilons={i + 1: float(r[i])}) for i in range(n)]
                        if mode == 'std': q1 = build(Q1, [], X); q2 = build(Q2, [], X)
                        else:
                            A1, b1 = B.greedy_reduction(Q1, w); A2, b2 = B.greedy_reduction(Q2, w)
                            q1 = build(A1, b1, X); q2 = build(A2, b2, X)
                        zs = {'q': q1, 'prod': q1 * q2, 'exp': (lam * q1).chebyshev_approximation(math.exp, math.log),
                              'sin': _sin(lam * q1), 'cos': _cos(lam * q1)}
                    for kind, z in zs.items():
                        Wi, Wo, ok = slab_opt(kind, Q1, Q2, lam, lo, hi, m, r, z, tlim)
                        row.update({f'E_{kind}_{mode}': thick(z), f'Wi_{kind}_{mode}': Wi, f'Wo_{kind}_{mode}': Wo, f'ok_{kind}_{mode}': ok})
                row['time'] = time.time() - t0
                pd.DataFrame([row]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
                print(g, n, k, round(row['time'], 1), flush=True)


if __name__ == '__main__':
    main()
