"""
Experiments of the revised manuscript.

  python run.py check   --out results/check.csv          # closed form vs AF2 library
  python run.py old     --out results/old_generator.csv  # original generator (fixed seed bug) + exact ranges
  python run.py small   --out results/small.csv          # corrected generator, n<=20, exact ranges (SCIP)
  python run.py large   --out results/large.csv          # n=50..1000, error reduction + timings

Every suite is resumable: rows already present in --out are skipped.
Each instance has its own seed (derived from the suite, configuration and index),
so any single row can be regenerated independently.
"""
import argparse
import csv
import os
import random
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bilred as B  # noqa: E402

# configuration groups of Table 1 (density, diagonal sign, diagonal scale)
GROUPS = [
    ('rho0.5_pos_normal', 0.5, '+', 1.0),
    ('rho0.2_pos_normal', 0.2, '+', 1.0),
    ('rho0.9_pos_normal', 0.9, '+', 1.0),
    ('rho0.5_mix_normal', 0.5, '+-', 1.0),
    ('rho0.5_pos_strong', 0.5, '+', 2.0),
    ('rho0.5_pos_weak',   0.5, '+', 0.5),
    ('rho0.5_pos_row',    0.5, '+', 1.0),   # |Q_ii| ~ U[0, sum_j |Q_ij|]
    ('rho0.5_mix_row',    0.5, '+-', 1.0),
]


def diag_mode(group):
    return 'row' if group.endswith('_row') else 'abs'


def seed_of(*parts):
    return zlib.crc32('|'.join(map(str, parts)).encode())


def all_methods(Q, m, w, lp_unres_max_n=150, timing=False):
    """Returns dict of AF2 error widths (and timings) for every method."""
    out = {}
    t0 = time.perf_counter(); Qr, blocks = B.greedy_reduction(Q, w); t_greedy = time.perf_counter() - t0
    out['E_std'] = B.af2_error(Q, w)
    out['E_greedy'] = B.af2_error(Qr, w, blocks)
    out['pred_reduction'] = sum(b.alpha * w[b.i] * w[b.j] / 2 for b in blocks)
    out['n_blocks'] = len(blocks)
    out['heap_pops'] = B.greedy_reduction.last_pops
    out['E_aa_prod'] = B.af2_error_product_squares(Q, w)
    t0 = time.perf_counter(); out['E_spectral'] = B.spectral_error(Q, w); t_spec = time.perf_counter() - t0
    t0 = time.perf_counter(); out['E_lp_restr'] = B.lp_restricted(Q, w); t_lpr = time.perf_counter() - t0
    if len(w) <= lp_unres_max_n:
        t0 = time.perf_counter(); out['E_lp_unres'] = B.lp_unrestricted(Q, w); t_lpu = time.perf_counter() - t0
    else:
        out['E_lp_unres'] = float('nan'); t_lpu = float('nan')
    out['lin_width'] = B.linear_part_width(Q, m, w)
    out['W_ia'] = B.ia_width(Q, m, w)
    out['nnz_offdiag'] = int(np.count_nonzero(np.triu(Q, 1)))
    if timing:
        out.update(t_greedy=t_greedy, t_spectral=t_spec, t_lp_restr=t_lpr, t_lp_unres=t_lpu)
        # cost of one AF2 evaluation of each representation (vectorized):
        # original / rewritten: linear part (Q m) + closed-form error; spectral: V' m and |V|' r
        t0 = time.perf_counter()
        for _ in range(5):
            B.linear_part_width(Q, m, w); B.af2_error(Qr, w, blocks)
        out['t_eval_rewritten'] = (time.perf_counter() - t0) / 5
        lam, V = np.linalg.eigh(Q)
        t0 = time.perf_counter()
        for _ in range(5):
            y = V.T @ m; R = np.abs(V).T @ (w / 2); float(np.sum(np.abs(lam) * R ** 2)) + float(np.sum(np.abs(2 * lam * y) * R))
        out['t_eval_spectral'] = (time.perf_counter() - t0) / 5
    return out


def exact_ranges(Q, m, w, tlim):
    lo, hi = m - w / 2, m + w / 2
    g = 2.0 * Q @ m
    rg = B.scip_range(Q, g, lo, hi, tlim)      # range of f - L (L = AF2 linear part)
    rf = B.scip_range(Q, np.zeros_like(m), lo, hi, tlim)  # range of f
    return {'Wg_inner': rg['W_inner'], 'Wg_outer': rg['W_outer'], 'g_exact': rg['exact'],
            'Wf_inner': rf['W_inner'], 'Wf_outer': rf['W_outer'], 'f_exact': rf['exact'],
            't_scip': rg['t'] + rf['t']}


# --------------------------------------------------------------------- tasks
def task_small(args, suite='small', centers=(-10.0, 10.0), widths=(0.1, 0.2)):
    group, dens, dsign, dscale, n, k, tlim = args
    rng = np.random.default_rng(seed_of(suite, group, n, k))
    Q, m, w = B.make_instance(n, dens, dsign, dscale, rng, center_range=centers, width_range=widths,
                              diag_mode=diag_mode(group))
    row = dict(suite=suite, group=group, density=dens, diag_sign=dsign, diag_scale=dscale, n=n, k=k)
    row.update(all_methods(Q, m, w))
    row.update(exact_ranges(Q, m, w, tlim))
    return row


# original notebook configurations (cells 11-16)
OLD = [
    ('rho0.5_pos_normal', dict(density=0.5, diag_pos_ratio=1.0, max_diag=1.0), (0, 10), 30),
    ('rho0.2_pos_normal', dict(density=0.2, diag_pos_ratio=1.0, max_diag=1.0), (0, 10), 30),
    ('rho0.9_pos_normal', dict(density=0.9, diag_pos_ratio=1.0, max_diag=1.0), (0, 10), 30),
    ('rho0.5_mix_normal', dict(density=0.5, diag_pos_ratio=0.5, max_diag=1.0), (-10, 10), 30),
    ('rho0.5_pos_strong', dict(density=0.5, diag_pos_ratio=1.0, max_diag=4.0), (-10, 10), 10),
    ('rho0.5_pos_weak',   dict(density=0.5, diag_pos_ratio=1.0, max_diag=0.5), (-10, 10), 10),
]


def task_wide(args):
    """Boxes near a stationary region: centers in [-1, 1], widths in [0.5, 2]."""
    return task_small(args, suite='wide', centers=(-1.0, 1.0), widths=(0.5, 2.0))


def task_old(args):
    group, kw, (vmin, vmax), n, k, tlim = args
    Q = B.make_random_Q_original(n, **kw)
    pyrng = random.Random(seed_of('old', group, n, k))
    m, w = B.random_domains_original(n, vmin, vmax, 0.1, 0.2, pyrng)
    row = dict(suite='old', group=group, n=n, k=k, density=kw['density'], max_diag=kw['max_diag'],
               diag_pos_ratio=kw['diag_pos_ratio'])
    row['E_std'] = B.af2_error(Q, w)
    Qr, blocks = B.greedy_reduction(Q, w)
    row['E_greedy'] = B.af2_error(Qr, w, blocks)
    lo, hi = m - w / 2, m + w / 2
    rg = B.scip_range(Q, 2.0 * Q @ m, lo, hi, tlim)
    row.update(Wg_inner=rg['W_inner'], Wg_outer=rg['W_outer'], g_exact=rg['exact'])
    return row


def task_large(args):
    group, dens, dsign, dscale, n, k = args
    rng = np.random.default_rng(seed_of('large', group, n, k))
    Q, m, w = B.make_instance(n, dens, dsign, dscale, rng, diag_mode=diag_mode(group))
    row = dict(suite='large', group=group, density=dens, diag_sign=dsign, diag_scale=dscale, n=n, k=k)
    row.update(all_methods(Q, m, w, timing=True))
    return row


def task_lpfree(args):
    """LP-free (and Greedy, LP) on the same instances as the large suite, with timings."""
    group, dens, dsign, dscale, n, k = args
    rng = np.random.default_rng(seed_of('large', group, n, k))
    Q, m, w = B.make_instance(n, dens, dsign, dscale, rng, diag_mode=diag_mode(group))
    row = dict(suite='lpfree', group=group, n=n, k=k, E_std=B.af2_error(Q, w))
    t0 = time.perf_counter(); Qr, blocks = B.greedy_reduction(Q, w); row['t_greedy'] = time.perf_counter() - t0
    row['E_greedy'] = B.af2_error(Qr, w, blocks)
    t0 = time.perf_counter(); row['E_lp_restr'] = B.lp_restricted(Q, w); row['t_lp_restr'] = time.perf_counter() - t0
    t0 = time.perf_counter(); row['E_lp_unres'] = B.lp_unrestricted(Q, w); row['t_lp_unres'] = time.perf_counter() - t0
    row['nnz_offdiag'] = int(np.count_nonzero(np.triu(Q, 1)))
    return row


def task_bnb(args):
    """Moore-Skelboe B&B on random nonconvex QPs, box [-1,1]^n, c ~ U[-1,1]."""
    import bnb
    group, dens, dsign, dscale, n, k, tlim = args
    rng = np.random.default_rng(seed_of('bnb', group, n, k))
    Q, _, _ = B.make_instance(n, dens, dsign, dscale, rng, diag_mode=diag_mode(group))
    c = rng.uniform(-1, 1, n); lo, hi = -np.ones(n), np.ones(n)
    row = dict(group=group, n=n, k=k, nonconvex=bool(np.linalg.eigvalsh(Q).min() < -1e-9))
    for mode in ('std', 'greedy_root', 'greedy'):
        r = bnb.solve(Q, c, lo, hi, mode=mode, eps_abs=1e-4, eps_rel=1e-4, max_iter=10**6, time_limit=tlim)
        for key, v in r.items():
            row[f'{mode}_{key}'] = v
    return row


def task_check(args):
    n, dens, dsign, k, libpath = args
    rng = np.random.default_rng(seed_of('check', n, dens, dsign, k))
    Q, m, w = B.make_instance(n, dens, dsign, 1.0, rng)
    AF2 = B.load_af2_library(libpath)
    Qr, blocks = B.greedy_reduction(Q, w)
    return dict(n=n, density=dens, diag_sign=dsign, k=k,
                E_std=B.af2_error(Q, w), E_std_lib=B.af2_library_error(AF2, Q, m, w),
                E_greedy=B.af2_error(Qr, w, blocks), E_greedy_lib=B.af2_library_error(AF2, Qr, m, w, blocks))


# --------------------------------------------------------------------- driver
def run(tasks, fn, out, key, workers):
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for r in csv.DictReader(f):
                done.add(tuple(str(r[c]) for c in key))
    todo = [t for t in tasks if tuple(str(x) for x in t[1](t[0])) not in done]
    print(f'{len(tasks)} tasks, {len(done)} already done, {len(todo)} to run', flush=True)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    header = None
    if os.path.exists(out):
        with open(out) as f:
            header = next(csv.reader(f), None)
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for i, row in enumerate(ex.map(fn, [t[0] for t in todo], chunksize=1)):
            if header is None:
                header = list(row.keys())
                with open(out, 'w', newline='') as f:
                    csv.writer(f).writerow(header)
            with open(out, 'a', newline='') as f:
                csv.DictWriter(f, header, extrasaction='ignore').writerow(row)
            if (i + 1) % 50 == 0 or i + 1 == len(todo):
                print(f'  {i + 1}/{len(todo)} done, {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('suite', choices=['check', 'old', 'small', 'large', 'wide', 'lpfree', 'bnb'])
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--instances', type=int, default=100)
    ap.add_argument('--tlim', type=float, default=60.0)
    ap.add_argument('--sizes', type=str, default=None)
    ap.add_argument('--af2lib', type=str, default='')
    ap.add_argument('--groups', type=str, default=None, help='comma-separated subset of groups (large suite)')
    a = ap.parse_args()
    if a.suite == 'small':
        sizes = [int(s) for s in (a.sizes or '3,5,10,15,20').split(',')]
        tasks = [((g, d, s, c, n, k, a.tlim), lambda t: (t[0], t[4], t[5]))
                 for g, d, s, c in GROUPS for n in sizes for k in range(a.instances)]
        run(tasks, task_small, a.out, ['group', 'n', 'k'], a.workers)
    elif a.suite == 'wide':
        sizes = [int(s) for s in (a.sizes or '3,5,10,15').split(',')]
        groups = [g for g in GROUPS if g[0] in ('rho0.5_pos_normal', 'rho0.5_mix_normal', 'rho0.5_pos_row')]
        tasks = [((g, d, s, c, n, k, a.tlim), lambda t: (t[0], t[4], t[5]))
                 for g, d, s, c in groups for n in sizes for k in range(a.instances)]
        run(tasks, task_wide, a.out, ['group', 'n', 'k'], a.workers)
    elif a.suite == 'old':
        sizes = [int(s) for s in (a.sizes or '3,5,10').split(',')]
        tasks = [((g, kw, vr, n, k, a.tlim), lambda t: (t[0], t[3], t[4]))
                 for g, kw, vr, ninst in OLD for n in sizes for k in range(ninst)]
        run(tasks, task_old, a.out, ['group', 'n', 'k'], a.workers)
    elif a.suite == 'large':
        sizes = [int(s) for s in (a.sizes or '50,100,200,500,1000').split(',')]
        groups = [g for g in GROUPS if g[0] in ('rho0.5_pos_normal', 'rho0.2_pos_normal',
                                                 'rho0.9_pos_normal', 'rho0.5_mix_normal',
                                                 'rho0.5_pos_row', 'rho0.5_mix_row')]
        if a.groups:
            groups = [g for g in groups if g[0] in a.groups.split(',')]
        tasks = [((g, d, s, c, n, k), lambda t: (t[0], t[4], t[5]))
                 for g, d, s, c in groups for n in sizes for k in range(a.instances)]
        run(tasks, task_large, a.out, ['group', 'n', 'k'], a.workers)
    elif a.suite == 'lpfree':
        sizes = [int(s) for s in (a.sizes or '200').split(',')]
        groups = [g for g in GROUPS if g[0] in (a.groups or 'rho0.5_pos_row,rho0.5_mix_row,rho0.5_pos_normal').split(',')]
        tasks = [((g, d, s, c, n, k), lambda t: (t[0], t[4], t[5]))
                 for g, d, s, c in groups for n in sizes for k in range(a.instances)]
        run(tasks, task_lpfree, a.out, ['group', 'n', 'k'], a.workers)
    elif a.suite == 'bnb':
        sizes = [int(s) for s in (a.sizes or '4,6,8,10,12').split(',')]
        groups = [g for g in GROUPS if g[0] in ('rho0.5_pos_normal', 'rho0.5_mix_normal', 'rho0.5_pos_row', 'rho0.5_mix_row')]
        tasks = [((g, d, s, c, n, k, a.tlim), lambda t: (t[0], t[4], t[5]))
                 for g, d, s, c in groups for n in sizes for k in range(a.instances)]
        run(tasks, task_bnb, a.out, ['group', 'n', 'k'], a.workers)
    elif a.suite == 'check':
        tasks = [((n, d, s, k, a.af2lib), lambda t: (t[0], t[1], t[2], t[3]))
                 for n in (3, 5, 10, 20) for d in (0.2, 0.5, 0.9) for s in ('+', '+-') for k in range(10)]
        run(tasks, task_check, a.out, ['n', 'density', 'diag_sign', 'k'], a.workers)


if __name__ == '__main__':
    main()
