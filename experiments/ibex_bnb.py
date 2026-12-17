"""ibexopt (ibex_best) on the random nonconvex QPs of the B&B experiment.

Each instance is written twice (term-by-term objective and rewritten objective,
rewriting computed once on the initial box) and solved with the same settings:
  ibexopt --lin=art --arith=<arith> -r <eps> -a <eps> -t <tlim>
Usage: python ibex_bnb.py OUT.csv [--arith splus] [--sizes 4,6,8,10,12] [--instances 20]
"""
import argparse, os, re, subprocess, sys, tempfile, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bilred as B
import ibex_bch as W
from run import GROUPS, diag_mode, seed_of

IBEXOPT = os.environ.get('IBEXOPT', '/home/claude/ibex_best/build/bin/ibexopt')


def parse(out):
    r = {}
    m = re.search(r'f\* in\s*\[([^,]+),([^\]]+)\]', out)
    if m:
        r['lb'], r['ub'] = float(m.group(1)), float(m.group(2))
    m = re.search(r'number of cells:\s*([0-9]+)', out); r['cells'] = int(m.group(1)) if m else np.nan
    m = re.search(r'cpu time used:\s*([0-9.eE+-]+)', out); r['time'] = float(m.group(1)) if m else np.nan
    o = re.sub(r'\x1b\[[0-9;]*m', '', out).lower()
    if 'optimization successful' in o:
        r['status'] = 'optimal'
    elif 'time limit' in o:
        r['status'] = 'timeout'
    elif 'unreached precision' in o:
        r['status'] = 'unreached'
    elif 'infeasible' in o:
        r['status'] = 'infeasible'
    else:
        r['status'] = 'other'
    return r


def solve(path, arith, eps, tlim, lin='art', art_goal=None):
    cmd = [IBEXOPT, f'--lin={lin}', f'--arith={arith}', '-r', str(eps), '-a', str(eps), '-t', str(tlim), path]
    t0 = time.perf_counter()
    env = dict(os.environ)
    if art_goal:
        env['IBEX_ART_GOAL'] = art_goal
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=tlim * 3 + 60)
    r = parse(p.stdout + p.stderr)
    r['wall'] = time.perf_counter() - t0
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out'); ap.add_argument('--arith', default='splus')
    ap.add_argument('--sizes', default='4,6,8,10,12'); ap.add_argument('--instances', type=int, default=20)
    ap.add_argument('--eps', type=float, default=1e-4); ap.add_argument('--tlim', type=float, default=60)
    ap.add_argument('--groups', default='rho0.5_pos_normal,rho0.5_mix_normal,rho0.5_pos_row,rho0.5_mix_row')
    ap.add_argument('--artonly', action='store_true', help='solve the term-by-term model, with the rewritten objective used only by the affine relaxation (needs IBEX_ART_GOAL support)')
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        d0 = pd.read_csv(a.out); done = set(zip(d0.group, d0.n, d0.k))
    groups = [g for g in GROUPS if g[0] in a.groups.split(',')]
    tmp = tempfile.mkdtemp()
    for g, dens, dsign, dscale in groups:
        for n in map(int, a.sizes.split(',')):
            for k in range(a.instances):
                if (g, n, k) in done:
                    continue
                rng = np.random.default_rng(seed_of('bnb', g, n, k))
                Q, _, _ = B.make_instance(n, dens, dsign, dscale, rng, diag_mode=diag_mode(g))
                c = rng.uniform(-1, 1, n); lo, hi = -np.ones(n), np.ones(n)
                row = dict(group=g, n=n, k=k, arith=a.arith)
                if a.artonly:
                    ps, pg = os.path.join(tmp, 'std.bch'), os.path.join(tmp, 'greedy.bch')
                    W.write_bch(ps, Q, c, lo, hi, 'std'); blocks = W.write_bch(pg, Q, c, lo, hi, 'greedy')
                    r = solve(ps, a.arith, a.eps, a.tlim, art_goal=pg)
                    row.update({f'artonly_{key}': v for key, v in r.items()}); row['n_blocks'] = len(blocks)
                    pd.DataFrame([row]).to_csv(a.out, mode='a', header=not os.path.exists(a.out), index=False)
                    print(g, n, k, row['artonly_status'], row['artonly_cells'], flush=True)
                    continue
                for mode in ('std', 'greedy'):
                    path = os.path.join(tmp, f'{mode}.bch')
                    blocks = W.write_bch(path, Q, c, lo, hi, mode)
                    r = solve(path, a.arith, a.eps, a.tlim)
                    row.update({f'{mode}_{key}': v for key, v in r.items()})
                    if mode == 'greedy':
                        row['n_blocks'] = len(blocks)
                pd.DataFrame([row]).to_csv(a.out, mode='a', header=not os.path.exists(a.out), index=False)
                print(g, n, k, row['std_status'], row['std_cells'], row['greedy_status'], row['greedy_cells'], flush=True)


if __name__ == '__main__':
    main()
