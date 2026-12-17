"""IbexOpt on the BoxQP instances of Vandenbussche and Nemhauser (2005), term-by-term vs rewritten objective.
Problem: max 0.5 x'Qx + c'x on [0,1]^n, written as min x'(-Q/2)x - c'x.
Usage: python ibex_boxqp.py OUT.csv INSTANCE.in [INSTANCE.in ...] [--tlim 60]
"""
import os, sys, tempfile, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bilred as B, ibex_bch as W
from ibex_bnb import solve

def main():
    args = sys.argv[1:]; tlim = 60.0
    if '--tlim' in args:
        i = args.index('--tlim'); tlim = float(args[i + 1]); del args[i:i + 2]
    out, files = args[0], args[1:]
    done = set(pd.read_csv(out).inst) if os.path.exists(out) else set()
    tmp = tempfile.mkdtemp()
    for f in files:
        name = os.path.basename(f).replace('.in', '')
        if name in done:
            continue
        v = np.array(open(f).read().split(), float); n = int(v[0])
        c = -v[1:1 + n]; Q = -0.5 * v[1 + n:].reshape(n, n); lo, hi = np.zeros(n), np.ones(n)
        E0 = B.af2_error(Q, hi - lo); _, bl = B.greedy_reduction(Q, hi - lo)
        row = dict(inst=name, n=n, tlim=tlim, n_blocks=len(bl),
                   err_red=100 * sum(b.alpha * (hi[b.i] - lo[b.i]) * (hi[b.j] - lo[b.j]) / 2 for b in bl) / E0)
        for mode in ('std', 'greedy'):
            p = os.path.join(tmp, f'{mode}.bch'); W.write_bch(p, Q, c, lo, hi, mode)
            row.update({f'{mode}_{k}': x for k, x in solve(p, 'splus', 1e-6, tlim).items()})
        pd.DataFrame([row]).to_csv(out, mode='a', header=not os.path.exists(out), index=False)
        print(name, row['std_lb'], row['greedy_lb'], row['std_ub'], row['greedy_ub'], flush=True)

if __name__ == '__main__':
    main()
