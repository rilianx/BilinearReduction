"""Builds the LaTeX tables of Section 6 from results/*.csv.

    python analyze.py results tables
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

GROUP_LABEL = {
    'rho0.2_pos_normal': (r'0.2', '$+$', 'fixed'),
    'rho0.5_pos_normal': (r'0.5', '$+$', 'fixed'),
    'rho0.9_pos_normal': (r'0.9', '$+$', 'fixed'),
    'rho0.5_mix_normal': (r'0.5', r'$\pm$', 'fixed'),
    'rho0.5_pos_strong': (r'0.5', '$+$', 'strong'),
    'rho0.5_pos_weak':   (r'0.5', '$+$', 'weak'),
    'rho0.5_pos_row':    (r'0.5', '$+$', 'row'),
    'rho0.5_mix_row':    (r'0.5', r'$\pm$', 'row'),
}


def ci95(x):
    x = x.dropna()
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan


def prepare(df):
    df = df[df.E_std > 0].copy()            # f == 0 (no off-diagonal and no diagonal) excluded
    df['Wg'] = df.Wg_outer                  # certified upper bound of the optimal width
    for m in ['std', 'greedy', 'lp_restr', 'lp_unres', 'spectral']:
        df['r_' + m] = df['E_' + m] / df.Wg
    df['r_aaprod'] = df.E_aa_prod / df.Wg
    excess = df.E_std - df.Wg
    df['red'] = 100 * (df.E_std - df.E_greedy) / excess
    df.loc[excess < 1e-9 * df.E_std, 'red'] = np.nan   # standard already optimal
    df['Wf'] = df.Wf_outer
    df['encl_ia'] = df.W_ia / df.Wf
    for m in ['std', 'greedy', 'lp_unres']:
        df['encl_' + m] = (df.lin_width + df['E_' + m]) / df.Wf
    return df


def fmt(x, d=2):
    return '--' if pd.isna(x) else f'{x:.{d}f}'


def table_error(df, sizes, path, groups=None, with_rho=True):
    lines = []
    prev = None
    for g in (groups or GROUP_LABEL):
        for n in sizes:
            d = df[(df.group == g) & (df.n == n)]
            if d.empty:
                continue
            rho, dd, ds = GROUP_LABEL[g]
            first = g != prev
            if first and prev is not None:
                lines.append(r'\hline')
            prev = g
            nonexact = int((~d.g_exact.astype(bool)).sum())
            N = f'{len(d)}' + (f' ({nonexact})' if nonexact else '')
            lines.append(' & '.join([
                *([rho if first else ''] if with_rho else []), dd if first else '', ds if first else '', str(n), N,
                fmt(d.r_std.mean()),
                f'{fmt(d.r_greedy.mean())} $\\pm$ {fmt(ci95(d.r_greedy))}',
                fmt(d.r_lp_restr.mean()), fmt(d.r_lp_unres.mean()), fmt(d.r_spectral.mean()),
                f'{fmt(d.red.mean(), 1)} $\\pm$ {fmt(ci95(d.red), 1)}']) + r' \\')
    open(path, 'w').write('\n'.join(lines) + '\n')


def table_wide(df, sizes, path):
    lines = []
    prev = None
    for g in ['rho0.5_pos_normal', 'rho0.5_mix_normal', 'rho0.5_pos_row']:
        for n in sizes:
            d = df[(df.group == g) & (df.n == n)]
            if d.empty:
                continue
            rho, dd, ds = GROUP_LABEL[g]
            first = g != prev
            if first and prev is not None:
                lines.append(r'\hline')
            prev = g
            nonexact = int((~(d.g_exact.astype(bool) & d.f_exact.astype(bool))).sum())
            N = f'{len(d)}' + (f' ({nonexact})' if nonexact else '')
            lines.append(' & '.join([
                dd if first else '', ds if first else '', str(n), N,
                fmt(d.r_std.mean()), fmt(d.r_greedy.mean()), fmt(d.r_lp_unres.mean()),
                fmt(d.encl_ia.mean()), fmt(d.encl_std.mean()), fmt(d.encl_greedy.mean()),
                fmt(d.encl_lp_unres.mean())]) + r' \\')
    open(path, 'w').write('\n'.join(lines) + '\n')


def table_bnb(res, path, sizes=None):
    D = pd.read_csv(os.path.join(res, 'bnb.csv'))
    ok = {m: D[f'{m}_status'] == 'optimal' for m in ('std', 'greedy_root', 'greedy')}
    gm = lambda x: float(np.exp(np.log(x).mean())) if len(x) else np.nan
    lines, prev = [], None
    for g in ['rho0.5_pos_normal', 'rho0.5_mix_normal', 'rho0.5_pos_row', 'rho0.5_mix_row']:
        for n in (sizes or sorted(D.n.unique())):
            d = D[(D.group == g) & (D.n == n)]
            if d.empty:
                continue
            b = d[ok['std'][d.index] & ok['greedy_root'][d.index] & ok['greedy'][d.index]]
            _, dd, ds = GROUP_LABEL[g]
            first = g != prev
            if first and prev is not None:
                lines.append(r'\hline')
            prev = g
            lines.append(' & '.join([
                dd if first else '', ds if first else '', str(n),
                f"{int(ok['std'][d.index].sum())}/{int(ok['greedy_root'][d.index].sum())}/{int(ok['greedy'][d.index].sum())}",
                f'{b.std_iters.median():.0f}',
                fmt(gm(b.greedy_root_iters / b.std_iters)), fmt(gm(b.greedy_iters / b.std_iters)),
                fmt(gm(b.greedy_root_time / b.std_time)), fmt(gm(b.greedy_time / b.std_time))]) + r' \\')
    open(path, 'w').write('\n'.join(lines) + '\n')


def main(res, out):
    os.makedirs(out, exist_ok=True)
    small = prepare(pd.read_csv(os.path.join(res, 'small.csv')))
    table_error(small, [5, 10, 15, 20], os.path.join(out, 'table_error.tex'))
    wide = prepare(pd.read_csv(os.path.join(res, 'wide.csv')))
    table_wide(wide, [5, 10, 15], os.path.join(out, 'table_wide.tex'))
    if os.path.exists(os.path.join(res, 'bnb.csv')):
        table_bnb(res, os.path.join(out, 'table_bnb.tex'))
        table_bnb(res, os.path.join(out, 'table_bnb_short.tex'), sizes=[4, 8, 12])
    table_error(small, [5, 10, 20], os.path.join(out, 'table_error_short.tex'),
                groups=['rho0.5_pos_normal', 'rho0.5_mix_normal', 'rho0.5_pos_row', 'rho0.5_mix_row'], with_rho=False)
    # summary used in the text
    s = small.groupby(['group', 'n']).agg(
        N=('k', 'size'), std=('r_std', 'mean'), greedy=('r_greedy', 'mean'), lp=('r_lp_restr', 'mean'),
        lpfree=('r_lp_unres', 'mean'), spectral=('r_spectral', 'mean'), aaprod=('r_aaprod', 'mean'),
        red=('red', 'mean'), encl_std=('encl_std', 'mean'), encl_greedy=('encl_greedy', 'mean'),
        encl_ia=('encl_ia', 'mean'), exact=('g_exact', 'mean'))
    s.to_csv(os.path.join(out, 'summary_small.csv'))
    print(s.round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'results', sys.argv[2] if len(sys.argv) > 2 else 'tables')
