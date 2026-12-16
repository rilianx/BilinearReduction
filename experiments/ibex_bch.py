"""Write quadratic programs as Minibex (.bch) models for ibexopt.

Two versions of the objective f(x) = x'Qx + c'x:
  mode='std'      : sum_i Q_ii*sqr(x_i) + sum_{i<j} 2 Q_ij*x_i*x_j + c'x  (term by term)
  mode='greedy'   : the same with the residual Q' of Algorithm 1 plus the blocks
                    r*alpha*sqr(x_i + sigma*x_j), computed once on the initial box.
Linear constraints cl <= A x <= cu (dense or scipy.sparse A) are written unchanged.
"""
import numpy as np
import bilred as B


def _num(v):
    s = repr(float(v))
    return s if not s.startswith('-') else '(' + s + ')'


def _bound(v):
    if np.isinf(v):
        return '+oo' if v > 0 else '-oo'
    return repr(float(v))


def objective_terms(Q, c, lo, hi, mode, widths=None):
    n = len(c)
    blocks = []
    if mode == 'greedy':
        Qr, blocks = B.greedy_reduction(Q, hi - lo if widths is None else widths)
    elif mode == 'std':
        Qr = Q
    else:
        raise ValueError(mode)
    terms = []
    for i in range(n):
        if Qr[i, i] != 0:
            terms.append(f'{_num(Qr[i, i])}*sqr(x{i+1})')
    for i in range(n):
        for j in range(i + 1, n):
            if Qr[i, j] != 0:
                terms.append(f'{_num(2 * Qr[i, j])}*x{i+1}*x{j+1}')
    for b in blocks:
        sigma = '+' if b.r * np.sign(Q[b.i, b.j]) > 0 else '-'
        terms.append(f'{_num(b.r * b.alpha)}*sqr(x{b.i+1}{sigma}x{b.j+1})')
    for i in range(n):
        if c[i] != 0:
            terms.append(f'{_num(c[i])}*x{i+1}')
    return terms, blocks


def write_bch(path, Q, c, lo, hi, mode='std', A=None, cl=None, cu=None, const=0.0, widths=None):
    n = len(c)
    terms, blocks = objective_terms(Q, c, lo, hi, mode, widths)
    if const:
        terms.append(_num(const))
    out = ['Variables']
    out += [f'  x{i+1} in [{_bound(lo[i])},{_bound(hi[i])}];' for i in range(n)]
    out += ['', 'Minimize', '  ' + ('\n  + '.join(terms) if terms else '0') + ';']
    if A is not None:
        import scipy.sparse as sp
        A = sp.csr_matrix(A)
        cons = []
        for k in range(A.shape[0]):
            row = A.getrow(k)
            if row.nnz == 0:
                continue
            lin = ' + '.join(f'{_num(v)}*x{j+1}' for j, v in zip(row.indices, row.data))
            lk, uk = cl[k], cu[k]
            if np.isfinite(lk) and np.isfinite(uk) and lk == uk:
                cons.append(f'  {lin} = {repr(float(lk))};')
            else:
                if np.isfinite(lk):
                    cons.append(f'  {lin} >= {repr(float(lk))};')
                if np.isfinite(uk):
                    cons.append(f'  {lin} <= {repr(float(uk))};')
        if cons:
            out += ['', 'Constraints'] + cons + ['end']
    out += ['']
    with open(path, 'w') as fh:
        fh.write('\n'.join(out))
    return blocks
