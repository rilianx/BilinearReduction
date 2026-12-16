"""Reader for QPLIB (.qplib) instances with a quadratic objective and linear constraints (types ?CL, ?CB, ?CN)."""
import zipfile
import numpy as np
import scipy.sparse as sp


def _lines(path):
    if path.endswith('.zip'):
        z = zipfile.ZipFile(path)
        txt = z.read(z.namelist()[0]).decode(errors='ignore')
    else:
        txt = open(path).read()
    return [l.split('#')[0].strip() for l in txt.splitlines()]


def read(path):
    L = [l for l in _lines(path) if l]
    k = 0
    def nxt():
        nonlocal k
        k += 1
        return L[k - 1]
    name = nxt().split()[0]; typ = nxt().split()[0]; sense = nxt().split()[0].lower()
    n = int(nxt().split()[0])
    m = 0 if typ[2] in 'NB' else int(nxt().split()[0])
    if typ[2] == 'Q':
        raise ValueError('quadratic constraints not supported')
    nq = int(nxt().split()[0]); I, J, V = [], [], []
    for _ in range(nq):
        t = nxt().split(); I.append(int(t[0]) - 1); J.append(int(t[1]) - 1); V.append(float(t[2]))
    M = sp.coo_matrix((V, (I, J)), shape=(n, n)).toarray()
    Q = 0.5 * (M + M.T - np.diag(np.diag(M)))          # 1/2 x'Hx = x'Qx
    g = np.full(n, float(nxt().split()[0]))
    for _ in range(int(nxt().split()[0])):
        t = nxt().split(); g[int(t[0]) - 1] = float(t[1])
    f0 = float(nxt().split()[0])
    A = None; cl = cu = None
    if m:
        nA = int(nxt().split()[0]); I, J, V = [], [], []
        for _ in range(nA):
            t = nxt().split(); I.append(int(t[0]) - 1); J.append(int(t[1]) - 1); V.append(float(t[2]))
        A = sp.csr_matrix((V, (I, J)), shape=(m, n))
    inf = float(nxt().split()[0])
    def vec(size, default_line):
        v = np.full(size, float(default_line.split()[0]))
        for _ in range(int(nxt().split()[0])):
            t = nxt().split(); v[int(t[0]) - 1] = float(t[1])
        return v
    if m:
        cl = vec(m, nxt()); cu = vec(m, nxt())
    if typ[1] == 'B':
        xl, xu = np.zeros(n), np.ones(n)
    else:
        xl = vec(n, nxt()); xu = vec(n, nxt())
    for v in (cl, cu, xl, xu):
        if v is not None:
            v[v <= -inf] = -np.inf; v[v >= inf] = np.inf
    if sense.startswith('max'):
        Q, g, f0 = -Q, -g, -f0
    return dict(name=name, typ=typ, n=n, m=m, Q=Q, c=g, f0=f0, A=A, cl=cl, cu=cu, xl=xl, xu=xu, sense=sense)
