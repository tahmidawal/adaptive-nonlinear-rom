"""Shared helpers for the nonlinear-patch study (stage 0): fields, leaves, polynomial baseline."""
import glob, os
import numpy as np

LANE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))
# Locations can be overridden so the folder also runs from the released repository (see README.md).
REPO = os.environ.get('ATREE_REPO', LANE if os.path.isdir(f'{LANE}/atree') else f'{LANE}/release/adaptive-patch-tree')   # where atree/ and bench/ live
REFS_ROOT = os.environ.get('ATREE_REFS', os.environ.get('LPT_REFS', f'{LANE}/refs'))            # spectral references of the development cases
TRAIN_ROOT = os.environ.get('ATREE_TRAIN', f'{LANE}/results')                          # reference solutions of the training cases
DEV = REFS_ROOT+'/burgers2d'
N = 1024
NU = 1e-3
LEVELS = [3, 4, 5, 6]
DEV_CASES = ['devA_smooth', 'devB_pulse', 'devC_ridge', 'devD_two_pulses']
_S = {}


def synth(b):
    """Sine coefficients (K, K) -> field on the 1024^2 cell-centre grid."""
    K = b.shape[-1]
    if K not in _S:
        x = (np.arange(N)+.5)/N; _S[K] = np.sin(np.pi*np.outer(x, np.arange(1, K+1)))
    return _S[K]@b@_S[K].T


def train_files():
    """Training cases only. Sealed test*.npz files are never matched by these patterns."""
    f = sorted(glob.glob(f'{TRAIN_ROOT}/b10refs2d/output/train0*_nu0.001.npz')) + sorted(glob.glob(f'{TRAIN_ROOT}/b11trainextL/output/trainext[0-9]*_nu0.001.npz')) + sorted(glob.glob(f'{TRAIN_ROOT}/b13trainext2L/output/trainext2[0-9]*_nu0.001.npz'))
    assert all(os.path.basename(p).startswith('train') for p in f)
    return f


def dev_fields(case):
    b = np.load(f'{DEV}/{case}_nu0.001.npz')['coefficients']
    return [synth(b[k]) for k in range(1, 6)]


def patches(u, l):
    m = N >> l; n = 1 << l
    return u.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(n*n, m, m)


def unpatch(P, l):
    m = N >> l; n = 1 << l
    return P.reshape(n, n, m, m).transpose(0, 2, 1, 3).reshape(N, N)


def poly_resid(P, p):
    """Per-leaf squared pixel residual of the best tensor degree-p polynomial ((p+1)^2 numbers)."""
    m = P.shape[-1]; x = (np.arange(m)+.5)/m; Q, _ = np.linalg.qr(np.polynomial.legendre.legvander(2*x-1, p))
    C = np.einsum('xa,nxy,yb->nab', Q, P, Q); R = np.einsum('xa,nab,yb->nxy', Q, C, Q)
    return ((P-R)**2).sum((1, 2))


def val_file_ids():
    n = len(train_files()); return np.random.default_rng(123).choice(n, n//20, replace=False)


def eval_sets():
    """{name: [5 evolved fields at t = .05 .. .25]} for the held-out development cases and for 8 TRAINING cases (gap check)."""
    out = {c: ('dev', dev_fields(c)) for c in DEV_CASES}
    files = train_files(); v = set(val_file_ids().tolist()); picks = [i for i in [0, 6, 12, 18, 24, 50, 80, 110] if i not in v]
    for i in picks:
        b = np.load(files[i])['coefficients']; idx = range(1, 6) if b.shape[0] == 6 else range(2, 11, 2)
        out[os.path.basename(files[i]).replace('_nu0.001.npz', '')] = ('train', [synth(b[k]) for k in idx])
    return out
