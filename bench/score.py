"""Benchmark v1 scoring: one error definition for every method (numpy only, no JAX).

Error at a saved time = L2 norm of (method - reference) / L2 norm of the reference at that time.
The reference is a truncated sine series, evaluated exactly at whatever points a method reports.
Methods that live on cells or nodes are scored there with their own cell volumes as weights.
"""
import json
from pathlib import Path
import numpy as np


def sines(x, K):
    return np.sin(np.pi*np.outer(x, np.arange(1, K+1)))


def reference_norm(b):
    """Exact L2 norm on the unit box of sum b sin sin (sin)."""
    return float(np.sqrt((b**2).sum()/2**b.ndim))


def evaluate(b, pts):
    """Reference values at scattered points (M, d); cheap when coordinates repeat (tree or grid cells)."""
    K = b.shape[-1]; d = b.ndim; out = np.empty(len(pts))
    ux, ix = np.unique(pts[:, 0], return_inverse=True); Sx = sines(ux, K)
    if d == 2:
        uy, iy = np.unique(pts[:, 1], return_inverse=True); T = Sx@b; Sy = sines(uy, K)
        for s in range(0, len(pts), 100000):
            out[s:s+100000] = np.einsum('pk,pk->p', T[ix[s:s+100000]], Sy[iy[s:s+100000]])
        return out
    uy, iy = np.unique(pts[:, 1], return_inverse=True); uz, iz = np.unique(pts[:, 2], return_inverse=True)
    Sy, Sz = sines(uy, K), sines(uz, K); order = np.argsort(ix, kind='stable'); bounds = np.searchsorted(ix[order], np.arange(len(ux)+1))
    for u in range(len(ux)):
        sel = order[bounds[u]:bounds[u+1]]
        if len(sel): out[sel] = ((Sy[iy[sel]]@np.tensordot(Sx[u], b, 1))*Sz[iz[sel]]).sum(1)
    return out


def score_cells(b, centers, widths, values):
    """Volume-weighted cell-centre error against reference coefficients b at one time."""
    ref = evaluate(b, centers); vol = widths**b.ndim
    return float(np.sqrt((vol*(values-ref)**2).sum())/reference_norm(b))


def load_reference(result_json, label):
    src = json.loads(Path(result_json).read_text()); row = next(r for r in src['rows'] if r['label'] == label)
    z = np.load(Path(result_json).parent/row['file'])
    return z['coefficients'], row


def summarize(errors, allowance):
    """Benchmark verdict from the six saved-time errors (index 0 is the initial field)."""
    worst = max(errors[1:])
    return dict(errors=list(map(float, errors)), worst_evolved=float(worst), allowance=float(allowance),
                worst_plus_allowance=float(worst+allowance), meets_1pct=bool(worst+allowance <= .01))
