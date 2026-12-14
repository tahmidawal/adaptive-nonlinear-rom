"""The benchmark problem: 2D Burgers, its four development cases, references and the error definition.

    u_t + u (u_x + u_y) = nu Lap u    on the unit square,  u = 0 on the walls,  t in [0, 0.25]

Outputs at t = 0.05, 0.10, 0.15, 0.20, 0.25. Initial field:  sin^2(pi x) sin^2(pi y) * (background + Gaussians).

    devA_smooth       broad field, no front (control: nothing for adaptivity / learned shapes to win)
    devB_pulse        one compact pulse -> one curved front
    devC_ridge        thin diagonal ridge -> long thin front (the hardest case for the decoder solver)
    devD_two_pulses   two unequal pulses -> two interacting fronts

The decoder was trained on seeded RANDOM cases of these families, never on these four (they are held out).

References: spectral solutions stored as sine coefficients b[t] (shape (6, K, K); index 0 = initial field) in
$LPT_REFS/burgers2d (nu = 1e-3) and $LPT_REFS/burgers2d_hard (nu = 2.5e-4).
Error at a time = relative L2 error on the 1024^2 cell-centre grid:  ||u - ref|| / ||ref||.
"""
import os

import numpy as np

OUTPUT_TIMES = [.05, .1, .15, .2, .25]
NU = 1e-3            # benchmark viscosity (the decoder was trained here)
NU_LOW = 2.5e-4      # unseen viscosity, used for the zero-shot transfer check
N = 1024             # scoring grid
REFS = os.environ.get('LPT_REFS', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'refs'))

CASES = {
    'devA_smooth': dict(background=.8, gaussians=[]),
    'devB_pulse': dict(background=.15, gaussians=[
        dict(amplitude=1.2, center=[.35, .35], sigma_t=.045, sigma_n=.045, angle_degrees=0.)]),
    'devC_ridge': dict(background=.15, gaussians=[
        dict(amplitude=1.2, center=[.42, .42], sigma_t=.23, sigma_n=.025, angle_degrees=-45.)]),
    'devD_two_pulses': dict(background=.15, gaussians=[
        dict(amplitude=1.4, center=[.35, .35], sigma_t=.05, sigma_n=.05, angle_degrees=0.),
        dict(amplitude=.7, center=[.58, .58], sigma_t=.07, sigma_n=.07, angle_degrees=0.)]),
}


def initial_field(case, x, y):
    """u0 at points (x, y). Gaussians are rotated: sigma_t along `angle_degrees`, sigma_n across it."""
    d = CASES[case]
    u = d['background'] * np.ones(np.broadcast(x, y).shape)
    for g in d['gaussians']:
        a = np.deg2rad(g['angle_degrees'])
        dx, dy = x - g['center'][0], y - g['center'][1]
        t = np.cos(a) * dx + np.sin(a) * dy
        n = -np.sin(a) * dx + np.cos(a) * dy
        u = u + g['amplitude'] * np.exp(-.5 * ((t / g['sigma_t']) ** 2 + (n / g['sigma_n']) ** 2))
    return np.sin(np.pi * x) ** 2 * np.sin(np.pi * y) ** 2 * u


def cell_centres(n=N):
    return (np.arange(n) + .5) / n


def initial_grid(case, n=N):
    """u0 on the n x n cell-centre grid, indexed [x, y]."""
    x = cell_centres(n)
    return initial_field(case, x[:, None], x[None, :])


# ----------------------------------------------------------------------------------------------- references
def reference_coefficients(case, nu=NU):
    """Sine coefficients b, shape (6, K, K): u(x, y, t_k) = sum_ij b[k, i, j] sin(i pi x) sin(j pi y)."""
    folder = 'burgers2d' if nu == NU else 'burgers2d_hard'
    return np.load(f'{REFS}/{folder}/{case}_nu{nu:g}.npz')['coefficients']


def synth(b, n=N):
    """Sine coefficients (K, K) -> field on the n x n cell-centre grid."""
    K = b.shape[-1]
    S = np.sin(np.pi * np.outer(cell_centres(n), np.arange(1, K + 1)))
    return S @ b @ S.T


def reference_fields(case, nu=NU, n=N):
    """[u(t=0), u(0.05), ..., u(0.25)] on the n x n grid."""
    return [synth(bk, n) for bk in reference_coefficients(case, nu)]


def reference_norm(b):
    """Exact L2 norm on the unit square of sum b sin sin."""
    return float(np.sqrt((b ** 2).sum() / 4))


def rel_error(u, b):
    """Relative L2 error of a grid field u against reference coefficients b (one time)."""
    return float(np.sqrt(((u - synth(b, u.shape[0])) ** 2).mean()) / reference_norm(b))
