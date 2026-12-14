"""Burgers benchmark v1: development cases (frozen definitions).

2D: u_t + u (u_x + u_y)       = nu Lap u on the unit square, u = 0 on the walls, end time 0.25.
3D: u_t + u (u_x + u_y + u_z) = nu Lap u on the unit cube,   u = 0 on the walls, end time 0.25.
Outputs at t = 0.05, 0.10, 0.15, 0.20, 0.25. Benchmark viscosity: 0.001 in 2D, 0.002 in 3D.

Initial field: u0 = prod_a sin^2(pi x_a) * (background + sum of Gaussians).
  A smooth      broad field, a control where adaptivity should not help
  B pulse       one compact pulse
  C ridge/sheet a thin elongated structure (a diagonal ridge in 2D, a flat sheet in 3D)
  D two pulses  two unequal pulses
The study also has seeded random training cases and a sealed 12-case test cohort; they are not part
of this repository's development results.
"""
import numpy as np

VERSION = 'v1'
OUTPUTS = [.05, .1, .15, .2, .25]
NU = {2: .001, 3: .002}

CASES2D = [
    dict(case='devA_smooth', background=.8, gaussians=[]),
    dict(case='devB_pulse', background=.15, gaussians=[dict(amplitude=1.2, center=[.35, .35], sigma_t=.045, sigma_n=.045, angle_degrees=0.)]),
    dict(case='devC_ridge', background=.15, gaussians=[dict(amplitude=1.2, center=[.42, .42], sigma_t=.23, sigma_n=.025, angle_degrees=-45.)]),
    dict(case='devD_two_pulses', background=.15, gaussians=[dict(amplitude=1.4, center=[.35, .35], sigma_t=.05, sigma_n=.05, angle_degrees=0.),
                                                           dict(amplitude=.7, center=[.58, .58], sigma_t=.07, sigma_n=.07, angle_degrees=0.)]),
]
CASES3D = [
    dict(case='dev3A_smooth', background=.8, gaussians=[]),
    dict(case='dev3B_pulse', background=.15, gaussians=[dict(amplitude=1.2, center=[.35, .35, .35], sigma=[.045, .045, .045])]),
    dict(case='dev3C_sheet', background=.15, gaussians=[dict(amplitude=1.2, center=[.42, .42, .42], sigma=[.025, .23, .23])]),
    dict(case='dev3D_two_pulses', background=.15, gaussians=[dict(amplitude=1.4, center=[.35, .35, .35], sigma=[.05, .05, .05]),
                                                            dict(amplitude=.7, center=[.58, .58, .58], sigma=[.07, .07, .07])]),
]


def cases(d):
    return CASES2D if d == 2 else CASES3D


def initial2d(x, y, case):
    """Gaussians are rotated: sigma_t along the tangent at `angle_degrees` from the x axis, sigma_n across it."""
    u = case['background']*np.ones(np.broadcast(x, y).shape)
    for g in case['gaussians']:
        a = np.deg2rad(g['angle_degrees']); dx = x-g['center'][0]; dy = y-g['center'][1]
        t = np.cos(a)*dx+np.sin(a)*dy; n = -np.sin(a)*dx+np.cos(a)*dy
        u = u+g['amplitude']*np.exp(-.5*((t/g['sigma_t'])**2+(n/g['sigma_n'])**2))
    return np.sin(np.pi*x)**2*np.sin(np.pi*y)**2*u


def initial3d(x, y, z, case):
    u = case['background']*np.ones(np.broadcast(x, y, z).shape)
    for g in case['gaussians']:
        c, s = g['center'], g['sigma']
        u = u+g['amplitude']*np.exp(-.5*(((x-c[0])/s[0])**2+((y-c[1])/s[1])**2+((z-c[2])/s[2])**2))
    return np.sin(np.pi*x)**2*np.sin(np.pi*y)**2*np.sin(np.pi*z)**2*u


def initial(points, case):
    """Initial field at points (n, d), as the (1, n) array the solver expects."""
    if points.shape[1] == 2: return initial2d(points[:, 0], points[:, 1], case)[None]
    return initial3d(points[:, 0], points[:, 1], points[:, 2], case)[None]
