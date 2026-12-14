"""Verification and timing of the decoder-leaf solver for the course report (uniform tree, every leaf a decoder leaf).

    python -m lpt.checks derivatives     # network derivatives and tangent against finite differences
    python -m lpt.checks integral        # integral of u against the reference, t = 0 .. 0.25
    python -m lpt.checks time_order      # RK4: step halved, error against a 16 times smaller step
    python -m lpt.checks throughput      # seconds per RK4 step against the number of leaves

Each writes results/checks/checks_<name>.json.
"""
import argparse
import json
import os
import time

import jax
import jax.numpy as jnp
import numpy as np

from . import cases as CS
from . import model as M
from .fit import LeafFitter
from .solver import DecoderTreeSolver

ROOT = os.path.dirname(os.path.dirname(__file__))
WEIGHTS = os.environ.get('LPT_WEIGHTS', os.path.join(ROOT, 'weights', 'model_k8.pkl'))
CASE = 'devB_pulse'


def derivatives(params):
    level, nq = 3, 16
    sv = DecoderTreeSolver(params['dec'], level, nq)
    th = LeafFitter(params, level)(CS.initial_grid(CASE))
    l = int(np.argmax(np.abs(th[:, -1])))
    D = {k: np.asarray(v)[l] for k, v in sv.leaf_data(jnp.asarray(th)).items()}
    x = (np.polynomial.legendre.leggauss(nq)[0] + 1) / 2
    X, Y = np.meshgrid(x, x, indexing='ij')
    xi = np.stack([X.ravel(), Y.ravel()], -1)
    u = lambda t, p: np.asarray(M.leaf_field(sv.dec, jnp.asarray(t), sv.c, jnp.asarray(p)))
    K, s, eps = sv.K, th[l, -1], 1e-6
    jerr = 0.
    for i in range(K + 2):
        e = np.zeros(K + 2)
        e[i] = eps
        fd = (u(th[l] + e, xi) - u(th[l] - e, xi)) / (2 * eps)
        col = D['J'][:, i] * (s if i < K else 1.)
        jerr = max(jerr, float(np.abs(fd - col).max() / (1 + np.abs(col).max())))
    eps, h = 1e-4, sv.h
    gerr = 0.
    for ax in (0, 1):
        e = np.zeros(2)
        e[ax] = eps
        fd = (u(th[l], xi + e) - u(th[l], xi - e)) / (2 * eps) / h
        gerr = max(gerr, float(np.abs(fd - D['du'][:, ax]).max() / np.abs(D['du']).max()))
    lap = sum((u(th[l], xi + e) - 2 * u(th[l], xi) + u(th[l], xi - e)) / eps ** 2 for e in (np.array([eps, 0]), np.array([0, eps]))) / h ** 2
    lerr = float(np.abs(lap - D['lap']).max() / np.abs(D['lap']).max())
    zero = np.zeros_like(th)
    zero[:, :K] = th[:, :K]
    zrate = float(np.abs(np.asarray(sv.rate(jnp.asarray(zero)))[:, K:]).max())
    return dict(case=CASE, level=level, tangent_rel_error=jerr, gradient_rel_error=gerr, laplacian_rel_error=lerr, zero_field_rate=zrate)


def integral(params):
    """Integral of u over the box: solver against the reference (exact integral of the sine series)."""
    level, dt = 3, .0025
    rows = []
    for case in CS.CASES if hasattr(CS, 'CASES') else ['devA_smooth', 'devB_pulse', 'devC_ridge', 'devD_two_pulses']:
        sv = DecoderTreeSolver(params['dec'], level, 16)
        th = LeafFitter(params, level)(CS.initial_grid(case))
        b = CS.reference_coefficients(case)
        k = np.arange(1, b[0].shape[-1] + 1)
        w = (1 - np.cos(np.pi * k)) / (np.pi * k)
        ref = [float(w @ bb @ w) for bb in b]
        num = [float(sv.render(th).mean())]
        for _ in CS.OUTPUT_TIMES:
            th = np.asarray(sv.advance(jnp.asarray(th), dt, 20))
            num.append(float(sv.render(th).mean()))
        rows.append(dict(case=case, reference=ref, solver=num, rel_difference=[abs(a - r) / abs(r) for a, r in zip(num, ref)]))
        print(case, ['%.2e' % x for x in rows[-1]['rel_difference']], flush=True)
    return dict(level=level, dt=dt, rows=rows)


def time_order(params):
    level, T = 3, .05
    sv = DecoderTreeSolver(params['dec'], level, 16)                 # double precision throughout
    th0 = jnp.asarray(LeafFitter(params, level)(CS.initial_grid(CASE)))
    out = {}
    for n in (20, 40, 80, 160, 2560):
        out[n] = sv.render(np.asarray(sv.advance(th0, T / n, n)))
        print('steps', n, flush=True)
    ref = out[2560]
    rows = [dict(steps=n, dt=T / n, rel_l2=float(np.linalg.norm(out[n] - ref) / np.linalg.norm(ref))) for n in (20, 40, 80, 160)]
    for a, b_ in zip(rows, rows[1:]):
        b_['order'] = float(np.log2(a['rel_l2'] / b_['rel_l2']))
    print(rows)
    return dict(case=CASE, level=level, end_time=T, reference_steps=2560, rows=rows)


def throughput(params, levels, single):
    rows = []
    for level in levels:
        dtype = jnp.float32 if single else jnp.float64
        sv = DecoderTreeSolver(params['dec'], level, 16, dtype=dtype)
        th = jnp.asarray(LeafFitter(params, level)(CS.initial_grid(CASE)), dtype)
        n = 4
        sv.advance(th, 1e-6, n).block_until_ready()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            sv.advance(th, 1e-6, n).block_until_ready()
            ts.append((time.perf_counter() - t0) / n)
        s = float(np.median(ts))
        rows.append(dict(level=level, leaves=sv.n ** 2, unknowns=sv.unknowns, network_points_per_leaf=sv.points_per_leaf, seconds_per_step=s,
                         leaves_per_second=sv.n ** 2 / s, precision='single' if single else 'double'))
        print(rows[-1], flush=True)
    return dict(case=CASE, rows=rows)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['derivatives', 'integral', 'time_order', 'throughput'])
    ap.add_argument('--levels', default='3,4,5,6')
    ap.add_argument('--single', type=int, default=0)
    ap.add_argument('--tag', default='')
    a = ap.parse_args()
    params = M.load(WEIGHTS)
    res = throughput(params, [int(x) for x in a.levels.split(',')], bool(a.single)) if a.what == 'throughput' else globals()[a.what](params)
    try:
        res['device'] = jax.devices()[0].device_kind
    except Exception:
        res['device'] = 'unknown'
    os.makedirs(os.path.join(ROOT, 'results', 'checks'), exist_ok=True)
    p = os.path.join(ROOT, 'results', 'checks', f'checks_{a.what}{a.tag}.json')
    json.dump(res, open(p, 'w'), indent=1)
    print(res if a.what == 'derivatives' else '', 'wrote', p)
