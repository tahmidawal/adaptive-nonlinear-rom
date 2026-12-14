"""The solver's ingredients, checked against finite differences, plus physical sanity checks.

Uses a level-3 tree (64 leaves) with the devB_pulse initial field fitted onto decoder leaves.
"""
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from lpt import cases as CS
from lpt import model as M
from lpt.fit import LeafFitter
from lpt.solver import DecoderTreeSolver

LEVEL, NQ = 3, 8


@pytest.fixture(scope='module')
def setup(params):
    sv = DecoderTreeSolver(params['dec'], LEVEL, NQ)
    th = LeafFitter(params, LEVEL)(CS.initial_grid('devB_pulse'))
    return sv, th


def _leaf_u(sv, theta_leaf, xi):
    return M.leaf_field(sv.dec, theta_leaf, sv.c, xi)


def _volume_nodes():
    x = (np.polynomial.legendre.leggauss(NQ)[0] + 1) / 2
    X, Y = np.meshgrid(x, x, indexing='ij')
    return jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1))


def _busiest_leaf(th):
    return int(np.argmax(np.abs(th[:, -1])))          # largest scale s = most structure


def test_tangent_matches_finite_differences(setup):
    """J columns: du/dz_i = s * J[:, i] (z columns are divided by s), du/da = 1, du/ds = g."""
    sv, th = setup
    l = _busiest_leaf(th)
    D = {k: np.asarray(v)[l] for k, v in sv.leaf_data(jnp.asarray(th)).items()}
    xi = _volume_nodes()
    K, s, eps = sv.K, th[l, -1], 1e-6
    for i in range(K + 2):
        e = np.zeros(K + 2)
        e[i] = eps
        fd = (np.asarray(_leaf_u(sv, jnp.asarray(th[l] + e), xi)) - np.asarray(_leaf_u(sv, jnp.asarray(th[l] - e), xi))) / (2 * eps)
        col = D['J'][:, i] * (s if i < K else 1.)
        assert np.abs(fd - col).max() < 1e-6 * (1 + np.abs(col).max()), f'tangent column {i}'


def test_gradient_and_laplacian_match_finite_differences(setup):
    sv, th = setup
    l = _busiest_leaf(th)
    D = {k: np.asarray(v)[l] for k, v in sv.leaf_data(jnp.asarray(th)).items()}
    xi = np.asarray(_volume_nodes())
    u = lambda p: np.asarray(_leaf_u(sv, jnp.asarray(th[l]), jnp.asarray(p)))
    eps, h = 1e-4, sv.h
    for ax in (0, 1):
        e = np.zeros(2)
        e[ax] = eps
        fd = (u(xi + e) - u(xi - e)) / (2 * eps) / h                     # leaf coordinate -> physical
        assert np.abs(fd - D['du'][:, ax]).max() < 1e-5 * np.abs(D['du']).max()
    lap = sum((u(xi + e) - 2 * u(xi) + u(xi - e)) / eps ** 2 for e in (np.array([eps, 0]), np.array([0, eps]))) / h ** 2
    assert np.abs(lap - D['lap']).max() < 1e-3 * np.abs(D['lap']).max()


def test_zero_field_stays_zero(setup):
    sv, th = setup
    zero = np.zeros_like(th)
    zero[:, :sv.K] = th[:, :sv.K]                 # any latent; a = s = 0 means u = 0
    rate = np.asarray(sv.rate(jnp.asarray(zero)))
    assert np.abs(rate[:, sv.K:]).max() < 1e-14


def test_total_integral_nearly_conserved(setup):
    """u = 0 on the walls and u ~ sin^2 there: the wall flux is tiny, so the integral of u barely moves in 20 steps."""
    sv, th = setup
    before = sv.render(th).mean()
    after = sv.render(np.asarray(sv.advance(jnp.asarray(th), .0025, 20))).mean()
    assert abs(after - before) < 1e-3 * abs(before)


RESEARCH = os.environ.get('LPT_RESEARCH', '/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-burgers-tree-embeddings/'
                                          'experiments/burgers-tree-embeddings/nonlinear')


@pytest.mark.skipif(not os.path.exists(f'{RESEARCH}/dsolve.py'), reason='research code not on this machine')
def test_identical_to_research_code(params):
    """This package is a readable copy of nonlinear/dsolve.py (stage 1). Same fit, same rate, same 20 RK4 steps, bit for bit."""
    import pickle
    import sys
    sys.path.insert(0, RESEARCH)
    import dsolve
    raw = pickle.load(open(f'{RESEARCH}/out/model_k8.pkl', 'rb'))
    u0 = CS.initial_grid('devB_pulse')
    th_new, th_old = LeafFitter(params, 3)(u0), dsolve.make_fit(raw, 3)(u0)
    assert np.array_equal(th_new, th_old)
    new, old = DecoderTreeSolver(params['dec'], 3, 16), dsolve.Solver(raw['dec'], 3, 16)
    t = jnp.asarray(th_old)
    assert np.array_equal(np.asarray(new.advance(t, .0025, 20)), np.asarray(old.advance(t, .0025, 20)))
