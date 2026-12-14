"""The adaptive tree with decoder leaves only: it stays decoder-only, keeps the integral, and reproduces the report's numbers."""
import numpy as np
import pytest

from adaptive import decoder_only as D

REPORT = {'devA': 0.2930, 'devB': 0.7227}        # worst error (%) at tol = 0.05, deepest level 4 (results/adaptive/adaptive.json)


@pytest.fixture(scope='module')
def solver():
    return D.make_solver(tol=.05, lmax=4)


@pytest.mark.slow
@pytest.mark.parametrize('case', sorted(REPORT))
def test_adaptive_decoder_only_run(solver, case):
    saved, info, errors, _ = D.solve(solver, case)          # solve() itself asserts that every leaf is a decoder leaf
    assert abs(100 * max(errors[1:]) - REPORT[case]) < 0.02
    assert all(s['isd'].all() for s in saved)
    integrals = [solver.integral(s) for s in saved]         # u = 0 on the walls and is tiny near them: the integral barely moves
    assert max(abs(i - integrals[0]) for i in integrals) < 2e-3 * abs(integrals[0])
    if case == 'devB':
        assert info['decoder_splits'] > 0 and info['decoder_merges'] > 0 and info['max_leaves'] > 64      # the tree did adapt
