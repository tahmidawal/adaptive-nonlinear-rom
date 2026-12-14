"""The development cases, end to end (slow: ~15-30 s per solve on a GB10, less on an A100).

Expected values are the research record (nonlinear/SUMMARY.md, stages 0, 1, 1c). Bounds allow 0.05 percentage points for
GPU / library differences (devC_ridge measured 2.17% on an A100, 2.16% on the GB10).

    pytest -m slow
"""
import pytest

from lpt import cases as CS
from lpt.validate import representation, solve

TOL = 5e-4      # 0.05 percentage points

# worst relative L2 error over t = .05 .. .25, every leaf a decoder leaf, level 3 (64 leaves, 640 unknowns), dt = 0.0025
SOLVE_L3 = {'devA_smooth': .0029, 'devB_pulse': .0093, 'devC_ridge': .0217, 'devD_two_pulses': .0088}

# best the decoder can do at all: reference fitted leaf by leaf, level 3, worst over the five times
REPRESENT_L3 = {'devA_smooth': .0025, 'devB_pulse': .0062, 'devC_ridge': .0075, 'devD_two_pulses': .0062}

# zero-shot at the unseen viscosity 2.5e-4 (nothing retrained), level 5 = same leaf-size feature c as level 3 at 1e-3
REPRESENT_LOWNU_L5 = {'devB_pulse': .0043, 'devC_ridge': .0058, 'devD_two_pulses': .0040}


@pytest.mark.slow
@pytest.mark.parametrize('case', list(SOLVE_L3))
def test_solve_level3(params, case):
    r = solve(params, case, level=3, nq=16, dt=.0025)
    assert r['status'] == 'ok'
    assert r['worst'] <= SOLVE_L3[case] + TOL, r['errors']


@pytest.mark.slow
@pytest.mark.parametrize('case', list(REPRESENT_L3))
def test_representation_level3(params, case):
    assert max(representation(params, case, 3)) <= REPRESENT_L3[case] + TOL


@pytest.mark.slow
@pytest.mark.parametrize('case', list(REPRESENT_LOWNU_L5))
def test_representation_unseen_viscosity(params, case):
    assert max(representation(params, case, 5, nu=CS.NU_LOW)) <= REPRESENT_LOWNU_L5[case] + TOL
