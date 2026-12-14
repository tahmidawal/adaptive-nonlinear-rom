"""Adaptive quadtree where EVERY leaf is a decoder leaf: the settings used in the report, and a command-line driver.

    python -m adaptive.decoder_only --cases devA,devB,devC,devD --tol 0.05 --lmax 4 --tag demo
    python -m adaptive.decoder_only --cases devC --tol 0.02 --lmax 5 --fields 1          # also saves the solution and the tree

`tol` is the split tolerance on the projection residual (eta in the report); `lmax` the deepest level (leaf width 2^-lmax).

The solver module (adaptive/solver/atsolve.py) is the research code of the study. It can also carry a second, polynomial kind of
leaf; that kind is switched off here and never used: SETTINGS below make every leaf a decoder leaf at all times
(tol_up = 0: a leaf becomes a decoder leaf at once; tol_dn < 0: it never switches back; lmin = 3: every leaf is inside the
decoder's trained range of sizes), and every run is checked for it (`check_decoder_only`).
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ATREE_REFS', os.environ.get('LPT_REFS', os.path.join(ROOT, 'refs')))
sys.path.insert(0, os.path.join(ROOT, 'adaptive', 'solver'))
WEIGHTS = os.path.join(ROOT, 'weights', 'model_k8.pkl')

SETTINGS = dict(lmin=3, lmax=6, tol_up=0., tol_dn=-1., tol_merge=3e-3, tol_fit=3e-3,
                face_mode='interp', pad='fine', init_fit='switch', sw_iters=2, merge_pred=3., cooldown_double=1)
UNIFORM = dict(tol_up=0., tol_dn=-1., tol_merge=0., face_mode='interp', pad='fine', init_fit='switch', sw_iters=2)


def make_solver(tol=.05, lmax=4, uniform_level=None, weights=WEIGHTS):
    """The adaptive solver with decoder leaves only. uniform_level: a fixed uniform tree instead (no splitting or merging)."""
    import atsolve as A
    params = pickle.load(open(weights, 'rb'))
    if uniform_level is not None:
        return A.Adaptive(params, nu=1e-3, lmin=uniform_level, lmax=uniform_level, dsplit_max=uniform_level, **UNIFORM)
    return A.Adaptive(params, nu=1e-3, tol_split=tol, dsplit_max=lmax, **SETTINGS)


def solve(sv, case):
    """Solve one development case (name such as 'devB'). Returns (saved states, info, relative L2 errors at t = 0, .05, .., .25)."""
    import atsolve as A
    from bench import burgers_cases as B, score as SC, refs as R
    C = A.C
    z, row = R.load(C.DEV, case, 1e-3)
    b = z['coefficients']
    x = (np.arange(C.N) + .5) / C.N
    S = SC.sines(x, b.shape[-1])
    defn = row['definition']
    saved, info = sv.run(lambda pts: B.initial(pts, defn), B.initial2d(x[:, None], x[None, :], defn), B.OUTPUTS)
    check_decoder_only(saved, info)
    errors = [float(np.sqrt(((sv.render(s) - S @ b[k] @ S.T) ** 2).mean()) / SC.reference_norm(b[k])) for k, s in enumerate(saved)]
    return saved, info, errors, row['case']


def check_decoder_only(saved, info):
    assert all(s['isd'].all() for s in saved), 'a saved tree has a leaf that is not a decoder leaf'
    assert not sum(info['max_by_level']['poly'].values()), 'a leaf that is not a decoder leaf existed during the run'
    assert info['to_polynomial'] == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default='devA,devB,devC,devD')
    ap.add_argument('--tol', type=float, default=.05)
    ap.add_argument('--lmax', type=int, default=4)
    ap.add_argument('--uniform', type=int, help='uniform tree at this level instead of an adaptive one')
    ap.add_argument('--repeats', type=int, default=2, help='the last solve is the warm (timed) one')
    ap.add_argument('--fields', type=int, default=0, help='1: save the solution and the tree at the output times')
    ap.add_argument('--out', default=os.path.join(ROOT, 'runs'))
    ap.add_argument('--tag', default='run')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sv = make_solver(a.tol, a.lmax, a.uniform)
    rows = []
    for case in a.cases.split(','):
        for rep in range(a.repeats):
            saved, info, errors, name = solve(sv, case)
            cold = info['wall'] if rep == 0 else cold
        rec = dict(case=name, tol=a.tol, lmax=a.lmax, uniform=a.uniform, errors=errors, worst_error=max(errors[1:]), unknowns=info['mean_unknowns'],
                   leaves=info['mean_leaves'], max_leaves=info['max_leaves'], smallest_leaf=info['smallest_leaf'], steps=info['steps'],
                   warm_seconds=info['wall'], cold_seconds=cold, splits=info['decoder_splits'], merges=info['decoder_merges'])
        rows.append(rec)
        json.dump(rows, open(os.path.join(a.out, a.tag + '.json'), 'w'), indent=1)
        print(f"{name:16s} worst error {100 * rec['worst_error']:.2f}%   unknowns {rec['unknowns']:.0f}   leaves up to {rec['max_leaves']}"
              f"   steps {rec['steps']}   warm {rec['warm_seconds']:.2f} s   splits/merges {rec['splits']}/{rec['merges']}", flush=True)
        if a.fields:
            keep = dict(times=np.asarray([0.] + [.05, .1, .15, .2, .25]))
            for k, s in enumerate(saved):
                keep[f'u_{k}'] = sv.render(s)[::4, ::4].astype(np.float32)
                keep[f'lev_{k}'] = s['lev'].astype(np.int8)
                keep[f'idx_{k}'] = s['idx'].astype(np.int16)
                keep[f'dec_{k}'] = s['isd']
                keep[f'err_{k}'] = errors[k]
            np.savez_compressed(os.path.join(a.out, f'fields_{name}.npz'), **keep)


if __name__ == '__main__':
    main()
