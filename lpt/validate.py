"""Validation of the trained decoder on the held-out development cases. Two questions, in this order:

  1. representation  - can the decoder hold the TRUE solution on leaves of a given size?   (fit the reference, no solve)
  2. solve           - does the decoder-leaf solver track the true solution in time?       (fit u0 only, then solve)

The reference is only ever used for scoring (and, in 1, as the field that is fitted).

    python -m lpt.validate represent devB_pulse --level 3
    python -m lpt.validate represent devB_pulse --level 5 --nu 2.5e-4          # zero-shot, unseen viscosity
    python -m lpt.validate solve devB_pulse --level 3 --dt 0.0025
    python -m lpt.validate solve all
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
from .tree import leaf_pixels, paste

WEIGHTS = os.environ.get('LPT_WEIGHTS', os.path.join(os.path.dirname(os.path.dirname(__file__)), 'weights', 'model_k8.pkl'))


def representation(params, case, level, nu=CS.NU, iters=20):
    """Fit the reference at every output time on a uniform level-`level` tree. Returns relative errors at t = .05 .. .25."""
    fitter = LeafFitter(params, level, nu=nu, iters=iters)
    dec = params['dec']
    c = float(M.cfeat(level, nu))
    m = fitter.grid >> level
    xi = jnp.asarray(leaf_pixels(m))
    render = jax.jit(jax.vmap(lambda t: M.leaf_field(dec, t, c, xi)))
    errs = []
    for b in CS.reference_coefficients(case, nu)[1:]:
        u = CS.synth(b, fitter.grid)
        th = jnp.asarray(fitter(u))
        G = np.concatenate([np.asarray(render(th[i:i + 64])) for i in range(0, len(th), 64)])
        errs.append(CS.rel_error(paste(G.reshape(-1, m, m), level), b))
    return errs


def solve(params, case, level=3, nq=16, dt=.0025, nu=CS.NU, f32=False, pen=10., damp=1e-10):
    """Fit u0 onto decoder leaves, solve to t = 0.25, score at the five output times. Returns a result dict."""
    assert nu == CS.NU, 'the decoder-only solver was validated at nu = 1e-3 only (see README)'
    sv = DecoderTreeSolver(params['dec'], level, nq, nu=nu, pen=pen, damp=damp,
                           dtype=jnp.float32 if f32 else jnp.float64)
    fitter = LeafFitter(params, level, nu=nu)
    b = CS.reference_coefficients(case, nu)
    nsub = int(round(.05 / dt))
    assert abs(nsub * dt - .05) < 1e-12, 'dt must divide 0.05'

    t0 = time.perf_counter()
    th = fitter(CS.initial_grid(case))
    t_fit = time.perf_counter() - t0
    states, ok = [th], True
    for _ in CS.OUTPUT_TIMES:
        th = np.asarray(sv.advance(jnp.asarray(states[-1], sv.dtype), dt, nsub), np.float64)
        if not np.isfinite(th).all():
            ok = False
            break
        states.append(th)
    wall = time.perf_counter() - t0

    errors = [CS.rel_error(sv.render(s), b[k]) for k, s in enumerate(states)]
    return dict(case=case, level=level, nq=nq, dt=dt, nu=nu, f32=f32, leaves=sv.n ** 2, unknowns=sv.unknowns,
                steps=nsub * len(CS.OUTPUT_TIMES), status='ok' if ok else f'blew up after output {len(states) - 1}',
                errors=errors, worst=max(errors[1:]) if ok else float('inf'),
                seconds=wall, fit_seconds=t_fit, states=states)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('what', choices=['represent', 'solve'])
    ap.add_argument('case', help="case name or 'all'")
    ap.add_argument('--level', type=int, default=3)
    ap.add_argument('--nq', type=int, default=16)
    ap.add_argument('--dt', type=float, default=.0025)
    ap.add_argument('--nu', type=float, default=CS.NU)
    ap.add_argument('--f32', action='store_true', help='single-precision network evaluations in the solver')
    ap.add_argument('--weights', default=WEIGHTS)
    a = ap.parse_args()
    params = M.load(a.weights)
    for case in (list(CS.CASES) if a.case == 'all' else [a.case]):
        if a.what == 'represent':
            e = representation(params, case, a.level, a.nu)
            print(f'{case:16s} level {a.level} nu {a.nu:g}  best-fit error per output: {[f"{100*x:.2f}%" for x in e]}', flush=True)
        else:
            r = solve(params, case, a.level, a.nq, a.dt, a.nu, a.f32)
            r.pop('states')
            print(f'{case:16s} level {a.level}: {r["status"]}, worst {100*r["worst"]:.2f}%, '
                  f'errors {[f"{100*x:.2f}%" for x in r["errors"]]}, {r["unknowns"]} unknowns, {r["seconds"]:.1f} s', flush=True)
            print(json.dumps({k: v for k, v in r.items() if k != 'errors'}), flush=True)


if __name__ == '__main__':
    main()
