"""Generate the Burgers benchmark references (spectral, see bench/spectral.py).

  python scripts/make_references.py --out refs/burgers2d --dim 2            # about a minute on one GPU
  python scripts/make_references.py --out refs/burgers3d --dim 3            # several minutes, needs ~20 GB of GPU memory

Each case is solved with N modes per axis and with N/2; the largest difference between them at the
output times, plus the change from halving the time step at N/2, plus the size of the coefficients
dropped when storing only `keep` modes, is the reference's "allowance" (its own uncertainty).
"""
import sys, argparse, json, functools
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.util import *
from bench import burgers_cases as B, spectral as P

solver = functools.lru_cache(None)(P.trajectory)                    # one compiled solver per (N, dt)
BLOCKS = 5                                                         # outputs every 0.05


def dt_for(n, factor=8):
    """Largest dt = 0.05/m with dt <= 1/(factor n), m an even integer, so output times are hit exactly."""
    return .025/int(np.ceil(.025*factor*n))


def initial_coefficients(d, case, N):
    x, w = P.composite_gl(64, 32)
    if d == 2:
        X, Y = np.meshgrid(x, x, indexing='ij'); u = B.initial2d(X, Y, case); S = np.sin(np.pi*x[:, None]*np.arange(1, N)[None])
        return 4*S.T@(w[:, None]*u*w[None, :])@S
    base = np.sin(np.pi*x)**2; g0 = P.sine_integrals(base, x, w, N); b = case['background']*np.einsum('i,j,k->ijk', g0, g0, g0)
    for g in case['gaussians']:
        ax = [P.sine_integrals(base*np.exp(-.5*((x-c)/s)**2), x, w, N) for c, s in zip(g['center'], g['sigma'])]
        b = b+g['amplitude']*np.einsum('i,j,k->ijk', *ax)
    return b


def crop(v, n, d):
    """Coefficient array(s) cut or zero-padded to n-1 modes on each of the last d axes."""
    out = np.zeros(v.shape[:v.ndim-d]+(n-1,)*d); m = min(n-1, v.shape[-1]); sl = (Ellipsis,)+(slice(0, m),)*d; out[sl] = v[sl]
    return out


def reldiff(lo, hi, d):
    q = crop(lo, hi.shape[-1]+1, d); t = len(hi)
    return np.linalg.norm((q-hi).reshape(t, -1), axis=1)/np.linalg.norm(hi.reshape(t, -1), axis=1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--dim', type=int, default=2); ap.add_argument('--nu', type=float)
    ap.add_argument('--n', type=int, help='reference modes per axis (default 1024 in 2D, 256 in 3D)'); ap.add_argument('--keep', type=int, help='stored modes per axis (default n/2)')
    ap.add_argument('--cases', default=''); ap.add_argument('--ladder', help='also time uniform spectral solves at these N (default 32..256 in 2D, 16..64 in 3D); "none" to skip'); a = ap.parse_args()
    d = a.dim; nu = a.nu or B.NU[d]; n = a.n or (1024 if d == 2 else 256); keep = a.keep or n//2; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    ladder = [] if a.ladder == 'none' else [int(x) for x in (a.ladder or ('32,64,128,256' if d == 2 else '16,32,64')).split(',')]
    result = dict(meta=meta(), status='running', version=B.VERSION, dim=d, nu=nu, reference_N=n, stored_modes=keep, rows=[]); save(out/'result.json', result)
    for case in B.cases(d):
        if a.cases and not any(c in case['case'] for c in a.cases.split(',')): continue
        bfull = initial_coefficients(d, case, min(n, 512)); b0 = lambda m: jnp.asarray(crop(bfull, m, d)); half = n//2
        def run(m, dt):
            v, sec = timer(lambda: solver(m, d, nu, dt, BLOCKS, round(.05/dt))(b0(m))); v = np.asarray(v); assert np.isfinite(v).all(); return v, sec
        v, sec = run(n, dt_for(n)); h, _ = run(half, dt_for(half)); h2, _ = run(half, dt_for(half)/2)
        gap = reldiff(h, v, d); temporal = reldiff(h, h2, d); kept = crop(v, keep, d); ax = tuple(range(1, d+1))
        tail = np.sqrt(np.maximum(0, (v**2).sum(ax)-(kept**2).sum(ax))/(v**2).sum(ax)); allowance = float(gap[1:].max()+temporal[1:].max()+tail.max())
        spectral = [dict(N=half, dt=dt_for(half), unknowns=(half-1)**d, worst_evolved=float(gap[1:].max()))]
        for m in ladder:                                               # the uniform spectral solver as a baseline: error and warm seconds per resolution
            if m >= half: continue
            w, _ = run(m, dt_for(m)); _, warm = run(m, dt_for(m)); spectral.append(dict(N=m, dt=dt_for(m), unknowns=(m-1)**d, seconds_warm=warm, worst_evolved=float(reldiff(w, v, d)[1:].max())))
        _, warm = run(half, dt_for(half)); spectral[0]['seconds_warm'] = warm; spectral.sort(key=lambda r: r['N'])
        label = f"{case['case']}_nu{nu:g}"; path = out/f'{label}.npz'
        np.savez_compressed(path, coefficients=kept, times=np.arange(BLOCKS+1)*.05, nu=nu, case=case['case'], definition_json=json.dumps(case, sort_keys=True))
        result['rows'].append(dict(label=label, case=case['case'], nu=nu, definition=case, reference_N=n, stored_modes=keep, dt=dt_for(n), seconds=sec, gap_to_half_resolution=gap,
                                   temporal_change_half_dt=temporal, truncation_tail=tail, allowance=allowance, spectral=spectral, file=path.name, sha256=digest(path), bytes=path.stat().st_size))
        save(out/'result.json', result); print('reference', label, 'N', n, 'seconds', round(sec, 1), 'allowance', allowance, flush=True)
    result.update(status='complete'); save(out/'result.json', result)


if __name__ == '__main__':
    main()
