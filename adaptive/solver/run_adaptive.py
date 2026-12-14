"""Adaptive mixed (polynomial / decoder) tree on the Burgers development cases, scored like scripts/run_burgers.py.

  python run_adaptive.py --out DIR --cases devA,devB,devC,devD --nu 1e-3 --configs "tol_up=3e-3,tol_split=1e-3;tol_up=1e-2" [--poly "3:1e-2:8;2:1e-2:8"]

Each config is a comma list of Adaptive(...) keyword overrides. Every (case, config) is solved `--repeats` times in one process; the
last solve is the warm time. --poly also runs the adaptive polynomial tree (release/.../scripts/run_burgers.py) in the same job, on
the same GPU, into DIR/polytree. The reference is used only for scoring. Writes DIR/adaptive.json.
"""
import sys, os, json, time, pickle, argparse, subprocess
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)


def parse(cfg):
    kw = {}
    for item in filter(None, cfg.split(',')):
        k, v = item.split('='); kw[k] = v if k in ('face_mode', 'sub_mode', 'sub_sel', 'pad', 'init_fit', 'lin', 'jz') else (v == '1' or v == 'True') if k in ('f32',) else (int(v) if k in ('lmin', 'lmax', 'dlo', 'dhi', 'check', 'dwell', 'nq', 'pivot', 'cooldown', 'max_merge_fits', 'dsplit_max', 'fit_iters', 'nsub', 'sw_iters', 'cooldown_double', 'render32') else float(v))
    return kw


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--cases', default='devA,devB,devC,devD'); ap.add_argument('--nu', type=float, default=1e-3)
    ap.add_argument('--configs', default=''); ap.add_argument('--repeats', type=int, default=2); ap.add_argument('--poly', default=''); ap.add_argument('--tag', default='adaptive'); ap.add_argument('--log', type=int, default=0); ap.add_argument('--impl', default='c', help="'b' = frozen step-B solver (atsolve_b.py), 'c' = current"); ap.add_argument('--model', default='', help='decoder weights (default: nonlinear/out/model_k8.pkl)')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); A = __import__('atsolve_b' if a.impl == 'b' else 'atsolve'); C = A.C
    from bench import burgers_cases as B, score as SC, refs as R
    NU = a.nu; shift = int(round(np.log2(1e-3/NU))); refs = C.DEV if NU == 1e-3 else C.REFS_ROOT+'/burgers2d_hard'
    params = pickle.load(open(a.model if a.model else f'{C.HERE}/out/model_k8.pkl', 'rb')); p = f'{a.out}/{a.tag}.json'; rows = json.load(open(p)) if os.path.exists(p) else []
    meta = dict(devices=[str(d) for d in jax.devices()], jax=jax.__version__, gpu=os.popen('nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null').read().strip())
    x = (np.arange(C.N)+.5)/C.N; Nf = C.N << shift; xf = (np.arange(Nf)+.5)/Nf
    for cfg in a.configs.split(';'):
        kw = parse(cfg); sv = A.Adaptive(params, nu=NU, **kw)                       # one solver per config: kernels are shared by the cases (as for the polynomial tree's plan)
        for case in a.cases.split(','):
            z, row = R.load(refs, case, NU); b = z['coefficients']; S = SC.sines(x, b.shape[-1]); ref = [S@b[k]@S.T for k in range(6)]; defn = row['definition']
            u0fn = lambda pts: B.initial(pts, defn); u0 = B.initial2d(xf[:, None], xf[None, :], defn); rec = dict(case=row['case'], nu=NU, config=cfg, settings=kw, meta=meta, impl=a.impl, model=os.path.basename(a.model) if a.model else 'model_k8.pkl', status='ok')
            try:
                for rep in range(a.repeats):
                    saved, info = sv.run(u0fn, u0, B.OUTPUTS, log=(row['case'] if a.log and rep == 0 else None))
                    if rep == 0: rec['cold_seconds'] = info['wall']; rec['kernels_after_cold'] = dict(info['kernels'])
            except Exception as e:
                rec.update(status='failed', error=repr(e)[:300]); rows.append(rec); json.dump(rows, open(p, 'w'), indent=1); print(case, cfg, 'FAILED', repr(e)[:300], flush=True); continue
            rec.update(info); rec['warm_seconds'] = rec.pop('wall'); rec['new_advance_shapes_warm'] = info['new_advance_shapes']
            rec['errors'] = [float(np.sqrt(((sv.render(s)-ref[k])**2).mean())/SC.reference_norm(b[k])) for k, s in enumerate(saved)]
            rec['at_outputs'] = [dict(leaves=len(s['lev']), **sv.counts(s)) for s in saved]; rec['integral_at_outputs'] = [sv.integral(s) for s in saved]
            if info['ok']: rec['worst_evolved'] = max(rec['errors'][1:])
            else: rec.update(status='blew up (non-finite)', reached_output=len(saved)-1)
            rows.append(rec); json.dump(rows, open(p, 'w'), indent=1)
            print(row['case'], '|', cfg, '|', rec['status'], 'err%', [round(100*e, 2) for e in rec['errors']], 'unk', round(rec['mean_unknowns']), 'leaves', round(rec['mean_leaves'], 1), 'dec', round(rec['mean_decoder_leaves'], 1), 'hmin 1/%d' % round(1/rec['smallest_leaf']),
                  'steps', rec['steps'], 'warm', round(rec['warm_seconds'], 2), 'loop', round(rec['loop_seconds'], 2), 'init', round(rec['init_seconds'], 2), 'fit', round(rec['fit_seconds'], 2), 'sense', round(rec['sense_seconds'], 2), 'regrid', round(rec['regrid_seconds'], 2),
                  'up/dn/split/merge', rec['to_decoder'], rec['to_polynomial'], rec['decoder_splits'], rec['decoder_merges'], 'cold', round(rec['cold_seconds'], 1), 'kern', rec['kernels'], 'dec@out', [s['dec'] for s in rec['at_outputs']], flush=True)
    if a.poly:
        cmd = [sys.executable, f'{C.REPO}/scripts/run_burgers.py', '--out', f'{a.out}/polytree_{a.tag}', '--refs', refs, '--dim', '2', '--nu', str(NU), '--cases', a.cases, '--plan', a.poly, '--repeats', str(a.repeats)]
        print(' '.join(cmd), flush=True); subprocess.run(cmd, check=False)


if __name__ == '__main__':
    main()
