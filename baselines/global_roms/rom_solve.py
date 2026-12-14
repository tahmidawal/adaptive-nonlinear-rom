"""B12: reduced-model baselines run as real time-stepping solvers on benchmark v1 (viscosity 0.001).

Models are trained here on the same snapshots as rom_baselines.py and then marched in time from the
initial field only. The reference is used afterwards for scoring.

  pod, ae : decoder g(z) on a uniform G x G grid. Least-squares Petrov-Galerkin (LSPG): each
            Crank-Nicolson step minimizes the grid residual of a 4th-order finite-difference Burgers
            operator over the latent z by Gauss-Newton. No hyper-reduction (every grid point is used).
  coord   : CROM-style network u(x, y; z). The equation is evaluated at fixed sample points through
            derivatives of the network, the latent velocity is the least-squares solution of
            (du/dz) zdot = u_t, and z is advanced with classical RK4.

Initial latents are best fits to the initial field. Timings are warm (second run of the same solve).
Own implementations with modest tuning; not reproductions of published checkpoints.
"""
import argparse, pickle, time
from common import *
import bench_cases as B, bench_score as SC
import rom_baselines as RB

OUT_STEPS = [0., .05, .1, .15, .2, .25]


def fd_rhs(u, nu, h):
    """4th-order central Burgers right-hand side on a cell-centred grid with zero walls (odd ghost cells)."""
    def ext(v, axis):
        v = jnp.moveaxis(v, axis, 0); e = jnp.concatenate([-v[1:2], -v[0:1], v, -v[-1:], -v[-2:-1]]); return jnp.moveaxis(e, 0, axis)
    def d1(v, axis):
        e = jnp.moveaxis(ext(v, axis), axis, 0); r = (-e[4:]+8*e[3:-1]-8*e[1:-3]+e[:-4])/(12*h); return jnp.moveaxis(r, 0, axis)
    def d2(v, axis):
        e = jnp.moveaxis(ext(v, axis), axis, 0); r = (-e[4:]+16*e[3:-1]-30*e[2:-2]+16*e[1:-3]-e[:-4])/(12*h*h); return jnp.moveaxis(r, 0, axis)
    return -u*(d1(u, 0)+d1(u, 1))+nu*(d2(u, 0)+d2(u, 1))


def lspg(decode, k, G, nu, dt, scale, gn=3):
    """Returns step(z) -> (z_next, residual ratio) for Crank-Nicolson LSPG on the grid."""
    h = 1./G
    phys = lambda z: (scale*decode(z)).reshape(G, G)
    def residual(z, un, fn):
        u = phys(z); return ((u-un)-.5*dt*(fd_rhs(u, nu, h)+fn)).reshape(-1)/scale
    jac = jax.jacfwd(residual)
    @jax.jit
    def step(z):
        un = phys(z); fn = fd_rhs(un, nu, h); zn = z; r0 = jnp.linalg.norm(residual(z, un, fn))
        for _ in range(gn):
            r = residual(zn, un, fn); J = jac(zn, un, fn); H = J.T@J
            zn = zn-jnp.linalg.solve(H+1e-10*jnp.trace(H)/k*jnp.eye(k), J.T@r)
        return zn, jnp.linalg.norm(residual(zn, un, fn))/r0
    return step


def crom(dec_xy, k, pts, nu, dt, scale):
    """Returns step(z) for CROM-style latent evolution at sample points with RK4."""
    def u_of(z, p): return scale*dec_xy(z, p)
    grad = jax.grad(u_of, argnums=1); hess = jax.hessian(u_of, argnums=1)
    def rhs(z):
        u = jax.vmap(lambda p: u_of(z, p))(pts); g = jax.vmap(lambda p: grad(z, p))(pts); hs = jax.vmap(lambda p: hess(z, p))(pts)
        f = -u*(g[:, 0]+g[:, 1])+nu*(hs[:, 0, 0]+hs[:, 1, 1])
        J = jax.jacfwd(lambda zz: jax.vmap(lambda p: u_of(zz, p))(pts))(z); H = J.T@J
        return jnp.linalg.solve(H+1e-8*jnp.trace(H)/k*jnp.eye(k), J.T@f)
    @jax.jit
    def step(z):
        k1 = rhs(z); k2 = rhs(z+.5*dt*k1); k3 = rhs(z+.5*dt*k2); k4 = rhs(z+dt*k3)
        return z+dt*(k1+2*k2+2*k3+k4)/6, jnp.zeros(())
    return step


def march(step, z0, dt, full, refs, repeats=1):
    """One compiled warm-up step (timed separately), then a full timed run: warm solve seconds."""
    steps = int(round(.25/dt)); marks = {int(round(t/dt)): i for i, t in enumerate(OUT_STEPS)}; out = None
    t0 = time.perf_counter(); jax.block_until_ready(step(z0)[0]); cold = time.perf_counter()-t0
    for rep in range(repeats):
        t0 = time.perf_counter(); z = z0; saved = {0: z}; ok = True; worst_res = 0.
        for n in range(1, steps+1):
            z, r = step(z)
            if n in marks: saved[marks[n]] = z
            if n % 20 == 0:
                if not bool(jnp.all(jnp.isfinite(z))): ok = False; break
        jax.block_until_ready(z); wall = time.perf_counter()-t0
        if not ok or not bool(jnp.all(jnp.isfinite(z))):
            return dict(status='diverged', wall_seconds=wall, compile_and_first_step_seconds=cold, steps=steps)
        errs = [float(jnp.linalg.norm(full(saved[i])-refs[i])/jnp.linalg.norm(refs[i])) for i in range(6)]
        out = dict(status='ok', errors=errs, worst_evolved=max(errs[1:]), wall_seconds=wall, compile_and_first_step_seconds=cold, steps=steps)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--nu', type=float, default=.001)
    ap.add_argument('--grid', type=int, default=256); ap.add_argument('--pod', default='64,256,1024'); ap.add_argument('--ae', default='16,64')
    ap.add_argument('--coord', default='32,64'); ap.add_argument('--ae-steps', type=int, default=6000); ap.add_argument('--coord-steps', type=int, default=20000)
    ap.add_argument('--dt', type=float, default=1.25e-3); ap.add_argument('--samples', type=int, default=4096); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--ext-jobs', default='b11trainextL'); ap.add_argument('--ae-hidden', type=int, default=2048); ap.add_argument('--coord-width', type=int, default=256)
    ap.add_argument('--coord-depth', type=int, default=5); ap.add_argument('--coord-batch', type=int, default=16); ap.add_argument('--fom', type=int, default=0)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); G = a.grid
    v1, h1 = RB.load('b10refs2d', a.nu, {'train', 'dev'}); ext = []; h2 = []
    for j in [q for q in a.ext_jobs.split(',') if q]:
        e, h = RB.load(j, a.nu, {'trainext', 'trainext2'}); ext += e; h2.append(h)
    x = (np.arange(G)+.5)/G; S = SC.sines(x, 511)
    Xtr = np.concatenate([RB.to_grid(b, S) for r, b in v1 if r['cohort'] == 'train']+[RB.to_grid(b, S) for r, b in ext]).reshape(-1, G*G)
    dev = [(r, RB.to_grid(b, S).reshape(-1, G*G)) for r, b in v1 if r['cohort'] == 'dev']
    scale = float(np.abs(Xtr).max()); Xn = jnp.asarray(Xtr/scale); norms = jnp.linalg.norm(Xn, axis=1)
    result = dict(meta=meta() if a.smoke else preflight(), status='running', version=B.VERSION, nu=a.nu, grid=G, dt=a.dt, training_snapshots=int(len(Xtr)),
                  source_sha256=[h1]+h2, training_cases=int(sum(r['cohort'] == 'train' for r, _ in v1)+len(ext)), test_cohort_read=False,
                  solver=dict(pod_ae='Crank-Nicolson LSPG, 3 Gauss-Newton iterations, 4th-order finite differences on the full grid, no hyper-reduction',
                              coord=f'CROM-style: PDE at {a.samples} fixed sample points through network derivatives, least-squares latent velocity, RK4'),
                  interpretation='real solves from the initial field; own implementations with modest tuning', models=[])
    save(out/'result.json', result)
    def run(name, lat, decode_grid, make_step, z0_of, extra):
        rows = []
        for r, F in dev:
            refs = [jnp.asarray(f) for f in F]; f0 = jnp.asarray(F[0]/scale)
            z0, best = z0_of(f0); floor = float(jnp.linalg.norm(scale*decode_grid(z0)-refs[0])/jnp.linalg.norm(refs[0]))
            rec = march(make_step, z0, a.dt, lambda z: scale*decode_grid(z), refs); rec.update(case=r['case'], initial_fit_error=floor); rows.append(rec)
            print('romsolve', name, lat, r['case'], rec['status'], rec.get('worst_evolved'), round(rec['wall_seconds'], 2), flush=True)
        ok = [q for q in rows if q['status'] == 'ok' and 'smooth' not in q['case']]
        result['models'].append(dict(model=name, latent=lat, cases=rows, worst_dev=max((q['worst_evolved'] for q in ok), default=None), **extra)); save(out/'result.json', result)
    if a.fom:                                                    # the grid solver the grid-based models project onto, on its own
        h = 1./G; dtf = a.dt/2
        @jax.jit
        def fstep(u):
            f = lambda v: fd_rhs(v.reshape(G, G), a.nu, h).reshape(-1)
            k1 = f(u); k2 = f(u+.5*dtf*k1); k3 = f(u+.5*dtf*k2); k4 = f(u+dtf*k3); return u+dtf*(k1+2*k2+2*k3+k4)/6, jnp.zeros(())
        rows = []
        for r, F in dev:
            refs = [jnp.asarray(f) for f in F]; rec = march(fstep, refs[0], dtf, lambda z: z, refs); rec.update(case=r['case'], initial_fit_error=0.); rows.append(rec)
            print('romsolve fom', G*G, r['case'], rec['status'], rec.get('worst_evolved'), round(rec['wall_seconds'], 2), flush=True)
        result['models'].append(dict(model='fom', latent=G*G, cases=rows, train_seconds=0., worst_dev=max(q['worst_evolved'] for q in rows if q['status'] == 'ok' and 'smooth' not in q['case']))); save(out/'result.json', result)
    # POD
    t = time.perf_counter(); _, sv, Vt = np.linalg.svd(Xtr/scale, full_matrices=False); tpod = time.perf_counter()-t
    for k in [int(v) for v in a.pod.split(',') if v]:
        if k > len(sv): continue
        Bk = jnp.asarray(Vt[:k]); dec = lambda z, Bk=Bk: Bk.T@z
        run('pod', k, dec, lspg(dec, k, G, a.nu, a.dt, scale), lambda f, Bk=Bk: (Bk@f, None), dict(train_seconds=tpod))
    key = jax.random.PRNGKey(20261201)
    # shallow autoencoder
    for lat in [int(v) for v in a.ae.split(',') if v]:
        key, k1, k2, k3 = jax.random.split(key, 4)
        params = dict(enc=RB.mlp_init(k1, [G*G, 1024, lat]), dec=RB.mlp_init(k2, [lat, a.ae_hidden, G*G]))
        def loss(p, idx):
            f = Xn[idx]; rec = jax.vmap(lambda q: RB.mlp(p['dec'], RB.mlp(p['enc'], q)))(f)
            return jnp.mean(jnp.sum((rec-f)**2, 1)/norms[idx]**2)
        params, hist, secs = RB.train(loss, params, a.ae_steps, 1e-3, k3, lambda k: jax.random.choice(k, len(Xn), (64,), replace=False), f'ae{lat}')
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(out/f'ae{lat}.pkl', 'wb'))
        dec = lambda z, p=params: RB.mlp(p['dec'], z)
        run('ae', lat, dec, lspg(dec, lat, G, a.nu, a.dt, scale), lambda f, p=params, dec=dec: RB.fit_latent(dec, RB.mlp(p['enc'], f), f), dict(train_seconds=secs, final_train_loss=hist[-1][1]))
    # coordinate network
    freq = jnp.asarray([1., 2., 4., 8., 16., 32.]); xy = jnp.stack(jnp.meshgrid(jnp.asarray(x), jnp.asarray(x), indexing='ij'), -1).reshape(-1, 2)
    def feats(p):
        ph = 2*jnp.pi*p[..., None]*freq
        return jnp.concatenate([2*p-1, jnp.sin(ph).reshape(p.shape[:-1]+(-1,)), jnp.cos(ph).reshape(p.shape[:-1]+(-1,))], -1)
    FE = feats(xy); bnd = 16*xy[:, 0]*(1-xy[:, 0])*xy[:, 1]*(1-xy[:, 1]); sub = jnp.asarray(np.arange(0, G, max(1, G//32))); coarse = (sub[:, None]*G+sub[None]).reshape(-1)
    rng = np.random.default_rng(1); pts_idx = jnp.asarray(rng.choice(G*G, min(a.samples, G*G), replace=False)); pts = xy[pts_idx]
    for lat in [int(v) for v in a.coord.split(',') if v]:
        key, k1, k2, k3 = jax.random.split(key, 4)
        params = dict(enc=RB.mlp_init(k1, [len(coarse), 512, 512, lat]), dec=RB.mlp_init(k2, [FE.shape[1]+lat]+[a.coord_width]*a.coord_depth+[1]))
        def dec_idx(p, z, idx):
            hh = jnp.concatenate([FE[idx], jnp.broadcast_to(z, (len(idx), len(z)))], -1); return bnd[idx]*RB.mlp(p['dec'], hh, jnp.tanh)[:, 0]
        def loss(p, batch):
            idx, pp = batch; f = Xn[idx]; rec = jax.vmap(lambda q, w: dec_idx(p, RB.mlp(p['enc'], q[coarse]), w))(f, pp); tgt = jnp.take_along_axis(f, pp, 1)
            return jnp.mean(jnp.sum((rec-tgt)**2, 1)/jnp.sum(tgt**2, 1))
        def sample(k):
            ka, kb = jax.random.split(k); return jax.random.choice(ka, len(Xn), (a.coord_batch,), replace=False), jax.random.randint(kb, (a.coord_batch, 4096), 0, G*G)
        params, hist, secs = RB.train(loss, params, a.coord_steps, 5e-4, k3, sample, f'coord{lat}', every=2500)
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), open(out/f'coord{lat}.pkl', 'wb'))
        def dec_xy(z, p, params=params):                       # scalar field value at one point, differentiable in the point
            hh = jnp.concatenate([feats(p), z]); return 16*p[0]*(1-p[0])*p[1]*(1-p[1])*RB.mlp(params['dec'], hh, jnp.tanh)[0]
        allidx = jnp.arange(G*G); full = jax.jit(lambda z, params=params: dec_idx(params, z, allidx))
        fit_idx = jnp.asarray(np.random.default_rng(0).choice(G*G, min(16384, G*G), replace=False))
        z0_of = lambda f, params=params: RB.fit_latent(lambda z: dec_idx(params, z, fit_idx), RB.mlp(params['enc'], f[coarse]), f[fit_idx])
        run('coord', lat, full, crom(dec_xy, lat, pts, a.nu, a.dt, scale), z0_of, dict(train_seconds=secs, final_train_loss=hist[-1][1], sample_points=int(len(pts))))
    result['status'] = 'complete'; save(out/'result.json', result)


if __name__ == '__main__':
    main()
