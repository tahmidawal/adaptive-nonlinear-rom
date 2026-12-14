"""B11 reduced-model baselines on benchmark v1 (viscosity 0.001): best-fit floors on held-out cases.

Three global reduced models are trained on the same training snapshots (v1 training cohort plus the
appended training-only cohort) and then asked how closely they can represent each held-out development
snapshot when their latent variables are fitted directly to the true field:

    pod      : linear POD basis (the classical reduced basis)
    ae       : shallow autoencoder NM-ROM in the style of Kim, Choi, Widemann and Zohdi (one hidden layer each way)
    coord    : coordinate-network NM-ROM in the style of CROM (an MLP of position and latent code)

A best fit is a floor: a time-stepping solve with the same model cannot have lower error than this.
These are our own implementations with modest tuning, not reproductions of published checkpoints.
The sealed test cohort is never read.
"""
import argparse, time
import optax
from common import *
import bench_cases as B, bench_score as SC
from patch_tree_offline import locate


def load(job, nu, cohorts):
    refs = locate(job); src = json.loads((refs/'result.json').read_text()); out = []
    for r in src['rows']:
        if r['cohort'] in cohorts and abs(r['nu']-nu) < 1e-12:
            assert digest(refs/r['file']) == r['sha256']; out.append((r, np.load(refs/r['file'])['coefficients']))
    return out, digest(refs/'result.json')


def to_grid(b, S):
    T = S[:, :b.shape[-1]]
    return T@b@T.T                      # (t, x, y); matmul, not a three-operand einsum (which is orders slower)


def mlp_init(key, sizes):
    ps = []
    for k, (a, b) in zip(jax.random.split(key, len(sizes)-1), zip(sizes[:-1], sizes[1:])):
        ps.append(dict(w=jax.random.normal(k, (a, b))*np.sqrt(1./a), b=jnp.zeros(b)))
    return ps


def mlp(ps, x, act=jax.nn.swish):
    for p in ps[:-1]: x = act(x@p['w']+p['b'])
    return x@ps[-1]['w']+ps[-1]['b']


def train(loss, params, steps, lr, key, sample, log, every=1000):
    sched = optax.cosine_decay_schedule(lr, steps, alpha=1e-2); opt = optax.adam(sched); state = opt.init(params)
    @jax.jit
    def update(params, state, batch):
        v, g = jax.value_and_grad(loss)(params, batch); up, state = opt.update(g, state); return optax.apply_updates(params, up), state, v
    hist = []; t = time.perf_counter()
    for i in range(steps):
        key, k = jax.random.split(key); params, state, v = update(params, state, sample(k))
        if i % every == 0 or i == steps-1: hist.append((i, float(v))); print(log, i, float(v), round(time.perf_counter()-t, 1), flush=True)
    return params, hist, time.perf_counter()-t


def fit_latent(decode, z0, target, iters=30):
    """Levenberg-Marquardt on the latent only: the best this decoder can do for one field."""
    res = lambda z: decode(z)-target
    jac = jax.jit(jax.jacfwd(res)); r_ = jax.jit(res); z = z0; lam = 1e-3; r = r_(z); best = float(r@r)
    for _ in range(iters):
        J = jac(z); H = J.T@J; g = J.T@r; ok = False
        for _ in range(8):
            zn = z-jnp.linalg.solve(H+lam*jnp.diag(jnp.diag(H))+1e-12*jnp.eye(len(z)), g); rn = r_(zn); v = float(rn@rn)
            if np.isfinite(v) and v < best: z, r, best, lam, ok = zn, rn, v, lam/3, True; break
            lam *= 4
        if not ok: break
    return z, best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--nu', type=float, default=.001)
    ap.add_argument('--grid', type=int, default=256); ap.add_argument('--latents', default='16,32,64')
    ap.add_argument('--ae-steps', type=int, default=6000); ap.add_argument('--coord-steps', type=int, default=30000)
    ap.add_argument('--coord-latents', default='32,64'); a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); G = a.grid
    v1, h1 = load('b10refs2d', a.nu, {'train', 'dev'}); ext, h2 = load('b11trainextL', a.nu, {'trainext'})
    x = (np.arange(G)+.5)/G; S = SC.sines(x, 511)
    Xtr = np.concatenate([to_grid(b, S) for r, b in v1 if r['cohort'] == 'train']+[to_grid(b, S) for r, b in ext]).reshape(-1, G*G)
    dev = [(r, to_grid(b, S).reshape(-1, G*G)) for r, b in v1 if r['cohort'] == 'dev']
    scale = float(np.abs(Xtr).max()); Xn = jnp.asarray(Xtr/scale); norms = jnp.linalg.norm(Xn, axis=1)
    result = dict(meta=meta() if os.environ.get('BTE_SMOKE') else preflight(), status='running', version=B.VERSION, nu=a.nu, grid=G, training_snapshots=int(len(Xtr)),
                  training_cases=dict(v1_train=sum(r['cohort'] == 'train' for r, _ in v1), appended=len(ext)),
                  source_sha256=[h1, h2], test_cohort_read=False, error='relative L2 on the uniform grid, held-out development snapshots',
                  interpretation='best-fit floors; not solves; own implementations with modest tuning', models=[])
    save(out/'result.json', result)
    def record(name, latent, params, fn, extra):
        rows = []
        for r, F in dev:
            errs = [float(fn(jnp.asarray(f/scale))) for f in F]
            rows.append(dict(case=r['case'], errors=errs, worst_evolved=max(errs[1:])))
        m = dict(model=name, latent=latent, parameters=int(params), cases=rows, worst_dev=max(q['worst_evolved'] for q in rows if 'smooth' not in q['case']), **extra)
        result['models'].append(m); save(out/'result.json', result); print('baseline', name, latent, [round(q['worst_evolved'], 4) for q in rows], flush=True)
    # POD
    t = time.perf_counter(); _, sv, Vt = np.linalg.svd(Xtr/scale, full_matrices=False); tpod = time.perf_counter()-t; Vj = jnp.asarray(Vt)
    for rnk in (16, 32, 64, 128, 256, 512, 1024):
        if rnk > len(sv): continue
        B_ = Vj[:rnk]; record('pod', rnk, rnk*G*G, lambda f: jnp.linalg.norm(f-B_.T@(B_@f))/jnp.linalg.norm(f), dict(train_seconds=tpod, energy=float((sv[:rnk]**2).sum()/(sv**2).sum())))
    key = jax.random.PRNGKey(20261130)
    # shallow autoencoder
    for lat in [int(v) for v in a.latents.split(',')]:
        key, k1, k2, k3 = jax.random.split(key, 4)
        params = dict(enc=mlp_init(k1, [G*G, 1024, lat]), dec=mlp_init(k2, [lat, 2048, G*G]))
        dec = lambda p, z: mlp(p['dec'], z); enc = lambda p, f: mlp(p['enc'], f)
        def loss(p, idx):
            f = Xn[idx]; rec = jax.vmap(lambda q: dec(p, enc(p, q)))(f)
            return jnp.mean(jnp.sum((rec-f)**2, 1)/norms[idx]**2)
        params, hist, secs = train(loss, params, a.ae_steps, 1e-3, k3, lambda k: jax.random.choice(k, len(Xn), (64,), replace=False), f'ae{lat}')
        def floor(f, params=params):
            z, best = fit_latent(lambda z: dec(params, z), enc(params, f), f); return np.sqrt(best)/float(jnp.linalg.norm(f))
        npar = sum(int(np.prod(q.shape)) for q in jax.tree_util.tree_leaves(params))
        enc_only = [float(jnp.linalg.norm(dec(params, enc(params, jnp.asarray(f/scale)))-f/scale)/np.linalg.norm(f/scale)) for r, F in dev for f in F[1:] if 'smooth' not in r['case']]
        record('ae', lat, npar, floor, dict(train_seconds=secs, final_train_loss=hist[-1][1], worst_dev_encoder_only=max(enc_only)))
    # coordinate network
    freq = jnp.asarray([1., 2., 4., 8., 16., 32.]); xy = jnp.stack(jnp.meshgrid(jnp.asarray(x), jnp.asarray(x), indexing='ij'), -1).reshape(-1, 2)
    def feats(p):
        ph = 2*jnp.pi*p[..., None]*freq
        return jnp.concatenate([2*p-1, jnp.sin(ph).reshape(p.shape[:-1]+(-1,)), jnp.cos(ph).reshape(p.shape[:-1]+(-1,))], -1)
    FE = feats(xy); bnd = 16*xy[:, 0]*(1-xy[:, 0])*xy[:, 1]*(1-xy[:, 1]); sub = jnp.asarray(np.arange(0, G, G//32)); coarse = (sub[:, None]*G+sub[None]).reshape(-1)
    for lat in [int(v) for v in a.coord_latents.split(',')]:
        key, k1, k2, k3 = jax.random.split(key, 4)
        params = dict(enc=mlp_init(k1, [len(coarse), 512, 512, lat]), dec=mlp_init(k2, [FE.shape[1]+lat, 256, 256, 256, 256, 256, 1]))
        def dec(p, z, pts):
            h = jnp.concatenate([FE[pts], jnp.broadcast_to(z, (len(pts), len(z)))], -1)
            return bnd[pts]*mlp(p['dec'], h, jnp.tanh)[:, 0]
        enc = lambda p, f: mlp(p['enc'], f[coarse])
        def loss(p, batch):
            idx, pts = batch; f = Xn[idx]
            rec = jax.vmap(lambda q, pp: dec(p, enc(p, q), pp))(f, pts)
            tgt = jnp.take_along_axis(f, pts, 1)
            return jnp.mean(jnp.sum((rec-tgt)**2, 1)/jnp.sum(tgt**2, 1))
        def sample(k):
            ka, kb = jax.random.split(k); return jax.random.choice(ka, len(Xn), (16,), replace=False), jax.random.randint(kb, (16, 4096), 0, G*G)
        params, hist, secs = train(loss, params, a.coord_steps, 5e-4, k3, sample, f'coord{lat}', every=2500)
        fit_pts = jnp.asarray(np.random.default_rng(0).choice(G*G, min(16384, G*G), replace=False)); all_pts = jnp.arange(G*G)
        full = jax.jit(lambda z, params=params: dec(params, z, all_pts))
        def floor(f, params=params):
            z, _ = fit_latent(lambda z: dec(params, z, fit_pts), enc(params, f), f[fit_pts])
            return float(jnp.linalg.norm(full(z)-f)/jnp.linalg.norm(f))
        npar = sum(int(np.prod(q.shape)) for q in jax.tree_util.tree_leaves(params))
        record('coord', lat, npar, floor, dict(train_seconds=secs, final_train_loss=hist[-1][1]))
    result['status'] = 'complete'; save(out/'result.json', result)


if __name__ == '__main__':
    main()
