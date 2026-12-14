"""Train the shared decoder + per-level encoders as an autoencoder on training leaves (levels 3..6 in every step).

    leaf P  --normalize-->  Y  --encoder(level)-->  z  --decoder(z, xi; c(level))-->  Y_hat at 256 random pixels

Loss per level: weighted mean squared error of the normalized leaf, weight = clip(rel, 0.05, 1) (rel from data.py),
averaged over the four levels. Augmentation = the two symmetries of the equation: x <-> y swap, u(x, y) -> -u(1-x, 1-y).
Adam, warmup + cosine schedule (peak 1e-3), gradient clipping 1.0. Single precision (about 10x faster than double);
the saved weights are used in double precision everywhere else.

    python -m lpt.train DATA_DIR K STEPS [--batch 192] [--out weights/model_kK.pkl]

The released weights (weights/model_k8.pkl): K = 8, see weights/train_k8.json for steps and the training log.
"""
import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax

from . import data as D
from . import model as M
from .model import TRAINED_LEVELS

jax.config.update('jax_enable_x64', True)

POINTS_PER_LEAF = 256


def level_loss(params, P, w, c, key, augment):
    """P (B, m, m) raw leaves of one level, w (B,) weights. Returns (weighted loss, plain mean loss)."""
    m = P.shape[-1]
    k1, k2, k3 = jax.random.split(key, 3)
    if augment:
        P = jnp.where(jax.random.bernoulli(k2), jnp.swapaxes(P, 1, 2), P)          # x <-> y
        P = jnp.where(jax.random.bernoulli(k3), -P[:, ::-1, ::-1], P)               # u(x, y) -> -u(1-x, 1-y)
    Y, _, _ = M.normalize(P)
    z = M.encode(params['enc'][str(m_to_level(m))], Y)
    idx = jax.random.randint(k1, (P.shape[0], POINTS_PER_LEAF), 0, m * m)            # random pixels per leaf
    xi = jnp.stack([(idx // m + .5) / m, (idx % m + .5) / m], -1).astype(P.dtype)
    y = jnp.take_along_axis(Y.reshape(P.shape[0], -1), idx, 1)
    g = jax.vmap(lambda zz, xx: M.decode(params['dec'], zz, c, xx))(z, xi)
    e = ((g - y) ** 2).mean(1)
    return (w * e).sum() / w.sum(), e.mean()


def m_to_level(m):
    return {128: 3, 64: 4, 32: 5, 16: 6}[m]


def loss(params, batches, key, augment=True):
    ks = jax.random.split(key, len(TRAINED_LEVELS))
    tot, per = 0., []
    for kk, l in zip(ks, TRAINED_LEVELS):
        a, b = level_loss(params, batches[l][0], batches[l][1], float(M.cfeat(l)), kk, augment)
        tot += a
        per.append(b)
    return tot / len(TRAINED_LEVELS), jnp.stack(per)


def train(train_set, val_set, K, steps, batch=192, out=None, seed=None, log_every=2000, dtype=jnp.float32):
    seed = K if seed is None else seed
    rng = np.random.default_rng(seed)
    sched = optax.warmup_cosine_decay_schedule(1e-5, 1e-3, min(500, steps // 2 + 1), steps, 1e-5)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(sched))
    params = jax.tree_util.tree_map(lambda x: x.astype(dtype), M.init(jax.random.PRNGKey(seed), K))
    state = opt.init(params)

    @jax.jit
    def step(params, state, batches, key):
        (lv, per), g = jax.value_and_grad(loss, has_aux=True)(params, batches, key)
        up, state = opt.update(g, state)
        return optax.apply_updates(params, up), state, lv, per

    val_loss = jax.jit(lambda p, b, k: loss(p, b, k, False))

    def sample(d, n):
        out_ = {}
        for l in TRAINED_LEVELS:
            P, r = d[l]
            i = rng.integers(0, len(P), n)
            out_[l] = (jnp.asarray(P[i], dtype), jnp.asarray(np.clip(r[i], .05, 1), dtype))
        return out_

    vb = {l: (jnp.asarray(val_set[l][0][:512], dtype), jnp.asarray(np.clip(val_set[l][1][:512], .05, 1), dtype))
          for l in TRAINED_LEVELS}
    key = jax.random.PRNGKey(1000 + seed)
    t0, log, run = time.time(), [], None
    for it in range(steps + 1):
        key, sk = jax.random.split(key)
        params, state, lv, per = step(params, state, sample(train_set, batch), sk)
        run = np.asarray(per) if run is None else .98 * run + .02 * np.asarray(per)
        if it % log_every == 0 or it == steps:
            _, vp = val_loss(params, vb, jax.random.PRNGKey(0))
            vp = np.asarray(vp)
            log.append(dict(step=it, minutes=(time.time() - t0) / 60, train_nmse=run.tolist(), val_nmse=vp.tolist()))
            print(f'{it:6d} {(time.time() - t0) / 60:5.1f}min  train rms/level {np.sqrt(run).round(4)}  '
                  f'val rms/level {np.sqrt(vp).round(4)}', flush=True)
            if out:
                M.save(params, out)
                json.dump(dict(k=K, steps=steps, batch_per_level=batch, log=log), open(out.replace('.pkl', '.json'), 'w'), indent=1)
    return params, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('K', type=int)
    ap.add_argument('steps', type=int)
    ap.add_argument('--batch', type=int, default=192)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    tr, va = D.load(a.data_dir, len(D.train_files()))
    train(tr, va, a.K, a.steps, a.batch, a.out or f'weights/model_k{a.K}.pkl')


if __name__ == '__main__':
    main()
