"""Put a grid field onto decoder leaves: find theta = (z, a, s) per leaf so that a + s g(z, xi) matches the leaf.

Used twice:
  * initial condition of a solve (the only time a field is fitted during a solve), and
  * the representation check in validate.py ("how close can the decoder get to the true solution at all?").

Per leaf:
  1. normalize the leaf pixels:  Y = (P - mean) / std
  2. encoder guess:              z0 = encoder(Y),  (a, s) = (0, 1) in normalized units
  3. Levenberg-Marquardt on the leaf pixels (every 2nd pixel for 128-pixel leaves), `iters` steps.
     Network evaluations inside the fit run in single precision (fast); the small normal equations in double.
  4. back to physical units: a <- mean + std * a,  s <- std * s

Viscosity other than 1e-3: the field must be on a grid 2^shift finer (shift = log2(1e-3 / nu)), so a leaf of level l has as
many pixels as a level l - shift leaf at 1e-3, and the encoder of level l - shift is used. c = cfeat(l, nu) is then inside the
trained range exactly when l - shift is in 3..6 (zero-shot transfer, nothing retrained).
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import model as M
from .tree import cut, leaf_pixels

jax.config.update('jax_enable_x64', True)

CHUNK = {128: 32, 64: 128, 32: 256, 16: 512}     # leaves per compiled batch, by pixels per leaf side


class LeafFitter:
    def __init__(self, params, level, nu=1e-3, iters=20, fit_dtype=jnp.float32):
        self.K = K = M.latent_size(params)
        self.level = level
        self.shift = int(round(np.log2(1e-3 / nu)))
        self.grid = 1024 << self.shift                      # expected size of the input field
        m = self.grid >> level                              # pixels per leaf side
        st = max(1, m // 64)                                # fit on every st-th pixel (64^2 fit points at most)
        c = float(M.cfeat(level, nu))
        enc = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), params['enc'][str(level - self.shift)])
        dec_fit = jax.tree_util.tree_map(lambda x: jnp.asarray(x, fit_dtype), params['dec'])
        xf = jnp.asarray(leaf_pixels(m).reshape(m, m, 2)[st // 2::st, st // 2::st].reshape(-1, 2), fit_dtype)
        self.chunk = CHUNK[m]

        def residual(th, y):
            return th[K] + th[K + 1] * M.decode(dec_fit, th[:K], c, xf) - y

        def levenberg_marquardt(th, y):
            cost = lambda t: (residual(t, y).astype(jnp.float64) ** 2).sum()

            def step(carry, _):
                t, lam, f = carry
                r = residual(t, y).astype(jnp.float64)
                J = jax.jacfwd(residual)(t, y).astype(jnp.float64)
                A = J.T @ J
                d = jnp.linalg.solve(A + lam * jnp.diag(jnp.diag(A) + 1e-9), -(J.T @ r))
                tn = t + d.astype(fit_dtype)
                fn = cost(tn)
                ok = jnp.isfinite(fn) & (fn < f)                          # accept -> trust more; reject -> damp more
                return (jnp.where(ok, tn, t), jnp.where(ok, lam * .3, lam * 5.), jnp.where(ok, fn, f)), None

            (t, _, _), _ = jax.lax.scan(step, (th, 1e-2, cost(th)), None, length=iters)
            return t

        @jax.jit
        def fit_batch(P, do_fit):
            Y, a, s = M.normalize(P)
            z0 = M.encode(enc, Y)
            th0 = jnp.concatenate([z0, jnp.zeros((len(P), 1)), jnp.ones((len(P), 1))], 1)
            Yf = Y[:, st // 2::st, st // 2::st].reshape(len(P), -1)
            th_fit = jax.vmap(levenberg_marquardt)(th0.astype(fit_dtype), Yf.astype(fit_dtype)).astype(jnp.float64)
            th = jnp.where(do_fit, th_fit, th0)
            return jnp.concatenate([th[:, :K], (a + s * th[:, K])[:, None], (s * th[:, K + 1])[:, None]], 1)

        self._fit_batch = fit_batch

    def __call__(self, u, do_fit=True):
        """Grid field (grid, grid) -> theta (n*n, K+2) in physical units. do_fit=False returns the encoder guess only."""
        assert u.shape == (self.grid, self.grid), f'expected a {self.grid}^2 field for this viscosity'
        P = cut(u, self.level)
        return np.concatenate([np.asarray(self._fit_batch(jnp.asarray(P[i:i + self.chunk]), do_fit))
                               for i in range(0, len(P), self.chunk)])
