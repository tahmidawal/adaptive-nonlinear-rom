"""Solve 2D Burgers on a fixed uniform tree where EVERY leaf is a decoder leaf  u = a + s g(z, xi; c).

Unknowns: theta (n*n, K+2). Time derivative: per-leaf Galerkin projection onto the decoder's tangent space.
There is no global system: each leaf solves its own (K+2) x (K+2) system. Leaves talk only through face fluxes.

For one leaf, with J = du/dtheta at the quadrature points:

    (J^T W J) theta_dot =  J^T W [ -u (u_x + u_y) + nu Lap u ]                         volume, strong form
                         + (1/h) sum_faces J_f^T W_f [ -(Fhat.n - F(u-).n)                Lax-Friedrichs correction
                                                       + nu ( {du/dn} - du-/dn          diffusion flux (interior penalty)
                                                              - (pen/h) (u- - u+) ) ]

    u- = this leaf's trace, u+ = the neighbour's. Walls: mirror state u+ = -u- (so u = 0 weakly), du+/dn = du-/dn.
    All derivatives of the network come from autodiff: d/dxi for u_x, u_y; nested forward mode for Lap u; d/dz for J.

Details that matter:
  * The constant is in the tangent space (column for a), so the leaf integral is conserved up to quadrature.
  * The z columns of J are divided by s: we solve for s * z_dot, then divide. Keeps flat leaves (s ~ 0) well conditioned.
  * `damp` adds a small relative Tikhonov term to J^T W J.
  * Time stepping: classical explicit RK4, one global dt. The stable dt scales with the leaf width.

Quadrature: nq x nq Gauss-Legendre nodes inside the leaf, nf Gauss nodes on each of the 4 faces.
Face order everywhere: 0 = x-low, 1 = x-high, 2 = y-low, 3 = y-high.
"""
import jax
import jax.numpy as jnp
import numpy as np

from . import model as M
from .tree import leaf_pixels, paste

jax.config.update('jax_enable_x64', True)

OUTWARD = (-1., 1., -1., 1.)      # sign of the outward normal along its axis, per face


def gauss01(n):
    """Gauss-Legendre nodes and weights on [0, 1]."""
    g, w = np.polynomial.legendre.leggauss(n)
    return (g + 1) / 2, w / 2


class DecoderTreeSolver:
    def __init__(self, dec, level, nq=16, nu=1e-3, pen=10., damp=1e-10, sfloor=1e-6, dtype=jnp.float64, nf=None):
        K = self.K = dec['t1']['W'].shape[0] - 1
        self.level, self.nq, self.nf, self.nu, self.dtype = level, nq, nf or nq, nu, dtype
        n = self.n = 1 << level
        h = self.h = 2. ** -level
        nf = self.nf
        dec = self.dec = jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype), dec)
        c = self.c = float(M.cfeat(level, nu))

        # ---- quadrature: volume nodes (nq^2) and face nodes (4 faces x nf)
        x, w = gauss01(nq)
        X, Y = np.meshgrid(x, x, indexing='ij')
        vol_pts = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1), dtype)
        vol_w = jnp.asarray(np.outer(w, w).ravel(), dtype)
        t, fw = gauss01(nf)
        fw = jnp.asarray(fw, dtype)
        o, zz = np.ones_like(t), np.zeros_like(t)
        face_pts = jnp.asarray(np.stack([np.stack([zz, t], -1), np.stack([o, t], -1),
                                         np.stack([t, zz], -1), np.stack([t, o], -1)]).reshape(-1, 2), dtype)
        sg = jnp.asarray(OUTWARD, dtype)[None, None, :, None]

        hyp = lambda z: M.hyper(dec, z, c)

        # ---- 1. everything one leaf needs, from the network --------------------------------------------------------
        def leaf_data(th):
            """theta (K+2,) -> u, grad u, Lap u, tangent J at volume nodes; u, grad u, J at face nodes."""
            z, a, s = th[:K], th[K], th[K + 1]
            Hz = hyp(z)
            dHz = jax.jacfwd(hyp)(z)                                 # d(hypernetwork outputs)/dz, once per leaf
            s_safe = jnp.where(jnp.abs(s) < sfloor, sfloor, s)

            def value_grad_tangent(xi):
                g, (gH, gx) = jax.value_and_grad(lambda HH, y: M.decode_point(dec, HH, y), argnums=(0, 1))(Hz, xi)
                dg_dz = sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dHz))    # chain rule through hyper
                return g, gx, dg_dz

            def laplacian(xi):
                d2 = lambda v: jax.jvp(lambda y: jax.jvp(lambda q: M.decode_point(dec, Hz, q), (y,), (v,))[1], (xi,), (v,))[1]
                return d2(jnp.asarray([1., 0.], dtype)) + d2(jnp.asarray([0., 1.], dtype))

            g, gx, Jz = jax.vmap(value_grad_tangent)(vol_pts)
            lap = jax.vmap(laplacian)(vol_pts)
            gf, gxf, Jzf = jax.vmap(value_grad_tangent)(face_pts)

            def tangent(Jz_, g_):          # columns: d/dz (divided by s, see module doc), d/da = 1, d/ds = g
                return jnp.concatenate([Jz_ * (s / s_safe), jnp.ones_like(g_)[:, None], g_[:, None]], 1)

            return dict(u=a + s * g, du=s * gx / h, lap=s * lap / h ** 2, J=tangent(Jz, g),
                        uf=(a + s * gf).reshape(4, -1), duf=(s * gxf / h).reshape(4, -1, 2),
                        Jf=tangent(Jzf, gf).reshape(4, nf, K + 2), s_safe=s_safe)

        # ---- 2. neighbour traces ---------------------------------------------------------------------------------
        def outside(A, wall):
            """A, wall: (n, n, 4, nf) traces per leaf and face. Returns the neighbour's trace on each face;
            on the domain boundary the value from `wall` is used instead."""
            return jnp.stack([jnp.roll(A[:, :, 1], 1, 0).at[0].set(wall[0, :, 0]),      # x-low  <- left leaf's x-high
                              jnp.roll(A[:, :, 0], -1, 0).at[-1].set(wall[-1, :, 1]),   # x-high <- right leaf's x-low
                              jnp.roll(A[:, :, 3], 1, 1).at[:, 0].set(wall[:, 0, 2]),   # y-low  <- lower leaf's y-high
                              jnp.roll(A[:, :, 2], -1, 1).at[:, -1].set(wall[:, -1, 3])], 2)

        # ---- 3. assemble the per-leaf system  A theta_dot = b ------------------------------------------------------
        def system(th):
            L = jax.vmap(leaf_data)(th)
            r = -L['u'] * (L['du'][..., 0] + L['du'][..., 1]) + nu * L['lap']           # strong-form residual
            A = jnp.einsum('lqi,q,lqj->lij', L['J'], vol_w, L['J'])
            b = jnp.einsum('lqi,q,lq->li', L['J'], vol_w, r)

            um = L['uf'].reshape(n, n, 4, -1)                                          # own trace u-
            dn = jnp.stack([L['duf'][:, 0, :, 0], L['duf'][:, 1, :, 0],                 # derivative along the face's axis
                            L['duf'][:, 2, :, 1], L['duf'][:, 3, :, 1]], 1).reshape(n, n, 4, -1)
            up = outside(um, -um)                                                      # u+   (walls: mirror)
            dp = outside(dn, dn)                                                       # du+  (walls: copy)
            alpha = jnp.maximum(jnp.abs(um), jnp.abs(up))                              # Lax-Friedrichs speed
            flux = (-(.5 * sg * (.5 * up * up - .5 * um * um) - .5 * alpha * (up - um))
                    + nu * (.5 * sg * (dp - dn) - pen / h * (um - up)))
            b = b + jnp.einsum('lfqi,q,lfq->li', L['Jf'], fw, flux.reshape(n * n, 4, -1)) / h
            return A, b, L['s_safe'], jnp.max(jnp.abs(um))

        # ---- 4. theta_dot: one small solve per leaf ---------------------------------------------------------------
        def rate(th):
            A, b, s_safe, _ = system(th)
            d = jnp.diagonal(A, axis1=1, axis2=2)
            reg = damp * (d + d.mean(1, keepdims=True))
            w_ = jnp.linalg.solve((A + jax.vmap(jnp.diag)(reg)).astype(jnp.float64),
                                  b.astype(jnp.float64)[..., None])[..., 0].astype(dtype)
            return jnp.concatenate([w_[:, :K] / s_safe[:, None], w_[:, K:]], 1)       # undo the 1/s column scaling

        # ---- 5. RK4 ----------------------------------------------------------------------------------------------
        @jax.jit
        def advance(th, dt, nsteps):
            def step(i, th):
                k1 = rate(th)
                k2 = rate(th + .5 * dt * k1)
                k3 = rate(th + .5 * dt * k2)
                k4 = rate(th + dt * k3)
                return th + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return jax.lax.fori_loop(0, nsteps, step, th)

        @jax.jit
        def condition_numbers(th):
            """Per-leaf condition number of the (diagonally scaled) tangent Gram matrix; and max |u| on faces."""
            A, _, _, umax = system(th)
            d = jnp.sqrt(jnp.diagonal(A, axis1=1, axis2=2)) + 1e-300
            ev = jnp.linalg.eigvalsh((A / (d[:, :, None] * d[:, None, :])).astype(jnp.float64))
            return jnp.sqrt(jnp.maximum(ev[:, -1], 0) / jnp.maximum(ev[:, 0], 1e-300)), umax

        self.leaf_data = jax.jit(jax.vmap(leaf_data))
        self.system = jax.jit(system)
        self.rate = jax.jit(rate)
        self.advance = advance
        self.condition_numbers = condition_numbers
        self.points_per_leaf = nq * nq + 4 * nf
        self._render = None

    @property
    def unknowns(self):
        return self.n * self.n * (self.K + 2)

    def render(self, th, N=1024):
        """theta -> field on the N x N cell-centre grid (double precision)."""
        m = N >> self.level
        K = self.K
        dec64 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float64), self.dec)
        if self._render is None or self._render[0] != N:
            xi = jnp.asarray(leaf_pixels(m))
            self._render = (N, jax.jit(jax.vmap(lambda t: M.leaf_field(dec64, t, self.c, xi))))
        th = jnp.asarray(th, jnp.float64)
        G = np.concatenate([np.asarray(self._render[1](th[i:i + 64])) for i in range(0, len(th), 64)])
        return paste(G.reshape(-1, m, m), self.level)
