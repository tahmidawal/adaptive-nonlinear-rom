"""Reference solver for the Burgers benchmark: sine pseudo-spectral in space, ETDRK4 in time.

State: sine-series coefficients b_k, u(x) = sum_k b_k prod_a sin(k_a pi x_a), 1 <= k_a <= N-1, on the
unit box with u = 0 on the walls. The linear (viscous) part is integrated exactly. The nonlinear part
-u * (sum of first derivatives) is formed on a 3/2-padded grid and projected back onto the sines.
"""
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp

def _ext_fft(o):
    return jnp.fft.rfft(o, axis=-1)


def sine_synth_last(b, M):
    """b (..., M-1) coefficients -> S_j = sum_k b_k sin(pi k j / M), j = 1..M-1."""
    z = jnp.zeros(b.shape[:-1] + (1,), b.dtype)
    o = jnp.concatenate((z, b, z, -b[..., ::-1]), -1)          # odd extension, length 2M
    return -_ext_fft(o).imag[..., 1:M] / 2.0


def cos_synth_last(g, M):
    """g (..., M-1) coefficients (k = 1..M-1) -> C_j = sum_k g_k cos(pi k j / M), j = 1..M-1."""
    z = jnp.zeros(g.shape[:-1] + (1,), g.dtype)
    e = jnp.concatenate((z, g, z, g[..., ::-1]), -1)           # even extension, length 2M
    return _ext_fft(e).real[..., 1:M] / 2.0


def along(fn, x, axis, M):
    return jnp.moveaxis(fn(jnp.moveaxis(x, axis, -1), M), -1, axis)


def analysis(f, M):
    """Trapezoid sine projection on every axis: b_k = (2/M)^d sum_j f_j prod_a sin(pi k_a j_a / M)."""
    for ax in range(f.ndim):
        f = along(sine_synth_last, f, ax, M) * (2.0 / M)
    return f


def kvec(n, d, axis):
    """k_a * pi broadcast along `axis` for coefficient arrays of side n (= M - 1 or N - 1)."""
    k = jnp.arange(1, n + 1, dtype=jnp.float64) * jnp.pi
    shp = [1] * d
    shp[axis] = n
    return k.reshape(shp)


def nonlinear(b, N, d):
    """-P[u sum_a d_a u] (coefficients, (N-1)^d) and max |u| on the padded grid."""
    M = 3 * N // 2
    pad = [(0, M - N)] * d
    bp = jnp.pad(b, pad)
    n = M - 1
    S = lambda x, ax: along(sine_synth_last, x, ax, M)
    Cc = lambda x, ax: along(cos_synth_last, x, ax, M)
    if d == 2:
        Ty = S(bp, 1)
        u = S(Ty, 0)
        g = Cc(kvec(n, 2, 0) * Ty, 0) + S(Cc(kvec(n, 2, 1) * bp, 1), 0)
    else:
        Tz = S(bp, 2)
        Tyz = S(Tz, 1)
        u = S(Tyz, 0)
        g = (Cc(kvec(n, 3, 0) * Tyz, 0) + S(Cc(kvec(n, 3, 1) * Tz, 1), 0)
             + S(S(Cc(kvec(n, 3, 2) * bp, 2), 1), 0))
    f = analysis(u * g, M)
    sl = tuple(slice(0, N - 1) for _ in range(d))
    return -f[sl], jnp.max(jnp.abs(u))


def lin_eig(N, d, nu):
    k = np.arange(1, N, dtype=np.float64)
    ks = [k.reshape([-1 if a == b else 1 for b in range(d)]) for a in range(d)]
    return -nu * np.pi ** 2 * sum(x ** 2 for x in ks)


# ------------------------------------------------------------------------------------------------ ETDRK4 -------

def etdrk4_coefs(Lk, h, Mc=32):
    """Kassam-Trefethen contour means (accumulated point by point; no (n, Mc) array)."""
    Lk = jnp.asarray(Lk)
    acc = [jnp.zeros_like(Lk) for _ in range(4)]
    for j in range(1, Mc + 1):
        r = np.exp(1j * np.pi * (j - 0.5) / Mc)
        LR = h * Lk + r
        eLR = jnp.exp(LR)
        acc[0] = acc[0] + ((jnp.exp(LR / 2) - 1) / LR).real
        acc[1] = acc[1] + ((-4 - LR + eLR * (4 - 3 * LR + LR ** 2)) / LR ** 3).real
        acc[2] = acc[2] + ((2 + LR + eLR * (-2 + LR)) / LR ** 3).real
        acc[3] = acc[3] + ((-4 - 3 * LR - LR ** 2 + eLR * (4 - LR)) / LR ** 3).real
    Q, f1, f2, f3 = (h * a / Mc for a in acc)
    return dict(E=jnp.exp(h * Lk), E2=jnp.exp(h * Lk / 2), Q=Q, f1=f1, f2=f2, f3=f3)
def composite_gl(panels, pts=32):
    """Composite Gauss-Legendre on [0, 1]: `panels` equal panels x `pts` points."""
    x, w = np.polynomial.legendre.leggauss(pts)
    edges = np.arange(panels) / panels
    X = (edges[:, None] + (x[None, :] + 1) / (2 * panels)).ravel()
    W = np.tile(w / (2 * panels), panels)
    return X, W


def sine_integrals(fvals, X, W, N):
    """I_k = 2 int_0^1 f(x) sin(k pi x) dx, k = 1..N-1, for fvals = f(X) (..., Q)."""
    k = np.arange(1, N)
    S = np.sin(np.pi * np.outer(X, k))                         # (Q, N-1)
    return 2.0 * (np.asarray(fvals) * W) @ S




def trajectory(N, d, nu, dt, blocks, steps_per_block):
    """Jitted map b0 -> coefficients at t = 0 and after each of `blocks` blocks of `steps_per_block` steps."""
    co = etdrk4_coefs(lin_eig(N, d, nu), dt, 32)

    @jax.jit
    def run(b0, co):
        def step(v):
            nv, _ = nonlinear(v, N, d); a = co['E2']*v+co['Q']*nv
            na, _ = nonlinear(a, N, d); b = co['E2']*v+co['Q']*na
            nb, _ = nonlinear(b, N, d); c = co['E2']*a+co['Q']*(2*nb-nv)
            nc, _ = nonlinear(c, N, d)
            return co['E']*v+co['f1']*nv+2*co['f2']*(na+nb)+co['f3']*nc
        def block(v, _):
            v = jax.lax.fori_loop(0, steps_per_block, lambda i, x: step(x), v)
            return v, v
        _, v = jax.lax.scan(block, b0, None, length=blocks)
        return jnp.concatenate([b0[None], v])
    return lambda b: run(b, co)
