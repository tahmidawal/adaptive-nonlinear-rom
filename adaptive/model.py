"""Shared trained patch decoder g(z, xi; c) and per-level encoders (pure JAX).

Leaf field:  u(xi) ~ a + s * g(z, xi; c),   xi in [0,1]^2 position in the leaf, z in R^k, (a, s) per leaf (2 extra numbers),
c = scaled log2(nu / h): how wide a viscous front is relative to the leaf (one network serves every level).

Decoder (nonlinear in space, nothing hand-shaped): a hypernetwork maps (z, c) to the first-layer weights of a coordinate MLP
(H1 ridge features tanh(W(z) xi + b(z)), so direction, position and sharpness of every feature are functions of the latent) and
to FiLM scales/shifts of two shared hidden layers.
Encoders (only an initial guess for the latent; one small strided CNN per level at native resolution).
"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)

H1, H, HT = 48, 128, 256
C0 = float(np.log2(1e3)-4.5)                       # c = 0 at level 4.5 for nu = 1e-3


def cfeat(level, nu=1e-3):
    return (np.log2(nu*2.0**level)+C0)/1.5


def dense(key, i, o, scale=1.0):
    return dict(W=jax.random.normal(key, (i, o))*scale/np.sqrt(i), b=jnp.zeros(o))


def init_decoder(key, k):
    ks = jax.random.split(key, 12)
    return dict(t1=dense(ks[0], k+1, HT, 1.4), t2=dense(ks[1], HT, HT, 1.4), hW=dense(ks[2], HT, 2*H1, .3), hb=dense(ks[3], HT, H1, .3),
                W0=jax.random.normal(ks[4], (H1, 2))*2.0, b0=jax.random.normal(ks[5], (H1,))*1.0,
                f2=dense(ks[6], HT, 2*H, .1), f3=dense(ks[7], HT, 2*H, .1),
                l2=dense(ks[8], H1, H, 1.4), l3=dense(ks[9], H, H, 1.4), out=dense(ks[10], H+H1, 1, 1.0))


def lin(p, x): return x@p['W']+p['b']


def hyper(p, z, c):
    """Per-leaf quantities (computed once per leaf, not per point)."""
    t = jax.nn.gelu(lin(p['t1'], jnp.concatenate([z, jnp.full((1,), c, z.dtype)]))); t = jax.nn.gelu(lin(p['t2'], t))
    W = p['W0']+3.0*lin(p['hW'], t).reshape(H1, 2); b = p['b0']+3.0*lin(p['hb'], t)
    f2 = lin(p['f2'], t); f3 = lin(p['f3'], t)
    return W, b, 1+f2[:H], f2[H:], 1+f3[:H], f3[H:]


def decode(p, z, c, xi):
    """z (k,), c scalar, xi (P, 2) in [0,1]^2 -> (P,)."""
    W, b, g2, b2, g3, b3 = hyper(p, z, c)
    h1 = jnp.tanh((2*xi-1)@W.T+b)
    h2 = jax.nn.gelu(g2*lin(p['l2'], h1)+b2); h3 = jax.nn.gelu(g3*lin(p['l3'], h2)+b3)
    return lin(p['out'], jnp.concatenate([h3, h1], -1))[:, 0]


def conv(p, x): return jax.lax.conv_general_dilated(x, p['W'], (2, 2), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC'))+p['b']


def init_encoder(key, k, level):
    n = {6: 2, 5: 3, 4: 4, 3: 5}[level]; ch = [3]+[32, 64, 128, 128, 128][:n]; ks = jax.random.split(key, n+2)
    cs = [dict(W=jax.random.normal(ks[i], (3, 3, ch[i], ch[i+1]))*np.sqrt(2/(9*ch[i])), b=jnp.zeros(ch[i+1])) for i in range(n)]
    return dict(conv=cs, d1=dense(ks[n], 16*ch[-1], 256, 1.4), d2=dense(ks[n+1], 256, k, 1.0))


def encode(p, Y):
    """Normalized leaves (B, m, m) -> latents (B, k)."""
    m = Y.shape[-1]; x = ((jnp.arange(m)+.5)/m*2-1).astype(Y.dtype); X = jnp.broadcast_to(x[:, None], (m, m))
    h = jnp.stack([Y, jnp.broadcast_to(X, Y.shape), jnp.broadcast_to(X.T, Y.shape)], -1)
    for cp in p['conv']: h = jax.nn.gelu(conv(cp, h))
    return lin(p['d2'], jax.nn.gelu(lin(p['d1'], h.reshape(h.shape[0], -1))))


def normalize(P):
    a = P.mean((1, 2)); s = P.std((1, 2))+1e-12
    return (P-a[:, None, None])/s[:, None, None], a, s


def init(key, k):
    ks = jax.random.split(key, 5)
    return dict(dec=init_decoder(ks[0], k), enc={str(l): init_encoder(ks[i+1], k, l) for i, l in enumerate([3, 4, 5, 6])})
