"""The learned leaf: one decoder network shared by every leaf at every level.

A leaf of the tree holds k + 2 numbers  theta = (z, a, s)  and represents

    u(xi) = a + s * g(z, xi; c)

    xi in [0, 1]^2   position inside the leaf
    z  in R^k        latent (k = 8 for the released weights)
    a, s             offset and scale of the leaf
    c                leaf-size feature = scaled log2(nu / h)  (how wide a viscous front is relative to the leaf)

g is a coordinate network whose weights are produced per leaf by a hypernetwork:

    hyper(z, c) -> first-layer weights W, b of H1 = 48 ridge features  tanh(W (2 xi - 1) + b)
                   + FiLM scales/shifts of two shared hidden layers (width 128)

So the direction, position and sharpness of every ridge feature is a function of the latent. Nothing front-shaped is built in.

The encoders (one small strided CNN per level, 3..6) only give a starting latent for a leaf; the solver and every reported
number then refine it (see fit.py).

Parameter layout matches the saved weights in weights/model_k8.pkl:
    params = {'dec': {...}, 'enc': {'3': {...}, '4': ..., '5': ..., '6': ...}}
"""
import pickle

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update('jax_enable_x64', True)

H1, H, HT = 48, 128, 256                 # ridge features, hidden width, hypernetwork width
C0 = float(np.log2(1e3) - 4.5)           # puts c = 0 at level 4.5 for nu = 1e-3
TRAINED_LEVELS = (3, 4, 5, 6)            # levels seen in training at nu = 1e-3  ->  c in [-1, 1]


# ----------------------------------------------------------------------------------------------- leaf-size feature
def cfeat(level, nu=1e-3):
    """Leaf-size input of the decoder. Levels 3..6 at nu = 1e-3 give c = -1 .. 1 (the trained range).
    Halving nu is the same as one level finer: cfeat(l + 2, nu / 4) == cfeat(l, nu)."""
    return (np.log2(nu * 2.0 ** level) + C0) / 1.5


# ----------------------------------------------------------------------------------------------- small layers
def dense(key, i, o, scale=1.0):
    return dict(W=jax.random.normal(key, (i, o)) * scale / np.sqrt(i), b=jnp.zeros(o))


def lin(p, x):
    return x @ p['W'] + p['b']


# ----------------------------------------------------------------------------------------------- decoder
def init_decoder(key, k):
    ks = jax.random.split(key, 12)
    return dict(
        t1=dense(ks[0], k + 1, HT, 1.4), t2=dense(ks[1], HT, HT, 1.4),           # hypernetwork trunk on (z, c)
        hW=dense(ks[2], HT, 2 * H1, .3), hb=dense(ks[3], HT, H1, .3),            # -> ridge directions / offsets
        W0=jax.random.normal(ks[4], (H1, 2)) * 2.0, b0=jax.random.normal(ks[5], (H1,)) * 1.0,   # shared ridge base
        f2=dense(ks[6], HT, 2 * H, .1), f3=dense(ks[7], HT, 2 * H, .1),          # -> FiLM of hidden layers 2, 3
        l2=dense(ks[8], H1, H, 1.4), l3=dense(ks[9], H, H, 1.4),                 # shared hidden layers
        out=dense(ks[10], H + H1, 1, 1.0))                                       # read-out (skip from ridge features)


def hyper(dec, z, c):
    """Per-leaf quantities, computed once per leaf (not per point): ridge weights and FiLM factors."""
    t = jax.nn.gelu(lin(dec['t1'], jnp.concatenate([z, jnp.full((1,), c, z.dtype)])))
    t = jax.nn.gelu(lin(dec['t2'], t))
    W = dec['W0'] + 3.0 * lin(dec['hW'], t).reshape(H1, 2)
    b = dec['b0'] + 3.0 * lin(dec['hb'], t)
    f2 = lin(dec['f2'], t)
    f3 = lin(dec['f3'], t)
    return W, b, 1 + f2[:H], f2[H:], 1 + f3[:H], f3[H:]


def decode_point(dec, Hz, xi):
    """g at ONE point xi (2,), given the per-leaf hypernetwork outputs Hz = hyper(dec, z, c).
    The solver differentiates this function (in xi for u_x, u_y, Lap u; in Hz for the latent tangent)."""
    W, b, g2, b2, g3, b3 = Hz
    h1 = jnp.tanh(W @ (2 * xi - 1) + b)
    h2 = jax.nn.gelu(g2 * lin(dec['l2'], h1) + b2)
    h3 = jax.nn.gelu(g3 * lin(dec['l3'], h2) + b3)
    return (jnp.concatenate([h3, h1]) @ dec['out']['W'] + dec['out']['b'])[0]


def decode(dec, z, c, xi):
    """g at many points of one leaf: z (k,), c scalar, xi (P, 2) -> (P,). Same function as decode_point, batched."""
    W, b, g2, b2, g3, b3 = hyper(dec, z, c)
    h1 = jnp.tanh((2 * xi - 1) @ W.T + b)
    h2 = jax.nn.gelu(g2 * lin(dec['l2'], h1) + b2)
    h3 = jax.nn.gelu(g3 * lin(dec['l3'], h2) + b3)
    return lin(dec['out'], jnp.concatenate([h3, h1], -1))[:, 0]


def leaf_field(dec, theta, c, xi):
    """u = a + s g(z, xi; c) for one leaf, theta = (z, a, s)."""
    k = theta.shape[0] - 2
    return theta[k] + theta[k + 1] * decode(dec, theta[:k], c, xi)


# ----------------------------------------------------------------------------------------------- encoders
def conv(p, x):
    return jax.lax.conv_general_dilated(x, p['W'], (2, 2), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC')) + p['b']


def init_encoder(key, k, level):
    """Strided CNN on a leaf at native resolution (1024 >> level pixels per side) -> latent guess."""
    n = {6: 2, 5: 3, 4: 4, 3: 5}[level]
    ch = [3] + [32, 64, 128, 128, 128][:n]
    ks = jax.random.split(key, n + 2)
    cs = [dict(W=jax.random.normal(ks[i], (3, 3, ch[i], ch[i + 1])) * np.sqrt(2 / (9 * ch[i])), b=jnp.zeros(ch[i + 1]))
          for i in range(n)]
    return dict(conv=cs, d1=dense(ks[n], 16 * ch[-1], 256, 1.4), d2=dense(ks[n + 1], 256, k, 1.0))


def encode(enc, Y):
    """Normalized leaves (B, m, m) -> latents (B, k). Input channels: field, x, y."""
    m = Y.shape[-1]
    x = ((jnp.arange(m) + .5) / m * 2 - 1).astype(Y.dtype)
    X = jnp.broadcast_to(x[:, None], (m, m))
    h = jnp.stack([Y, jnp.broadcast_to(X, Y.shape), jnp.broadcast_to(X.T, Y.shape)], -1)
    for cp in enc['conv']:
        h = jax.nn.gelu(conv(cp, h))
    return lin(enc['d2'], jax.nn.gelu(lin(enc['d1'], h.reshape(h.shape[0], -1))))


def normalize(P):
    """Leaves (B, m, m) -> (zero-mean unit-std leaves, mean a, std s). The decoder is trained on normalized leaves."""
    a = P.mean((1, 2))
    s = P.std((1, 2)) + 1e-12
    return (P - a[:, None, None]) / s[:, None, None], a, s


# ----------------------------------------------------------------------------------------------- whole model
def init(key, k):
    ks = jax.random.split(key, 5)
    return dict(dec=init_decoder(ks[0], k),
                enc={str(l): init_encoder(ks[i + 1], k, l) for i, l in enumerate(TRAINED_LEVELS)})


def latent_size(params):
    return params['dec']['t1']['W'].shape[0] - 1


def load(path, dtype=jnp.float64):
    """Saved weights (numpy pickle) -> JAX arrays in `dtype`."""
    with open(path, 'rb') as f:
        p = pickle.load(f)
    return jax.tree_util.tree_map(lambda x: jnp.asarray(x, dtype), p)


def save(params, path):
    with open(path, 'wb') as f:
        pickle.dump(jax.tree_util.tree_map(np.asarray, params), f)
