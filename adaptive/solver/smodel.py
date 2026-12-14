"""Decoder functions that take their layer widths from the weights (so a narrower distilled decoder runs through the same code).
Identical to nonlinear/model.py (hyper, decode) and nonlinear/dsolve.py (point) for the k = 8 teacher."""
import jax, jax.numpy as jnp


def lin(p, x): return x@p['W']+p['b']


def hyper(p, z, c):
    H1 = p['W0'].shape[0]; H = p['l2']['W'].shape[1]
    t = jax.nn.gelu(lin(p['t1'], jnp.concatenate([z, jnp.full((1,), c, z.dtype)]))); t = jax.nn.gelu(lin(p['t2'], t))
    W = p['W0']+3.0*lin(p['hW'], t).reshape(H1, 2); b = p['b0']+3.0*lin(p['hb'], t); f2 = lin(p['f2'], t); f3 = lin(p['f3'], t)
    return W, b, 1+f2[:H], f2[H:], 1+f3[:H], f3[H:]


def point(pd, H, xi):
    W, b, g2, b2, g3, b3 = H
    h1 = jnp.tanh(W@(2*xi-1)+b); h2 = jax.nn.gelu(g2*(h1@pd['l2']['W']+pd['l2']['b'])+b2); h3 = jax.nn.gelu(g3*(h2@pd['l3']['W']+pd['l3']['b'])+b3)
    return (jnp.concatenate([h3, h1])@pd['out']['W']+pd['out']['b'])[0]


def decode(p, z, c, xi):
    H = hyper(p, z, c); return jax.vmap(lambda x: point(p, H, x))(xi)
