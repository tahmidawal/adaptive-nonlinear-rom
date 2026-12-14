"""Training code runs and learns, on a tiny synthetic set (the real 12 GB training set is not needed).

Leaves are random smooth bumps / steep tanh fronts, cut at all four leaf sizes. A few hundred steps must lower the
validation loss of every level clearly below that of the untrained network.
"""
import numpy as np

from lpt import train as T
from lpt.model import TRAINED_LEVELS


def _fronts(n, m, rng):
    x = (np.arange(m) + .5) / m
    X, Y = np.meshgrid(x, x, indexing='ij')
    out = []
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        d = np.cos(ang) * (X - rng.uniform(.2, .8)) + np.sin(ang) * (Y - rng.uniform(.2, .8))
        out.append(np.tanh(d / rng.uniform(.03, .3)) + .3 * rng.normal() * X)
    return np.asarray(out, np.float32)


def test_training_lowers_validation_loss():
    rng = np.random.default_rng(0)
    make = lambda n: {l: (_fronts(n, 1024 >> l, rng), np.ones(n, np.float32)) for l in TRAINED_LEVELS}
    train_set, val_set = make(64), make(16)
    _, log = T.train(train_set, val_set, K=4, steps=300, batch=8, log_every=300)
    first, last = np.asarray(log[0]['val_nmse']), np.asarray(log[-1]['val_nmse'])
    assert (last < .5 * first).all(), (first, last)
