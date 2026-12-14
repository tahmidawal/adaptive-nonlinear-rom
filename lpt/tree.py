"""The (uniform) tree: the unit square cut into n x n square leaves, n = 2^level, leaf width h = 1/n.

Leaf index  l = i * n + j,  i = x index, j = y index.  Fields on a grid are indexed [x, y].
"""
import numpy as np


def cut(u, level):
    """Grid field (N, N) -> leaves (n*n, m, m), m = N / n pixels per leaf side."""
    N = u.shape[0]
    n = 1 << level
    m = N >> level
    return u.reshape(n, m, n, m).transpose(0, 2, 1, 3).reshape(n * n, m, m)


def paste(P, level):
    """Leaves (n*n, m, m) -> grid field (N, N). Inverse of cut."""
    n = 1 << level
    m = P.shape[-1]
    return P.reshape(n, n, m, m).transpose(0, 2, 1, 3).reshape(n * m, n * m)


def leaf_pixels(m):
    """Leaf-local cell-centre coordinates xi in [0, 1]^2 of an m x m leaf, shape (m*m, 2), indexed [x, y]."""
    x = (np.arange(m) + .5) / m
    X, Y = np.meshgrid(x, x, indexing='ij')
    return np.stack([X.ravel(), Y.ravel()], -1)
