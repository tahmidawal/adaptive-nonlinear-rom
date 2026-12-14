"""Adaptive tree of local polynomial patches (quadtree / octree), explicit and matrix-free.

The solver is written for double precision; importing the package switches JAX to 64-bit
floats (set ATREE_ALLOW_FLOAT32=1 to leave JAX's setting alone).
"""
import os as _os
import jax as _jax

if _os.environ.get('ATREE_ALLOW_FLOAT32') != '1':
    _jax.config.update('jax_enable_x64', True)
