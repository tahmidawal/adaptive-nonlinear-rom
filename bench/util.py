"""Precision settings and small I/O helpers shared by every script."""
from pathlib import Path
import hashlib, json, os, time
import numpy as np
import jax
jax.config.update('jax_enable_x64', True)
jax.config.update('jax_default_matmul_precision', 'highest')
import jax.numpy as jnp


def save(path, obj):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=1, allow_nan=False, default=lambda x: np.asarray(x).tolist())+'\n'
    q = p.with_suffix(p.suffix+'.tmp'); q.write_text(text); q.replace(p)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def meta():
    """What ran where: recorded in every result file."""
    m = dict(job=os.environ.get('SLURM_JOB_ID'), commit=os.environ.get('SOURCE_COMMIT'), backend=jax.default_backend(),
             devices=[str(d) for d in jax.devices()], jax=jax.__version__, x64=bool(jax.config.x64_enabled))
    print(json.dumps(m), flush=True); assert m['x64'], 'double precision is required'
    return m


def timer(fn):
    t = time.perf_counter(); a = fn(); jax.block_until_ready(a)
    return a, time.perf_counter()-t
