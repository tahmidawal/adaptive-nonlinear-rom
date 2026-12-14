"""Training data: leaves cut from solved TRAINING cases (never the development cases).

Source: 504 seeded random cases of the three families (pulse / ridge / two pulses style), solved spectrally at nu = 1e-3,
stored as sine coefficients in $LPT_TRAIN/{b10refs2d,b11trainextL,b13trainext2L}/output/train*_nu0.001.npz.
Every saved time of every case is cut into leaves at levels 3..6 (native resolution: 1024 >> level pixels per side).

Which leaves are kept (flat leaves carry no error and would swamp the data):
    s = leaf std,  rel = s / (largest leaf std of that field at that level)
    keep if rel > 1e-3, with probability clip(10 rel, 0.02, 1)
    then subsample to BUDGET[level] leaves; `rel` is saved and later used as a loss weight.

5% of the training CASES (seeded) are held aside as a validation split, used only to monitor training.

    python -m lpt.data OUT_DIR          # ~3 min on CPU, ~12 GB
"""
import glob
import json
import os
import sys
import time

import numpy as np

from .cases import synth
from .model import TRAINED_LEVELS
from .tree import cut

TRAIN_ROOT = os.environ.get('LPT_TRAIN', '/home/tahmid/Dev/Tunable-NM-ROM-Claude/worktrees/2026-11-18-burgers-tree-embeddings/'
                                         'experiments/burgers-tree-embeddings/results')
BUDGET = {3: 120000, 4: 200000, 5: 300000, 6: 400000}


def train_files(root=TRAIN_ROOT):
    """Training cases only. Development and sealed test files do not match these patterns."""
    f = (sorted(glob.glob(f'{root}/b10refs2d/output/train0*_nu0.001.npz'))
         + sorted(glob.glob(f'{root}/b11trainextL/output/trainext[0-9]*_nu0.001.npz'))
         + sorted(glob.glob(f'{root}/b13trainext2L/output/trainext2[0-9]*_nu0.001.npz')))
    assert all(os.path.basename(p).startswith('train') for p in f)
    return f


def validation_case_ids(n_files):
    """Indices of the 5% of training cases held aside for monitoring (fixed seed)."""
    return np.random.default_rng(123).choice(n_files, n_files // 20, replace=False)


def build(out_dir, root=TRAIN_ROOT):
    """Write train_L{l}.npy (leaves, float32), rel_L{l}.npy (loss weights), src_L{l}.npy (case index) for l = 3..6."""
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    files = train_files(root)
    assert files, f'no training cases under {root}'
    keep = {l: [] for l in TRAINED_LEVELS}
    rel = {l: [] for l in TRAINED_LEVELS}
    src = {l: [] for l in TRAINED_LEVELS}
    t0 = time.time()
    for fi, f in enumerate(files):
        b = np.load(f)['coefficients']
        for k in range(b.shape[0]):                       # every saved time
            u = synth(b[k])
            for l in TRAINED_LEVELS:
                P = cut(u, l)
                s = P.std((1, 2))
                r = s / s.max()
                sel = (r > 1e-3) & (rng.random(len(r)) < np.clip(10 * r, .02, 1))
                keep[l].append(P[sel].astype(np.float32))
                rel[l].append(r[sel].astype(np.float32))
                src[l].append(np.full(sel.sum(), fi, np.int32))
        if fi % 20 == 0:
            print(fi, len(files), f'{time.time() - t0:.0f}s', flush=True)
    meta = dict(files=files, kept={}, available={})
    for l in TRAINED_LEVELS:
        P, r, s = np.concatenate(keep[l]), np.concatenate(rel[l]), np.concatenate(src[l])
        meta['available'][l] = len(P)
        if len(P) > BUDGET[l]:
            i = np.sort(rng.choice(len(P), BUDGET[l], replace=False))
            P, r, s = P[i], r[i], s[i]
        np.save(f'{out_dir}/train_L{l}.npy', P)
        np.save(f'{out_dir}/rel_L{l}.npy', r)
        np.save(f'{out_dir}/src_L{l}.npy', s)
        meta['kept'][l] = len(P)
    json.dump(meta, open(f'{out_dir}/data_meta.json', 'w'), indent=1)
    print(meta['kept'])


def load(data_dir, n_files):
    """-> (train, val): {level: (leaves, rel)}; validation = leaves of held-aside cases (first 2048 per level)."""
    vids = validation_case_ids(n_files)
    train, val = {}, {}
    for l in TRAINED_LEVELS:
        P = np.asarray(np.load(f'{data_dir}/train_L{l}.npy', mmap_mode='r'))
        r = np.load(f'{data_dir}/rel_L{l}.npy')
        s = np.load(f'{data_dir}/src_L{l}.npy')
        isv = np.isin(s, vids)
        iv = np.flatnonzero(isv)[:2048]
        train[l] = (P[~isv], r[~isv])
        val[l] = (P[iv], r[iv])
    return train, val


if __name__ == '__main__':
    build(sys.argv[1])
