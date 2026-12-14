"""Figures of the report, from the saved all-decoder adaptive runs.    python report/make_figures.py
  figures/tree.pdf     solution and tree at four times (ridge, two pulses)
  figures/compare.pdf  ridge at the final time: reference, ours, difference
"""
import sys, json, os
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent.parent              # the repository (results/ and refs/ next to report/)
if not (ROOT/'results/adaptive').is_dir(): ROOT = Path('/home/tahmid/Dev/learned-patch-tree')
RUNS = ROOT/'results/adaptive'; REFS = Path(os.environ.get('LPT_REFS', ROOT/'refs'))/'burgers2d'
OUT = Path(__file__).parent/'figures'; OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})


def leaves(a, lev, idx, color='white', lw=.4):
    h = .5**lev.astype(int)
    a.add_collection(PatchCollection([Rectangle((i[0]*hh, i[1]*hh), hh, hh) for i, hh in zip(idx.astype(int), h)], facecolor='none', edgecolor=color, linewidth=lw, alpha=.85))


def tree_figure():
    ks = [0, 1, 3, 5]; fig, ax = plt.subplots(2, 4, figsize=(6.5, 3.15), constrained_layout=True)
    for row, (case, name) in enumerate((('devC_ridge', 'ridge'), ('devD_two_pulses', 'two pulses'))):
        z = np.load(RUNS/f'fields_{case}.npz'); vmax = max(float(z[f'u_{k}'].max()) for k in ks)
        for a, k in zip(ax[row], ks):
            assert z[f'dec_{k}'].all(), 'every leaf must be a decoder leaf'
            im = a.imshow(z[f'u_{k}'].T, origin='lower', extent=[0, 1, 0, 1], cmap='viridis', vmin=0, vmax=vmax, interpolation='bilinear')
            leaves(a, z[f'lev_{k}'], z[f'idx_{k}']); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"$t={z['times'][k]:g}$:  {len(z[f'lev_{k}'])} leaves", fontsize=8)
        ax[row, 0].set_ylabel(name); fig.colorbar(im, ax=ax[row], shrink=.85, pad=.01, label='$u$')
    fig.savefig(OUT/'tree.pdf'); plt.close(fig)


def compare_figure(case='devC_ridge', k=5):
    z = np.load(RUNS/f'fields_{case}.npz'); u = z[f'u_{k}']; n = 1024; x = (np.arange(n)+.5)/n
    row = next(r for r in json.load(open(REFS/'result.json'))['rows'] if r['case'] == case); b = np.load(REFS/row['file'])['coefficients'][k]
    S = np.sin(np.pi*np.outer(x, np.arange(1, b.shape[-1]+1))); ref = (S@b@S.T)[::4, ::4]; assert ref.shape == u.shape
    fig, ax = plt.subplots(1, 3, figsize=(6.5, 2.25), constrained_layout=True); vmax = float(ref.max()); d = u-ref; dm = float(np.abs(d).max())
    for a, f, title, kw in ((ax[0], ref, 'reference', dict(cmap='viridis', vmin=0, vmax=vmax)), (ax[1], u, 'ours', dict(cmap='viridis', vmin=0, vmax=vmax)),
                            (ax[2], d, 'ours $-$ reference', dict(cmap='RdBu_r', vmin=-dm, vmax=dm))):
        im = a.imshow(f.T, origin='lower', extent=[0, 1, 0, 1], interpolation='bilinear', **kw); a.set_title(title, fontsize=8); a.set_xticks([]); a.set_yticks([])
        fig.colorbar(im, ax=a, shrink=.8, pad=.02)
    leaves(ax[1], z[f'lev_{k}'], z[f'idx_{k}'], lw=.3)
    fig.savefig(OUT/'compare.pdf'); plt.close(fig); print('max |difference|', dm, ' max reference', vmax)


if __name__ == '__main__':
    tree_figure(); compare_figure(); print('figures in', OUT)
