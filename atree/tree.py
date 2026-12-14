"""Quadtree / octree bookkeeping in numpy: leaves, face pairs, 2:1 balance, refine and coarsen.

A cell is (level l, integer index i); with `roots` = (R_1..R_d) root cells per axis (default 1) the index
runs over [0, R_k 2^l) along axis k, so the domain is a box of R_1 x .. x R_d equal root cells.
The tree is stored as its leaves only. Everything is vectorized with integer keys so that a
regrid costs milliseconds for tens of thousands of leaves.
"""
import itertools
import numpy as np

BITS = 14                                     # index bits per axis (levels up to 13)


def key(lev, idx):
    k = np.asarray(lev, dtype=np.int64)
    for a in range(idx.shape[-1]): k = (k << BITS) | idx[..., a].astype(np.int64)
    return k


class Index:
    """Lookup from (level, index) to a row of a cell list; -1 when absent."""

    def __init__(self, lev, idx):
        k = key(lev, idx); self.order = np.argsort(k); self.sorted = k[self.order]

    def find(self, lev, idx):
        k = key(lev, idx); pos = np.searchsorted(self.sorted, k); pos = np.minimum(pos, len(self.sorted)-1)
        return np.where(self.sorted[pos] == k, self.order[pos], -1)


def _roots(roots, d):
    return np.ones(d, dtype=np.int64) if roots is None else np.asarray(roots, dtype=np.int64)


def uniform(level, d, roots=None):
    r = _roots(roots, d); g = np.stack(np.meshgrid(*[np.arange(int(k)*2**level) for k in r], indexing='ij'), -1).reshape(-1, d)
    return np.full(len(g), level, dtype=np.int64), g.astype(np.int64)


def _inside(lev, idx, periodic, roots=None):
    n = (1 << lev)[:, None]*_roots(roots, idx.shape[1])[None]
    if periodic: return np.ones(len(lev), bool), idx % n
    return ((idx >= 0) & (idx < n)).all(1), idx


def faces(lev, idx, periodic=False, roots=None):
    """Face pairs per axis. Each interior face (or sub-face at a level jump) appears exactly once.

    Returns, for every axis k, a dict with
      m, p      : rows of the cell on the low side and on the high side of the face
      cm, cp    : per tangential axis, how the face sits in that cell: 0 whole, 1 low half, 2 high half
      ls        : level of the finer of the two cells (the face has width 2^-ls)
      lo, hi    : rows of cells whose low / high face lies on the domain boundary (empty if periodic)
    """
    d = idx.shape[1]; look = Index(lev, idx); rows = np.arange(len(lev)); out = []
    for k in range(d):
        tang = [a for a in range(d) if a != k]; e = np.zeros(d, dtype=np.int64); e[k] = 1
        M, P, CM, CP, LS = [], [], [], [], []
        ok, j = _inside(lev, idx+e, periodic, roots)                       # same level, high side
        f = np.where(ok, look.find(lev, j), -1); s = f >= 0
        M.append(rows[s]); P.append(f[s]); z = np.zeros((s.sum(), d-1), dtype=np.int64); CM.append(z); CP.append(z); LS.append(lev[s])
        half = 1+(idx[:, tang] & 1)
        c = ok & (lev >= 1) & ((idx[:, k] & 1) == 1)                   # coarser cell on the high side
        f = np.where(c, look.find(np.maximum(lev-1, 0), j >> 1), -1); s = f >= 0
        M.append(rows[s]); P.append(f[s]); CM.append(np.zeros((s.sum(), d-1), dtype=np.int64)); CP.append(half[s]); LS.append(lev[s])
        ok2, j2 = _inside(lev, idx-e, periodic, roots)
        c = ok2 & (lev >= 1) & ((idx[:, k] & 1) == 0)                  # coarser cell on the low side
        f = np.where(c, look.find(np.maximum(lev-1, 0), j2 >> 1), -1); s = f >= 0
        M.append(f[s]); P.append(rows[s]); CM.append(half[s]); CP.append(np.zeros((s.sum(), d-1), dtype=np.int64)); LS.append(lev[s])
        out.append(dict(m=np.concatenate(M), p=np.concatenate(P), cm=np.concatenate(CM), cp=np.concatenate(CP), ls=np.concatenate(LS),
                        lo=rows[~ok2] if not periodic else rows[:0], hi=rows[~ok] if not periodic else rows[:0]))
    return out


def check_faces(lev, idx, fc, periodic=False):
    """Every cell face must be fully covered: used by tests."""
    d = idx.shape[1]; h = 2.**-lev
    for k in range(d):
        f = fc[k]; area = 2.**(-f['ls']*(d-1)); hi = np.zeros(len(lev)); lo = np.zeros(len(lev))
        np.add.at(hi, f['m'], area); np.add.at(lo, f['p'], area); np.add.at(hi, f['hi'], h[f['hi']]**(d-1)); np.add.at(lo, f['lo'], h[f['lo']]**(d-1))
        assert np.allclose(hi, h**(d-1)) and np.allclose(lo, h**(d-1)), 'face coverage broken (tree not balanced?)'


def _unique(lev, idx):
    k, first = np.unique(key(lev, idx), return_index=True)
    return lev[first], idx[first]


def _ancestors(lev, idx):
    """All strict ancestors of the given cells (the refined cells of the tree)."""
    L, I = [], []; l, i = lev, idx
    while len(l) and l.max() > 0:
        s = l > 0; l, i = _unique(l[s]-1, i[s] >> 1); L.append(l); I.append(i)
    if not L: return np.zeros(0, dtype=np.int64), np.zeros((0, idx.shape[1]), dtype=np.int64)
    return _unique(np.concatenate(L), np.concatenate(I))


def _children(lev, idx):
    d = idx.shape[1]; off = np.asarray(list(itertools.product((0, 1), repeat=d)), dtype=np.int64)
    return np.repeat(lev+1, len(off)), (2*idx[:, None, :]+off[None]).reshape(-1, d)


def _balance(rl, ri, periodic, roots=None):
    """Close the set of refined cells: a refined cell at level l needs every neighbour's parent refined."""
    d = ri.shape[1]; off = np.asarray(list(itertools.product((-1, 0, 1), repeat=d)), dtype=np.int64)
    if not len(rl): return rl, ri
    for l in range(int(rl.max()), 0, -1):
        s = rl == l
        if not s.any(): continue
        nb = (ri[s][:, None, :]+off[None]).reshape(-1, d); ll = np.full(len(nb), l, dtype=np.int64)
        ok, nb = _inside(ll, nb, periodic, roots); nb = nb[ok] >> 1
        rl, ri = _unique(np.concatenate([rl, np.full(len(nb), l-1, dtype=np.int64)]), np.concatenate([ri, nb]))
    return rl, ri


def leaves_from_refined(rl, ri, d, roots=None):
    """Leaves = root cells and children of refined cells that are not themselves refined."""
    l0, i0 = uniform(0, d, roots)
    if len(rl): cl, ci = _children(rl, ri); l0, i0 = np.concatenate([l0, cl]), np.concatenate([i0, ci])
    keep = ~np.isin(key(l0, i0), key(rl, ri)) if len(rl) else np.ones(len(l0), bool)
    return l0[keep], i0[keep]


def neighbours(lev, idx, mark, buffer, lmax, periodic, roots=None):
    """Extend refinement marks to leaves within `buffer` cells of a marked leaf (same level or one coarser)."""
    if buffer <= 0 or not mark.any(): return mark
    d = idx.shape[1]; look = Index(lev, idx); off = np.asarray(list(itertools.product(range(-buffer, buffer+1), repeat=d)), dtype=np.int64)
    ml, mi = lev[mark], idx[mark]; nb = (mi[:, None, :]+off[None]).reshape(-1, d); ll = np.repeat(ml, len(off))
    ok, nb = _inside(ll, nb, periodic, roots); nb, ll = nb[ok], ll[ok]; out = mark.copy()
    f = look.find(ll, nb); out[f[f >= 0]] = True
    s = ll >= 1; f = look.find(ll[s]-1, nb[s] >> 1); out[f[f >= 0]] = True
    return out & (lev < lmax)


def regrid(lev, idx, refine, coarsen, periodic=False, roots=None):
    """New leaves from per-leaf refine / may-coarsen flags, 2:1 balanced (corners included).

    Returns (new_lev, new_idx, kind, src) where for each new leaf
      kind 0: same cell as old leaf src[:, 0]
      kind 1: child of old leaf src[:, 0] (child position from the index parity)
      kind 2: parent of the 2^d old leaves src[:, :]
    """
    d = idx.shape[1]; rl, ri = _ancestors(lev, idx); old = Index(lev, idx)
    if len(rl):                                                       # parents whose children are all coarsenable leaves
        cl, ci = _children(rl, ri); f = old.find(cl, ci).reshape(len(rl), -1)
        drop = (f >= 0).all(1) & (coarsen[np.maximum(f, 0)] & ~refine[np.maximum(f, 0)]).all(1)
        rl, ri = rl[~drop], ri[~drop]
    rl, ri = _unique(np.concatenate([rl, lev[refine]]), np.concatenate([ri, idx[refine]]))
    rl, ri = _balance(rl, ri, periodic, roots); nl, ni = leaves_from_refined(rl, ri, d, roots)
    order = np.argsort(key(nl, ni)); nl, ni = nl[order], ni[order]
    same = old.find(nl, ni); par = np.where(nl >= 1, old.find(np.maximum(nl-1, 0), ni >> 1), -1)
    kind = np.where(same >= 0, 0, np.where(par >= 0, 1, 2)); src = np.zeros((len(nl), 2**d), dtype=np.int64)
    src[kind == 0, 0] = same[kind == 0]; src[kind == 1, 0] = par[kind == 1]
    s = kind == 2
    if s.any():
        cl, ci = _children(nl[s], ni[s]); f = old.find(cl, ci).reshape(-1, 2**d); assert (f >= 0).all(), 'regrid jumped more than one level'
        src[s] = f
    return nl, ni, kind, src
