"""Local polynomial patches on the leaves of a quadtree / octree, advanced explicitly.

Field on a leaf K of width h:  u(x) = sum_a c[K, a] * phi_a((x - x_K) / h)
phi_a is a tensor product of orthonormal Legendre polynomials of degree <= p per axis. Patches do
not overlap and are not forced to be continuous; neighbours talk through face fluxes (discontinuous
Galerkin). Because the basis is orthonormal the mass matrix is the identity times h^d: there is no
linear system to solve, and one right-hand side costs a fixed amount of work per leaf.

Equations:  dU/dt + sum_k d/dx_k F_k(U) = nu * Laplacian(U)   for a vector U of `ncomp` fields.
  advection : local Lax-Friedrichs face flux
  diffusion : local discontinuous Galerkin (LDG) with alternating fluxes and a small jump penalty
  time      : classical fourth-order Runge-Kutta
Walls: U = 0 (the benchmark's boundary condition) or periodic.
"""
import functools
import numpy as np
import jax, jax.numpy as jnp
from . import tree as T


class Ref:
    """1D tables for degree p with G Gauss points (G chosen so that quadratic fluxes are integrated exactly)."""

    def __init__(self, p, G=None):
        self.p = p; self.P = P = p+1; self.G = G = G or (3*p+3)//2
        g, w = np.polynomial.legendre.leggauss(G); self.x = x = (g+1)/2; self.w = w = w/2
        self.B = self.phi(x); self.D = self.dphi(x)
        self.Bt = (self.B*w[:, None]).T.copy(); self.Dt = (self.D*w[:, None]).T.copy()            # (P, G): integrate against phi, phi'
        self.e = np.stack([self.phi(np.zeros(1))[0], self.phi(np.ones(1))[0]])                     # values at the two ends
        self.T = np.stack([self.phi(x), self.phi(x/2), self.phi(.5+x/2)])                          # face tables: whole, low half, high half
        self.Tt = np.transpose(self.T*w[None, :, None], (0, 2, 1)).copy()                          # (3, P, G)
        self.child = np.stack([(self.B*w[:, None]).T@self.phi((s+x)/2) for s in (0, 1)])           # child coefficients = child[s] @ parent

    def phi(self, x):
        return np.polynomial.legendre.legvander(2*np.asarray(x)-1, self.p)*np.sqrt(2*np.arange(self.P)+1)[None]

    def dphi(self, x):
        P = self.P; der = np.polynomial.legendre.legder(np.eye(P), axis=0)
        if P == 1: return np.zeros((len(x), 1))
        return 2*(np.polynomial.legendre.legvander(2*np.asarray(x)-1, P-2)@der)*np.sqrt(2*np.arange(P)+1)[None]


def apply(X, mats):
    """Apply matrix mats[k] (out, in) along the k-th of the last len(mats) axes of X."""
    d = len(mats)
    for k, M in enumerate(mats):
        if M is None: continue
        X = jnp.moveaxis(jnp.tensordot(X, M, axes=[[X.ndim-d+k], [1]]), -1, X.ndim-d+k)
    return X


def napply(X, mats):
    d = len(mats)
    for k, M in enumerate(mats):
        X = np.moveaxis(np.tensordot(X, M, axes=[[X.ndim-d+k], [1]]), -1, X.ndim-d+k)
    return X


def bucket(n, floor=64):
    """Padded sizes grow by about 1.3x so compiled kernels are reused while the tree changes."""
    b = floor
    while b < n+1: b = int(b*1.3)+1
    return b


class Mesh:
    """Device arrays for one tree: padded leaf data, face-pair lists and boundary data.

    roots   : root cells per axis (default 1 each);  lengths: physical size of the box per axis (default 1 each)
    bc      : {(axis, side): (kind per field, fn(points (n, d)) -> (ncomp, n) boundary values)}; side 0 low, 1 high.
              kind 0: no value prescribed (copy the inside, zero normal gradient)
              kind 1: wall value g, imposed with the mirrored outside state 2g - u (reflects waves)
              kind 2: far-field value g, imposed with the outside state g (lets outgoing waves leave)
              Faces without an entry impose U = 0 on every field (kind 1).
    mask    : fn(points (n, d)) -> (K, n) user fields handed to the equation's source term, e.g. 1 inside an immersed solid."""

    def __init__(self, ref, lev, idx, d, periodic=False, roots=None, lengths=None, bc=None, mask=None, ncomp=1):
        self.lev, self.idx, self.d, self.periodic = lev, idx, d, periodic; self.L = L = len(lev); self.Lp = Lp = bucket(L)
        self.roots = T._roots(roots, d); self.lengths = np.ones(d) if lengths is None else np.asarray(lengths, dtype=np.float64)
        scale = self.roots/self.lengths; hk = 2.**-lev[:, None]/scale[None]                         # (L, d) physical widths
        invh = np.zeros((Lp, d)); invh[:L] = 1./hk; self.invh = jnp.asarray(invh); self.hmin = float(hk.min()); self.h = hk
        fc = T.faces(lev, idx, periodic, roots); self.geo = []; dummy = Lp-1; G = ref.G
        # face and boundary lists are padded to sizes tied to the leaf bucket, so one compiled kernel serves every tree in that bucket
        mp = max(len(f['m']) for f in fc); npad = int(1.5*Lp)+1 if mp < int(1.5*Lp) else bucket(mp, int(1.5*Lp)+1)
        mw = max(max(len(f['lo']), len(f['hi'])) for f in fc); wp = 64
        while wp < mw+1: wp *= 2
        for k in range(d):
            f = fc[k]; n = len(f['m']); tang = [a for a in range(d) if a != k]
            def padi(a, fill):
                out = np.full((npad,)+a.shape[1:], fill, dtype=np.int32); out[:n] = a; return jnp.asarray(out)
            lm, lp, ls = lev[f['m']], lev[f['p']], f['ls']
            sm = np.zeros(npad); sp = np.zeros(npad); tau = np.zeros(npad)
            sm[:n] = 2.**(-(ls-lm)*(d-1))*2.**lm*scale[k]; sp[:n] = 2.**(-(ls-lp)*(d-1))*2.**lp*scale[k]; tau[:n] = 2.**ls*scale[k]
            g = dict(m=padi(f['m'], dummy), p=padi(f['p'], dummy), cm=padi(f['cm'], 0), cp=padi(f['cp'], 0), sm=jnp.asarray(sm), sp=jnp.asarray(sp), tau=jnp.asarray(tau))
            for si, side in enumerate(('lo', 'hi')):
                w = f[side]; nw = len(w); s = np.zeros(wp); s[:nw] = 2.**lev[w]*scale[k]
                wi = np.full(wp, dummy, dtype=np.int32); wi[:nw] = w; g[side] = jnp.asarray(wi); g['s'+side] = jnp.asarray(s)
                val = np.zeros((wp, ncomp)+(G,)*(d-1))
                if bc is not None and (k, si) in bc and nw:                                          # boundary values at the face Gauss points
                    grids = np.meshgrid(*[ref.x]*(d-1), indexing='ij') if d > 1 else []
                    pts = np.zeros((nw,)+(G,)*(d-1)+(d,)); pts[..., k] = (0. if si == 0 else self.lengths[k])
                    for j, a in enumerate(tang): pts[..., a] = (idx[w, a].reshape((-1,)+(1,)*(d-1))+grids[j][None])*hk[w, a].reshape((-1,)+(1,)*(d-1))
                    val[:nw] = np.moveaxis(np.asarray(bc[(k, si)][1](pts.reshape(-1, d))).reshape((ncomp, nw)+(G,)*(d-1)), 0, 1)
                g['g'+side] = jnp.asarray(val)
            self.geo.append(g)
        if mask is not None:                                                # user fields at the volume Gauss points, (K, n) -> (Lp, K, G..)
            v = np.atleast_2d(np.asarray(mask(points(ref, d, lev, idx, self.roots, self.lengths).reshape(-1, d)))); K = v.shape[0]
            chi = np.zeros((Lp, K)+(G,)*d); chi[:L] = np.moveaxis(v.reshape((K, L)+(G,)*d), 0, 1); self.chi_np = chi[:L]; self.chi = jnp.asarray(chi)
        else: self.chi = jnp.zeros((1,)); self.chi_np = None
        self.shape_key = (Lp, npad, wp)


def points(ref, d, lev, idx, roots=None, lengths=None):
    """Volume Gauss points of every leaf: (L, G, .., G, d)."""
    r = T._roots(roots, d); ln = np.ones(d) if lengths is None else np.asarray(lengths, dtype=np.float64); grids = np.meshgrid(*[ref.x]*d, indexing='ij')
    return np.stack([(idx[:, a].reshape((-1,)+(1,)*d)+grids[a][None])*(2.**-lev*ln[a]/r[a]).reshape((-1,)+(1,)*d) for a in range(d)], -1)


def make_rhs(ref, d, ncomp, flux, speed, nu, penalty=1., source=None, bc=None):
    """Build rhs(U, invh, geo, chi) for dU/dt. flux(u) -> (d, ncomp, ...) ; speed(u, k) -> (...) largest wave speed along axis k.
    source(U, u, chi) -> extra right-hand side in coefficient space (u: values at the volume Gauss points)."""
    B, Bt, Dt = map(jnp.asarray, (ref.B, ref.Bt, ref.Dt)); e = jnp.asarray(ref.e); Tf = jnp.asarray(ref.T); Tt = jnp.asarray(ref.Tt)
    tr = {2: 'ncb,ngb->ncg', 3: 'ncab,nga,nhb->ncgh'}[d]; lf = {2: 'ncg,nbg->ncb', 3: 'ncgh,nag,nbh->ncab'}[d]
    dm = {(k, si): jnp.asarray(np.ones(ncomp, np.int32) if bc is None or (k, si) not in bc else np.asarray(bc[(k, si)][0]).astype(np.int32)).reshape((1, ncomp)+(1,)*(d-1)) for k in range(d) for si in (0, 1)}

    def trace(Uk, cells, side, codes):
        A = jnp.tensordot(Uk[cells], e[side], axes=[[2], [0]])
        return jnp.einsum(tr, A, *[Tf[codes[:, j]] for j in range(d-1)])

    def lift(Fq, side, codes):
        A = jnp.einsum(lf, Fq, *[Tt[codes[:, j]] for j in range(d-1)])
        return A[:, :, None]*e[side].reshape((1, 1, -1)+(1,)*(d-1))

    def bc_(x): return x.reshape(x.shape+(1,)*(d+1))                    # per-cell scalar against (ncomp, P..)
    def bl(x): return x.reshape(x.shape+(1,)*(d+1))                     # per-face scalar against lifted (ncomp, P..)
    def bq(x): return x.reshape(x.shape+(1,)*(d))                       # per-face scalar against (ncomp, G..)

    def rhs(U, invh, geo, chi):
        u = apply(U, [B]*d); F = flux(u); R = jnp.zeros_like(U)
        for k in range(d):
            g = geo[k]; ih = bc_(invh[:, k]); mats = [Bt]*d; mats[k] = Dt; R = R+ih*apply(F[k], mats)
            Uk = jnp.moveaxis(U, 2+k, 2)
            uM = trace(Uk, g['m'], 1, g['cm']); uP = trace(Uk, g['p'], 0, g['cp'])
            a = jnp.maximum(speed(uM, k), speed(uP, k))[:, None]
            Fh = .5*(flux(uM)[k]+flux(uP)[k])-.5*a*(uP-uM)
            Rk = jnp.zeros_like(Uk).at[g['m']].add(-bl(g['sm'])*lift(Fh, 1, g['cm'])).at[g['p']].add(bl(g['sp'])*lift(Fh, 0, g['cp']))
            # domain boundary: fields with a prescribed value g use the mirrored state 2g - u outside, the others copy the inside
            zh = jnp.zeros((g['hi'].shape[0], d-1), dtype=jnp.int32); zl = jnp.zeros((g['lo'].shape[0], d-1), dtype=jnp.int32)
            uh = trace(Uk, g['hi'], 1, zh); ul = trace(Uk, g['lo'], 0, zl); dh, dl = dm[(k, 1)], dm[(k, 0)]
            eh = jnp.where(dh == 1, 2*g['ghi']-uh, jnp.where(dh == 2, g['ghi'], uh)); el = jnp.where(dl == 1, 2*g['glo']-ul, jnp.where(dl == 2, g['glo'], ul))
            Fhi = .5*(flux(uh)[k]+flux(eh)[k])-.5*jnp.maximum(speed(uh, k), speed(eh, k))[:, None]*(eh-uh)
            Flo = .5*(flux(el)[k]+flux(ul)[k])-.5*jnp.maximum(speed(ul, k), speed(el, k))[:, None]*(ul-el)
            Rk = Rk.at[g['hi']].add(-bl(g['shi'])*lift(Fhi, 1, zh)).at[g['lo']].add(bl(g['slo'])*lift(Flo, 0, zl))
            if nu > 0:
                # gradient along k (LDG, value taken from the low side; boundary value where prescribed)
                Qk = -ih*jnp.moveaxis(apply(u, mats), 2+k, 2)
                Qk = Qk.at[g['m']].add(bl(g['sm'])*lift(uM, 1, g['cm'])).at[g['p']].add(-bl(g['sp'])*lift(uM, 0, g['cp']))
                Qk = Qk.at[g['hi']].add(bl(g['shi'])*lift(jnp.where(dh > 0, g['ghi'], uh), 1, zh)).at[g['lo']].add(-bl(g['slo'])*lift(jnp.where(dl > 0, g['glo'], ul), 0, zl))
                q = apply(jnp.moveaxis(Qk, 2, 2+k), [B]*d)
                R = R-nu*ih*apply(q, mats)
                qP = trace(Qk, g['p'], 0, g['cp']); qh = qP+penalty*bq(g['tau'])*(uP-uM)
                Rk = Rk.at[g['m']].add(nu*bl(g['sm'])*lift(qh, 1, g['cm'])).at[g['p']].add(-nu*bl(g['sp'])*lift(qh, 0, g['cp']))
                qhi = jnp.where(dh > 0, trace(Qk, g['hi'], 1, zh)-penalty*bq(g['shi'])*(uh-g['ghi']), 0.)        # zero normal gradient where no value is prescribed
                qlo = jnp.where(dl > 0, trace(Qk, g['lo'], 0, zl)+penalty*bq(g['slo'])*(ul-g['glo']), 0.)
                Rk = Rk.at[g['hi']].add(nu*bl(g['shi'])*lift(qhi, 1, zh)).at[g['lo']].add(-nu*bl(g['slo'])*lift(qlo, 0, zl))
            R = R+jnp.moveaxis(Rk, 2, 2+k)
        if source is not None: R = R+source(U, u, chi)
        return R

    @jax.jit
    def advance(U, invh, geo, chi, dt, nsteps):
        def step(i, U):
            k1 = rhs(U, invh, geo, chi); k2 = rhs(U+.5*dt*k1, invh, geo, chi); k3 = rhs(U+.5*dt*k2, invh, geo, chi); k4 = rhs(U+dt*k3, invh, geo, chi)
            return U+dt/6*(k1+2*k2+2*k3+k4)
        return jax.lax.fori_loop(0, nsteps, step, U)

    return jax.jit(rhs), advance


def sensor(ref, d, U, L):
    """Per leaf: size of the highest-degree shell of modes, and the largest |value| anywhere."""
    P = ref.P; ii = np.indices((P,)*d).max(0) == P-1; C = np.asarray(U)[:L]
    top = np.sqrt((C**2*ii[None, None]).sum(tuple(range(2, 2+d))))                # (L, ncomp)
    return top, np.abs(napply(C, [ref.B]*d)).max(tuple(range(2, 2+d))).max(0)


def transfer(ref, d, U, kind, src, new_idx):
    """Coefficients on new leaves: copy, exact prolongation to children, or L2 projection onto a parent."""
    C = np.asarray(U); out = np.zeros((len(kind),)+C.shape[1:])
    s = kind == 0; out[s] = C[src[s, 0]]
    s = np.nonzero(kind == 1)[0]
    if len(s):
        par = new_idx[s] & 1
        for combo in np.ndindex(*(2,)*d):
            t = s[(par == np.asarray(combo)[None]).all(1)]
            if len(t): out[t] = napply(C[src[t, 0]], [ref.child[c] for c in combo])
    s = np.nonzero(kind == 2)[0]
    if len(s):
        for j, combo in enumerate(np.ndindex(*(2,)*d)):
            out[s] += napply(C[src[s, j]], [ref.child[c].T for c in combo])/2**d
    return out


def project(ref, d, lev, idx, fn, ncomp, roots=None, lengths=None):
    """L2 projection of a callable fn(points (n, d)) -> (ncomp, n) onto the leaves."""
    G = ref.G; pts = points(ref, d, lev, idx, roots, lengths)
    vals = np.asarray(fn(pts.reshape(-1, d))).reshape((ncomp, len(lev))+(G,)*d)
    return napply(np.moveaxis(vals, 0, 1), [ref.Bt]*d)


def to_grid(ref, d, lev, idx, C, n, comp=0, roots=None):
    """Values on the uniform cell-centre grid with n points per root cell per axis (n a multiple of 2^max level)."""
    r = T._roots(roots, d); out = np.zeros(tuple(int(k)*n for k in r))
    for l in np.unique(lev):
        m = n >> int(l); s = lev == l; tab = ref.phi((np.arange(m)+.5)/m); V = napply(C[s][:, comp], [tab]*d)
        view = out.reshape(sum(((int(k)*2**int(l), m) for k in r), ()))
        view = np.moveaxis(view, list(range(0, 2*d, 2)), list(range(d)))                          # (N1,..,Nd, m,..,m), a view
        view[tuple(idx[s, a] for a in range(d))] = V
    return out


def evaluate(ref, d, lev, idx, C, pts, roots=None, lengths=None):
    """Field values (ncomp, n) at arbitrary points (n, d) inside the box."""
    r = T._roots(roots, d); ln = np.ones(d) if lengths is None else np.asarray(lengths, dtype=np.float64); look = T.Index(lev, idx); out = np.zeros((C.shape[1], len(pts)))
    for j, x in enumerate(np.asarray(pts, dtype=np.float64)):
        for l in range(int(lev.max()), -1, -1):
            s = x/ln*r*2**l; i = np.minimum(np.floor(s).astype(np.int64), r*2**l-1); f = look.find(np.asarray([l]), i[None])[0]
            if f >= 0:
                out[:, j] = napply(C[f], [ref.phi(np.asarray([s[a]-i[a]])) for a in range(d)]).reshape(-1); break
    return out


def integral(ref, d, lev, C, comp=0):
    return float((C[:, comp][(slice(None),)+(0,)*d]*2.**(-lev*d)).sum())
