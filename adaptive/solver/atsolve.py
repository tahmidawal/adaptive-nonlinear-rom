"""Adaptive mixed tree: polynomial (degree 3) and trained-decoder (k = 8) leaves on a 2:1-balanced quadtree that splits and merges.

Tree bookkeeping is release/adaptive-patch-tree/atree/tree.py (leaves, faces with whole/half codes, regrid with copy/prolong/restrict).
The per-leaf scheme is that of nonlinear/msolve.py (class Strong), generalised to leaves of different sizes:

  every leaf supplies, on each of its 4 faces, traces of u and of the face-normal-axis derivative at three node sets:
  the whole face, its low half and its high half (nq Gauss nodes each). A face between equal leaves uses whole/whole; across a
  level jump the flux is integrated on the fine leaf's (whole) face and the coarse leaf is evaluated on the matching half face
  (polynomial leaf: half-face tables; decoder leaf: the network at the mapped points). Both sides use the same numerical flux
  (Lax-Friedrichs + interior penalty scaled with the fine width), so the scheme is conservative across jumps.

  polynomial leaf : dC/dt = projection on the orthonormal Legendre basis (volume quadrature with 6 nodes per axis, exact)
  decoder leaf    : (J^T W J + damping) dtheta/dt = J^T W rhs  (tangent-space projection, 16 nodes per axis), theta = (z, a, s)

Tree changes (host side, from the solver's own state only; see Adaptive.adapt):
  polynomial sensor fires -> switch to a decoder leaf of the same size when its leaf-size feature c is in the trained range,
  otherwise split; a decoder leaf whose right-hand side leaves the tangent space too much (eta) is split; children of a decoder
  leaf are polynomial (L2 projection of the parent's decoder field) or decoder (latent fit) leaves; sibling groups merge to a
  polynomial parent (L2 projection) when quiet or to a decoder parent when a latent fit of the union is accurate.
  Every transfer keeps the integral over the parent region (offset / mean coefficient corrected).
"""
import sys, os, time
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
HERE = os.path.dirname(os.path.abspath(__file__)); NL = os.path.dirname(HERE)
sys.path.insert(0, NL)
import model as M, common as C
sys.path.insert(0, C.REPO)
from atree import dg, tree as T
sys.path.insert(0, HERE)
import smodel as SM

N = C.N


def dbucket(n, fine=False):
    if fine: return max(4, 4*int(np.ceil(n/4))) if n <= 32 else 8*int(np.ceil(n/8))      # 4, 8, 12, ..., 32, 40, 48, ...
    b = 8
    while b < n: b = b*3//2 if (b & (b-1)) == 0 else b*4//3          # 8, 12, 16, 24, 32, 48, 64, ...
    return b


def gj_solve(A, b):
    """Batched solve of small symmetric positive definite systems by unrolled Gauss-Jordan elimination (no pivoting): plain array
    operations that the compiler fuses, instead of a batched LU library call. A (n, k, k), b (n, k)."""
    k = A.shape[-1]
    for i in range(k):
        piv = A[:, i, i]; row = A[:, i, :]/piv[:, None]; bi = b[:, i]/piv; f = A[:, :, i].at[:, i].set(0.)
        A = (A-f[:, :, None]*row[:, None, :]).at[:, i, :].set(row); b = (b-f*bi[:, None]).at[:, i].set(bi)
    return b


def subset(nq, n, x):
    """n distinct nodes of the nq x nq Gauss grid nearest to Halton points (a fixed low-discrepancy subset)."""
    def halton(i, b):
        f, r = 1., 0.
        while i > 0: f /= b; r += f*(i % b); i //= b
        return r
    used = []; i = 1
    while len(used) < n:
        a = int(np.argmin(np.abs(x-halton(i, 2)))); b = int(np.argmin(np.abs(x-halton(i, 3)))); i += 1
        if a*nq+b not in used: used.append(a*nq+b)
    return np.sort(np.asarray(used))


class Adaptive:
    def __init__(self, params, nu=1e-3, fixed_dt=None, nq=16, K=8, f32=True, pdeg=3, damp=1e-10, sfloor=1e-6, penalty=10., nqp=6,
                 lmin=2, lmax=8, dlo=None, dhi=None, tol_up=3e-3, tol_dn=1e-3, tol_split=np.inf, tol_fit=np.inf, tol_merge=0., coarsen=None,
                 check=5, dwell=4, cfl=.7, cdec=.02, wexp=1., pivot=3, fit_iters=10, merge_screen=.25, cooldown=6, max_merge_fits=8, dsplit_max=None,
                 face_mode='all', nsub=0, sub_mode='gappy', sub_sel='lev', pad='coarse', split_growth=1., merge_pred=0., cooldown_double=0, init_fit='full', sw_iters=4, render32=1, lin='lu', jz='rev'):
        self.nu, self.nq, self.K, self.q, self.penalty, self.params = nu, nq, K, pdeg+1, penalty, params
        self.shift = shift = int(round(np.log2(1e-3/nu)))                 # decoder trained at levels 3..6 for nu = 1e-3: same c at level + shift
        self.dlo = 3+shift if dlo is None else dlo; self.dhi = 6+shift if dhi is None else dhi
        assert self.dlo >= 3+shift and self.dhi <= 6+shift, 'decoder leaves only where c is in the trained range'
        self.dsplit_max = self.dhi if dsplit_max is None else dsplit_max  # deepest level a decoder leaf may be split INTO
        self.lmin, self.lmax, self.tol_up, self.tol_dn, self.tol_split, self.tol_fit, self.tol_merge = lmin, lmax, tol_up, tol_dn, tol_split, tol_fit, tol_merge
        self.coarsen = .8*2.**-(pdeg+wexp) if coarsen is None else coarsen
        self.check, self.dwell, self.cfl, self.cdec, self.wexp, self.pivot, self.fit_iters = check, dwell, cfl, cdec, wexp, pivot, fit_iters
        self.face_mode, self.nsub, self.sub_mode, self.sub_sel, self.pad, self.split_growth, self.merge_pred, self.cooldown_double, self.init_fit, self.sw_iters, self.render32 = face_mode, int(nsub), sub_mode, sub_sel, pad, split_growth, merge_pred, cooldown_double, init_fit, int(sw_iters), render32
        self.fixed_dt = fixed_dt; self.merge_screen, self.cooldown, self.max_merge_fits = merge_screen, cooldown, max_merge_fits
        FT = jnp.float32 if f32 else jnp.float64; self.FT = FT; q = self.q; self.ref3 = dg.Ref(pdeg); self.shapes = {}
        g, w = np.polynomial.legendre.leggauss(nq); x = (g+1)/2; w = w/2; X, Y = np.meshgrid(x, x, indexing='ij'); self.x, self.w = x, w
        self.vw_np = np.outer(w, w).ravel(); vw = jnp.asarray(self.vw_np); fw = jnp.asarray(w); nv = nq*nq; self.nv = nv
        vp = np.stack([X.ravel(), Y.ravel()], -1); self.vp = vp; sx = np.stack([x, x/2, .5+x/2])                     # face node sets: whole, low half, high half
        fp = np.zeros((4, 3, nq, 2)); fp[0, :, :, 1] = sx; fp[1, :, :, 0] = 1.; fp[1, :, :, 1] = sx; fp[2, :, :, 0] = sx; fp[3, :, :, 0] = sx; fp[3, :, :, 1] = 1.
        self.fp = fp; interp = face_mode == 'interp'; gappy = bool(self.nsub) and sub_mode in ('gappy', 'gappylap'); laponly = sub_mode == 'gappylap'; colloc = bool(self.nsub) and sub_mode == 'colloc'
        Sidx = subset(nq, self.nsub, x) if self.nsub else np.arange(nv); vps, vws_np = vp, self.vw_np
        if colloc:                                                        # volume quadrature on the fixed subset: weights closest to the Gauss weights that integrate tensor Legendre polynomials exactly
            vps = vp[Sidx]; w0 = self.vw_np[Sidx]/self.vw_np[Sidx].sum(); dq = int(np.sqrt(self.nsub/2))-1
            while True:
                Vq = np.polynomial.legendre.legvander(2*x-1, dq)*np.sqrt(2*np.arange(dq+1)+1)[None]; VV = np.einsum('xa,yb->xyab', Vq, Vq).reshape(nv, -1)[Sidx]; mom = np.zeros(VV.shape[1]); mom[0] = 1.
                vws_np = w0+VV@np.linalg.solve(VV.T@VV, mom-VV.T@w0)
                if vws_np.min() > 0 or dq == 0: break
                dq -= 1
            self.colloc_degree = dq
        nvs = len(vps); self.nvs = nvs; vws = jnp.asarray(vws_np); Sj = jnp.asarray(Sidx)
        fpu = fp[:, 0] if interp else fp; nfp = fpu.reshape(-1, 2).shape[0]; pts = jnp.asarray(np.concatenate([vps, fpu.reshape(-1, 2)]), FT); pts_full = jnp.asarray(vp, FT)
        Vn = np.polynomial.legendre.legvander(2*x-1, nq-1); Ei = jnp.asarray(np.stack([np.polynomial.legendre.legvander(2*s_-1, nq-1)@np.linalg.inv(Vn) for s_ in np.stack([x, x/2, .5+x/2])]))   # (3, nq out, nq in): whole-face nodal values -> the three node sets
        self.points_per_decoder_leaf = dict(value_gradient_tangent=nvs+nfp, laplacian=self.nsub if gappy else nvs)
        sc = np.sqrt(2*np.arange(q)+1)[None]
        V = lambda xx, k: (2.**k)*np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1-k)@np.polynomial.legendre.legder(np.eye(q), k, axis=0)*sc if k else np.polynomial.legendre.legvander(2*np.asarray(xx)-1, q-1)*sc
        self.V = V; gp, wp = np.polynomial.legendre.leggauss(nqp); xp = (gp+1)/2; wp = wp/2; vwp = jnp.asarray(np.outer(wp, wp).ravel())
        B0p, B1p, B2p = (jnp.asarray(V(xp, k)) for k in range(3)); e = jnp.asarray(V([0., 1.], 0)); de = jnp.asarray(V([0., 1.], 1))
        T0 = jnp.asarray(np.stack([V(s_, 0) for s_ in sx])); self.B0 = V(x, 0); B0 = jnp.asarray(self.B0)                # (3, nq, q); (nq, q)
        pd = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), params['dec']); self.pd = pd
        self.pd64 = pd64 = jax.tree_util.tree_map(lambda a: jnp.asarray(a, jnp.float64), params['dec'])
        shell = jnp.asarray(np.indices((q, q)).max(0) == q-1); sg = jnp.asarray([-1., 1., -1., 1.])[None, :, None, None]

        def leafparts(t, c):
            z = t[:K].astype(FT); hyp = lambda zz: SM.hyper(pd, zz, c.astype(FT)); H = hyp(z); dH = jax.jacfwd(hyp)(z)
            def vg(xp_):
                gv, (gH, gx) = jax.value_and_grad(lambda HH, y: SM.point(pd, HH, y), argnums=(0, 1))(H, xp_)
                return gv, gx, sum(jnp.tensordot(a_, b_, a_.ndim) for a_, b_ in zip(gH, dH))
            def lap(xp_):
                d2 = lambda v: jax.jvp(lambda a: jax.jvp(lambda y: SM.point(pd, H, y), (a,), (v,))[1], (xp_,), (v,))[1]
                return d2(jnp.asarray([1., 0.], FT))+d2(jnp.asarray([0., 1.], FT))
            if jz == 'fwd':                                               # latent tangent by forward mode (K tangent passes through the coordinate network) instead of one reverse pass
                dHk = tuple(jnp.moveaxis(d_, -1, 0) for d_ in dH)
                def vg(xp_):
                    gv, lin_ = jax.linearize(lambda HH: SM.point(pd, HH, xp_), H)
                    return gv, jax.grad(lambda y: SM.point(pd, H, y))(xp_), jax.vmap(lin_)(dHk)
            return vg, lap

        def leafnet(t, c, P):
            """Value, xi-gradient and latent tangent at the points P; Laplacian at the first nvs of them, or (gappy mode) at nsub
            volume points: per leaf those where its tangent vectors are largest (sub_sel 'lev') or the fixed subset."""
            vg, lap = leafparts(t, c); gv, gx, Jz = jax.vmap(vg)(P)
            if gappy and P is pts:
                if sub_sel == 'lev':
                    cols = jnp.concatenate([Jz[:nv], jnp.ones((nv, 1), FT), gv[:nv, None]], 1); wq = vw.astype(FT)[:, None]
                    idx = jax.lax.top_k((wq*cols**2/((wq*cols**2).sum(0)+1e-30)).sum(1), self.nsub)[1]
                else: idx = Sj
                lp = jax.vmap(lap)(P[idx])
            else: nl = nv if P is pts_full else nvs; idx = jnp.arange(nl); lp = jax.vmap(lap)(P[:nl])
            return tuple(a.astype(jnp.float64) for a in (gv, gx, Jz, lp))+(idx,)

        def decoder(th, m, P=pts):
            gv, gx, Jz, lp, idx = jax.vmap(lambda t, c: leafnet(t, c, P))(th, m['cd']); a = th[:, K, None]; s = th[:, K+1, None]; iha = m['invh'][m['act']][:, None]
            ud = a+s*gv; ddx = s*gx[..., 0]*iha; ddy = s*gx[..., 1]*iha; nvol = nv if P is pts_full else nvs
            tk = lambda X: jnp.take_along_axis(X[:, :nvol], idx, 1)
            rd = -tk(ud)*(tk(ddx)+tk(ddy))+nu*s*lp*iha**2              # volume right-hand side at the Laplacian points
            if gappy and laponly and P is pts: rd = (-ud[:, :nv]*(ddx[:, :nv]+ddy[:, :nv]), nu*s*lp*iha**2)   # advective part on the full grid, diffusive part at the subset
            return gv, Jz, ud, ddx, ddy, rd, idx

        def traces(th, Cp, m):
            """u and axis-derivative on all 12 face node sets of every leaf, the outside state for each, and the volume data."""
            act, invh = m['act'], m['invh']; Lp = Cp.shape[0]; na = th.shape[0]; ih = invh[:, None]
            gv, Jz, ud, ddx, ddy, rd, idx = decoder(th, m)
            ev = lambda A, Bm: jnp.einsum('xa,nab,yb->nxy', A, Cp, Bm).reshape(Lp, -1)
            u = ev(B0p, B0p); r = -u*(ev(B1p, B0p)+ev(B0p, B1p))*ih+nu*(ev(B2p, B0p)+ev(B0p, B2p))*ih**2
            fc = lambda E: jnp.stack([jnp.einsum('a,nab,stb->nst', E[0], Cp, T0), jnp.einsum('a,nab,stb->nst', E[1], Cp, T0),
                                      jnp.einsum('sta,nab,b->nst', T0, Cp, E[0]), jnp.einsum('sta,nab,b->nst', T0, Cp, E[1])], 1)
            uf = fc(e); dn = fc(de)*invh[:, None, None, None]
            fx = (lambda X: jnp.einsum('stu,nfu->nfst', Ei, X.reshape(na, 4, nq))) if interp else (lambda X: X.reshape(na, 4, 3, nq))
            xf = fx(ddx[:, nvs:]); yf = fx(ddy[:, nvs:])
            uf = uf.at[act].set(fx(ud[:, nvs:])); dn = dn.at[act].set(jnp.stack([xf[:, 0], xf[:, 1], yf[:, 2], yf[:, 3]], 1))
            up = uf.reshape(-1, nq)[m['nbi']].reshape(Lp, 4, 3, nq); dp = dn.reshape(-1, nq)[m['nbi']].reshape(Lp, 4, 3, nq)
            wl = m['wall'][..., None] > 0; up = jnp.where(wl, -uf, up); dp = jnp.where(wl, dn, dp)
            return uf, up, dn, dp, u, r, gv, Jz, rd, idx

        def rate(th, Cp, m):
            act, invh = m['act'], m['invh']; Lp = Cp.shape[0]; na = th.shape[0]
            uf, up, dn, dp, u, r, gv, Jz, rd, idx = traces(th, Cp, m)
            al = jnp.maximum(jnp.abs(uf), jnp.abs(up))
            fl = -(.5*sg*(.5*up*up-.5*uf*uf)-.5*al*(up-uf))+nu*(.5*sg*(dp-dn)-penalty*m['tau'][..., None]*(uf-up))
            wf = fl*fw*m['wsl'][..., None]
            dC = jnp.einsum('xa,nxy,yb->nab', B0p, (r*vwp).reshape(Lp, nqp, nqp), B0p)+invh[:, None, None]*(
                jnp.einsum('a,nst,stb->nab', e[0], wf[:, 0], T0)+jnp.einsum('a,nst,stb->nab', e[1], wf[:, 1], T0)
                + jnp.einsum('sta,nst,b->nab', T0, wf[:, 2], e[0])+jnp.einsum('sta,nst,b->nab', T0, wf[:, 3], e[1]))
            sv = th[:, K+1]; se = jnp.where(jnp.abs(sv) < sfloor, sfloor, sv)
            J = jnp.concatenate([Jz*(sv/se)[:, None, None], jnp.ones_like(gv)[..., None], gv[..., None]], -1); Jv = J[:, :nvs]
            Jf = jnp.einsum('stu,nfui->nfsti', Ei, J[:, nvs:].reshape(na, 4, nq, K+2)) if interp else J[:, nvs:].reshape(na, 4, 3, nq, K+2)
            A = jnp.einsum('nqi,q,nqj->nij', Jv, vws, Jv)
            if gappy:                                                     # right-hand side known at nsub points only: least-squares coefficients on the tangent vectors there, integrated with the full mass matrix
                JS = jnp.take_along_axis(Jv, idx[:, :, None], 1); wS = vw[idx]; AS = jnp.einsum('nqi,nq,nqj->nij', JS, wS, JS); dS = jnp.diagonal(AS, axis1=1, axis2=2)
                cS = jnp.linalg.solve(AS+jax.vmap(jnp.diag)(1e-8*(dS+dS.mean(1, keepdims=True))), jnp.einsum('nqi,nq,nq->ni', JS, wS, rd[1] if laponly else rd)[..., None])[..., 0]; bv = jnp.einsum('nij,nj->ni', A, cS)
                if laponly: bv = bv+jnp.einsum('nqi,q,nq->ni', Jv, vws, rd[0])
            else: bv = jnp.einsum('nqi,q,nq->ni', Jv, vws, rd)
            b = bv+invh[act][:, None]*jnp.einsum('nfsti,nfst->ni', Jf, wf[act])
            d = jnp.diagonal(A, axis1=1, axis2=2); Ad = A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))); wv = gj_solve(Ad, b) if lin == 'gj' else jnp.linalg.solve(Ad, b[..., None])[..., 0]
            return jnp.concatenate([wv[:, :K]/se[:, None], wv[:, K:]], 1)*m['valid'][:, None], dC*m['pm'][:, None, None]

        def advance_(th, Cp, m, dt, nsteps):
            f = lambda a, b: rate(a, b, m)
            def step(i, s):
                th, Cp = s; k1 = f(th, Cp); k2 = f(th+.5*dt*k1[0], Cp+.5*dt*k1[1]); k3 = f(th+.5*dt*k2[0], Cp+.5*dt*k2[1]); k4 = f(th+dt*k3[0], Cp+dt*k3[1])
                return th+dt/6*(k1[0]+2*k2[0]+2*k3[0]+k4[0]), Cp+dt/6*(k1[1]+2*k2[1]+2*k3[1]+k4[1])
            return jax.lax.fori_loop(0, nsteps, step, (th, Cp))

        def sense_(th, Cp, m):
            """Polynomial leaves: top-shell size. Decoder leaves: degree-3 projection `low`, what it misses `hi`, size of the
            volume right-hand side `rn` and the fraction of it outside the tangent space `res` (as run_stage1b's "resid")."""
            gv, Jz, ud, ddx, ddy, rd, _ = decoder(th, m, pts_full); un = ud[:, :nv]; na = th.shape[0]
            low = jnp.einsum('xa,nxy,yb->nab', B0, (un*vw).reshape(na, nq, nq), B0)
            hi = jnp.sqrt((vw*(un-jnp.einsum('xa,nab,yb->nxy', B0, low, B0).reshape(un.shape))**2).sum(1))
            sv = th[:, K+1]; se = jnp.where(jnp.abs(sv) < sfloor, sfloor, sv)
            Jv = jnp.concatenate([Jz*(sv/se)[:, None, None], jnp.ones_like(gv)[..., None], gv[..., None]], -1)[:, :nv]
            A = jnp.einsum('nqi,q,nqj->nij', Jv, vw, Jv); bv = jnp.einsum('nqi,q,nq->ni', Jv, vw, rd); d = jnp.diagonal(A, axis1=1, axis2=2)
            wv = jnp.linalg.solve(A+jax.vmap(jnp.diag)(damp*(d+d.mean(1, keepdims=True))), bv[..., None])[..., 0]
            rn = jnp.sqrt((vw*rd**2).sum(1)); out = jnp.sqrt((vw*(rd-jnp.einsum('nqi,ni->nq', Jv, wv))**2).sum(1))
            top = jnp.sqrt((Cp**2*shell).sum((1, 2)))*m['pm']
            up_ = jnp.abs(jnp.einsum('xa,nab,yb->nxy', B0p, Cp, B0p)).max((1, 2))*m['pm']
            umax = jnp.maximum(up_.max(), (jnp.abs(un).max(1)*m['valid']).max())
            return top, umax, low, hi, rn, out/(rn+1e-300)

        def unpk(decf, leaff, act, tab):
            m = dict(act=act, valid=decf[:, 0], cd=decf[:, 1], pm=leaff[:, 0], invh=tab['invh'], nbi=tab['nbi'], wall=tab['tf'][:, 0], wsl=tab['tf'][:, 1], tau=tab['tf'][:, 2])
            return decf[:, 2:], leaff[:, 1:].reshape(-1, q, q), m

        @jax.jit
        def step_sense(decf, leaff, act, tab, dt, nsteps):
            """Fast path of the time loop: few host<->device transfers. Advance, then the indicators of the new state, packed in one array."""
            th, Cp, m = unpk(decf, leaff, act, tab); th, Cp = advance_(th, Cp, m, dt, nsteps); top, umax, low, hi, rn, res = sense_(th, Cp, m)
            return th, Cp, jnp.concatenate([top, umax[None], low.reshape(-1), hi, rn, res])

        advance = jax.jit(advance_); sense = jax.jit(sense_); self.step_sense = step_sense
        self._decoder = jax.jit(lambda th, m: decoder(th, m)); self._traces = jax.jit(traces)                 # for profiling only

        @jax.jit
        def flux_debug(th, Cp, m):
            uf, up, dn, dp = traces(th, Cp, m)[:4]; al = jnp.maximum(jnp.abs(uf), jnp.abs(up))
            Fn = sg*.25*(up*up+uf*uf)-.5*al*(up-uf)                       # numerical advective flux through the face, along the outward normal
            Dn = nu*(sg*.5*(dp+dn)-penalty*m['tau'][..., None]*(uf-up))     # numerical diffusive flux (outward normal derivative, penalised)
            return uf, up, dn, dp, Fn, Dn

        self.advance, self.rate, self.sense, self.flux_debug = advance, jax.jit(rate), sense, flux_debug
        self._R = {}; self._fits = {}; self._pts = {}; self.cache_misses = dict(advance=set(), sense=set(), render=set(), fit=set())

    # ------------------------------------------------------------------ decoder evaluation and fitting (host wrappers)
    def cf(self, lev): return np.asarray(M.cfeat(np.asarray(lev, np.float64), self.nu))

    def dec_eval(self, th, lev, pts, nb=16, single=False):
        """Decoder leaves (n, K+2) at levels lev, at reference points (P, 2): (n, P), in double precision unless single (pixels for fits)."""
        P = len(pts); K = self.K; key = (P, bool(single)); nb = 4 if (single and len(th) <= 4) else nb; key = key+(nb,)
        if key not in self._R:
            pd_ = self.pd if single else self.pd64; FT_ = self.FT if single else jnp.float64
            self._R[key] = jax.jit(jax.vmap(lambda tc, p_: (tc[K]+tc[K+1]*SM.decode(pd_, tc[:K].astype(FT_), tc[K+2].astype(FT_), p_.astype(FT_))).astype(jnp.float64), in_axes=(0, None))); self.cache_misses['render'].add(key)
        out = np.zeros((len(th), P)); cs = self.cf(lev); pts = np.ascontiguousarray(pts); hk = (P, hash(pts.tobytes())); pj = self._pts.get(hk)
        if pj is None: pj = self._pts[hk] = jnp.asarray(pts)
        for i in range(0, len(th), nb):
            t = np.zeros((nb, K+3)); k = len(th[i:i+nb]); t[:k, :K+2] = th[i:i+nb]; t[:k, K+2] = cs[i:i+nb]
            out[i:i+k] = np.asarray(self._R[key](t, pj))[:k]
        return out

    def mfit(self, level): return (N << self.shift) >> int(level)

    def grid(self, m):
        x = (np.arange(m)+.5)/m; return np.stack([a.ravel() for a in np.meshgrid(x, x, indexing='ij')], -1)

    def qmean(self, th, lev):
        """Mean of decoder leaves by the solver's own quadrature (double precision)."""
        return self.dec_eval(th, lev, self.vp)@self.vw_np if len(th) else np.zeros(0)

    def _fit_kernel(self, level, switch):
        """switch: False = initial fit (64^2 points, fit_iters), True = switch fit (32^2 points, sw_iters), 'enc' = encoder guess only."""
        key = (int(level), switch)
        if key in self._fits: return self._fits[key]
        K, FT, pd, pd64 = self.K, self.FT, self.pd, self.pd64; m = self.mfit(level); st = max(1, m//32) if switch else max(1, m//64); iters = (0 if switch == 'enc' else self.sw_iters) if switch else self.fit_iters
        xs = (np.arange(m)+.5)/m; xf_ = xs[st//2::st]; Xf, Yf = np.meshgrid(xf_, xf_, indexing='ij'); xf = jnp.asarray(np.stack([Xf.ravel(), Yf.ravel()], -1), FT)
        enc = jax.tree_util.tree_map(lambda a: jnp.asarray(a, FT), self.params['enc'][str(int(level)-self.shift)]); c = float(M.cfeat(level, self.nu))
        vp = jnp.asarray(self.vp); vw = jnp.asarray(self.vw_np)
        def model(t, xx): return t[K]+t[K+1]*SM.decode(pd, t[:K], c, xx)
        def fit1(t0, y):
            resf = lambda t: model(t, xf)-y; cost = lambda t: (resf(t).astype(jnp.float64)**2).sum()
            def body(carry, _):
                t, lam, f = carry; r = resf(t).astype(jnp.float64); J = jax.jacfwd(resf)(t).astype(jnp.float64); A = J.T@J
                dd = jnp.linalg.solve(A+lam*jnp.diag(jnp.diag(A)+1e-9), -(J.T@r)); tn = t+dd.astype(FT); fn = cost(tn); ok = jnp.isfinite(fn) & (fn < f)
                return (jnp.where(ok, tn, t), jnp.where(ok, lam*.3, lam*5.), jnp.where(ok, fn, f)), None
            t, _, f = jax.lax.scan(body, (t0, 1e-2, cost(t0)), None, length=iters)[0]
            return t, f
        @jax.jit
        def fitb(Pb, tmean):
            Yn, a, s = M.normalize(Pb); z = M.encode(enc, Yn.astype(FT)); t0 = jnp.concatenate([z, jnp.zeros((len(Pb), 1), FT), jnp.ones((len(Pb), 1), FT)], 1)
            t, f = jax.vmap(fit1)(t0, Yn[:, st//2::st, st//2::st].reshape(len(Pb), -1).astype(FT)); t = t.astype(jnp.float64); sp = s*t[:, K+1]
            gm = jax.vmap(lambda z_: (vw*SM.decode(pd64, z_, c, vp)).sum())(t[:, :K])
            return jnp.concatenate([t[:, :K], (tmean-sp*gm)[:, None], sp[:, None]], 1), jnp.sqrt(f/xf.shape[0])*s      # offset fixed by the leaf mean (conservative)
        self._fits[key] = fitb; self.cache_misses['fit'].add(key); return fitb

    def fit(self, pix, lev, tmean, switch=True):
        """Pixel leaves (n, m, m) at levels lev -> theta (n, K+2) with quadrature mean exactly tmean, and rms fit error."""
        th = np.zeros((len(pix), self.K+2)) if not isinstance(pix, list) else np.zeros((len(pix), self.K+2)); err = np.zeros(len(th)); lev = np.asarray(lev); nb = 4 if (switch and len(th) <= 4) else 16
        for l in np.unique(lev):
            rows = np.flatnonzero(lev == l); fn = self._fit_kernel(l, switch); m = self.mfit(l)
            for i in range(0, len(rows), nb):
                r = rows[i:i+nb]; P = np.zeros((nb, m, m)); tm = np.zeros(nb)
                for j, k in enumerate(r): P[j] = pix[k]; tm[j] = tmean[k]
                P[len(r):] = P[0]; t, e_ = fn(P, tm); th[r] = np.asarray(t)[:len(r)]; err[r] = np.asarray(e_)[:len(r)]
        return th, err

    def poly_pixels(self, Cl, m):
        t = self.ref3.phi((np.arange(m)+.5)/m); return np.einsum('xa,nab,yb->nxy', t, Cl, t)

    def leaf_pixels(self, st, rows, fit=True):
        """Pixel blocks of the given leaves at their native resolution (fit grid or 1024 scoring grid): list of (m, m)."""
        out = [None]*len(rows); rows = np.asarray(rows); lev = st['lev'][rows]
        for l in np.unique(lev):
            m = self.mfit(l) if fit else (N >> int(l)); sel = np.flatnonzero(lev == l); d = st['isd'][rows[sel]]
            if (~d).any():
                for j, P in zip(sel[~d], self.poly_pixels(st['Cp'][rows[sel[~d]]], m)): out[j] = P
            if d.any():
                for j, P in zip(sel[d], self.dec_eval(st['th'][rows[sel[d]]], np.full(d.sum(), l), self.grid(m), single=bool(fit and self.render32)).reshape(-1, m, m)): out[j] = P
        return out

    def render(self, st):
        """Field on the 1024^2 cell-centre grid (scoring only)."""
        out = np.zeros((N, N)); lev, idx = st['lev'], st['idx']; pix = self.leaf_pixels(st, np.arange(len(lev)), fit=False)
        for i in range(len(lev)):
            m = N >> int(lev[i]); out[idx[i, 0]*m:(idx[i, 0]+1)*m, idx[i, 1]*m:(idx[i, 1]+1)*m] = pix[i]
        return out

    def integral(self, st):
        """Integral of the field as the solver holds it (polynomial: mean coefficient; decoder: its quadrature mean)."""
        d = st['isd']; mean = st['Cp'][:, 0, 0].copy()
        if d.any(): mean[d] = self.qmean(st['th'][d], st['lev'][d])
        return float((mean*4.**-st['lev']).sum())

    # ------------------------------------------------------------------ device packing
    def tables(self, lev, idx):
        L = len(lev); Lp = dg.bucket(L); fc = T.faces(lev, idx); nbi = np.arange(Lp*12, dtype=np.int32).reshape(Lp, 4, 3)
        wall = np.zeros((Lp, 4, 3)); wsl = np.zeros((Lp, 4, 3)); tau = np.zeros((Lp, 4, 3)); invh = np.ones(Lp); invh[:L] = 2.**lev
        for k in range(2):
            f = fc[k]; m_, p_, cm, cp, ls = f['m'], f['p'], f['cm'][:, 0], f['cp'][:, 0], f['ls']
            nbi[m_, 2*k+1, cm] = (p_*4+2*k)*3+cp; nbi[p_, 2*k, cp] = (m_*4+2*k+1)*3+cm
            wsl[m_, 2*k+1, cm] = np.where(cm == 0, 1., .5); wsl[p_, 2*k, cp] = np.where(cp == 0, 1., .5); tau[m_, 2*k+1, cm] = 2.**ls; tau[p_, 2*k, cp] = 2.**ls
            for side, rows in ((0, f['lo']), (1, f['hi'])): wall[rows, 2*k+side, 0] = 1.; wsl[rows, 2*k+side, 0] = 1.; tau[rows, 2*k+side, 0] = 2.**lev[rows]
        dev = dict(nbi=jnp.asarray(nbi.reshape(Lp, 12)), invh=jnp.asarray(invh), tf=jnp.asarray(np.stack([wall, wsl, tau], 1)))
        return dict(Lp=Lp, dev=dev, nbi=dev['nbi'], wall=dev['tf'][:, 0], wsl=dev['tf'][:, 1], tau=dev['tf'][:, 2], invh=dev['invh'], np=dict(nbi=nbi, wall=wall, wsl=wsl, tau=tau))

    def pack(self, st):
        if st.get('tab') is None: st['tab'] = self.tables(st['lev'], st['idx'])
        tb = st['tab']; L = len(st['lev']); Lp = tb['Lp']; K = self.K; act = np.flatnonzero(st['isd']); na = dbucket(len(act), self.pad == 'fine')
        a = np.full(na, Lp-1, np.int32); a[:len(act)] = act; th = np.zeros((na, K+2)); th[:, K+1] = 1.; th[:len(act)] = st['th'][act]
        v = np.zeros(na); v[:len(act)] = 1.; cd = np.full(na, float(self.cf(self.dlo))); cd[:len(act)] = self.cf(st['lev'][act])
        Cp = np.zeros((Lp, self.q, self.q)); Cp[:L] = st['Cp']; Cp[act] = 0.; pm = np.zeros(Lp); pm[:L] = ~st['isd']
        m = dict(act=jnp.asarray(a), valid=jnp.asarray(v), cd=jnp.asarray(cd), pm=jnp.asarray(pm), invh=tb['invh'], nbi=tb['nbi'], wall=tb['wall'], wsl=tb['wsl'], tau=tb['tau'])
        return jnp.asarray(th), jnp.asarray(Cp), m, act, (Lp, na)

    def pack_fast(self, st):
        if st.get('tab') is None: st['tab'] = self.tables(st['lev'], st['idx'])
        tb = st['tab']; L = len(st['lev']); Lp = tb['Lp']; K = self.K; act = np.flatnonzero(st['isd']); na = dbucket(len(act), self.pad == 'fine'); n = len(act)
        a = np.full(na, Lp-1, np.int32); a[:n] = act; decf = np.zeros((na, K+4)); decf[:, K+3] = 1.; decf[:n, 0] = 1.; decf[:, 1] = float(self.cf(self.dlo)); decf[:n, 1] = self.cf(st['lev'][act]); decf[:n, 2:] = st['th'][act]
        leaff = np.zeros((Lp, 1+self.q**2)); leaff[:L, 0] = ~st['isd']; leaff[:L, 1:] = st['Cp'].reshape(L, -1); leaff[act, 1:] = 0.
        return decf, leaff, a, tb['dev'], act, (Lp, na)

    def indicators(self, st, pk, act):
        """Unpack the indicator array of step_sense into per-leaf arrays (same content as measure)."""
        lev = st['lev']; L = len(lev); Lp = st['tab']['Lp']; n = len(act); na = (len(pk)-Lp-1)//(self.q**2+3); q2 = self.q**2
        top = pk[:Lp]; umax = max(float(pk[Lp]), 1e-300); o = Lp+1; low = pk[o:o+na*q2].reshape(na, self.q, self.q); o += na*q2; hi, rn, res = pk[o:o+na], pk[o+na:o+2*na], pk[o+2*na:o+3*na]
        return self._indic(lev, act, top[:L], umax, low[:n], hi[:n], rn[:n], res[:n])

    def _indic(self, lev, act, top, umax, low, hi, rn, res):
        L = len(lev); w = 2.**(-(lev-self.pivot)*self.wexp); h = 2.**-lev
        S = dict(umax=umax, ind=top/umax*w, hi=np.zeros(L), res=np.zeros(L), rn=np.zeros(L), eta=np.zeros(L), low=np.zeros((L, self.q, self.q)))
        S['hi'][act] = hi/umax*w[act]; S['res'][act] = res; S['rn'][act] = rn; S['low'][act] = low
        S['eta'][act] = res*rn*h[act]/umax**2*w[act]                      # out-of-tangent rate x crossing time, as a share of the L2 norm
        return S

    def unpack(self, st, th, Cp, act):
        L = len(st['lev']); st['Cp'] = np.array(Cp)[:L]; t = st['th'].copy(); t[act] = np.asarray(th)[:len(act)]; st['th'] = t; return st

    def measure(self, st):
        """Per-leaf indicators from the solver's own state."""
        th, Cp, m, act, key = self.pack(st); self.cache_misses['sense'].add(key); L = len(st['lev']); lev = st['lev']; n = len(act)
        top, umax, low, hi, rn, res = (np.asarray(o) for o in self.sense(th, Cp, m)); umax = max(float(umax), 1e-300)
        return self._indic(lev, act, top[:L], umax, low[:n], hi[:n], rn[:n], res[:n])

    def new_state(self, lev, idx, Cp=None):
        L = len(lev); th = np.zeros((L, self.K+2)); th[:, self.K+1] = 1.
        return dict(lev=lev, idx=idx, isd=np.zeros(L, bool), Cp=np.zeros((L, self.q, self.q)) if Cp is None else Cp, th=th, born=np.full(L, -10**6), tab=None)

    # ------------------------------------------------------------------ transfers
    def split_decoder(self, th, lev):
        """Decoder leaves -> degree-3 coefficients of their 4 children (L2 projection with nq Gauss nodes per child axis),
        mean coefficients corrected so the four child integrals add up to the parent's quadrature integral. Returns (n, 2, 2, q, q) and the non-polynomial part per child."""
        n = len(th); pts = np.concatenate([(np.asarray([cx, cy])[None]+self.vp)/2 for cx in (0, 1) for cy in (0, 1)]); nq = self.nq
        U = self.dec_eval(th, lev, pts).reshape(n, 2, 2, nq, nq); W = self.vw_np.reshape(nq, nq)
        Cc = np.einsum('xa,ncdxy,yb->ncdab', self.B0, U*W, self.B0); rec = np.einsum('xa,ncdab,yb->ncdxy', self.B0, Cc, self.B0)
        hi = np.sqrt((W*(U-rec)**2).sum((3, 4))); Cc[:, :, :, 0, 0] += (self.qmean(th, lev)-Cc[:, :, :, 0, 0].mean((1, 2)))[:, None, None]
        return Cc, hi

    def regrid(self, st, refine, coarsen, S=None, prefit=None, nchk=0, umax=1., allow_dec_children=True):
        """Apply T.regrid and move the state. prefit: {parent key: theta} for sibling groups whose merge into a decoder parent was validated.
        Returns the new state and whether the tree changed."""
        lev, idx, isd = st['lev'], st['idx'], st['isd']; nl, ni, kind, src = T.regrid(lev, idx, refine, coarsen)
        if len(nl) == len(lev) and (kind == 0).all(): return st, False
        if S is None: S = self.measure(st) if isd.any() else dict(low=np.zeros_like(st['Cp']))
        low = S['low'].copy(); dsrc = np.unique(src[kind == 2].ravel()) if (kind == 2).any() else np.zeros(0, np.int64); dsrc = dsrc[isd[dsrc]]
        if len(dsrc): low[dsrc, 0, 0] = self.qmean(st['th'][dsrc], lev[dsrc])                    # decoder children of a merge: exact mean
        Cview = np.where(isd[:, None, None], low, st['Cp']); Cn = dg.transfer(self.ref3, 2, Cview[:, None], kind, src, ni)[:, 0]
        new = self.new_state(nl, ni, Cn); k0 = kind == 0; s0 = src[:, 0]
        new['isd'][k0] = isd[s0[k0]]; new['th'][k0] = st['th'][s0[k0]]; new['Cp'][k0] = st['Cp'][s0[k0]]; new['born'][k0] = st['born'][s0[k0]]; new['born'][~k0] = nchk
        # children of decoder leaves
        ch = np.flatnonzero((kind == 1) & isd[s0])
        if len(ch):
            par = np.unique(s0[ch]); Cc, hi = self.split_decoder(st['th'][par], lev[par]); pos = np.searchsorted(par, s0[ch]); cx, cy = ni[ch, 0] & 1, ni[ch, 1] & 1
            new['Cp'][ch] = Cc[pos, cx, cy]; w = 2.**(-(nl[ch]-self.pivot)*self.wexp)
            mk = (hi[pos, cx, cy]/umax*w >= self.tol_dn) & (nl[ch] <= self.dsplit_max) & allow_dec_children       # children that keep a decoder: latent fit of the parent's field on the child
            if mk.any():
                rows = ch[mk]; pp = np.unique(s0[rows]); mp = {int(l): self.mfit(l) for l in np.unique(lev[pp])}; pixp = {}
                for l, m in mp.items():
                    sel = pp[lev[pp] == l]
                    for r_, P in zip(sel, self.dec_eval(st['th'][sel], lev[sel], self.grid(m), single=bool(self.render32)).reshape(-1, m, m)): pixp[int(r_)] = P
                pix = []
                for r_ in rows:
                    P = pixp[int(s0[r_])]; h = P.shape[0]//2; a, b = int(ni[r_, 0] & 1), int(ni[r_, 1] & 1); pix.append(P[a*h:(a+1)*h, b*h:(b+1)*h])
                t0 = time.perf_counter(); th, _ = self.fit(pix, nl[rows], new['Cp'][rows, 0, 0]); self.t_fit += time.perf_counter()-t0; self.n_fit += len(rows)
                new['th'][rows] = th; new['isd'][rows] = True; new['Cp'][rows] = 0.
        # validated decoder parents
        if prefit:
            kk = T.key(nl, ni)
            for r_ in np.flatnonzero(kind == 2):
                if int(kk[r_]) in prefit: new['th'][r_] = prefit[int(kk[r_])]; new['isd'][r_] = True; new['Cp'][r_] = 0.
        return new, True

    def to_decoder(self, st, rows, switch=True, pix=None):
        """Switch polynomial leaves to decoder leaves of the same size (latent fit, mean kept)."""
        rows = np.asarray(rows)
        if not len(rows): return st, np.zeros(0)
        t0 = time.perf_counter(); pix = self.leaf_pixels(st, rows) if pix is None else pix; th, err = self.fit(pix, st['lev'][rows], st['Cp'][rows, 0, 0], switch)
        st['th'][rows] = th; st['isd'][rows] = True; st['Cp'][rows] = 0.; self.t_fit += time.perf_counter()-t0; self.n_fit += len(rows); return st, err

    def _front_buffer(self, lev, idx, front, split, protect):
        """Leaves coarser than a neighbouring front leaf are split when they could not become decoder leaves themselves; nothing next to a front merges."""
        if not front.any(): return split, protect
        look = T.Index(lev, idx); off = np.asarray([(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)], dtype=np.int64)
        fl, fi = lev[front], idx[front]; nb = (fi[:, None, :]+off[None]).reshape(-1, 2); ll = np.repeat(fl, 9); ok = ((nb >= 0) & (nb < (1 << ll)[:, None])).all(1); nb, ll = nb[ok], ll[ok]
        f = look.find(ll, nb); protect[f[f >= 0]] = True
        s = ll >= 1; f = look.find(ll[s]-1, nb[s] >> 1); f = f[f >= 0]; protect[f] = True
        split[f[(lev[f] < self.dlo) | (lev[f] >= self.dhi)]] = True
        return split & (lev < self.lmax), protect

    def adapt(self, st, nchk, S=None):
        t0 = time.perf_counter(); S = self.measure(st) if S is None else S; self.t_sense += time.perf_counter()-t0
        lev, idx, isd = st['lev'], st['idx'], st['isd']; L = len(lev); umax = S['umax']; age = nchk-st['born']; inr = (lev >= self.dlo) & (lev <= self.dhi)
        fire = ~isd & (S['ind'] > self.tol_up); up = fire & inr
        split = (fire & ~inr & (lev < self.lmax)) | (isd & (S['eta'] > self.tol_split*self.split_growth**(lev-self.dlo)) & (age >= self.dwell) & (lev < min(self.lmax, self.dsplit_max))) | (lev < self.lmin)
        dn = isd & (S['hi'] < self.tol_dn) & (age >= self.dwell) & ~split
        t1 = time.perf_counter()
        split, protect = self._front_buffer(lev, idx, isd | fire, split, np.zeros(L, bool))
        coarsen = ~isd & (S['ind'] < self.coarsen*self.tol_up) & (lev > self.lmin) & ~protect & ~split & ~up
        self.t_regrid += time.perf_counter()-t1
        # sibling groups that a single decoder leaf could replace: screened by eta, validated by a latent fit of the union
        prefit = {}
        if self.tol_merge > 0 and isd.any():
            calm = np.where(isd, (S['eta'] < self.merge_screen*self.tol_split) & ~dn, S['ind'] < self.tol_up) & (age >= self.dwell) & ~split & ~up & (lev-1 >= self.dlo)
            pk = T.key(lev-1, idx >> 1); uk, inv, cnt = np.unique(pk, return_inverse=True, return_counts=True)
            good = (cnt == 4) & (np.bincount(inv, weights=calm) == 4) & (np.bincount(inv, weights=isd) >= 1)
            good &= np.asarray([nchk-self.rejected.get(int(k), -10**6) >= self.cooldown*(2**(self.nrej.get(int(k), 1)-1) if self.cooldown_double else 1) for k in uk]); cand = np.flatnonzero(good)[:self.max_merge_fits]
            if len(cand):
                tf = time.perf_counter(); means = S['low'][:, 0, 0].copy(); means[~isd] = st['Cp'][~isd, 0, 0]; d_ = np.flatnonzero(isd & np.isin(inv, cand)); means[d_] = self.qmean(st['th'][d_], lev[d_])
                groups = [np.flatnonzero(inv == c) for c in cand]; pix = []; tm = []
                for g in groups:
                    P4 = self.leaf_pixels(st, g); h = P4[0].shape[0]; P = np.zeros((2*h, 2*h))
                    for r_, Pc in zip(g, P4): a, b = int(idx[r_, 0] & 1), int(idx[r_, 1] & 1); P[a*h:(a+1)*h, b*h:(b+1)*h] = Pc
                    pix.append(P); tm.append(means[g].mean())
                pl = np.asarray([lev[g[0]]-1 for g in groups]); wl = 2.**(-(pl-self.pivot)*self.wexp); th = np.zeros((len(pl), self.K+2)); ok = np.zeros(len(pl), bool); go = np.ones(len(pl), bool)
                if self.merge_pred > 0:                                  # inexpensive predictor: the encoder guess alone (no iterations) must already be within merge_pred x the tolerance
                    _, e0 = self.fit(pix, pl, np.asarray(tm), 'enc'); go = e0/umax*wl < self.merge_pred*self.tol_merge; self.n_merge_skip += int((~go).sum())
                if go.any():
                    gi = np.flatnonzero(go); tg, err = self.fit([pix[i_] for i_ in gi], pl[gi], np.asarray(tm)[gi]); th[gi] = tg; ok[gi] = err/umax*wl[gi] < self.tol_merge
                for c, g, t_, o in zip(cand, groups, th, ok):
                    if o: prefit[int(uk[c])] = t_; coarsen[g] = True
                    else: self.rejected[int(uk[c])] = nchk; self.nrej[int(uk[c])] = self.nrej.get(int(uk[c]), 0)+1
                self.t_fit += time.perf_counter()-tf; self.n_fit += int(go.sum()); self.n_merge_try += int(go.sum())
        # same-size switches
        if dn.any():
            st['Cp'][dn] = S['low'][dn]; st['Cp'][dn, 0, 0] = self.qmean(st['th'][dn], lev[dn]); st['isd'] = isd & ~dn; self.n_dn += int(dn.sum()); isd = st['isd']
        t1 = time.perf_counter(); changed = False
        if split.any() or coarsen.any():
            nsplit_d = int((split & isd).sum()); st2, changed = self.regrid(st, split, coarsen, S, prefit, nchk, umax)
            if changed:
                kk = T.key(st2['lev'], st2['idx']); keep = T.Index(st2['lev'], st2['idx']).find(lev[up], idx[up]); up_rows = keep[keep >= 0]
                self.n_split_d += nsplit_d; self.n_merge_d += int(sum(int(k) in prefit for k in kk[st2['isd']])) if prefit else 0; self.n_regrid += 1; st = st2
        if not changed: up_rows = np.flatnonzero(up)
        self.t_regrid += time.perf_counter()-t1
        if len(up_rows): st, _ = self.to_decoder(st, up_rows); st['born'][up_rows] = nchk; self.n_up += len(up_rows)
        return st, S

    # ------------------------------------------------------------------ initial state and time loop
    def initial(self, u0fn, u0pix):
        lev, idx = T.uniform(self.lmin, 2); umax = float(np.abs(u0pix).max()); forced = set(); done = {}; Nf = u0pix.shape[0]
        for _ in range(40):
            Cp = dg.project(self.ref3, 2, lev, idx, u0fn, 1)[:, 0]; top = np.sqrt((Cp**2*(np.indices((self.q, self.q)).max(0) == self.q-1)).sum((1, 2)))
            fire = top/umax*2.**(-(lev-self.pivot)*self.wexp) > self.tol_up; inr = (lev >= self.dlo) & (lev <= self.dhi); kk = T.key(lev, idx)
            split = (fire & ~inr & (lev < self.lmax)) | np.isin(kk, list(forced)) | (lev < self.lmin)
            split, _ = self._front_buffer(lev, idx, fire, split, np.zeros(len(lev), bool))
            if split.any(): lev, idx = T.regrid(lev, idx, split, np.zeros(len(lev), bool))[:2]; continue
            cand = np.flatnonzero(fire & inr & ~np.isin(kk, list(done)))
            if len(cand):
                pix = [u0pix[idx[r, 0]*(Nf >> lev[r]):(idx[r, 0]+1)*(Nf >> lev[r]), idx[r, 1]*(Nf >> lev[r]):(idx[r, 1]+1)*(Nf >> lev[r])] for r in cand]
                th, err = self.fit(pix, lev[cand], np.asarray([p.mean() for p in pix]), switch=(self.init_fit == 'switch')); self.n_fit += len(cand)
                bad = (err/umax*2.**(-(lev[cand]-self.pivot)*self.wexp) > self.tol_fit) & (lev[cand] < self.dsplit_max)
                for r, t_, b in zip(cand, th, bad):
                    if b: forced.add(int(kk[r]))
                    else: done[int(kk[r])] = t_
                if bad.any(): continue
            break
        st = self.new_state(lev, idx, Cp); kk = T.key(lev, idx)
        for r in np.flatnonzero(np.isin(kk, list(done))): st['th'][r] = done[int(kk[r])]; st['isd'][r] = True; st['Cp'][r] = 0.
        return st

    def timestep(self, st, umax):
        lev, isd = st['lev'], st['isd']; dt = np.inf; P2 = self.q**2
        if self.fixed_dt: return self.fixed_dt
        if (~isd).any():
            h = 2.**-lev[~isd].max(); dt = self.cfl*2.78/(1.2*P2*2*umax/h+2.1*self.nu*2*P2*P2/h**2*max(self.penalty, .5)**.5)
        if isd.any(): dt = min(dt, self.cdec*2.**-lev[isd].max()/max(umax, 1e-12))
        return dt

    def counts(self, st):
        lev, isd = st['lev'], st['isd']
        return dict(poly={int(l): int(((lev == l) & ~isd).sum()) for l in np.unique(lev[~isd])}, dec={int(l): int(((lev == l) & isd).sum()) for l in np.unique(lev[isd])})

    def reset_stats(self):
        self.t_fit = self.t_sense = self.t_regrid = self.t_loop = 0.; self.n_fit = self.n_up = self.n_dn = self.n_split_d = self.n_merge_d = self.n_merge_try = self.n_regrid = self.n_merge_skip = 0; self.rejected = {}; self.nrej = {}

    def run(self, u0fn, u0pix, outputs, adapt=True, log=None):
        t0 = time.perf_counter(); self.reset_stats(); new_shapes = 0; st = self.initial(u0fn, u0pix); t_init = time.perf_counter()-t0; self.t_fit = 0.
        copy = lambda s: {k: (v.copy() if isinstance(v, np.ndarray) else None) for k, v in s.items()}
        saved = [copy(st)]; hist = []; t = 0.; nchk = 0; ok = True; umax = self.measure(st)['umax']; diag = []
        for t_out in outputs:
            while t < t_out-1e-13 and ok:
                dt = self.timestep(st, umax); n = int(np.ceil((t_out-t)/dt-1e-9))
                if n <= self.check: dt = (t_out-t)/n
                else: n = self.check
                a = time.perf_counter(); decf, leaff, ai, tab, act, key = self.pack_fast(st)
                if key not in self.cache_misses['advance']: self.cache_misses['advance'].add(key); new_shapes += 1
                tn, Cn, pk = self.step_sense(decf, leaff, ai, tab, dt, n); st = self.unpack(st, tn, Cn, act); pk = np.asarray(pk); t += dt*n; self.t_loop += time.perf_counter()-a
                lev, isd = st['lev'], st['isd']; hist.append(dict(t=t, n=n, dt=dt, L=len(lev), nd=int(isd.sum()), unk=int(isd.sum()*(self.K+2)+(~isd).sum()*self.q**2), hmin=2.**-int(lev.max()), **self.counts(st)))
                if not (np.isfinite(st['th'][isd]).all() and np.isfinite(st['Cp']).all()): ok = False; break
                if adapt:
                    st, S = self.adapt(st, nchk, self.indicators(st, pk, act)); nchk += 1; umax = S['umax']
                    if log and S['eta'].any(): diag.append(dict(t=t, eta_max=float(S['eta'].max()), res_max=float(S['res'].max()), zmax=float(np.abs(st['th'][st['isd'], :self.K]).max()) if st['isd'].any() else 0.))
                if log and len(hist) % 10 == 0: print(log, 't', round(t, 4), 'dt', round(dt, 5), 'leaves', len(st['lev']), 'dec', int(st['isd'].sum()), self.counts(st), 'eta', round(float(S['eta'].max()), 5) if adapt else '', flush=True)
            if not ok: break
            t = t_out; saved.append(copy(st))
        wall = time.perf_counter()-t0; steps = sum(h['n'] for h in hist); wt = lambda k: float(sum(h[k]*h['n'] for h in hist)/max(steps, 1)); levels = sorted({l for h in hist for l in list(h['poly'])+list(h['dec'])})
        info = dict(ok=ok, wall=wall, init_seconds=t_init, loop_seconds=self.t_loop, fit_seconds=self.t_fit, sense_seconds=self.t_sense, regrid_seconds=self.t_regrid, steps=steps,
                    dt_min=min(h['dt'] for h in hist), dt_max=max(h['dt'] for h in hist), mean_unknowns=wt('unk'), max_unknowns=max(h['unk'] for h in hist), mean_leaves=wt('L'), max_leaves=max(h['L'] for h in hist),
                    mean_decoder_leaves=wt('nd'), max_decoder_leaves=max(h['nd'] for h in hist), smallest_leaf=min(h['hmin'] for h in hist),
                    mean_by_level={kind: {str(l): float(sum(h[kind].get(l, 0)*h['n'] for h in hist)/max(steps, 1)) for l in levels} for kind in ('poly', 'dec')},
                    max_by_level={kind: {str(l): max(h[kind].get(l, 0) for h in hist) for l in levels} for kind in ('poly', 'dec')},
                    to_decoder=self.n_up, to_polynomial=self.n_dn, decoder_splits=self.n_split_d, decoder_merges=self.n_merge_d, merge_fits_tried=self.n_merge_try, merge_fits_skipped=self.n_merge_skip, points_per_decoder_leaf=self.points_per_decoder_leaf, tree_changes=self.n_regrid, fits=self.n_fit,
                    new_advance_shapes=new_shapes, kernels={k: len(v) for k, v in self.cache_misses.items()})
        self.diag = diag
        return saved, info
