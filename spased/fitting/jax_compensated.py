"""Compensated collective moves: the feature-preserving map (experimental).

Prototype of map B in ``todo/new_plan.md`` (draft 3, after the exactness review
summarised there under "Exactness notes"). A *driver* moves (a free shared
parameter, a fixed direction in the shared bijection coordinates, or a spatial
field times a pattern) and *followers* are solved for so that fixed feature
combinations of the pre-PSF model fluxes stay constant:

- per pixel, ``k_p`` follower directions ``U_p`` (edge-damped coordinates z of
  the pixel's other parameters) keep the damped features
  ``P_p log f_p + Lambda_p c_p`` fixed, where ``c_p`` are the follower
  coordinates (``U_p`` is prior-whitened, so ``Lambda_p = damping / beta`` is
  the prior-level curvature on the scale of ``P_p J_p``): followers compensate
  fully where the data dominate and partly where the prior does, and the pixel
  block ``P_p J_p + Lambda_p`` stays invertible when a weak direction's data
  response fades (``damping = 0``: plain feature preservation);
- optionally (the border), ``m`` stiff shared directions ``U_s`` (bijection
  coordinates u) keep the global linear-flux features
  ``G = sum_p V_p f_p / sigma`` fixed (damped the same way: ``G + damp_s c_s``).

Chart per menu entry: ``q = (d, c, a)`` (driver, follower coefficients,
unchanged complement); one link is ``(d, c, a) -> (d + h, c', a)``. For exact
roots the log-Jacobian is ``log|det M(q)| - log|det M(q')|`` with
``M = dC/dc`` (pixel blocks and the Schur complement of the border), so orbit
weights are ``rho_beta(q) / |det M(q)|`` with ``rho_beta`` the tempered
physical density times the chart's coordinate factors (untempered). The
numerical map (finite Newton/chord solves) is exact only to the extent its
measured errors allow: ``solver_logdet_*`` compare the endpoint formula with
autodiff through the actual solver (the numerical error contract).

Settings (follower subspaces, feature rows, shared split, step sizes) are fitted
from several states per temperature and frozen; the solves always run at the
current state. Everything is derived from the model, the data and the priors;
nothing is keyed to a named parameter.

Not used by the samplers yet: F2 prototype (see ``todo/new_plan.md``).
"""

import time
import types

import numpy as np
import jax
import jax.numpy as jnp

from ..utils.jax_dtype import float_dtype as _float_dtype

__all__ = ["scene_context", "make_context", "make_kernels", "setup_feature_moves",
           "orbit_window_step", "edge_z", "edge_x", "edge_logh"]

LN10 = float(np.log(10.0))
_TINY_FLUX = 1e-37
_BIG = 1e30
_U_CLIP = 80.0


# ---------------------------------------------------------------------------
# coordinates
# ---------------------------------------------------------------------------

def edge_z(x, lo, hi, e):
    """Edge-damped coordinate: ``z = x`` farther than ``e`` from both bounds,
    logarithmic within ``e`` of a bound (C^1; maps the open box onto R)."""
    zl = lo + e + e * jnp.log(jnp.maximum(x - lo, 1e-30) / e)
    zh = hi - e - e * jnp.log(jnp.maximum(hi - x, 1e-30) / e)
    return jnp.where(x - lo < e, zl, jnp.where(hi - x < e, zh, x))


def edge_x(z, lo, hi, e):
    """Inverse of :func:`edge_z`."""
    xl = lo + e * jnp.exp(jnp.minimum((z - lo - e) / e, 0.0))
    xh = hi - e * jnp.exp(jnp.minimum((hi - e - z) / e, 0.0))
    return jnp.where(z < lo + e, xl, jnp.where(z > hi - e, xh, z))


def edge_logh(x, lo, hi, e):
    """``log dx/dz`` of the edge-damped coordinate."""
    return jnp.log(jnp.clip(jnp.minimum((x - lo) / e, (hi - x) / e), 1e-30, 1.0))


def _bij_u(x, lo, hi, fin):
    """Logit coordinate for doubly bounded entries, identity otherwise."""
    lo_s = jnp.where(fin, lo, 0.0)
    hi_s = jnp.where(fin, hi, 1.0)
    xs = jnp.where(fin, x, 0.5)
    u = jnp.log(jnp.maximum(xs - lo_s, 1e-37)) - jnp.log(jnp.maximum(hi_s - xs, 1e-37))
    return jnp.where(fin, jnp.clip(u, -_U_CLIP, _U_CLIP), x)


def _bij_x(u, lo, hi, fin):
    lo_s = jnp.where(fin, lo, 0.0)
    hi_s = jnp.where(fin, hi, 1.0)
    return jnp.where(fin, lo_s + (hi_s - lo_s) * jax.nn.sigmoid(u), u)


def _bij_logdxdu(u, lo, hi, fin):
    lo_s = jnp.where(fin, lo, 0.0)
    hi_s = jnp.where(fin, hi, 1.0)
    uc = jnp.clip(u, -_U_CLIP, _U_CLIP)
    return jnp.where(fin, jnp.log(hi_s - lo_s) + jax.nn.log_sigmoid(uc)
                     + jax.nn.log_sigmoid(-uc), 0.0)


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------

def scene_context(model, sps, physical, sqrt_w, eps=0.02, amplitude_names=()):
    """Context for a :class:`JaxSceneModel` (``prepare_obs`` already called).

    Parameters
    ----------
    physical : the ``.physical`` log-posterior of ``build_log_posterior_fn``
        (its ``log_prior`` and ``log_likelihood`` are used).
    sqrt_w : (n_pix, n_filters)
        Square root of each pixel's pre-PSF flux Fisher weight per band, through
        the band's PSF, resampling and mask (``amplitude_map["sqrt_w"]`` or
        ``sqrt(spatial_response(...))``).
    amplitude_names : spatial log10 amplitudes (followers of the explicit map A).
    """
    import dataclasses
    from ..models.jax_scene_model import _compute_filter_fluxes
    from ..models.amplitude_map import _EmulatorWithTables
    lay = model.layout
    cfm = model._combined_filter_matrix
    n_pix = int(lay.n_pix)
    emu = getattr(cfm, "emulator", None)
    conditional = emu is not None and any(t.get("conditional") for t in emu.terms)

    def projection(tables):
        return (cfm if tables is None
                else dataclasses.replace(cfm, emulator=_EmulatorWithTables(emu, tables)))

    def flux(theta, tables=None):
        return _compute_filter_fluxes(theta, sps, lay, projection(tables), n_pix=n_pix)

    def log_like(theta, tables=None):
        return physical.log_likelihood(theta, None if tables is None else projection(tables))

    def prepare(theta):
        """The emulator's conditional tables at ``theta``'s shared values."""
        return emu.conditional_tables(dict(lay.unpack(theta)), sps, cfm)

    lo, hi = (np.asarray(b, float) for b in lay.bounds())
    pbi, pb_layout = lay.pixel_blocks()
    shi, sh_layout = lay.shared_indices()
    name = lambda n, c: n if lay.spec(n).n == 1 else f"{n}[{c}]"
    return make_context(
        flux, physical.log_prior, log_like, lo, hi,
        np.asarray(lay.prior_scales(), float), pbi, shi, sqrt_w, eps=eps,
        prepare=prepare if conditional else None,
        fol_names=[name(n, c) for n, c in pb_layout],
        fol_fields=[n for n, _ in pb_layout],
        sh_names=[name(n, c) for n, c in sh_layout],
        amplitude_names=amplitude_names, grid_shape=tuple(lay.grid_shape))


def make_context(flux, log_prior, log_like, lo, hi, scale, pbi, shi, sqrt_w, eps=0.02,
                 fol_names=None, fol_fields=None, sh_names=None, amplitude_names=(),
                 grid_shape=None, prepare=None):
    """Context from plain functions (scene or toy).

    ``flux(theta) -> (n_pix, n_band)`` pre-PSF fluxes (> 0); ``pbi`` the
    ``(n_pix, n_fol)`` theta indices of each pixel's coordinates, ``shi`` the
    free shared indices. ``prepare(theta) -> tables``: work that depends only on
    the shared values (the emulator's conditional tables), reused by
    ``flux(theta, tables)`` and ``log_like(theta, tables)`` while the shared
    values stay fixed; None: ``flux`` and ``log_like`` take ``theta`` only.
    """
    if prepare is None:
        flux_t = lambda th, tables=None, f=flux: f(th)
        like_t = lambda th, tables=None, f=log_like: f(th)
    else:
        flux_t, like_t = flux, log_like
    pbi = np.asarray(pbi, np.int32)
    shi = np.asarray(shi, np.int32).reshape(-1)
    lo, hi, scale = (np.asarray(a, float) for a in (lo, hi, scale))
    n_pix, n_fol = pbi.shape
    flo, fhi, fsc = lo[pbi], hi[pbi], scale[pbi]
    fin_l, fin_h = np.isfinite(flo), np.isfinite(fhi)
    both = fin_l & fin_h
    width = 6.0 * fsc
    width[both] = (fhi - flo)[both]
    slo, shh = lo[shi], hi[shi]
    s_fin = np.isfinite(slo) & np.isfinite(shh)
    fol_fields = list(fol_fields) if fol_fields is not None else [f"f{j}" for j in range(n_fol)]
    amp_cols = tuple(j for j, f in enumerate(fol_fields) if f in set(amplitude_names))
    return dict(
        flux=lambda th: flux_t(th, None), log_prior=log_prior,
        log_like=lambda th: like_t(th, None), flux_t=flux_t, log_like_t=like_t, prepare=prepare,
        lo=lo, hi=hi, scale=scale, pbi=pbi, shi=shi,
        n_pix=int(n_pix), n_fol=int(n_fol), n_sh=int(shi.size),
        n_band=int(np.asarray(sqrt_w).shape[1]),
        sqrt_w=np.asarray(sqrt_w, float),
        fol_lo=np.where(fin_l, flo, -_BIG), fol_hi=np.where(fin_h, fhi, _BIG),
        fol_e=eps * width, fol_fin=fin_l & fin_h, fol_scale=fsc,
        sh_lo=np.where(s_fin, slo, 0.0), sh_hi=np.where(s_fin, shh, 1.0), sh_fin=s_fin,
        sh_scale=scale[shi],
        fol_names=list(fol_names) if fol_names is not None else list(fol_fields),
        fol_fields=fol_fields,
        sh_names=list(sh_names) if sh_names is not None else [f"s{i}" for i in range(shi.size)],
        amp_cols=amp_cols, grid_shape=grid_shape, eps=float(eps))


# ---------------------------------------------------------------------------
# kernels
# ---------------------------------------------------------------------------

def make_kernels(ctx):
    """Jitted kernels for one context.

    Specs are pytrees of arrays with fixed shapes: ``K = n_fol`` pixel slots
    and either ``M = max(n_sh, 1)`` shared slots (bordered specs,
    ``_spec(kern)``) or none (``_spec(kern, bordered=False)``). Every public
    function dispatches on the spec's shapes, so one compilation serves every
    menu entry of each kind. The unbordered build carries no shared-follower
    tangents or Schur-complement work, and evaluates the emulator's
    conditional tables once per solve (the shared values are fixed along it).
    """
    dt = _float_dtype()
    n_pix, n_fol, n_sh, n_band = ctx["n_pix"], ctx["n_fol"], ctx["n_sh"], ctx["n_band"]
    K, M_full = n_fol, max(n_sh, 1)
    pbi = jnp.asarray(ctx["pbi"])
    pbi_flat = pbi.reshape(-1)
    shi = jnp.asarray(ctx["shi"])
    flo, fhi, fe = (jnp.asarray(ctx[k], dt) for k in ("fol_lo", "fol_hi", "fol_e"))
    ffin = jnp.asarray(ctx["fol_fin"])
    slo, shh = jnp.asarray(ctx["sh_lo"], dt), jnp.asarray(ctx["sh_hi"], dt)
    sfin = jnp.asarray(ctx["sh_fin"])
    sqrt_w = jnp.asarray(ctx["sqrt_w"], dt)
    scale = jnp.asarray(ctx["scale"], dt)
    flux_t, like_t, prepare = ctx["flux_t"], ctx["log_like_t"], ctx.get("prepare")
    log_prior = ctx["log_prior"]
    amp_cols = ctx["amp_cols"]

    def theta_of(th0, h, cp, cs, sp):
        """State after driver step ``h`` and follower shifts ``(cp, cs)``."""
        x0 = th0[pbi]
        moved = jnp.any(sp["U"] != 0, axis=-1)
        dz = jnp.einsum("pfk,pk->pf", sp["U"], cp)
        x = jnp.where(moved, edge_x(edge_z(x0, flo, fhi, fe) + dz, flo, fhi, fe), x0)
        pat = sp["pattern"][:, None]
        drv = (sp["drv_col"][None, :] > 0) & (pat != 0)
        xd = _bij_x(_bij_u(x0, flo, fhi, ffin) + h * pat, flo, fhi, ffin)
        x = jnp.where(drv, xd, x)
        th = th0.at[pbi_flat].set(x.reshape(-1))
        if n_sh:
            xs0 = th0[shi]
            mv = (sp["e_sh"] != 0) | jnp.any(sp["Us"] != 0, axis=-1)
            us = _bij_u(xs0, slo, shh, sfin) + h * sp["e_sh"] + sp["Us"] @ cs
            th = th.at[shi].set(jnp.where(mv, _bij_x(us, slo, shh, sfin), xs0))
        return th

    def conditioning_A(fac, sp):
        """Pixel blocks: condition number after Jacobi scaling (diagonal to
        magnitude 1), so a wide but benign spread of curvatures between
        follower directions does not count."""
        act = sp["act"]
        Am = fac["A"] * act[:, :, None] * act[:, None, :]
        dg = jnp.sqrt(jnp.abs(jnp.diagonal(Am, axis1=1, axis2=2)))
        dg = jnp.where(act > 0, jnp.maximum(dg, 1e-30), 1.0)
        sv = jnp.linalg.svd(Am / (dg[:, :, None] * dg[:, None, :]), compute_uv=False)
        n_act = jnp.sum(act, axis=1).astype(jnp.int32)
        smin = jnp.take_along_axis(sv, jnp.maximum(n_act - 1, 0)[:, None], axis=1)[:, 0]
        return jnp.max(jnp.where(n_act > 0, sv[:, 0] / jnp.maximum(smin, 1e-37), 1.0))

    def inside_moved(th1, th0):
        x1, x0 = th1[pbi], th0[pbi]
        ok = jnp.all(jnp.where(x1 != x0, (x1 > flo) & (x1 < fhi), True))
        if n_sh:
            s1, s0 = th1[shi], th0[shi]
            ok = ok & jnp.all(jnp.where(s1 != s0, ~sfin | ((s1 > slo) & (s1 < shh)), True))
        return ok

    def coord_logfactor(th, sp):
        x = th[pbi]
        zc = (1.0 - sp["drv_col"])[None, :]
        out = jnp.sum(edge_logh(x, flo, fhi, fe) * zc)
        drv = (sp["drv_col"][None, :] > 0) & (sp["pattern"][:, None] != 0)
        out = out + jnp.sum(jnp.where(drv, _bij_logdxdu(_bij_u(x, flo, fhi, ffin), flo, fhi, ffin), 0.0))
        if n_sh:
            out = out + jnp.sum(_bij_logdxdu(_bij_u(th[shi], slo, shh, sfin), slo, shh, sfin))
        return out

    def log_parts(th, sp, tables=None):
        """(log prior, log likelihood, chart coordinate factor); ``tables``: the
        emulator's conditional tables at ``th``'s shared values, if at hand."""
        return log_prior(th), like_t(th, tables), coord_logfactor(th, sp)

    def build(M):
        """The kernels for specs with ``M`` shared-follower slots."""
        bordered = M > 0
        eyeK = jnp.eye(K, dtype=dt)
        TP = jnp.concatenate([jnp.broadcast_to(eyeK[:, None, :], (K, n_pix, K)),
                              jnp.zeros((M, n_pix, K), dt)])
        TS = jnp.concatenate([jnp.zeros((K, M), dt), jnp.eye(M, dtype=dt)])
        zp, zs = jnp.zeros((n_pix, K), dt), jnp.zeros((M,), dt)

        def tables_at(th):
            # with shared followers the shared values move inside a solve
            return None if (bordered or prepare is None) else prepare(th)

        def lflux(th, tb):
            return jnp.log(jnp.maximum(flux_t(th, tb), _TINY_FLUX))

        def factors(th0, h, cp, cs, sp, tb):
            """Feature Jacobian blocks at ``theta_of(th0, h, cp, cs)``."""
            fn = lambda a, b: lflux(theta_of(th0, h, a, b, sp), tb)
            if bordered:
                prim, out = jax.vmap(lambda a, b: jax.jvp(fn, (cp, cs), (a, b)))(TP, TS)
            else:
                prim, out = jax.vmap(lambda a: jax.jvp(lambda c: fn(c, cs), (cp,), (a,)))(TP)
            l = prim[0]
            Jp = jnp.moveaxis(out[:K], 0, -1)                  # (n_pix, n_band, K)
            fh = sqrt_w * jnp.exp(l)
            A = (jnp.einsum("pkb,pbj->pkj", sp["P"], Jp)
                 + jax.vmap(jnp.diag)(sp["damp"] * sp["act"] + 1.0 - sp["act"]))
            Ainv = jnp.linalg.inv(A)
            fac = dict(l=l, fh=fh, Jp=Jp, A=A, Ainv=Ainv, tables=tb)
            logdet = jnp.sum(jnp.linalg.slogdet(A)[1])
            if bordered:
                Js = jnp.moveaxis(out[K:], 0, -1)              # (n_pix, n_band, M)
                AinvB = Ainv @ jnp.einsum("pkb,pbm->pkm", sp["P"], Js)
                # compensated response per pixel first, then the sum over pixels
                comp = Js - jnp.einsum("pbk,pkm->pbm", Jp, AinvB)
                S = (jnp.einsum("pmb,pbn->mn", sp["V"], fh[..., None] * comp)
                     + jnp.diag(sp["damp_s"] * sp["act_s"] + 1.0 - sp["act_s"]))
                Cb = jnp.einsum("pmb,pbk->pmk", sp["V"], fh[..., None] * Jp)
                logdet = logdet + jnp.linalg.slogdet(S)[1]
                fac.update(Js=Js, S=S, AinvB=AinvB, Cb=Cb, Sinv=jnp.linalg.inv(S), comp=comp)
            fac["logdet"] = logdet
            return fac

        fac_keys = (("l", "fh", "Jp", "A", "Ainv", "tables", "logdet")
                    + (("Js", "S", "AinvB", "Cb", "Sinv", "comp") if bordered else ()))

        def conditioning(fac, sp):
            """(pixel condition number, smallest border singular value)."""
            if not bordered:
                return conditioning_A(fac, sp), jnp.asarray(jnp.inf, dt)
            a_s = sp["act_s"]
            svS = jnp.linalg.svd(fac["S"] * a_s[:, None] * a_s[None, :], compute_uv=False)
            m_act = jnp.sum(a_s).astype(jnp.int32)
            return (conditioning_A(fac, sp),
                    jnp.where(m_act > 0, svS[jnp.maximum(m_act - 1, 0)], jnp.inf))

        def residual_from(l, fh, l0, fh0, cp, cs, sp):
            Rp = (jnp.einsum("pkb,pb->pk", sp["P"], l - l0)
                  + (sp["damp"] * sp["act"] + 1.0 - sp["act"]) * cp)
            if not bordered:
                return Rp, zs
            RG = (jnp.einsum("pmb,pb->m", sp["V"], fh - fh0)
                  + (sp["damp_s"] * sp["act_s"] + 1.0 - sp["act_s"]) * cs)
            return Rp, RG

        def residual(th0, l0, fh0, h, cp, cs, sp, tb):
            l = lflux(theta_of(th0, h, cp, cs, sp), tb)
            return residual_from(l, sqrt_w * jnp.exp(l), l0, fh0, cp, cs, sp)

        def update(fac, Rp, RG, cp, cs):
            AinvR = jnp.einsum("pkj,pj->pk", fac["Ainv"], Rp)
            if not bordered:
                return cp - AinvR, cs, jnp.max(jnp.abs(AinvR))
            ds = fac["Sinv"] @ (-RG + jnp.einsum("pmk,pk->m", fac["Cb"], AinvR))
            dp = -(AinvR + jnp.einsum("pkm,m->pk", fac["AinvB"], ds))
            return cp + dp, cs + ds, jnp.maximum(jnp.max(jnp.abs(dp)), jnp.max(jnp.abs(ds)))

        def solve(th0, fac0, h, sp, n_newton, n_chord):
            """Fixed schedule: one step with the start's exact Jacobian (linear
            predictor), ``n_newton - 1`` Newton steps, ``n_chord`` chord steps.
            Returns ``(cp, cs, last update, tables at the end's shared values)``."""
            l0, fh0 = fac0["l"], fac0["fh"]
            tb = tables_at(theta_of(th0, h, zp, zs, sp))
            cp, cs, d = update(fac0, *residual(th0, l0, fh0, h, zp, zs, sp, tb), zp, zs)

            def newton(i, c):
                cp, cs, d, _ = c
                fac = factors(th0, h, cp, cs, sp, tb)
                # the fresh factors carry the flux at this point
                cp, cs, d = update(fac, *residual_from(fac["l"], fac["fh"], l0, fh0, cp, cs, sp),
                                   cp, cs)
                return cp, cs, d, fac

            fac_init = {k: fac0[k] for k in fac_keys}
            cp, cs, d, fac = jax.lax.fori_loop(0, n_newton - 1, newton, (cp, cs, d, fac_init))
            cp, cs, d = jax.lax.fori_loop(
                0, n_chord,
                lambda i, c: update(fac, *residual(th0, l0, fh0, h, c[0], c[1], sp, tb), c[0], c[1]),
                (cp, cs, d))
            return cp, cs, d, tb

        def factors_at(th, sp):
            """Factors at ``th`` with their conditioning (carried along links)."""
            fac = factors(th, 0.0, zp, zs, sp, tables_at(th))
            cA, sS = conditioning(fac, sp)
            return dict(fac, condA=cA, sminS=sS)

        def link(th0, fac0, h, sp, n_newton, n_chord, tol):
            """One link ``th0 -> th1`` with its reverse check. ``ok`` depends on
            the pair only: both solves converge, the reverse solve returns
            ``th0``, followers stay inside, and conditioning holds at both ends.
            ``fac0`` from :func:`factors_at` or a previous link."""
            cp, cs, d, tb1 = solve(th0, fac0, h, sp, n_newton, n_chord)
            th1 = theta_of(th0, h, cp, cs, sp)
            fac1 = factors(th1, 0.0, zp, zs, sp, tb1)
            bp, bs, db, _ = solve(th1, fac1, -h, sp, n_newton, n_chord)
            rt = jnp.max(jnp.abs(theta_of(th1, -h, bp, bs, sp) - th0) / scale)
            cA0, sS0 = fac0["condA"], fac0["sminS"]
            cA1, sS1 = conditioning(fac1, sp)
            fac1 = dict(fac1, condA=cA1, sminS=sS1)
            ins = inside_moved(th1, th0)
            fin = (jnp.isfinite(fac1["logdet"]) & jnp.all(jnp.isfinite(th1))
                   & jnp.isfinite(d) & jnp.isfinite(db) & jnp.isfinite(rt))
            conv = (d < tol["c"]) & (db < tol["c"])
            cond = (jnp.maximum(cA0, cA1) < tol["cond"]) & (jnp.minimum(sS0, sS1) > sp["s_floor"])
            ok = fin & ins & conv & (rt < tol["rt"]) & cond
            info = dict(d=d, db=db, rt=rt, condA=jnp.maximum(cA0, cA1),
                        sminS=jnp.minimum(sS0, sS1), inside=ins, finite=fin)
            return th1, fac1, ok, info

        def frozen_point(th0, h, sp):
            return theta_of(th0, h, zp, zs, sp)

        def A_point(th0, h, sp, Uhat, pin):
            """Map A: amplitude followers shift by pin * [ln g(phi) - ln g(phi')] / ln 10
            in z (explicit, unit Jacobian in z; continuous family)."""
            thd = theta_of(th0, h, zp, zs, sp)
            x0, x = th0[pbi], thd[pbi]
            for k, col in enumerate(amp_cols):
                lg0 = jnp.log(jnp.maximum(jnp.sum(Uhat * unit_flux(th0, k), axis=1), 1e-35))
                lg1 = jnp.log(jnp.maximum(jnp.sum(Uhat * unit_flux(thd, k), axis=1), 1e-35))
                l_, h_, e_ = flo[:, col], fhi[:, col], fe[:, col]
                xk = edge_x(edge_z(x0[:, col], l_, h_, e_) + pin[k] * (lg0 - lg1) / LN10, l_, h_, e_)
                x = x.at[:, col].set(xk)
            return thd.at[pbi_flat].set(x.reshape(-1))

        def theta_tangents(th, sp, dc, es):
            """theta-tangents of (cp, cs) -> theta_of(th, 0, cp, cs): (n_t, ndim)."""
            f = lambda a, b: theta_of(th, 0.0, a, b, sp)
            return jax.vmap(lambda a, b: jax.jvp(f, (zp, zs), (a, b))[1])(dc, es)

        # --- numerical error contract -------------------------------------------
        def _phi(th0, h, sp, n_newton, n_chord):
            def phi(cp_in, cs_in):
                th_in = theta_of(th0, 0.0, cp_in, cs_in, sp)
                fac = factors(th_in, 0.0, zp, zs, sp, tables_at(th_in))
                cp, cs, _, _ = solve(th_in, fac, h, sp, n_newton, n_chord)
                return cp_in + cp, cs_in + cs
            return phi

        def _formula(th0, h, sp, n_newton, n_chord):
            fac0 = factors(th0, 0.0, zp, zs, sp, tables_at(th0))
            cp, cs, _, tb1 = solve(th0, fac0, h, sp, n_newton, n_chord)
            fac1 = factors(theta_of(th0, h, cp, cs, sp), 0.0, zp, zs, sp, tb1)
            return fac0["logdet"] - fac1["logdet"]

        def solver_logdet_pixel(th0, h, sp, n_newton, n_chord):
            """Exact log|det| of the implemented map over all pixels, valid
            without the border (pixels independent): K jvps through the actual
            solver. Returns (through-solver, endpoint formula)."""
            phi = _phi(th0, h, sp, n_newton, n_chord)

            def col(j):
                t = jnp.broadcast_to(jax.nn.one_hot(j, K, dtype=dt), (n_pix, K))
                return jax.jvp(lambda a: phi(a, zs)[0], (zp,), (t,))[1]

            Jm = jnp.transpose(jax.lax.map(col, jnp.arange(K)), (1, 2, 0))   # (p, out i, in j)
            return jnp.sum(jnp.linalg.slogdet(Jm)[1]), _formula(th0, h, sp, n_newton, n_chord)

        def solver_logdet_dense(th0, h, sp, n_newton, n_chord, pix):
            """Dense log|det| of the implemented map on a spec whose active
            pixels are ``pix`` (all others inactive), border included."""
            n_sub = pix.shape[0]
            phi = _phi(th0, h, sp, n_newton, n_chord)

            def phi_vec(v):
                cp_in = zp.at[pix].set(v[:n_sub * K].reshape(n_sub, K))
                a, b = phi(cp_in, v[n_sub * K:])
                return jnp.concatenate([a[pix].reshape(-1), b])

            D = n_sub * K + M
            cols = jax.lax.map(lambda t: jax.jvp(phi_vec, (jnp.zeros(D, dt),), (t,))[1],
                               jnp.eye(D, dtype=dt))
            return jnp.linalg.slogdet(cols.T)[1], _formula(th0, h, sp, n_newton, n_chord)

        def solve_safeguarded(th0, h, sp, n_cont, n_iter):
            """Diagnostic only (not used by links): the unbordered forward solve
            by continuation over ``n_cont`` driver substeps, each with
            ``n_iter`` Newton steps and per-pixel backtracking (step halved up
            to 20 times until the pixel's residual norm decreases). Pixels are
            independent here, so one pixel's trouble does not shrink another's
            steps. Returns ``(theta, residual norm per pixel, smallest accepted
            step fraction per pixel)``; a fraction of 0 means no decrease was
            found at some iteration."""
            if bordered:
                raise NotImplementedError("solve_safeguarded: unbordered specs only")
            l0 = factors(th0, 0.0, zp, zs, sp, tables_at(th0))["l"]
            dmp = sp["damp"] * sp["act"] + 1.0 - sp["act"]

            def resid(t, cp, tb):
                l = lflux(theta_of(th0, t, cp, zs, sp), tb)
                return jnp.einsum("pkb,pb->pk", sp["P"], l - l0) + dmp * cp

            def substep(i, c):
                cp, lam_min = c
                t = h * (i + 1.0) / n_cont
                tb = tables_at(theta_of(th0, t, zp, zs, sp))

                def newton(j, c2):
                    cp, lam_min = c2
                    fac = factors(th0, t, cp, zs, sp, tb)
                    r = resid(t, cp, tb)
                    dc = -jnp.einsum("pkj,pj->pk", fac["Ainv"], r)
                    n0 = jnp.sum(r * r, axis=1)

                    def halve(k, c3):
                        lam, done = c3
                        rn = resid(t, cp + lam[:, None] * dc, tb)
                        ok = ((jnp.sum(rn * rn, axis=1) <= (1.0 - 1e-4 * lam) * n0 + 1e-30)
                              & jnp.all(jnp.isfinite(rn), axis=1))
                        done = done | ok
                        return jnp.where(done, lam, 0.5 * lam), done

                    lam, done = jax.lax.fori_loop(0, 20, halve,
                                                  (jnp.ones((n_pix,), dt), jnp.zeros((n_pix,), bool)))
                    lam = jnp.where(done, lam, 0.0)
                    return cp + lam[:, None] * dc, jnp.minimum(lam_min, lam)

                return jax.lax.fori_loop(0, n_iter, newton, (cp, lam_min))

            cp, lam_min = jax.lax.fori_loop(0, n_cont, substep, (zp, jnp.ones((n_pix,), dt)))
            r = resid(h, cp, tables_at(theta_of(th0, h, zp, zs, sp)))
            return theta_of(th0, h, cp, zs, sp), jnp.sqrt(jnp.sum(r * r, axis=1)), lam_min

        return dict(factors_at=factors_at, link=link, frozen_point=frozen_point,
                    A_point=A_point, theta_tangents=theta_tangents,
                    solver_logdet_pixel=solver_logdet_pixel,
                    solver_logdet_dense=solver_logdet_dense,
                    solve_safeguarded=solve_safeguarded)

    builds = {M_full: build(M_full), 0: build(0)}

    def dispatch(name):
        """Public function ``name``: the build matching the spec's border width."""
        def f(*args):
            sp = next(a for a in args if isinstance(a, dict) and "V" in a)
            return builds[int(sp["V"].shape[1])][name](*args)
        return f

    # --- explicit maps: frozen and A -------------------------------------------
    def unit_flux(th, k):
        x = th[pbi]
        for i, col in enumerate(amp_cols):
            x = x.at[:, col].set(0.0 if i == k else -30.0)
        return flux_t(th.at[pbi_flat].set(x.reshape(-1)), None)

    # --- setup helpers ---------------------------------------------------------
    def prior_rowsums(th):
        """-(d^2 log prior) times the indicator of each column: (n_pix, n_fol)."""
        g = jax.grad(log_prior)

        def col(j):
            idx = jnp.take(pbi, j, axis=1)
            t = jnp.zeros_like(th).at[idx].set(1.0)
            return -jax.jvp(g, (th,), (t,))[1][idx]

        return jnp.moveaxis(jax.lax.map(col, jnp.arange(n_fol)), 0, 1)

    if ctx.get("grid_shape"):
        nyx = tuple(ctx["grid_shape"])
        rr, cc = np.divmod(np.arange(n_pix), nyx[1])
        color = jnp.asarray((rr % 3) * 3 + cc % 3)
    else:
        color = jnp.asarray(np.arange(n_pix) % 9)

    def prior_diag(th):
        """-(d^2 log prior / dx_i^2) per pixel and column: (n_pix, n_fol), exact for
        spatial couplings within 2 pixels (9-colouring: same-colour pixels are
        at least 3 apart)."""
        g = jax.grad(log_prior)

        def one(jc):
            j, c = jc // 9, jc % 9
            idx = jnp.take(pbi, j, axis=1)
            sel = color == c
            t = jnp.zeros_like(th).at[idx].set(sel.astype(th.dtype))
            return jnp.where(sel, -jax.jvp(g, (th,), (t,))[1][idx], 0.0)

        out = jax.lax.map(one, jnp.arange(n_fol * 9)).reshape(n_fol, 9, n_pix).sum(1)
        return jnp.moveaxis(out, 0, 1)

    def prior_curv_along(th, T):
        g = jax.grad(log_prior)
        HT = jax.vmap(lambda t: jax.jvp(g, (th,), (t,))[1])(T)
        Hm = -T @ HT.T
        return 0.5 * (Hm + Hm.T)

    def shared_prior_diag(th):
        if not n_sh:
            return jnp.zeros((0,), dt), jnp.zeros((0,), dt)
        g = jax.grad(log_prior)
        E = jnp.zeros((n_sh, th.shape[0]), dt).at[jnp.arange(n_sh), shi].set(1.0)
        q = -jax.vmap(lambda t: jax.jvp(g, (th,), (t,))[1])(E)[jnp.arange(n_sh), shi]
        return q, jnp.exp(_bij_logdxdu(_bij_u(th[shi], slo, shh, sfin), slo, shh, sfin))

    j = jax.jit
    names = ("factors_at", "link", "frozen_point", "A_point", "theta_tangents",
             "solver_logdet_pixel", "solver_logdet_dense", "solve_safeguarded")
    pub = {n: dispatch(n) for n in names}
    return types.SimpleNamespace(
        ctx=ctx, K=K, M=M_full, dtype=dt,
        theta_of=j(theta_of), log_parts=j(log_parts),
        unit_flux=j(unit_flux, static_argnums=1), flux=j(lambda th: flux_t(th, None)),
        prior_rowsums=j(prior_rowsums), prior_diag=j(prior_diag),
        prior_curv_along=j(prior_curv_along), shared_prior_diag=j(shared_prior_diag),
        **{n: j(f) for n, f in pub.items()},
        # unjitted pieces, for composing (e.g. orbit_window_step)
        _link=pub["link"], _factors_at=pub["factors_at"], _log_parts=log_parts)


# ---------------------------------------------------------------------------
# settings (fitted per temperature, frozen)
# ---------------------------------------------------------------------------

def _spec(kern, bordered=True, **kw):
    """A full spec with defaults (no followers, no driver); ``bordered=False``:
    no shared-follower slots (the cheaper build)."""
    ctx, K, M, dt = kern.ctx, kern.K, (kern.M if bordered else 0), kern.dtype
    n_pix, n_fol, n_sh, n_band = ctx["n_pix"], ctx["n_fol"], ctx["n_sh"], ctx["n_band"]
    sp = dict(U=np.zeros((n_pix, n_fol, K)), P=np.zeros((n_pix, K, n_band)),
              act=np.zeros((n_pix, K)), damp=np.zeros((n_pix, K)),
              Us=np.zeros((n_sh, M)), V=np.zeros((n_pix, M, n_band)),
              act_s=np.zeros(M), damp_s=np.zeros(M), e_sh=np.zeros(n_sh), pattern=np.zeros(n_pix),
              drv_col=np.zeros(n_fol), beta=1.0, s_floor=0.0)
    sp.update(kw)
    return {k: jnp.asarray(v, dt) for k, v in sp.items()}


def _np(tree):
    return jax.tree_util.tree_map(lambda a: np.asarray(a, float), tree)


def _scaled_cond(A, act):
    """Condition numbers of the active pixel blocks after Jacobi scaling (numpy)."""
    K = A.shape[-1]
    both = (act[:, :, None] > 0) & (act[:, None, :] > 0)
    Am = np.where(both, A, np.eye(K)[None])
    dg = np.sqrt(np.abs(np.einsum("pkk->pk", Am)))
    dg = np.where(dg > 0, dg, 1e-30)
    sv = np.linalg.svd(Am / (dg[:, :, None] * dg[:, None, :]), compute_uv=False)
    return np.where(act.sum(1) > 0, sv[:, 0] / np.maximum(sv[:, -1], 1e-300), 1.0)


def _pixel_settings(kern, states, beta, drv_cols, lam_cut, union_cut, damping, screen_cond,
                    damping_curvature="level"):
    """Per-pixel follower subspaces U_p, feature rows P_p (union over states) and
    damping; then a stability screen: while a pixel's damped block is worse
    conditioned than ``screen_cond`` at any fit state, its weakest direction
    (smallest mean diagonal) is dropped."""
    ctx = kern.ctx
    n_pix, n_fol, n_band = ctx["n_pix"], ctx["n_fol"], ctx["n_band"]
    zcol = np.ones(n_fol)
    zcol[list(drv_cols)] = 0.0
    probe = _spec(kern, bordered=False,
                  U=np.broadcast_to(np.diag(zcol), (n_pix, n_fol, n_fol)).copy(),
                  drv_col=1.0 - zcol)
    Js, Wls, Qs, Qds = [], [], [], []
    for th in states:
        fac = _np(kern.factors_at(jnp.asarray(th, kern.dtype), probe))
        x = np.asarray(th, float)[ctx["pbi"]]
        hz = np.exp(np.asarray(edge_logh(x, ctx["fol_lo"], ctx["fol_hi"], ctx["fol_e"])))
        q = np.asarray(kern.prior_rowsums(jnp.asarray(th, kern.dtype)), float)
        Js.append(fac["Jp"] * zcol[None, None, :])
        Wls.append(fac["fh"] ** 2)
        Qs.append(np.maximum(q, 0.0) * hz ** 2)
        if damping_curvature == "pixel":
            qd = np.asarray(kern.prior_diag(jnp.asarray(th, kern.dtype)), float)
            Qds.append(np.maximum(qd, 0.0) * hz ** 2)
    Qt = np.mean(Qs, axis=0) + 1.0 / ctx["fol_scale"] ** 2
    rq = 1.0 / np.sqrt(Qt)
    proj = np.zeros((n_pix, n_fol, n_fol))
    lam_max = np.zeros((n_pix, n_fol))
    for J, Wl in zip(Js, Wls):
        Jw = J * rq[:, None, :]
        Kp = beta * np.einsum("pbi,pb,pbj->pij", Jw, Wl, Jw)
        lam, vec = np.linalg.eigh(Kp)
        sel = (lam > lam_cut).astype(float)
        proj += np.einsum("pik,pk,pjk->pij", vec, sel, vec)
        lam_max = np.maximum(lam_max, lam[:, ::-1])
    ev, evec = np.linalg.eigh(proj)
    ev, evec = ev[:, ::-1], evec[:, :, ::-1]
    cap = int(min(n_band, zcol.sum()))
    n_keep = np.minimum((ev > union_cut).sum(axis=1), cap)
    keep = (np.arange(n_fol)[None, :] < n_keep[:, None]).astype(float)
    U = rq[:, :, None] * evec * keep[:, None, :] * zcol[None, :, None]
    JtW = np.mean([np.einsum("pbf,pb->pfb", J, Wl) for J, Wl in zip(Js, Wls)], axis=0)
    P = np.einsum("pfk,pfb->pkb", U, JtW)
    # U is prior-whitened (U^T diag(Q~) U = I), so P J U ~ (beta J^T W J) / beta in
    # the prior's units: damping / beta adds the prior-level curvature ("level";
    # a uniform shift of the field, blind to spatial roughness). "pixel": the
    # prior curvature of one pixel's coordinate with its neighbours held fixed.
    if damping_curvature == "level":
        lam_d = np.full((n_pix, n_fol), damping / beta)
    elif damping_curvature == "pixel":
        Qd = np.mean(Qds, axis=0) + 1.0 / ctx["fol_scale"] ** 2
        lam_d = damping / beta * np.einsum("pfk,pf->pk", U ** 2, Qd)
    else:
        raise ValueError(f"damping_curvature must be 'level' or 'pixel', not {damping_curvature!r}")
    idx = np.arange(n_fol)
    blocks = [np.einsum("pkb,pbf,pfj->pkj", P, J, U) for J in Js]
    n_screened = 0
    for _ in range(n_fol):
        conds, diag = [], np.zeros((n_pix, n_fol))
        for Ab in blocks:
            A = Ab.copy()
            A[:, idx, idx] += lam_d * keep
            conds.append(_scaled_cond(A, keep))
            diag += np.abs(A[:, idx, idx]) / len(blocks)
        bad = (np.max(conds, axis=0) > screen_cond) & (keep.sum(1) > 0)
        if not bad.any():
            break
        weakest = np.argmin(np.where(keep > 0, diag, np.inf), axis=1)
        keep[np.flatnonzero(bad), weakest[bad]] = 0.0
        n_screened += int(bad.sum())
    U = U * keep[:, None, :]
    P = P * keep[:, :, None]
    n_keep = keep.sum(1).astype(int)
    return dict(U=U, P=P, act=keep, damp=lam_d * keep, zcol=zcol, n_act=n_keep,
                lam_max=lam_max, n_screened=n_screened)


def _shared_split(kern, states, beta, pix, lam_cut, rank_cut):
    """Compensated shared curvature vs shared prior curvature, per state."""
    ctx = kern.ctx
    n_sh, M = ctx["n_sh"], kern.M
    if n_sh == 0:
        return None
    probe = _spec(kern, U=pix["U"], P=pix["P"], act=pix["act"], damp=pix["damp"],
                  Us=np.eye(n_sh, M), drv_col=1.0 - pix["zcol"])
    Rs, GNs, Kc, Qs = [], [], [], []
    for th in states:
        th_j = jnp.asarray(th, kern.dtype)
        fac = kern.factors_at(th_j, probe)
        R = np.asarray(fac["fh"][..., None] * fac["comp"], float)[..., :n_sh]   # noise units
        GN = np.einsum("pbi,pbj->ij", R, R)
        dc = -jnp.moveaxis(fac["AinvB"], -1, 0)[:n_sh]                         # (n_sh, n_pix, K)
        es = jnp.eye(n_sh, M, dtype=kern.dtype)
        T = kern.theta_tangents(th_j, probe, dc, es)
        Hp = np.asarray(kern.prior_curv_along(th_j, T), float)
        w_, v_ = np.linalg.eigh(Hp)
        Hp = (v_ * np.maximum(w_, 0.0)) @ v_.T
        q, dxdu = (np.asarray(a, float) for a in kern.shared_prior_diag(th_j))
        Qs.append(np.maximum(q, 0.0) * dxdu ** 2 + (dxdu / ctx["sh_scale"]) ** 2)
        Rs.append(R)
        GNs.append(beta * GN)
        Kc.append(beta * GN + Hp)
    rq = 1.0 / np.sqrt(np.mean(Qs, axis=0))
    Kw = rq[:, None] * np.mean(Kc, axis=0) * rq[None, :]
    lam, vec = np.linalg.eigh(Kw)                                             # ascending
    GNw = [rq[:, None] * g * rq[None, :] for g in GNs]
    rank_q = np.array([min(v @ g @ v for g in GNw) for v in vec.T])
    stiff = lam > lam_cut
    follow = stiff & (rank_q >= rank_cut)
    return dict(rq=rq, lam=lam, vec=vec, rank_q=rank_q, stiff=stiff, follow=follow,
                soft=vec[:, ~stiff], Rs=Rs, GNw=GNw)


def _border(kern, split, e_w, rank_cut, damp):
    """Shared followers for one entry (driver direction removed), V_p, damping
    (``damp`` in the whitened shared coordinates: the global features are
    ``G + damp c_s``, as for the pixels), s_floor."""
    ctx, M = kern.ctx, kern.M
    n_pix, n_sh, n_band = ctx["n_pix"], ctx["n_sh"], ctx["n_band"]
    out = dict(Us=np.zeros((n_sh, M)), V=np.zeros((n_pix, M, n_band)), act_s=np.zeros(M),
               damp_s=np.zeros(M), s_floor=0.0, m=0)
    if split is None or not split["follow"].any():
        return out
    F = split["vec"][:, split["follow"]]
    if e_w is not None:
        e_w = e_w / np.linalg.norm(e_w)
        F = F - np.outer(e_w, e_w @ F)
    Uq, sv, _ = np.linalg.svd(F, full_matrices=False)
    F = Uq[:, sv > 0.3]
    F = F[:, [min(v @ g @ v for g in split["GNw"]) >= rank_cut for v in F.T]]
    m = F.shape[1]
    if m == 0:
        return out
    Us = split["rq"][:, None] * F                                            # u coordinates
    RU = [R @ Us for R in split["Rs"]]                                       # (n_pix, n_band, m)
    V = np.mean([np.transpose(r, (0, 2, 1)) for r in RU], axis=0)            # (n_pix, m, n_band)
    smin = min(np.linalg.svd(np.einsum("pmb,pbn->mn", V, r), compute_uv=False)[-1] for r in RU)
    out["Us"][:, :m] = Us
    out["V"][:, :m] = V
    out["act_s"][:m] = 1.0
    out["damp_s"][:m] = damp
    out.update(s_floor=1e-3 * smin, m=m)
    return out


def setup_feature_moves(kern, fit_states, beta, drivers, h_states, *, h_frac=0.5,
                        lam_cut=1.0, union_cut=0.5, rank_cut=1.0, n_rotated=2,
                        damping=1.0, damping_curvature="level", screen_cond=100.0,
                        verbose=True):
    """Menu entries for one temperature.

    Parameters
    ----------
    fit_states : (n_fit, ndim) states of this temperature (settings are fitted on
        all of them: union of follower subspaces, mean feature rows).
    drivers : list of str
        A free shared parameter name, ``"rotated:n"`` (the n softest directions
        of the compensated shared curvature) or ``"spatial:<field>"`` (a
        single-component spatial field, constant pattern).
    h_states : (n, ndim) states of this temperature for the driver step sizes
        (``h = h_frac`` x the sd of the driver coordinate).
    damping : float
        Prior-level damping of the pixel features (1: the followers' linearized
        conditional-mode shift; 0: exact feature preservation).
    damping_curvature : {"level", "pixel"}
        Prior curvature in the damping: of a uniform shift of the follower field
        ("level") or of one pixel with its neighbours fixed ("pixel", which
        includes the spatial priors' roughness penalty). The border is damped
        at the level (``damping / beta`` in its whitened coordinates).
    screen_cond : float
        Stability screen: a pixel keeps a follower direction only while its
        damped block (Jacobi-scaled) is conditioned better than this at every
        fit state.

    Returns
    -------
    list of dict: ``name``, ``kind``, ``h``, ``spec`` (B with the border),
    ``spec_noborder`` (B without it), ``A`` (or None), ``info``.
    """
    ctx = kern.ctx
    n_pix, n_fol, n_sh = ctx["n_pix"], ctx["n_fol"], ctx["n_sh"]
    fit_states = np.asarray(fit_states, float)
    h_states = np.asarray(h_states, float)
    t0 = time.time()
    pix_cache, split_cache = {}, {}

    def settings(drv_cols):
        key = tuple(drv_cols)
        if key not in pix_cache:
            pix_cache[key] = _pixel_settings(kern, fit_states, beta, drv_cols, lam_cut, union_cut,
                                             damping, screen_cond, damping_curvature)
            split_cache[key] = _shared_split(kern, fit_states, beta, pix_cache[key], lam_cut, rank_cut)
        return pix_cache[key], split_cache[key]

    def u_shared(states):
        x = states[:, ctx["shi"]]
        return np.asarray(_bij_u(x, ctx["sh_lo"], ctx["sh_hi"], ctx["sh_fin"]), float)

    def a_settings(pix, drv_col):
        """Explicit map A: fixed band weights and pinning weights."""
        if not ctx["amp_cols"]:
            return None
        th_ref = jnp.asarray(fit_states.mean(0), kern.dtype)
        F_ref = np.asarray(kern.flux(th_ref), float)
        w = ctx["sqrt_w"] ** 2
        U_ = w * F_ref
        Uhat = U_ / np.where(U_.max(1, keepdims=True) > 0, U_.max(1, keepdims=True), 1.0)
        q = np.mean([np.maximum(np.asarray(kern.prior_rowsums(jnp.asarray(t, kern.dtype)), float), 0.0)
                     for t in fit_states[:2]], axis=0)
        pins = []
        for k, col in enumerate(ctx["amp_cols"]):
            if drv_col is not None and col == drv_col:
                return None
            Fk = np.asarray(kern.unit_flux(th_ref, k), float) \
                * 10.0 ** np.asarray(th_ref, float)[ctx["pbi"][:, col]][:, None]
            W = beta * LN10 ** 2 * np.sum(w * Fk ** 2, axis=1)
            pins.append(W / (W + q[:, col] + 1e-30))
        return dict(Uhat=jnp.asarray(Uhat, kern.dtype), pin=jnp.asarray(np.array(pins), kern.dtype))

    entries = []
    for drv in drivers:
        if drv.startswith("spatial:"):
            field = drv.split(":", 1)[1]
            cols = [j for j, f in enumerate(ctx["fol_fields"]) if f == field]
            if len(cols) != 1:
                raise ValueError(f"spatial driver {field!r}: needs one single-component spatial field")
            col = cols[0]
            pix, split = settings([col])
            pattern = np.ones(n_pix)
            u = np.asarray(_bij_u(h_states[:, ctx["pbi"][:, col]], ctx["fol_lo"][:, col],
                                  ctx["fol_hi"][:, col], ctx["fol_fin"][:, col]), float)
            h = h_frac * np.std(u.mean(axis=1))
            todo = [(f"{field} level", "spatial", np.zeros(n_sh), pattern, col, None)]
        elif drv.startswith("rotated:"):
            n = int(drv.split(":", 1)[1])
            pix, split = settings([])
            if split is None:
                continue
            todo = []
            us = u_shared(h_states)
            for i in range(min(n, split["soft"].shape[1])):
                e_w = split["soft"][:, i]
                e_u = split["rq"] * e_w
                h = h_frac * np.std((us / split["rq"]) @ e_w)
                top = np.argsort(-np.abs(e_w))[:3]
                lab = " ".join(f"{e_w[t]:+.2f}{ctx['sh_names'][t]}" for t in top)
                todo.append((f"rotated {i + 1} ({lab})", "rotated", e_u, np.zeros(n_pix), None, e_w))
        else:
            if drv not in ctx["sh_names"]:
                raise ValueError(f"unknown driver {drv!r}")
            i = ctx["sh_names"].index(drv)
            pix, split = settings([])
            us = u_shared(h_states)
            rq = split["rq"] if split is not None else np.ones(n_sh)
            e_w = np.eye(n_sh)[i]
            e_u = rq * e_w
            h = h_frac * np.std(us[:, i] / rq[i])
            todo = [(drv, "shared", e_u, np.zeros(n_pix), None, e_w)]
        for name, kind, e_u, pattern, col, e_w in todo:
            drv_col = np.zeros(n_fol)
            if col is not None:
                drv_col[col] = 1.0
            bd = _border(kern, split, e_w, rank_cut, damping / beta)
            base = dict(U=pix["U"], P=pix["P"], act=pix["act"], damp=pix["damp"], e_sh=e_u,
                        pattern=pattern, drv_col=drv_col, beta=beta)
            spec0 = _spec(kern, bordered=False, **base)
            spec = (_spec(kern, Us=bd["Us"], V=bd["V"], act_s=bd["act_s"], damp_s=bd["damp_s"],
                          s_floor=bd["s_floor"], **base) if bd["m"] > 0 else spec0)
            info = dict(k_mean=float(pix["n_act"].mean()),
                        k_hist=np.bincount(pix["n_act"], minlength=n_fol + 1),
                        m=bd["m"], h=float(h), n_screened=pix["n_screened"])
            if split is not None:
                info.update(shared_lam=split["lam"], shared_rank=split["rank_q"],
                            n_stiff=int(split["stiff"].sum()), n_follow=int(split["follow"].sum()))
            entries.append(dict(name=name, kind=kind, h=float(h), spec=spec, spec_noborder=spec0,
                                A=a_settings(pix, col), info=info, drv_col=col,
                                e_u=np.asarray(e_u, float), pattern=pattern))
    if verbose:
        print(f"feature-move settings (beta {beta:g}): {len(entries)} entries from "
              f"{len(fit_states)} states in {time.time() - t0:.0f} s")
        for e in entries:
            inf = e["info"]
            print(f"  {e['name']:42s} h {e['h']:.3g}; pixel followers k_p: mean {inf['k_mean']:.2f} "
                  f"(hist {inf['k_hist'].tolist()}; {inf['n_screened']} directions screened out); "
                  f"shared followers {inf['m']}")
    return entries


# ---------------------------------------------------------------------------
# orbit sampler (window rule from the exactness review)
# ---------------------------------------------------------------------------

def orbit_window_step(key, state, link_fn, L, offset=None):
    """One move along stored iterates with a random-offset window.

    ``r`` uniform in ``{0, ..., L-1}``; at most ``r`` backward and ``L-1-r``
    forward links, each side stopping at its first failed link; unused steps
    are not redistributed. The next state is drawn from the reached points with
    probability proportional to ``exp(logw)``. Detailed balance holds when the
    links are exact mutual inverses whose validity depends only on the pair and
    ``logw`` includes the map's cumulative Jacobian (``rho_beta / |det M|``).

    Both sides run in one loop of at most ``L - 1`` rounds with one link call
    each: the backward side first, then the forward side from the start. Under
    ``vmap`` a batch therefore waits for at most ``L - 1`` rounds, instead of
    ``max(r) + max(L - 1 - r)`` with one loop per side; the reached points and
    their weights are the same.

    Parameters
    ----------
    state : dict pytree with ``theta`` and ``logw`` (and whatever ``link_fn``
        carries, e.g. the feature Jacobian factors).
    link_fn : ``(state, sign) -> (state_new, ok)``, ``sign`` = +1 / -1.
    L : int, window length (fixed, independent of the state).
    offset : optional fixed ``r`` (tests); default drawn from ``key``.

    Returns
    -------
    (theta_new, displacement in links, ok_any_move)
    """
    k_r, k_pick = jax.random.split(key)
    r = jax.random.randint(k_r, (), 0, L) if offset is None else jnp.asarray(offset, jnp.int32)
    bt_b, bl_b, bt_f, bl_f = _orbit_window(state, link_fn, L, r)
    nbuf = bl_b.shape[0]
    lws = jnp.concatenate([bl_b, state["logw"][None], bl_f])
    ths = jnp.concatenate([bt_b, state["theta"][None], bt_f])
    disp = jnp.concatenate([-(jnp.arange(nbuf) + 1), jnp.zeros(1, jnp.int32), jnp.arange(nbuf) + 1])
    pick = jax.random.categorical(k_pick, lws)
    return ths[pick], disp[pick], jnp.isfinite(jnp.max(jnp.concatenate([bl_b, bl_f])))


def _orbit_window(state, link_fn, L, r):
    """The window's points: ``(theta, logw)`` buffers of the backward and the
    forward side (``-inf`` where not reached), in link order."""
    n_f = L - 1 - r
    th0 = state["theta"]
    nbuf = max(L - 1, 1)
    sel = lambda c, a, b: jax.tree_util.tree_map(lambda x, y: jnp.where(c, x, y), a, b)

    def cond(c):
        nb, nf, b_alive, f_alive = c[:4]
        return (b_alive & (nb < r)) | (f_alive & (nf < n_f))

    def body(c):
        nb, nf, b_alive, f_alive, fwd, st, bt_b, bl_b, bt_f, bl_f = c
        back = b_alive & (nb < r)
        st_in = sel(back | fwd, st, state)            # the forward side starts at the start
        st1, ok = link_fn(st_in, jnp.where(back, -1.0, 1.0))
        ok_b, ok_f = back & ok, ~back & ok
        bt_b = bt_b.at[nb].set(jnp.where(ok_b, st1["theta"], bt_b[nb]))
        bl_b = bl_b.at[nb].set(jnp.where(ok_b, st1["logw"], bl_b[nb]))
        bt_f = bt_f.at[nf].set(jnp.where(ok_f, st1["theta"], bt_f[nf]))
        bl_f = bl_f.at[nf].set(jnp.where(ok_f, st1["logw"], bl_f[nf]))
        return (nb + back, nf + ~back, b_alive & ~(back & ~ok), f_alive & ~(~back & ~ok),
                fwd | ~back, sel(ok, st1, st_in), bt_b, bl_b, bt_f, bl_f)

    bt = jnp.zeros((nbuf,) + th0.shape, th0.dtype)
    bl = jnp.full((nbuf,), -jnp.inf, state["logw"].dtype)
    init = (jnp.int32(0), jnp.int32(0), jnp.bool_(True), jnp.bool_(True), jnp.bool_(False),
            state, bt, bl, bt, bl)
    _, _, _, _, _, _, bt_b, bl_b, bt_f, bl_f = jax.lax.while_loop(cond, body, init)
    return bt_b, bl_b, bt_f, bl_f


def make_window_link(kern, sp, h, n_newton, n_chord, tol):
    """``link_fn`` for :func:`orbit_window_step` from a B spec: the state carries
    ``theta``, ``fac`` (feature Jacobian factors) and ``logw``."""
    def logw(th, fac):
        lp, ll, cf = kern._log_parts(th, sp, fac["tables"])
        return sp["beta"] * ll + lp + cf - fac["logdet"]

    def link_fn(state, sign):
        th1, fac1, ok, _ = kern._link(state["theta"], state["fac"], sign * h, sp,
                                      n_newton, n_chord, tol)
        return dict(theta=th1, fac=fac1, logw=logw(th1, fac1)), ok

    def init(theta):
        fac = kern._factors_at(theta, sp)
        return dict(theta=theta, fac=fac, logw=logw(theta, fac))

    return link_fn, init
