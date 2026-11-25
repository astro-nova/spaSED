"""Dust attenuation as a separate stage applied to emitter channels.

Curves ``power_law``/``calzetti``/``kc13``/``reddy`` are xp ports of
``spased.sources.fake_fsps.attenuate`` (i.e. FSPS ``dust_type`` 0, 2, 4,
6).  An attenuation *screen* is ``tau(lambda) = tau_V * k(lambda; shape)``,
where ``shape`` is a dict of named curve parameters (e.g. ``index`` for the
power-law-family curves, ``R_V``/``bump`` for ``ccm89``); a channel's
transmission is the product of its screens' transmissions.  Default screens
mirror FSPS / Prospector:

* ``diffuse`` : ``dust2`` with the chosen curve
* ``birth``   : ``dust1 = dust_ratio * dust2`` (or a free ``dust1``), power law
  with ``dust1_index`` (FSPS default -1), young (< 10 Myr) channels only
* ``agn``     : ``dust4`` power law with ``dust4_index`` (Prospector
  ``dust4_type=1``: extra AGN reddening on top of ``dust2``)

Adding a curve is one function ``k(wave, shape, xp)`` in ``CURVES``, declaring
its shape-parameter names and defaults; ``Screen.shape`` maps each name to a
parameter name, a constant, or a callable ``f(p, xp)``.  ``Screen.index`` is
kept as sugar for the common single-parameter case (``shape["index"]``).

A screen can optionally be non-uniform (``Screen.f_unobscured``, Lower et al.
2022): a fraction of the source light bypasses the screen entirely,
transmission ``f + (1-f) exp(-tau)`` instead of ``exp(-tau)``.  Lines can be
attenuated by a scaled tau relative to the continuum via
``DustAttenuation(line_tau_scale=...)``.

Besides the total ``L_absorbed``, this stage provides ``L_absorbed_birth``,
``L_absorbed_diffuse`` and ``L_absorbed_agn``: the channel's absorbed
luminosity attributed to each screen *bucket*, peeled off in physical order
(``bucket_order``, default birth cloud -> AGN screen -> diffuse ISM) so the
three parts sum exactly to ``L_absorbed``.
"""

import warnings
from collections import OrderedDict
from dataclasses import dataclass, field

import numpy as np

from .base import Stage, Parameter, Output, Derived, matmul

__all__ = ["CURVES", "Screen", "DustAttenuation", "DEFAULT_CHANNEL_SCREENS",
           "calzetti00_static", "temple21_qso_static", "curve_tau", "cf00_dust_derived",
           "bagpipes_dust_derived", "calzetti00_attenuation", "CALZETTI00_GAS_RATIO",
           "gas_ratio_tau"]

_LAMV = 5500.0


# ---------------------------------------------------------------------------
# curve building blocks
# ---------------------------------------------------------------------------

def calzetti00_static(wave):
    """Calzetti (2000) k(lambda)/R_V as coded in FSPS, clipped at 0."""
    lam = np.asarray(wave, dtype=float)
    x = 1e4 / lam
    red = 1.17 * (-1.857 + 1.04 * x) + 1.78
    blue = 1.17 * (-2.156 + 1.509 * x - 0.198 * x**2 + 0.011 * x**3) + 1.78
    cal = np.where(lam > 6300.0, red, blue) / 0.44 / 4.05
    return np.clip(cal, 0.0, None)


def _drude_static(wave, lam_uv=2175.0, dlam=350.0):
    lam = np.asarray(wave, dtype=float)
    return (lam * dlam)**2 / ((lam**2 - lam_uv**2)**2 + (lam * dlam)**2)


def _reddy15_static(wave):
    lam = np.asarray(wave, dtype=float)
    out = np.zeros_like(lam)
    w1, w2 = np.abs(lam - 1500).argmin(), np.abs(lam - 6000).argmin()
    x = lam[w1:w2] / 1e4
    out[w1:w2] = -5.726 + 4.004 / x - 0.525 / x**2 + 0.029 / x**3 + 2.505
    out[:w1] = out[w1] if w2 > w1 else 0.0
    w1, w2 = np.abs(lam - 6000).argmin(), np.abs(lam - 28500).argmin()
    x = lam[w1:w2] / 1e4
    out[w1:w2] = (-2.672 - 0.010 / x + 1.532 / x**2 - 0.412 / x**3
                  + 2.505 - 0.036221981)
    return out / 2.505


def _powerlaw_k(wave, index, xp):
    """Low-level ``(lambda/5500)**index`` building block; ``index=None`` -> 1."""
    lnx = xp.asarray(np.log(np.asarray(wave, dtype=float) / _LAMV))
    if index is None:
        return xp.ones_like(lnx)
    return xp.exp(index[..., None] * lnx)


def _powerlaw(wave, shape, xp):
    return _powerlaw_k(wave, shape.get("index"), xp)


def _calzetti(wave, shape, xp):
    return xp.asarray(calzetti00_static(wave))


def _reddy(wave, shape, xp):
    return xp.asarray(_reddy15_static(wave))


def _kc13(wave, shape, xp):
    """Kriek & Conroy (2013): Calzetti x power law + index-dependent 2175 bump."""
    cal = xp.asarray(calzetti00_static(wave))
    drude = xp.asarray(_drude_static(wave))
    index = shape["index"]
    eb = 0.85 - 1.9 * index
    return (cal + eb[..., None] * drude / 4.05) * _powerlaw(wave, shape, xp)


def _salim18(wave, shape, xp):
    """Salim, Boquien & Lee (2018): Calzetti x (lambda/5500)^index, with the
    2175 AA bump amplitude ``bump`` free of the slope (unlike ``kc13``'s
    ``eb = 0.85 - 1.9 index``).  Bump centre/width fixed at 2175/350 AA.

    Like ``kc13``/``calzetti``, this is *not* independently renormalised at
    5500 AA (see module test notes): doing so would break the exact
    reduction to ``calzetti``/``kc13`` at ``index=bump=0`` /
    ``bump=0.85-1.9*index``, which is the more useful invariant here.  The
    residual at 5500 AA is <~0.2%, the same order as the legacy curves.
    """
    cal = xp.asarray(calzetti00_static(wave))
    drude = xp.asarray(_drude_static(wave))
    bump = shape["bump"]
    return (cal + bump[..., None] * drude / 4.05) * _powerlaw(wave, shape, xp)


def _noll09(wave, shape, xp):
    """Noll et al. (2009): as ``salim18`` but with a free bump centre/width.

    Reduces to ``salim18`` at ``lam0=2175, fwhm=350`` (its defaults).
    """
    cal = xp.asarray(calzetti00_static(wave))
    lam = xp.asarray(np.asarray(wave, dtype=float))
    lam0 = shape["lam0"]
    fwhm = shape["fwhm"]
    bump = shape["bump"]
    drude = ((lam[None, :] * fwhm[..., None])**2
              / ((lam[None, :]**2 - lam0[..., None]**2)**2
                 + (lam[None, :] * fwhm[..., None])**2))
    return (cal + bump[..., None] * drude / 4.05) * _powerlaw(wave, shape, xp)


def _ccm89_raw_impl(x, Rv, uvb, tmp_opt, tmp_ir, xp):
    """CCM89 near/mid/far-UV branches (the pieces that use ``uvb``)."""

    def near_uv_ab(xx):
        a = 1.752 - 0.316 * xx - (0.104 / ((xx - 4.67)**2 + 0.341)) * uvb[..., None]
        b = -3.09 + 1.825 * xx + (1.206 / ((xx - 4.62)**2 + 0.263)) * uvb[..., None]
        return a, b

    a_nuv, b_nuv = near_uv_ab(xp.asarray(x)[None, :])
    tmp_nuv_raw = a_nuv + b_nuv / Rv[..., None]

    a33, b33 = near_uv_ab(xp.asarray(np.array([3.3])))
    tmp_nuv_at_33 = a33 + b33 / Rv[..., None]
    y33 = 3.3 - 1.82
    a_opt_33 = (1 + 0.17699 * y33 - 0.50447 * y33**2 - 0.02427 * y33**3
                + 0.72085 * y33**4 + 0.01979 * y33**5 - 0.77530 * y33**6
                + 0.32999 * y33**7)
    b_opt_33 = (1.41338 * y33 + 2.28305 * y33**2 + 1.07233 * y33**3
                - 5.38434 * y33**4 - 0.62251 * y33**5 + 5.3026 * y33**6
                - 2.09002 * y33**7)
    tmp_opt_at_33 = a_opt_33 + b_opt_33 / Rv[..., None]
    hack = (3.3 / xp.asarray(x)[None, :])**6 * (tmp_opt_at_33 - tmp_nuv_at_33)
    tmp_nuv = tmp_nuv_raw + hack

    xc = np.minimum(x, 8.0)
    d = xc - 5.9
    fa = -0.04473 * d**2 - 0.009779 * d**3
    fb = 0.2130 * d**2 + 0.1207 * d**3
    a_muv, b_muv = near_uv_ab(xp.asarray(xc)[None, :])
    tmp_muv = (a_muv + xp.asarray(fa)[None, :]) + (b_muv + xp.asarray(fb)[None, :]) / Rv[..., None]

    xf = np.minimum(x, 12.0)
    d8 = xf - 8.0
    a_fuv = -1.073 - 0.628 * d8 + 0.137 * d8**2 - 0.070 * d8**3
    b_fuv = 13.67 + 4.257 * d8 - 0.42 * d8**2 + 0.374 * d8**3
    tmp_fuv = xp.asarray(a_fuv)[None, :] + xp.asarray(b_fuv)[None, :] / Rv[..., None]

    m_fuv = x >= 8.0
    m_muv = (x >= 5.9) & ~m_fuv
    m_nuv = (x >= 3.3) & ~m_fuv & ~m_muv
    m_opt = (x >= 1.1) & ~m_fuv & ~m_muv & ~m_nuv
    m_ir = (x >= 0.1) & ~m_fuv & ~m_muv & ~m_nuv & ~m_opt

    out = xp.where(xp.asarray(m_fuv)[None, :], tmp_fuv,
          xp.where(xp.asarray(m_muv)[None, :], tmp_muv,
          xp.where(xp.asarray(m_nuv)[None, :], tmp_nuv,
          xp.where(xp.asarray(m_opt)[None, :], tmp_opt,
          xp.where(xp.asarray(m_ir)[None, :], tmp_ir,
                   xp.zeros_like(tmp_ir))))))
    return out


def _ccm89(wave, shape, xp):
    """CCM89 (Cardelli, Clayton & Mathis 1989) with the O'Donnell (1994)
    optical/near-IR update and a variable UV-bump strength, exactly as FSPS
    ``dust_type=1`` (``src/attn_curve.f90``, read from the FSPS github
    repository for this port): ``R_V`` = FSPS ``mwr`` (default 3.1),
    ``bump`` = FSPS ``uvb`` (default 1.0; 0 removes the "extra" 2175 AA
    fraction term FSPS multiplies by ``uvb``, not the whole near-UV curve).
    The far-UV branch is clamped flat for x >= 12 (lambda <= 833 AA), the
    curve is 0 for x < 0.1 (lambda > 10 micron), matching FSPS.

    Explicitly renormalised (``/ k(5500)``) so tau(5500 AA) == dust2 exactly
    (the raw CCM89 pivot is x=1.82, i.e. lambda=5495 AA, not quite 5500 AA).
    """
    raw = _ccm89_impl(wave, shape, xp)
    piv = _ccm89_impl(np.array([5500.0]), shape, xp)
    return raw / piv


def _ccm89_impl(wave, shape, xp):
    lam = np.asarray(wave, dtype=float)
    x = 1e4 / lam
    Rv = shape["R_V"]
    uvb = shape["bump"]

    y = x - 1.82
    a_opt = (1 + 0.17699 * y - 0.50447 * y**2 - 0.02427 * y**3 + 0.72085 * y**4
             + 0.01979 * y**5 - 0.77530 * y**6 + 0.32999 * y**7)
    b_opt = (1.41338 * y + 2.28305 * y**2 + 1.07233 * y**3 - 5.38434 * y**4
             - 0.62251 * y**5 + 5.3026 * y**6 - 2.09002 * y**7)
    tmp_opt = xp.asarray(a_opt)[None, :] + xp.asarray(b_opt)[None, :] / Rv[..., None]

    a_ir = 0.574 * x**1.61
    b_ir = -0.527 * x**1.61
    tmp_ir = xp.asarray(a_ir)[None, :] + xp.asarray(b_ir)[None, :] / Rv[..., None]

    return _ccm89_raw_impl(x, Rv, uvb, tmp_opt, tmp_ir, xp)


def _natural_cubic_spline_weights(xk, xq):
    """Numpy-only linear map ``W`` (len(xq), len(xk)) with
    ``spline(xq) = W @ y(xk)`` for a natural cubic spline through fixed
    knots ``xk``.  Standard textbook construction (e.g. Numerical Recipes
    Ch. 3.3); ``xk``/``xq`` are always plain (static) wavelength arrays in
    this module, so this never touches ``xp``/gradients directly -- only the
    knot *values* it is multiplied against are differentiable.
    """
    xk = np.asarray(xk, dtype=float)
    xq = np.asarray(xq, dtype=float)
    n = len(xk)
    h = np.diff(xk)
    A = np.zeros((n, n))
    B = np.zeros((n, n))
    A[0, 0] = A[-1, -1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        B[i, i - 1] = 6.0 / h[i - 1]
        B[i, i] = -6.0 * (1.0 / h[i - 1] + 1.0 / h[i])
        B[i, i + 1] = 6.0 / h[i]
    M = np.linalg.solve(A, B)                      # y'' = M @ y
    idx = np.clip(np.searchsorted(xk, xq, side="right") - 1, 0, n - 2)
    x0, x1 = xk[idx], xk[idx + 1]
    hk = x1 - x0
    t = (xq - x0) / hk
    a, b = 1 - t, t
    ca = (a**3 - a) * hk**2 / 6.0
    cb = (b**3 - b) * hk**2 / 6.0
    W = np.zeros((len(xq), n))
    W[np.arange(len(xq)), idx] += a
    W[np.arange(len(xq)), idx + 1] += b
    W += ca[:, None] * M[idx, :] + cb[:, None] * M[idx + 1, :]
    return W


def _fm90_drude(x, x0, gamma):
    return x**2 / ((x**2 - x0**2)**2 + x**2 * gamma**2)


def _fm90_fuv(x):
    d = np.clip(x - 5.9, 0.0, None)
    return 0.5392 * d**2 + 0.05644 * d**3


def _fm90_spline_curve(wave, xp, Rv, C1, C2, C3, C4, xo, gamma, opt_x, opt_y_fn):
    """A(lambda)/A(V): Fitzpatrick & Massa (1990) UV form + a natural cubic
    spline through fixed optical/NIR anchor points, the method of
    Fitzpatrick (1999) also used by Gordon et al. (2003) for the SMC/LMC.

    ``Rv``, ``C1``, ``C2`` may be per-pixel xp arrays or plain floats (curve
    constants); ``opt_y_fn(Rv)`` returns the ``(n_pix_like, len(opt_x))``
    optical/NIR anchor values in A(lambda)/A(V) units already.
    """
    Rv = xp.asarray(Rv)
    C1 = xp.asarray(C1)
    C2 = xp.asarray(C2)
    lam = np.asarray(wave, dtype=float)
    x = np.clip(1e4 / lam, 0.3, 10.0)
    x_cut = 1e4 / 2700.0
    x_anchor_uv = 1e4 / np.array([2700.0, 2600.0])

    def uv_axav(xx):
        exvebv = (C1[..., None] + C2[..., None] * xp.asarray(xx)[None, :]
                  + C3 * xp.asarray(_fm90_drude(xx, xo, gamma))[None, :]
                  + C4 * xp.asarray(_fm90_fuv(xx))[None, :])
        return exvebv / Rv[..., None] + 1.0

    axav_uv = uv_axav(x)
    y_anchor_uv = uv_axav(x_anchor_uv)

    xk = np.concatenate([[0.0], opt_x, x_anchor_uv])
    W = xp.asarray(_natural_cubic_spline_weights(xk, x))
    zero = xp.zeros(Rv.shape + (1,)) if Rv.shape else xp.zeros((1, 1))
    yk = xp.concatenate([zero, opt_y_fn(Rv), y_anchor_uv], axis=-1)
    axav_opt = matmul(yk, W.T, xp)

    return xp.where(xp.asarray(x >= x_cut)[None, :], axav_uv, axav_opt)


_F99_OPT_X = 1e4 / np.array([26500.0, 12200.0, 6000.0, 5470.0, 4670.0, 4110.0])


def _f99_opt_y(Rv, xp):
    nir = xp.stack([0.265 * Rv / 3.1, 0.829 * Rv / 3.1], axis=-1)
    opt = xp.stack([
        -0.426 + 1.0044 * Rv,
        -0.050 + 1.0016 * Rv,
        0.701 + 1.0016 * Rv,
        1.208 + 1.0032 * Rv - 0.00033 * Rv**2,
    ], axis=-1)
    return xp.concatenate([nir, opt], axis=-1) / Rv[..., None]


def _f99_raw(wave, shape, xp):
    Rv = xp.asarray(shape["R_V"])
    C2 = -0.824 + 4.717 / Rv
    C1 = 2.030 - 3.007 * C2
    return _fm90_spline_curve(wave, xp, Rv, C1, C2, 3.23, 0.41, 4.596, 0.99,
                              _F99_OPT_X, lambda Rv_: _f99_opt_y(Rv_, xp))


def _f99(wave, shape, xp):
    """Fitzpatrick (1999) Milky-Way R(V)-dependent extinction, ported from
    the formulae in Fitzpatrick (1999, PASP, 111, 63); cross-checked against
    the (BSD) ``dust_extinction`` package's ``F99``/``_curve_F99_method``
    for the exact coefficients and anchor points, not by copying its code.
    ``R_V`` (default 3.1). Valid x = 1e4/lambda in [0.3, 10] (clamped, i.e.
    roughly 1000 AA to 3.3 micron); explicitly renormalised (``/k(5500)``)
    so tau(5500 AA) == dust2 exactly.
    """
    raw = _f99_raw(wave, shape, xp)
    piv = _f99_raw(np.array([5500.0]), shape, xp)
    return raw / piv


def _g03_curve(wave, xp, Rv, C1, C2, C3, C4, xo, gamma, opt_x, opt_y):
    def opt_y_fn(Rv_):
        n = Rv_.shape if Rv_.shape else (1,)
        return xp.broadcast_to(xp.asarray(opt_y), n + (len(opt_y),))
    return _fm90_spline_curve(wave, xp, xp.asarray(Rv), C1, C2, C3, C4, xo, gamma,
                              opt_x, opt_y_fn)


def _g03_smc_raw(wave, shape, xp):
    Rv = 2.74
    opt_x = 1.0 / np.array([2.198, 1.65, 1.25, 0.81, 0.65, 0.55, 0.44, 0.37])
    opt_y = np.array([0.110, 0.169, 0.250, 0.567, 0.801, 1.00, 1.374, 1.672])
    return _g03_curve(wave, xp, Rv, -4.959, 2.264, 0.389, 0.461, 4.6, 1.0, opt_x, opt_y)


def _g03_smc(wave, shape, xp):
    """Gordon, Clayton, Misselt, Landolt & Wolff (2003, ApJ, 594, 279) SMC
    Bar average extinction curve: FM90 UV + a natural cubic spline through
    their Table 4 optical/NIR anchor points (the 2016 smoothed values at
    2.198/1.25 micron, as ``dust_extinction.averages.G03_SMCBar`` notes).
    Fixed R_V=2.74, no free shape parameters. Explicitly renormalised
    (``/k(5500)``) so tau(5500 AA) == dust2 exactly.
    """
    raw = _g03_smc_raw(wave, shape, xp)
    piv = _g03_smc_raw(np.array([5500.0]), shape, xp)
    return raw / piv


def _g03_lmc_raw(wave, shape, xp):
    Rv = 3.41
    opt_x = 1.0 / np.array([2.198, 1.65, 1.25, 0.55, 0.44, 0.37])
    opt_y = np.array([0.10, 0.186, 0.257, 1.000, 1.293, 1.518])
    return _g03_curve(wave, xp, Rv, -0.890, 0.998, 2.719, 0.400, 4.579, 0.934, opt_x, opt_y)


def _g03_lmc(wave, shape, xp):
    """Gordon et al. (2003) LMC average extinction curve (their Table 4/5).
    Fixed R_V=3.41, no free shape parameters. Explicitly renormalised
    (``/k(5500)``) so tau(5500 AA) == dust2 exactly.
    """
    raw = _g03_lmc_raw(wave, shape, xp)
    piv = _g03_lmc_raw(np.array([5500.0]), shape, xp)
    return raw / piv


def temple21_qso_static(wave, table=None):
    """QSOGen's quasar extinction curve as k(lambda)/k(V) = 1 + e(lambda)/R_V.

    ``e = E(lambda - V)/E(B - V)`` from QSOGen's ``pl_ext_comp_03.sph`` (Temple,
    Hewett & Banerji 2021; 500-60000 AA, zero at 5500 AA), linearly
    interpolated with endpoint clamping and ``R_V = 3.1`` as in its
    ``redden_spectrum``, read from the QSOGen table
    (:func:`spased.spectral.agn.qsogen_table`). With
    ``tau_V = 0.4 ln(10) R_V E(B-V)`` the transmission ``exp(-tau_V k)`` equals
    QSOGen's ``10**(-0.4 E(B-V) (e + R_V))``.
    """
    from .agn import qsogen_table
    arrays, meta = qsogen_table(table)
    r_v = float(meta["constants"]["R_V"])
    e = np.interp(np.asarray(wave, dtype=float), np.asarray(arrays["ext_wave"], dtype=float),
                  np.asarray(arrays["ext_e"], dtype=float))
    return 1.0 + e / r_v


def _temple21_qso(wave, shape, xp):
    """QSOGen quasar extinction curve (:func:`temple21_qso_static`); no shape
    parameters. Equal to 1 at 5500 AA by construction (``e(5500) = 0``)."""
    return xp.asarray(temple21_qso_static(wave))


#: name -> (k(wave, shape, xp), {shape_name: default, ...})
CURVES = {
    "power_law": (_powerlaw, {"index": 0.0}),     # FSPS dust_type 0
    "calzetti": (_calzetti, {}),                  # FSPS dust_type 2
    "kc13": (_kc13, {"index": 0.0}),               # FSPS dust_type 4 (Prospector-alpha)
    "reddy": (_reddy, {}),                         # FSPS dust_type 6
    "salim18": (_salim18, {"index": 0.0, "bump": 0.0}),
    "noll09": (_noll09, {"index": 0.0, "bump": 0.0, "lam0": 2175.0, "fwhm": 350.0}),
    "ccm89": (_ccm89, {"R_V": 3.1, "bump": 1.0}),   # FSPS dust_type 1 (mwr, uvb)
    "f99": (_f99, {"R_V": 3.1}),
    "g03_smc": (_g03_smc, {}),
    "g03_lmc": (_g03_lmc, {}),
    "temple21_qso": (_temple21_qso, {}),          # QSOGen's quasar curve (AGN screen)
}


def curve_tau(curve, wave, tau_v, index, xp, shape=None):
    """tau(lambda) for per-pixel ``tau_v`` (n_pix,) -> (n_pix, n_wave).

    ``shape`` maps a curve's declared shape-parameter names (``CURVES[curve][1]``)
    to per-pixel or scalar xp arrays; any name it omits uses the curve's own
    default.  ``index`` is legacy sugar for ``shape={"index": index}`` (and is
    silently ignored by curves with no ``"index"`` shape parameter), kept for
    backward compatibility with the pre-multi-parameter-curve API.
    """
    func, defaults = CURVES[curve]
    given = dict(shape) if shape else {}
    if index is not None and "index" in defaults and "index" not in given:
        given["index"] = index
    resolved = {name: (given[name] if name in given else xp.asarray(dflt))
                for name, dflt in defaults.items()}
    k = func(wave, resolved, xp)
    if k.ndim == 1:
        k = k[None, :]
    return tau_v[:, None] * k


def _resolve_shape(val, ref, p, xp):
    """A ``Screen.shape``/``index``/``f_unobscured`` entry -> an xp array.

    ``val`` is a parameter name (str), a constant, or a callable ``f(p, xp)``;
    ``ref`` is an already-resolved (n_pix,) array used only to broadcast a
    constant to the right shape.
    """
    if callable(val):
        return val(p, xp)
    if isinstance(val, str):
        return p[val]
    return xp.full(ref.shape, float(val))


def birth_ratio_tau(p, xp):
    """Birth-cloud tau_V of ``birth="ratio"``: ``dust_ratio * dust2`` (module
    level, so components holding it pickle)."""
    return p["dust_ratio"] * p["dust2"]


#: Calzetti et al. (2000): E(B-V)_stars = 0.44 E(B-V)_gas, the stellar continuum
#: behind their starburst curve (R_V = 4.05), the ionized gas behind a Milky-Way
#: extinction curve (R_V = 3.1). In tau_V: tau_V(gas) / tau_V(stars) =
#: 3.1 / (0.44 x 4.05) = 1.74.
CALZETTI00_GAS_RATIO = 3.1 / (0.44 * 4.05)


def gas_ratio_tau(p, xp):
    """tau_V of a nebular-gas screen tied to the diffuse screen:
    ``dust_gas_ratio * dust2`` (module level, so components holding it pickle)."""
    return p["dust_gas_ratio"] * p["dust2"]


def calzetti00_attenuation(agn=None, gas_curve="f99", **kwargs):
    """``DustAttenuation`` with Calzetti et al.'s (2000) prescription: stars
    behind the Calzetti curve with ``dust2`` (tau_V per pixel), nebular lines and
    nebular continuum behind a Milky-Way curve (``gas_curve``: "f99", Fitzpatrick
    1999, or "ccm89") with tau_V = ``dust_gas_ratio`` x ``dust2``
    (``dust_gas_ratio`` defaults to :data:`CALZETTI00_GAS_RATIO`; fix it in the
    parameter configuration), no birth-cloud screen on any channel (fix ``dust1``
    at 0: it is declared but unused). ``agn``: a ``Screen`` for the AGN (e.g.
    ``Screen("dust4", "temple21_qso")``), applied as before on top of the
    diffuse screen unless ``channel_screens`` says otherwise. Further keyword
    arguments go to ``DustAttenuation``; ``channel_screens`` entries given there
    override the ones set here."""
    screens = {"gas": Screen(gas_ratio_tau, gas_curve,
                             params=(Parameter("dust_gas_ratio", CALZETTI00_GAS_RATIO, "",
                                               "tau_V(gas) / tau_V(stars)"),))}
    if agn is not None:
        screens["agn"] = agn
    screens.update(kwargs.pop("screens", None) or {})
    channels = {"stellar_young": ("diffuse",), "neb_young": ("gas",), "neb_old": ("gas",),
                "nebc_young": ("gas",), "nebc_old": ("gas",)}
    channels.update(kwargs.pop("channel_screens", None) or {})
    buckets = {"gas": "diffuse"}
    buckets.update(kwargs.pop("screen_buckets", None) or {})
    return DustAttenuation("calzetti", birth="dust1", screens=screens, channel_screens=channels,
                           screen_buckets=buckets, **kwargs)


@dataclass
class Screen:
    """One attenuating screen.

    Parameters
    ----------
    tau : str or callable
        Parameter name for tau_V, or ``f(p, xp) -> (n_pix,)``.
    curve : str
        Key of ``CURVES``.
    index : str, float or None
        Parameter name or constant for the curve's ``"index"`` shape
        parameter (sugar for ``shape={"index": ...}``).
    params : tuple of Parameter
        Parameters to declare (defaults for ``tau``/``index``/``shape`` names
        not covered by the curve's own defaults).
    shape : dict, optional
        Maps additional curve shape-parameter names (anything in
        ``CURVES[curve][1]`` other than ``"index"``, e.g. ``"R_V"``,
        ``"bump"``) to a parameter name, a constant, or ``f(p, xp)``.
    f_unobscured : str, float, callable or None
        Non-uniform screen covering fraction (Lower et al. 2022): with this
        set, transmission is ``f + (1-f) exp(-tau)`` instead of
        ``exp(-tau)``; ``f=0`` (the default when set to a bare parameter
        with default 0) reproduces the uniform screen.
    """
    tau: object
    curve: str = "power_law"
    index: object = None
    params: tuple = ()
    shape: dict = field(default_factory=dict)
    f_unobscured: object = None


DEFAULT_CHANNEL_SCREENS = {
    "stellar_young": ("diffuse", "birth"),
    "stellar_old": ("diffuse",),
    "neb_young": ("diffuse", "birth"),
    "neb_old": ("diffuse",),
    "nebc_young": ("diffuse", "birth"),
    "nebc_old": ("diffuse",),
    "stellar_nosplit": ("diffuse",),   # intrinsic emulator without young/old split
    "agn": ("diffuse", "agn"),
    "agn_torus": ("diffuse",),         # FSPS: torus seen through dust2
    "agn_lines": (),          # Prospector adds AGN lines unattenuated
    "agn_broad": ("diffuse", "agn"),     # broad-line region: seen like the disk
    "agn_feii": ("diffuse", "agn"),
    "agn_balmer": ("diffuse", "agn"),
    "agn_scattered": (),      # AGNScatteredLight: unattenuated, as Stepney+24
}

#: screen name -> the L_absorbed_* bucket it feeds (task 3.1 split); screens
#: not listed here default to the "diffuse" bucket (with a one-time warning).
_DEFAULT_SCREEN_BUCKET = {"diffuse": "diffuse", "birth": "birth", "agn": "agn"}

#: physical peel order for splitting L_absorbed: light leaves the birth cloud
#: first, then any AGN (dust4) screen, then the diffuse ISM.
_DEFAULT_BUCKET_ORDER = ("birth", "agn", "diffuse")


class DustAttenuation(Stage):
    """Attenuate intrinsic channels with FSPS-style screens.

    Parameters
    ----------
    curve : str
        Curve for the ``diffuse`` screen (``"kc13"`` = Prospector-alpha).
        Every shape parameter the curve declares (``CURVES[curve][1]``) is
        auto-wired to a parameter named ``"dust_index"`` for ``"index"``
        (as before) or ``f"dust_{name}"`` for any other shape name (e.g.
        ``curve="ccm89"`` gets free parameters ``dust_R_V``, ``dust_bump``).
    birth : {"ratio", "dust1"}
        ``dust1 = dust_ratio * dust2`` (Prospector-alpha / the stock emulator)
        or a free ``dust1`` parameter.
    channel_screens : dict, optional
        Overrides of ``DEFAULT_CHANNEL_SCREENS``, channel -> tuple of screens.
        Channels not listed and not pre-attenuated get ``("diffuse",)``.
    screens : dict, optional
        Extra or replacement ``Screen`` definitions, e.g. a separate AGN
        diffuse screen ``{"diffuse_agn": Screen("dust2_agn", "kc13", "dust_index")}``.
    energy_balance : list of str, optional
        Channels whose absorbed luminosity counts in ``L_absorbed`` (and the
        ``L_absorbed_*`` split).  Default: every channel this stage attenuates.
    screen_buckets : dict, optional
        Overrides/extends ``{"diffuse": "diffuse", "birth": "birth", "agn":
        "agn"}`` mapping each screen name to one of the three
        ``L_absorbed_*`` buckets, for custom screens (e.g. a second diffuse
        screen with its own curve).  Unmapped screens default to "diffuse".
    bucket_order : tuple, optional
        Physical peel order for the bucket split; default
        ``("birth", "agn", "diffuse")`` (see the module docstring).
    line_tau_scale : str, True or None
        If set, an extra free parameter (name, or "line_tau_scale" if
        ``True``) multiplying tau for *line* channels only (default 1, a
        no-op); disabled (no extra parameter) when ``None`` (the default).

    Provides ``L_absorbed``, ``L_absorbed_birth``, ``L_absorbed_diffuse``,
    ``L_absorbed_agn`` (Lsun, per pixel; each only computed if some component
    uses it) and ``tau_diffuse`` (callable ``wave -> (n_pix, n_wave)`` optical
    depth of the diffuse screen, used for dust self-absorption).
    """

    def __init__(self, curve="kc13", birth="ratio", channel_screens=None,
                 screens=None, energy_balance=None, screen_buckets=None,
                 bucket_order=_DEFAULT_BUCKET_ORDER, line_tau_scale=None,
                 name="dust"):
        super().__init__(name=name)
        self.provides = ["L_absorbed", "L_absorbed_birth", "L_absorbed_diffuse",
                         "L_absorbed_agn", "tau_diffuse"]
        self.energy_balance = energy_balance
        if curve not in CURVES:
            raise ValueError(f"Unknown curve {curve!r}; options: {list(CURVES)}")
        if birth == "ratio":
            birth_screen = Screen(birth_ratio_tau, "power_law", "dust1_index",
                                  params=(Parameter("dust_ratio", 1.0, "", "tau_1 / tau_2"),))
        elif birth == "dust1":
            birth_screen = Screen("dust1", "power_law", "dust1_index",
                                  params=(Parameter("dust1", 0.0, "tau_V", "birth-cloud optical depth"),))
        else:
            raise ValueError("birth must be 'ratio' or 'dust1'")
        curve_shapes = CURVES[curve][1]
        diffuse_index = "dust_index" if "index" in curve_shapes else None
        diffuse_shape = {n: f"dust_{n}" for n in curve_shapes if n != "index"}
        self.screens = {
            "diffuse": Screen("dust2", curve, diffuse_index, shape=diffuse_shape),
            "birth": birth_screen,
            "agn": Screen("dust4", "power_law", "dust4_index"),
        }
        self.screens.update(screens or {})
        self.channel_screens = dict(DEFAULT_CHANNEL_SCREENS)
        self.channel_screens.update(channel_screens or {})
        self._screen_buckets_arg = screen_buckets
        self.bucket_order = tuple(bucket_order)
        self.line_tau_scale = "line_tau_scale" if line_tau_scale is True else line_tau_scale

        defaults = {"dust2": 0.0, "dust_index": 0.0, "dust1_index": -1.0,
                    "dust4": 0.0, "dust4_index": -0.8}
        declared = {}

        def declare(pname, dflt):
            if pname not in declared:
                declared[pname] = Parameter(pname, defaults.get(pname, dflt))

        for s in self.screens.values():
            for spec in s.params:
                declared[spec.name] = spec
            curve_defaults = CURVES.get(s.curve, (None, {}))[1]
            if isinstance(s.tau, str):
                declare(s.tau, 0.0)
            if isinstance(s.index, str):
                declare(s.index, curve_defaults.get("index", 0.0))
            if isinstance(s.f_unobscured, str):
                declare(s.f_unobscured, 0.0)
            for shape_name, key in s.shape.items():
                if isinstance(key, str):
                    declare(key, curve_defaults.get(shape_name, 0.0))
        if isinstance(self.line_tau_scale, str):
            declare(self.line_tau_scale, 1.0)
        self.parameters = list(declared.values())
        self._apply = {}
        self._static = {}

    def setup(self, model):
        self._apply = {}
        for ch, (cname, info) in model.channels.items():
            if ch in self.channel_screens:
                scr = tuple(self.channel_screens[ch])
            elif info.attenuated:
                continue
            else:
                warnings.warn(f"DustAttenuation: channel '{ch}' has no screen "
                              f"mapping; applying ('diffuse',)")
                scr = ("diffuse",)
            unknown = [s for s in scr if s not in self.screens]
            if unknown:
                raise ValueError(f"Unknown screens {unknown} for channel {ch}")
            if scr:
                self._apply[ch] = scr
        self._model = model
        from .dust_emission import _nu_weights
        self._w_nu = _nu_weights(model.wave)
        eb = self.energy_balance
        self._eb = set(self._apply) if eb is None else set(eb) & set(self._apply)

        self.screen_bucket = dict(_DEFAULT_SCREEN_BUCKET)
        self.screen_bucket.update(self._screen_buckets_arg or {})
        self._channel_buckets = {}
        warned = set()
        for ch, scr in self._apply.items():
            groups = OrderedDict()
            for s in scr:
                b = self.screen_bucket.get(s)
                if b is None:
                    if s not in warned:
                        warnings.warn(f"DustAttenuation: screen '{s}' has no "
                                      f"L_absorbed_* bucket mapping; using 'diffuse'")
                        warned.add(s)
                    b = "diffuse"
                groups.setdefault(b, []).append(s)
            self._channel_buckets[ch] = OrderedDict(
                (b, groups[b]) for b in self.bucket_order if b in groups)

    def _tau_v(self, screen_name, p, xp):
        s = self.screens[screen_name]
        return s.tau(p, xp) if callable(s.tau) else p[s.tau]

    def _tau(self, screen_name, wave, p, xp, is_line=False):
        s = self.screens[screen_name]
        tau_v = self._tau_v(screen_name, p, xp)
        shape = {}
        if s.index is not None:
            shape["index"] = _resolve_shape(s.index, tau_v, p, xp)
        for name, val in s.shape.items():
            shape[name] = _resolve_shape(val, tau_v, p, xp)
        tau = curve_tau(s.curve, wave, tau_v, None, xp, shape=shape)
        if is_line and self.line_tau_scale is not None:
            scale = _resolve_shape(self.line_tau_scale, tau_v, p, xp)
            tau = tau * scale[..., None]
        return tau

    def __call__(self, p, q, ctx, xp):
        out = Output()
        cache = {}
        trans_cache = {}
        consumed = getattr(self, "consumed", ())
        need_labs = "L_absorbed" in consumed
        need_split = {b: f"L_absorbed_{b}" in consumed for b in ("birth", "agn", "diffuse")}
        any_split = any(need_split.values())
        labs = 0.0
        labs_bucket = {"birth": 0.0, "agn": 0.0, "diffuse": 0.0}

        def tau_of(s, key, wave, is_line):
            ck = (s, key)
            if ck not in cache:
                cache[ck] = self._tau(s, wave, p, xp, is_line=is_line)
            return cache[ck]

        def trans_of(s, key, wave, is_line):
            ck = (s, key)
            if ck not in trans_cache:
                tau = tau_of(s, key, wave, is_line)
                T = xp.exp(-tau)
                scr = self.screens[s]
                if scr.f_unobscured is not None:
                    f = _resolve_shape(scr.f_unobscured, self._tau_v(s, p, xp), p, xp)
                    T = f[..., None] + (1 - f[..., None]) * T
                trans_cache[ck] = T
            return trans_cache[ck]

        for ch, scr in self._apply.items():
            if ch in ctx.continuum:
                key, wave, is_cont = "__cont__", ctx.wave, True
            elif ch in ctx.lines:
                key, wave, is_cont = ch, ctx.line_wave(ch), False
            else:
                continue
            is_line = not is_cont
            uniform = all(self.screens[s].f_unobscured is None for s in scr)
            use_fast = is_cont and ctx.is_log[ch] and uniform and not (any_split and ch in self._eb)

            if use_fast:
                tau = 0.0
                for s in scr:
                    tau = tau + tau_of(s, key, wave, is_line=False)
                out.continuum[ch] = ctx.continuum[ch] - tau
                if need_labs and ch in self._eb:
                    labs = labs + matmul(ctx.lin(ch) * (1 - xp.exp(-tau)),
                                         self.const("_w_nu", xp), xp)
                continue

            lin = ctx.lin(ch) if is_cont else ctx.lines[ch]
            remaining = lin
            want = (need_labs or any_split) and ch in self._eb
            for b, names in self._channel_buckets[ch].items():
                bt = 1.0
                for s in names:
                    bt = bt * trans_of(s, key, wave, is_line)
                if want:
                    absorbed = remaining * (1 - bt)
                    contrib = (matmul(absorbed, self.const("_w_nu", xp), xp) if is_cont
                              else xp.sum(absorbed, axis=1))
                    if need_labs:
                        labs = labs + contrib
                    if need_split[b]:
                        labs_bucket[b] = labs_bucket[b] + contrib
                remaining = remaining * bt
            if is_cont:
                out.continuum_lin[ch] = remaining
            else:
                out.lines[ch] = remaining

        out.quantities["L_absorbed"] = labs * xp.ones(ctx.n_pix) if need_labs else None
        for b in ("birth", "agn", "diffuse"):
            out.quantities[f"L_absorbed_{b}"] = (
                labs_bucket[b] * xp.ones(ctx.n_pix) if need_split[b] else None)
        out.quantities["tau_diffuse"] = lambda wave: self._tau("diffuse", wave, p, xp)
        return out

    def describe(self):
        rows = [f"{ch}: {' + '.join(s)}" for ch, s in self._apply.items()]
        return "attenuates " + ("; ".join(rows) if rows else "nothing")


# ---------------------------------------------------------------------------
# Derived parameterisations (task 5)
# ---------------------------------------------------------------------------

def cf00_dust_derived(tau_v_total="tau_V_total", mu="mu", input="tau_v", name="cf00_mu"):
    """Charlot & Fall (2000) ``mu`` parameterisation -> ``dust2``, ``dust1``.

    ``mu`` is the fraction of the *young*-star (< t_bc) optical depth that
    comes from the diffuse ISM screen alone (CF00's tau_V^ISM / tau_V^total)::

        dust2 = mu * tau_V_total          # diffuse (all stars)
        dust1 = (1 - mu) * tau_V_total    # extra, birth-cloud only

    Exact for this framework's screens, which are additive in tau (the
    birth-cloud screen stacks on top of the diffuse one for young channels,
    ``DEFAULT_CHANNEL_SCREENS``), independent of which curve either screen
    uses -- CF00 itself is two power laws, but the ``dust2``/``dust1`` split
    is purely a tau-budget statement.  Use with ``DustAttenuation(birth="dust1")``
    so ``dust1`` is read directly rather than derived again from ``dust_ratio``.

    ``input="av"`` reads an A_V (mag) instead of tau_V, via
    ``tau_V = A_V / 1.0857`` (``A_V = (2.5/ln10) tau_V``).
    """
    def f(p, q, xp):
        tv = p[tau_v_total] / 1.0857 if input == "av" else p[tau_v_total]
        m = p[mu]
        return {"dust2": m * tv, "dust1": (1 - m) * tv}

    units = "mag" if input == "av" else "tau_V"
    params = [Parameter(tau_v_total, 1.0, units, "CF00 total (young) attenuation"),
             Parameter(mu, 0.6, "", "CF00 ISM (diffuse) / total attenuation ratio")]
    return Derived(f, parameters=params, outputs_params=["dust2", "dust1"], name=name)


def bagpipes_dust_derived(type="Calzetti", av="Av", eta="eta", n="n", delta="delta",
                          bump="B", name="bagpipes_dust"):
    """Bagpipes ``dust`` component -> this framework's parameters (see the
    Bagpipes docs, ``model_components.html#dust``, read for this mapping).

    ``Av`` (mag) is Bagpipes' diffuse (ISM, i.e. > t_bc) attenuation;
    ``eta`` multiplies it for stars younger than ``t_bc`` (Bagpipes default
    10 Myr, matching this framework's stellar young/old split), i.e. young
    stars see a *total* ``eta * Av``, using the *same* dust law for both
    components. Young channels here see diffuse + birth screens, additive in
    tau, so the birth screen carries the excess ``(eta - 1) * Av``::

        dust2 = Av / 1.0857          # tau_V, diffuse screen
        dust_ratio = eta - 1         # birth screen = dust_ratio * dust2 (birth="ratio")

    This is only an *exact* reproduction of Bagpipes' eta scaling if the
    birth screen also uses the same curve (and shape parameters) as the
    diffuse one -- this framework's default birth screen is a fixed
    ``power_law`` with ``dust1_index=-1`` regardless of ``curve=``, so for
    exact parity also pass a matching birth screen, e.g. for
    ``type="Calzetti"``::

        DustAttenuation(curve="calzetti", birth="ratio",
                        screens={"birth": Screen(birth_ratio_tau, "calzetti")})

    with the default birth screen, ``eta`` still free-scales the birth-cloud
    optical depth but through a different (power-law) curve than Bagpipes'
    ``type``, so magnitudes will differ.

    ``type``: ``"Calzetti"`` -> ``calzetti``; ``"Cardelli"`` -> ``ccm89``
    (R_V=3.1); ``"SMC"`` -> ``g03_smc`` (Bagpipes uses Pei 1992's SMC curve;
    ``g03_smc`` is the closest curve this module carries, not a bit-exact
    match); ``"CF00"`` -> ``power_law`` with Bagpipes' slope ``n`` (default
    -0.7, i.e. ``dust_index = n``); ``"Salim"`` -> ``salim18`` with
    Bagpipes' ``delta``, ``B`` (i.e. ``dust_index = delta``, ``dust_bump = B``).
    """
    def f(p, q, xp):
        tv = p[av] / 1.0857
        res = {"dust2": tv, "dust_ratio": p[eta] - 1.0}
        if type == "CF00":
            res["dust_index"] = p[n]
        elif type == "Salim":
            res["dust_index"] = p[delta]
            res["dust_bump"] = p[bump]
        return res

    params = [Parameter(av, 1.0, "mag", "Bagpipes diffuse A_V"),
             Parameter(eta, 1.0, "", "Bagpipes young-star (< t_bc) A_V multiplier")]
    outputs = ["dust2", "dust_ratio"]
    if type == "CF00":
        params.append(Parameter(n, -0.7, "", "Bagpipes CF00 power-law slope"))
        outputs.append("dust_index")
    elif type == "Salim":
        params += [Parameter(delta, 0.0, "", "Bagpipes Salim slope"),
                  Parameter(bump, 0.0, "", "Bagpipes Salim bump amplitude")]
        outputs += ["dust_index", "dust_bump"]
    return Derived(f, parameters=params, outputs_params=outputs, name=name)
