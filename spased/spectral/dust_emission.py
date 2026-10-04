"""Dust emission by energy balance (Draine & Li 2007 templates, as FSPS).

The luminosity absorbed by the ``DustAttenuation`` stage, ``L_absorbed``, is
re-emitted with a DL07 spectrum ``S(lambda; qpah, Umin, gamma)``::

    S = (1 - gamma) S_delta(Umin) + gamma S_powerlaw(Umin -> 1e6)

bilinearly interpolated in ``duste_qpah`` and ``duste_umin`` (clamped, no
extrapolation).  FSPS lets the dust emission be re-absorbed by the diffuse
screen and iterates until converged; that iteration has the closed form::

    L_dust(lambda) = S(lambda) T(lambda) L_absorbed / int S T dnu,
    T = exp(-tau_diffuse)

which is what is computed here (exact, differentiable).  The templates only
start at 1 micron, as in FSPS.

Other models use the same energy-balance normalisation, with a selectable
energy source (``L_absorbed`` or the split ``L_absorbed_birth`` /
``L_absorbed_diffuse`` / ``L_absorbed_agn`` from ``DustAttenuation``):
:class:`ModifiedBlackbody`, :class:`Casey12`, :class:`TwoComponentDust`
(MAGPHYS-like) and :class:`NDTemplateDust` (any ``nd_template`` table).
"""

import os
import json

import numpy as np

from .base import Emitter, Parameter, ChannelInfo, Output, LN_FLOOR, LN10, safe_log
from ..sources.constants import lightspeed

__all__ = ["DustEmission", "DEFAULT_DUST_EMISSION_TABLE", "ln_planck_nu",
           "ModifiedBlackbody", "Casey12", "TwoComponentDust", "NDTemplateDust",
           "nd_multilinear"]

DEFAULT_DUST_EMISSION_TABLE = os.path.join(os.path.dirname(__file__), "data",
                                           "dust_emission_dl07.npz")


def _nu_weights(wave):
    """Trapezoid weights w such that sum(w * L_nu) = int L_nu dnu."""
    nu = lightspeed / np.asarray(wave, dtype=float)
    w = np.zeros_like(nu)
    d = np.abs(np.diff(nu))
    w[:-1] += d / 2
    w[1:] += d / 2
    return w


class DustEmission(Emitter):
    """Re-emit ``L_absorbed`` in the IR with DL07 templates (energy balance).

    Parameters: ``duste_umin`` (1.0), ``duste_qpah`` (4.0, per cent),
    ``duste_gamma`` (1e-3) -- Prospector's ``dust_emission`` defaults.
    Requires ``L_absorbed`` and ``tau_diffuse`` (from ``DustAttenuation``).
    Channel ``dust_emission`` is final (not attenuated again).  Provides
    ``log_dust_mass`` (FSPS convention, M_dust/M_H = 0.01, log10 Msun).
    """

    def __init__(self, table=None, channel="dust_emission", name="dust_emission"):
        super().__init__(name=name)
        path = table or DEFAULT_DUST_EMISSION_TABLE
        with np.load(path, allow_pickle=False) as d:
            self._twave = np.asarray(d["wave"], dtype=float)
            self._qpah = np.asarray(d["qpah"], dtype=float)
            self._umin = np.asarray(d["umin"], dtype=float)
            self._S = np.asarray(d["S"], dtype=float)          # (nq, nu, 2, n_tw)
            self.meta = json.loads(str(d["meta"])) if "meta" in d.files else {}
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", True)}
        self.parameters = [
            Parameter("duste_umin", 1.0, "", "minimum radiation field (DL07)"),
            Parameter("duste_qpah", 4.0, "per cent", "PAH mass fraction"),
            Parameter("duste_gamma", 1e-3, "", "fraction in the power-law U component"),
        ]
        self.requires = ["L_absorbed", "tau_diffuse"]
        self.provides = ["log_dust_mass"]

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates between table rows."""
        return {"duste_qpah": self._qpah, "duste_umin": self._umin}

    def setup(self, model):
        wave = model.wave
        if np.any(np.diff(wave) <= 0):
            raise ValueError("DustEmission needs an increasing wavelength grid")
        nq, nu_, _, ntw = self._S.shape
        flat = self._S.reshape(nq * nu_ * 2, ntw)
        # FSPS: linear interpolation onto the grid, zero blueward of 1 micron.
        # Only the IR part of the grid is ever computed.
        self._i_ir = int(np.searchsorted(wave, self._twave.min()))
        self._wave_ir = wave[self._i_ir:]
        on = np.array([np.interp(self._wave_ir, self._twave, row, left=0.0, right=0.0)
                       for row in flat])
        scale = flat.max()                                     # keep float32-friendly
        self._scale = scale
        self._S_model = (on / scale).reshape(nq * nu_, 2, len(self._wave_ir))
        self._S_native = (flat / scale).reshape(nq * nu_, 2, ntw)
        self._w_native = _nu_weights(self._twave)

    def _mix(self, table, p, xp):
        """Bilinear (qpah, Umin) interpolation and gamma mixing -> (n_pix, n)."""
        q, u = p["duste_qpah"], p["duste_umin"]
        gq, gu = xp.asarray(self._qpah), xp.asarray(self._umin)
        iq = xp.clip(xp.searchsorted(gq, q, side="right") - 1, 0, len(self._qpah) - 2)
        iu = xp.clip(xp.searchsorted(gu, u, side="right") - 1, 0, len(self._umin) - 2)
        fq = xp.clip((q - gq[iq]) / (gq[iq + 1] - gq[iq]), 0.0, 1.0)
        fu = xp.clip((u - gu[iu]) / (gu[iu + 1] - gu[iu]), 0.0, 1.0)
        g = xp.clip(p["duste_gamma"], 0.0, 1.0)
        nu_ = len(self._umin)
        out = 0.0
        for dq, wq in ((0, 1 - fq), (1, fq)):
            for du, wu in ((0, 1 - fu), (1, fu)):
                rows = table[(iq + dq) * nu_ + (iu + du)]          # (n_pix, 2, n)
                mix = (1 - g)[:, None] * rows[:, 0] + g[:, None] * rows[:, 1]
                out = out + (wq * wu)[:, None] * mix
        return out

    def __call__(self, p, q, ctx, xp):
        S_model = self._mix(self.const("_S_model", xp, lambda: self._S_model), p, xp)
        S_nat = self._mix(self.const("_S_native", xp, lambda: self._S_native), p, xp)
        w_nat = self.const("_w_native", xp)
        tau_fn = q["tau_diffuse"]
        T_nat = xp.exp(-tau_fn(self._twave))      # (n_pix, n_template_wave)
        T_ir = xp.exp(-tau_fn(self._wave_ir))
        norm_st = xp.sum(S_nat * T_nat * w_nat[None, :], axis=1)
        norm_s = xp.sum(S_nat * w_nat[None, :], axis=1)
        labs = xp.maximum(q["L_absorbed"], 0.0)
        lnu_ir = S_model * T_ir * (labs / xp.maximum(norm_st, 1e-300))[:, None]
        lnu = xp.concatenate([xp.zeros((ctx.n_pix, self._i_ir)), lnu_ir], axis=1)
        # FSPS: mdust = 3.21e-3 / (4 pi) * L_abs / int S dnu  (S in file units)
        mdust = 3.21e-3 / (4 * np.pi) * labs / (norm_s * self._scale)
        return Output(continuum_lin={self.channel: lnu},
                      quantities={"log_dust_mass": safe_log(mdust, xp=xp) / LN10})


# ---------------------------------------------------------------------------
# analytic and N-D template models
# ---------------------------------------------------------------------------

_HC_K_AA = 1.438777e8          # h c / k in Angstrom Kelvin


def ln_planck_nu(wave, T, xp):
    """ln B_nu(T) up to a constant, float32-safe: ``-3 ln(lambda) - x - ln(1 - e^-x)``.

    ``x = hc / (lambda k T)``; ``ln(1 - e^-x)`` is evaluated as
    ``ln(-expm1(-x))``, so there is no overflow for large ``x`` (Wien side)
    and no cancellation for small ``x`` (Rayleigh-Jeans side).

    Parameters
    ----------
    wave : (n_wave,) Angstrom
    T : (n_pix,) Kelvin
    """
    lw = xp.log(xp.asarray(wave) / 1e4)
    x = _HC_K_AA / (xp.asarray(wave)[None, :] * T[:, None])
    return -3.0 * lw[None, :] - x - xp.log(-xp.expm1(-x))


def _ln_one_minus_exp(tau, xp):
    """ln(1 - e^-tau), accurate for small and large tau."""
    return xp.log(-xp.expm1(-tau))


def nd_multilinear(table, axes, xs, xp, mix=None):
    """Multilinear, clamped interpolation of ``table`` (prod(len(axes)), F) -> (n_pix, F).

    ``xs`` are per-pixel coordinates, one per axis.  The axis with index
    ``mix`` (length 2) is instead mixed linearly with weight ``clip(x, 0, 1)``.
    Cost 2**len(axes) row gathers.
    """
    shape = [len(a) for a in axes]
    strides = np.cumprod([1] + shape[::-1])[::-1][1:]
    idx, wts = [], []
    for k, (ax, x) in enumerate(zip(axes, xs)):
        if k == mix:
            g = xp.clip(x, 0.0, 1.0)
            idx.append((0, 1))
            wts.append((1 - g, g))
            continue
        gx = xp.asarray(np.asarray(ax, dtype=float))
        i = xp.clip(xp.searchsorted(gx, x, side="right") - 1, 0, len(ax) - 2)
        f = xp.clip((x - gx[i]) / (gx[i + 1] - gx[i]), 0.0, 1.0)
        idx.append((i, i + 1))
        wts.append((1 - f, f))
    out = 0.0
    for corner in range(2**len(axes)):
        flat_i, w = 0, 1.0
        for k in range(len(axes)):
            bit = (corner >> k) & 1
            flat_i = flat_i + idx[k][bit] * int(strides[k])
            w = w * wts[k][bit]
        out = out + w[:, None] * table[flat_i]
    return out


class _EnergyBalanceEmitter(Emitter):
    """Normalise a per-pixel shape ``S(lambda)`` so that it re-emits the chosen energy.

    ``L_nu = S T E / int S T dnu`` with ``T = exp(-tau_diffuse)`` if
    ``self_absorption`` (the closed form of FSPS's iteration, as in
    :class:`DustEmission`) else 1, and ``E`` the sum of the ``energy``
    quantities.  Computed only at ``lambda >= lam_min``.
    """

    needs_full_ir = True      # normalised over the model grid's IR

    def __init__(self, energy, self_absorption, lam_min, channel, name):
        super().__init__(name=name)
        self.energy = (energy,) if isinstance(energy, str) else tuple(energy)
        self.self_absorption = self_absorption
        self.lam_min = lam_min
        self.channel = channel
        self.channels = {channel: ChannelInfo("continuum", True)}
        self.requires = list(self.energy) + (["tau_diffuse"] if self_absorption else [])

    def setup(self, model):
        wave = model.wave
        if np.any(np.diff(wave) <= 0):
            raise ValueError(f"{self.name} needs an increasing wavelength grid")
        self._i_ir = int(np.searchsorted(wave, self.lam_min))
        self._wave_ir = wave[self._i_ir:]
        self._w_ir = _nu_weights(wave)[self._i_ir:]

    def ln_shape(self, p, xp):
        """(n_pix, n_ir) unnormalised ln S on ``self._wave_ir``."""
        raise NotImplementedError

    def _energy(self, q, xp):
        e = 0.0
        for name in self.energy:
            e = e + q[name]
        return xp.maximum(e, 0.0)

    def _normalised(self, ln_s, q, xp):
        ln_s = ln_s - xp.max(ln_s, axis=1, keepdims=True)
        s = xp.exp(ln_s)
        if self.self_absorption:
            s = s * xp.exp(-q["tau_diffuse"](self._wave_ir))
        norm = xp.sum(s * self.const("_w_ir", xp)[None, :], axis=1)
        return s * (self._energy(q, xp) / xp.maximum(norm, 1e-30))[:, None]

    def _pad(self, lnu_ir, n_pix, xp):
        return xp.concatenate([xp.zeros((n_pix, self._i_ir)), lnu_ir], axis=1)

    def __call__(self, p, q, ctx, xp):
        lnu = self._normalised(self.ln_shape(p, xp), q, xp)
        return Output(continuum_lin={self.channel: self._pad(lnu, ctx.n_pix, xp)})


class ModifiedBlackbody(_EnergyBalanceEmitter):
    """Single-temperature modified blackbody, energy-balanced.

    ``S = nu^beta B_nu(T)`` (optically thin, ``lambda0=None``) or
    ``S = (1 - exp(-(lambda0/lambda)^beta)) B_nu(T)`` (general opacity, tau = 1
    at ``lambda0`` in micron; Casey 2012 uses 200 um).  Parameters
    ``dust_temp`` [K] (35) and ``dust_beta`` (1.6); use ``rename_params`` to
    combine several instances.
    """

    def __init__(self, lambda0=None, energy="L_absorbed", self_absorption=False,
                 lam_min=1e4, channel="dust_mbb", name="dust_mbb"):
        super().__init__(energy, self_absorption, lam_min, channel, name)
        self.lambda0 = lambda0
        self.parameters = [Parameter("dust_temp", 35.0, "K", "dust temperature"),
                           Parameter("dust_beta", 1.6, "", "emissivity index")]

    def ln_shape(self, p, xp):
        lnb = ln_planck_nu(self._wave_ir, p["dust_temp"], xp)
        lw = xp.log(self.const("_wave_ir", xp) / 1e4)[None, :]
        beta = p["dust_beta"][:, None]
        if self.lambda0 is None:
            return lnb - beta * lw
        tau = xp.exp(beta * (np.log(self.lambda0) - lw))
        return lnb + _ln_one_minus_exp(tau, xp)


# Casey (2012) Table 1: lambda_c = [(b1 + b2 alpha)^-2 + (b3 + b4 alpha) T]^-1 [um],
# for the general-opacity MBB with lambda0 = 200 um.
_CASEY_B = (26.68, 6.246, 1.905e-4, 7.243e-5)


class Casey12(_EnergyBalanceEmitter):
    """Casey (2012) far-IR modified blackbody plus a mid-IR power law.

    ``S = f(lambda) + f(lambda_c) (lambda/lambda_c)^alpha exp(-(lambda/lambda_c)^2)``
    with ``f`` the general-opacity MBB (``lambda0`` = 200 um) or optically
    thin (``lambda0=None``), and ``lambda_c`` from Casey's Table 1 fit (where
    the power law takes over).  Parameters ``dust_temp`` [K] (35),
    ``dust_beta`` (1.6), ``alpha_mir`` (2.0), CIGALE's ``casey2012`` defaults.
    No PAH features: poor for MIRI/IRAC 8 um bands.
    """

    def __init__(self, lambda0=200.0, energy="L_absorbed", self_absorption=False,
                 lam_min=1e4, channel="dust_casey", name="dust_casey"):
        super().__init__(energy, self_absorption, lam_min, channel, name)
        self.lambda0 = lambda0
        self.parameters = [Parameter("dust_temp", 35.0, "K", "dust temperature"),
                           Parameter("dust_beta", 1.6, "", "emissivity index"),
                           Parameter("alpha_mir", 2.0, "", "mid-IR power-law slope")]

    def _ln_f(self, lw_um, T, beta, xp):
        """ln MBB at ln(lambda/um) ``lw_um`` (any broadcastable shape)."""
        x = _HC_K_AA / (1e4 * xp.exp(lw_um) * T)
        lnb = -3.0 * lw_um - x - xp.log(-xp.expm1(-x))
        if self.lambda0 is None:
            return lnb - beta * lw_um
        return lnb + _ln_one_minus_exp(xp.exp(beta * (np.log(self.lambda0) - lw_um)), xp)

    def ln_shape(self, p, xp):
        b1, b2, b3, b4 = _CASEY_B
        T = p["dust_temp"][:, None]
        beta = p["dust_beta"][:, None]
        alpha = p["alpha_mir"][:, None]
        lw = xp.log(self.const("_wave_ir", xp) / 1e4)[None, :]
        lam_c = 1.0 / ((b1 + b2 * alpha)**-2 + (b3 + b4 * alpha) * T)
        llc = xp.log(lam_c)
        ln_bb = self._ln_f(lw, T, beta, xp)
        ln_pl = self._ln_f(llc, T, beta, xp) + alpha * (lw - llc) - xp.exp(2 * (lw - llc))
        m = xp.maximum(ln_bb, ln_pl)
        return m + xp.log(xp.exp(ln_bb - m) + xp.exp(ln_pl - m))


class TwoComponentDust(_EnergyBalanceEmitter):
    """MAGPHYS-like two-component dust emission (da Cunha, Charlot & Elbaz 2008).

    Birth clouds re-emit ``L_absorbed_birth``: PAH (fraction ``bc_xi_pah``),
    hot mid-IR (``bc_xi_mir``: equal-luminosity MBBs at 130 and 250 K,
    beta = 1.5) and warm dust (the rest, MBB at ``bc_temp_warm`` 30-60 K,
    beta = 1.5).  The diffuse ISM re-emits ``L_absorbed_diffuse``: cold dust
    (``ism_xi_cold``, MBB at ``ism_temp_cold`` 15-25 K, beta = 2) and the rest
    as PAH : hot MIR : warm (45 K) = 0.550 : 0.275 : 0.175, as in da Cunha+08.
    MAGPHYS's ``f_mu`` is not a parameter: it follows from the attenuation
    split.  MBBs are optically thin, no self-absorption.

    The PAH shape is the q_PAH-dependent part of the DL07 table at U = 1,
    ``S(q_max) - S(q_min)`` (clipped, lambda < 30 um): an approximation to the
    M17 PAH spectrum MAGPHYS uses.
    """

    def __init__(self, table=None, lam_min=1e4, channel="dust_2comp", name="dust_2comp"):
        super().__init__(("L_absorbed_birth", "L_absorbed_diffuse"), False, lam_min,
                         channel, name)
        self._table = table or DEFAULT_DUST_EMISSION_TABLE
        self.parameters = [
            Parameter("bc_xi_pah", 0.1, "", "PAH fraction of birth-cloud dust luminosity"),
            Parameter("bc_xi_mir", 0.2, "", "hot mid-IR fraction of birth-cloud dust luminosity"),
            Parameter("bc_temp_warm", 45.0, "K", "birth-cloud warm dust temperature"),
            Parameter("ism_xi_cold", 0.7, "", "cold fraction of ISM dust luminosity"),
            Parameter("ism_temp_cold", 20.0, "K", "ISM cold dust temperature")]

    def setup(self, model):
        super().setup(model)
        with np.load(self._table, allow_pickle=False) as d:
            twave = np.asarray(d["wave"], dtype=float)
            umin = np.asarray(d["umin"], dtype=float)
            S = np.asarray(d["S"], dtype=float)                 # (nq, nu, 2, n_tw)
        iu = int(np.argmin(np.abs(umin - 1.0)))
        pah = np.clip(S[-1, iu, 0] - S[0, iu, 0], 0.0, None)
        pah[twave > 3e5] = 0.0
        pah = np.interp(self._wave_ir, twave, pah, left=0.0, right=0.0)
        norm = np.sum(pah * self._w_ir)
        self._pah = pah / norm if norm > 0 else pah
        w = self._wave_ir
        hot = [np.exp(self._ln_mbb_np(w, T, 1.5)) for T in (130.0, 250.0)]
        hot = [h / np.sum(h * self._w_ir) for h in hot]
        self._hot = 0.5 * (hot[0] + hot[1])
        warm = np.exp(self._ln_mbb_np(w, 45.0, 1.5))
        self._warm45 = warm / np.sum(warm * self._w_ir)

    @staticmethod
    def _ln_mbb_np(wave, T, beta):
        x = _HC_K_AA / (wave * T)
        ln = -3 * np.log(wave / 1e4) - x - np.log(-np.expm1(-x)) - beta * np.log(wave / 1e4)
        return ln - ln.max()

    def _mbb_unit(self, T, beta, xp):
        """Optically thin MBB normalised to unit integral over nu, (n_pix, n_ir)."""
        lw = xp.log(self.const("_wave_ir", xp) / 1e4)[None, :]
        ln = ln_planck_nu(self._wave_ir, T, xp) - beta * lw
        s = xp.exp(ln - xp.max(ln, axis=1, keepdims=True))
        return s / xp.sum(s * self.const("_w_ir", xp)[None, :], axis=1, keepdims=True)

    def __call__(self, p, q, ctx, xp):
        l_bc = xp.maximum(q["L_absorbed_birth"], 0.0)
        l_ism = xp.maximum(q["L_absorbed_diffuse"], 0.0)
        pah = self.const("_pah", xp)[None, :]
        hot = self.const("_hot", xp)[None, :]
        warm45 = self.const("_warm45", xp)[None, :]
        xp_pah = xp.clip(p["bc_xi_pah"], 0.0, 1.0)
        xp_mir = xp.clip(p["bc_xi_mir"], 0.0, 1.0 - xp_pah)
        xp_w = 1.0 - xp_pah - xp_mir
        warm = self._mbb_unit(p["bc_temp_warm"], 1.5, xp)
        bc = ((xp_pah * l_bc)[:, None] * pah + (xp_mir * l_bc)[:, None] * hot
              + (xp_w * l_bc)[:, None] * warm)
        xc = xp.clip(p["ism_xi_cold"], 0.0, 1.0)
        cold = self._mbb_unit(p["ism_temp_cold"], 2.0, xp)
        rest = (1.0 - xc) * l_ism
        ism = ((xc * l_ism)[:, None] * cold + (0.550 * rest)[:, None] * pah
               + (0.275 * rest)[:, None] * hot + (0.175 * rest)[:, None] * warm45)
        return Output(continuum_lin={self.channel: self._pad(bc + ism, ctx.n_pix, xp)})


class NDTemplateDust(_EnergyBalanceEmitter):
    """Energy-balanced dust emission from any ``nd_template`` table.

    Multilinear, clamped interpolation over every table axis; an axis named
    in ``mix_axis`` (length 2, e.g. DL-type delta-U and power-law-U
    components) is instead mixed linearly with the parameter ``mix_param``.
    Axis ``a`` is driven by the parameter ``params.get(a, prefix + a)``.

    Parameters
    ----------
    table : str
        Registry name (``$SPASED_DATA/dust_emission/<table>.npz``) or a path.
    params : dict, optional
        axis name -> parameter name.
    defaults : dict, optional
        parameter name -> default value (else the axis midpoint).
    """

    def __init__(self, table, params=None, prefix="duste_", defaults=None,
                 mix_axis=None, mix_param="duste_gamma", energy="L_absorbed",
                 self_absorption=True, channel="dust_emission", name="dust_emission"):
        from . import data
        path = table if (table.endswith(".npz") or os.sep in table) else \
            data.table_path("dust_emission", table)
        arrays, self.meta = data.load_table(path, schema="nd_template")
        names = [str(a) for a in arrays["axis_names"]]
        self._axes = [np.asarray(arrays[a], dtype=float) for a in names]
        self._values = np.asarray(arrays["values"], dtype=float)
        self._twave = np.asarray(arrays["wave"], dtype=float)
        super().__init__(energy, self_absorption, float(self._twave.min()), channel, name)
        self._mix = names.index(mix_axis) if mix_axis is not None else None
        params, defaults = dict(params or {}), dict(defaults or {})
        self._pnames = []
        self.parameters = []
        for k, (a, ax) in enumerate(zip(names, self._axes)):
            if k == self._mix:
                self._pnames.append(mix_param)
                self.parameters.append(Parameter(mix_param, defaults.get(mix_param, 0.0), "",
                                                 f"mixing weight of {a}[1]"))
                continue
            pn = params.get(a, prefix + a)
            self._pnames.append(pn)
            self.parameters.append(Parameter(pn, defaults.get(pn, float(ax[len(ax) // 2])),
                                             "", f"template axis {a}"))

    def interpolation_nodes(self):
        """Parameter -> nodes at which this component interpolates between table rows."""
        return {pn: ax for k, (pn, ax) in enumerate(zip(self._pnames, self._axes))
                if k != self._mix}

    def setup(self, model):
        super().setup(model)
        v = self._values.reshape(-1, len(self._twave))
        on = np.array([np.interp(self._wave_ir, self._twave, r, left=0.0, right=0.0) for r in v])
        self._scale = max(float(on.max()), 1e-300)
        self._flat = on / self._scale

    def ln_shape(self, p, xp):
        xs = [p[pn] for pn in self._pnames]
        out = nd_multilinear(self.const("_flat", xp), self._axes, xs, xp, mix=self._mix)
        return safe_log(out, xp=xp)                    # relative to the template peak
