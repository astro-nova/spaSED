"""Speculator (Alsing et al. 2020) emulators as a ModelComponents emitter.

Conventions of the stock ``trained_models/prospector_alpha`` networks,
verified against python-fsps (see ``MODULAR_SPECTRAL_MODEL.md``):

* output: ln F_nu in maggies of 1 Msun formed at 10 pc, i.e.
  ``ln L_nu[Lsun/Hz] + ln(to_cgs_at_10pc / 3631 Jy)`` (= +29.81), rest frame;
  dust attenuation, dust emission, AGN torus and nebular *continuum* are
  included, nebular *lines* are not.
* inputs (14): logzsol [log10], logsfr_ratios x6 [log10], sqrt(dust2),
  dust_index, dust_ratio (tau1/tau2), ln fagn, ln agn_tau, gas_logz [log10],
  zred (sets the continuity age bins through ``zred_to_agebins``).

The pickles are read with a stub for TensorFlow's ``ListWrapper`` so neither
TensorFlow nor the ``speculator`` package is needed, and the forward pass is
written once for numpy and jax.numpy.
"""

import os
import pickle
from collections import namedtuple

import numpy as np

from .base import (Emitter, Parameter, ChannelInfo, Output, OPTIONAL, LN10,
                   LN_FLOOR, backend_const, matmul)
from .attenuation import curve_tau
from .sfh import continuity_sfr_young
from ..sources.constants import to_cgs_at_10pc, jansky_cgs, lightspeed

__all__ = ["EmulatorInput", "PROSPECTOR_ALPHA_INPUTS", "load_speculator_weights",
           "speculator_forward", "SpeculatorContinuum", "LN_MAGGIES_10PC_OFFSET",
           "ln_floor", "sqrt_pos", "INTRINSIC_FIXED_INPUTS"]

#: ln(maggies of 1 Lsun/Hz at 10 pc) -- subtract to go from emulator output to ln L_nu
LN_MAGGIES_10PC_OFFSET = float(np.log(to_cgs_at_10pc / (3631 * jansky_cgs)))

EmulatorInput = namedtuple("EmulatorInput", ["name", "index", "transform",
                                             "default", "units", "doc"])


def ln_floor(floor):
    """Transform x -> ln(max(x, floor))."""
    def f(x, xp):
        return xp.log(xp.maximum(x, floor))
    f.__name__ = f"ln_floor({floor:g})"
    return f


def sqrt_pos(x, xp):
    """Transform x -> sqrt(max(x, 0))."""
    return xp.sqrt(xp.maximum(x, 0.0))


PROSPECTOR_ALPHA_INPUTS = [
    EmulatorInput("logzsol", 0, None, None, "log10 Z/Zsun", "stellar metallicity"),
    EmulatorInput("logsfr_ratios", slice(1, 7), None, 0.0, "log10",
                  "continuity SFH: log10 SFR_j/SFR_j+1, youngest first"),
    EmulatorInput("dust2", 7, sqrt_pos, None, "tau_V", "diffuse dust optical depth"),
    EmulatorInput("dust_index", 8, None, 0.0, "", "KC13 power-law index"),
    EmulatorInput("dust_ratio", 9, None, 1.0, "", "tau_1 / tau_2 (birth cloud)"),
    EmulatorInput("fagn", 10, ln_floor(1e-5), 1e-5, "", "torus L / stellar L_bol"),
    EmulatorInput("agn_tau", 11, ln_floor(5.0), 20.0, "", "torus optical depth"),
    EmulatorInput("gas_logz", 12, None, 0.0, "log10 Z/Zsun", "gas-phase metallicity"),
    EmulatorInput("zred", 13, None, 0.0, "", "redshift (sets SFH age bins)"),
]

SUBMODELS = ("100_400", "400_1100", "1100_30000")

#: Inputs pinned in ``intrinsic=True`` mode: no dust (hence no dust emission)
#: and the torus at the training floor, leaving stars + nebular continuum.
INTRINSIC_FIXED_INPUTS = {"dust2": 0.0, "dust_index": 0.0, "dust_ratio": 0.0,
                          "fagn": 1e-5, "agn_tau": 20.0}


class _TFStubUnpickler(pickle.Unpickler):
    """Replace TensorFlow's ListWrapper by list so pickles load without TF."""

    def find_class(self, module, name):
        if module.startswith("tensorflow") and name == "ListWrapper":
            return list
        return super().find_class(module, name)


def load_speculator_weights(filename):
    """Load a speculator ``model.pkl`` (path with or without ``.pkl``).

    Returns
    -------
    dict of numpy arrays (float32) and metadata.
    """
    if not filename.endswith(".pkl"):
        filename = filename + ".pkl"
    with open(filename, "rb") as f:
        (W_, b_, alphas_, betas_,
         parameters_shift_, parameters_scale_,
         pca_shift_, pca_scale_,
         log_spectrum_shift_, log_spectrum_scale_,
         pca_transform_matrix_,
         n_parameters, n_wavelengths, wavelengths,
         n_pcas, n_hidden, n_layers, architecture) = _TFStubUnpickler(f).load()
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return {
        "W": [f32(w) for w in W_], "b": [f32(b) for b in b_],
        "alphas": [f32(a) for a in alphas_], "betas": [f32(b) for b in betas_],
        "parameters_shift": f32(parameters_shift_),
        "parameters_scale": f32(parameters_scale_),
        "pca_shift": f32(pca_shift_), "pca_scale": f32(pca_scale_),
        "log_spectrum_shift": f32(log_spectrum_shift_),
        "log_spectrum_scale": f32(log_spectrum_scale_),
        "pca_transform_matrix": f32(pca_transform_matrix_),
        "n_parameters": int(n_parameters), "n_wavelengths": int(n_wavelengths),
        "wavelengths": np.asarray(wavelengths, dtype=np.float64),
        "n_pcas": int(n_pcas), "n_hidden": n_hidden, "n_layers": int(n_layers),
        "architecture": architecture,
    }


def speculator_forward(theta, w, xp):
    """Speculator network: normalised input -> gated-linear MLP -> PCA -> log spectrum.

    ``w`` holds backend arrays with keys as in :func:`load_speculator_weights`.
    """
    x = (theta - w["parameters_shift"]) / w["parameters_scale"]
    n = len(w["W"])
    for i in range(n - 1):
        z = matmul(x, w["W"][i], xp) + w["b"][i]
        gate = 1.0 / (1.0 + xp.exp(-w["alphas"][i] * z))
        x = (w["betas"][i] + (1.0 - w["betas"][i]) * gate) * z
    x = matmul(x, w["W"][-1], xp) + w["b"][-1]
    pca = x * w["pca_scale"] + w["pca_shift"]
    return matmul(pca, w["pca_transform_matrix"], xp) * w["log_spectrum_scale"] \
        + w["log_spectrum_shift"]


class SpeculatorContinuum(Emitter):
    """Continuum from one or more stitched speculator networks.

    Parameters
    ----------
    model_dir : str
        Directory with sub-model folders (``submodels``), each holding ``model.pkl``.
    inputs : list of EmulatorInput
        Parameter -> network-input mapping.  Default: Prospector-alpha.
    n_inputs : int
    output_units : {"ln_maggies_10pc", "ln_Lnu", "ln_Llambda"}
        What the network outputs, per Msun formed.  Stock models:
        ``"ln_maggies_10pc"``.
    wave_range : (float, float), optional
        Keep only rest wavelengths in this range (Angstrom); PCA columns are
        sliced so the network gets cheaper.  5480-5520 AA is always kept.
    mass_param : {"auto", "logmass", "mass"}
        ``auto`` uses ``logmass`` if present, else ``mass``.
    sfh : {"continuity_zred", None} or callable
        How to provide ``sfr_young``.  ``"continuity_zred"`` = Prospector-alpha
        bins from ``zred``; a callable ``f(p, xp) -> (n_pix, 2)``; None = do
        not provide.
    baked_dust_curve : str
        Attenuation curve the network was trained with (used only to
        de-redden ``ln_L5500_intrinsic``).  Prospector-alpha: ``"kc13"``.
    attenuated : bool
        Whether the network output already includes dust (stock: True).
    channel : str
    intrinsic : bool
        Use the network only for the dust-free stellar (+ nebular continuum)
        spectrum: pins ``INTRINSIC_FIXED_INPUTS`` (dust2 = 0, torus at its
        floor), so dust attenuation, dust emission and the torus can come from
        ``DustAttenuation``, ``DustEmission`` and ``AGNTorus``.  Provides
        ``L_bol_star`` for ``AGNTorus("fagn")``.
    young_split : bool
        With ``intrinsic``: split the output into ``stellar_young`` (< 10 Myr
        stars + their nebular continuum, from exact FSPS tables per unit SFR)
        and ``stellar_old`` (the rest), so ``DustAttenuation`` can apply
        birth-cloud dust to the young part as FSPS does.  Otherwise a single
        ``stellar_nosplit`` channel gets the diffuse screen only.
    fixed_inputs : dict, optional
        Network inputs pinned to constants (not exposed as parameters).
    max_resolution : float, optional
        Bin the network output into bins no narrower than lambda / R.  The
        binning is folded into the PCA basis (bin-mean of ln L_nu), so the
        network itself outputs the coarse grid: no runtime cost, and every
        downstream module works on fewer points.  The stock optical network
        samples at 0.9 AA (R ~ 6000); for photometry R = 1000 changes
        magnitudes by < 0.003 (p99, FUV-W3), R = 500 by < 0.005 -- well below
        the emulator's own ~5% accuracy.  Default: no binning.
    """

    def __init__(self, model_dir=None, inputs=None, n_inputs=14,
                 output_units="ln_maggies_10pc", submodels=SUBMODELS,
                 wave_range=None, mass_param="auto", sfh="continuity_zred",
                 baked_dust_curve="kc13", attenuated=True, channel="stellar",
                 forward=None, wave=None, intrinsic=False, young_split=True,
                 young_table=None, nebular_continuum_table=None,
                 fixed_inputs=None, max_resolution=None, name="stellar"):
        super().__init__(name=name)
        self.inputs = list(inputs if inputs is not None else PROSPECTOR_ALPHA_INPUTS)
        self.n_inputs = n_inputs
        input_names = {inp.name for inp in self.inputs}
        self.fixed_inputs = dict(fixed_inputs or {})
        self.intrinsic = intrinsic
        self.young_split = intrinsic and young_split
        if intrinsic:
            for k, v in INTRINSIC_FIXED_INPUTS.items():
                if k in input_names:
                    self.fixed_inputs.setdefault(k, v)
            attenuated = False
            if channel == "stellar":
                channel = "stellar_nosplit"
        if output_units not in ("ln_maggies_10pc", "ln_Lnu", "ln_Llambda"):
            raise ValueError(f"unknown output_units {output_units!r}")
        self.output_units = output_units
        self.mass_param = mass_param
        self.sfh = sfh
        self.baked_dust_curve = baked_dust_curve
        self.channel = channel
        self._attenuated = attenuated
        if self.young_split:
            from .young import YoungStars
            from .nebular import NebularContinuum
            if "logzsol" not in input_names:
                raise ValueError("young_split needs a logzsol input")
            self._young = YoungStars(young_table)
            self._nebc = NebularContinuum(nebular_continuum_table)
            self.channels = {"stellar_young": ChannelInfo("continuum", False),
                             "stellar_old": ChannelInfo("continuum", False)}
        else:
            self.channels = {channel: ChannelInfo("continuum", attenuated)}

        if forward is not None:
            # externally supplied network (e.g. a legacy basis object)
            self._forward_ext = forward
            self._wave = np.asarray(wave, dtype=np.float64)
            self._subs = None
        else:
            if model_dir is None:
                raise ValueError("model_dir is required")
            self._forward_ext = None
            self._load(model_dir, submodels, wave_range, max_resolution)
        if forward is not None and max_resolution is not None:
            raise ValueError("max_resolution needs the networks (model_dir)")
        self.max_resolution = max_resolution
        self.wave_trimmed = wave_range is not None

        # --- parameter declarations ---
        names = {}
        for inp in self.inputs:
            if inp.name in self.fixed_inputs:
                continue
            n = (inp.index.stop - inp.index.start) if isinstance(inp.index, slice) else 1
            shared = inp.name == "zred"
            names[inp.name] = Parameter(inp.name, inp.default, inp.units, inp.doc,
                                        n=n, shared=shared)
        if mass_param in ("auto", "logmass"):
            names["logmass"] = Parameter(
                "logmass", OPTIONAL if mass_param == "auto" else None,
                "log10 Msun", "total stellar mass formed", amplitude="log10")
        if mass_param in ("auto", "mass"):
            names["mass"] = Parameter("mass", OPTIONAL if mass_param == "auto" else None,
                                      "Msun", "total stellar mass formed",
                                      amplitude="linear")
        if self.young_split:
            names["gas_logu"] = Parameter("gas_logu", -2.0, "log10 U",
                                          "ionisation parameter (young nebular continuum)")
        self.parameters = list(names.values())
        self._input_names = [inp.name for inp in self.inputs]

        self.provides = ["mass_formed", "ln_L5500", "ln_L5500_intrinsic"]
        if intrinsic:
            self.provides.append("L_bol_star")
        if "logzsol" in self._input_names:
            self.provides.append("logzsol")
        if self.young_split and sfh is None:
            raise ValueError("young_split needs an SFH provider (sfh=...)")
        if sfh is not None:
            if sfh == "continuity_zred" and not {"logsfr_ratios", "zred"} <= set(self._input_names):
                raise ValueError("sfh='continuity_zred' needs logsfr_ratios and zred inputs")
            self.provides.append("sfr_young")

    # ------------------------------------------------------------------
    @staticmethod
    def _bin_matrix(w, R):
        """dlambda-weighted bin-averaging matrix (n_fine, n_coarse), bins >= lambda/R."""
        n = len(w)
        dl = np.gradient(w) if n > 1 else np.ones(1)
        starts, i = [], 0
        while i < n:
            starts.append(i)
            j = i + 1
            while j < n and (w[j] - w[i]) < w[i] / R:
                j += 1
            i = j
        seg = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, n)))
        B = np.zeros((n, len(starts)))
        B[np.arange(n), seg] = dl
        B /= B.sum(axis=0, keepdims=True)
        return B

    def _load(self, model_dir, submodels, wave_range, max_resolution=None):
        subs = []
        for sm in submodels:
            w = load_speculator_weights(os.path.join(model_dir, sm, "model"))
            subs.append(w)
        raw = np.concatenate([s["wavelengths"] for s in subs])
        _, first = np.unique(raw, return_index=True)
        keep_global = np.zeros(raw.size, dtype=bool)
        keep_global[first] = True
        if wave_range is not None:
            lo, hi = wave_range
            keep_global &= (((raw >= lo) & (raw <= hi))
                            | ((raw >= 5480) & (raw <= 5520)))
        off = 0
        n_fine = 0
        self._subs = []
        waves = []
        for s in subs:
            nw = s["n_wavelengths"]
            keep = keep_global[off:off + nw]
            off += nw
            if not keep.any():
                continue
            s = dict(s)
            s["pca_transform_matrix"] = s["pca_transform_matrix"][:, keep]
            s["log_spectrum_shift"] = s["log_spectrum_shift"][keep]
            s["log_spectrum_scale"] = s["log_spectrum_scale"][keep]
            wk = s["wavelengths"][keep]
            n_fine += len(wk)
            if max_resolution is not None:
                # ln L = (pca @ M) * scale + shift is linear in the PCA
                # coefficients: fold the bin average into M and shift.
                B = self._bin_matrix(wk, float(max_resolution))
                M = s["pca_transform_matrix"].astype(np.float64) * s["log_spectrum_scale"][None, :]
                s["pca_transform_matrix"] = (M @ B).astype(np.float32)
                s["log_spectrum_shift"] = (s["log_spectrum_shift"] @ B).astype(np.float32)
                s["log_spectrum_scale"] = np.ones(B.shape[1], dtype=np.float32)
                wk = wk @ B
            waves.append(wk)
            self._subs.append(s)
        wave = np.concatenate(waves)
        self._n_fine = n_fine
        self._order = np.argsort(wave, kind="stable")
        self._wave = wave[self._order]
        self._sorted = bool(np.all(self._order == np.arange(wave.size)))

    @classmethod
    def from_basis(cls, basis, **kwargs):
        """Wrap a legacy ``SpeculatorBasis``/``JaxSpeculatorBasis``.

        Uses the basis' own forward pass and parameter map (1-argument
        transforms).  Output units follow the stock networks.
        """
        inputs = []
        for name, idx, tr in basis._param_map:
            f = None if tr is None else (lambda x, xp, _t=tr: _t(x))
            inputs.append(EmulatorInput(name, idx, f, 0.0, "", "legacy map"))
        kwargs.setdefault("sfh", "continuity_zred" if {"logsfr_ratios", "zred"} <=
                          {i.name for i in inputs} else None)
        return cls(inputs=inputs, n_inputs=basis._n_params,
                   forward=lambda theta, xp: basis.log_spectrum_batch(theta),
                   wave=basis.wavelengths, **kwargs)

    def wavelength_grid(self):
        return self._wave

    def setup(self, model):
        wave = model.wave
        if len(wave) != len(self._wave) or not np.allclose(wave, self._wave):
            raise ValueError("SpeculatorContinuum must define the model grid "
                             "(put it first or do not pass wave=)")
        i = np.searchsorted(self._wave, 5500.0)
        i = int(np.clip(i, 1, len(self._wave) - 1))
        w0, w1 = self._wave[i - 1], self._wave[i]
        self._i5500 = i
        self._f5500 = float((5500.0 - w0) / (w1 - w0))
        if self.intrinsic:
            from .dust_emission import _nu_weights
            self._w_nu = _nu_weights(wave)
        if self.young_split:
            self._young.setup_wave(wave)
            self._nebc.setup_wave(wave)
        if self.output_units == "ln_Llambda":
            self._ln_lam2_c = np.log(self._wave**2 / lightspeed)

    # ------------------------------------------------------------------
    def _weights(self, xp):
        key = ("_subs", "np" if xp is np else "jax")
        if key not in self._consts:
            conv = []
            for s in self._subs:
                c = {}
                for k in ("W", "b", "alphas", "betas"):
                    c[k] = [backend_const(a, xp) for a in s[k]]
                for k in ("parameters_shift", "parameters_scale", "pca_shift",
                          "pca_scale", "log_spectrum_shift", "log_spectrum_scale",
                          "pca_transform_matrix"):
                    c[k] = backend_const(s[k], xp)
                conv.append(c)
            self._consts[key] = conv
        return self._consts[key]

    def build_theta(self, p, n_pix, xp):
        """Network input matrix ``(n_pix, n_inputs)`` from per-pixel params."""
        cols = [None] * self.n_inputs
        for inp in self.inputs:
            if inp.name in self.fixed_inputs:
                n = (inp.index.stop - inp.index.start) if isinstance(inp.index, slice) else None
                v = xp.full((n_pix,) if n is None else (n_pix, n),
                            float(self.fixed_inputs[inp.name]))
            else:
                v = p[inp.name]
            if inp.name == "zred" or v.ndim == 0:
                v = xp.broadcast_to(v, (n_pix,))
            if inp.transform is not None:
                v = inp.transform(v, xp)
            if isinstance(inp.index, slice):
                for j, k in enumerate(range(inp.index.start, inp.index.stop)):
                    cols[k] = v[:, j]
            else:
                cols[inp.index] = v
        zero = xp.zeros(n_pix)
        cols = [zero if c is None else c for c in cols]
        return xp.stack(cols, axis=1)

    def log_spectrum(self, theta, xp):
        """Raw network output on the (trimmed) grid, units ``output_units`` per Msun."""
        if self._forward_ext is not None:
            return self._forward_ext(theta, xp)
        outs = [speculator_forward(theta, w, xp) for w in self._weights(xp)]
        s = xp.concatenate(outs, axis=-1)
        if not self._sorted:
            s = s[:, self._order]
        return s

    def ln_lnu_per_msun(self, theta, xp):
        s = self.log_spectrum(theta, xp)
        if self.output_units == "ln_maggies_10pc":
            return s - LN_MAGGIES_10PC_OFFSET
        if self.output_units == "ln_Llambda":
            return s + self.const("_ln_lam2_c", xp)[None, :]
        return s

    def __call__(self, p, q, ctx, xp):
        n_pix = ctx.n_pix
        theta = self.build_theta(p, n_pix, xp)
        ln_lnu = self.ln_lnu_per_msun(theta, xp)
        if "logmass" in p:
            ln_mass = p["logmass"] * LN10
        elif "mass" in p:
            ln_mass = xp.log(p["mass"])
        else:
            raise KeyError(f"{self.name}: needs 'logmass' or 'mass'")
        ln_lnu = xp.maximum(ln_lnu + ln_mass[:, None], LN_FLOOR)

        out = Output()
        qo = out.quantities
        qo["mass_formed"] = xp.exp(ln_mass)
        i, f = self._i5500, self._f5500
        ln5500 = (1 - f) * ln_lnu[:, i - 1] + f * ln_lnu[:, i]
        qo["ln_L5500"] = ln5500
        if self._attenuated and "dust2" in p:
            idx = p.get("dust_index", xp.zeros(n_pix))
            tau = curve_tau(self.baked_dust_curve, np.array([5500.0]),
                            p["dust2"], idx, xp)[:, 0]
            qo["ln_L5500_intrinsic"] = ln5500 + tau
        else:
            qo["ln_L5500_intrinsic"] = ln5500
        if "logzsol" in self.provides:
            qo["logzsol"] = p["logzsol"]
        if "sfr_young" in self.provides:
            if callable(self.sfh):
                qo["sfr_young"] = self.sfh(p, xp)
            else:
                logmass = p["logmass"] if "logmass" in p else xp.log10(p["mass"])
                qo["sfr_young"] = continuity_sfr_young(
                    logmass, p["logsfr_ratios"], p["zred"], xp=xp)

        if not self.young_split:
            out.continuum[self.channel] = ln_lnu
            if self.intrinsic:
                qo["L_bol_star"] = matmul(xp.exp(ln_lnu), self.const("_w_nu", xp), xp)
            return out

        # --- young/old split: young = (<10 Myr stars + their nebular continuum)
        total = xp.exp(ln_lnu)
        sfr = qo["sfr_young"]
        sfr0 = sfr[:, 0] if sfr.ndim == 2 else sfr
        z = p["logzsol"]
        x = (z, p["gas_logz"], p["gas_logu"])
        young = (self._young.lin_per_sfr(z, xp) + xp.exp(self._nebc.ln_per_sfr(0, x, xp))) \
            * sfr0[:, None]
        old = xp.maximum(total - young, 1e-4 * total)
        out.continuum_lin["stellar_young"] = young
        out.continuum_lin["stellar_old"] = old
        qo["L_bol_star"] = (matmul(total, self.const("_w_nu", xp), xp)
                            + sfr0 * self._young.lbol_below_per_sfr(z, xp))
        return out

    def describe(self):
        src = "external forward" if self._forward_ext is not None else \
            f"{len(self._subs)} sub-networks"
        txt = (f"speculator ({src}), output {self.output_units}, "
               f"{len(self._wave)} wavelengths")
        if self.max_resolution is not None:
            txt += f" (binned to R <= {self.max_resolution:g} from {self._n_fine})"
        if self.fixed_inputs:
            txt += "\nfixed inputs: " + ", ".join(f"{k}={v:g}" for k, v in self.fixed_inputs.items())
        if self.young_split:
            txt += "\nyoung/old split at 10 Myr (FSPS young-star + nebular-continuum tables)"
        return txt
