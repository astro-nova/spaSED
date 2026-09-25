"""Targeted FSPS/emulator diagnostics, run in the fitting environment.

These checks compare predictions; they do not fit or rescale a spectrum,
change the emulator parameter map, or modify a fitted parameter vector.
"""

import json
from importlib.metadata import PackageNotFoundError, version

import numpy as np


def diagnose_component_sed(model, theta, sps, components, pixel):
    """Print and return a single-pixel normalization/decomposition report.

    Run this where FSPS and the trained emulator are installed. It evaluates
    one emulator spectrum and several FSPS totals, without decomposing an
    aperture or rerunning inference. The alternative input conventions are
    diagnostic hypotheses, not corrections applied to either model.

    Parameters are extracted in the same way as ``component_sed``. The
    standard 14-input Prospector-alpha emulator is required for the input
    convention comparisons. ``components`` is a ProspectorAlphaComponents.

    The returned report includes the actual FSPS switches and libraries,
    requested versus internally formed mass, raw continuum ratios by
    wavelength range, UV dust/AGN fractions, and a repeatability check after
    toggling the components. FSPS is left at the selected pixel's full model.
    """
    from ..models.jax_scene_model import (
        _unpack_scene_params, _scene_zred, _log_flux_normalization)
    from ..models.transforms import logsfr_ratios_to_masses

    iy, ix = model._check_pixel(pixel)
    k = iy * model.pixel_grid.n_x + ix
    theta = np.array(theta, dtype=float, copy=True)
    params, pixel_params = _unpack_scene_params(
        theta, model._shared_param_names, model._spatial_param_names,
        model.theta_index, model.config_dict)
    params = {name: np.atleast_1d(np.asarray(value, dtype=float))
              for name, value in params.items()}
    selected = {}
    for name in model._shared_param_names:
        value = params[name]
        selected[name] = value[0] if value.size == 1 else value
    for name in model._spatial_param_names:
        npp = model._spatial_n_per_pixel[name]
        selected[name] = params[name].reshape(model._n_pix, npp)[k]
    zred = float(_scene_zred(params))
    norm = np.exp(np.broadcast_to(
        np.asarray(_log_flux_normalization(params, zred), dtype=float),
        (model._n_pix,))[k])
    batch = np.asarray(sps.build_theta_batch(pixel_params), dtype=float)
    native = batch[0 if batch.shape[0] == 1 else k]
    mapping = {name: index for name, index, _ in sps._param_map}
    if (native.size != 14 or mapping.get("logzsol") != 0
            or mapping.get("gas_logz") != 12
            or mapping.get("logsfr_ratios") != slice(1, 7)):
        raise ValueError("This diagnostic requires the Prospector-alpha input layout")

    emu_wave, emulator = model._weighted_spectrum(theta, sps, [k], [1.0])
    rest_wave = np.asarray(components.wavelengths, dtype=float)
    fsps_wave = rest_wave * (1 + zred)
    base = components.fsps_params(selected, zred)

    def comparison(spectrum):
        fsps_on_emu = np.interp(emu_wave, fsps_wave, spectrum * norm,
                                left=np.nan, right=np.nan)
        valid = ((fsps_on_emu > 0) & (emulator > 0)
                 & np.isfinite(fsps_on_emu) & np.isfinite(emulator))
        ratio = np.full_like(emulator, np.nan, dtype=float)
        ratio[valid] = np.log(fsps_on_emu[valid]) - np.log(emulator[valid])
        result = {}
        for name, lo, hi in (("uv", 1200., 4000.),
                             ("optical", 4000., 11000.),
                             ("ir", 11000., 300000.)):
            use = valid & (emu_wave / (1 + zred) >= lo)
            use &= emu_wave / (1 + zred) < hi
            if not np.any(use):
                result[name] = None
                continue
            offset = float(np.median(ratio[use]))
            result[name] = {
                "median_FSPS_over_emulator": float(np.exp(offset)),
                "median_abs_log_residual_after_scale": float(
                    np.median(np.abs(ratio[use] - offset))),
            }
        return result

    def uv_fraction(part, total):
        use = ((rest_wave >= 1200.) & (rest_wave < 3000.) & (total > 0)
               & np.isfinite(total) & np.isfinite(part))
        if not np.any(use):
            return None
        fraction = part[use] / total[use]
        return {"min": float(fraction.min()),
                "median": float(np.median(fraction)),
                "max": float(fraction.max())}

    full = components._spectrum(base)
    ssp = components.basis.ssp
    switches = ("imf_type", "imf_lower_limit", "imf_upper_limit", "dust_type",
                "dust_tesc", "dust1_index", "dust1", "dust2", "dust_index",
                "logzsol", "gas_logz", "fagn", "agn_tau",
                "duste_umin", "duste_qpah",
                "duste_gamma", "gas_logu", "add_dust_emission",
                "add_neb_emission", "add_neb_continuum", "nebemlineinspec",
                "add_igm_absorption", "sigma_smooth", "compute_light_ages")
    try:
        fsps_version = version("fsps")
    except PackageNotFoundError:
        fsps_version = "unknown"
    report = {
        "fsps_version": fsps_version,
        "pixel": [iy, ix], "zred": zred,
        "selected_parameters": selected,
        "emulator_native_inputs": native,
        "fsps_parameters": base,
        "fsps_libraries": ssp.libraries,
        "fsps_switches": {name: ssp.params[name] for name in switches
                          if name in ssp.params.all_params},
        "requested_formed_mass": float(np.sum(base["mass"])),
        "fsps_formed_mass": getattr(ssp, "formed_mass", None),
        "fsps_surviving_mass": ssp.stellar_mass,
        "input_convention_comparisons": {"current": comparison(full)},
    }
    try:
        no_agn = components._spectrum(base, fagn=0.)
        attenuated = components._spectrum(base, fagn=0., add_dust_emission=False)
        report["rest_UV_1200_3000A_fraction"] = {
            "dust_emission": uv_fraction(no_agn - attenuated, full),
            "agn": uv_fraction(full - no_agn, full),
            "attenuated_stars_and_nebular": uv_fraction(attenuated, full),
        }
        native_metals = dict(base, logzsol=float(native[0]),
                             gas_logz=float(native[12]))
        native_sfh = dict(base, mass=logsfr_ratios_to_masses(
            logmass=0., logsfr_ratios=native[1:7], agebins=base["agebins"]))
        both = dict(native_metals, mass=native_sfh["mass"])
        for name, variant in (
                ("native_metallicity_inputs_interpreted_as_log10", native_metals),
                ("native_SFR_inputs_interpreted_as_log10", native_sfh),
                ("both_native_inputs_interpreted_as_log10", both)):
            report["input_convention_comparisons"][name] = comparison(
                components._spectrum(variant))
    finally:
        repeated = components._spectrum(base)
    use = (full > 0) & np.isfinite(full) & np.isfinite(repeated)
    report["repeat_full_max_relative_change"] = (
        float(np.max(np.abs(repeated[use] / full[use] - 1)))
        if np.any(use) else None)

    def plain(value):
        if isinstance(value, dict):
            return {name: plain(item) for name, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(item) for item in value]
        if isinstance(value, np.ndarray):
            return plain(value.tolist())
        if isinstance(value, np.generic):
            return plain(value.item())
        if isinstance(value, bytes):
            return value.decode(errors="replace")
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    report = plain(report)
    print(json.dumps(report, indent=2, allow_nan=False))
    return report
