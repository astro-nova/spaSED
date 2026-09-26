"""
diagnostics.py -- Profiling and diagnostic tools for JAX NUTS fitting.

Provides utilities to:
1. Profile the forward model to identify computational bottlenecks.
2. Diagnose warmup issues (tiny step size, divergences) by inspecting
   the log posterior, gradient norms, and per-component contributions.
"""

import time
import numpy as np

import jax
import jax.numpy as jnp
from jax.scipy.signal import fftconvolve

from ..models.jax_scene_model import (
    jax_predict, _filter_project_all, _unpack_scene_params,
    _rebin, _luminosity_distance_mpc, PreparedFilterProjection,
    _spectral_model_fluxes,
)
from ..models.jax_priors import build_parameter_log_prior
from ..models.spatial_priors import SpatialPriorSet
from ..spectral.base import SpectralModel
from ..utils.jax_dtype import float_dtype as _float_dtype


__all__ = ["profile_forward_model", "diagnose_posterior"]


def profile_forward_model(model, observations, sps, theta=None, n_repeat=3):
    """Profile each stage of the JAX forward model and print timing results.

    Runs the forward model stages individually *without* JIT so you can
    identify which part dominates wall-clock time. Results include both
    single-call and averaged timings.

    Parameters
    ----------
    model : JaxSceneModel
        Configured model (with observations prepared).
    observations : list of ImageObservation
        The observation list.
    sps : SpectralModel or JaxSpeculatorBasis
        The JAX spectral source.
    theta : ndarray, optional
        Parameter vector. If None, uses ``model.theta``.
    n_repeat : int, optional
        Number of repetitions for timing. Default: 3.

    Returns
    -------
    timings : dict
        Dictionary of ``{stage_name: time_in_seconds}`` (averaged).
    """
    if theta is None:
        theta = model.theta
    theta_jax = jnp.array(theta, dtype=_float_dtype())

    # Ensure observations are prepared
    model.prepare_obs(observations, sps)

    obs_data_list = model._obs_data_cache
    theta_index = model.theta_index
    config_dict = model.config_dict
    shared_names = model._shared_param_names
    spatial_names = model._spatial_param_names
    spatial_npp = model._spatial_n_per_pixel
    n_pix = model._n_pix
    n_y = model.pixel_grid.n_y
    n_x = model.pixel_grid.n_x

    # --- Unpack parameters ---
    params, pixel_params = _unpack_scene_params(
        theta_jax, shared_names, spatial_names, theta_index, config_dict)

    timings = {}

    def _time(label, fn, n=n_repeat):
        """Time a function, blocking on JAX async dispatch."""
        # Warmup call (includes compile if first time)
        result = fn()
        if hasattr(result, 'block_until_ready'):
            result.block_until_ready()
        elif isinstance(result, (list, tuple)) and len(result) > 0:
            r = result[-1] if isinstance(result, list) else result[0]
            if hasattr(r, 'block_until_ready'):
                r.block_until_ready()

        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            result = fn()
            # Block to get accurate timing
            if hasattr(result, 'block_until_ready'):
                result.block_until_ready()
            elif isinstance(result, (list, tuple)) and len(result) > 0:
                r = result[-1] if isinstance(result, list) else result[0]
                if hasattr(r, 'block_until_ready'):
                    r.block_until_ready()
            times.append(time.perf_counter() - t0)
        avg = np.mean(times)
        timings[label] = avg
        return result

    projection = model._combined_filter_matrix
    zred_val = params.get("zred", jnp.array([0.0], dtype=_float_dtype()))
    zred = jnp.reshape(zred_val, (-1,))[0]

    if isinstance(sps, SpectralModel):
        # 1. Spectral model: every component (emulator, lines, dust, AGN) per pixel
        evaluate = jax.jit(lambda prm: sps.evaluate(prm, n_pix=n_pix, xp=jnp).lnu)
        _time("spectral_model_evaluate (jit)", lambda: evaluate(params))

        # 2. Normalization and filter projection (continuum and lines)
        project = jax.jit(lambda prm: _spectral_model_fluxes(prm, sps, projection, n_pix))
        all_phot = _time("spectral_model_to_photometry (jit)", lambda: project(params))
    else:
        # 1. Speculator: build theta batch
        theta_batch = _time("speculator_build_theta",
                            lambda: sps.build_theta_batch(pixel_params))

        # 2. Speculator: evaluate neural net
        spectrum_fn = (projection.spectrum_fn
                       if isinstance(projection, PreparedFilterProjection) else None)
        log_spec_batch = _time("speculator_nn_forward",
                               lambda: (spectrum_fn or sps.log_spectrum_batch)(theta_batch))

        # 3. Flux normalization (log-space), mirroring _compute_filter_fluxes
        def _normalize():
            lumdist = _luminosity_distance_mpc(zred)
            lumdist_safe = jnp.where(lumdist > 1e-5, lumdist, 1e-5)
            if "logmass" in params:
                log_mass = params["logmass"] * jnp.log(10.0)
            else:
                log_mass = jnp.log(params["mass"])
            log_norms = (log_mass
                         + jnp.log1p(zred)
                         - 2.0 * jnp.log(lumdist_safe * 1e5))
            return log_spec_batch + log_norms[:, None]

        log_fnu = _time("flux_normalization", _normalize)

        # 4. Batched filter projection (all filters in one matmul)
        weights = (projection.weights_at(zred)
                   if isinstance(projection, PreparedFilterProjection)
                   else projection)
        all_phot = _time("filter_project_all",
                         lambda: _filter_project_all(log_fnu, weights))
    combined_filter_matrix = projection

    # 5-6. Per-observation: PSF convolution, rebinning
    for i, obs_d in enumerate(obs_data_list):
        psf = obs_d["psf"]
        rebin_wy = obs_d["rebin_wy"]
        rebin_wx = obs_d["rebin_wx"]

        model_image = all_phot[:, i].reshape(n_y, n_x)

        _time(f"obs{i}_psf_convolve",
              lambda: fftconvolve(model_image, psf, mode='same'))

        convolved = fftconvolve(model_image, psf, mode='same')

        if obs_d.get("block_shape") is not None:
            _time(f"obs{i}_rebin",
                  lambda: convolved.reshape(obs_d["block_shape"]).sum(axis=(1, 3)))
        elif rebin_wy is not None:
            _time(f"obs{i}_rebin",
                  lambda: _rebin(convolved, rebin_wy, rebin_wx))

    # 7. Full forward model (for comparison)
    _time("full_forward_model",
          lambda: jax_predict(
              theta_jax, sps, obs_data_list,
              shared_names, spatial_names,
              theta_index, config_dict, n_y, n_x,
              combined_filter_matrix))

    # Print results
    print("\n=== Forward Model Profile ===")
    print(f"  Grid: {n_y}x{n_x} = {n_pix} pixels, "
          f"{len(obs_data_list)} observations")
    print(f"  Averaged over {n_repeat} calls (after 1 warmup call)\n")

    total = 0
    for label, t in timings.items():
        if label != "full_forward_model":
            total += t
        unit = "ms" if t < 1.0 else "s"
        val = t * 1000 if t < 1.0 else t
        print(f"  {label:30s}  {val:8.2f} {unit}")

    print(f"\n  {'sum of stages':30s}  "
          f"{total*1000:8.2f} ms" if total < 1 else
          f"\n  {'sum of stages':30s}  {total:8.2f} s")
    full = timings.get("full_forward_model", 0)
    print(f"  {'full_forward_model':30s}  "
          f"{full*1000:8.2f} ms" if full < 1 else
          f"  {'full_forward_model':30s}  {full:8.2f} s")

    return timings


def diagnose_posterior(model, observations, sps, spatial_priors=None,
                       theta=None):
    """Diagnose the log posterior at a given point to identify step-size issues.

    Evaluates and prints:
    - Log posterior value and each component (prior, likelihood, spatial prior)
    - Gradient norm (overall and per-parameter-group)
    - Parameter scale statistics (min, max, range per group)
    - Non-finite gradient count
    - Condition number proxy (ratio of largest to smallest gradient component)

    Parameters
    ----------
    model : JaxSceneModel
    observations : list of ImageObservation
    sps : SpectralModel or JaxSpeculatorBasis
    spatial_priors : SpatialPriorSet or list, optional
    theta : ndarray, optional
        Point to evaluate at. Default: ``model.theta``.

    Returns
    -------
    info : dict
        Diagnostic information dictionary.
    """
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    if theta is None:
        theta = model.theta
    theta_jax = jnp.array(theta, dtype=_float_dtype())

    # Reuse posterior validation for priors, dependencies and noise contracts.
    model.build_log_posterior_fn(observations, sps, spatial_priors=spatial_priors,
                                 include_transform_jacobian=False)

    obs_data_list = model._obs_data_cache
    theta_index = model.theta_index
    config_dict = model.config_dict
    shared_names = model._shared_param_names
    spatial_names = model._spatial_param_names
    spatial_npp = model._spatial_n_per_pixel
    n_pix = model._n_pix
    n_y = model.pixel_grid.n_y
    n_x = model.pixel_grid.n_x
    pix_scale = model.pixel_grid.pixel_scale

    # Precompute observation data
    obs_flux_list = [jnp.asarray(np.where(obs.mask, obs.flux, 0.0), dtype=_float_dtype())
                     for obs in observations]
    obs_unc_list = [jnp.array(obs.uncertainty, dtype=_float_dtype())
                    for obs in observations]
    obs_mask_list = [jnp.array(obs.mask, dtype=bool) for obs in observations]

    # Bounds
    bounds = []
    for k, inds in theta_index.items():
        prior = config_dict[k]["prior"]
        try:
            lo, hi = prior.bounds()
            lo = np.atleast_1d(lo)
            hi = np.atleast_1d(hi)
        except (NotImplementedError, AttributeError):
            n = inds.stop - inds.start
            lo = np.full(n, -np.inf)
            hi = np.full(n, np.inf)
        bounds.append((inds, jnp.array(lo), jnp.array(hi)))

    # --- Evaluate each component separately ---

    # Prior
    log_prior_fn = build_parameter_log_prior(config_dict, theta_index)

    # Likelihood
    def log_likelihood_fn(theta):
        predictions = jax_predict(
            theta, sps, obs_data_list,
            shared_names, spatial_names,
            theta_index, config_dict, n_y, n_x,
            model._combined_filter_matrix,
        )
        lnp = 0.0
        for pred, flux, unc, mask in zip(predictions, obs_flux_list,
                                         obs_unc_list, obs_mask_list):
            residual = (pred - flux) * mask
            var = unc**2
            safe_var = jnp.where(mask, var, 1.0)
            chi2 = jnp.sum(residual**2 / safe_var)
            # Theta-independent Gaussian normalization terms are omitted to match
            # JaxSceneModel.build_log_posterior_fn (see note there). This reports
            # the RAW (uncentered) lnp; a sampler run with centering reports
            # values offset by result["lnp_offset"].
            lnp = lnp - 0.5 * chi2
        return lnp

    # Spatial prior
    def log_spatial_fn(theta):
        if spatial_priors is None:
            return 0.0
        return spatial_priors.log_prior(theta, theta_index,
                                        spatial_names, spatial_npp,
                                        n_y, n_x, config_dict=config_dict)

    # Full posterior
    def log_posterior_fn(theta):
        return log_prior_fn(theta) + log_likelihood_fn(theta) + log_spatial_fn(theta)

    # Evaluate values
    lnp_prior = float(log_prior_fn(theta_jax))
    lnp_like = float(log_likelihood_fn(theta_jax))
    lnp_spatial = float(log_spatial_fn(theta_jax))
    lnp_total = lnp_prior + lnp_like + lnp_spatial

    # Compute gradient of the full posterior
    grad_fn = jax.grad(log_posterior_fn)
    grad = grad_fn(theta_jax)
    grad_np = np.array(grad)

    # Per-component gradients
    grad_like = np.array(jax.grad(log_likelihood_fn)(theta_jax))
    grad_spatial = np.array(jax.grad(log_spatial_fn)(theta_jax)) if spatial_priors is not None else np.zeros_like(grad_np)

    # Summary statistics
    grad_norm = float(np.linalg.norm(grad_np))
    n_nonfinite = int(np.sum(~np.isfinite(grad_np)))
    abs_grad = np.abs(grad_np)
    abs_grad_finite = abs_grad[np.isfinite(abs_grad)]

    info = {
        "lnp_prior": lnp_prior,
        "lnp_likelihood": lnp_like,
        "lnp_spatial": lnp_spatial,
        "lnp_total": lnp_total,
        "grad_norm": grad_norm,
        "n_nonfinite_grad": n_nonfinite,
        "grad": grad_np,
        "grad_likelihood": grad_like,
        "grad_spatial": grad_spatial,
    }

    # --- Print report ---
    print("\n=== Posterior Diagnostics ===")
    print(f"  theta shape: {theta_jax.shape}")
    print(f"  ndim: {theta_jax.size}\n")

    print("  Log posterior components:")
    print(f"    prior:          {lnp_prior:+.4e}")
    print(f"    likelihood:     {lnp_like:+.4e}")
    print(f"    spatial prior:  {lnp_spatial:+.4e}")
    print(f"    TOTAL:          {lnp_total:+.4e}\n")

    if not np.isfinite(lnp_total):
        print("  *** WARNING: log posterior is not finite! ***")
        if not np.isfinite(lnp_prior):
            print("    -> prior is -inf: theta is out of bounds")
            for k, inds in theta_index.items():
                vals = np.array(theta_jax[inds])
                prior = config_dict[k]["prior"]
                try:
                    lo, hi = prior.bounds()
                except (NotImplementedError, AttributeError):
                    continue
                lo, hi = np.atleast_1d(lo), np.atleast_1d(hi)
                oob = (vals < lo) | (vals > hi)
                if np.any(oob):
                    n_oob = int(oob.sum())
                    print(f"      {k}: {n_oob}/{len(vals)} out of bounds "
                          f"(range [{vals.min():.3e}, {vals.max():.3e}], "
                          f"bounds [{lo.min():.3e}, {hi.max():.3e}])")
        if not np.isfinite(lnp_like):
            print("    -> likelihood is not finite: check model predictions / uncertainties")
        print()

    print("  Gradient summary:")
    print(f"    total |grad|:   {grad_norm:.4e}")
    print(f"    non-finite:     {n_nonfinite} / {theta_jax.size}")
    if len(abs_grad_finite) > 0:
        gmax = float(abs_grad_finite.max())
        gmin_nz = float(abs_grad_finite[abs_grad_finite > 0].min()) if np.any(abs_grad_finite > 0) else 0.0
        print(f"    max |grad|:     {gmax:.4e}")
        print(f"    min |grad|>0:   {gmin_nz:.4e}")
        if gmin_nz > 0:
            print(f"    condition ~ratio: {gmax/gmin_nz:.1e}  "
                  f"(large values -> poorly scaled)")
            print("      NOTE: gradient ratio is a PRE-preconditioning proxy; "
                  "near a mode it is\n"
                  "      dominated by noise in flat directions. For the "
                  "geometry NUTS actually\n"
                  "      sees, use assess_inverse_mass_matrix(...) on your "
                  "estimated IMM.")
    print()

    print("  Per-parameter group:")
    print(f"    {'name':20s} {'n':>6s} {'|grad|':>12s} {'|grad_like|':>12s} "
          f"{'|grad_spat|':>12s} {'theta range':>24s}")
    print(f"    {'----':20s} {'---':>6s} {'------':>12s} {'----------':>12s} "
          f"{'----------':>12s} {'-----------':>24s}")

    param_info = {}
    for k, inds in theta_index.items():
        n = inds.stop - inds.start
        g = grad_np[inds]
        gl = grad_like[inds]
        gs = grad_spatial[inds]
        vals = np.array(theta_jax[inds])
        gnorm = float(np.linalg.norm(g))
        glnorm = float(np.linalg.norm(gl))
        gsnorm = float(np.linalg.norm(gs))
        vmin, vmax = float(vals.min()), float(vals.max())
        n_bad = int(np.sum(~np.isfinite(g)))

        flag = " !!NaN" if n_bad > 0 else ""
        print(f"    {k:20s} {n:6d} {gnorm:12.3e} {glnorm:12.3e} "
              f"{gsnorm:12.3e} [{vmin:+.3e}, {vmax:+.3e}]{flag}")

        param_info[k] = {
            "n": n, "grad_norm": gnorm,
            "grad_likelihood_norm": glnorm,
            "grad_spatial_norm": gsnorm,
            "theta_min": vmin, "theta_max": vmax,
            "n_nonfinite_grad": n_bad,
        }
    info["params"] = param_info

    # --- Summary warnings ---
    print()
    if n_nonfinite > 0:
        print("  *** WARNING: non-finite gradients detected. ***")
        print("    This is the most likely cause of a tiny step size.")
        print("    Check parameter bounds, uncertainty values, and model predictions.\n")

    if len(abs_grad_finite) > 0 and np.any(abs_grad_finite > 0):
        gmax = abs_grad_finite.max()
        gmin_nz = abs_grad_finite[abs_grad_finite > 0].min()
        if gmax / gmin_nz > 1e6:
            print("  *** WARNING: gradient condition ratio > 1e6. ***")
            print("    Parameter scales differ enormously. Consider reparameterizing")
            print("    (e.g., log-transform mass, or standardize parameters).\n")

    # Check per-observation residuals
    predictions = jax_predict(
        theta_jax, sps, obs_data_list,
        shared_names, spatial_names,
        theta_index, config_dict, n_y, n_x,
        model._combined_filter_matrix,
    )
    print("  Per-observation chi2:")
    for i, (pred, flux, unc, mask) in enumerate(
            zip(predictions, obs_flux_list, obs_unc_list, obs_mask_list)):
        residual = np.array((pred - flux) * mask)
        var = np.array(unc**2)
        safe_var = np.where(np.array(mask), var, 1.0)
        chi2 = float(np.sum(residual**2 / safe_var))
        n_data = int(np.sum(np.array(mask)))
        reduced_chi2 = chi2 / max(n_data, 1)
        pred_range = (float(np.array(pred).min()), float(np.array(pred).max()))
        flux_range = (float(np.array(flux).min()), float(np.array(flux).max()))
        print(f"    obs {i}: chi2={chi2:.2e}, n_pix={n_data}, "
              f"reduced_chi2={reduced_chi2:.2f}")
        print(f"           pred range: [{pred_range[0]:.3e}, {pred_range[1]:.3e}]")
        print(f"           data range: [{flux_range[0]:.3e}, {flux_range[1]:.3e}]")

    print()
    return info
