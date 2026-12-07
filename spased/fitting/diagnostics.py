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

from ..models.jax_scene_model import (
    jax_predict, _filter_project_all, _unpack_scene_params,
    _rebin, _luminosity_distance_mpc, PreparedFilterProjection,
    _spectral_model_fluxes, _fftconvolve_same,
)
from ..likelihood.image_noise import image_noise
from ..priors import SpatialPriorSet
from ..spectral.base import ModelComponents, is_model_components
from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity
from ..utils.observations import image_observations


__all__ = ["profile_forward_model", "diagnose_posterior", "compare_chains",
           "split_rhat", "summary_matrix"]


def profile_forward_model(model, observations, sps, theta=None, n_repeat=3):
    """Profile each stage of the JAX forward model and print timing results.

    Runs the forward model stages individually *without* JIT so you can
    identify which part dominates wall-clock time. Results include both
    single-call and averaged timings.

    Parameters
    ----------
    model : Model
        Configured model (with observations prepared).
    observations : ObservationSet or list of ImageObservation
        The observed bands.
    sps : ModelComponents or JaxSpeculatorBasis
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
    observations = image_observations(observations, model.pixel_grid)
    if theta is None:
        theta = model.theta
    theta_jax = jnp.array(theta, dtype=_float_dtype())

    # Ensure observations are prepared
    model.prepare_obs(observations, sps)

    obs_data_list = model._obs_data_cache
    layout = model.layout
    n_pix = layout.n_pix
    n_y, n_x = layout.grid_shape

    # --- Unpack parameters ---
    params, pixel_params = _unpack_scene_params(theta_jax, layout)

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

    if is_model_components(sps):
        # 1. Spectral model: every component (emulator, lines, dust, AGN) per pixel
        fit_sm = getattr(projection, "fit_sps", None) or sps   # trimmed fit grid
        evaluate = jax.jit(lambda prm: fit_sm.evaluate(prm, n_pix=n_pix, xp=jnp).lnu)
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
              lambda: _fftconvolve_same(model_image, psf, obs_d.get("psf_rfft")))

        convolved = _fftconvolve_same(model_image, psf, obs_d.get("psf_rfft"))

        if obs_d.get("block_shape") is not None:
            _time(f"obs{i}_rebin",
                  lambda: convolved.reshape(obs_d["block_shape"]).sum(axis=(1, 3)))
        elif rebin_wy is not None:
            _time(f"obs{i}_rebin",
                  lambda: _rebin(convolved, rebin_wy, rebin_wx))

    # 7. Full forward model (for comparison)
    _time("full_forward_model",
          lambda: jax_predict(theta_jax, sps, obs_data_list, layout,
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
    model : Model
    observations : ObservationSet or list of ImageObservation
    sps : ModelComponents or JaxSpeculatorBasis
    spatial_priors : SpatialPriorSet or list, optional
    theta : ndarray, optional
        Point to evaluate at. Default: ``model.theta``.

    Returns
    -------
    info : dict
        Diagnostic information dictionary.
    """
    observations = image_observations(observations, model.pixel_grid)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    if theta is None:
        theta = model.theta
    theta_jax = jnp.array(theta, dtype=_float_dtype())

    # Reuse posterior validation for priors, dependencies and noise contracts.
    model.build_log_posterior_fn(observations, sps, spatial_priors=spatial_priors,
                                 include_transform_jacobian=False)

    obs_data_list = model._obs_data_cache
    layout = model.layout
    theta_index = layout.theta_index

    # Precompute observation data (the scene likelihood's noise model)
    noise_list = [image_noise(obs, layout) for obs in observations]
    obs_flux_list = [noise.flux_image(obs)
                     for noise, obs in zip(noise_list, observations)]
    obs_w_list = [noise.weight_image(obs)
                  for noise, obs in zip(noise_list, observations)]

    # --- Evaluate each component separately ---

    # Prior
    log_prior_fn = layout.build_log_prior()

    # Likelihood
    def log_likelihood_fn(theta):
        predictions = jax_predict(theta, sps, obs_data_list, layout,
                                  model._combined_filter_matrix)
        lnp = 0.0
        for pred, flux, w in zip(predictions, obs_flux_list, obs_w_list):
            # Theta-independent Gaussian normalization terms are omitted to match
            # Model.build_log_posterior_fn (see note there). This reports
            # the RAW (uncentered) lnp; a sampler run with centering reports
            # values offset by result["lnp_offset"].
            lnp = lnp - 0.5 * jnp.sum(w * (pred - flux)**2)
        return lnp

    # Spatial prior
    def log_spatial_fn(theta):
        if spatial_priors is None:
            return 0.0
        return spatial_priors.log_prior(layout.unpack(theta), layout)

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
            all_lo, all_hi = layout.bounds()
            for k, inds in theta_index.items():
                vals = np.array(theta_jax[inds])
                lo, hi = all_lo[inds], all_hi[inds]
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
    predictions = jax_predict(theta_jax, sps, obs_data_list, layout,
                              model._combined_filter_matrix)
    print("  Per-observation chi2:")
    for i, (pred, flux, w, obs) in enumerate(
            zip(predictions, obs_flux_list, obs_w_list, observations)):
        chi2 = float(np.sum(np.asarray(w) * np.asarray(pred - flux)**2))
        n_data = int(np.sum(np.asarray(obs.mask)))
        reduced_chi2 = chi2 / max(n_data, 1)
        pred_range = (float(np.array(pred).min()), float(np.array(pred).max()))
        flux_range = (float(np.array(flux).min()), float(np.array(flux).max()))
        print(f"    obs {i}: chi2={chi2:.2e}, n_pix={n_data}, "
              f"reduced_chi2={reduced_chi2:.2f}")
        print(f"           pred range: [{pred_range[0]:.3e}, {pred_range[1]:.3e}]")
        print(f"           data range: [{flux_range[0]:.3e}, {flux_range[1]:.3e}]")

    print()
    return info


# ---------------------------------------------------------------------------
# Multi-chain comparison (multimodality detection)
# ---------------------------------------------------------------------------

def _ess(draws):
    """Bulk effective sample size of a scalar summary, ``(n_chains, n_draws)``."""
    import blackjax
    x = np.asarray(draws, dtype=np.float64)
    if x.shape[1] < 4:
        return np.nan
    return float(np.ravel(np.asarray(
        blackjax.diagnostics.effective_sample_size(jnp.asarray(x))))[0])


def split_rhat(draws):
    """Rank-normalized split R-hat of a scalar summary (Vehtari et al. 2021).

    Parameters
    ----------
    draws : array of shape ``(n_chains, n_draws)``

    Returns
    -------
    float
        The maximum of the bulk (rank-normalized) and tail (folded) split
        R-hat; NaN with fewer than 4 draws per chain.
    """
    from scipy.stats import norm, rankdata

    x = np.asarray(draws, dtype=np.float64)
    half = x.shape[1] // 2
    if half < 2:
        return np.nan
    split = np.concatenate([x[:, :half], x[:, -half:]], axis=0)

    def rhat(y):
        n = y.shape[1]
        w = y.var(axis=1, ddof=1).mean()
        b = n * y.mean(axis=1).var(ddof=1)
        if not np.isfinite(w) or w <= 0:
            return np.inf if b > 0 else 1.0
        return float(np.sqrt(((n - 1) / n * w + b / n) / w))

    def rank_normal(y):
        r = rankdata(y, method="average").reshape(y.shape)
        return norm.ppf((r - 0.375) / (y.size + 0.25))

    bulk = rhat(rank_normal(split))
    tail = rhat(rank_normal(np.abs(split - np.median(split))))
    return max(bulk, tail)


def _default_regions(model, n_regions=3):
    """Equal-count annuli around the logmass-weighted centre of the grid."""
    n_y, n_x = model.layout.grid_shape
    yy, xx = np.mgrid[0:n_y, 0:n_x]
    if "logmass" in model.layout.spatial_names:
        lm = np.asarray(model.get_pixel_map("logmass"), dtype=float).reshape(n_y, n_x)
        w = np.exp((lm - lm.max()) * np.log(10.0))
        cy, cx = float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())
    else:
        cy, cx = (n_y - 1) / 2, (n_x - 1) / 2
    r = np.hypot(yy - cy, xx - cx)
    edges = np.quantile(r, np.linspace(0, 1, n_regions + 1))
    names = {3: ["core", "mid", "outer"], 2: ["inner", "outer"]}.get(
        n_regions, [f"annulus{k}" for k in range(n_regions)])
    regions = {}
    for k, name in enumerate(names):
        hi = r <= edges[k + 1] if k == n_regions - 1 else r < edges[k + 1]
        regions[name] = (r >= edges[k]) & hi
    return regions


def summary_matrix(model, regions=None, params=None):
    """Linear map from physical theta to regional summaries.

    Returns ``A`` ``(ndim, n_summ)`` and the summary names: every free shared
    parameter, and the mean of every free spatial parameter (each component)
    over each region (default: the core / mid / outer annuli of
    :func:`compare_chains`). ``theta @ A`` gives
    the summaries.
    """
    layout = model.layout
    n_y, n_x = layout.grid_shape
    if regions is None:
        regions = _default_regions(model)
    cols, names = [], []
    all_idx = np.arange(model.ndim)
    for name in layout.shared_names:
        if name not in model.theta_index or (params and name not in params):
            continue
        idx = all_idx[model.theta_index[name]].reshape(-1)
        for c, i in enumerate(idx):
            col = np.zeros(model.ndim)
            col[i] = 1.0
            cols.append(col)
            names.append(name if idx.size == 1 else f"{name}_{c}")
    for name in layout.spatial_names:
        if name not in model.theta_index or (params and name not in params):
            continue
        shape = layout.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        field = all_idx[model.theta_index[name]].reshape(n_y, n_x, n_comp)
        for rname, mask in regions.items():
            mask = np.asarray(mask, dtype=bool).reshape(n_y, n_x)
            if not mask.any():
                continue
            for c in range(n_comp):
                col = np.zeros(model.ndim)
                col[field[mask, c]] = 1.0 / mask.sum()
                cols.append(col)
                names.append(f"{name}[{rname}]" if n_comp == 1
                             else f"{name}_{c}[{rname}]")
    return np.stack(cols, axis=1), names


def compare_chains(chains, model, observations=None, sps=None,
                   spatial_priors=None, regions=None, n_eval=50,
                   separation=5.0, rhat_threshold=1.05, n_show=12,
                   verbose=None):
    """Check whether chains settled in different posterior regions.

    NUTS does not cross between well-separated posterior regions, so chains
    started in different places can each look converged while sampling
    different parts of the posterior. This compares per-chain summaries:

    - every free shared parameter, and the mean of every free spatial
      parameter (each component) over spatial regions (default: core / mid /
      outer annuli of equal pixel count around the logmass-weighted centre);
    - if ``observations`` and ``sps`` are given, the physical log posterior
      and the bijection log-Jacobian on ``n_eval`` evenly spaced draws per
      chain (the two terms whose balance decided between the regions in the
      investigation that motivated this).

    Two chains are **separated** on a summary when their means differ by more
    than ``separation`` pooled within-chain standard deviations. Chains no
    summary separates form a group; more than one group means the chains are
    in different regions, and the pooled samples are not a posterior sample
    (their relative weights are unknown). Rank-normalized split R-hat and
    the effective sample size are reported per summary, both within each
    group: pooled over separate regions they would only measure the gap
    between them.

    A single chain is accepted too (e.g. the one long chain of a region):
    then only its drift, its split R-hat (first vs second half) and its ESS
    are reported.

    Parameters
    ----------
    chains : list of dict or ndarray
        :func:`run_jax_nuts` results (their ``"samples"``), warmup results
        (their ``"trace"``) or physical sample arrays ``(n_draws, ndim)``.
    model : Model
    observations, sps, spatial_priors : optional
        Enable the log-posterior / log-Jacobian summaries.
    regions : dict of name -> bool array ``(n_y, n_x)``, optional
    n_eval : int, optional
        Draws per chain for the log-posterior summaries. Default 50.
    separation : float, optional
        Default 5.
    rhat_threshold : float, optional
        Default 1.05.
    n_show : int, optional
        Summaries printed (most separated first, then worst R-hat).
        Default 12.

    Returns
    -------
    out : dict
        ``summaries`` (name -> ``(n_chains, n_draws)`` array, or
        ``(n_chains, n_eval)`` for the log-posterior terms), ``chain_means``,
        ``chain_sds``, ``max_separation`` (name -> largest pairwise separation
        in pooled sds), ``rhat`` (name -> split R-hat over all chains),
        ``groups`` (lists of chain indices), ``group_rhat`` and ``group_ess``
        (name -> one split R-hat / ESS per group), ``ess`` (name -> per-chain
        ESS), ``multimodal`` (bool), ``flagged`` (summaries with a within-group
        R-hat above threshold or a separation above ``separation``), ``drift``
        (name -> per-chain spread of the means of up to 6 consecutive windows,
        in median within-window sds) and ``drifting`` (chains with a drift
        above ``separation`` on
        any summary: they moved during the run, e.g. crossed between regions,
        and their group assignment is unreliable).
    """
    observations = image_observations(observations, model.pixel_grid)
    verbose = verbosity(verbose, model)
    if isinstance(chains, (dict, np.ndarray)):
        chains = [chains]
    samples = []
    for c in chains:
        if isinstance(c, dict):
            c = c["samples"] if "samples" in c else c["trace"]
        samples.append(np.asarray(c, dtype=np.float64))
    if len(samples) < 1:
        raise ValueError("compare_chains needs at least one chain")
    n_draws = min(s.shape[0] for s in samples)
    samples = [s[-n_draws:] for s in samples]
    layout = model.layout
    n_y, n_x = layout.grid_shape
    if regions is None:
        regions = _default_regions(model)

    summaries = {}
    for name in layout.shared_names:                 # free shared parameters
        if name not in model.theta_index:
            continue
        cols = np.arange(model.ndim)[model.theta_index[name]].reshape(-1)
        for c, col in enumerate(cols):
            label = name if len(cols) == 1 else f"{name}_{c}"
            summaries[label] = np.stack([s_[:, col] for s_ in samples])
    for name in layout.spatial_names:
        if name not in model.theta_index:
            continue
        shape = layout.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        for rname, mask in regions.items():
            mask = np.asarray(mask, dtype=bool).reshape(n_y, n_x)
            if not mask.any():
                continue
            per_chain = []
            for s in samples:
                field = s[:, model.theta_index[name]].reshape(n_draws, n_y, n_x, n_comp)
                per_chain.append(field[:, mask].mean(axis=1))      # (n_draws, n_comp)
            per_chain = np.stack(per_chain)                        # (chains, draws, comp)
            for c in range(n_comp):
                label = (f"{name}[{rname}]" if n_comp == 1
                         else f"{name}_{c}[{rname}]")
                summaries[label] = per_chain[:, :, c]

    if observations is not None and sps is not None:
        log_post, _, unconstrain = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors, u_ref="init")
        physical = log_post.physical
        offset = float(physical.lnp_offset)

        @jax.jit
        def terms(theta):
            lp_phys = physical(theta)
            return lp_phys, log_post(unconstrain(theta)) - lp_phys

        idx = np.unique(np.linspace(0, n_draws - 1, min(n_eval, n_draws)).astype(int))
        lnp, jac = [], []
        for s in samples:
            vals = [terms(jnp.asarray(s[i], dtype=_float_dtype())) for i in idx]
            lnp.append([float(v[0]) + offset for v in vals])
            jac.append([float(v[1]) for v in vals])
        summaries["log_posterior (physical)"] = np.asarray(lnp)
        summaries["log_jacobian (rel.)"] = np.asarray(jac)

    n_ch = len(samples)
    means = {k: v.mean(axis=1) for k, v in summaries.items()}
    sds = {k: v.std(axis=1, ddof=1) for k, v in summaries.items()}
    rhat = {k: split_rhat(v) for k, v in summaries.items()}
    max_sep = {}
    compatible = np.ones((n_ch, n_ch), dtype=bool)
    for k in summaries:
        m, sd = means[k], sds[k]
        sep = np.zeros((n_ch, n_ch))
        for i in range(n_ch):
            for j in range(i + 1, n_ch):
                pooled = np.sqrt(0.5 * (sd[i] ** 2 + sd[j] ** 2))
                d = abs(m[i] - m[j])
                sep[i, j] = sep[j, i] = (d / pooled if pooled > 0
                                         else (np.inf if d > 0 else 0.0))
        max_sep[k] = float(sep.max())
        compatible &= sep <= separation

    # Groups: connected components of the "no summary separates them" graph.
    groups, seen = [], set()
    for i in range(n_ch):
        if i in seen:
            continue
        stack, comp = [i], []
        while stack:
            a = stack.pop()
            if a in seen:
                continue
            seen.add(a)
            comp.append(a)
            stack.extend(b for b in range(n_ch) if compatible[a, b] and b not in seen)
        groups.append(sorted(comp))
    multimodal = len(groups) > 1
    group_rhat = {k: [split_rhat(v[g]) for g in groups] for k, v in summaries.items()}
    group_ess = {k: [_ess(v[g]) for g in groups] for k, v in summaries.items()}
    ess = {k: np.array([_ess(v[i:i + 1]) for i in range(n_ch)]) for k, v in summaries.items()}
    worst_rhat = {k: float(np.nanmax(r)) if np.any(np.isfinite(r)) else np.nan
                  for k, r in group_rhat.items()}
    flagged = [k for k in summaries
               if max_sep[k] > separation or worst_rhat[k] > rhat_threshold]

    # Within-chain drift: spread of the means of consecutive windows, in units
    # of the median within-window sd. A chain that moves between regions
    # mid-run inflates its own sd, so the between-chain separation above can
    # miss it; the median window sd is not inflated by the one window that
    # contains the move.
    drift, drift_windows = {}, {}
    for k, v in summaries.items():
        n_win = max(2, min(6, v.shape[1] // 10))
        wins = np.array_split(v, n_win, axis=1)
        wm = np.stack([w.mean(axis=1) for w in wins], axis=1)            # (chains, windows)
        scale = np.median(np.stack([w.std(axis=1, ddof=1) for w in wins], axis=1), axis=1)
        d = wm.max(axis=1) - wm.min(axis=1)
        drift[k] = np.where(scale > 0, d / np.where(scale > 0, scale, 1.0),
                            np.where(d > 0, np.inf, 0.0))
        drift_windows[k] = wm
    drifting = [i for i in range(n_ch) if any(drift[k][i] > separation for k in summaries)]

    if verbose:
        order = sorted(summaries, key=lambda k: (-max_sep[k], -np.nan_to_num(worst_rhat[k])))[:n_show]
        width = max(len(k) for k in order)
        print(f"compare_chains: {n_ch} chain{'s' if n_ch > 1 else ''}, {n_draws} draws each, "
              f"{len(summaries)} summaries (R-hat and ESS within groups)")
        print(f"  {'summary':<{width}s}  " + "  ".join(f"chain {i:<4d}" for i in range(n_ch))
              + "   max sep  R-hat     ESS")
        for k in order:
            print(f"  {k:<{width}s}  " + "  ".join(f"{v:10.4g}" for v in means[k])
                  + f"   {max_sep[k]:7.1f}  {worst_rhat[k]:5.2f}  {np.nanmin(group_ess[k]):6.0f}")
        for gi, g in enumerate(groups):
            kr = max(summaries, key=lambda k: np.nan_to_num(group_rhat[k][gi]))
            ke = min(summaries, key=lambda k: np.nan_to_num(group_ess[k][gi], nan=np.inf))
            print(f"  group {g}: worst R-hat {group_rhat[kr][gi]:.3f} ({kr}), "
                  f"lowest ESS {group_ess[ke][gi]:.0f} ({ke})")
        for i in drifting:
            k = max(summaries, key=lambda k: drift[k][i])
            wm = ", ".join(f"{x:.4g}" for x in drift_windows[k][i])
            print(f"  -> chain {i} moved during the run ({k} window means {wm}; "
                  f"spread {drift[k][i]:.0f} within-window sd): not stationary, so "
                  "the grouping below is unreliable for it. Look at its trace; "
                  "it may have crossed between regions.")
        if multimodal:
            print(f"  -> {len(groups)} groups of chains {groups}: the chains sit in "
                  "different places (separate posterior regions, or chains "
                  "still drifting; check whether longer runs bring them "
                  "together). Either way their pooled draws are NOT a "
                  "posterior sample. If they stay apart, the regions' relative "
                  "weights are unknown: report them separately or weight them "
                  "with a dedicated method.")
        elif flagged:
            print(f"  -> {'one group' if n_ch > 1 else 'one chain'}, but "
                  f"{len(flagged)} summaries exceed R-hat {rhat_threshold}"
                  + (f" or {separation} sd" if n_ch > 1 else "")
                  + ": not converged; run longer.")
        elif not drifting:
            print("  -> no evidence of separate regions among these chains."
                  if n_ch > 1 else
                  "  -> no drift, split R-hat below threshold; check that the "
                  "lowest ESS is enough for what you report.")

    return {"summaries": summaries, "chain_means": means, "chain_sds": sds,
            "max_separation": max_sep, "rhat": rhat, "groups": groups,
            "multimodal": multimodal, "flagged": flagged, "drift": drift,
            "drifting": drifting, "group_rhat": group_rhat,
            "group_ess": group_ess, "ess": ess}
