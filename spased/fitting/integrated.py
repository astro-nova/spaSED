"""
integrated.py -- the pipeline's initialization from integrated photometry.

1. :func:`integrated_observations`: each band's flux summed over the model
   footprint (area-overlap weights per observed pixel, the scene's
   resampling rule), variance ``sum f^2 sigma^2``, a relative error floor.
2. :func:`one_zone_model`: the same parameters on a 1x1 grid (spatial
   parameters become one value; their 1-D priors now apply to the totals;
   no spatial priors).
3. :func:`nested_draws`: dynesty on the one-zone likelihood (TopHat priors).
4. :func:`select_seeds`: k-means on the standardized draws, the draw nearest
   each centre (seeds spread over the integrated modes; never weights, never
   the number of resolved regions).
5. :func:`lift`: a resolved state from a draw: shared parameters and
   non-amplitude fields from the draw (uniform fields), spatial amplitude
   fields from total / n_pix, then the amplitudes alone fitted through the
   resolved likelihood (everything else frozen).

Integrated light cannot tell the AGN host's configurations apart (NS1b), and
lifting has not been validated against the old MAP initialization: the
pilot measures it.
"""

import numpy as np

__all__ = ["integrated_observations", "one_zone_model", "nested_draws", "select_seeds",
           "amplitude_names", "fit_amplitudes", "lift"]


def _overlap_1d(n, s, c_obs, c_mod, width):
    """Fraction of each of ``n`` pixels (size ``s``, centred at ``c_obs``)
    inside ``[c_mod - width / 2, c_mod + width / 2]``."""
    centres = c_obs + (np.arange(n) - (n - 1) / 2) * s
    lo = np.maximum(centres - s / 2, c_mod - width / 2)
    hi = np.minimum(centres + s / 2, c_mod + width / 2)
    return np.clip(hi - lo, 0, None) / s


def integrated_observations(observations, model, error_floor=0.02):
    """One-pixel observations of the total flux over the model footprint.

    Observation offsets are relative to the model grid's centre (the scene
    convention). Returns ``(observations_1x1, info)`` with per band the
    masked share of the footprint and the flux outside it."""
    from ..observation.image_observation import ImageObservation
    from ..likelihood.image_noise import image_noise
    grid = model.pixel_grid
    if grid.n_x != grid.n_y:
        raise NotImplementedError("integrated initialization needs a square model grid")
    fp = grid.n_x * grid.pixel_scale
    out, info = [], []
    for obs in observations:
        noise = image_noise(obs, model.layout)
        w = np.asarray(noise.weight_image(obs), float)
        d = np.asarray(noise.flux_image(obs), float)
        good = w > 0
        oy, ox = obs.spatial_offset
        f = (_overlap_1d(d.shape[0], obs.pixel_scale, oy, 0.0, fp)[:, None]
             * _overlap_1d(d.shape[1], obs.pixel_scale, ox, 0.0, fp)[None, :])
        F = float(np.sum((f * d)[good]))
        sig = float(np.sqrt(np.sum((f ** 2 / np.where(good, w, 1.0))[good])))
        F_all = float(d[good].sum())
        info.append({"band": obs.filter_name, "flux": F, "sigma": sig,
                     "masked_share": float(np.sum(f * ~good) / max(np.sum(f), 1e-30)),
                     "outside_share": (1.0 - F / F_all) if F_all != 0 else np.nan})
        out.append(ImageObservation(flux=[[F]], uncertainty=[[sig]], mask=[[False]],
                                    filter_name=obs._filter, psf=[[1.0]], pixel_scale=fp,
                                    model_pixel_scale=fp, error_floor=error_floor,
                                    name=f"integrated-{obs.filter_name}"))
    return out, info


def _one_zone_config(layout):
    shared, spatial = {}, {}
    for name in layout.names:
        spec = layout.spec(name)
        init = np.asarray(spec.init, float)
        if spec.spatial:
            init = init.reshape(-1, spec.n).mean(0)
        prior = spec.prior
        if prior is not None:
            for key in getattr(prior, "prior_params", ()):
                v = np.asarray(prior.params.get(key, 0.0))
                if v.ndim >= 2:
                    raise NotImplementedError(f"{name}: a pixel-dependent prior has no one-zone form")
        entry = {"N": spec.n, "isfree": spec.free, "init": init if spec.n > 1 else float(init.ravel()[0]),
                 "prior": prior, "units": spec.units}
        (spatial if spec.spatial else shared)[name] = entry
    return shared, spatial


def one_zone_model(model):
    """The scene's parameters on one pixel covering the model footprint
    (the same photometry emulator if it accepts the layout, else none)."""
    from ..models.jax_scene_model import JaxSceneModel
    from ..models.pixel_grid import PixelGrid
    g = model.pixel_grid
    grid1 = PixelGrid(n_x=1, n_y=1, pixel_scale=g.n_x * g.pixel_scale,
                      center=getattr(g, "center", (0.0, 0.0)))
    shared, spatial = _one_zone_config(model.layout)
    return JaxSceneModel(shared, spatial, grid1, verbose=False)


def nested_draws(model1, observations1, sps, nlive=500, dlogz=0.1, maxcall=None, seed=0,
                 verbose=True):
    """Equal-weight posterior draws of the one-zone model (dynesty; every
    free parameter must have a TopHat/Uniform prior). Returns ``(draws,
    info)``; raises ImportError without dynesty."""
    import jax
    import jax.numpy as jnp
    from dynesty import NestedSampler
    from ..priors.distributions import Uniform
    from .prior_draws import _is_a
    lay = model1.layout
    for name in lay.free_names:
        if not _is_a(lay.spec(name).prior, Uniform):
            raise NotImplementedError(f"{name}: nested sampling needs TopHat/Uniform priors")
    lo, hi = (np.asarray(x, float) for x in lay.bounds())

    def build():
        lp, _, _ = model1.build_log_posterior_fn(observations1, sps, spatial_priors=None)
        f = jax.jit(lp.physical.log_likelihood)
        float(f(jnp.asarray(0.5 * (lo + hi), jnp.float32)))          # compile and check
        return f
    try:
        loglike_j = build()
    except Exception:
        if getattr(model1, "emulator", None) is None:
            raise
        model1.emulator = None                       # the per-run emulator may refuse 1x1
        loglike_j = build()

    def loglike(th):
        v = float(loglike_j(jnp.asarray(th, jnp.float32)))
        return v if np.isfinite(v) else -1e300

    rng = np.random.default_rng(seed)
    sampler = NestedSampler(loglike, lambda u: lo + u * (hi - lo), lay.ndim, nlive=int(nlive),
                            bound="multi", sample="rwalk", rstate=rng)
    sampler.run_nested(dlogz=float(dlogz), maxcall=maxcall, print_progress=bool(verbose))
    res = sampler.results
    if hasattr(res, "samples_equal"):
        draws = res.samples_equal()
    else:
        w = np.exp(res.logwt - res.logz[-1])
        draws = res.samples[rng.choice(len(res.samples), 4000, p=w / w.sum())]
    return np.asarray(draws, float), {"logz": float(res.logz[-1]), "logzerr": float(res.logzerr[-1]),
                                      "ncall": int(np.sum(res.ncall)),
                                      "emulator": model1.emulator is not None}


def select_seeds(draws, n_seeds, seed=0):
    """Indices of ``n_seeds`` draws spread over the integrated posterior:
    k-means on the standardized draws, the draw nearest each centre."""
    from scipy.cluster.vq import kmeans2
    X = np.asarray(draws, float)
    if len(X) <= n_seeds:
        return np.arange(len(X))
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
    cen, _ = kmeans2(Z, int(n_seeds), iter=50, minit="++", seed=int(seed))
    idx = [int(np.argmin(((Z - c) ** 2).sum(1))) for c in cen]
    return np.unique(idx)


def amplitude_names(model, sps):
    """``{name: "log10" | "linear"}`` of the free spatial amplitude
    parameters the spectral model declares."""
    amp = sps.amplitude_parameters() if hasattr(sps, "amplitude_parameters") else {}
    lay = model.layout
    return {n: k for n, k in amp.items() if n in model.theta_index and n in lay.spatial_names}


def lift(model, model1, draw, observations, sps, spatial_priors=None, maxiter=300, verbose=0):
    """A resolved state from a one-zone draw (``model1``'s theta).

    Shared parameters and non-amplitude fields take the draw's values
    (uniform fields); spatial amplitude fields start at total / n_pix
    (``log10``: minus ``log10 n_pix``) and are then fitted alone through the
    resolved likelihood (``run_jax_optimize(freeze=...)``), everything else
    held. Leaves ``model`` at the lifted state. Returns ``(theta,
    log_posterior)`` (physical log posterior)."""
    lay, lay1 = model.layout, model1.layout
    vals = {k: np.asarray(v, float) for k, v in lay1.unpack(np.asarray(draw, float), xp=np).items()}
    amp = amplitude_names(model, sps)
    n_pix = lay.n_pix
    lo, hi = (np.asarray(x, float) for x in lay.bounds())
    params = {k: np.array(v, float, copy=True) for k, v in model.params.items()}
    for name in lay.free_names:
        v = vals[name]
        spec = lay.spec(name)
        if spec.spatial:
            v = v.reshape(spec.n)
            if name in amp:
                v = v - np.log10(n_pix) if amp[name] == "log10" else v / n_pix
            params[name] = np.broadcast_to(v.reshape((1, 1, spec.n) if spec.n > 1 else (1, 1)),
                                           spec.shape).copy()
        else:
            params[name] = v.reshape(spec.shape)
    theta = np.asarray(lay.pack(params), float)
    model.set_parameters(_inside(theta, lo, hi))
    return fit_amplitudes(model, observations, sps, spatial_priors, maxiter, verbose)


def _inside(theta, lo, hi):
    span = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
    return np.clip(theta, lo + 1e-4 * span, hi - 1e-4 * span)


def fit_amplitudes(model, observations, sps, spatial_priors=None, maxiter=300, verbose=0):
    """Fit the free spatial amplitude fields alone from ``model.theta``
    (everything else frozen) through the resolved likelihood; leaves the
    model there. Returns ``(theta, physical log posterior)``."""
    import jax.numpy as jnp
    from .jax_sampling import run_jax_optimize
    lay = model.layout
    lo, hi = (np.asarray(x, float) for x in lay.bounds())
    amp = amplitude_names(model, sps)
    theta = np.asarray(model.theta, float)
    if amp:
        frozen = [n for n in lay.free_names if n not in amp]
        res, _ = run_jax_optimize(observations, model, sps, spatial_priors=spatial_priors,
                                  maxiter=int(maxiter), freeze=frozen, verbose=verbose)
        theta = _inside(np.asarray(res["theta_map"], float), lo, hi)
    model.set_parameters(theta)
    lp, _, _ = model.build_log_posterior_fn(observations, sps, spatial_priors=spatial_priors)
    th = jnp.asarray(theta, jnp.float32)
    return theta, float(lp.physical.log_prior(th) + lp.physical.log_likelihood(th))
