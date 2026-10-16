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


def lift(model, model1, draw, sps):
    """The resolved starting state of a one-zone draw (``model1``'s theta),
    before its amplitude fit: shared parameters and non-amplitude fields
    take the draw's values (uniform fields); spatial amplitude fields start
    at total / n_pix (``log10``: minus ``log10 n_pix``). Inside the prior
    bounds. Fit the amplitudes with :func:`fit_amplitudes`."""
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
    return _inside(np.asarray(lay.pack(params), float), lo, hi)


def _inside(theta, lo, hi):
    span = np.where(np.isfinite(hi - lo), hi - lo, 1.0)
    return np.clip(theta, lo + 1e-4 * span, hi - 1e-4 * span)


def fit_amplitudes(model, observations, sps, thetas, spatial_priors=None, maxiter=300,
                   tol=1e-6, progress=True):
    """Fit the free spatial amplitude fields of each state in ``thetas``
    alone (everything else held) through the resolved posterior, by bounded
    L-BFGS in prior-scaled coordinates. The objective and its gradient are
    compiled once for all states (the held parameters are an argument); one
    tqdm bar over states x iterations. Leaves ``model`` at the last state.
    Returns ``(thetas, physical log posteriors)``."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from .jax_sampling import _map_parameter_scales
    from ..utils.jax_dtype import float_dtype
    dtype = float_dtype()
    thetas = np.atleast_2d(np.asarray(thetas, float))
    lay = model.layout
    amp = amplitude_names(model, sps)
    idx = (np.concatenate([np.arange(model.ndim)[model.theta_index[n]] for n in amp])
           if amp else np.zeros(0, int))
    lp, _, _ = model.build_log_posterior_fn(observations, sps, spatial_priors=spatial_priors)
    phys = lp.physical
    lo, hi = (np.asarray(x, float) for x in phys.bounds)
    offset = float(phys.lnp_offset)
    scales = np.asarray(_map_parameter_scales(model), float)[idx]
    idx_j, sc_j = jnp.asarray(idx), jnp.asarray(scales, dtype=dtype)

    @jax.jit
    def neg_vg(x, theta):
        f = lambda x_: -phys(theta.at[idx_j].add(sc_j * x_))
        return jax.value_and_grad(f)(x)

    lnp_j = jax.jit(phys)
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=len(thetas) * (int(maxiter) if len(idx) else 1),
                       desc=f"stage 1: amplitude fits ({len(thetas)} seeds; the first call compiles)")
        except ImportError:
            pass
    out, lnps = [], []
    for k, th in enumerate(thetas):
        th = _inside(th, lo, hi)
        n_it = 0
        if len(idx):
            th_j = jnp.asarray(th, dtype=dtype)
            f0 = [None]

            def obj(x):
                v, g = neg_vg(jnp.asarray(x, dtype=dtype), th_j)
                v = float(v)
                if f0[0] is None:
                    f0[0] = v
                return v - f0[0], np.asarray(g, np.float64)

            def cb(*_):
                nonlocal n_it
                n_it += 1
                if bar is not None:
                    bar.update(1)

            bounds = np.column_stack(((lo[idx] - th[idx]) / scales, (hi[idx] - th[idx]) / scales))
            res = minimize(obj, np.zeros(len(idx)), jac=True, method="L-BFGS-B", bounds=bounds,
                           callback=cb, options=dict(maxiter=int(maxiter), ftol=tol))
            th = th.copy()
            th[idx] = th[idx] + scales * res.x
            th = _inside(th, lo, hi)
        lnps.append(float(lnp_j(jnp.asarray(th, dtype=dtype))) + offset)
        out.append(th)
        if bar is not None:
            bar.update((int(maxiter) if len(idx) else 1) - n_it)
            bar.set_postfix(refresh=False, seed=f"{k + 1}/{len(thetas)}", lnP=f"{lnps[-1]:.1f}")
    if bar is not None:
        bar.close()
    model.set_parameters(out[-1])
    return np.asarray(out), np.asarray(lnps)
