"""
integrated.py -- the integrated (one-zone) fit and the spatial initialization.

1. :func:`integrated_photometry`: each band's flux summed over the model
   footprint (the model grid's rectangle, any aspect ratio), with the
   physical pixel-overlap weights of :mod:`spased.models.image_geometry`
   (the scene's own resampling rule) and the unmasked pixels; variance
   ``sum f^2 sigma^2`` from the uncertainties *before* the image error floor,
   then the integrated floor applied once to the sums.
2. :func:`one_zone_model`: the same parameters on one pixel covering the
   footprint; amplitude priors apply to totals, either the per-pixel scalar
   prior (recorded as that approximation) or an explicit
   ``integrated_prior_mapping``.
3. :func:`check_nested_support` (before any computation) and
   :func:`run_nested`: dynesty with every free parameter's own prior
   transform (no prior is replaced by a uniform one), keeping the original
   weighted samples, log-likelihoods, log-weights, evidence history, final
   live points and stopping information.
4. :func:`select_best_fit` (the saved sample with the highest finite
   likelihood) and :func:`select_representatives` (dispersed starts).
5. :func:`lift`: a resolved state from a one-zone sample (shared values and
   uniform non-amplitude fields; amplitudes total / n_pix; a parametric
   source's total from its one-zone field, its centre and shape kept),
   validated against the per-pixel priors instead of clipped.
6. :func:`fit_amplitudes`: the free spatial amplitude maps alone fitted
   through the resolved posterior (priors included), with the optimizer
   outcome of every start.

Integrated light alone cannot tell spatial configurations apart; its
evidence never weights spatial solutions.
"""

import time

import numpy as np
from ..utils.observations import image_observations

__all__ = ["integrated_photometry", "one_zone_model", "check_nested_support", "run_nested",
           "one_zone_emulator", "posterior_weights", "equal_weight_indices", "select_best_fit",
           "select_representatives", "amplitude_names", "lift", "nudge_inside",
           "fit_amplitudes", "footprint_weights"]


def footprint_weights(obs, model):
    """``(n_y, n_x)`` fraction of each observed pixel inside the model
    footprint (exact edge overlaps; offsets relative to the grid centre)."""
    from ..models.image_geometry import overlap_matrix_1d
    g = model.pixel_grid
    center = getattr(g, "center", (0.0, 0.0))
    oy, ox = getattr(obs, "spatial_offset", (0.0, 0.0))
    ny, nx = np.shape(obs.flux)
    h, w = g.n_y * g.pixel_scale, g.n_x * g.pixel_scale
    wy = overlap_matrix_1d(ny, 1, obs.pixel_scale, h, center[0] + oy, center[0])[0]
    wx = overlap_matrix_1d(nx, 1, obs.pixel_scale, w, center[1] + ox, center[1])[0]
    return wy[:, None] * wx[None, :]


def integrated_photometry(observations, model, error_floor=0.02):
    """One-pixel observations of the total flux over the model footprint.

    The footprint is the model grid's rectangle (``n_y`` x ``n_x`` model
    pixels); observation offsets are relative to its centre (the scene
    convention). Fluxes use the unmasked pixels with their overlap fraction;
    the uncertainty propagates each pixel's 1-sigma *before* the image error
    floor (``ImageObservation.input_uncertainty``), and ``error_floor`` is
    applied once to the integrated value.

    Returns ``(observations_1x1, info)``: ``info`` has per band ``flux``,
    ``sigma`` (before the integrated floor), ``sigma_floored``,
    ``masked_share`` (share of the footprint's weight on masked pixels),
    ``outside_share`` (unmasked flux outside the footprint), the overlap
    ``weights`` and the ``aperture`` (rectangle, arcsec).
    """
    observations = image_observations(observations, model.pixel_grid)
    from ..observation.image_observation import ImageObservation
    g = model.pixel_grid
    height, width = g.n_y * g.pixel_scale, g.n_x * g.pixel_scale
    # the one-pixel observation's scale is nominal: the aperture is recorded
    # as a rectangle and a 1x1 image with a delta PSF only carries its total
    nominal = float(np.sqrt(height * width))
    out, bands = [], []
    for obs in observations:
        good = np.asarray(obs.good, dtype=bool)
        d = np.where(good, np.asarray(obs.flux, float), 0.0)
        u0 = np.where(good, obs.input_uncertainty(), 0.0)
        f = footprint_weights(obs, model)
        F = float(np.sum(f * d))
        sig = float(np.sqrt(np.sum((f * u0) ** 2)))
        F_all = float(d.sum())
        floor = float(error_floor or 0.0)
        bands.append({"band": obs.filter_name, "flux": F, "sigma": sig,
                      "sigma_floored": float(np.hypot(sig, floor * abs(F))),
                      "masked_share": float(np.sum(f * ~good) / max(np.sum(f), 1e-300)),
                      "outside_share": (1.0 - F / F_all) if F_all != 0 else np.nan,
                      "weights": f})
        out.append(ImageObservation(flux=[[F]], uncertainty=[[sig]], mask=[[False]],
                                    filter_name=obs._filter, psf=[[1.0]], pixel_scale=nominal,
                                    model_pixel_scale=nominal, error_floor=error_floor,
                                    name=f"integrated-{obs.filter_name}"))
        out[-1].filter_name = obs.filter_name
    info = {"bands": bands, "error_floor": float(error_floor or 0.0),
            "aperture": {"shape": "rectangle", "height_arcsec": height,
                         "width_arcsec": width,
                         "center": tuple(getattr(g, "center", (0.0, 0.0)))}}
    return out, info


def amplitude_names(model, sps):
    """``{name: "log10" | "linear"}`` of the free spatial amplitude
    parameters the spectral components declare."""
    amp = sps.amplitude_parameters() if hasattr(sps, "amplitude_parameters") else {}
    lay = model.layout
    return {n: k for n, k in amp.items() if n in model.theta_index and n in lay.spatial_names}


def one_zone_model(model, sps=None, prior_mapping=None):
    """The scene's parameters on one pixel covering the model footprint.

    Returns ``(model1, approximation)``: ``approximation`` records, per free
    spatial amplitude, the one-zone prior used for the total and whether it
    came from ``prior_mapping`` or is the per-pixel scalar prior applied to
    the total (a one-zone prior on a total is not the prior induced by the
    per-pixel amplitudes). Raises ``NotImplementedError`` for priors that
    vary between pixels (no one-zone form).

    A derived field of a parametric source (``model.layout.derived``, e.g. a
    point-source AGN's ``log_lagn_5500``) becomes the one-zone field itself,
    with the source's total-luminosity prior (exact: the one pixel holds the
    whole source); the source's own parameters (luminosity, centre, shape)
    have no one-zone counterpart and are left out.
    """
    from ..models.jax_scene_model import Model
    from ..models.pixel_grid import PixelGrid
    sps = model.components if sps is None else sps
    prior_mapping = dict(prior_mapping or {})
    lay = model.layout
    # a parametric source's one-zone prior: keyed by its field or its total (the same one-zone parameter)
    totals = {src.luminosity: src.field for src in getattr(lay, "derived", ())}
    for tot, fld in totals.items():
        if tot in prior_mapping:
            if fld in prior_mapping:
                raise ValueError(f"integrated_prior_mapping: give {fld!r} or {tot!r}, not both")
            prior_mapping[fld] = prior_mapping.pop(tot)
    unknown = [n for n in prior_mapping if n not in lay or not (lay.is_free(n) or n in totals.values())]
    if unknown:
        raise ValueError(f"integrated_prior_mapping: {unknown} are not free model parameters")
    amp = amplitude_names(model, sps)
    g = model.pixel_grid
    grid1 = PixelGrid(n_x=1, n_y=1, pixel_scale=float(np.sqrt(g.n_x * g.n_y)) * g.pixel_scale,
                      center=getattr(g, "center", (0.0, 0.0)))
    shared, spatial, approx = {}, {}, {}
    derived = {src.field: src for src in getattr(lay, "derived", ())}
    sm_params = getattr(sps, "parameters", {}) or {}
    src_inputs = {n for src in derived.values() for n in src.input_names() if n not in sm_params}
    for name in lay.names:
        spec = lay.spec(name)
        if name in src_inputs:
            continue
        if name in derived:
            ls = lay.spec(derived[name].luminosity)
            prior = prior_mapping.get(name, ls.prior)
            approx[name] = {"source": ("integrated_prior_mapping" if name in prior_mapping else
                                       f"the total {ls.name} of {type(derived[name]).__name__} (exact)"),
                            "prior": f"{type(prior).__name__}({getattr(prior, 'params', {})})"}
            init = float(np.asarray(ls.init).ravel()[0])
            if ls.free:
                lo_b, hi_b = (float(np.ravel(b)[0]) for b in prior.bounds())
                if not lo_b <= init <= hi_b:
                    init = float(np.ravel(prior.unit_transform(np.full(1, 0.5)))[0])
            spatial[name] = {"N": 1, "isfree": ls.free, "init": init, "prior": prior, "units": spec.units}
            continue
        init = np.asarray(spec.init, float)
        if spec.spatial:
            init = init.reshape(-1, spec.n).mean(0)
            if name in amp:
                n_pix = lay.n_pix
                init = init + np.log10(n_pix) if amp[name] == "log10" else init * n_pix
        prior = prior_mapping.get(name, spec.prior)
        if prior is not None and name not in prior_mapping:
            for key in getattr(prior, "prior_params", ()):
                v = np.asarray(prior.params.get(key, 0.0))
                if v.ndim >= 2:
                    raise NotImplementedError(f"{name}: a prior that varies between pixels has "
                                              "no one-zone form; give one in "
                                              "integrated_prior_mapping")
        if spec.free and name in amp:
            approx[name] = {"source": "integrated_prior_mapping" if name in prior_mapping
                            else "per-pixel scalar prior applied to the total",
                            "prior": f"{type(prior).__name__}({getattr(prior, 'params', {})})"}
        if spec.free and prior is not None:
            # a provisional one-zone value outside the one-zone prior starts at its median
            lo_b, hi_b = (np.asarray(b, float) for b in prior.bounds())
            if not np.all((init >= lo_b) & (init <= hi_b)):
                init = np.asarray(prior.unit_transform(np.full(np.shape(init), 0.5)), float)
        entry = {"N": spec.n, "isfree": spec.free,
                 "init": init if spec.n > 1 else float(init.ravel()[0]),
                 "prior": prior, "units": spec.units}
        (spatial if spec.spatial else shared)[name] = entry
    model1 = Model.from_configs(shared, spatial, grid1, components=sps, verbose=False,
                                trim_wavelengths=getattr(model, "trim_wavelengths", True))
    # report quantities named after a source's parameters: its total is the one-zone field; its centre and shape
    # have no one-zone value (resolve_quantities skips them with a note)
    model1.quantity_aliases = {src.luminosity: src.field for src in derived.values()}
    # it runs on the scene's photometry emulator when compatible: its boxes need only lie inside the built ones
    model1.emulator_within = True
    model1.quantity_omitted = tuple(n for n in src_inputs if n not in model1.quantity_aliases)
    return model1, approx


def one_zone_emulator(model, model1, observations1):
    """The scene's photometry emulator for the one-zone model when it is
    compatible (same bands and redshift, the one-zone parameters inside its
    tables), else None. Returns ``(emulator or None, reason)``; the reason
    is recorded with the integrated result."""
    emu = getattr(model, "emulator", None)
    if emu is None:
        return None, "no photometry emulator: the full spectral model"

    names = [o.filter_name for o in observations1]
    if list(emu.band_names) != names:
        return None, (f"emulator bands {list(emu.band_names)} differ from the integrated bands; "
                      "the full spectral model")
    try:
        emu.check_model(model1.layout, model1.theta_index, within=True)
    except ValueError as err:
        return None, (f"emulator not valid for the one-zone parameters ({err}); the full "
                      "spectral model")
    return emu, "the scene's photometry emulator (compatible with the one-zone parameters)"


def check_nested_support(model1):
    """Problems that prevent nested sampling of the one-zone model (an empty
    list when it is supported): every free parameter needs a prior with a
    unit transform giving finite values."""
    problems = []
    lay = model1.layout
    for name in lay.free_names:
        spec = lay.spec(name)
        prior = spec.prior
        if prior is None:
            problems.append(f"{name}: free without a prior")
            continue
        if not hasattr(prior, "unit_transform"):
            problems.append(f"{name}: {type(prior).__name__} has no unit transform")
            continue
        try:
            for q in (1e-6, 0.5, 1 - 1e-6):
                v = np.asarray(prior.unit_transform(np.full(spec.shape, q)), float)
                if v.size != spec.size or not np.all(np.isfinite(v)):
                    raise ValueError(f"unit transform at {q} gave {v}")
        except Exception as err:      # the prior's own failure, reported before running
            problems.append(f"{name}: {type(prior).__name__} unit transform fails ({err})")
    return problems


def _prior_transform(model1):
    lay = model1.layout
    blocks = []
    all_idx = np.arange(model1.ndim)
    for name in lay.free_names:
        spec = lay.spec(name)
        blocks.append((all_idx[model1.theta_index[name]], spec.shape, spec.prior))

    def transform(u):
        th = np.empty(len(u))
        for idx, shape, prior in blocks:
            th[idx] = np.asarray(prior.unit_transform(np.asarray(u)[idx].reshape(shape)),
                                 float).reshape(-1)
        return th
    return transform


def _prior_transform_batch(model1, transform):
    """``transform`` for many points at once, ``(n, ndim)`` -> ``(n, ndim)``: each prior's own unit transform on all of
    them (scipy's cost is per call, not per value). A prior that does not broadcast is applied point by point."""
    lay = model1.layout
    blocks = [(np.arange(model1.ndim)[model1.theta_index[n]], lay.spec(n).shape, lay.spec(n).prior) for n in lay.free_names]
    probe = np.random.default_rng(0).random((3, model1.ndim))
    one = np.array([transform(u) for u in probe])

    def together(U, idx, shape, prior):
        return np.asarray(prior.unit_transform(U[:, idx].reshape((len(U),) + tuple(shape))), float).reshape(len(U), -1)

    ok = []
    for idx, shape, prior in blocks:
        try:
            ok.append(np.array_equal(together(probe, idx, shape, prior), one[:, idx]))
        except Exception:                # a user's prior written for one value: the loop below
            ok.append(False)

    def many(U):
        U, out = np.asarray(U, float), np.empty(np.shape(U))
        for good, (idx, shape, prior) in zip(ok, blocks):
            out[:, idx] = (together(U, idx, shape, prior) if good else
                           [np.asarray(prior.unit_transform(u[idx].reshape(shape)), float).reshape(-1) for u in U])
        return out
    return many


class _Lockstep:
    """A pool for dynesty that runs ``size`` proposals side by side and evaluates what they ask for as one batch.

    dynesty's proposals are plain Python calling the likelihood one point at a time, which costs a device round trip each.
    Here every proposal runs in its own thread and stops at a function made by :meth:`batched`; when all running ones have
    stopped, their points are evaluated together, in the order of the proposals (not of arrival: a float32 result can depend
    on the place in the batch, and a seed must give one result). The algorithm is dynesty's own parallel mode, unchanged."""

    def __init__(self, size):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        self.size, self._new_lock, self._lock = int(size), threading.Lock, threading.Lock()
        self._running, self._waiting, self._place = 0, [], threading.local()
        self._threads = ThreadPoolExecutor(self.size)

    def map(self, f, args):
        args, out = list(args), []
        for i in range(0, len(args), self.size):
            part = args[i:i + self.size]
            self._running = len(part)            # set before any of them starts
            out += [h.result() for h in [self._threads.submit(self._task, k, f, a) for k, a in enumerate(part)]]
        return out

    def _task(self, k, f, a):
        self._place.k = k
        try:
            return f(a)
        finally:
            with self._lock:
                self._running -= 1
                ready = self._take()
            self._evaluate(ready)

    def _take(self):
        """The waiting points when nobody else is still running, else none (call with the lock held)."""
        if len(self._waiting) < self._running:
            return []
        ready, self._waiting = sorted(self._waiting, key=lambda w: w["k"]), []
        return ready

    @staticmethod
    def _evaluate(ready):
        for f in {id(w["f"]): w["f"] for w in ready}.values():
            mine = [w for w in ready if w["f"] is f]
            try:
                for w, v in zip(mine, f(np.stack([w["x"] for w in mine]))):
                    w["value"] = v
            except BaseException as err:         # every waiting proposal must wake up, or the run hangs
                for w in mine:
                    w["error"] = err
        for w in ready:
            w["gate"].release()

    def batched(self, f):
        """``f`` on ``(n, ...)`` arrays as a function of one point, for use inside :meth:`map` (or alone, as a batch of one)."""
        def one(x):
            w = {"f": f, "x": np.asarray(x, float), "gate": self._new_lock(), "k": getattr(self._place, "k", 0)}
            w["gate"].acquire()
            with self._lock:
                self._waiting.append(w)
                ready = self._take()
            self._evaluate(ready)
            w["gate"].acquire()
            if "error" in w:
                raise w["error"]
            return w["value"]
        return one

    def close(self):
        self._threads.shutdown(wait=True)


def run_nested(model1, observations1, sps, nlive=500, dlogz=0.1, maxcall=None, bound="multi",
               sample="rwalk", seed=0, time_budget=None, verbose=True, batch=1):
    """Nested sampling of the one-zone posterior (dynesty).

    The prior is each free parameter's own prior (its unit transform); the
    likelihood is the scene likelihood of the one-pixel observations. Stops
    at the ``dlogz`` requirement, ``maxcall`` or the ``time_budget`` (seconds;
    the run is then marked as stopped at a limit). Progress shows likelihood
    calls, elapsed time and the remaining-evidence estimate (no percentage:
    the total work is not known in advance).

    ``batch``: proposals run side by side, their likelihoods evaluated in one call (1: one at a time). This is dynesty's own
    parallel mode: the same posterior and evidence, for ``batch / (nlive ln(1 + batch / nlive))`` times the likelihood
    calls (1.12 at a quarter of ``nlive``).

    Returns a dict with the original dynesty output (``samples``, ``logl``,
    ``logwt``, ``logvol``, ``logz``, ``logzerr``, ``information``,
    ``samples_it``, ``ncall``, ``is_live`` marking the final live points),
    ``stop`` (requirement, achieved remaining evidence, reason, calls,
    iterations, seconds) and ``seed``.
    """
    import jax
    import jax.numpy as jnp
    from dynesty import NestedSampler
    from ..utils.jax_dtype import float_dtype
    problems = check_nested_support(model1)
    if problems:
        raise NotImplementedError("nested sampling of the one-zone model is not supported: "
                                  + "; ".join(problems))
    lp, _, _ = model1.build_log_posterior_fn(observations1, sps, spatial_priors=None)
    loglike_j = jax.jit(lp.physical.log_likelihood)
    float(loglike_j(jnp.asarray(model1.theta, float_dtype())))            # compile and check

    def loglike(th):
        v = float(loglike_j(jnp.asarray(th, float_dtype())))
        return v if np.isfinite(v) else -1e300

    transform, batch, pool, parallel = _prior_transform(model1), int(batch), None, {}
    if batch > 1:
        loglike_v = jax.jit(jax.vmap(lp.physical.log_likelihood))

        def loglike_many(X):
            pad = np.concatenate([X, np.repeat(X[:1], batch - len(X), 0)])                # one shape: compiled once
            v = np.asarray(loglike_v(jnp.asarray(pad, float_dtype())), float)[:len(X)]
            return [float(a) for a in np.where(np.isfinite(v), v, -1e300)]
        pool = _Lockstep(batch)
        loglike, transform = pool.batched(loglike_many), pool.batched(_prior_transform_batch(model1, transform))
        parallel = dict(pool=pool, queue_size=batch, use_pool={"update_bound": False})
    rng = np.random.default_rng(int(seed))
    sampler = NestedSampler(loglike, transform, model1.ndim, nlive=int(nlive),
                            bound=bound, sample=sample, rstate=rng, **parallel)
    t0 = time.time()
    bar = None
    if verbose:
        try:
            from ..utils.progress import tqdm
            bar = tqdm(desc="stage 2: nested sampling", unit=" calls")
        except ImportError:
            pass
    reason, ncall, delta, it = "dlogz", 0, np.inf, 0
    for it, res in enumerate(sampler.sample(dlogz=float(dlogz), maxcall=maxcall), start=1):
        nc = int(res.nc)
        ncall += nc
        delta = float(res.delta_logz)
        if bar is not None:
            bar.update(nc)
            bar.set_postfix_str(f"dlogz {delta:.3g}, stops at {float(dlogz):g}", refresh=False)
        if time_budget is not None and time.time() - t0 > float(time_budget):
            reason = "time_budget"
            break
    if reason == "dlogz":
        # dynesty tests its stopping rules at the top of an iteration and stops without
        # yielding, so the last yielded delta_logz is the one before the stop: recompute it
        # from the final state (same formula as dynesty)
        try:
            run = sampler.saved_run
            delta = float(np.logaddexp(0.0, np.max(sampler.live_logl) + run["logvol"][-1]
                                       - run["logz"][-1]))
        except Exception:
            pass
        if not delta < float(dlogz):
            if maxcall is not None and ncall >= int(maxcall):
                reason = "maxcall"
            elif np.ptp(sampler.live_logl) == 0:
                reason = "likelihood plateau"
            else:
                reason = "unknown"
    # dynesty's add_live_points is a generator: the final live points join the saved run
    # only when it is iterated (a plain call adds nothing)
    added = sampler.add_live_points()
    if added is not None:
        for _ in added:
            pass
    if bar is not None:
        bar.close()
    if pool is not None:
        pool.close()
    r = sampler.results
    n = len(r.logl)
    n_added = n - it
    if n_added != int(nlive):
        import warnings
        warnings.warn(f"nested sampling: {n} saved samples after {it} iterations, i.e. {n_added} "
                      f"final live points added (expected {int(nlive)})", RuntimeWarning)
    is_live = np.zeros(n, bool)
    is_live[n - max(n_added, 0):] = True
    return {"samples": np.asarray(r.samples, float), "logl": np.asarray(r.logl, float),
            "logwt": np.asarray(r.logwt, float), "logvol": np.asarray(r.logvol, float),
            "logz": np.asarray(r.logz, float), "logzerr": np.asarray(r.logzerr, float),
            "information": np.asarray(r.information, float),
            "samples_it": np.asarray(getattr(r, "samples_it", np.arange(n)), int),
            "ncall": np.asarray(r.ncall, int), "is_live": is_live,
            "stop": {"dlogz_requested": float(dlogz), "dlogz_achieved": float(delta),
                     "reason": reason, "met": bool(reason == "dlogz"),
                     "ncall": int(np.sum(r.ncall)), "niter": int(it), "nlive": int(nlive),
                     "live_points_added": int(n_added),
                     "maxcall": maxcall, "bound": bound, "sample": sample, "batch": batch,
                     "seconds": time.time() - t0},
            "seed": int(seed),
            "restart": "not checkpointed: an interrupted nested run restarts from the "
                       "beginning with the same seed"}


def posterior_weights(nested):
    """Normalized posterior weights of the saved nested samples."""
    lw = np.asarray(nested["logwt"], float) - float(np.asarray(nested["logz"])[-1])
    w = np.exp(lw - lw.max())
    return w / w.sum()


def equal_weight_indices(nested, n=None, seed=0):
    """Indices of an equal-weight resample of the saved samples (systematic
    resampling of the posterior weights); a derived view, never a
    replacement for the weighted samples."""
    w = posterior_weights(nested)
    n = int(n or max(1, round(1.0 / np.sum(w ** 2))))
    rng = np.random.default_rng(int(seed))
    pos = (rng.uniform() + np.arange(n)) / n
    return np.searchsorted(np.cumsum(w), pos).clip(0, len(w) - 1)


def select_best_fit(nested):
    """Index of the saved sample with the highest finite log-likelihood (not
    the largest posterior weight, not marginal medians)."""
    logl = np.asarray(nested["logl"], float)
    ok = np.isfinite(logl)
    if not ok.any():
        raise ValueError("no saved nested sample has a finite likelihood")
    return int(np.flatnonzero(ok)[np.argmax(logl[ok])])


def select_representatives(nested, n_seeds, seed=0):
    """Indices (into the saved samples) of ``n_seeds`` representative joint
    draws: k-means on the standardized equal-weight resample, the resampled
    draw nearest each centre. Representatives spread over the integrated
    posterior; they are not distinct physical solutions nor their weights."""
    from scipy.cluster.vq import kmeans2
    idx = equal_weight_indices(nested, max(4000, 50 * int(n_seeds)), seed=seed)
    if len(np.unique(idx)) <= n_seeds:
        return np.unique(idx)
    X = np.asarray(nested["samples"], float)[idx]
    sd = X.std(0)
    Z = (X - X.mean(0)) / np.where(sd > 0, sd, 1.0)
    cen, _ = kmeans2(Z, int(n_seeds), iter=50, minit="++", seed=int(seed))
    pick = [int(idx[np.argmin(((Z - c) ** 2).sum(1))]) for c in cen]
    return np.unique(pick)


def nudge_inside(theta, lo, hi, margin=1e-4):
    """Move values lying on (or within ``margin`` prior widths of) a finite
    bound inside by that margin; the sampling coordinates are open
    intervals. Returns ``(theta, indices moved)``. Values outside the bounds
    are an error, not clipped."""
    theta = np.array(theta, float, copy=True)
    out = (theta < lo) | (theta > hi)
    if out.any():
        raise ValueError(f"{int(out.sum())} values lie outside their prior bounds")
    span = np.where(np.isfinite(hi - lo), hi - lo, np.inf)
    with np.errstate(invalid="ignore"):
        a, b = lo + margin * span, hi - margin * span
    finite = np.isfinite(span)
    moved = np.flatnonzero(finite & ((theta < a) | (theta > b)))
    theta[moved] = np.clip(theta[moved], a[moved], b[moved])
    return theta, moved


def lift(model, model1, draw, sps=None, skip=()):
    """The resolved starting state of a one-zone sample (``model1``'s theta)
    before amplitude refinement: shared parameters and non-amplitude fields
    take the sample's values (uniform fields); spatial amplitude fields start
    at total / n_pix (``log10``: minus ``log10 n_pix``; e.g. total
    ``logmass = 10`` on 100 pixels gives 8 per pixel).

    ``skip``: free parameters not lifted (they keep the model's current values
    and are expected to be set by the caller, e.g. ``initialize_model``'s
    ``custom_init_map``).

    Raises ``ValueError`` explaining the conflict when a value lies outside
    the per-pixel prior (e.g. a divided total below the per-pixel lower
    bound)."""
    sps = model.components if sps is None else sps
    lay, lay1 = model.layout, model1.layout
    vals = {k: np.asarray(v, float) for k, v in lay1.unpack(np.asarray(draw, float), xp=np).items()}
    amp = amplitude_names(model, sps)
    n_pix = lay.n_pix
    params = {k: np.array(v, float, copy=True) for k, v in model.params.items()}
    skip = set(skip)
    totals = {src.luminosity: src.field for src in getattr(lay, "derived", ())}
    for name in lay.free_names:
        if name in skip:
            continue
        if name in totals:
            v = vals[totals[name]]              # a parametric source's total: its one-zone field
        elif name not in vals:
            continue                            # a source's centre / shape: no one-zone value, kept
        else:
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
        flo, fhi = (np.asarray(b, float).reshape(spec.shape) for b in lay.field_bounds(name))
        bad = (params[name] < flo) | (params[name] > fhi)
        if np.any(bad):
            what = (f"the integrated total divided over {n_pix} pixels" if name in amp
                    else "the integrated value")
            first = np.ravel(params[name])[np.flatnonzero(bad.ravel())[0]]
            raise ValueError(
                f"{name}: {what} ({first:.4g}) lies outside the per-pixel prior "
                f"[{flo.min():.4g}, {fhi.max():.4g}]; widen the per-pixel prior, change the "
                "one-zone prior (integrated_prior_mapping) or start from a custom state")
    return np.asarray(lay.pack(params), float)


def fit_amplitudes(model, observations, sps, thetas, spatial_priors=None, maxiter=300,
                   tol=1e-6, margin=1e-4, progress=True, desc="stage 3: amplitude refinement",
                   fields=None, shared=False):
    """Fit the free spatial amplitude fields of each state in ``thetas``
    alone (everything else held) through the resolved posterior with all
    configured priors, by bounded L-BFGS in prior-scaled coordinates. The
    objective and its gradient are compiled once for all states. Progress
    counts completed fits (iterations are shown, not projected).

    Starts must lie inside the prior bounds (validated, never clipped); a
    value on a bound is moved ``margin`` prior widths inside and reported
    (:func:`nudge_inside`).

    Returns ``(thetas, physical log posteriors, outcomes)``: per start
    ``success``, ``message``, ``nit``, ``nfev``, ``lnp_before``, ``lnp_after``,
    ``capped`` (iteration limit reached), ``fields`` (refined names),
    ``moved_inside`` (indices nudged off a bound) and ``seconds``. Leaves
    ``model`` at the last state. ``fields``: refine only these (default: every
    free spatial amplitude map and every free parameter of a parametric
    source, e.g. a point-source AGN's total and centre), e.g. ``["logmass"]``
    to keep the AGN fixed. ``shared``: also refine every free shared
    (galaxy-wide) parameter jointly with them (stage 3's ``refine="joint"``);
    ``fields`` may then name them too.
    """
    observations = image_observations(observations, model.pixel_grid)
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize
    from .jax_sampling import _map_parameter_scales
    from ..utils.jax_dtype import float_dtype
    dtype = float_dtype()
    thetas = np.atleast_2d(np.asarray(thetas, float))
    amp = dict(amplitude_names(model, sps))
    for src in getattr(model.layout, "derived", ()):     # a parametric source: its total, centre and shape
        amp.update({n: "source" for n in src.input_names() if model.layout.is_free(n)})
    if shared:                                            # joint refinement: the galaxy-wide parameters too
        amp.update({n: "shared" for n in model.layout.shared_names
                    if model.layout.is_free(n) and n not in amp})
    if fields is not None:
        unknown = [n for n in fields if n not in amp]
        if unknown:
            raise ValueError(f"fit_amplitudes: {unknown} are not free spatial amplitude maps or parametric-source "
                             f"parameters {sorted(amp)}")
        amp = {n: amp[n] for n in fields}
    idx = (np.concatenate([np.arange(model.ndim)[model.theta_index[n]] for n in amp])
           if amp else np.zeros(0, int))
    lp, _, _ = model.build_log_posterior_fn(observations, sps, spatial_priors=spatial_priors)
    phys = lp.physical
    lo, hi = (np.asarray(x, float) for x in phys.bounds)
    offset = float(phys.lnp_offset)
    scales = np.asarray(_map_parameter_scales(model), float)[idx]
    idx_j, sc_j = jnp.asarray(idx), jnp.asarray(scales, dtype=dtype)
    lo_j, hi_j = jnp.asarray(lo, dtype=dtype), jnp.asarray(hi, dtype=dtype)

    @jax.jit
    def neg_vg(x, theta):
        def f(x_):
            # the first trial step often puts values on their bounds, and float32 rounding can land just outside, where
            # the prior is -inf and the line search gives up without moving (as in run_jax_optimize)
            t = theta.at[idx_j].add(sc_j * x_)
            return -phys(t + jax.lax.stop_gradient(jnp.clip(t, lo_j, hi_j) - t))
        return jax.value_and_grad(f)(x)

    lnp_j = jax.jit(phys)
    bar = None
    if progress:
        try:
            from ..utils.progress import tqdm
            bar = tqdm(total=len(thetas), unit=" start",
                       desc=desc)
        except ImportError:
            pass
    out, lnps, outcomes = [], [], []
    for k, th in enumerate(thetas):
        t0 = time.time()
        th, moved = nudge_inside(th, lo, hi, margin)
        lnp0 = float(lnp_j(jnp.asarray(th, dtype=dtype))) + offset
        rec = {"fields": sorted(amp), "moved_inside": moved.tolist(), "lnp_before": lnp0,
               "success": True, "message": "nothing to refine", "nit": 0,
               "nfev": 0, "capped": False}
        if len(idx):
            th_j = jnp.asarray(th, dtype=dtype)
            f0 = [None]
            n_it = [0]

            def obj(x):
                v, g = neg_vg(jnp.asarray(x, dtype=dtype), th_j)
                v = float(v)
                if f0[0] is None:
                    f0[0] = v
                return v - f0[0], np.asarray(g, np.float64)

            def cb(*_):
                n_it[0] += 1
                if bar is not None and n_it[0] % 10 == 0:
                    bar.set_postfix(refresh=True, start=f"{k + 1}/{len(thetas)}",
                                    iteration=n_it[0])

            bounds = np.column_stack(((lo[idx] - th[idx]) / scales, (hi[idx] - th[idx]) / scales))
            res = minimize(obj, np.zeros(len(idx)), jac=True, method="L-BFGS-B", bounds=bounds,
                           callback=cb, options=dict(maxiter=int(maxiter), ftol=tol))
            th = th.copy()
            # L-BFGS-B keeps x inside its box; rounding of x * scale can leave a hair outside
            th[idx] = np.clip(th[idx] + scales * res.x, lo[idx], hi[idx])
            th, moved2 = nudge_inside(th, lo, hi, margin)
            stuck = res.nit > 0 and not np.any(res.x)         # scipy calls "no change" converged
            rec.update(success=bool(res.success) and not stuck, nit=int(res.nit),
                       message=("the fit did not move from its start; " if stuck else "") + str(res.message),
                       nfev=int(res.nfev), capped=int(res.nit) >= int(maxiter),
                       moved_inside=sorted(set(rec["moved_inside"]) | set(moved2.tolist())))
        lnps.append(float(lnp_j(jnp.asarray(th, dtype=dtype))) + offset)
        rec.update(lnp_after=lnps[-1], seconds=time.time() - t0)
        outcomes.append(rec)
        out.append(th)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(refresh=False, lnP=f"{lnps[-1]:.1f}",
                            status="ok" if rec["success"] else "NOT CONVERGED")
    if bar is not None:
        bar.close()
    model.set_parameters(out[-1])
    return np.asarray(out), np.asarray(lnps), outcomes
