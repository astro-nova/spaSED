"""
jax_sampling.py -- BlackJAX NUTS sampling for spaSED.

Provides gradient-based posterior sampling using the No-U-Turn Sampler
(NUTS) from BlackJAX, with automatic step size and mass matrix adaptation.
"""

import time
import inspect
import warnings
from types import SimpleNamespace
import numpy as np
from scipy.optimize import minimize

import jax
import jax.numpy as jnp
import blackjax

try:
    from tqdm.auto import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from ..priors import SpatialPriorSet
from ..likelihood.image_noise import image_noise
from ..utils.jax_dtype import float_dtype as _float_dtype, use_float_dtype
from ..utils.verbosity import verbosity


def _resolve_estimation_dtype(estimation_dtype):
    """Resolve the ``estimation_dtype`` argument to a concrete dtype (or None).

    The mass-matrix estimators build their Hessian-vector products at this
    dtype. ``"float32"`` (default) keeps peak GPU memory low and is plenty
    precise for a preconditioner, even when sampling itself runs in float64.
    ``None`` defers to the global precision (``jax_enable_x64``).
    """
    if estimation_dtype is None:
        return None
    return {"float32": jnp.float32, "float64": jnp.float64}.get(
        estimation_dtype, estimation_dtype)


__all__ = ["run_jax_nuts", "run_jax_optimize",
           "make_map_starts", "run_multistart_optimize",
           "estimate_coarse_correction", "make_slice_patterns",
           "prepare_sampling",
           "estimate_diag_inverse_mass_matrix",
           "estimate_block_diag_inverse_mass_matrix",
           "estimate_gn_block_diag_imm",
           "estimate_gn_block_diag_imm_fast",
           "estimate_shared_block",
           "assess_inverse_mass_matrix"]


def _constrain_samples_on_cpu(positions, constrain_fn):
    """Apply a constraint map on CPU without changing position precision."""
    positions = np.asarray(positions)
    cpu = jax.devices("cpu")[0]
    constrain_vmap_cpu = jax.jit(jax.vmap(constrain_fn), backend="cpu")
    positions_cpu = jax.device_put(positions, cpu)
    return np.asarray(constrain_vmap_cpu(positions_cpu))


def _tqdm_progress_bar_scan(num_samples):
    """Wrap a scan function with a tqdm progress bar via jax.debug.callback."""
    bar = _tqdm(total=num_samples, desc="NUTS sampling")

    def _update(step, **kwargs):
        bar.update(int(step) - bar.n)
        if int(step) >= num_samples:
            bar.close()

    def wrapper(scan_fn):
        def wrapped(state, xs):
            result = scan_fn(state, xs)
            step = xs[0] + 1
            jax.debug.callback(_update, step)
            return result
        return wrapped
    return wrapper




def _map_parameter_scales(model):
    """Half the central 68% prior interval, in physical parameter units."""
    return model.layout.prior_scales()


def run_jax_optimize(observations, model, sps,
                     spatial_priors=None,
                     method="L-BFGS-B",
                     maxiter=500,
                     tol=1e-4,
                     center=True,
                     n_recenter=1,
                     recenter_min_gain=1.0,
                     verbose=None,
                     parameterization="auto",
                     jacobian=False,
                     freeze=None,
                     **min_opts):
    """Find the MAP estimate via gradient-based optimization.

    Uses JAX autodiff for exact gradients and ``scipy.optimize.minimize``
    for the optimizer (no extra dependencies). Optimization is performed
    in scaled physical coordinates with explicit prior bounds for L-BFGS-B
    scene fits. This avoids false convergence caused by saturated sigmoid
    derivatives. The returned ``u_map`` remains in **bare-bijection**
    coordinates, for the IMM estimators and NUTS.

    Centering (``center=True``, default) optimizes the reference-centered
    log-posterior (see ``JaxSceneModel.build_log_posterior_fn``) and then
    **re-centers on the current best and re-solves** ``n_recenter`` times.
    This matters for actually reaching the mode: scipy's L-BFGS-B stopping
    test is *relative* (``df <= ftol * max(|f|, 1)``), so on an uncentered
    objective of magnitude ~1e6 it stops once the gain per iteration drops
    below ``tol * 1e6`` — typically thousands of lnp units short of the
    optimum along sloppy directions (the chain then "finds a better point"
    during sampling). Near a good reference the centered objective is O(1),
    making the same ``tol`` effectively absolute, and the delta-chi2 form
    keeps small improvements resolvable in float32.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        Same as ``run_jax_nuts``.

    method : str, optional
        scipy.optimize method. Default ``"L-BFGS-B"`` (quasi-Newton, well
        suited to high-dim correlated posteriors). ``"trust-ncg"`` or
        ``"Newton-CG"`` also work but require more memory.

    maxiter : int, optional
        Maximum optimizer iterations **per stage**. Default 500.

    tol : float, optional
        Convergence tolerance on log-posterior. Default 1e-4. With
        ``center=True`` the later (re-centered) stages interpret this
        near-absolutely; with ``center=False`` it is relative to the raw
        |lnp| (see above).

    center : bool, optional
        Optimize the centered log-posterior. Default True.

    n_recenter : int, optional
        Maximum number of re-centered refinement solves after the first
        stage (each re-centers ``u_ref`` on the current best and restarts
        the optimizer there). Each stage pays one JIT recompile. Default 1;
        set generously (e.g. 10) and let ``recenter_min_gain`` stop the
        ladder. Ignored when ``center=False``.

    recenter_min_gain : float, optional
        Stop re-centering once a stage improves the log-posterior by less
        than this many lnp units. The stage ladder converges geometrically
        (each stage's ftol threshold scales with that stage's descent
        depth), so this is the natural stopping rule. For sampling prep,
        gains below ~sqrt(ndim) are already irrelevant. Default 1.0.

    verbose : bool, optional
        Print progress every 10 iterations. Default True.

    parameterization : {"auto", "physical", "unconstrained"}
        ``auto`` uses scaled physical coordinates for L-BFGS-B when the
        model exposes a physical posterior; otherwise uses the original
        unconstrained coordinates. ``physical`` requires L-BFGS-B and that
        interface. ``unconstrained`` explicitly selects the legacy path.
        Physical scales are half the central 68% interval of each prior.

    jacobian : bool, optional
        If True, maximize the density of the sampler's bare unconstrained
        coordinates, ``log p(theta(u)) + log|d theta / d u|``, instead of the
        physical posterior (uses the unconstrained parameterization). When
        the physical MAP puts parameters on prior bounds, that optimum has no
        finite sigmoid coordinate; this one is interior and is the better
        reference for ``mass_chol``, :func:`estimate_coarse_correction` and
        centering: set ``model.theta = result["theta_map"]`` and pass
        ``u_map=result["u_map"]`` to the estimators. It is a reference point
        for the sampler's coordinates, not a summary of the posterior. Start
        it from the physical MAP; it typically needs more iterations, e.g.
        ``n_recenter=5, maxiter=2000, maxcor=50``. Default False.

    freeze : list of str, optional
        Parameter names held at their current values (their gradient is
        zeroed, so L-BFGS never moves them). Used for staged optimization,
        e.g. ``logmass`` alone first, see :func:`run_multistart_optimize`.

    **min_opts :
        Extra options forwarded to ``scipy.optimize.minimize`` ``options``.

    Returns
    -------
    result : dict
        Dictionary with keys:

        - ``"theta_map"`` : ndarray, MAP estimate in physical parameter space
        - ``"u_map"`` : ndarray, MAP in **bare** unconstrained space (feed to
          the IMM estimators; ``run_jax_nuts`` recenters itself from
          ``model.theta``). Exact doubly bounded endpoints in ``theta_map``
          map to a finite interior initialization, 1e-4 of the interval
          inward; ``theta_map`` itself retains the optimizer's boundary value.
        - ``"log_posterior"`` : float, **absolute** log-posterior at MAP
          (centered value + offset; comparable across runs). With
          ``jacobian=True`` this is the sampler-coordinate density.
        - ``"physical_log_posterior"`` : float, absolute physical
          log-posterior (no transform Jacobian) at ``theta_map``
        - ``"lnp_offset"`` : float, the final stage's centering constant
        - ``"n_iter"`` : int, optimizer iterations summed over stages
        - ``"n_fev"`` : int, function evaluations summed over stages
        - ``"success"`` : for physical optimization, requires both SciPy
          success and the projected-gradient stopping criterion; for the
          legacy path, the SciPy flag alone
        - ``"scipy_success"`` : original SciPy convergence flag (final stage)
        - ``"projected_gradient_norm"``, ``gradient_converged`` : physical
          optimization stationarity diagnostics (None for the legacy path)
        - ``"parameterization"`` : actual coordinates used by the optimizer
        - ``"message"`` : termination message, including a failed gradient check
        - ``"scipy_result"`` : final stage's ``OptimizeResult``; ``res.x``
          uses the reported parameterization and final stage's centering.
          Use ``"u_map"`` for the bare-space optimum.
        - ``"history"`` : list of (iter, -lnP_absolute) tuples across stages
        - ``"constrain_fn"`` : maps final-stage optimizer coordinates to
          physical parameters; ``.z_to_u`` maps them to bare NUTS coordinates

    duration : float
        Wall time in seconds.
    """
    verbose = verbosity(verbose, model)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    if parameterization not in ("auto", "physical", "unconstrained"):
        raise ValueError("parameterization must be auto, physical, or unconstrained")
    if parameterization == "physical" and method.upper() != "L-BFGS-B":
        raise ValueError("physical MAP coordinates require method='L-BFGS-B'")
    if jacobian:
        if parameterization == "physical":
            raise ValueError("jacobian=True optimizes in unconstrained "
                             "coordinates; parameterization='physical' is not "
                             "available")
        parameterization = "unconstrained"
    ndim = model.ndim
    free_mask = np.ones(ndim, dtype=bool)
    for name in (freeze or ()):
        if name not in model.theta_index:
            raise ValueError(f"freeze: '{name}' is not a free parameter")
        free_mask[model.theta_index[name]] = False
    if not free_mask.any():
        raise ValueError("freeze: every free parameter is frozen")
    theta_best = np.asarray(model.theta, dtype=np.float64).copy()
    n_stages = 1 + max(0, int(n_recenter)) if center else 1
    if verbose:
        print(f"JAX MAP optimization: {ndim} free parameters, "
              f"method={method}, maxiter={maxiter}/stage"
              + (f", centered ({n_stages} stages)" if center else ""))
        if jacobian:
            print("  objective: sampler-coordinate density (with log-Jacobian)")
        if freeze:
            print(f"  frozen: {list(freeze)} ({int((~free_mask).sum())} entries)")

    history = []
    u_ref = "init" if center else None
    total_nit = 0
    total_nfev = 0
    t_start = time.time()

    for stage in range(n_stages):
        log_posterior_fn, constrain_fn, unconstrain_fn = \
            model.build_log_posterior_fn(
                observations, sps, spatial_priors=spatial_priors, u_ref=u_ref,
                include_transform_jacobian=bool(jacobian))
        physical = (method.upper() == "L-BFGS-B"
                    and parameterization != "unconstrained"
                    and hasattr(log_posterior_fn, "physical"))
        if parameterization == "physical" and not physical:
            raise TypeError("model must expose log_posterior.physical")
        optimizer_bounds = None
        if physical:
            posterior = log_posterior_fn.physical
            lower, upper = posterior.bounds
            if stage == 0:
                scales = _map_parameter_scales(model)
                theta_best = np.clip(theta_best, lower, upper)
            origin = theta_best.copy() if center else np.zeros(ndim)
            origin_j = jnp.asarray(origin, dtype=_float_dtype())
            scales_j = jnp.asarray(scales, dtype=_float_dtype())
            lower_j = jnp.asarray(lower, dtype=_float_dtype())
            upper_j = jnp.asarray(upper, dtype=_float_dtype())

            def optimizer_to_theta(x):
                theta = origin_j + scales_j * x
                # SciPy enforces bounds. Only correct endpoint round-off;
                # preserve the one-sided physical gradient at the boundary.
                correction = jnp.clip(theta, lower_j, upper_j) - theta
                return theta + jax.lax.stop_gradient(correction)

            def optimizer_to_u(x):
                return constrain_fn.z_to_u(
                    unconstrain_fn(optimizer_to_theta(x)))

            optimizer_to_theta.z_to_u = optimizer_to_u
            objective = lambda x: posterior(optimizer_to_theta(x))
            optimizer_bounds = np.column_stack(
                ((lower - origin) / scales, (upper - origin) / scales))
            u0_np = (theta_best - origin) / scales
            lnp_offset = float(posterior.lnp_offset)
            if verbose and stage == 0:
                print("  MAP coordinates: scaled physical parameters with explicit bounds")
        else:
            optimizer_to_theta = constrain_fn
            objective = log_posterior_fn
            lnp_offset = float(getattr(log_posterior_fn, "lnp_offset", 0.0))
            if stage == 0:
                u0 = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
            else:
                u0 = jnp.zeros(ndim, dtype=_float_dtype())
            u0_np = np.asarray(u0, dtype=np.float64)

        # JIT a combined value+grad of -log_posterior (we minimize).
        # Recompiled per stage (the reference constants change). Frozen
        # entries get zero gradient; L-BFGS's steps then never move them.
        mask_j = jnp.asarray(free_mask, dtype=_float_dtype())

        @jax.jit
        def neg_value_and_grad(u):
            val, grad = jax.value_and_grad(objective)(u)
            return -val, -grad * mask_j

        # Trigger compilation (separates compile time from optimize time)
        t_compile = time.time()
        val0, _ = neg_value_and_grad(jnp.asarray(u0_np, dtype=_float_dtype()))
        val0.block_until_ready()
        t_compile = time.time() - t_compile
        if verbose:
            print(f"  [stage {stage + 1}/{n_stages}] compile + first eval: "
                  f"{t_compile:.1f}s, initial -lnP = "
                  f"{float(val0) - lnp_offset:.6e}")

        # Cache the most recent objective value so the progress callback
        # doesn't pay a full extra forward+grad eval per iteration.
        last_f = [float(val0)]

        def scipy_objective(u_np):
            u_j = jnp.asarray(u_np, dtype=_float_dtype())
            val, grad = neg_value_and_grad(u_j)
            f = float(np.asarray(val, dtype=np.float64))
            last_f[0] = f
            return f, np.asarray(grad, dtype=np.float64)

        def callback(u_np, *args):
            # Some scipy methods pass (xk, OptimizeResult); accept either.
            # last_f is the most recent line-search eval — for L-BFGS-B that
            # is the accepted iterate.
            history.append((len(history), last_f[0] - lnp_offset))
            if verbose and len(history) % 10 == 0:
                print(f"    iter {len(history):4d}: -lnP = "
                      f"{history[-1][1]:.6e}")

        options = dict(maxiter=maxiter, disp=False)
        options.update(min_opts)

        res = minimize(
            scipy_objective, u0_np,
            jac=True, method=method, tol=tol, bounds=optimizer_bounds,
            callback=callback, options=options,
        )
        total_nit += int(res.nit)
        total_nfev += int(res.nfev)

        # A failed line search can report a non-finite trial value while
        # res.x still holds a finite accepted iterate. Evaluate that point.
        res.fun, res.jac = scipy_objective(res.x)
        if not np.isfinite(res.fun) or not np.all(np.isfinite(res.jac)):
            raise FloatingPointError("MAP optimizer returned a non-finite value or gradient")
        u_best = jnp.asarray(res.x, dtype=_float_dtype())
        theta_best = np.asarray(optimizer_to_theta(u_best))
        u_map_bare = np.asarray(optimizer_to_theta.z_to_u(u_best))
        # The gain in lnp this stage = the centered objective scipy actually
        # minimized (it starts each re-centered stage at ~0; the offset
        # cancels in the difference).
        stage_gain = float(val0) - float(res.fun)
        if verbose:
            print(f"  [stage {stage + 1}/{n_stages}] {res.message} "
                  f"(nit={res.nit}, -lnP = {float(res.fun) - lnp_offset:.6e}, "
                  f"stage gain = {stage_gain:.3e})")
        # Stop the ladder once a stage stops paying.
        if stage_gain < recenter_min_gain:
            if verbose and stage + 1 < n_stages:
                print(f"  Stage gain {stage_gain:.3e} < recenter_min_gain="
                      f"{recenter_min_gain:g}; stopping re-centering early.")
            break
        # Next stage re-centers on the current optimum.
        u_ref = u_map_bare

    duration = time.time() - t_start

    theta_map = theta_best
    final_lnp = float(-res.fun) + lnp_offset
    physical_fn = log_posterior_fn.physical
    physical_lnp = (float(physical_fn(jnp.asarray(theta_best, dtype=_float_dtype())))
                    + float(physical_fn.lnp_offset))
    projected_gradient_norm = gradient_converged = None
    success = bool(res.success)
    message = str(res.message)
    if physical:
        # Projected gradient is zero for an outward gradient at a valid
        # constrained optimum, but detects inward improvements at a bound.
        projected = res.x - np.clip(res.x - res.jac,
                                    optimizer_bounds[:, 0], optimizer_bounds[:, 1])
        projected_gradient_norm = float(np.max(np.abs(projected)))
        gtol = min_opts.get("gtol", tol if tol is not None else 1e-5)
        gradient_converged = projected_gradient_norm <= gtol
        success = success and gradient_converged
        if not gradient_converged:
            message += (f"; projected gradient {projected_gradient_norm:.3e} "
                        f"exceeds gtol={gtol:g}")

    if verbose:
        print(f"  Converged: {success} ({message})")
        print(f"  Final lnP = {final_lnp:.6e}, iters = {total_nit}, "
              f"fevals = {total_nfev}")
        if jacobian:
            print(f"  Physical lnP at this point = {physical_lnp:.6e}")
        print(f"  Wall time: {duration:.1f}s")

    result = {
        "theta_map": theta_map,
        "u_map": u_map_bare,
        "log_posterior": final_lnp,
        "physical_log_posterior": physical_lnp,
        "jacobian": bool(jacobian),
        "lnp_offset": lnp_offset,
        "n_iter": total_nit,
        "n_fev": total_nfev,
        "success": success,
        "scipy_success": bool(res.success),
        "projected_gradient_norm": projected_gradient_norm,
        "gradient_converged": gradient_converged,
        "parameterization": "physical" if physical else "unconstrained",
        "message": message,
        "scipy_result": res,
        "history": history,
        # a closure: pickles as a stub, so the whole result (and a multistart
        # result holding it) can be saved
        "constrain_fn": _PicklableClosure(optimizer_to_theta),
    }
    return result, duration


class _PicklableClosure:
    """Wraps a local function so the object holding it can be pickled; after
    unpickling, calling it raises (the closure itself cannot be restored)."""

    def __init__(self, fn):
        self._fn = fn
        for k, v in getattr(fn, "__dict__", {}).items():
            setattr(self, k, v)

    def __call__(self, *args, **kwargs):
        if self._fn is None:
            raise RuntimeError("this function was not saved with the result (pickled); "
                               "rerun the optimization to use it")
        return self._fn(*args, **kwargs)

    def __getstate__(self):
        return {"_fn": None}


def make_map_starts(model, n_starts=10, keep=("logmass",), include_current=True,
                    shared=True, margin=0.05, rng_seed=0):
    """Dispersed starting points for :func:`run_multistart_optimize`.

    Each new start sets every free parameter not in ``keep`` to a value at a
    prior quantile, stratified across starts (Latin hypercube over the
    central ``1 - 2 * margin`` of each prior): spatial parameters get one
    value across the whole galaxy, shared parameters (if ``shared``) their
    own quantile. Nothing is specific to particular parameters: whichever
    are free in the model (ages, dust, metallicity, AGN amplitude, ...) are
    spread, so the starts cover combinations along whatever degeneracies the
    model has. Parameters in ``keep`` stay at their current values (default
    ``logmass``, which the first optimization stage refits, so degeneracies
    of mass with anything else are explored through the other parameter).
    Multi-component parameters get the same quantile for every component;
    put them in ``keep`` (e.g. ``logsfr_ratios``) to leave them alone.

    Parameters
    ----------
    model : JaxSceneModel
    n_starts : int, optional
        Total number of starts, including the current point. Default 10.
    keep : sequence of str, optional
    include_current : bool, optional
        Make the model's current ``theta`` (the pipeline initialization) the
        first start. Default True.
    shared : bool, optional
        Also spread the free shared parameters not in ``keep``. Default True.
    margin : float, optional
        Prior-quantile margin kept from each end. Default 0.05.
    rng_seed : int, optional

    Returns
    -------
    starts : list of (label, theta)
    """
    layout = model.layout
    rng = np.random.default_rng(rng_seed)
    base = np.asarray(model.theta, dtype=np.float64)
    starts = [("current", base.copy())] if include_current else []
    n_new = int(n_starts) - len(starts)
    if n_new <= 0:
        return starts
    names = [n for n in layout.free_names
             if n not in keep and (shared or layout.spec(n).spatial)
             and layout.spec(n).prior is not None]
    quantiles = {}
    for name in names:
        strata = (rng.permutation(n_new) + rng.uniform(size=n_new)) / n_new
        quantiles[name] = margin + (1.0 - 2.0 * margin) * strata
    for k in range(n_new):
        theta = base.copy()
        parts = []
        for name in names:
            spec = layout.spec(name)
            q = quantiles[name][k]
            value = np.asarray(spec.prior.unit_transform(np.full(spec.shape, q)),
                               dtype=np.float64)
            theta[model.theta_index[name]] = np.broadcast_to(
                value, spec.shape).reshape(-1)
            parts.append(f"{name}@q{q:.2f}")
        starts.append((", ".join(parts) or f"start {k + 1}", theta))
    return starts


def _print_optima_summary(reps, entries, region_items, item_scales, n_show=4):
    """Short summary of the distinct optima: lnP and the most different summaries."""
    best = reps[0]["log_posterior"]
    n = len(reps)
    if n == 1:
        print(f"All {len(entries)} starts reached the same optimum "
              f"(lnP = {best:.1f}): 1 candidate region.")
        return
    # Rank the summaries by how much the optima differ, in prior scales; keep
    # the most different summary of each parameter, then the n_show most
    # different parameters.
    means = np.array([r["regional_means"] for r in reps])            # (n, n_items)
    unit = np.asarray(item_scales, dtype=np.float64)
    spread = (means.max(axis=0) - means.min(axis=0)) / np.where(unit > 0, unit, 1.0)
    best_item = {}
    for i, (label, name, *_rest) in enumerate(region_items):
        if name not in best_item or spread[i] > spread[best_item[name]]:
            best_item[name] = i
    shown = sorted(best_item.values(), key=lambda i: -spread[i])[:n_show]
    labels = [region_items[i][0] for i in shown]
    width = max([len(lab) for lab in labels] + [len("starts")])
    col = 11
    print(f"{n} distinct optima from {len(entries)} starts "
          f"(best lnP = {best:.1f}):")
    print(f"  {'':<{width}s}" + "".join(f"{'optimum ' + str(r['optimum']):>{col}s}" for r in reps))
    print(f"  {'dlnP':<{width}s}" + "".join(f"{r['log_posterior'] - best:>{col}.1f}" for r in reps))
    print(f"  {'starts':<{width}s}" + "".join(f"{r['n_starts']:>{col}d}" for r in reps))
    for i in shown:
        print(f"  {region_items[i][0]:<{width}s}"
              + "".join(f"{r['regional_means'][i]:>{col}.3g}" for r in reps))
    print(f"  (the {len(shown)} regional means that differ most; all of them are in "
          "ms['distinct'][k]['regional_means'], labels in ms['region_labels'])")
    print(f"{n} candidate regions: prepare_sampling starts one chain from each, "
          "and the warmup shows which of them lead to the same posterior region.")


def run_multistart_optimize(observations, model, sps, starts=None,
                            spatial_priors=None, n_starts=10,
                            stage1_free=("logmass",),
                            group_by="regions", region_tol=0.2,
                            merge_connected=True, barrier_tol=50.0, n_path=11,
                            lnp_tol=10.0, theta_tol=0.1,
                            set_best=True, verbose=None,
                            **optimize_kwargs):
    """Staged MAP optimization from several starts, with distinct optima listed.

    A single optimization can stop in a narrow local optimum far from the
    best one (in the investigation that motivated this, the pipeline's
    initialization led to an optimum 1750 lnP below the one reached from
    every other start). Each start is optimized in two stages: first only
    ``stage1_free`` (default ``logmass``, so the normalization matches the
    starting stellar populations), then everything. The optima are then
    sorted and grouped, and the number of distinct optima is printed with
    their regional means.

    Defaults: ``tol=1e-4``, ``maxiter=5000`` and one re-centering round.
    L-BFGS-B stops when one iteration improves the objective by less than
    ``tol`` times the lnP gained so far; the re-centering round resets that
    reference and lets a run that stopped on a slow slope continue. In the
    fit that set these defaults, ``tol=1e-4`` with one round reached the best
    optimum to within 2 lnP of ``tol=1e-6`` in about half the time, while
    ``tol=1e-4`` without re-centering stopped ~350 lnP short and ``tol=1e-3``
    stopped after 30-100 iterations next to the starting points (so every
    start looked like a distinct optimum).
    :func:`prepare_sampling` refines the reference with its own settings.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        As for :func:`run_jax_optimize`.
    starts : list of (label, theta) or list of theta, optional
        Default :func:`make_map_starts(model, n_starts) <make_map_starts>`.
    n_starts : int, optional
        Number of starts (including the current point) when ``starts`` is not
        given. Default 10.
    stage1_free : sequence of str or None, optional
        Parameters free in the first stage. ``None`` or empty skips it.
    group_by : {"regions", "pixels"}, optional
        How optima are grouped. ``"regions"`` (default): the same optimum if
        every free shared parameter and every regional mean (each free
        spatial parameter and component over core / mid / outer annuli, see
        :func:`spased.fitting.diagnostics.compare_chains`) differs by less
        than ``region_tol`` prior scales. This is robust to loose
        convergence, which leaves endpoints in one basin with different
        log-posteriors and pixel-level details. ``"pixels"``: the same
        optimum if the log-posteriors differ by less than ``lnp_tol`` **and**
        the RMS difference over all parameters is below ``theta_tol`` prior
        scales (suits tightly converged optimizations).
    region_tol : float, optional
        Default 0.2. (The two posterior regions of the fit that motivated this
        differed by 1-2 prior scales in outer-annulus age and dust.)
    merge_connected : bool, optional
        After grouping, evaluate the physical log-posterior at ``n_path``
        points on the straight line (in physical parameters, which stays
        inside the prior box) between every pair of optima, and merge optima
        whose path never dips more than ``barrier_tol`` below the lower
        endpoint: they lie in one basin, e.g. along a flat degeneracy where
        the optimizer stopped at different points (a delayed-tau tage-tau
        ridge, an AGN-luminosity-mass trade-off). A dip only shows that this
        straight path has a barrier, not that no path avoids it, so merging
        errs on the side of keeping optima apart. Default True.
    barrier_tol : float, optional
        Default 50 (lnP units). In the fit that motivated this, points on one
        flat tage-tau ridge differed by tens in lnP, while separate posterior
        regions differed by hundreds to thousands.
    n_path : int, optional
        Points per path, including the endpoints. Default 11.
    lnp_tol, theta_tol : float, optional
        For ``group_by="pixels"``. Defaults 10 and 0.1.
    set_best : bool, optional
        Leave ``model.theta`` at the best optimum (default); otherwise
        restore the original ``theta``.
    verbose : int or bool, optional
        0: silent; 1 (default): a progress bar over the starts, then the
        number of distinct optima with their log-posteriors and the regional
        means that differ most between them; 2 or ``"debug"``: also one line
        per start (termination message, projected gradient), the path-check
        table and all regional means.
    **optimize_kwargs :
        Passed to both stages of :func:`run_jax_optimize` (e.g.
        ``n_recenter``, ``maxiter``, ``jacobian``).

    Returns
    -------
    out : dict
        ``results`` (list sorted by ``log_posterior``, best first, each a dict
        with ``label``, ``log_posterior``, ``physical_log_posterior``,
        ``theta_map``, ``u_map``, ``optimum`` (group id), ``distance_to_best``
        (prior-scale RMS), ``success``, ``message`` (the optimizer's
        termination message), ``projected_gradient_norm``, ``n_iter``,
        ``duration`` and the full ``result``), ``best`` (the first entry),
        ``n_distinct``, ``distinct`` (one representative entry per group,
        best first, with ``n_starts`` and ``merged``: the optima of the
        grouping step it absorbed), ``region_labels`` (the names of the
        entries' ``regional_means``, physical units) and ``barriers`` (the
        largest lnP dip on the path between each pair of grouped optima, or
        None).

    Notes
    -----
    In float32, L-BFGS often stops on a failed line search ("ABNORMAL ...")
    or the projected-gradient check before reaching ``gtol``, so ``success``
    can be False at a usable optimum. The optima are used as chain starts and
    to build the reference, not as estimates; the messages and gradient norms
    are reported so that a start that stopped early is visible.
    """
    lvl = verbosity(verbose, model)
    optimize_kwargs.pop("freeze", None)
    optimize_kwargs.setdefault("verbose", False)
    optimize_kwargs.setdefault("tol", 1e-4)
    optimize_kwargs.setdefault("maxiter", 5000)
    optimize_kwargs.setdefault("n_recenter", 1)
    if group_by not in ("regions", "pixels"):
        raise ValueError(f"group_by must be 'regions' or 'pixels', got {group_by!r}")
    layout = model.layout
    theta_orig = np.asarray(model.theta, dtype=np.float64).copy()

    # Regional means (fixed annuli from the initial logmass map), physical
    # and in prior-scale units, for grouping and for the summary table.
    from .diagnostics import _default_regions
    regions = _default_regions(model)
    n_y, n_x = layout.grid_shape
    scales = np.asarray(layout.prior_scales(), dtype=np.float64)
    region_items = []
    for name in layout.shared_names:
        if name not in model.theta_index:
            continue
        n_comp = int(np.size(np.arange(model.ndim)[model.theta_index[name]]))
        for c in range(n_comp):
            region_items.append((name if n_comp == 1 else f"{name}_{c}", name, None, c, n_comp))
    for name in layout.spatial_names:
        if name not in model.theta_index:
            continue
        shape = layout.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        for rname, mask in regions.items():
            for c in range(n_comp):
                label = f"{name}[{rname}]" if n_comp == 1 else f"{name}_{c}[{rname}]"
                region_items.append((label, name, np.asarray(mask, bool), c, n_comp))

    def regional_means(theta, scaled=False):
        x = theta / scales if scaled else theta
        out = []
        for _, name, mask, c, n_comp in region_items:
            if mask is None:                              # shared parameter
                out.append(float(np.ravel(x[model.theta_index[name]])[c]))
                continue
            f = x[model.theta_index[name]].reshape(n_y, n_x, n_comp)
            out.append(float(f[mask, c].mean()))
        return np.asarray(out)

    if starts is None:
        starts = make_map_starts(model, n_starts=n_starts)
    starts = [s if isinstance(s, tuple) else (f"start {i}", s)
              for i, s in enumerate(starts)]
    stage1 = [n for n in (stage1_free or ()) if n in model.theta_index]
    freeze1 = [n for n in layout.free_names if n not in stage1] if stage1 else []

    entries = []
    bar = (_tqdm(total=len(starts), desc="MAP starts")
           if lvl >= 1 and HAS_TQDM else None)
    say = bar.write if bar is not None else print
    for k, (label, theta0) in enumerate(starts):
        t0 = time.time()
        model.set_parameters(np.asarray(theta0, dtype=np.float64))
        if stage1 and freeze1:
            res1, _ = run_jax_optimize(observations, model, sps,
                                       spatial_priors=spatial_priors,
                                       freeze=freeze1, **optimize_kwargs)
            model.set_parameters(res1["theta_map"])
        res, _ = run_jax_optimize(observations, model, sps,
                                  spatial_priors=spatial_priors,
                                  **optimize_kwargs)
        entry = {"label": label,
                 "log_posterior": float(res["log_posterior"]),
                 "physical_log_posterior": float(res["physical_log_posterior"]),
                 "theta_map": np.asarray(res["theta_map"], dtype=np.float64),
                 "u_map": res["u_map"],
                 "success": bool(res["success"]),
                 "message": res["message"],
                 "projected_gradient_norm": res["projected_gradient_norm"],
                 "n_iter": res["n_iter"],
                 "regional_means": regional_means(np.asarray(res["theta_map"], np.float64)),
                 "duration": time.time() - t0,
                 "result": res}
        entries.append(entry)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(best_lnP=f"{max(e['log_posterior'] for e in entries):.1f}")
        if lvl >= 2:
            pg = entry["projected_gradient_norm"]
            say(f"[{k + 1}/{len(starts)}] {label}: lnP = "
                f"{entry['log_posterior']:.1f} ({entry['duration']:.0f} s, "
                f"{entry['n_iter']} iterations"
                + ("" if pg is None else f", projected gradient {pg:.2e}")
                + f"): {entry['message']}")
        elif lvl == 1 and bar is None:
            say(f"[{k + 1}/{len(starts)}] lnP = {entry['log_posterior']:.1f} "
                f"({entry['duration']:.0f} s)")
    if bar is not None:
        bar.close()

    entries.sort(key=lambda e: -e["log_posterior"])
    scales = layout.prior_scales()
    reps = []
    for e in entries:
        e["distance_to_best"] = float(np.sqrt(np.mean(
            ((e["theta_map"] - entries[0]["theta_map"]) / scales) ** 2)))
        e["optimum"] = None
        for gid, r in enumerate(reps):
            if group_by == "regions":
                d = np.max(np.abs(regional_means(e["theta_map"], scaled=True)
                                  - regional_means(r["theta_map"], scaled=True)))
                same = d < region_tol
            else:
                d = np.sqrt(np.mean(((e["theta_map"] - r["theta_map"]) / scales) ** 2))
                same = abs(e["log_posterior"] - r["log_posterior"]) < lnp_tol and d < theta_tol
            if same:
                e["optimum"] = gid
                break
        if e["optimum"] is None:
            e["optimum"] = len(reps)
            reps.append(e)
    for gid, r in enumerate(reps):
        r["merged"] = [gid]

    # Merge optima connected by a straight path without a barrier.
    barriers = None
    if merge_connected and len(reps) > 1:
        model.set_parameters(reps[0]["theta_map"])
        log_post, _, _ = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors, u_ref="init")
        phys = jax.jit(log_post.physical)
        dt = _float_dtype()
        ts = np.linspace(0.0, 1.0, max(int(n_path), 3))
        nr = len(reps)
        barriers = np.zeros((nr, nr))
        for i in range(nr):
            for j in range(i + 1, nr):
                a, b = reps[i]["theta_map"], reps[j]["theta_map"]
                vals = np.array([float(phys(jnp.asarray((1 - t) * a + t * b, dtype=dt)))
                                 for t in ts])
                barriers[i, j] = barriers[j, i] = min(vals[0], vals[-1]) - np.min(vals)
        parent = list(range(nr))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(nr):
            for j in range(i + 1, nr):
                if barriers[i, j] <= barrier_tol:
                    parent[find(j)] = find(i)
        members = {}
        for i in range(nr):                       # reps are sorted best first
            members.setdefault(find(i), []).append(i)
        groups_new = sorted(members.values(), key=min)
        old_to_new = {old: new for new, grp in enumerate(groups_new) for old in grp}
        for e in entries:
            e["optimum"] = old_to_new[e["optimum"]]
        merged_reps = []
        for new, grp in enumerate(groups_new):
            r = reps[min(grp)]
            r["merged"] = sorted(grp)
            merged_reps.append(r)
        if lvl >= 2:
            print(f"\nPath check: largest lnP dip on the straight line between optima "
                  f"(<= {barrier_tol:g}: same basin)")
            print("        " + "".join(f"{j:>8d}" for j in range(nr)))
            for i in range(nr):
                print(f"  {i:>4d}  " + "".join(
                    "       -" if i == j else f"{barriers[i, j]:8.0f}" for j in range(nr)))
            for new, grp in enumerate(groups_new):
                if len(grp) > 1:
                    print(f"  grouped optima {grp} are connected: merged into optimum {new}")
        reps = merged_reps
    for r in reps:
        r["n_starts"] = sum(e["optimum"] == r["optimum"] for e in entries)

    if lvl >= 2:
        best = entries[0]["log_posterior"]
        print(f"\n{'optimum':>7s} {'dlnP':>10s} {'dist':>6s}  start")
        for e in entries:
            print(f"{e['optimum']:7d} {e['log_posterior'] - best:10.1f} "
                  f"{e['distance_to_best']:6.3f}  {e['label']}")
        print(f"\n=== {len(reps)} distinct optim{'a' if len(reps) > 1 else 'um'} "
              f"from {len(entries)} starts (grouped by "
              f"{'regional means' if group_by == 'regions' else 'lnP and pixel distance'}"
              f"{', then merged along barrier-free paths' if barriers is not None else ''}) ===")
        labels = [it[0] for it in region_items]
        shown = range(len(labels))
        width = max([len(lab) for lab in labels] + [6])
        print(f"  {'':<{width}s}  " + "  ".join(f"optimum {r['optimum']:<3d}" for r in reps))
        print(f"  {'lnP':<{width}s}  " + "  ".join(f"{r['log_posterior']:11.1f}" for r in reps))
        print(f"  {'starts':<{width}s}  " + "  ".join(f"{r['n_starts']:11d}" for r in reps))
        for i in shown:
            print(f"  {labels[i]:<{width}s}  "
                  + "  ".join(f"{r['regional_means'][i]:11.4g}" for r in reps))
        if len(reps) > 1:
            print(f"{len(reps)} candidate regions: prepare_sampling starts one chain "
                  "from each; their warmup traces (compare_chains) show which "
                  "lead to the same posterior region.")
        else:
            print("All starts reached the same optimum: 1 candidate region.")
    elif lvl == 1:
        item_scales = [float(np.ravel(np.asarray(scales)[model.theta_index[name]])
                             .reshape(-1, n_comp)[:, c].mean())
                       for _, name, _m, c, n_comp in region_items]
        _print_optima_summary(reps, entries, region_items, item_scales)

    model.set_parameters(entries[0]["theta_map"] if set_best else theta_orig)
    return {"results": entries, "best": entries[0],
            "n_distinct": len(reps), "distinct": reps,
            "region_labels": [it[0] for it in region_items],
            "barriers": barriers}


def estimate_diag_inverse_mass_matrix(observations, model, sps,
                                      u_map=None,
                                      spatial_priors=None,
                                      whiten_gmrf=None,
                                      n_samples=64,
                                      floor_factor=1e-3,
                                      rng_seed=0,
                                      estimation_dtype="float32",
                                      verbose=None):
    """Estimate a diagonal inverse mass matrix from the Hessian at MAP.

    Uses the Hutchinson trace estimator: for Rademacher random vectors v,
    ``E[v ⊙ Hv] = diag(H)``. Each sample requires one Hessian-vector
    product (≈ 2× the cost of a gradient eval), so cost is
    ``O(n_samples × forward_grad_time)`` — typically a minute or two
    for n_samples=64 at this problem size.

    The optimal diagonal mass matrix for HMC is ``diag(H_neg_log_post)``,
    so the inverse mass matrix is ``1 / diag(H)``. Negative entries
    (sampling noise / non-PSD directions) and tiny entries (unconstrained
    parameters) are clipped to a floor before inversion.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        Same as ``run_jax_nuts``.

    u_map : ndarray, optional
        MAP estimate in unconstrained space (from ``run_jax_optimize``).
        If None, uses ``model.theta`` mapped to unconstrained space.

    n_samples : int, optional
        Number of Hutchinson samples. Default 64. Increase for less noise,
        decrease for speed.

    floor_factor : float, optional
        Hessian-diagonal entries below ``floor_factor * median(positives)``
        are clipped to that floor before inversion. Default 1e-3 caps the
        IMM dynamic range at 1e3.

    rng_seed : int, optional
        Random seed for Rademacher samples. Default 0.

    estimation_dtype : {"float32", "float64", None}, optional
        Precision for the Hessian-vector products. Default ``"float32"``
        keeps peak GPU memory low (avoids OOM under ``jax_enable_x64``) and
        is plenty for a preconditioner; the returned IMM is upcast for
        sampling. ``None`` uses the global precision.

    verbose : bool, optional
        Print diagnostics. Default True.

    Returns
    -------
    inverse_mass_matrix : ndarray of shape ``(ndim,)``
        Estimate suitable for passing to ``run_jax_nuts`` as
        ``initial_inverse_mass_matrix``.

    info : dict
        Diagnostics:
        - ``"hessian_diag"``: raw Hessian diagonal estimate (pre-clip)
        - ``"floor"``: floor value used
        - ``"n_negatives"``: count of negative entries (clipped)
    """
    verbose = verbosity(verbose, model)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    # Build + run the HVPs under the estimation dtype. float32 (default) halves
    # peak GPU memory vs float64 and is plenty for a preconditioner; the
    # resulting IMM is upcast for sampling if x64 is on.
    with use_float_dtype(est_dtype):
        log_posterior_fn, _, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors,
            whiten_gmrf=whiten_gmrf
        )

        if u_map is None:
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())
            # Forward-transform u-space MAP into sampler-space z when whitening
            # is active; otherwise the HVP probes a non-MAP point. See note in
            # assess_inverse_mass_matrix.
            if whiten_gmrf is not None:
                u_map = unconstrain_fn.u_to_z(u_map)

        neg_grad = jax.grad(lambda u: -log_posterior_fn(u))

        @jax.jit
        def hvp(v):
            return jax.jvp(neg_grad, (u_map,), (v,))[1]

        if verbose:
            print(f"Estimating diagonal Hessian via Hutchinson "
                  f"({n_samples} samples, ndim={u_map.shape[0]}, "
                  f"dtype={u_map.dtype})...")

        # JIT compile + first eval (separates compile from sampling time)
        t_compile = time.time()
        _ = hvp(jnp.ones_like(u_map)).block_until_ready()
        t_compile = time.time() - t_compile
        if verbose:
            print(f"  HVP compile + first eval: {t_compile:.1f}s")

        rng = jax.random.PRNGKey(rng_seed)
        keys = jax.random.split(rng, n_samples)

        t_start = time.time()
        diag_acc = jnp.zeros_like(u_map)
        for i in range(n_samples):
            # Rademacher: ±1 with equal probability
            v = 2.0 * jax.random.bernoulli(keys[i], 0.5,
                                           shape=u_map.shape).astype(u_map.dtype) - 1.0
            diag_acc = diag_acc + v * hvp(v)
        diag_acc.block_until_ready()
    diag_h = diag_acc / n_samples
    t_sample = time.time() - t_start

    # Clip: at the MAP, H should be PSD. Negatives and very small values are
    # unreliable — use the median of positive entries to set a floor.
    pos = diag_h[diag_h > 0]
    floor = float(jnp.median(pos)) * floor_factor
    n_neg = int(jnp.sum(diag_h <= 0))
    diag_h_safe = jnp.maximum(diag_h, floor)
    inverse_mass = 1.0 / diag_h_safe

    if verbose:
        print(f"  Sampling time: {t_sample:.1f}s")
        print(f"  Hessian diag: min={float(diag_h.min()):.3e}, "
              f"max={float(diag_h.max()):.3e}, "
              f"median={float(jnp.median(diag_h)):.3e}")
        print(f"  Negatives clipped: {n_neg}/{len(diag_h)}")
        print(f"  Floor: {floor:.3e}")
        print(f"  IMM: min={float(inverse_mass.min()):.3e}, "
              f"max={float(inverse_mass.max()):.3e}, "
              f"max/min ratio={float(inverse_mass.max()/inverse_mass.min()):.3e}")

    info = {
        "hessian_diag": np.asarray(diag_h),
        "floor": floor,
        "n_negatives": n_neg,
    }
    return np.asarray(inverse_mass), info


def _describe_direction(model, direction, n_top=8):
    """Where a bare-``u`` direction lives: share of ``|d|^2`` per parameter,
    and its largest entries with their pixel coordinates."""
    d2 = np.asarray(direction, dtype=np.float64) ** 2
    total = float(d2.sum())
    if not np.isfinite(total) or total <= 0:
        return {}, []
    d2 = d2 / total
    by_param = {name: float(d2[inds].sum())
                for name, inds in model.theta_index.items()}
    by_param = dict(sorted(by_param.items(), key=lambda kv: -kv[1]))
    entries = []
    for i in np.argsort(d2)[::-1][:n_top]:
        name, pixel, comp = model.layout.locate(int(i))
        entries.append((name, pixel, comp, float(d2[i]), int(i)))
    return by_param, entries


def _lanczos(matvec, n, k, rng_seed=0):
    """Lanczos with full reorthogonalization (host-side float64 basis).

    Returns the Ritz values (ascending), their residual norms
    ``|beta_m s_{m,i}|`` (``||A v_i - theta_i v_i||`` for unit Ritz vectors),
    the tridiagonal eigenvectors ``S`` and the Lanczos basis ``Q`` (``m x n``);
    Ritz vector ``i`` is ``S[:, i] @ Q``. Extreme Ritz values converge first:
    ``theta_max`` is a lower bound on ``lambda_max`` and ``theta_min`` an
    upper bound on ``lambda_min``, so the ratio is a lower bound on cond.
    """
    rng = np.random.default_rng(rng_seed)
    q = rng.standard_normal(n)
    q /= np.linalg.norm(q)
    k = int(min(k, n))
    Q = np.zeros((k, n))
    alpha = np.zeros(k)
    beta = np.zeros(k)
    m = 0
    for j in range(k):
        Q[j] = q
        w = np.asarray(matvec(q), dtype=np.float64)
        alpha[j] = q @ w
        for _ in range(2):
            w -= Q[:j + 1].T @ (Q[:j + 1] @ w)
        beta[j] = np.linalg.norm(w)
        m = j + 1
        if not np.isfinite(beta[j]):
            raise FloatingPointError("Lanczos: non-finite Hessian-vector product")
        if beta[j] <= 1e-10 * max(np.abs(alpha[:m]).max(), 1e-30):
            break                                   # invariant subspace found
        q = w / beta[j]
    tri = (np.diag(alpha[:m]) + np.diag(beta[:m - 1], 1)
           + np.diag(beta[:m - 1], -1))
    ritz, S = np.linalg.eigh(tri)
    resid = np.abs(beta[m - 1] * S[-1, :])
    return ritz, resid, S, Q[:m]


def _participation(direction):
    """Effective number of entries a direction occupies, 1 / sum(share^2)."""
    d2 = np.asarray(direction, dtype=np.float64) ** 2
    total = d2.sum()
    if not np.isfinite(total) or total <= 0:
        return 0.0
    share = d2 / total
    return float(1.0 / np.sum(share ** 2))


def assess_inverse_mass_matrix(observations, model, sps,
                               inverse_mass_matrix=None,
                               u_map=None,
                               spatial_priors=None,
                               whiten_gmrf=None,
                               mass_chol=None,
                               shared_coupling=None,
                               coarse_correction=None,
                               step_size=None,
                               n_lanczos=120,
                               n_diag_samples=64,
                               n_power_iter=None,
                               rng_seed=0,
                               estimation_dtype="float32",
                               amplitude_map=None,
                               verbose=None):
    """Curvature-based check of the geometry NUTS will see.

    Measures the Hessian of the negative log posterior at a reference point
    **after** all preconditioning: the sampling transforms (``mass_chol``,
    ``coarse_correction``, ``whiten_gmrf``, ``shared_coupling``) and the
    sampler's diagonal ``inverse_mass_matrix`` (identity if None, the
    default with ``mass_chol``). With ``M = diag(1/imm)`` the sampler works
    in the metric

        ``A = M^{-1/2} H M^{-1/2} = sqrt(imm) ⊙ H ⊙ sqrt(imm)``.

    Both ends of the spectrum of ``A`` come from **Lanczos with full
    reorthogonalization** (exact HVPs, ``n_lanczos`` of them), reported with
    their residuals. Power iteration (used previously) badly underestimated
    the soft end: isolated wide directions in a high-dimensional space are
    nearly invisible to it (it reported cond ~58 for a geometry Lanczos put
    at >= 3.8e3). Ritz values bound the true extremes from inside, so
    ``cond`` is a **lower bound**.

    Trajectory estimates are **heuristics**. The NUTS step size is set by the
    stiff end and the dimension, ``eps ~ (1.4-3.4) d^{-1/4} / sqrt(lambda_max)``
    (the range seen in one fit at different references; pass the actual
    adapted ``step_size`` for a better estimate); the softest direction then needs between a quarter and
    a half period, ``pi / (2 eps sqrt(lambda_min))`` to
    ``pi / (eps sqrt(lambda_min))`` leapfrog steps.

    Parameters
    ----------
    observations, model, sps, spatial_priors, whiten_gmrf, mass_chol,
    shared_coupling, coarse_correction :
        Must match what you pass to :func:`run_jax_nuts`.
    inverse_mass_matrix : ndarray of shape ``(ndim,)``, optional
        Diagonal sampler IMM in the sampling coordinates. Default identity.
    u_map : ndarray, optional
        Reference point in **bare-bijection** coordinates (e.g. the
        ``u_map`` the transforms were estimated at). Defaults to
        ``model.theta``. The posterior is centered there (float32 accuracy).
    step_size : float, optional
        The adapted NUTS step size, if known; replaces the heuristic one.
    n_lanczos : int, optional
        Lanczos steps (= HVPs). Default 120. Check the residuals: an end with
        a large residual is not converged; increase it.
    n_diag_samples : int, optional
        Hutchinson samples for ``diag(A)``. Default 64; 0 skips it.
    n_power_iter : ignored
        Deprecated (power iteration was replaced by Lanczos).
    estimation_dtype : {"float32", "float64", None}, optional
        Precision of the HVPs. Default ``"float32"``.
    amplitude_map : dict, optional
        From :func:`~spased.models.amplitude_map.build_amplitude_map`: work in
        its flux-level coordinates for amplitude parameters (the sampler must
        use the same map). Default None.

    Returns
    -------
    info : dict
        ``lambda_min``, ``lambda_max``, ``cond`` (lower bound),
        ``ritz_values`` / ``ritz_residuals`` (all, ascending),
        ``n_below`` (counts of Ritz values below 0.01, 0.03, 0.1, 0.3; lower
        bounds on the true counts), ``n_above_10``, ``indefinite``,
        ``step_size`` (given or heuristic range), ``trajectory_steps``
        (heuristic range), ``implied_max_tree_depth``, ``diag_A``,
        ``diag_A_mean``, ``diag_A_std``, and for the stiffest and softest
        directions mapped to bare ``u``: ``top_direction_u``,
        ``top_direction_by_param``, ``top_direction_entries``,
        ``soft_direction_u``, ``soft_direction_by_param``,
        ``soft_direction_entries`` (entries as ``(name, (y, x) or None,
        component or None, share, theta_index)``).
    """
    verbose = verbosity(verbose, model)
    if n_power_iter is not None:
        warnings.warn("assess_inverse_mass_matrix: n_power_iter is ignored "
                      "(Lanczos replaced power iteration; see n_lanczos)",
                      DeprecationWarning, stacklevel=2)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    with use_float_dtype(est_dtype):
        log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, amplitude_map=amplitude_map, spatial_priors=spatial_priors,
            whiten_gmrf=whiten_gmrf, mass_chol=mass_chol,
            shared_coupling=shared_coupling,
            coarse_correction=coarse_correction,
            u_ref="init" if u_map is None else u_map)
        dtype = _float_dtype()
        # Centered on the reference, which is therefore the sampling origin.
        z_ref = jnp.zeros(model.ndim, dtype=dtype)
        ndim = model.ndim

        if inverse_mass_matrix is None:
            s = jnp.ones(ndim, dtype=dtype)
        else:
            s = jnp.sqrt(jnp.asarray(inverse_mass_matrix, dtype=dtype))
        neg_grad = jax.grad(lambda z: -log_posterior_fn(z))

        @jax.jit
        def amul(v):
            # A v = sqrt(imm) ⊙ H (sqrt(imm) ⊙ v), H = Hessian of -log post.
            return s * jax.jvp(neg_grad, (z_ref,), (s * v,))[1]

        if verbose:
            print(f"Assessing sampler geometry via Lanczos "
                  f"(ndim={ndim}, {n_lanczos} HVPs, dtype={dtype})...")
        _ = amul(jnp.ones(ndim, dtype=dtype)).block_until_ready()

        diag_A_np = None
        if n_diag_samples:
            # diag(A) via Hutchinson: E[v ⊙ Av] = diag(A).
            keys = jax.random.split(jax.random.PRNGKey(rng_seed), n_diag_samples)
            diag_acc = jnp.zeros(ndim, dtype=dtype)
            for i in range(n_diag_samples):
                v = 2.0 * jax.random.bernoulli(
                    keys[i], 0.5, shape=(ndim,)).astype(dtype) - 1.0
                diag_acc = diag_acc + v * amul(v)
            diag_A_np = np.asarray(diag_acc / n_diag_samples)

        t0 = time.time()
        ritz, resid, S_tri, Q = _lanczos(
            lambda q: amul(jnp.asarray(q, dtype=dtype)), ndim, n_lanczos,
            rng_seed=rng_seed)
        t_lanczos = time.time() - t0

        def bare_direction(i):
            v = S_tri[:, i] @ Q
            _, d = jax.jvp(unconstrain_fn.z_to_u, (z_ref,),
                           (s * jnp.asarray(v, dtype=dtype),))
            return np.asarray(d, dtype=np.float64)

        top_dir_u = bare_direction(len(ritz) - 1)
        soft_dir_u = bare_direction(0)
        # physical values at the assessed point (u_map, else the reference)
        theta_np = np.asarray(constrain_fn(z_ref), dtype=np.float64)

    lam_min, lam_max = float(ritz[0]), float(ritz[-1])
    res_min, res_max = float(resid[0]), float(resid[-1])
    indefinite = lam_min < 0
    cond = lam_max / lam_min if lam_min > 0 else np.inf
    n_below = {t: int(np.sum(ritz < t)) for t in (0.01, 0.03, 0.1, 0.3)}
    n_above_10 = int(np.sum(ritz > 10))

    if step_size is not None:
        eps = (float(step_size), float(step_size))
        eps_kind = "given"
    elif lam_max > 0:
        c = ndim ** -0.25 / np.sqrt(lam_max)
        eps = (1.4 * c, 3.4 * c)
        eps_kind = "heuristic"
    else:
        eps, eps_kind = (np.nan, np.nan), "unavailable"
    if lam_min > 0 and np.all(np.isfinite(eps)):
        traj = (np.pi / (2 * eps[1] * np.sqrt(lam_min)),
                np.pi / (eps[0] * np.sqrt(lam_min)))
        implied_depth = int(np.ceil(np.log2(traj[1] + 1)))
    else:
        traj, implied_depth = (np.nan, np.nan), None

    by_param, top_entries = _describe_direction(model, top_dir_u)
    soft_by_param, soft_entries = _describe_direction(model, soft_dir_u)
    shared_share = sum(by_param.get(n, 0.0) for n in model.layout.shared_names)
    extended = max(_participation(top_dir_u), _participation(soft_dir_u)) > 50

    if verbose:
        if diag_A_np is not None:
            print(f"  diag(A): mean={float(diag_A_np.mean()):.3f} (target 1.0), "
                  f"std={float(diag_A_np.std()):.3f}, "
                  f"range=[{float(diag_A_np.min()):.3f}, {float(diag_A_np.max()):.3f}]")
        print(f"  Lanczos ({len(ritz)} steps, {t_lanczos:.0f} s):")
        print(f"    smallest {np.round(ritz[:3], 4)} (residual {res_min:.2g}), "
              f"largest {np.round(ritz[-3:], 3)} (residual {res_max:.2g})")
        print(f"    cond(A) >= {cond:.3g}; Ritz values below 0.01/0.03/0.1/0.3: "
              f"{n_below[0.01]}/{n_below[0.03]}/{n_below[0.1]}/{n_below[0.3]}, "
              f"above 10: {n_above_10} (lower bounds)")
        for res, lam, end in ((res_min, lam_min, "soft"), (res_max, lam_max, "stiff")):
            if res > 0.1 * max(abs(lam), 1e-12):
                print(f"    the {end} end is not converged (residual {res:.2g} vs "
                      f"{lam:.3g}): increase n_lanczos")
        if np.all(np.isfinite(traj)):
            print(f"  step size ({eps_kind}): {eps[0]:.3g}"
                  + (f"-{eps[1]:.3g}" if eps[1] != eps[0] else "")
                  + f"; softest direction needs ~{traj[0]:.0f}-{traj[1]:.0f} "
                  f"leapfrog steps (heuristic), tree depth ~{implied_depth}")

        using_block = mass_chol is not None
        if indefinite:
            print(f"  *** Negative curvature ({lam_min:.3g}, residual "
                  f"{res_min:.2g}): the reference is not a mode of the sampler "
                  "density in these coordinates. With parameters on prior "
                  "bounds, use run_jax_optimize(..., jacobian=True) as the "
                  "reference and rebuild the transforms there. ***")
        elif np.isfinite(cond) and cond < 200:
            print(f"  -> GOOD: cond >= {cond:.0f}. Geometry at the reference "
                  "is well conditioned (away from it, check the warmup's "
                  "tree-depth saturation).")
        elif shared_share > 0.5:
            print("  -> the stiffest direction lies on the SHARED parameters, "
                  "which mass_chol does not cover: add a dense shared block "
                  "(estimate_shared_block -> run_jax_nuts(..., "
                  "shared_coupling=block)).")
        elif not using_block:
            print("  -> ill-conditioned without a per-pixel block: add "
                  "mass_chol (estimate_gn_block_diag_imm_fast).")
        elif coarse_correction is None and extended:
            print("  -> an extreme direction is spatially extended: the "
                  "per-pixel blocks miss curvature that adds up over many "
                  "pixels (PSF, GMRF). Add coarse_correction="
                  "estimate_coarse_correction(..., mass_chol=mass_chol).")
        elif coarse_correction is None:
            print("  -> ill-conditioned with localized extremes: check the "
                  "listed pixels (masks, edges, parameters at bounds) before "
                  "adding a coarse correction.")
        else:
            print("  -> still ill-conditioned with the coarse correction: the "
                  "extremes are below the patch scale or the reference is "
                  "poor; try a smaller patch or a Jacobian-adjusted "
                  "reference.")

    if verbose:
        for title, bp, entries, d in (
                ("stiffest direction (lambda_max)", by_param, top_entries, top_dir_u),
                ("softest direction (lambda_min)", soft_by_param, soft_entries, soft_dir_u)):
            if not bp:
                continue
            print(f"  {title}, share of |d|^2 in bare u "
                  f"(~{_participation(d):.0f} entries):")
            print("    " + ", ".join(f"{k}: {v:.2f}" for k, v in bp.items()
                                     if v >= 0.01))
            for name, pixel, comp, share, idx in entries[:5]:
                where = f" pixel (y={pixel[0]}, x={pixel[1]})" if pixel else ""
                part = f"[{comp}]" if comp is not None else ""
                print(f"      {name}{part}{where}: share {share:.3f}, "
                      f"value {theta_np[idx]:.4g}")

    return {
        "lambda_max": lam_max,
        "lambda_min": lam_min,
        "cond": cond,
        "ritz_values": ritz,
        "ritz_residuals": resid,
        "n_below": n_below,
        "n_above_10": n_above_10,
        "indefinite": indefinite,
        "step_size": eps,
        "step_size_kind": eps_kind,
        "trajectory_steps": traj,
        "implied_max_tree_depth": implied_depth,
        "diag_A": diag_A_np,
        "diag_A_mean": None if diag_A_np is None else float(diag_A_np.mean()),
        "diag_A_std": None if diag_A_np is None else float(diag_A_np.std()),
        "top_direction_u": top_dir_u,
        "top_direction_by_param": by_param,
        "top_direction_entries": top_entries,
        "soft_direction_u": soft_dir_u,
        "soft_direction_by_param": soft_by_param,
        "soft_direction_entries": soft_entries,
    }


def estimate_block_diag_inverse_mass_matrix(observations, model, sps,
                                            u_map=None,
                                            spatial_priors=None,
                                            n_samples=64,
                                            jitter=1e-3,
                                            rng_seed=0,
                                            estimation_dtype="float32",
                                            verbose=None):
    """Estimate per-pixel block-diagonal inverse mass matrix from the Hessian.

    Captures intra-pixel parameter correlations (e.g. mass↔dust↔age at the
    same pixel) that a diagonal IMM cannot. For each pixel ``i``, the
    ``(n_block, n_block)`` block ``H_ii`` of the negative-log-posterior
    Hessian is estimated via Hutchinson with structured Rademacher samples:

    .. math::

        \\mathbb{E}\\big[(Hv)_i\\, v_i^\\top\\big] = H_{ii}.

    The estimator returns the block IMM ``(H_ii)^{-1}`` and the lower-
    triangular Cholesky of ``H_ii`` (i.e. of the *mass* matrix). The
    Cholesky can be passed directly to
    :func:`JaxSceneModel.build_log_posterior_fn` as ``mass_chol`` to apply
    the corresponding linear-transform reparameterization.

    Only spatial parameters with ``n_per_pixel == 1`` participate; the block
    ordering matches the order they appear in the model's
    ``_spatial_param_names``.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        Same as :func:`run_jax_nuts`.
    u_map : ndarray, optional
        MAP estimate in the model's existing unconstrained space. If None,
        uses ``model.theta`` mapped through the bare bijection.
    n_samples : int, optional
        Number of Hutchinson HVP samples. Default 64.
    jitter : float, optional
        Added to each block's diagonal before Cholesky to ensure
        positive-definiteness. Default 1e-3 (relative scale).
    rng_seed : int, optional
        Random seed for Rademacher draws. Default 0.

    Returns
    -------
    mass_chol : ndarray of shape ``(n_pix, n_block, n_block)``
        Lower-triangular Cholesky factors ``L_i`` with ``L_i L_i^T = H_ii``.
    inverse_mass_blocks : ndarray of shape ``(n_pix, n_block, n_block)``
        The estimated block-diagonal IMM ``H_ii^{-1}``.
    info : dict
        Diagnostics. Keys: ``"hessian_blocks"``, ``"block_param_names"``,
        ``"n_jittered"``.
    """
    verbose = verbosity(verbose, model)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    # float32 estimation (default) halves peak GPU memory vs float64 and is
    # plenty for a preconditioner; the returned mass_chol/IMM are upcast for
    # sampling if x64 is on.
    with use_float_dtype(est_dtype):
        # Build a *bare* log_posterior (no reparam) so we estimate the Hessian
        # in the existing unconstrained space.
        log_posterior_fn, _, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors)

        # Identify single-component spatial parameters and their slices in u.
        spatial_names = model._spatial_param_names
        npp = model._spatial_n_per_pixel
        block_param_names = [n for n in spatial_names if npp[n] == 1]
        if len(block_param_names) == 0:
            raise ValueError("No n_per_pixel==1 spatial parameters; nothing to "
                             "build a block IMM for.")
        n_block = len(block_param_names)
        n_pix = model._n_pix

        # Each block_slices[k] is the start index of param k's pixel array in u.
        block_starts = np.array(
            [model.theta_index[n].start for n in block_param_names], dtype=np.int32)

        if u_map is None:
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())

        neg_grad = jax.grad(lambda u: -log_posterior_fn(u))

        @jax.jit
        def hvp(v):
            return jax.jvp(neg_grad, (u_map,), (v,))[1]

        if verbose:
            print(f"Estimating per-pixel block-diagonal Hessian "
                  f"({n_block}x{n_block} blocks, {n_pix} pixels, "
                  f"{n_samples} HVPs, dtype={u_map.dtype})...")

        t_compile = time.time()
        _ = hvp(jnp.ones_like(u_map)).block_until_ready()
        t_compile = time.time() - t_compile
        if verbose:
            print(f"  HVP compile + first eval: {t_compile:.1f}s")

        rng = jax.random.PRNGKey(rng_seed)
        keys = jax.random.split(rng, n_samples)

        starts_j = jnp.asarray(block_starts)

        @jax.jit
        def to_pixel_blocks(u):
            cols = jax.vmap(lambda s: jax.lax.dynamic_slice(u, (s,), (n_pix,)))(
                starts_j)
            return cols.T  # (n_pix, n_block)

        t_start = time.time()
        block_acc = jnp.zeros((n_pix, n_block, n_block), dtype=_float_dtype())
        for i in range(n_samples):
            v = 2.0 * jax.random.bernoulli(keys[i], 0.5,
                                           shape=u_map.shape).astype(u_map.dtype) - 1.0
            Hv = hvp(v)
            v_pix = to_pixel_blocks(v)        # (n_pix, n_block)
            Hv_pix = to_pixel_blocks(Hv)      # (n_pix, n_block)
            outer = jnp.einsum("ip,iq->ipq", Hv_pix, v_pix)
            block_acc = block_acc + 0.5 * (outer + jnp.swapaxes(outer, -1, -2))
        block_acc.block_until_ready()
    H_blocks = block_acc / n_samples
    t_sample = time.time() - t_start

    H_blocks_np = np.asarray(H_blocks, dtype=np.float64)

    # Symmetrize, jitter, factor.
    chol, inv_blocks, n_jittered = _cholesky_blocks(H_blocks_np, jitter,
                                                    verbose)

    if verbose:
        print(f"  Sampling time: {t_sample:.1f}s")
        print(f"  Jittered/fallback blocks: {n_jittered}/{n_pix}")
        diag_imm = np.einsum("ipp->ip", inv_blocks).reshape(-1)
        print(f"  Block-diag IMM (per-pixel diagonals): "
              f"min={diag_imm.min():.3e}, max={diag_imm.max():.3e}, "
              f"median={np.median(diag_imm):.3e}")

    info = {
        "hessian_blocks": H_blocks_np.astype(np.float32),
        "block_param_names": block_param_names,
        "n_jittered": n_jittered,
    }
    return chol.astype(np.float32), inv_blocks.astype(np.float32), info




def _gn_prior_diag_contributions(model, u_map, spatial_priors,
                                  theta_index, n_y, n_x,
                                  pixel_block_indices, layout,
                                  bijection_override=None):
    """Analytical spatial-prior + bijection log-Jacobian additions to block diagonals.

    Spatial priors covered: ``GMRFPrior`` (per-pixel diagonal of the
    neighbour Laplacian) and ``RadialAGNPrior`` (its diagonal
    ``(r / r_scale)^2``, with the centre evaluated at ``u_map`` when free),
    both chain-ruled Gauss-Newton style (``f'(u)^2``).

    The two contributions are returned **separately** so callers can add them
    independently. This matters when a parameter is GMRF-whitened: whitening
    absorbs the GMRF prior into the sampling coordinate, so its ``gmrf_add``
    must be dropped to avoid double-counting — but the bijection log-Jacobian
    Hessian (``bij_add``) lives *outside* the whitening (the DCT acts under the
    bijection) and must still be added, or a bounded, data-uninformative
    parameter's block is left near-singular.

    Returns
    -------
    gmrf_add : ndarray of shape ``(n_pix, n_block)``
        Per-(pixel, block-column) spatial-prior (GMRF + radial AGN) diagonal
        contribution.
    bij_add : ndarray of shape ``(n_pix, n_block)``
        Per-(pixel, block-column) bijection log-Jacobian Hessian contribution.

    ``bijection_override = (idx, fprime, neg_logjac_diag)`` replaces the
    analytic values at entries whose bare coordinate is not the elementwise
    bijection (an amplitude map).
    """
    from ..priors import GMRFPrior, RadialAGNPrior

    n_pix = pixel_block_indices.shape[0]
    n_block = pixel_block_indices.shape[1]
    u_np = np.asarray(u_map, dtype=np.float64)
    ndim = u_np.shape[0]
    param_layout = model.layout

    # ---- Bijection types per dim (must mirror build_log_posterior_fn) ----
    all_lo, all_hi = param_layout.bounds()
    fin_lo = np.isfinite(all_lo)
    fin_hi = np.isfinite(all_hi)
    ttype = np.zeros(ndim, dtype=np.int32)
    ttype[fin_lo & fin_hi] = 1   # sigmoid
    ttype[fin_lo & ~fin_hi] = 2  # exp shift (lower bound only)
    ttype[~fin_lo & fin_hi] = 3  # neg-exp shift (upper bound only)

    # f'(u) = dtheta/du, and Hessian of -log|J| (negative log Jacobian).
    fprime = np.ones(ndim, dtype=np.float64)
    neg_logjac_diag = np.zeros(ndim, dtype=np.float64)
    theta_np = u_np.copy()  # physical point (for a free radial-prior centre)

    # Sigmoid
    mask1 = ttype == 1
    if mask1.any():
        u_clip = np.clip(u_np[mask1], -50.0, 50.0)
        sig_u = 1.0 / (1.0 + np.exp(-u_clip))
        width = (all_hi - all_lo)[mask1]
        fprime[mask1] = width * sig_u * (1.0 - sig_u)
        neg_logjac_diag[mask1] = 2.0 * sig_u * (1.0 - sig_u)
        theta_np[mask1] = all_lo[mask1] + width * sig_u
    # exp shift: theta = lo + exp(u); f' = exp(u); -log|J| = -u, Hessian = 0
    mask2 = ttype == 2
    if mask2.any():
        fprime[mask2] = np.exp(np.minimum(u_np[mask2], 50.0))
        theta_np[mask2] = all_lo[mask2] + fprime[mask2]
    # neg-exp shift: theta = hi - exp(-u); f' = exp(-u); -log|J| = u, Hessian = 0
    mask3 = ttype == 3
    if mask3.any():
        fprime[mask3] = np.exp(np.minimum(-u_np[mask3], 50.0))
        theta_np[mask3] = all_hi[mask3] - fprime[mask3]
    # Identity (ttype == 0): fprime = 1, neg_logjac_diag = 0 — already set.
    if bijection_override is not None:
        o_idx, o_fp, o_nlj = bijection_override
        fprime[o_idx] = o_fp
        neg_logjac_diag[o_idx] = o_nlj

    # 4-connected neighbor counts on the pixel grid.
    nbr = np.zeros((n_y, n_x), dtype=np.float64)
    nbr[1:, :] += 1
    nbr[:-1, :] += 1
    nbr[:, 1:] += 1
    nbr[:, :-1] += 1
    nbr_flat = nbr.reshape(-1)

    # GMRF precisions in each parameter's own units, per component (combine
    # across multiple GMRFPriors if any).
    gmrf_q = {}
    if spatial_priors is not None:
        for prior in spatial_priors.priors:
            if isinstance(prior, GMRFPrior):
                for name in prior.smoothing:
                    if (name not in theta_index
                            or name not in param_layout.spatial_names):
                        continue
                    gmrf_q[name] = gmrf_q.get(name, 0.0) + prior.precision(
                        name, param_layout)

    # RadialAGNPrior: -0.5 * (r / r_scale)^2 * (x - off)^2 per pixel, so its
    # theta-space Hessian is diagonal with weight (r / r_scale)^2.
    radial_w = {}
    if spatial_priors is not None:
        yy, xx = np.meshgrid(np.arange(n_y, dtype=np.float64),
                             np.arange(n_x, dtype=np.float64), indexing="ij")
        fields = param_layout.unpack(theta_np, xp=np)
        for prior in spatial_priors.priors:
            if not isinstance(prior, RadialAGNPrior):
                continue
            (cy, cx), _ = prior._resolve_center(fields, param_layout)
            w_r = (((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)
                   / prior.r_scale ** 2).reshape(-1)
            for name in prior.param_names:
                if name in theta_index and name in param_layout.spatial_names:
                    radial_w[name] = radial_w.get(name, 0.0) + w_r

    gmrf_add = np.zeros((n_pix, n_block), dtype=np.float64)
    bij_add = np.zeros((n_pix, n_block), dtype=np.float64)
    for k, (name, c) in enumerate(layout):
        idx = pixel_block_indices[:, k]              # (n_pix,)
        fp2 = fprime[idx] ** 2
        # GMRF: chain-ruled per-pixel diagonal contribution.
        q = float(gmrf_q[name][c]) if name in gmrf_q else 0.0
        if q > 0.0:
            gmrf_add[:, k] += q * nbr_flat * fp2
        if name in radial_w:
            gmrf_add[:, k] += radial_w[name] * fp2
        # Bijection log-Jacobian: per-dim diagonal Hessian (no chain rule needed
        # since it's already in u-space).
        bij_add[:, k] += neg_logjac_diag[idx]
    return gmrf_add.astype(np.float32), bij_add.astype(np.float32)


def _amplitude_bijection_override(model, amplitude_map, constrain_fn, ldj_fn, u_map):
    """``(idx, d theta / d u, -d^2 ln|J| / du^2)`` at the amplitude-mapped
    entries (``None`` without a map), for :func:`_gn_prior_diag_contributions`.

    A mapped entry depends on its own coordinate and its pixel's other
    parameters only, so a tangent along one amplitude parameter (all pixels
    at once) returns every pixel's diagonal value.
    """
    if amplitude_map is None:
        return None
    u = jnp.asarray(u_map, dtype=_float_dtype())
    neg_ldj_grad = jax.grad(lambda x: -ldj_fn(x))
    idx_all, fp_all, nlj_all = [], [], []
    for name in amplitude_map["names"]:
        idx = np.arange(model.ndim)[model.layout.theta_index[name]]
        t = jnp.zeros_like(u).at[jnp.asarray(idx)].set(1.0)
        _, dth = jax.jvp(constrain_fn, (u,), (t,))
        _, h = jax.jvp(neg_ldj_grad, (u,), (t,))
        idx_all.append(idx)
        fp_all.append(np.asarray(dth, dtype=np.float64)[idx])
        nlj_all.append(np.asarray(h, dtype=np.float64)[idx])
    return np.concatenate(idx_all), np.concatenate(fp_all), np.concatenate(nlj_all)


def _gn_parameter_prior_blocks(model, constrain_fn, u_map,
                               pixel_block_indices):
    """Return negative-log parameter-prior Hessian blocks in ``u`` space.

    This is kept separate from the Gauss--Newton data term because configured
    Prospector priors need not be Gaussian.  Differentiating the actual JAX
    prior also captures the chain rule through each parameter bijection.
    """
    log_prior_theta = model.layout.build_log_prior()

    def neg_log_prior_u(u):
        return -log_prior_theta(constrain_fn(u))

    u = jnp.asarray(u_map, dtype=_float_dtype())
    grad_fn = jax.grad(neg_log_prior_u)
    hvp = jax.jit(lambda t: jax.jvp(grad_fn, (u,), (t,))[1])

    # Every supported parameter prior is scalar and separable in theta, and
    # the bare bijection is elementwise except for an amplitude map, which
    # couples an amplitude entry to its own pixel's other parameters only.
    # Pixels therefore never couple: one Hessian-vector product along a block
    # slot (in every pixel at once) returns that column of every pixel's block.
    n_pix, n_block = pixel_block_indices.shape
    blocks = np.zeros((n_pix, n_block, n_block), dtype=np.float64)
    for k in range(n_block):
        t = jnp.zeros_like(u).at[jnp.asarray(pixel_block_indices[:, k])].set(1.0)
        blocks[:, :, k] = np.asarray(hvp(t), dtype=np.float64)[pixel_block_indices]
    return 0.5 * (blocks + np.transpose(blocks, (0, 2, 1)))


def estimate_gn_block_diag_imm(observations, model, sps,
                                u_map=None,
                                spatial_priors=None,
                                batch_size=8,
                                jitter_factor=1e-6,
                                add_prior_diag=True,
                                add_gmrf_diag=None,
                                add_bijection_diag=None,
                                estimation_dtype="float32",
                                low_memory=False,
                                verbose=None):
    """Deterministic Gauss-Newton per-pixel block IMM via batched JVPs.

    For Gaussian likelihood, the data Hessian is exactly
    :math:`J^\\top \\mathrm{diag}(1/\\sigma^2) J`, where ``J`` is the Jacobian
    of the predictions wrt parameters. Per-pixel blocks are extracted by
    computing JVPs only along the parameter directions belonging to a given
    pixel and forming :math:`J_i J_i^\\top` at each pixel.

    Includes both single-component and multi-component spatial parameters in
    the per-pixel block (block size = ``sum(n_per_pixel)`` over all spatial
    params). Operates in unconstrained space ``u`` (the bijection is composed
    automatically via ``constrain_fn``), so the returned ``mass_chol`` is in
    the same coordinate system as :func:`run_jax_nuts` expects.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        Same as :func:`run_jax_nuts`.
    u_map : ndarray, optional
        MAP estimate in unconstrained space. If None, uses ``model.theta``
        mapped through the bare bijection.
    batch_size : int, optional
        Number of pixels evaluated **in parallel** per JIT-compiled call
        (vmap over pixels). Default 8. This is the main VRAM-vs-speed dial:
        peak memory ~ ``batch_size`` JVPs when ``low_memory=True``, or
        ``batch_size * n_block`` JVPs when ``low_memory=False``. Raise it to
        use spare VRAM (faster); lower it if you OOM.
    low_memory : bool, optional
        Controls the **inner** map over a pixel's ``n_block`` parameters.
        If True, those JVPs run sequentially (``jax.lax.map``), so each of the
        ``batch_size`` parallel pixel-lanes costs only one forward-model JVP
        of memory — making ``batch_size`` a fine-grained dial (each unit ≈ one
        JVP). If False, the block JVPs run in parallel (``jax.vmap``), which
        is faster but multiplies memory by ``n_block``. Use ``low_memory=True``
        with a moderate ``batch_size`` to fill VRAM without OOM. Default False.
    jitter_factor : float, optional
        Relative jitter added to each block before Cholesky. Default 1e-6
        (much smaller than the Hutchinson estimator since GN blocks are PSD by
        construction; jitter only handles numerical edge cases).
    add_prior_diag : bool, optional
        Master default for the two finer flags below. If True (default), add
        configured parameter-prior blocks plus analytical GMRF and bijection
        log-Jacobian contributions. Helps faint-data pixels by giving them a
        real prior-derived curvature floor.
    add_gmrf_diag : bool or None, optional
        Whether to add the GMRF prior diagonal. If None (default), follows
        ``add_prior_diag``. Set False for parameters whose GMRF prior is
        handled by ``whiten_gmrf`` (else the prior is double-counted).
    add_bijection_diag : bool or None, optional
        Whether to add the bijection log-Jacobian Hessian diagonal. If None
        (default), follows ``add_prior_diag``. Keep True even when whitening:
        the bijection acts under the whitening, so a bounded,
        data-uninformative block is left near-singular without it.

    Returns
    -------
    mass_chol : ndarray of shape ``(n_pix, n_block, n_block)``
        Lower-triangular Cholesky factors with ``L_i L_i^T = H_block_i``.
    inverse_mass_blocks : ndarray of shape ``(n_pix, n_block, n_block)``
        ``H_block_i^{-1}``.
    info : dict
        Diagnostics: ``hessian_blocks``, ``pixel_block_indices``,
        ``block_param_layout``, ``n_jittered``.
    """
    verbose = verbosity(verbose, model)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    # float32 estimation (default) bounds peak GPU memory; the GN blocks are a
    # preconditioner, so single precision is plenty. The returned mass_chol/IMM
    # are upcast for sampling if x64 is on.
    with use_float_dtype(est_dtype):
        _, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors)

        param_layout = model.layout
        theta_index = param_layout.theta_index
        n_pix = param_layout.n_pix
        n_y, n_x = param_layout.grid_shape

        pixel_block_indices, layout = param_layout.pixel_blocks()
        n_block = pixel_block_indices.shape[1]

        if u_map is None:
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())
        ndim = int(u_map.shape[0])

        # Pre-compute observation cache and noise weights.
        model.prepare_obs(observations, sps)
        obs_data_list = model._obs_data_cache
        combined_filter_matrix = model._combined_filter_matrix

        # sqrt(w) = mask / sigma: the J of the whitened residuals.
        sqrt_w = jnp.concatenate([
            jnp.sqrt(image_noise(obs, param_layout).weight_image(obs)).reshape(-1)
            for obs in observations])

        # Build a flat sigma-weighted predict in u-space.
        from ..models.jax_scene_model import jax_predict

        def predict_flat_u(u):
            theta = constrain_fn(u)
            preds = jax_predict(theta, sps, obs_data_list, param_layout,
                                combined_filter_matrix)
            flat = jnp.concatenate([p.reshape(-1) for p in preds])
            return jnp.where(sqrt_w > 0, flat * sqrt_w, 0.0)

        # Pad pixels to a multiple of batch_size so JIT compiles once.
        n_padded = ((n_pix + batch_size - 1) // batch_size) * batch_size
        if n_padded != n_pix:
            pad_rows = np.repeat(pixel_block_indices[-1:, :], n_padded - n_pix, axis=0)
            indices_padded = np.concatenate([pixel_block_indices, pad_rows], axis=0)
        else:
            indices_padded = pixel_block_indices
        indices_padded_j = jnp.asarray(indices_padded)

        if verbose:
            print(f"GN block-diagonal IMM: {n_pix} pixels, {n_block}x{n_block} "
                  f"blocks, ndim={ndim}, dtype={u_map.dtype}, "
                  f"~{n_pix * n_block} JVPs total"
                  f"{', low_memory (sequential JVPs)' if low_memory else ''}")

        # Two levels of mapping over the per-basis-vector JVPs:
        #   inner  -> the n_block parameters of one pixel
        #   outer  -> the batch_size pixels of one jitted call
        # Peak memory ~ (parallel JVPs) * (one forward-model JVP). With
        # low_memory the inner level is sequential (jax.lax.map), so each
        # parallel pixel-lane costs only ONE JVP and `batch_size` is a direct
        # VRAM dial (each unit ~= one JVP). Without low_memory both levels are
        # parallel, so memory ~ batch_size * n_block JVPs.
        @jax.jit
        def block_for_batch(u, idx_batch):
            # idx_batch: (batch_size, n_block)
            def one_pixel(idx_i):  # (n_block,)
                def jvp_for_one(idx_scalar):
                    e = jnp.zeros(ndim, dtype=_float_dtype()).at[idx_scalar].set(1.0)
                    _, J = jax.jvp(predict_flat_u, (u,), (e,))
                    return J  # (n_obs_flat,)
                if low_memory:
                    J_i = jax.lax.map(jvp_for_one, idx_i)   # sequential blocks
                else:
                    J_i = jax.vmap(jvp_for_one)(idx_i)      # parallel blocks
                return J_i @ J_i.T                  # (n_block, n_block)
            # Outer pixel batch is always parallel -> tune `batch_size` to fill VRAM.
            return jax.vmap(one_pixel)(idx_batch)   # (batch_size, n_block, n_block)

        # Compile + first eval (separate from sampling time).
        t_compile = time.time()
        _ = block_for_batch(u_map,
                            indices_padded_j[:batch_size]).block_until_ready()
        t_compile = time.time() - t_compile
        if verbose:
            print(f"  Compile + first eval: {t_compile:.1f}s")

        H_blocks = np.zeros((n_padded, n_block, n_block), dtype=np.float32)
        t_start = time.time()
        n_batches = n_padded // batch_size
        report_every = max(1, n_batches // 20)
        for b in range(n_batches):
            s = b * batch_size
            chunk = block_for_batch(u_map, indices_padded_j[s:s + batch_size])
            chunk.block_until_ready()
            H_blocks[s:s + batch_size] = np.asarray(chunk)
            if verbose and (b + 1) % report_every == 0:
                print(f"    batch {b+1}/{n_batches} "
                      f"({(b+1) * batch_size}/{n_padded} pixels)")
    t_data = time.time() - t_start
    H_blocks = H_blocks[:n_pix]  # discard padding
    if verbose:
        print(f"  Data Hessian time: {t_data:.1f}s")

    # Add analytical prior + log-Jacobian diagonal contributions. The GMRF and
    # bijection parts are gated independently so whitened params can keep the
    # bijection curvature while dropping the (whitening-absorbed) GMRF prior.
    _add_gmrf = add_prior_diag if add_gmrf_diag is None else add_gmrf_diag
    _add_bij = add_prior_diag if add_bijection_diag is None else add_bijection_diag
    if add_prior_diag:
        H_blocks += _gn_parameter_prior_blocks(
            model, constrain_fn, u_map, pixel_block_indices)
    if _add_gmrf or _add_bij:
        gmrf_add, bij_add = _gn_prior_diag_contributions(
            model, u_map, spatial_priors,
            theta_index, n_y, n_x,
            pixel_block_indices, layout)
        diag_add = ((gmrf_add if _add_gmrf else 0.0)
                    + (bij_add if _add_bij else 0.0))
        # Add diag_add to the diagonal of each block.
        diag_idx = np.arange(n_block)
        H_blocks[:, diag_idx, diag_idx] += diag_add
        if verbose:
            n_helped = int((diag_add > 0).sum())
            print(f"  Spatial/Jacobian diagonal added (gmrf={_add_gmrf}, "
                  f"bijection={_add_bij}) to {n_helped}/{n_pix * n_block} "
                  f"block-diag entries (median contribution: "
                  f"{float(np.median(diag_add[diag_add > 0])) if n_helped else 0:.3e})")

    # Cholesky each block.
    chol, inv_blocks, n_jittered = _cholesky_blocks(H_blocks, jitter_factor,
                                                    verbose)

    if verbose:
        print(f"  Jittered/fallback blocks: {n_jittered}/{n_pix}")
        diag_imm = np.einsum("ipp->ip", inv_blocks).reshape(-1)
        print(f"  Block-diag IMM (per-pixel diagonals): "
              f"min={diag_imm.min():.3e}, max={diag_imm.max():.3e}, "
              f"median={np.median(diag_imm):.3e}")

    info = {
        "hessian_blocks": H_blocks.astype(np.float32),
        "pixel_block_indices": pixel_block_indices,
        "block_param_layout": layout,
        "n_jittered": n_jittered,
    }
    return chol.astype(np.float32), inv_blocks.astype(np.float32), info


def _obs_weight_image(obs, dtype):
    """Noise weights ``mask / sigma^2`` of one observation (0 where masked)."""
    return image_noise(obs).weight_image(obs, dtype)


def _psd_clip(X):
    """Symmetrize and clip negative eigenvalues; return (X_psd, clipped_sum)."""
    ev, Q = np.linalg.eigh(0.5 * (X + X.T))
    clipped = float(-ev[ev < 0].sum())
    return (Q * np.maximum(ev, 0.0)) @ Q.T, clipped


def _gn_matvecs(log_posterior_fn, beta):
    """Curvature products in the sampler coordinates of ``log_posterior_fn``
    (from ``build_log_posterior_fn``), split for preconditioner estimation
    away from a mode: ``like(z, v) = beta J^T W J v`` (Gauss-Newton, PSD;
    first derivatives of the forward model only) and ``prior(z, v)``, the
    exact Hessian of the negative log prior including the bijection /
    amplitude-map log-Jacobian (may be indefinite: callers PSD-project the
    small projected matrix)."""
    wp = log_posterior_fn.weighted_predictions
    neg_prior_grad = jax.grad(lambda z: -log_posterior_fn.log_prior(z))
    b = float(beta)

    def like(z, v):
        _, jv = jax.jvp(wp, (z,), (v,))
        _, vjp_fn = jax.vjp(wp, z)
        return b * vjp_fn(jv)[0]

    def prior(z, v):
        return jax.jvp(neg_prior_grad, (z,), (v,))[1]

    return like, prior, neg_prior_grad


def _regularize_coarse_curvature(S, max_stretch, eig_floor=None):
    """Eigenvalues of the coarse curvature ``S`` (in ``mass_chol``
    coordinates, where the per-pixel metric is the identity) made safe for
    ``S^{-1/2}``: non-positive ones are set to 1 (no change from the
    per-pixel metric: an indefinite or flat direction is not stretched), and
    positive ones are floored at ``1 / max_stretch**2`` (or ``eig_floor``),
    so no coarse mode is stretched more than ``max_stretch`` times beyond the
    per-pixel blocks. Returns ``(S_used, ev_raw, ev_used, n_reset, n_floored,
    floor)``."""
    floor = float(eig_floor) if eig_floor is not None else 1.0 / float(max_stretch) ** 2
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("the eigenvalue floor must be finite and positive")
    ev, U = np.linalg.eigh(0.5 * (S + S.T))
    reset = ev <= 0
    ev_used = np.where(reset, 1.0, np.maximum(ev, floor))
    n_floored = int(np.sum(~reset & (ev < floor)))
    return (U * ev_used) @ U.T, ev, ev_used, int(reset.sum()), n_floored, floor


def _estimate_shared_coupling(observations, model, sps, u_map, constrain_fn,
                              log_prior_u, G_pix, w_diag,
                              pixel_block_indices, layout, weights, rcond,
                              verbose, beta=1.0, min_curvature=None, bij_diag=None):
    """Shared-spatial coupling ``K`` and combined-direction curvature ``S``.

    Backs ``estimate_gn_block_diag_imm_fast(..., shared_coupling=True)``;
    see its docstring for the construction. All small linear algebra runs in
    float64 on the host; only the derivative passes and the imaging operator
    run on the device at the estimation dtype. ``beta`` scales every data
    term (the compensation fit and ``S``; priors unchanged).
    ``min_curvature``: floor the eigenvalues of ``S`` there (as
    :func:`estimate_shared_block`) instead of the relative jitter, so a
    weakly constrained shared direction keeps unit scale. ``bij_diag``: the
    per-pixel bijection curvature already computed by the caller (with the
    amplitude map's own bijection where it applies); recomputed for the plain
    bijection if None.
    """
    beta = float(beta)
    from ..models.jax_scene_model import _compute_filter_fluxes, _project_image

    param_layout = model.layout
    shared_idx, shared_layout = param_layout.shared_indices()
    n_s = int(shared_idx.size)
    if n_s == 0:
        raise ValueError("shared_coupling=True but the model has no free "
                         "shared parameters")
    n_pix, n_block = pixel_block_indices.shape
    n_y, n_x = model.pixel_grid.n_y, model.pixel_grid.n_x
    obs_data_list = model._obs_data_cache
    dtype = u_map.dtype
    ndim = u_map.shape[0]
    labels = [f"{name}[{c}]" if param_layout.spec(name).n > 1
              else name for name, c in shared_layout]

    # --- h = d phot / d u_s: n_shared sequential forward-mode passes ---
    def photometry(u):
        return _compute_filter_fluxes(
            constrain_fn(u), sps, param_layout,
            model._combined_filter_matrix, n_pix=n_pix)

    if verbose:
        print(f"  Shared coupling: {n_s} shared params, {weights} weights")
        print(f"    h via {n_s} forward-mode passes...")
    t0 = time.time()
    basis = jnp.zeros((n_s, ndim), dtype=dtype).at[
        jnp.arange(n_s), jnp.asarray(shared_idx)].set(1.0)
    h = jax.lax.map(lambda t: jax.jvp(photometry, (u_map,), (t,))[1], basis)
    h = np.asarray(h, dtype=np.float64).transpose(1, 2, 0)  # (n_pix, n_f, n_s)
    if verbose:
        print(f"    done in {time.time() - t0:.1f}s")

    # --- Band weights Omega for the per-pixel compensation fit ---
    # "coherent": each pixel's share of the curvature of a *uniform* shift,
    # R^T (W * R 1). Matches the scale the data put on smooth, collective
    # changes (which the per-pixel diagonal response underestimates by
    # roughly the PSF's effective area in model pixels).
    if weights == "coherent":
        cols = []
        for obs, obs_data in zip(observations, obs_data_list):
            W_img = _obs_weight_image(obs, dtype)
            r1, vjp_fn = jax.vjp(lambda e, d=obs_data: _project_image(e, d),
                                 jnp.ones((n_y, n_x), dtype=dtype))
            cols.append(vjp_fn(W_img * r1)[0].reshape(-1))
        omega = np.maximum(
            np.asarray(jnp.stack(cols, axis=1), dtype=np.float64), 0.0)
    else:
        omega = np.asarray(w_diag, dtype=np.float64)

    # --- K_i: damped weighted least squares, G_i K_i ~= h_i per pixel ---
    G = np.asarray(G_pix, dtype=np.float64)  # (n_pix, n_f, n_block)
    omega = beta * omega                     # tempered data weight
    M = np.einsum("pfj,pf,pfk->pjk", G, omega, G)
    B = np.einsum("pfj,pf,pfs->pjs", G, omega, h)
    # Damping: the pixel-local prior curvature (parameter prior, clipped at
    # zero where the prior is not log-concave, plus the bijection's convex
    # -log|J|). The GMRF is deliberately excluded: a uniform shift is in its
    # null space and smooth shifts are nearly so, so its per-pixel diagonal
    # would over-damp exactly the collective moves K describes. A relative
    # floor (rcond * mean data diagonal) guards data-free pixels.
    prior_blocks = _gn_parameter_prior_blocks(model, constrain_fn, u_map,
                                              pixel_block_indices)
    if bij_diag is None:
        _, bij_add = _gn_prior_diag_contributions(
            model, u_map, None, model.theta_index, n_y, n_x,
            pixel_block_indices, layout)
    else:
        bij_add = bij_diag
    damp = (np.maximum(np.einsum("pbb->pb", prior_blocks), 0.0)
            + np.asarray(bij_add, dtype=np.float64))
    diag_scale = np.einsum("pbb->p", M) / n_block
    floor = rcond * np.maximum(diag_scale, 1e-12 * float(diag_scale.max())) \
        + np.finfo(np.float64).tiny
    M_reg = M.copy()
    diag_idx = np.arange(n_block)
    M_reg[:, diag_idx, diag_idx] += damp + floor[:, None]
    K = np.linalg.solve(M_reg, B)  # (n_pix, n_block, n_shared)

    # How often did regularization materially change K? Compare with the
    # data-only minimum-norm solution (eigenvalue cutoff rcond * max).
    ev, Q = np.linalg.eigh(M)
    keep = ev > rcond * np.maximum(ev[:, -1:], 0.0)
    inv_ev = np.where(keep, 1.0 / np.where(keep, ev, 1.0), 0.0)
    K_data = Q @ (inv_ev[:, :, None] * (np.swapaxes(Q, 1, 2) @ B))
    dev = np.linalg.norm((K - K_data).reshape(n_pix, -1), axis=1)
    ref = np.linalg.norm(K_data.reshape(n_pix, -1), axis=1)
    signal = ref > 0
    frac_regularized = (float(np.mean(dev[signal] > 0.1 * ref[signal]))
                        if signal.any() else 0.0)
    frac_rank_deficient = float(np.mean(~keep.all(axis=1)))

    # --- Rayleigh-Ritz curvature along v_k = e_{s_k} - K e_k ---
    # Photometry is per-pixel, so d phot / d v_k = h - G K exactly (formed in
    # float64 here); the imaging operator is linear, so the prediction
    # derivative along v_k is R(r). S_data = J_K^T W J_K is a Gram matrix:
    # PSD by construction, no subtraction of large curvatures.
    r = h - np.einsum("pfb,pbs->pfs", G, K)
    h_norm = np.linalg.norm(h.reshape(-1, n_s), axis=0)
    r_norm = np.linalg.norm(r.reshape(-1, n_s), axis=0)
    # Params without photometric dependence (e.g. an AGN centre that only
    # enters a prior) have h = 0: no cancellation to report (NaN).
    residual_fraction = np.where(h_norm > 0,
                                 r_norm / np.where(h_norm > 0, h_norm, 1.0),
                                 np.nan)
    finite_res = residual_fraction[np.isfinite(residual_fraction)]
    min_res = float(finite_res.min()) if finite_res.size else np.inf

    def weighted_images(x):
        """(n_pix, n_f, n_s) photometry tangents -> (n_s, n_data) sqrt(W) R x."""
        rows = []
        for f, (obs, obs_data) in enumerate(zip(observations, obs_data_list)):
            sqrt_w = jnp.sqrt(_obs_weight_image(obs, dtype))
            imgs = jnp.asarray(x[:, f, :].T.reshape(n_s, n_y, n_x),
                               dtype=dtype)
            proj = jax.vmap(
                lambda e, d=obs_data: _project_image(e, d))(imgs)
            rows.append(np.asarray(proj * sqrt_w,
                                   dtype=np.float64).reshape(n_s, -1))
        return np.concatenate(rows, axis=1)

    J_r = weighted_images(r)
    S_data = beta * (J_r @ J_r.T)
    J_h = weighted_images(h)
    A_data = beta * (J_h @ J_h.T)  # conditional (all pixels fixed), for diagnostics

    # --- Prior curvature along the same directions (exact HVPs) ---
    V = np.zeros((n_s, ndim), dtype=np.float64)
    V[np.arange(n_s), shared_idx] = 1.0
    V[:, pixel_block_indices.reshape(-1)] = -K.transpose(2, 0, 1).reshape(
        n_s, -1)
    grad_neg_prior = jax.grad(lambda u: -log_prior_u(u))

    def hvp(u, v):
        return jax.jvp(grad_neg_prior, (u,), (v,))[1]

    # The prior is cheap: run its HVPs on CPU, one jitted call per direction.
    # (Wrapped in lax.map on GPU, this HVP aborted inside XLA's GPU fusion
    # pass -- "Check failed: common_utilization <=
    # producer_output_utilization" in GpuMultiOutputFusion.)
    cpu = jax.devices("cpu")[0]
    hvp_cpu = jax.jit(hvp, backend="cpu")
    u_cpu = jax.device_put(u_map, cpu)

    def prior_hvps(rows):
        return np.stack([
            np.asarray(hvp_cpu(u_cpu, jax.device_put(
                np.asarray(r, dtype=dtype), cpu)), dtype=np.float64)
            for r in rows])

    HV = prior_hvps(V)
    # A PSD approximation is needed where the prior is not log-concave:
    # clip negative eigenvalues of the small projected matrix (inspectable
    # via prior_clipped_eigenvalue_sum). S_K >= S_true then holds for the
    # Gauss-Newton + clipped-prior curvature model, not the exact Hessian.
    S_prior, prior_clipped = _psd_clip(V @ HV.T)
    HE = prior_hvps(np.asarray(basis))
    A_prior, _ = _psd_clip(HE[:, shared_idx])

    S = S_data + S_prior
    A_cond = A_data + A_prior
    ev_S, Q_S = np.linalg.eigh(0.5 * (S + S.T))
    n_floored = 0
    if min_curvature is not None:
        # unit scale for weak directions (e.g. a parameter the data do not
        # constrain), as the uncoupled shared block
        floor_S = float(min_curvature)
        if not np.isfinite(floor_S) or floor_S <= 0:
            raise ValueError("min_curvature must be finite and positive")
        n_floored = int(np.sum(ev_S < floor_S))
        L_S = np.linalg.cholesky((Q_S * np.maximum(ev_S, floor_S)) @ Q_S.T)
        jitter = 0.0
    else:
        jitter = rcond * max(float(ev_S[-1]), np.finfo(np.float64).tiny)
        eye = np.eye(n_s)
        L_S = None
        for _ in range(8):
            try:
                L_S = np.linalg.cholesky(0.5 * (S + S.T) + jitter * eye)
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        if L_S is None:
            raise np.linalg.LinAlgError("shared-coupling curvature S is not "
                                        "positive definite even with jitter")
    step_gain = np.sqrt(np.diag(A_cond)
                        / np.maximum(np.diag(S), np.finfo(np.float64).tiny))
    cond_S = float(ev_S[-1] / ev_S[0]) if ev_S[0] > 0 else np.inf

    if verbose:
        print(f"    K regularized materially (>10%) in "
              f"{100 * frac_regularized:.1f}% of pixels; data block "
              f"rank-deficient in {100 * frac_rank_deficient:.1f}%")
        if finite_res.size:
            print(f"    residual |h - G K| / |h|: min={min_res:.2e}, "
                  f"median={float(np.median(finite_res)):.2e}")
        if prior_clipped > 0:
            print(f"    projected prior: clipped negative eigenvalues "
                  f"(sum {prior_clipped:.3e})")
        print(f"    S eigenvalues: [{ev_S[0]:.3e}, {ev_S[-1]:.3e}] "
              f"(cond {cond_S:.3e}, "
              + (f"{n_floored} floored at {float(min_curvature):g})"
                 if min_curvature is not None else f"jitter {jitter:.1e})"))
        print("    step gain sqrt(A_cond / S) per shared param:")
        for lab, g in zip(labels, step_gain):
            print(f"      {lab:>24s}: {g:8.2f}")
    if np.issubdtype(dtype, np.floating) and np.finfo(dtype).bits < 64 and \
            min_res < 1e-4:
        warnings.warn(
            "shared_coupling: the compensated photometry derivative cancels "
            f"to {min_res:.1e} of its size for some shared "
            "parameter; float32 rounding of the derivatives may then limit "
            "S. Treat that parameter's step_gain as approximate (S itself "
            "stays PSD by construction).", stacklevel=3)
    if min_curvature is None and (not np.isfinite(cond_S) or cond_S > 1e8):
        warnings.warn(
            f"shared_coupling: S is nearly singular (cond {cond_S:.1e}); its "
            "weakest direction gets a very large sampling scale. Check the "
            "prior of the shared params with the largest step gain.",
            stacklevel=3)

    return {
        "K": K,
        "L_S": L_S,
        "shared_indices": shared_idx,
        "shared_param_layout": shared_layout,
        "block_param_layout": list(layout),
        "weights": weights,
        "S": S,
        "S_data": S_data,
        "S_prior": S_prior,
        "A_conditional": A_cond,
        "step_gain": step_gain,
        "residual_fraction": residual_fraction,
        "k_regularized_fraction": frac_regularized,
        "k_rank_deficient_fraction": frac_rank_deficient,
        "prior_clipped_eigenvalue_sum": prior_clipped,
        "S_jitter": jitter,
        "eigenvalues": ev_S,
        "n_floored": n_floored,
        "min_curvature": None if min_curvature is None else float(min_curvature),
        "beta": beta,
    }


def _cholesky_blocks(H_blocks, jitter_factor, verbose):
    """Symmetrize + Cholesky each per-pixel block, with jitter fallback.

    Shared tail of the GN block estimators. Returns ``(chol, inv_blocks,
    n_jittered)``.
    """
    n_pix, n_block = H_blocks.shape[0], H_blocks.shape[1]
    chol = np.zeros_like(H_blocks)
    inv_blocks = np.zeros_like(H_blocks)
    n_jittered = 0
    eye = np.eye(n_block)
    for i in range(n_pix):
        H_i = 0.5 * (H_blocks[i] + H_blocks[i].T)
        diag_scale = max(np.abs(np.diag(H_i)).max(), 1.0)
        eps = jitter_factor * diag_scale
        success = False
        for attempt in range(6):
            try:
                L_i = np.linalg.cholesky(H_i + eps * eye)
                success = True
                if attempt > 0:
                    n_jittered += 1
                break
            except np.linalg.LinAlgError:
                eps *= 10.0
        if not success:
            L_i = np.diag(np.sqrt(np.maximum(np.abs(np.diag(H_i)), eps)))
            n_jittered += 1
        chol[i] = L_i
        inv_blocks[i] = np.linalg.solve(L_i.T, np.linalg.solve(L_i, eye))
    return chol, inv_blocks, n_jittered


def estimate_gn_block_diag_imm_fast(observations, model, sps,
                                    u_map=None,
                                    spatial_priors=None,
                                    jitter_factor=1e-6,
                                    add_prior_diag=True,
                                    add_gmrf_diag=None,
                                    add_bijection_diag=None,
                                    w_chunk=512,
                                    estimation_dtype="float32",
                                    shared_coupling=False,
                                    coupling_weights="coherent",
                                    coupling_rcond=1e-6,
                                    coupling_min_curvature=None,
                                    beta=1.0,
                                    amplitude_map=None,
                                    verbose=None):
    """Fast EXACT Gauss-Newton per-pixel block IMM via factorization.

    Same result as :func:`estimate_gn_block_diag_imm` but ~100-1000x cheaper
    in time and memory, by exploiting two structural facts:

    1. The per-pixel SED + filter projection is **independent across pixels**,
       so the model photometry ``phot[p, f]`` (pre-convolution maggies of model
       pixel ``p`` in filter ``f``) depends only on pixel ``p``'s parameters.
    2. The PSF convolution + flux-conserving rebin is **linear** in ``phot``.

    Together these make the data Gauss-Newton block factorize exactly:

        ``H_block_p = sum_f w_p[f] * g_{p,f} g_{p,f}^T``

    with ``g_{p,f} = d phot[p, f] / d u_p`` (the per-pixel SED Jacobian, a
    length-``n_block`` vector) and

        ``w_p[f] = sum_{d in obs f} (mask_d / sigma_d^2) (d pred_d / d phot[p,f])^2``

    the noise-weighted squared spatial response of pixel ``p`` in filter ``f``.
    ``w`` is **parameter-independent** and is precomputed once with cheap
    conv+rebin probes (no speculator). ``G`` is obtained with ``n_filters``
    reverse-mode passes (jacrev of the per-pixel-summed photometry), since the
    per-pixel block-diagonal structure means
    ``d(sum_p phot[p,f])/d u_{p,k} = d phot[p,f]/d u_{p,k}``. So the cost is
    ``O(n_filters)`` forward+backward passes instead of ``O(n_pix * n_block)``
    JVPs.

    The output (``chol``, ``inv_blocks``, ``info``) is a drop-in replacement
    for :func:`estimate_gn_block_diag_imm`. **Validate** it once against the
    slow version on a small grid (``np.allclose(chol_fast, chol_slow,
    rtol=1e-3)``) before trusting it at scale.

    Parameters
    ----------
    observations, model, sps, spatial_priors, u_map, jitter_factor,
    add_prior_diag, add_gmrf_diag, add_bijection_diag, estimation_dtype,
    verbose :
        As in :func:`estimate_gn_block_diag_imm`.
    w_chunk : int, optional
        Number of spatial-response probes (model pixels) evaluated per vmapped
        chunk when precomputing ``w``. Lower if the one-time ``w`` pass OOMs.
        Default 512.
    shared_coupling : bool, optional
        **Experimental.** Also estimate the shared-spatial coupling for
        ``run_jax_nuts(..., shared_coupling=info["shared_coupling"])``
        (see ``JaxSceneModel.build_log_posterior_fn``). Default False.

        The per-pixel blocks miss the collective degeneracy between shared
        parameters (population, SFH) and every pixel's parameters (e.g. a
        global mass-to-light shift). For each pixel, ``K_i`` is the
        parameter change that compensates a unit change of the shared
        parameters **at the photometry level**, by damped weighted least
        squares ``G_i K_i ~= h_i`` with ``h_i = d phot_i / d u_s``. Because
        the imaging operator is linear, exact cancellation before the PSF is
        exact cancellation in every image. The curvature along the combined
        directions ``v_k = e_{s_k} - K e_k`` is then evaluated directly
        (Rayleigh-Ritz): the Gauss-Newton data term from the residual
        photometry ``h - G K`` projected through PSF + rebin (a Gram matrix,
        so PSD), plus exact prior Hessian-vector products along ``v_k``
        (PSD-clipped if the prior is not log-concave). It never forms
        ``A - B^T D^{-1} B`` with block-diagonal ``D``, which is not a Schur
        complement of the true Hessian (the PSF and GMRF couple pixels) and
        can be badly indefinite.

        Within that Gauss-Newton + clipped-prior curvature model the result
        satisfies ``S >= S_true`` for any ``K``: the shared directions are
        never assigned a larger scale than that model's marginal. This does
        not bound the conditioning of the whole transformed problem —
        residual shared-spatial correlation remains and the geometry changes
        away from ``u_map`` — so compare ESS/s against the uncoupled run.

        Costs ``n_shared`` forward-mode passes of the photometry and
        ``n_shared`` prior HVPs; ``K`` is ``(n_pix, n_block, n_shared)``.
        Only this fast estimator supports it.
    coupling_weights : {"coherent", "diagonal"}, optional
        Band weights of the per-pixel compensation fit. ``"coherent"``
        (default) uses each pixel's share of the curvature of a uniform
        shift, ``R^T (W * R 1)``, which matches the data-vs-prior balance of
        smooth collective moves. ``"diagonal"`` uses the per-pixel response
        ``w`` of the blocks, which underestimates that curvature by roughly
        the PSF's effective area in model pixels (so over-damps ``K``).
    coupling_rcond : float, optional
        Relative regularization floor for the per-pixel ``K`` solve and the
        Cholesky of ``S``. Default 1e-6.
    coupling_min_curvature : float, optional
        Floor the eigenvalues of ``S`` at this value (as
        :func:`estimate_shared_block`'s ``min_curvature``) instead of the
        relative jitter: a shared direction with (nearly) no curvature, e.g.
        a parameter the data do not constrain, keeps unit scale rather than a
        very large one. Default None (relative jitter).
    beta : float, optional
        Temperature of the target ``prior x likelihood**beta``: the data
        Gauss-Newton term is scaled by ``beta`` (priors unchanged), for
        sampling a tempered posterior (``run_jax_nuts(..., beta=...)``).
        With ``shared_coupling`` it also weights the data in the
        compensation fit and in ``S``. Default 1.
    amplitude_map : dict, optional
        From :func:`~spased.models.amplitude_map.build_amplitude_map`: work in
        its flux-level coordinates for amplitude parameters (the sampler must
        use the same map). Default None.

    Returns
    -------
    mass_chol, inverse_mass_blocks, info :
        Same structure as :func:`estimate_gn_block_diag_imm`. With
        ``shared_coupling=True``, ``info["shared_coupling"]`` holds ``K``,
        ``L_S``, the index layouts and diagnostics: ``S`` (= ``S_data +
        S_prior``), ``A_conditional`` (curvature with all pixels fixed),
        ``step_gain`` (``sqrt(A_cond / S)`` per shared param: how much the
        coupling lengthens a unit step), ``residual_fraction``
        (``|h - G K| / |h|``), ``k_regularized_fraction``,
        ``k_rank_deficient_fraction`` and ``prior_clipped_eigenvalue_sum``.
    """
    verbose = verbosity(verbose, model)
    from ..models.jax_scene_model import _compute_filter_fluxes, _project_image

    if coupling_weights not in ("coherent", "diagonal"):
        raise ValueError("coupling_weights must be 'coherent' or 'diagonal', "
                         f"got {coupling_weights!r}")
    beta = float(beta)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    with use_float_dtype(est_dtype):
        # Bare-bijection coordinates (no whiten / mass_chol), matching the slow
        # estimator: the GN block lives in this unconstrained u-space.
        bare_log_posterior, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, amplitude_map=amplitude_map, spatial_priors=spatial_priors)

        param_layout = model.layout
        theta_index = param_layout.theta_index
        n_pix = param_layout.n_pix
        n_y, n_x = param_layout.grid_shape

        pixel_block_indices, layout = param_layout.pixel_blocks()
        n_block = pixel_block_indices.shape[1]
        pbi_j = jnp.asarray(pixel_block_indices)

        if u_map is None:
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())
        dtype = u_map.dtype

        model.prepare_obs(observations, sps)
        obs_data_list = model._obs_data_cache
        combined_filter_matrix = model._combined_filter_matrix
        n_filters = len(observations)

        # --- G: per-pixel SED Jacobian via n_filters reverse-mode passes ---
        def summed_photometry(u):
            theta = constrain_fn(u)
            all_phot = _compute_filter_fluxes(
                theta, sps, param_layout, combined_filter_matrix, n_pix=n_pix)
            return jnp.sum(all_phot, axis=0)  # (n_filters,)

        if verbose:
            print(f"Fast GN block IMM: {n_pix} pixels, {n_block}x{n_block} "
                  f"blocks, {n_filters} filters, dtype={dtype}")
            print(f"  G via {n_filters} reverse-mode passes...")
        t0 = time.time()
        # One forward pass, then the n_filters VJPs sequentially: jacrev would
        # vmap them, holding n_filters copies of the (n_pix, n_wave) backward
        # intermediates at once.
        _, vjp_fn = jax.vjp(summed_photometry, u_map)
        G_full = jax.lax.map(lambda c: vjp_fn(c)[0],
                             jnp.eye(n_filters, dtype=dtype))  # (n_filters, ndim)
        G_full.block_until_ready()
        # (n_pix, n_filters, n_block): columns belonging to each pixel's block.
        G_pix = jnp.transpose(G_full[:, pbi_j], (1, 0, 2))
        if verbose:
            print(f"    done in {time.time() - t0:.1f}s")

        # --- w: noise-weighted squared spatial response (param-independent) ---
        if verbose:
            print(f"  w via conv+rebin probes (chunk={w_chunk})...")
        t0 = time.time()
        w_cols = []
        for f, obs in enumerate(observations):
            obs_data = obs_data_list[f]
            W_img = _obs_weight_image(obs, dtype)

            def one_probe(p):
                row, col = p // n_x, p % n_x
                e = jnp.zeros((n_y, n_x), dtype=dtype).at[row, col].set(1.0)
                m = _project_image(e, obs_data)
                return jnp.sum(W_img * m ** 2)

            def chunk_w(start):
                ps = jnp.minimum(start + jnp.arange(w_chunk), n_pix - 1)
                return jax.vmap(one_probe)(ps)

            starts = jnp.arange(0, n_pix, w_chunk)
            w_f = jax.lax.map(chunk_w, starts).reshape(-1)[:n_pix]
            w_cols.append(w_f)
        w = jnp.stack(w_cols, axis=1)  # (n_pix, n_filters)
        w.block_until_ready()
        if verbose:
            print(f"    done in {time.time() - t0:.1f}s")

        # --- Assemble blocks: H_p = sum_f w_p[f] g_{p,f} g_{p,f}^T ---
        H_blocks = beta * jnp.einsum("pfj,pf,pfk->pjk", G_pix, w, G_pix)

    H_blocks = np.asarray(H_blocks, dtype=np.float64)

    bij_diag = None
    _add_gmrf = add_prior_diag if add_gmrf_diag is None else add_gmrf_diag
    _add_bij = add_prior_diag if add_bijection_diag is None else add_bijection_diag
    if add_prior_diag:
        H_blocks += _gn_parameter_prior_blocks(
            model, constrain_fn, u_map, pixel_block_indices)
    if _add_gmrf or _add_bij or shared_coupling:
        gmrf_add, bij_add = _gn_prior_diag_contributions(
            model, u_map, spatial_priors, theta_index, n_y, n_x,
            pixel_block_indices, layout,
            bijection_override=_amplitude_bijection_override(
                model, amplitude_map, constrain_fn,
                bare_log_posterior.log_det_jacobian_u, u_map))
        bij_diag = np.asarray(bij_add, dtype=np.float64)
    if _add_gmrf or _add_bij:
        diag_add = ((gmrf_add if _add_gmrf else 0.0)
                    + (bij_add if _add_bij else 0.0))
        diag_idx = np.arange(n_block)
        H_blocks[:, diag_idx, diag_idx] += diag_add
        if verbose:
            n_helped = int((diag_add > 0).sum())
            print(f"  Spatial/Jacobian diagonal added (gmrf={_add_gmrf}, "
                  f"bijection={_add_bij}) to {n_helped}/{n_pix * n_block} "
                  f"block-diag entries")

    chol, inv_blocks, n_jittered = _cholesky_blocks(
        H_blocks, jitter_factor, verbose)
    if verbose:
        print(f"  Jittered/fallback blocks: {n_jittered}/{n_pix}")

    info = {
        "hessian_blocks": H_blocks.astype(np.float32),
        "pixel_block_indices": pixel_block_indices,
        "block_param_layout": layout,
        "n_jittered": n_jittered,
        "w_spatial_response": np.asarray(w),
    }
    if shared_coupling:
        with use_float_dtype(est_dtype):
            info["shared_coupling"] = _estimate_shared_coupling(
                observations, model, sps, u_map, constrain_fn,
                bare_log_posterior.log_prior_u, G_pix, w,
                pixel_block_indices, layout, coupling_weights,
                coupling_rcond, verbose, beta=beta,
                min_curvature=coupling_min_curvature, bij_diag=bij_diag)
    return chol.astype(np.float32), inv_blocks.astype(np.float32), info


def estimate_shared_block(observations, model, sps, u_map=None,
                          spatial_priors=None, min_curvature=1.0,
                          estimation_dtype="float32", beta=1.0, fd_step=1e-2,
                          amplitude_map=None, curvature="exact", verbose=None):
    """Dense preconditioning block for the free shared parameters.

    The per-pixel ``mass_chol`` blocks never include shared parameters, so
    with the default identity sampler IMM they are sampled at unit scale in
    ``u``. When the data pin a combination of them tightly (e.g. SFH ratios
    trading off against line strengths), that direction alone caps the NUTS
    step size.

    This computes the **exact** Hessian of the negative log posterior on the
    shared block at ``u_map`` (one Hessian-vector product per shared
    parameter, full forward model, including residual and prior/bijection
    terms that Gauss-Newton omits), floors its eigenvalues at
    ``min_curvature`` and returns its Cholesky factor as a ``shared_coupling``
    with ``K = 0``: pass it as ``run_jax_nuts(..., mass_chol=mass_chol,
    shared_coupling=block)`` (``mass_chol`` from
    :func:`estimate_gn_block_diag_imm_fast`, whose full block layout it
    matches). The transform is linear with a constant Jacobian; the posterior
    is unchanged.

    It scales the shared parameters by their *conditional* curvature (pixels
    held fixed). That is what sets the stability limit of the step size; the
    shared-pixel ridge (the marginal) is left to the sampler.

    Parameters
    ----------
    observations, model, sps, spatial_priors, u_map, estimation_dtype, verbose :
        As in :func:`estimate_gn_block_diag_imm_fast`. Use the MAP
        (``opt_result["u_map"]``).
    min_curvature : float, optional
        Eigenvalue floor (curvature in ``u``). The default 1.0 means no shared
        direction ever gets a larger scale than the identity it has without
        this block, so a flat or locally non-convex direction (e.g. an AGN
        centre with no data dependence) is not blown up. Must be > 0.
    beta : float, optional
        Temperature of the target ``prior x likelihood**beta`` (as
        ``run_jax_nuts(..., beta=...)``). Default 1.
    fd_step : float, optional
        Step in ``u`` for the central gradient differences that replace
        Hessian rows whose exact (second-order AD) value is not finite.
    amplitude_map : dict, optional
        From :func:`~spased.models.amplitude_map.build_amplitude_map`: work in
        its flux-level coordinates for amplitude parameters (the sampler must
        use the same map). Default None.
    curvature : {"exact", "gauss-newton"}, optional
        ``"exact"``: the full Hessian (right at a mode of the target).
        ``"gauss-newton"``: ``beta J^T W J`` for the likelihood (PSD, first
        derivatives of the forward model only) plus the exact prior and
        log-Jacobian Hessian, PSD-projected; for a build point that is not a
        mode of this target (tempered bands, warmup states). Preconditioning
        only; the sampled density is unchanged.

    Returns
    -------
    block : dict
        ``K`` (zeros), ``L_S``, ``shared_indices``, ``shared_param_layout``,
        ``block_param_layout`` (the ``shared_coupling`` contract), plus
        ``H_shared`` (the exact symmetrized Hessian block), ``eigenvalues``
        and ``n_floored``.
    """
    verbose = verbosity(verbose, model)
    if not np.isfinite(min_curvature) or min_curvature <= 0:
        raise ValueError("min_curvature must be finite and positive")
    if curvature not in ("exact", "gauss-newton"):
        raise ValueError("curvature must be 'exact' or 'gauss-newton'")
    if spatial_priors is not None and not isinstance(spatial_priors,
                                                     SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)
    shared_idx, shared_layout = model.layout.shared_indices()
    n_s = int(shared_idx.size)
    if n_s == 0:
        raise ValueError("the model has no free shared parameters")

    est_dtype = _resolve_estimation_dtype(estimation_dtype)
    prior_clipped = 0.0
    with use_float_dtype(est_dtype):
        base_lp, _, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, amplitude_map=amplitude_map, spatial_priors=spatial_priors)
        log_posterior_fn = base_lp
        if float(beta) != 1.0:
            log_posterior_fn = _tempered_log_posterior(log_posterior_fn, float(beta))
        if u_map is None:
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())
        neg_grad = jax.grad(lambda u: -log_posterior_fn(u))
        labels = [f"{name}[{c}]" if model.layout.spec(name).n > 1 else name
                  for name, c in shared_layout]

        # Same jitted-HVP pattern as assess_inverse_mass_matrix; one call per
        # shared parameter (sequential, no lax.map).
        @jax.jit
        def hvp(v):
            return jax.jvp(neg_grad, (u_map,), (v,))[1]

        if verbose:
            print(f"Shared block: {curvature} curvature via {n_s} products "
                  f"(ndim={u_map.shape[0]}, dtype={u_map.dtype})...")
        t0 = time.time()
        if curvature == "gauss-newton":
            like_mv, prior_mv, neg_prior_grad = _gn_matvecs(base_lp, beta)
            gn_col = jax.jit(lambda v: (like_mv(u_map, v), prior_mv(u_map, v)))
            prior_grad = jax.jit(neg_prior_grad)
            rows_l, rows_p = [], []
            for i in shared_idx:
                e = jnp.zeros_like(u_map).at[int(i)].set(1.0)
                l, p = gn_col(e)
                rows_l.append(np.asarray(l, dtype=np.float64)[shared_idx])
                p = np.asarray(p, dtype=np.float64)[shared_idx]
                if not np.all(np.isfinite(p)):
                    # second derivative of the prior / log-Jacobian not finite:
                    # central differences of its gradient
                    d = fd_step * e
                    p = ((np.asarray(prior_grad(u_map + d), dtype=np.float64)
                          - np.asarray(prior_grad(u_map - d), dtype=np.float64))
                         [shared_idx] / (2.0 * fd_step))
                rows_p.append(p)
            H_l, H_p = np.stack(rows_l), np.stack(rows_p)
            if not (np.all(np.isfinite(H_l)) and np.all(np.isfinite(H_p))):
                raise FloatingPointError(
                    "estimate_shared_block: Gauss-Newton curvature not finite for "
                    + ", ".join(labels[k] for k in range(n_s)
                                if not (np.all(np.isfinite(H_l[k]))
                                        and np.all(np.isfinite(H_p[k])))))
            H_p, prior_clipped = _psd_clip(H_p)
            H = 0.5 * (H_l + H_l.T) + H_p
        else:
            rows = []
            for i in shared_idx:
                e = jnp.zeros_like(u_map).at[int(i)].set(1.0)
                rows.append(np.asarray(hvp(e), dtype=np.float64)[shared_idx])
            H = np.stack(rows)
        # rows = Hessian-vector products along each shared parameter; replacing
        # a row also replaces its column
        bad = ~np.all(np.isfinite(H), axis=1)
        if bad.any():
            # A non-finite second derivative (a kink or 0 * inf in the forward
            # model's second-order AD) does not affect NUTS, which uses first
            # derivatives only: replace those rows by central differences of
            # the gradient, on the posterior centred at u_map (delta-chi2
            # form, so float32 gradients keep their precision).
            lp_c, _, _ = model.build_log_posterior_fn(
                observations, sps, amplitude_map=amplitude_map, spatial_priors=spatial_priors, u_ref=u_map)
            if float(beta) != 1.0:
                lp_c = _tempered_log_posterior(lp_c, float(beta))
            grad_c = jax.jit(jax.grad(lambda z: -lp_c(z)))
            z0 = jnp.zeros_like(u_map)
            for k in np.flatnonzero(bad):
                e = jnp.zeros_like(u_map).at[int(shared_idx[k])].set(fd_step)
                row = (np.asarray(grad_c(z0 + e), dtype=np.float64)
                       - np.asarray(grad_c(z0 - e), dtype=np.float64))[shared_idx]
                H[k, :] = row / (2.0 * fd_step)
                H[:, k] = H[k, :]
            print(f"  WARNING: exact shared Hessian not finite for "
                  f"{', '.join(labels[k] for k in np.flatnonzero(bad))} "
                  f"(second-order derivative of the forward model); those rows "
                  f"use central differences of the gradient (step {fd_step:g} in u)")
            if not np.all(np.isfinite(H)):
                raise FloatingPointError(
                    "estimate_shared_block: the gradient itself is not finite near "
                    "the reference for " + ", ".join(
                        labels[k] for k in range(n_s) if not np.all(np.isfinite(H[k]))))
    H = 0.5 * (H + H.T)
    ev, Q = np.linalg.eigh(H)
    n_floored = int(np.sum(ev < min_curvature))
    L_S = np.linalg.cholesky((Q * np.maximum(ev, min_curvature)) @ Q.T)

    _, layout = model.layout.pixel_blocks()

    if verbose:
        labels = [f"{name}[{c}]" if model.layout.spec(name).n > 1
                  else name for name, c in shared_layout]
        print(f"  done in {time.time() - t0:.1f}s")
        print(f"  eigenvalues: [{ev[0]:.3e}, {ev[-1]:.3e}]; {n_floored} "
              f"floored at {min_curvature:g}"
              + (f"; prior part PSD-projected (clipped {prior_clipped:.3g})"
                 if prior_clipped > 0 else ""))
        top = Q[:, -1] ** 2
        order = np.argsort(top)[::-1][:4]
        print("  stiffest shared direction: " + ", ".join(
            f"{labels[k]} {top[k]:.2f}" for k in order))
        print("  conditional curvature H_kk per shared param:")
        for lab, hkk in zip(labels, np.diag(H)):
            print(f"    {lab:>24s}: {hkk:10.3e}")

    return {
        "K": np.zeros((model._n_pix, len(layout), n_s)),
        "L_S": L_S,
        "shared_indices": shared_idx,
        "shared_param_layout": shared_layout,
        "block_param_layout": list(layout),
        "H_shared": H,
        "eigenvalues": ev,
        "n_floored": n_floored,
        "min_curvature": float(min_curvature),
        "beta": float(beta),
        "curvature": curvature,
        "prior_clipped_eigenvalue_sum": float(prior_clipped),
    }


def estimate_coarse_correction(observations, model, sps,
                               mass_chol=None,
                               spatial_priors=None,
                               whiten_gmrf=None,
                               shared_coupling=None,
                               u_ref=None,
                               patch=5,
                               eig_floor=None,
                               estimation_dtype="float32",
                               beta=1.0,
                               progress=None,
                               amplitude_map=None,
                               curvature="exact",
                               max_stretch=30.0,
                               verbose=None):
    """Coarse curvature ``S = V^T A V`` for the coarse-grid correction.

    ``A`` is the Hessian of the negative log posterior in the sampling
    coordinates defined by ``mass_chol`` (and ``whiten_gmrf`` /
    ``shared_coupling`` if used), at the reference point; ``V`` is the
    piecewise-constant patch basis of :func:`coarse_patch_basis`. ``S`` is
    built column by column from exact Hessian-vector products, one per coarse
    unknown (``n_block * ceil(n_y / patch) * ceil(n_x / patch)``; about 1000
    for 5 spatial parameters on a 69x69 grid, ~0.1 s each there).

    Pass the result as ``coarse_correction=`` to :func:`run_jax_nuts` (or
    ``build_log_posterior_fn``) together with the **same** ``mass_chol``,
    and sample centered on the same reference (``model.theta``).

    With ``curvature="exact"``, build it at a point where the sampler
    density has a clean optimum: when the physical MAP has parameters on
    prior bounds, use the Jacobian-adjusted optimum from
    ``run_jax_optimize(..., jacobian=True)`` (negative eigenvalues of ``S``
    flag a poor reference). Away from a mode (tempered bands, warmup
    states) use ``curvature="gauss-newton"``.

    ``S`` is regularized before use (stored as ``S``; the raw matrix as
    ``S_raw``): in the ``mass_chol`` coordinates the per-pixel metric is the
    identity, so non-positive eigenvalues are set to 1 (that direction keeps
    the per-pixel metric) and positive ones are floored at
    ``1 / max_stretch**2`` (no coarse mode stretched more than
    ``max_stretch`` times beyond the per-pixel blocks). Preconditioning
    only; the sampled density is unchanged.

    Parameters
    ----------
    observations, model, sps, spatial_priors, whiten_gmrf, shared_coupling :
        As for :func:`run_jax_nuts`.
    mass_chol : ndarray, optional
        The per-pixel block factors the correction is built on top of.
    u_ref : ndarray, optional
        Reference point in bare-bijection coordinates. Default: the model's
        current ``theta``.
    patch : int, optional
        Coarse cell size in model pixels. Default 5. Smaller cells resolve
        finer smooth structure at quadratically more HVPs.
    eig_floor : float, optional
        Floor for the positive eigenvalues of ``S``; default
        ``1 / max_stretch**2``.
    max_stretch : float, optional
        Largest stretch of a coarse mode relative to the per-pixel metric
        (default 30: eigenvalue floor ~1.1e-3).
    curvature : {"exact", "gauss-newton"}, optional
        ``"exact"``: Hessian-vector products of the full target (right at a
        mode). ``"gauss-newton"``: ``beta J^T W J`` for the likelihood (PSD,
        first derivatives of the forward model) plus the exact prior and
        log-Jacobian part, PSD-projected on the coarse space.
    estimation_dtype : {"float32", "float64", None}, optional
        Precision of the HVPs. Default ``"float32"``.
    beta : float, optional
        Temperature of the target ``prior x likelihood**beta`` (as
        ``run_jax_nuts(..., beta=...)``); use the ``mass_chol`` built with the
        same ``beta``. Default 1.
    progress : bool, optional
        tqdm bar over the Hessian-vector products. Default: ``verbose``.
    amplitude_map : dict, optional
        From :func:`~spased.models.amplitude_map.build_amplitude_map`: work in
        its flux-level coordinates for amplitude parameters (the sampler must
        use the same map). Default None.

    Returns
    -------
    coarse_correction : dict
        ``S`` (regularized), ``S_raw``, ``patch``, ``grid_shape``,
        ``block_param_layout``, ``eig_floor``, ``max_stretch``,
        ``curvature``, ``n_coarse``, ``eigenvalues`` (of ``S_raw``),
        ``eigenvalues_used``, ``n_negative`` (non-positive, reset to 1),
        ``n_floored``, ``mass_chol_fingerprint``, ``u_ref`` and ``duration``
        (seconds, excluding compilation).
    """
    verbose = verbosity(verbose, model)
    if curvature not in ("exact", "gauss-newton"):
        raise ValueError("curvature must be 'exact' or 'gauss-newton'")
    from ..models.jax_scene_model import coarse_patch_basis, array_fingerprint

    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)
    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    with use_float_dtype(est_dtype):
        log_posterior_fn, _, _ = model.build_log_posterior_fn(
            observations, sps, amplitude_map=amplitude_map, spatial_priors=spatial_priors,
            whiten_gmrf=whiten_gmrf, mass_chol=mass_chol,
            shared_coupling=shared_coupling,
            u_ref="init" if u_ref is None else u_ref)
        base_lp = log_posterior_fn
        if float(beta) != 1.0:
            log_posterior_fn = _tempered_log_posterior(log_posterior_fn, float(beta))
        block_idx, block_layout = log_posterior_fn.coarse_blocks
        grid_shape = tuple(model.layout.grid_shape)
        rows, dof, scale, n_coarse = coarse_patch_basis(block_idx, grid_shape, patch)
        dtype = _float_dtype()
        ndim = model.ndim
        # Centered on the reference, which is therefore z = 0.
        z0 = jnp.zeros(ndim, dtype=dtype)
        rows_j, dof_j = jnp.asarray(rows), jnp.asarray(dof)
        scale_j = jnp.asarray(scale, dtype=dtype)
        grad_fn = jax.grad(log_posterior_fn)

        def _direction(j):
            c = jax.nn.one_hot(j, n_coarse, dtype=dtype)
            return jnp.zeros(ndim, dtype=dtype).at[rows_j].set(c[dof_j] * scale_j)

        def _project(av):
            return jax.ops.segment_sum(av[rows_j] * scale_j, dof_j,
                                       num_segments=n_coarse)

        fd_h = 1e-2
        gauss_newton = curvature == "gauss-newton"
        if gauss_newton:
            like_mv, prior_mv, neg_prior_grad = _gn_matvecs(base_lp, beta)

            @jax.jit
            def column(j):
                v = _direction(j)
                return jnp.stack([_project(like_mv(z0, v)), _project(prior_mv(z0, v))])

            @jax.jit
            def fd_column(j):
                # the likelihood part needs first derivatives only; the prior
                # part by central differences of its gradient
                v = _direction(j)
                return jnp.stack([
                    _project(like_mv(z0, v)),
                    _project((neg_prior_grad(z0 + fd_h * v)
                              - neg_prior_grad(z0 - fd_h * v)) / (2 * fd_h))])
        else:
            @jax.jit
            def column(j):
                return _project(-jax.jvp(grad_fn, (z0,), (_direction(j),))[1])

            @jax.jit
            def fd_column(j):
                # central difference of the gradient: used where the exact
                # (second-order AD) product is not finite
                v = _direction(j)
                return _project(-(grad_fn(z0 + fd_h * v) - grad_fn(z0 - fd_h * v))
                                / (2 * fd_h))

        if verbose:
            print(f"Coarse correction: {n_coarse} coarse unknowns "
                  f"({len(block_layout)} block slots x patches of {patch}x{patch} "
                  f"on a {grid_shape[0]}x{grid_shape[1]} grid); one HVP each")
        column(0).block_until_ready()          # compile outside the timer
        S = np.zeros((n_coarse, n_coarse))
        S_p = np.zeros((n_coarse, n_coarse)) if gauss_newton else None
        t0 = time.time()
        n_fd = 0
        show = bool(verbose) if progress is None else bool(progress)
        bar = (_tqdm(total=n_coarse, desc=f"coarse correction (beta {float(beta):g})")
               if show and HAS_TQDM else None)
        for j in range(n_coarse):
            col = np.asarray(column(j), dtype=np.float64)
            if not np.all(np.isfinite(col)):
                col = np.asarray(fd_column(j), dtype=np.float64)
                n_fd += 1
                if not np.all(np.isfinite(col)):
                    raise FloatingPointError(
                        f"estimate_coarse_correction: gradient not finite near the "
                        f"reference along coarse direction {j}")
            if gauss_newton:
                S[:, j], S_p[:, j] = col[0], col[1]
            else:
                S[:, j] = col
            if bar is not None:
                bar.update(1)
            elif verbose and j == 9:
                print(f"  estimated {(time.time() - t0) / 10 * n_coarse / 60:.1f} min")
        if bar is not None:
            bar.close()
        duration = time.time() - t0
        u_ref_bare = np.asarray(log_posterior_fn.u_ref)
        if n_fd:
            print(f"  WARNING: {n_fd} of {n_coarse} exact Hessian-vector products were "
                  "not finite (second-order derivative of the forward model); those "
                  "columns use central differences of the gradient")

    S = 0.5 * (S + S.T)
    prior_clipped = 0.0
    if gauss_newton:
        S_p, prior_clipped = _psd_clip(S_p)
        S = S + S_p
    S_used, ev, ev_used, n_negative, n_floored, floor = _regularize_coarse_curvature(
        S, max_stretch, eig_floor)
    if verbose:
        print(f"  S ({curvature}) built in {duration:.0f} s: eigenvalues {ev[0]:.3g} ... "
              f"{ev[-1]:.3g}; {n_negative} non-positive (left at the per-pixel "
              f"metric), {n_floored} raised to {floor:.3g} (max stretch "
              f"{1.0 / np.sqrt(floor):.3g})"
              + (f"; prior part PSD-projected (clipped {prior_clipped:.3g})"
                 if prior_clipped > 0 else ""))
        if n_negative and not gauss_newton:
            print("  WARNING: negative coarse curvature: the reference is not a "
                  "clean optimum of the sampler density in these coordinates "
                  "(e.g. a physical MAP with parameters on prior bounds). "
                  "Consider run_jax_optimize(..., jacobian=True) as the "
                  "reference, or curvature='gauss-newton'.")
    return {
        "S": S_used,
        "S_raw": S,
        "patch": int(patch),
        "grid_shape": grid_shape,
        "block_param_layout": [tuple(x) for x in block_layout],
        "eig_floor": float(floor),
        "max_stretch": float(max_stretch),
        "curvature": curvature,
        "prior_clipped_eigenvalue_sum": float(prior_clipped),
        "n_coarse": int(n_coarse),
        "eigenvalues": ev,
        "eigenvalues_used": ev_used,
        "n_negative": n_negative,
        "n_floored": n_floored,
        "mass_chol_fingerprint": array_fingerprint(mass_chol),
        "u_ref": u_ref_bare,
        "beta": float(beta),
        "duration": duration,
    }


def radial_pattern_fields(model, n_rings=3, include_constant=True, center=None):
    """Smooth spatial fields for collective moves: ``[(tag, (n_y, n_x)), ...]``.

    A constant field (``include_constant``) and ``n_rings + 1`` radial hat
    functions (a piecewise-linear partition of unity in radius, nodes at
    radius quantiles around the logmass-weighted centre, so equal pixel
    counts between nodes; grid centre without logmass).
    """
    layout = model.layout
    n_y, n_x = layout.grid_shape
    yy, xx = np.mgrid[0:n_y, 0:n_x]
    if center is None:
        if "logmass" in layout.spatial_names:
            lm = np.asarray(model.get_pixel_map("logmass"), dtype=float).reshape(n_y, n_x)
            wgt = np.exp((lm - lm.max()) * np.log(10.0))
            center = ((wgt * yy).sum() / wgt.sum(), (wgt * xx).sum() / wgt.sum())
        else:
            center = ((n_y - 1) / 2, (n_x - 1) / 2)
    r = np.hypot(yy - center[0], xx - center[1])
    nodes = np.quantile(r, np.linspace(0.0, 1.0, int(n_rings) + 1))
    nodes = np.maximum.accumulate(nodes + 1e-9 * np.arange(len(nodes)))
    fields = [("const", np.ones((n_y, n_x)))] if include_constant else []
    for k in range(len(nodes)):
        fields.append((f"ring{k}", np.interp(r, nodes, np.eye(len(nodes))[k])))
    return fields


def make_slice_patterns(model, params=None, n_rings=3, include_constant=True,
                        center=None):
    """Smooth collective directions for the slice moves of :func:`run_jax_nuts`.

    For every free spatial parameter (or those in ``params``) and component:
    a constant shift over the whole grid (``include_constant``) and
    ``n_rings + 1`` radial hat functions (a piecewise-linear partition of
    unity in radius, nodes at radius quantiles around the logmass-weighted
    centre, so equal pixel counts between nodes). Each direction is scaled by
    the parameter's prior scale (half the central 68% interval), so the slice
    width is in prior-scale units for every pattern.

    Parameters
    ----------
    model : JaxSceneModel
    params : sequence of str, optional
        Default: all free spatial parameters.
    n_rings : int, optional
        Default 3 (4 hats: core, two intermediate, outskirts).
    include_constant : bool, optional
    center : (y, x), optional
        Default: logmass-weighted centre (grid centre without logmass).

    Returns
    -------
    dict
        ``labels`` (list of str) and ``patterns`` (``(n_patterns, ndim)``
        float32, physical units), as accepted by
        ``run_jax_nuts(slice_moves=...)``.
    """
    layout = model.layout
    n_y, n_x = layout.grid_shape
    fields = radial_pattern_fields(model, n_rings=n_rings,
                                   include_constant=include_constant,
                                   center=center)
    scales = layout.prior_scales()
    names = params if params is not None else [
        n for n in layout.spatial_names if n in model.theta_index]
    labels, patterns = [], []
    for name in names:
        if name not in model.theta_index or not layout.spec(name).spatial:
            raise ValueError(f"make_slice_patterns: '{name}' is not a free "
                             "spatial parameter")
        index = model.theta_index[name]
        shape = layout.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        for c in range(n_comp):
            for tag, h in fields:
                field = np.zeros((n_y, n_x, n_comp))
                field[..., c] = h
                b = np.zeros(model.ndim)
                b[index] = field.reshape(-1)
                patterns.append(b * scales)
                labels.append(f"{name}{'' if n_comp == 1 else f'_{c}'}:{tag}")
    return {"labels": labels,
            "patterns": np.asarray(patterns, dtype=np.float32).reshape(-1, model.ndim)}


def _physical_move_box(bounds):
    """Box for moves in physical coordinates: a hair inside the prior bounds
    (endpoints have no finite bijection coordinate); restricting every move
    to this box keeps it exact."""
    dtype = _float_dtype()
    lo_b, hi_b = bounds
    fin_lo, fin_hi = np.isfinite(lo_b), np.isfinite(hi_b)
    width = np.where(fin_lo & fin_hi, np.where(fin_lo & fin_hi, hi_b - lo_b, 0.0),
                     np.where(fin_lo, np.maximum(np.abs(np.where(fin_lo, lo_b, 0.0)), 1.0),
                              np.where(fin_hi, np.maximum(np.abs(np.where(fin_hi, hi_b, 0.0)), 1.0),
                                       0.0)))
    lo_m = jnp.asarray(np.where(fin_lo, lo_b + 1e-6 * width, -np.inf), dtype=dtype)
    hi_m = jnp.asarray(np.where(fin_hi, hi_b - 1e-6 * width, np.inf), dtype=dtype)
    return lo_m, hi_m


def _tempered_log_posterior(log_posterior_fn, beta):
    """``log_prior + beta * log_likelihood`` in sampling and physical
    coordinates, keeping the attributes ``run_jax_nuts`` reads."""
    base = log_posterior_fn
    phys = base.physical

    def tempered(u):
        if hasattr(base, "log_prior_and_likelihood"):
            a, v = base.log_prior_and_likelihood(u)
            return a + beta * v
        return base.log_prior(u) + beta * base.log_likelihood(u)

    def tempered_physical(theta):
        return phys.log_prior(theta) + beta * phys.log_likelihood(theta)

    for name in ("bounds", "log_prior", "log_likelihood", "lnp_offset"):
        if hasattr(phys, name):
            setattr(tempered_physical, name, getattr(phys, name))
    for name in ("log_prior", "log_likelihood", "lnp_offset", "chi2_ref",
                 "u_ref", "coarse_blocks"):
        if hasattr(base, name):
            setattr(tempered, name, getattr(base, name))
    tempered.physical = tempered_physical
    tempered.beta = beta
    return tempered


def _slice_line_update(key, theta, b, log_density, lo, hi, w, m, max_shrink=60):
    """One 1-D slice update of ``theta`` along ``b`` (Neal 2003).

    Randomized stepping-out (at most ``m`` steps of width ``w``) and
    shrinkage, on the line ``theta + a b`` restricted to the box
    ``[lo, hi]``. The feasible set along the line is the same interval from
    every point on it, so the update is reversible with respect to
    ``exp(log_density)`` restricted to the box; if ``theta`` is outside the
    box in a moved coordinate the update does nothing. Pure JAX.

    Returns ``(theta_new, a)``.
    """
    dens = lambda th: (log_density(th), ())
    theta_new, a, _ = _slice_line_core(key, theta, b, dens, dens(theta), lo, hi, w, m,
                                       max_shrink)
    return theta_new, a


def _slice_line_core(key, theta, b, density, current, lo, hi, w, m, max_shrink=60,
                     count=False):
    """:func:`_slice_line_update` with ``density(theta) -> (log density, aux)``
    and ``current``, its value at ``theta``. Returns ``(theta_new, a,
    density at theta_new)``: the value of the accepted evaluation, so a
    sequence of lines evaluates each accepted point only once. ``count``:
    also the number of density evaluations of the line (stepping out and
    shrinkage)."""
    dtype = theta.dtype
    inf = jnp.asarray(jnp.inf, dtype)
    pos, neg = b > 0, b < 0
    safe_b = jnp.where(pos | neg, b, 1.0)
    lo_r = (lo - theta) / safe_b
    hi_r = (hi - theta) / safe_b
    a_lo = jnp.max(jnp.where(pos, lo_r, jnp.where(neg, hi_r, -inf)))
    a_hi = jnp.min(jnp.where(pos, hi_r, jnp.where(neg, lo_r, inf)))
    feasible = (a_lo < 0) & (a_hi > 0)

    def f(a):
        inside = (a > a_lo) & (a < a_hi)
        val, aux = density(theta + jnp.clip(a, a_lo, a_hi) * b)
        return jnp.where(inside & jnp.isfinite(val), val, -inf), aux

    k_e, k_u, k_j, k_s = jax.random.split(key, 4)
    logy = current[0] - jax.random.exponential(k_e, dtype=dtype)
    left = -w * jax.random.uniform(k_u, dtype=dtype)
    right = left + w
    n_left = jnp.floor(m * jax.random.uniform(k_j)).astype(jnp.int32)
    n_right = m - 1 - n_left

    def out_cond(s):
        _, n, fx = s
        return (n > 0) & (fx > logy)

    left, n_left_end, _ = jax.lax.while_loop(
        out_cond, lambda s: (s[0] - w, s[1] - 1, f(s[0] - w)[0]),
        (left, n_left, f(left)[0]))
    right, n_right_end, _ = jax.lax.while_loop(
        out_cond, lambda s: (s[0] + w, s[1] - 1, f(s[0] + w)[0]),
        (right, n_right, f(right)[0]))
    left = jnp.maximum(left, a_lo)
    right = jnp.minimum(right, a_hi)

    def draw(k, lo_a, hi_a):
        return jax.random.uniform(k, dtype=dtype, minval=lo_a, maxval=hi_a)

    k0, k_s = jax.random.split(k_s)
    a0 = draw(k0, left, right)

    def sh_cond(s):
        _, _, _, fa, _, _, n = s
        return (fa <= logy) & (n < max_shrink)

    def sh_body(s):
        lo_a, hi_a, a, _, _, k, n = s
        lo_a = jnp.where(a < 0, a, lo_a)
        hi_a = jnp.where(a < 0, hi_a, a)
        k, k1 = jax.random.split(k)
        a = draw(k1, lo_a, hi_a)
        fa, aux = f(a)
        return lo_a, hi_a, a, fa, aux, k, n + 1

    fa0, aux0 = f(a0)
    _, _, a, fa, aux, _, n_shrink = jax.lax.while_loop(
        sh_cond, sh_body, (left, right, a0, fa0, aux0, k_s, jnp.zeros((), jnp.int32)))
    take = feasible & (fa > logy)
    a = jnp.where(take, a, jnp.zeros((), dtype))
    new = jax.tree_util.tree_map(lambda x, y: jnp.where(take, x, y), (fa, aux), current)
    if count:
        # f(left), f(right), f(a0), the stepping-out steps and the shrinkage steps
        n_eval = 3 + (n_left - n_left_end) + (n_right - n_right_end) + n_shrink
        return theta + a * b, a, new, n_eval.astype(jnp.int32)
    return theta + a * b, a, new


def _slice_sweep(key, theta, patterns, n_per_sweep, log_density, lo, hi, w, m,
                 has_aux=False, count=False):
    """Slice updates along ``n_per_sweep`` patterns drawn without replacement.

    The density is evaluated once at the start; each line then starts from the
    previous line's accepted value. ``has_aux``: ``log_density`` returns
    ``(value, aux)`` and the result gains ``(value, aux)`` at the end state.
    ``count``: the result gains, last, the sweep's number of density
    evaluations (the initial one included).
    """
    dens = log_density if has_aux else (lambda th: (log_density(th), ()))
    k_sel, k_moves = jax.random.split(key)
    idx = jax.random.choice(k_sel, patterns.shape[0], (n_per_sweep,),
                            replace=False)

    def body(c, xs):
        th, cur = c
        j, k = xs
        if count:
            th, a, cur, ne = _slice_line_core(k, th, patterns[j], dens, cur, lo, hi, w, m,
                                              count=True)
            return (th, cur), (a, ne)
        th, a, cur = _slice_line_core(k, th, patterns[j], dens, cur, lo, hi, w, m)
        return (th, cur), a

    (theta, cur), a = jax.lax.scan(body, (theta, dens(theta)),
                                   (idx, jax.random.split(k_moves, n_per_sweep)))
    if count:
        a, ne = a
    out = (theta, a, idx, cur) if has_aux else (theta, a, idx)
    return out + (1 + jnp.sum(ne),) if count else out


def _to_numpy_tree(tree):
    """Copy a dict of arrays/values with device arrays turned into NumPy."""
    if tree is None:
        return None
    return {k: (np.asarray(v) if isinstance(v, jax.Array) else v)
            for k, v in dict(tree).items()}


def _resolve_resume_coarse(warmup_result, coarse_correction):
    """Reuse / validate the coarse correction stored with a warmup."""
    if "coarse_correction" not in warmup_result:
        return coarse_correction
    stored = warmup_result.get("coarse_correction")
    if coarse_correction is not None:
        same = (stored is not None
                and int(stored["patch"]) == int(coarse_correction["patch"])
                and np.array_equal(np.asarray(stored["S"]),
                                   np.asarray(coarse_correction["S"])))
        if not same:
            raise ValueError(
                "run_jax_nuts: coarse_correction differs from the one used in "
                "warmup; resume must use the identical sampling transform "
                "(pass None to reuse the stored one)")
    return stored


def _resolve_resume_transforms(warmup_result, whiten_gmrf, mass_chol,
                               shared_coupling):
    """Reuse / validate the sampling-space transform stored with a warmup.

    A warmup state is only meaningful in the coordinates it was adapted in.
    Arguments left as None are taken from the warmup; supplied ones must match
    it exactly. Warmups from before the transform was recorded (no
    ``"mass_chol"`` key) are passed through unchecked, as before.
    """
    if "mass_chol" not in warmup_result:
        return whiten_gmrf, mass_chol, shared_coupling

    def mismatch(name):
        raise ValueError(
            f"run_jax_nuts: {name} differs from the one used in warmup; "
            "resume must use the identical sampling transform (pass None to "
            "reuse the stored one)")

    stored_w = dict(warmup_result.get("whiten_gmrf") or {})
    if whiten_gmrf:
        if dict(whiten_gmrf) != stored_w:
            mismatch("whiten_gmrf")
    whiten_gmrf = stored_w or None

    stored_m = warmup_result.get("mass_chol")
    if mass_chol is not None:
        if stored_m is None or not np.array_equal(
                np.asarray(mass_chol, dtype=np.float32),
                np.asarray(stored_m, dtype=np.float32)):
            mismatch("mass_chol")
    mass_chol = stored_m

    stored_c = warmup_result.get("shared_coupling")
    if shared_coupling is not None:
        same = stored_c is not None and all(
            np.array_equal(np.asarray(shared_coupling[k]),
                           np.asarray(stored_c[k]))
            for k in ("K", "L_S", "shared_indices"))
        same = same and ([tuple(x) for x in shared_coupling["block_param_layout"]]
                         == [tuple(x) for x in stored_c["block_param_layout"]])
        if not same:
            mismatch("shared_coupling")
    shared_coupling = stored_c
    return whiten_gmrf, mass_chol, shared_coupling


def _print_assessment_summary(a, seconds, max_tree_depth=10):
    """One or two lines from assess_inverse_mass_matrix for verbose=1."""
    cond = a["cond"]
    traj = a["trajectory_steps"]
    depth = a["implied_max_tree_depth"]
    line = f"[3/3] Geometry checked ({seconds / 60:.1f} min): condition number "
    line += (f">= {cond:.0f}" if np.isfinite(cond) else "undefined")
    if depth is not None and np.all(np.isfinite(traj)):
        line += (f"; expected ~{traj[0]:.0f}-{traj[1]:.0f} leapfrog steps per "
                 f"iteration -> max_tree_depth >= {depth}")
        line += (f" (the default {max_tree_depth} is enough)" if depth <= max_tree_depth
                 else f": pass max_tree_depth={depth} to run_jax_nuts")
    print(line)
    if a["indefinite"]:
        print("      WARNING: negative curvature at the reference: it is not a mode "
              "of the sampler density. Rerun with a larger "
              "reference_kwargs['maxiter'] before sampling.")
    elif np.isfinite(cond) and cond > 1000:
        print(f"      WARNING: condition number {cond:.0f} (about 100 is good): "
              "expect long trajectories. Rerun with verbose=2 to see the "
              "stiffest and softest directions.")


def prepare_sampling(observations, model, sps, map_result,
                     spatial_priors=None, patch=5, n_reference_chains=0,
                     assess=True, reference_kwargs=None, gn_kwargs=None,
                     verbose=None):
    """Build the NUTS preconditioner from a MAP result, up to warmup.

    Run the MAP first (:func:`run_multistart_optimize`) and inspect it; this
    then does, in order:

    1. The Jacobian-adjusted reference (``run_jax_optimize(..., jacobian=True)``
       started from the best optimum): the mode in the sampler's coordinates.
       It is interior even when the MAP puts parameters on their bounds, and
       the geometry there is clean. ``model.theta`` is left at this point,
       which is where :func:`run_jax_nuts` centres.
    2. The per-pixel blocks ``mass_chol``
       (:func:`estimate_gn_block_diag_imm_fast`) and the coarse-grid
       correction T (:func:`estimate_coarse_correction`), both at the
       reference.
    3. Optionally :func:`assess_inverse_mass_matrix`: Lanczos condition number
       of the preconditioned curvature (~100 is good).

    It also lists the chains to start (``chain_starts``): one from each
    distinct optimum, plus ``n_reference_chains`` at the reference with
    jitter. Chains started in different places can settle in different
    posterior regions that NUTS does not cross between; the warmup traces
    (:func:`spased.fitting.diagnostics.compare_chains`) show which optima lead
    to the same region. One long chain per region is then enough (drift,
    split R-hat and ESS are checked per chain); a second chain in a region
    adds a check that the first is not stuck.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        As for :func:`run_jax_nuts`.
    map_result : dict
        The output of :func:`run_multistart_optimize` (recommended), or of a
        single :func:`run_jax_optimize`.
    patch : int, optional
        Coarse patch size in pixels. Default 5.
    n_reference_chains : int, optional
        Extra chains started at the reference plus ``N(0, I)`` jitter in
        sampling coordinates. Default 0 (the optima find the regions; in the
        fit that set this default, reference chains never reached a region
        the optimum chains missed). Use 1 when there is only one distinct
        optimum and you want a second chain.
    assess : bool, optional
        Run :func:`assess_inverse_mass_matrix`. Default True.
    reference_kwargs, gn_kwargs : dict, optional
        Extra arguments for the reference optimization (defaults
        ``tol=1e-12, gtol=1e-4, maxiter=5000, maxcor=50, n_recenter=2``) and
        for :func:`estimate_gn_block_diag_imm_fast`.
    verbose : int or bool, optional
        0: silent; 1 (default): one line per stage (the reference lnP;
        warnings only if the preconditioner shows problems; the condition
        number, expected trajectory length and the ``max_tree_depth`` it
        needs); 2 or ``"debug"``: the full output of each step.

    Returns
    -------
    prep : dict
        ``reference`` (the reference optimization result), ``mass_chol``,
        ``gn_info``, ``coarse_correction``, ``assessment`` (or None) and
        ``chain_starts``: a list of dicts, each with a ``label`` and the
        :func:`run_jax_nuts` keyword arguments for that chain
        (``init_jitter`` or ``init_theta``, and ``rng_seed``).
    """
    if "results" in map_result:                       # run_multistart_optimize
        theta_best = np.asarray(map_result["best"]["theta_map"], dtype=np.float64)
        optima = [(f"optimum {e['optimum']} ({e['label']})", e["theta_map"])
                  for e in map_result["distinct"]]
    else:                                             # run_jax_optimize
        theta_best = np.asarray(map_result["theta_map"], dtype=np.float64)
        optima = [("MAP", theta_best)]
    reference_kwargs = {"tol": 1e-12, "gtol": 1e-4, "maxiter": 5000, "maxcor": 50,
                        "n_recenter": 2, **(reference_kwargs or {})}
    lvl = verbosity(verbose, model)
    full = lvl >= 2
    t0 = time.time()
    if full:
        print("[prepare_sampling] 1/3 Jacobian-adjusted reference from the best optimum")
    model.set_parameters(theta_best)
    ref, t_ref = run_jax_optimize(observations, model, sps,
                                  spatial_priors=spatial_priors, jacobian=True,
                                  verbose=full, **reference_kwargs)
    model.set_parameters(ref["theta_map"])
    if lvl == 1:
        print(f"[1/3] Reference point: lnP = {ref['physical_log_posterior']:.1f} "
              f"({t_ref / 60:.1f} min)")
    if full:
        print("[prepare_sampling] 2/3 mass_chol and coarse correction at the reference")
    t1 = time.time()
    mass_chol, _, gn_info = estimate_gn_block_diag_imm_fast(
        observations, model, sps, u_map=ref["u_map"],
        spatial_priors=spatial_priors, verbose=full, **(gn_kwargs or {}))
    coarse = estimate_coarse_correction(
        observations, model, sps, mass_chol=mass_chol,
        spatial_priors=spatial_priors, u_ref=ref["u_map"], patch=patch,
        verbose=full)
    if lvl == 1:
        print(f"[2/3] Preconditioner built: per-pixel blocks and coarse "
              f"correction ({(time.time() - t1) / 60:.1f} min)")
        n_pix = mass_chol.shape[0]
        if gn_info["n_jittered"] > 0.01 * n_pix:
            print(f"      WARNING: {gn_info['n_jittered']} of {n_pix} pixel blocks "
                  "were not positive definite and needed jitter: the reference may "
                  "not be converged (rerun with a larger reference_kwargs['maxiter']).")
        if coarse["n_negative"]:
            print(f"      WARNING: {coarse['n_negative']} negative coarse-curvature "
                  "eigenvalues: the reference is not a clean optimum of the sampler "
                  "density; rerun with a larger reference_kwargs['maxiter'].")
    assessment = None
    if assess:
        if full:
            print("[prepare_sampling] 3/3 preconditioned geometry")
        t2 = time.time()
        assessment = assess_inverse_mass_matrix(
            observations, model, sps, u_map=ref["u_map"],
            spatial_priors=spatial_priors, mass_chol=mass_chol,
            coarse_correction=coarse, verbose=full)
        if lvl == 1:
            _print_assessment_summary(assessment, time.time() - t2)
    model.set_parameters(ref["theta_map"])

    chain_starts = [{"label": label, "init_theta": np.asarray(theta, dtype=np.float64),
                     "rng_seed": 101 + k} for k, (label, theta) in enumerate(optima)]
    chain_starts += [{"label": f"reference + jitter {k + 1}", "init_jitter": 1.0,
                      "rng_seed": k + 1} for k in range(int(n_reference_chains))]
    if full:
        print(f"[prepare_sampling] done in {(time.time() - t0) / 60:.1f} min. "
              f"Reference physical lnP {ref['physical_log_posterior']:.1f}; "
              f"{len(chain_starts)} chain starts:")
        for c in chain_starts:
            print(f"    {c['label']}")
    elif lvl == 1:
        print(f"Done in {(time.time() - t0) / 60:.1f} min; {len(chain_starts)} "
              f"chain start{'s' if len(chain_starts) != 1 else ''} in "
              "prep['chain_starts'].")
    return {"reference": ref, "mass_chol": mass_chol, "gn_info": gn_info,
            "coarse_correction": coarse, "assessment": assessment,
            "chain_starts": chain_starts}


def _fmt_duration(seconds):
    if seconds < 120:
        return f"{seconds:.0f} s"
    if seconds < 7200:
        return f"{seconds / 60:.1f} min"
    return f"{seconds / 3600:.1f} h"


def _print_warmup_summary(warmup_info, step_size, seconds, max_tree_depth, n_last=100):
    """One or two lines summarising a warmup, for verbose=1."""
    inner = warmup_info.info if hasattr(warmup_info, "info") else warmup_info
    try:
        acc = np.asarray(inner.acceptance_rate)
        div = np.asarray(inner.is_divergent)
        steps = np.asarray(inner.num_integration_steps)
    except (AttributeError, TypeError):
        print(f"Warmup done in {_fmt_duration(seconds)}: step size {step_size:.3g}")
        return
    k = min(n_last, len(acc))
    print(f"Warmup done in {_fmt_duration(seconds)}: step size {step_size:.3g}; "
          f"last {k} iterations: acceptance {float(acc[-k:].mean()):.2f}, "
          f"{float(steps[-k:].mean()):.0f} leapfrog steps on average; "
          f"{int(div.sum())} divergences ({int(div[-k:].sum())} in the last {k})")
    saturated = float(np.mean(steps[-k:] >= 2 ** max_tree_depth - 1))
    if saturated > 0.2:
        print(f"  WARNING: {100 * saturated:.0f}% of the last {k} iterations hit "
              f"max_tree_depth={max_tree_depth}: check the geometry "
              "(prepare_sampling(..., verbose=2)).")


def run_jax_nuts(observations, model, sps,
                 spatial_priors=None,
                 num_warmup=1000,
                 num_samples=1000,
                 initial_step_size=0.01,
                 max_tree_depth=10,
                 target_acceptance=0.80,
                 is_mass_matrix_diagonal=True,
                 initial_inverse_mass_matrix=None,
                 whiten_gmrf=None,
                 mass_chol=None,
                 shared_coupling=None,
                 coarse_correction=None,
                 adapt_imm_with_mass_chol=False,
                 center_at_init=True,
                 init_theta=None,
                 init_jitter=0.0,
                 slice_moves="auto",
                 slice_every=1,
                 slice_patterns_per_sweep=5,
                 slice_width=0.1,
                 slice_max_steps=8,
                 transport_moves=None,
                 transport_every=1,
                 transport_per_sweep=2,
                 transport_lattice=8,
                 transport_step_range=(0.02, 0.5),
                 beta=None,
                 record_log_likelihood=False,
                 rng_seed=0,
                 verbose=None,
                 warmup_only=False,
                 warmup_trace_every=1,
                 warmup_result=None,
                 continue_from=None,
                 **kwargs):
    """Run BlackJAX NUTS sampling on the JAX scene model.

    Performs window adaptation (step size + diagonal mass matrix) during
    warmup, then runs production sampling with fixed tuning parameters.
    Sampling is performed in unconstrained space (via sigmoid/exp
    bijections); returned samples are in physical parameter space.

    Parameters
    ----------
    observations : list of ImageObservation
        The image observations to fit.

    model : JaxSceneModel
        The JAX-differentiable 2D scene model.

    sps : SpectralModel or JaxSpeculatorBasis
        JAX spectral source.

    spatial_priors : SpatialPriorSet or list, optional
        Spatial priors to include in the log-posterior. If a list is
        provided, it will be wrapped in a ``SpatialPriorSet``.

    num_warmup : int, optional
        Number of warmup (adaptation) steps. Default: 1000. With the
        recommended preconditioner (``mass_chol`` + ``coarse_correction``)
        warmup adapts only the step size, but it is also the time the chain
        needs to settle from its start: in the fit that set this default,
        prior-dominated outskirt parameters took more than 750 iterations to
        relax from the reference. Ignored with ``continue_from`` /
        ``warmup_result``.

    num_samples : int, optional
        Number of production samples to draw. Default: 1000.

    initial_step_size : float, optional
        Initial NUTS step size. Adapted during warmup. Default: 0.01.

    max_tree_depth : int, optional
        Maximum tree depth for NUTS. Default: 10.

    target_acceptance : float, optional
        Target acceptance probability for dual averaging. Default: 0.80.

    is_mass_matrix_diagonal : bool, optional
        If True (default), adapt a diagonal mass matrix. If False, adapt a
        dense mass matrix — useful when posterior dimensions are strongly
        correlated, but requires substantially more warmup steps to
        estimate well (rule of thumb: ``num_warmup >~ 3 * ndim``).

    initial_inverse_mass_matrix : ndarray of shape ``(ndim,)``, optional
        If provided, skips BlackJAX window adaptation entirely and uses this
        IMM as fixed. Step size is still adapted via Robbins-Monro updates
        on the log step size during ``num_warmup`` steps. Typical use:
        precompute via :py:func:`estimate_diag_inverse_mass_matrix` from a
        MAP estimate, then pass here to skip the slow mass-matrix learning
        phase of warmup.

    shared_coupling : dict, optional
        **Experimental.** ``info["shared_coupling"]`` from
        :func:`estimate_gn_block_diag_imm_fast` with
        ``shared_coupling=True`` (requires ``mass_chol``; not combinable with
        ``whiten_gmrf``). Extends the block transform to the shared
        parameters and their coupling to every pixel. Compare ESS/s against
        a run without it; it improves the curvature model's shared
        directions but guarantees nothing about the full geometry.

    coarse_correction : dict, optional
        From :func:`estimate_coarse_correction` (built with the same
        ``mass_chol`` at the same reference, ``model.theta``). Adds the
        coarse-grid correction ``T`` in front of ``mass_chol``, giving the
        smooth, spatially extended directions that per-pixel blocks miss
        (PSF-coupled stiff modes, GMRF-held soft modes in faint regions) unit
        curvature. In the fit that motivated it, it cut the condition number
        at the reference from >= 3.8e3 to ~120 and ended tree-depth
        saturation. The sampler IMM defaults to identity with it. Stored in
        ``warmup_result`` and reused / validated on resume.

    adapt_imm_with_mass_chol : bool, optional
        Only relevant when ``mass_chol`` is supplied. By default (False), a
        ``mass_chol`` run uses an identity sampler IMM with step-size-only
        adaptation, since the block reparam already encodes the per-pixel
        metric. Set True to instead run full window adaptation *on top of*
        the block reparam, learning a diagonal IMM in the reparameterized
        sampling space. This mops up residual per-axis scaling the per-pixel
        blocks miss — notably, it gives wide/flat directions a large diagonal
        IMM (≈ their marginal variance), enlarging NUTS steps along them.
        Requires a roughly stationary warmup to estimate variances well; if
        the chain is still relaxing from the start point, pre-relax first.
        Default: False.

    center_at_init : bool, optional
        If True (default), recenter the sampling space and the likelihood on
        the model's current ``theta`` (set it to the MAP first!). The
        posterior is unchanged, but leapfrog positions become O(posterior
        width) instead of O(|u_map|) and the data term is evaluated in
        delta-chi2 form — both critical for float32 sampling (see
        ``JaxSceneModel.build_log_posterior_fn``). The reference point is
        stored in the result as ``"u_ref"`` and reused automatically when
        resuming from ``warmup_result``. Note: ``result["log_posterior"]``
        is then relative to the reference; the dropped constant is returned
        as ``result["lnp_offset"]``.

    init_theta : ndarray of shape ``(ndim,)``, optional
        Start the chain at these physical parameters instead of at the
        reference. The reference (``model.theta``: centering, and the point
        ``mass_chol`` / ``coarse_correction`` were built at) is unchanged, so
        several chains can share one preconditioner while starting from
        different optima (see :func:`run_multistart_optimize`). Ignored when
        resuming.

    init_jitter : float, optional
        **Experimental.** Start the chain at ``z_ref + init_jitter * xi``,
        ``xi ~ N(0, I)``, in the sampling coordinates instead of exactly at
        the reference. With ``mass_chol`` (+ ``coarse_correction``) those
        coordinates are roughly whitened at the reference, so 1.0 is about a
        draw from the local Laplace approximation; it can skip the slow
        transit away from an over-smooth MAP. The reference (centering) is
        unchanged. Ignored when resuming. Default 0 (start at the reference).

    slice_moves : "auto", True, None, dict or ndarray, optional
        Interleave collective slice moves with NUTS: after
        every ``slice_every``-th iteration, ``slice_patterns_per_sweep``
        directions drawn at random (without replacement) from a fixed set get
        one 1-D slice update each (Neal 2003: randomized stepping-out with
        ``slice_max_steps`` steps of ``slice_width``, then shrinkage), on the
        **physical** posterior along the straight line ``theta + a b``,
        restricted to the prior box. Each update leaves the posterior
        invariant, so the combined chain is exact. They move whole smooth
        patterns at once (e.g. the age of the outskirts), which NUTS in the
        bounded coordinates does slowly, and they do not see the bijection's
        Jacobian. ``True`` uses :func:`make_slice_patterns(model)
        <make_slice_patterns>` (a constant shift and radial ramps per spatial
        parameter, in prior-scale units); a dict from it or an
        ``(n_patterns, ndim)`` array (physical units) gives your own,
        e.g. coupled age-dust-mass directions. Cost per sweep: roughly
        ``slice_patterns_per_sweep * (4-12)`` forward evaluations (about half
        a gradient each) plus one gradient. Applied during step-size-only
        warmup and production (not inside BlackJAX window adaptation).
        Default ``"auto"``: on (the default patterns) when the model has free
        spatial parameters; ``None``/``False`` turns them off. In matched
        comparisons on a 69x69, 5-parameter fit they roughly doubled ESS per
        hour of the slowest regional summaries for 7-18% extra time per
        iteration. They do not move chains between well-separated posterior
        regions.

    slice_every, slice_patterns_per_sweep, slice_width, slice_max_steps :
        Slice-move settings, see ``slice_moves``. Defaults 1, 5, 0.1 (in the
        pattern's units; prior scales for the default patterns) and 8.

    transport_moves : dict, optional
        Experimental. Ridge-transport moves from
        :func:`~spased.dev.jax_transport.make_transport_moves`: after every
        ``transport_every``-th iteration, ``transport_per_sweep`` moves drawn
        at random each make one Gibbs step on a random lattice along their
        orbit (``transport_lattice`` points on each side, spacing log-uniform
        in ``transport_step_range``, drive units = prior scales), in physical
        coordinates on the physical (tempered) density restricted to the
        prior box. Exact (each step leaves the target invariant); can jump
        across barriers along a ridge. Cost per move: ``2 *
        transport_lattice + 1`` forward evaluations. Applied where slice
        moves are (step-size-only warmup and production).

    beta : float, optional
        Experimental. Sample the tempered target ``prior * likelihood**beta``
        (same coordinates, transforms and moves). Default: 1, or the value
        stored in ``warmup_result``. ``result["log_posterior"]`` is then the
        tempered density.

    record_log_likelihood : bool, optional
        Also store ``result["log_likelihood"]`` per draw (relative to the
        reference; one extra forward evaluation per iteration), e.g. for
        ``jax_transport.heat_capacity``. Default False.

    rng_seed : int, optional
        Random seed. Default: 0.

    verbose : int or bool, optional
        0: silent; 1 (default): progress bars and a one- or two-line summary
        after warmup and after sampling (step size, acceptance, leapfrog
        steps, divergences, wall time); 2 or ``"debug"``: also the setup
        (transforms, slice patterns), the mass-matrix statistics and the
        slice-move statistics.

    warmup_only : bool, optional
        If True, run only the warmup and return the tuned sampler parameters,
        the final warmup state and the warmup trace; pass the result as
        ``warmup_result=`` to sample. Look at the trace first: it shows
        whether the chain has settled and which posterior region it is in
        (e.g. ``compare_chains([w["trace"][-300:] for w in warmups], model)``).
        The result holds no functions or device-only objects, so it can be
        pickled. Default: False.

    warmup_trace_every : int, optional
        With ``warmup_only``, keep every n-th warmup position (physical units)
        as ``result["trace"]``, with ``trace_log_posterior`` and
        ``trace_iteration``. 0 or None keeps none. Default 1 (about
        ``num_warmup * ndim * 4`` bytes of host memory).

    warmup_result : dict, optional
        Output from a previous warmup-only run. If provided, warmup is
        skipped and production starts from this tuned state.

    continue_from : dict, optional
        ``result["continue_from"]`` of a previous production run: extends
        that chain (same position, step size, inverse mass matrix, reference
        and transforms, fresh random numbers) with ``num_samples`` more draws
        and no new warmup. Use it to run a chain in chunks and save after
        each one (the dict holds only NumPy arrays and plain values, so it
        can be pickled), or to extend a short chain once you know it is
        worth it. Transform arguments may be left as None (the stored ones
        are used); supplied ones must match. Not combinable with
        ``warmup_result``.

    Returns
    -------
    result : dict
        Dictionary with keys:

        - ``"samples"`` : ndarray of shape ``(num_samples, ndim)``
          in physical (constrained) parameter space
        - ``"log_posterior"`` : ndarray of shape ``(num_samples,)``
          (relative to the centering reference when ``center_at_init``;
          add ``result["lnp_offset"]`` to recover absolute values)
        - ``"step_size"`` : float, adapted step size
        - ``"inverse_mass_matrix"`` : ndarray of shape ``(ndim,)``
        - ``"acceptance_rate"`` : ndarray of shape ``(num_samples,)``
        - ``"num_steps"`` : ndarray of shape ``(num_samples,)``
        - ``"divergences"`` : ndarray of shape ``(num_samples,)``
        - ``"continue_from"`` : dict to pass back as ``continue_from=`` to
          extend this chain; its ``"n_draws"`` counts the production draws
          made so far over all continuations

    duration : float
        Wall time in seconds.
    """
    lvl = verbosity(verbose, model)
    # Wrap list of priors in a SpatialPriorSet if needed
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    n_draws_before = 0
    if continue_from is not None:
        if warmup_result is not None:
            raise ValueError("run_jax_nuts: pass either warmup_result or "
                             "continue_from, not both")
        warmup_result = continue_from
        n_draws_before = int(continue_from.get("n_draws", 0))

    # Resolve the centering reference. When resuming from a warmup_result,
    # the original reference MUST be reused (the warmup state lives in those
    # coordinates); otherwise center on the model's current theta.
    if warmup_result is not None:
        u_ref = warmup_result.get("u_ref", None)
        whiten_gmrf, mass_chol, shared_coupling = _resolve_resume_transforms(
            warmup_result, whiten_gmrf, mass_chol, shared_coupling)
        coarse_correction = _resolve_resume_coarse(warmup_result,
                                                   coarse_correction)
    elif center_at_init:
        u_ref = "init"
    else:
        u_ref = None

    # Build the log-posterior (in sampling space, possibly with whitening,
    # per-pixel block-IMM reparameterization, and centering) and bijections.
    log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors,
        whiten_gmrf=whiten_gmrf, mass_chol=mass_chol,
        shared_coupling=shared_coupling, coarse_correction=coarse_correction,
        u_ref=u_ref)
    if beta is None:
        beta = (float(warmup_result.get("beta", 1.0))
                if warmup_result is not None else 1.0)
    elif (warmup_result is not None and "beta" in warmup_result
          and not np.isclose(float(beta), float(warmup_result["beta"]))
          and lvl >= 1):
        print(f"  Note: resuming a beta = {float(warmup_result['beta']):g} state "
              f"at beta = {float(beta):g}")
    beta = float(beta)
    if beta != 1.0:
        log_posterior_fn = _tempered_log_posterior(log_posterior_fn, beta)
        if lvl >= 1:
            print(f"Tempered target: prior x likelihood^{beta:g}")
    u_ref = getattr(log_posterior_fn, "u_ref", None)
    lnp_offset = float(getattr(log_posterior_fn, "lnp_offset", 0.0))
    has_reparam = (bool(whiten_gmrf) or (mass_chol is not None)
                   or (coarse_correction is not None) or (u_ref is not None))
    if has_reparam and lvl >= 2:
        bits = []
        if whiten_gmrf:
            bits.append(f"GMRF whitening on {list(whiten_gmrf)}")
        if mass_chol is not None:
            bits.append(f"per-pixel block-IMM transform "
                        f"({mass_chol.shape[0]} blocks of "
                        f"{mass_chol.shape[1]}x{mass_chol.shape[2]})")
        if shared_coupling is not None:
            kind = ("shared-spatial coupling, experimental"
                    if np.any(np.asarray(shared_coupling["K"]))
                    else "dense shared block")
            bits.append(f"{kind} "
                        f"({len(shared_coupling['shared_indices'])} shared "
                        f"params)")
        if coarse_correction is not None:
            bits.append(f"coarse-grid correction ({int(coarse_correction['patch'])}"
                        f"x{int(coarse_correction['patch'])} patches, "
                        f"{np.asarray(coarse_correction['S']).shape[0]} "
                        f"coarse unknowns)")
        if u_ref is not None:
            bits.append(f"centered at reference (lnp offset "
                        f"{lnp_offset:+.4e})")
        print("Reparameterization: " + "; ".join(bits))
        if ((mass_chol is not None or coarse_correction is not None)
                and initial_inverse_mass_matrix is None
                and (not is_mass_matrix_diagonal or num_warmup > 0)):
            print("  (the transform absorbs the IMM; sampler IMM stays "
                  "identity unless overridden)")

    ndim = model.ndim
    if lvl >= 2:
        if continue_from is not None:
            print(f"JAX NUTS: {ndim} free parameters, continuing a chain "
                  f"({n_draws_before} draws so far) for {num_samples} samples")
        else:
            print(f"JAX NUTS: {ndim} free parameters, "
                  f"{num_warmup if warmup_result is None else 0} warmup + "
                  f"{num_samples} samples")

    # Initialize: map the start (default: the reference) to sampling space
    start_theta = model.theta if init_theta is None else init_theta
    if init_theta is not None and np.shape(init_theta) != (ndim,):
        raise ValueError(f"init_theta must have shape ({ndim},)")
    initial_position = unconstrain_fn(
        jnp.array(start_theta, dtype=_float_dtype()))
    if init_theta is not None and lvl >= 2 and warmup_result is None:
        print("  Starting from init_theta (reference and transforms unchanged)")

    # Physical-coordinate moves (slice, transport) share the box and density.
    physical_fn = log_posterior_fn.physical
    lo_m, hi_m = _physical_move_box(physical_fn.bounds)

    def _match(tree, ref):
        return jax.tree_util.tree_map(
            lambda x, r: jax.lax.convert_element_type(x, r.dtype), tree, ref)

    # ---- Ridge-transport moves (experimental) ----
    transport_update = None
    transport_labels = []
    n_tr_sweep = 0
    if transport_moves is not None:
        from ..dev.jax_transport import TRANSPORT_ARRAYS, transport_lattice_update
        T_j = {k: jnp.asarray(transport_moves[k]) for k in TRANSPORT_ARRAYS}
        T_j["scale"] = T_j["scale"].astype(_float_dtype())
        n_moves = int(np.asarray(transport_moves["ridge_of_move"]).size)
        if np.asarray(transport_moves["z"]).shape[2:] != np.asarray(
                transport_moves["index"]).shape:
            raise ValueError("transport_moves: ridge tables do not match the index table")
        if int(np.max(transport_moves["index"])) >= ndim:
            raise ValueError("transport_moves were built for a different model")
        transport_labels = list(transport_moves.get("labels", []))
        n_tr_sweep = int(max(1, transport_per_sweep))
        tr_lattice = int(transport_lattice)
        tr_range = (float(transport_step_range[0]), float(transport_step_range[1]))

        def _transport_state(key, state):
            theta = constrain_fn(state.position)
            k_sel, k_moves = jax.random.split(key)
            js = jax.random.randint(k_sel, (n_tr_sweep,), 0, n_moves)

            def body(th, xs):
                j, k = xs
                return transport_lattice_update(k, th, T_j, j, physical_fn,
                                                lo_m, hi_m, tr_lattice, tr_range)

            theta_new, disp = jax.lax.scan(
                body, theta, (js, jax.random.split(k_moves, n_tr_sweep)))
            position = state.position + (unconstrain_fn(theta_new)
                                         - unconstrain_fn(theta))
            new_state = blackjax.mcmc.nuts.init(position, log_posterior_fn)
            return _match(new_state, state), disp, js.astype(jnp.int32)

        transport_update = jax.jit(_transport_state)
        if lvl >= 1:
            print(f"  Transport moves: {n_moves} (ridges x patterns), "
                  f"{n_tr_sweep} per sweep every {int(transport_every)} "
                  f"iteration(s), lattice +-{tr_lattice} x [{tr_range[0]:g}, "
                  f"{tr_range[1]:g}]")

    # ---- Collective slice moves (experimental) ----
    slice_update = None
    slice_labels = []
    n_per_sweep = 0
    if isinstance(slice_moves, str):
        if slice_moves != "auto":
            raise ValueError(f"slice_moves: unknown option {slice_moves!r}")
        has_spatial = any(n in model.theta_index for n in model.layout.spatial_names)
        slice_moves = True if has_spatial else None
    if slice_moves is not None and slice_moves is not False:
        if slice_moves is True:
            slice_moves = make_slice_patterns(model)
        if isinstance(slice_moves, dict):
            slice_P = np.asarray(slice_moves["patterns"], dtype=np.float32)
            slice_labels = list(slice_moves.get("labels", []))
        else:
            slice_P = np.asarray(slice_moves, dtype=np.float32)
        if slice_P.ndim != 2 or slice_P.shape[1] != ndim or slice_P.shape[0] < 1:
            raise ValueError(f"slice_moves: patterns must have shape (n, {ndim})")
        if len(slice_labels) != slice_P.shape[0]:
            slice_labels = [f"pattern {k}" for k in range(slice_P.shape[0])]
        n_per_sweep = int(max(1, min(slice_patterns_per_sweep, slice_P.shape[0])))
        dtype = _float_dtype()
        slice_P_j = jnp.asarray(slice_P, dtype=dtype)
        slice_w = jnp.asarray(slice_width, dtype=dtype)

        def _slice_state(key, state):
            theta = constrain_fn(state.position)
            theta_new, a, idx = _slice_sweep(
                key, theta, slice_P_j, n_per_sweep, physical_fn, lo_m, hi_m,
                slice_w, int(slice_max_steps))
            # Map the change back as a difference: unmoved coordinates
            # (including any numerically saturated at a bound) are unchanged.
            position = state.position + (unconstrain_fn(theta_new)
                                         - unconstrain_fn(theta))
            new_state = blackjax.mcmc.nuts.init(position, log_posterior_fn)
            return _match(new_state, state), a, idx.astype(jnp.int32)

        slice_update = jax.jit(_slice_state)
        if lvl >= 2:
            print(f"  Slice moves: {slice_P.shape[0]} patterns, "
                  f"{n_per_sweep} per sweep, every {int(slice_every)} "
                  f"iteration(s), width {float(slice_width):g}")

    rng_key = jax.random.PRNGKey(rng_seed)
    if init_jitter and warmup_result is None:
        rng_key, jitter_key = jax.random.split(rng_key)
        initial_position = initial_position + float(init_jitter) * jax.random.normal(
            jitter_key, initial_position.shape, dtype=initial_position.dtype)
        if lvl >= 2:
            print(f"  Starting at reference + {float(init_jitter):g} x N(0, I) "
                  "in sampling coordinates (experimental)")

    t_start = time.time()

    # When mass_chol absorbs the block IMM, the optimal IMM in sampling space
    # is ~identity. Default to identity + step-size-only adaptation rather
    # than re-learning what mass_chol already encodes. The exception is
    # ``adapt_imm_with_mass_chol``: there we *want* window adaptation to learn a
    # diagonal IMM on top of the block reparam, mopping up the residual scaling
    # the per-pixel blocks miss (e.g. inflating wide/flat directions' steps).
    preconditioned = mass_chol is not None or coarse_correction is not None
    if (preconditioned and initial_inverse_mass_matrix is None
            and warmup_result is None and not adapt_imm_with_mass_chol):
        initial_inverse_mass_matrix = np.ones(ndim, dtype=np.float32)
        if lvl >= 2:
            print("  Defaulting sampler IMM to identity (mass_chol / "
                  "coarse_correction active).")
    elif (mass_chol is not None and adapt_imm_with_mass_chol
            and initial_inverse_mass_matrix is None and warmup_result is None
            and lvl >= 2):
        print("  mass_chol active + adapt_imm_with_mass_chol=True: running "
              "window adaptation for a diagonal IMM on top of the block "
              "reparam.")

    if warmup_result is not None:
        # Reuse tuned warmup state/parameters from a previous run (a
        # warmup-only result, or a production run's "continue_from", which
        # stores only the position: the NUTS state is rebuilt from it).
        last_state = warmup_result.get("last_state")
        if last_state is None:
            last_state = blackjax.mcmc.nuts.init(
                jnp.asarray(warmup_result["position"], dtype=_float_dtype()),
                log_posterior_fn)
        adapted_step_size = jnp.asarray(warmup_result["step_size"],
                                        dtype=_float_dtype())
        inverse_mass_matrix = jnp.asarray(warmup_result["inverse_mass_matrix"],
                                          dtype=_float_dtype())
        warmup_info = warmup_result.get("warmup_info", None)
        rng_key = jnp.asarray(warmup_result.get("rng_key", rng_key))
        warmup_trace = None

    elif initial_inverse_mass_matrix is not None:
        # --- Step-size-only adaptation with user-supplied IMM ---
        if lvl >= 2:
            print(f"Using provided inverse mass matrix; "
                  f"running step-size-only adaptation ({num_warmup} steps)...")

        imm_j = jnp.asarray(initial_inverse_mass_matrix, dtype=_float_dtype())

        @jax.jit
        def warmup_step(state, key, step_size):
            sampler = blackjax.nuts(log_posterior_fn, step_size, imm_j,
                                    max_num_doublings=max_tree_depth)
            return sampler.step(key, state)

        # Initialize NUTS state at initial_step_size
        init_sampler = blackjax.nuts(log_posterior_fn,
                                     jnp.asarray(initial_step_size, dtype=_float_dtype()), imm_j,
                                     max_num_doublings=max_tree_depth)
        state = init_sampler.init(initial_position)

        # Nesterov dual-averaging step-size adaptation (the same scheme BlackJAX's
        # window_adaptation uses internally), driving only the step size while the
        # fixed identity/mass_chol IMM stays put. Replaces the old hand-rolled
        # Robbins-Monro integrator, which overshot, used a fixed-timescale learning
        # rate that ignored num_warmup (so half the warmup was wasted on the
        # transient regardless of budget), and read out an un-averaged final step.
        from blackjax.adaptation.step_size import dual_averaging_adaptation
        da_init, da_update, da_final = dual_averaging_adaptation(target_acceptance)
        da_state = da_init(initial_step_size)

        accept_hist, div_hist, nstep_hist = [], [], []
        tr_hist = []
        trace_pos, trace_lnp, trace_it = [], [], []
        trace_every = int(warmup_trace_every or 0) if warmup_only else 0

        rng_key, warmup_rng = jax.random.split(rng_key)
        warmup_keys = jax.random.split(warmup_rng, num_warmup)

        report_every = max(1, num_warmup // 20)
        bar = (_tqdm(total=num_warmup, desc="NUTS warmup")
               if lvl >= 1 and HAS_TQDM and num_warmup > 0 else None)
        for i in range(num_warmup):
            # Run each warmup step at the running (non-averaged) step size; the
            # averaged value is only used for production. da_state.log_step_size is
            # the same state field window_adaptation reads for its running step.
            step_size_j = jnp.asarray(np.exp(da_state.log_step_size), dtype=_float_dtype())
            state, info = warmup_step(state, warmup_keys[i], step_size_j)
            if slice_update is not None and i % int(slice_every) == 0:
                state, _, _ = slice_update(
                    jax.random.fold_in(warmup_keys[i], 1), state)
            if transport_update is not None and i % int(transport_every) == 0:
                state, tr_disp, _ = transport_update(
                    jax.random.fold_in(warmup_keys[i], 2), state)
                tr_hist.append(float(np.mean(np.asarray(tr_disp) != 0)))
            accept = float(info.acceptance_rate)
            n_leap = int(info.num_integration_steps)
            is_div = int(info.is_divergent)
            accept_hist.append(accept)
            div_hist.append(is_div)
            nstep_hist.append(n_leap)
            # update() takes the acceptance rate directly (computes the error internally)
            da_state = da_update(da_state, info.acceptance_rate)
            if trace_every and (i % trace_every == 0 or i == num_warmup - 1):
                trace_pos.append(np.asarray(state.position))
                trace_lnp.append(float(state.logdensity))
                trace_it.append(i)

            if bar is not None:
                bar.update(1)
                post = dict(step=f"{float(step_size_j):.3g}", n_leap=n_leap,
                            accept=f"{np.mean(accept_hist[-50:]):.2f}",
                            div=int(np.sum(div_hist)))
                if tr_hist:
                    post["transport"] = f"{np.mean(tr_hist[-50:]):.2f}"
                bar.set_postfix(refresh=False, **post)
            elif lvl >= 2 and (i + 1) % report_every == 0:
                print(f"    warmup {i+1:4d}/{num_warmup}: "
                      f"accept={accept:.3f}, step={float(step_size_j):.3e}, "
                      f"n_leap={n_leap}, div={is_div}")
        if bar is not None:
            bar.close()

        # Polyak-averaged step size (final()), not the last running value.
        adapted_step_size = jnp.asarray(da_final(da_state), dtype=_float_dtype())
        inverse_mass_matrix = imm_j
        last_state = state

        warmup_info = SimpleNamespace(
            is_divergent=np.asarray(div_hist),
            acceptance_rate=np.asarray(accept_hist),
            num_integration_steps=np.asarray(nstep_hist),
        )
        warmup_trace = ((np.stack(trace_pos), np.asarray(trace_lnp),
                         np.asarray(trace_it)) if trace_pos else None)

    else:
        # --- Warmup with window adaptation (BlackJAX default) ---
        if lvl >= 2:
            print("Running window adaptation...")

        warmup_kwargs = dict(
            initial_step_size=initial_step_size,
            target_acceptance_rate=target_acceptance,
            is_mass_matrix_diagonal=is_mass_matrix_diagonal,
            max_num_doublings=max_tree_depth,
        )
        sig = inspect.signature(blackjax.window_adaptation)
        if "progress_bar" in sig.parameters:
            warmup_kwargs["progress_bar"] = lvl >= 1

        if slice_update is not None and lvl >= 2:
            print("  (slice moves run in production only with window "
                  "adaptation)")
        warmup = blackjax.window_adaptation(
            blackjax.nuts,
            log_posterior_fn,
            **warmup_kwargs,
        )

        rng_key, warmup_key = jax.random.split(rng_key)
        (last_state, tuned_params), warmup_info = warmup.run(
            warmup_key, initial_position, num_steps=num_warmup)

        adapted_step_size = tuned_params["step_size"]
        inverse_mass_matrix = tuned_params["inverse_mass_matrix"]
        warmup_trace = None
        trace_every = int(warmup_trace_every or 0) if warmup_only else 0
        if trace_every and hasattr(warmup_info, "state"):
            pos = np.asarray(warmup_info.state.position)
            lnp = np.asarray(warmup_info.state.logdensity)
            sel = np.unique(np.r_[np.arange(0, pos.shape[0], trace_every),
                                  pos.shape[0] - 1])
            warmup_trace = (pos[sel], lnp[sel], sel)

    if lvl >= 2:
        print(f"  Adapted step size: {float(adapted_step_size):.3e}")
        print(f"  Inverse mass matrix shape: {inverse_mass_matrix.shape}")
        imm = np.array(inverse_mass_matrix)
        print(f"  Inverse mass matrix range: [{imm.min():.3e}, {imm.max():.3e}]")
        print(f"  Inverse mass matrix median: {np.median(imm):.3e}")
        if warmup_info is not None:
            try:
                # BlackJAX AdaptationInfo stores inner NUTSInfo
                inner = warmup_info.info if hasattr(warmup_info, 'info') else warmup_info
                w_div = np.array(inner.is_divergent)
                w_acc = np.array(inner.acceptance_rate)
                print(f"  Warmup divergences: {int(w_div.sum())} / {len(w_div)}")
                print(f"  Warmup acceptance rate (last 100): "
                      f"{float(w_acc[-100:].mean()):.3f}")
            except (AttributeError, TypeError) as e:
                print(f"  Warmup info: could not parse ({e})")
                # Print available fields for debugging
                fields = [f for f in dir(warmup_info) if not f.startswith('_')]
                print(f"  Warmup info fields: {fields}")

    if lvl == 1 and warmup_result is None and warmup_info is not None:
        _print_warmup_summary(warmup_info, float(adapted_step_size),
                              time.time() - t_start, max_tree_depth)

    if warmup_only:
        warmup_duration = time.time() - t_start
        if lvl >= 2:
            print(f"  Warmup wall time: {warmup_duration:.1f}s")
        if hasattr(warmup_info, "info"):          # BlackJAX AdaptationInfo
            inner = warmup_info.info
            warmup_info = SimpleNamespace(
                is_divergent=np.asarray(inner.is_divergent),
                acceptance_rate=np.asarray(inner.acceptance_rate),
                num_integration_steps=np.asarray(inner.num_integration_steps))
        result = {
            "step_size": float(adapted_step_size),
            "inverse_mass_matrix": np.asarray(inverse_mass_matrix),
            # Only the position is kept (the NUTS state is rebuilt from it on
            # resume), so the result holds NumPy arrays and can be pickled.
            "last_state": None,
            "position": np.asarray(last_state.position),
            "warmup_info": warmup_info,
            "rng_key": np.asarray(rng_key),
            "u_ref": None if u_ref is None else np.asarray(u_ref),
            "lnp_offset": lnp_offset,
            # The warmup state lives in these sampling coordinates; resuming
            # re-uses (or validates against) exactly this transform.
            "whiten_gmrf": dict(whiten_gmrf or {}),
            "mass_chol": (None if mass_chol is None
                          else np.asarray(mass_chol)),
            "shared_coupling": _to_numpy_tree(shared_coupling),
            "coarse_correction": _to_numpy_tree(coarse_correction),
            "beta": beta,
        }
        if warmup_trace is not None:
            pos, lnp, its = warmup_trace
            result["trace"] = _constrain_samples_on_cpu(pos, constrain_fn)
            # relative to the centering reference, like result["log_posterior"]
            result["trace_log_posterior"] = lnp
            result["trace_iteration"] = its
        if lvl >= 2 and warmup_trace is not None:
            print(f"  Warmup trace: {len(warmup_trace[2])} positions kept "
                  "(result['trace'], physical units)")
        return result, warmup_duration

    # --- Production sampling ---
    if lvl >= 2:
        print("Running production sampling...")

    kernel = blackjax.nuts(
        log_posterior_fn,
        step_size=adapted_step_size,
        inverse_mass_matrix=inverse_mass_matrix,
        max_num_doublings=max_tree_depth,
    )

    # Run the chain
    rng_key, sample_key = jax.random.split(rng_key)
    keys = jax.random.split(sample_key, num_samples)

    def scan_fn(state, xs):
        i, key = xs
        if slice_update is None:
            state, info = kernel.step(key, state)
            slice_a = slice_idx = jnp.zeros((0,), dtype=jnp.int32)
        else:
            key, k_slice = jax.random.split(key)
            state, info = kernel.step(key, state)

            def do_slice(st):
                return slice_update(k_slice, st)

            def no_slice(st):
                st = jax.tree_util.tree_map(
                    lambda x: jax.lax.convert_element_type(x, x.dtype), st)
                return (st, jnp.zeros((n_per_sweep,), dtype=_float_dtype()),
                        jnp.full((n_per_sweep,), -1, dtype=jnp.int32))

            state, slice_a, slice_idx = jax.lax.cond(
                i % int(slice_every) == 0, do_slice, no_slice, state)
        if transport_update is None:
            tr_disp = jnp.zeros((0,), dtype=_float_dtype())
            tr_idx = jnp.zeros((0,), dtype=jnp.int32)
        else:
            k_tr = jax.random.fold_in(key, 7)

            def do_tr(st):
                return transport_update(k_tr, st)

            def no_tr(st):
                st = jax.tree_util.tree_map(
                    lambda x: jax.lax.convert_element_type(x, x.dtype), st)
                return (st, jnp.zeros((n_tr_sweep,), dtype=_float_dtype()),
                        jnp.full((n_tr_sweep,), -1, dtype=jnp.int32))

            state, tr_disp, tr_idx = jax.lax.cond(
                i % int(transport_every) == 0, do_tr, no_tr, state)
        if record_log_likelihood:
            loglike = log_posterior_fn.log_likelihood(state.position)
        else:
            loglike = jnp.zeros((), dtype=_float_dtype())
        return state, (state.position, state.logdensity, info.num_integration_steps,
                       info.is_divergent, info.acceptance_rate, slice_a, slice_idx,
                       tr_disp, tr_idx, loglike)

    sample_xs = (jnp.arange(num_samples), keys)
    if lvl >= 1 and HAS_TQDM:
        wrapped_scan_fn = _tqdm_progress_bar_scan(num_samples)(scan_fn)
        final_state, (positions, log_densities, num_steps,
                      divergences, acceptance_rates, slice_a, slice_idx,
                      tr_disp, tr_idx, loglike) = jax.lax.scan(
            wrapped_scan_fn, last_state, sample_xs)
    else:
        final_state, (positions, log_densities, num_steps,
                      divergences, acceptance_rates, slice_a, slice_idx,
                      tr_disp, tr_idx, loglike) = jax.lax.scan(
            scan_fn, last_state, sample_xs)
    tr_disp = np.asarray(tr_disp)
    tr_idx = np.asarray(tr_idx)

    t_end = time.time()
    duration = t_end - t_start

    # Pull arrays from device to host before further processing to free GPU memory.
    positions = np.asarray(positions)
    log_densities = np.asarray(log_densities)
    num_steps = np.asarray(num_steps)
    divergences = np.asarray(divergences)
    acceptance_rates = np.asarray(acceptance_rates)
    slice_a = np.asarray(slice_a)
    slice_idx = np.asarray(slice_idx)

    # Fraction of trajectories that hit the tree-depth ceiling. A NUTS
    # trajectory terminates either at a U-turn or after 2^max_tree_depth - 1
    # leapfrog steps. A high saturation fraction means chains "never U-turn":
    # the sampler is crawling (step size too small for the geometry/precision)
    # rather than mixing, and ESS/convergence will be poor no matter how long
    # you run. Check the geometry with assess_inverse_mass_matrix (Lanczos):
    # per-pixel blocks (mass_chol) plus a coarse_correction for the smooth,
    # extended directions they miss, built at a clean reference (a
    # Jacobian-adjusted optimum when parameters sit on bounds).
    max_steps = 2 ** max_tree_depth - 1
    frac_maxed = float(np.mean(num_steps >= max_steps))

    if lvl >= 2:
        mean_accept = float(np.mean(acceptance_rates))
        n_divergent = int(np.sum(divergences))
        print(f"  Mean acceptance rate: {mean_accept:.3f}")
        print(f"  Divergences: {n_divergent} / {num_samples}")
        print(f"  Mean leapfrog steps/sample: {float(np.mean(num_steps)):.1f} "
              f"(max {max_steps})")
        print(f"  Tree-depth saturation: {100 * frac_maxed:.1f}% of samples "
              f"hit max_tree_depth={max_tree_depth}")
        if frac_maxed > 0.2:
            print("  WARNING: >20% of trajectories never U-turned. The chain "
                  "is crawling, not mixing. Check the geometry with "
                  "assess_inverse_mass_matrix; use mass_chol plus "
                  "coarse_correction (estimate_coarse_correction) built at a "
                  "clean reference (run_jax_optimize(..., jacobian=True) when "
                  "parameters sit on prior bounds).")
        if slice_update is not None and slice_idx.size:
            applied = slice_idx >= 0
            moved = applied & (slice_a != 0)
            print(f"  Slice moves: {int(applied.sum())} updates, "
                  f"{100 * moved.sum() / max(applied.sum(), 1):.0f}% moved; "
                  "largest mean |a| (pattern units):")
            stats = []
            for k, lab in enumerate(slice_labels):
                sel = slice_idx == k
                if sel.any():
                    stats.append((float(np.abs(slice_a[sel]).mean()), lab, int(sel.sum())))
            for mean_a, lab, cnt in sorted(stats, reverse=True)[:8]:
                print(f"    {lab:>24s}: {mean_a:.3g} ({cnt} updates)")
        print(f"  Wall time: {duration:.1f}s")
    elif lvl == 1:
        line = (f"Sampling done in {_fmt_duration(duration)}: acceptance "
                f"{float(np.mean(acceptance_rates)):.2f}, "
                f"{float(np.mean(num_steps)):.0f} leapfrog steps on average, "
                f"{int(np.sum(divergences))} divergences")
        if continue_from is not None or n_draws_before:
            line += f"; {n_draws_before + int(num_samples)} draws in this chain so far"
        print(line)
        if frac_maxed > 0.2:
            print(f"  WARNING: {100 * frac_maxed:.0f}% of iterations hit "
                  f"max_tree_depth={max_tree_depth}: the chain is crawling. Check "
                  "the geometry (prepare_sampling(..., verbose=2)).")

    # Map samples from unconstrained back to physical parameter space.
    # Run on CPU: a vmapped (num_samples, ndim) allocation can OOM the GPU,
    # and the constrain bijection is cheap element-wise math.
    if lvl >= 2:
        print("Constraining samples to physical space (on CPU)...")

    # Preserve the sampling precision through the nonlinear constraint map.
    # Downcasting here can noticeably perturb samples near tight bounds.
    constrained = _constrain_samples_on_cpu(positions, constrain_fn)

    result = {
        "samples": constrained,
        "log_posterior": log_densities,
        "step_size": float(adapted_step_size),
        "inverse_mass_matrix": np.asarray(inverse_mass_matrix),
        "acceptance_rate": acceptance_rates,
        "num_steps": num_steps,
        "divergences": divergences,
        "tree_depth_saturation": frac_maxed,
        "u_ref": u_ref,
        "lnp_offset": lnp_offset,
        # Everything needed to extend this chain (run_jax_nuts(...,
        # continue_from=...)); plain NumPy / Python values, so picklable.
        "continue_from": {
            "position": np.asarray(final_state.position),
            "last_state": None,
            "step_size": float(adapted_step_size),
            "inverse_mass_matrix": np.asarray(inverse_mass_matrix),
            "rng_key": np.asarray(rng_key),
            "u_ref": None if u_ref is None else np.asarray(u_ref),
            "lnp_offset": lnp_offset,
            "whiten_gmrf": dict(whiten_gmrf or {}),
            "mass_chol": None if mass_chol is None else np.asarray(mass_chol),
            "shared_coupling": _to_numpy_tree(shared_coupling),
            "coarse_correction": _to_numpy_tree(coarse_correction),
            "n_draws": n_draws_before + int(num_samples),
        },
    }
    if slice_update is not None:
        # Per iteration: the slice displacement a and pattern index of each
        # update in that sweep (index -1: no sweep that iteration).
        result["slice_moves"] = slice_a
        result["slice_pattern_index"] = slice_idx
        result["slice_pattern_labels"] = slice_labels
    if transport_update is not None:
        # Per iteration: the displacement (drive units, 0 = stayed) and move
        # index of each transport update (index -1: no sweep that iteration).
        result["transport_displacement"] = tr_disp
        result["transport_move_index"] = tr_idx
        result["transport_labels"] = transport_labels
        if lvl >= 1:
            applied = tr_idx >= 0
            moved = applied & (tr_disp != 0)
            print(f"  Transport moves: {int(applied.sum())} updates, "
                  f"{100 * moved.sum() / max(applied.sum(), 1):.0f}% moved, "
                  f"median |displacement| when moved "
                  f"{float(np.median(np.abs(tr_disp[moved]))) if moved.any() else 0:.3g}")
    if record_log_likelihood:
        result["log_likelihood"] = np.asarray(loglike)
    result["beta"] = beta
    result["continue_from"]["beta"] = beta

    return result, duration
