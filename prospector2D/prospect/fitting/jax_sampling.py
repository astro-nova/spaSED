"""
jax_sampling.py -- BlackJAX NUTS sampling for Prospector 2D.

Provides gradient-based posterior sampling using the No-U-Turn Sampler
(NUTS) from BlackJAX, with automatic step size and mass matrix adaptation.
"""

import time
import inspect
import warnings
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

from ..models.spatial_priors import SpatialPriorSet
# Canonical implementation lives next to the mass_chol transform it must
# match (jax_scene_model); the block-IMM estimators share it.
from ..models.jax_scene_model import _build_pixel_block_indices
from ..utils.jax_dtype import float_dtype as _float_dtype, use_float_dtype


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
    scales = np.ones(model.ndim, dtype=np.float64)
    for name, sl in model.theta_index.items():
        prior = model.config_dict[name]["prior"]
        n = sl.stop - sl.start
        lo = np.asarray(prior.unit_transform(np.full(n, 0.15865525393145707)))
        hi = np.asarray(prior.unit_transform(np.full(n, 0.8413447460685429)))
        scale = np.broadcast_to(0.5 * (hi - lo), (n,))
        if not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError(f"MAP prior scale must be finite and positive: {name}")
        scales[sl] = scale
    return scales


def run_jax_optimize(observations, model, sps,
                     spatial_priors=None,
                     method="L-BFGS-B",
                     maxiter=500,
                     tol=1e-4,
                     center=True,
                     n_recenter=1,
                     recenter_min_gain=1.0,
                     verbose=True,
                     parameterization="auto",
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
          (centered value + offset; comparable across runs)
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
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    if parameterization not in ("auto", "physical", "unconstrained"):
        raise ValueError("parameterization must be auto, physical, or unconstrained")
    if parameterization == "physical" and method.upper() != "L-BFGS-B":
        raise ValueError("physical MAP coordinates require method='L-BFGS-B'")
    ndim = model.ndim
    theta_best = np.asarray(model.theta, dtype=np.float64).copy()
    n_stages = 1 + max(0, int(n_recenter)) if center else 1
    if verbose:
        print(f"JAX MAP optimization: {ndim} free parameters, "
              f"method={method}, maxiter={maxiter}/stage"
              + (f", centered ({n_stages} stages)" if center else ""))

    history = []
    u_ref = "init" if center else None
    total_nit = 0
    total_nfev = 0
    t_start = time.time()

    for stage in range(n_stages):
        log_posterior_fn, constrain_fn, unconstrain_fn = \
            model.build_log_posterior_fn(
                observations, sps, spatial_priors=spatial_priors, u_ref=u_ref,
                include_transform_jacobian=False)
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
        # Recompiled per stage (the reference constants change).
        @jax.jit
        def neg_value_and_grad(u):
            val, grad = jax.value_and_grad(objective)(u)
            return -val, -grad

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
        print(f"  Wall time: {duration:.1f}s")

    result = {
        "theta_map": theta_map,
        "u_map": u_map_bare,
        "log_posterior": final_lnp,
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
        "constrain_fn": optimizer_to_theta,
    }
    return result, duration


def estimate_diag_inverse_mass_matrix(observations, model, sps,
                                      u_map=None,
                                      spatial_priors=None,
                                      whiten_gmrf=None,
                                      n_samples=64,
                                      floor_factor=1e-3,
                                      rng_seed=0,
                                      estimation_dtype="float32",
                                      verbose=True):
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
    spatial = set(model._spatial_param_names)
    n_x = model.pixel_grid.n_x
    entries = []
    for i in np.argsort(d2)[::-1][:n_top]:
        i = int(i)
        name, inds = next((k, v) for k, v in model.theta_index.items()
                          if v.start <= i < v.stop)
        offset = i - inds.start
        if name in spatial:
            npp = model._spatial_n_per_pixel.get(name, 1)
            pix, comp = divmod(offset, npp)
            entries.append((name, (pix // n_x, pix % n_x),
                            comp if npp > 1 else None, float(d2[i]), i))
        else:
            n = inds.stop - inds.start
            entries.append((name, None, offset if n > 1 else None,
                            float(d2[i]), i))
    return by_param, entries


def assess_inverse_mass_matrix(observations, model, sps,
                               inverse_mass_matrix,
                               u_map=None,
                               spatial_priors=None,
                               whiten_gmrf=None,
                               mass_chol=None,
                               shared_coupling=None,
                               n_power_iter=24,
                               n_diag_samples=64,
                               rng_seed=0,
                               estimation_dtype="float32",
                               verbose=True):
    """Curvature-based quality check for a diagonal inverse mass matrix.

    The "condition ~ratio" printed by :func:`diagnose_posterior` is computed
    from raw gradients at a near-mode, where flat directions carry only
    numerical noise — it is a *pre-preconditioning* red flag, not the geometry
    NUTS sees. This function measures the geometry **after** your
    ``inverse_mass_matrix`` is applied, in the same unconstrained (and
    optionally whitened / ``mass_chol``-transformed) coordinates the IMM was
    estimated in.

    With mass matrix ``M = diag(1/imm)``, HMC effectively works in the metric

        ``A = M^{-1/2} H M^{-1/2} = sqrt(imm) ⊙ H ⊙ sqrt(imm)``

    where ``H`` is the Hessian of the negative log posterior at ``u_map``. A
    perfect diagonal preconditioner gives ``diag(A) = 1``; the *remaining*
    condition number of ``A`` is what sets NUTS trajectory length and whether
    it saturates ``max_tree_depth``. Both quantities are estimated with the
    forward model's exact Hessian-vector product (no finite differences):
    ``diag(A)`` by Hutchinson, ``lambda_max``/``lambda_min`` by power
    iteration (the latter via a shifted operator).

    Interpretation:

    - ``diag(A)`` mean ≈ 1 and tight spread, **and** ``cond(A)`` small (≲ ~30):
      the IMM is good; NUTS should mix.
    - ``diag(A)`` mean ≈ 1 but ``cond(A) >> 1``: the leftover ill-conditioning
      is **off-diagonal** (intra-pixel mass–dust–age correlation). A better
      *diagonal* cannot fix this — add ``mass_chol`` (per-pixel block, via
      :func:`estimate_gn_block_diag_imm`) and/or more ``whiten_gmrf``.
    - ``diag(A)`` far from 1 / wide spread: the diagonal estimate itself is
      off — increase ``n_samples`` in the estimator, or re-estimate at a
      better-converged ``u_map``.

    Parameters
    ----------
    observations, model, sps, spatial_priors, whiten_gmrf, mass_chol, shared_coupling :
        Must match what you pass to :func:`run_jax_nuts` (the IMM lives in
        those coordinates). ``mass_chol`` defaults to None to match a
        diagonal-only setup.
    inverse_mass_matrix : ndarray of shape ``(ndim,)``
        The diagonal IMM to assess (e.g. from
        :func:`estimate_diag_inverse_mass_matrix`).
    u_map : ndarray, optional
        Point to evaluate curvature at (unconstrained space). Use the same
        ``u_map`` you estimated the IMM at. Defaults to ``model.theta``.
    n_power_iter : int, optional
        Power-iteration steps for each extreme eigenvalue. Default 24.
    n_diag_samples : int, optional
        Hutchinson samples for ``diag(A)``. Default 64.
    estimation_dtype : {"float32", "float64", None}, optional
        Precision of the HVPs. Default ``"float32"`` (low memory; plenty for
        a diagnostic).

    Returns
    -------
    info : dict
        ``diag_A_mean``, ``diag_A_std``, ``diag_A``, ``lambda_max``,
        ``lambda_min``, ``cond``, ``implied_max_tree_depth``, and the
        stiffest direction (the ``lambda_max`` eigenvector) mapped back to
        bare-bijection ``u``: ``top_direction_u``, ``top_direction_by_param``
        (share of ``|d|^2`` per parameter) and ``top_direction_entries``
        (largest entries as ``(name, (y, x) or None, component or None,
        share, theta_index)``).
    """
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    with use_float_dtype(est_dtype):
        log_posterior_fn, _, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors,
            whiten_gmrf=whiten_gmrf, mass_chol=mass_chol,
            shared_coupling=shared_coupling,
        )

        if u_map is None:
            # unconstrain_fn returns sampler-space (z) when reparam is active.
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())
            # User-supplied u_map is in bare-bijection u-space (the MAP
            # optimizer runs without reparam). When reparam is active, the
            # log_posterior consumes sampler-space z, so we must forward-
            # transform u -> z before probing the Hessian, or we'd be
            # measuring curvature at a random non-MAP point.
            if whiten_gmrf is not None or mass_chol is not None:
                u_map = unconstrain_fn.u_to_z(u_map)

        s = jnp.sqrt(jnp.asarray(inverse_mass_matrix, dtype=_float_dtype()))
        neg_grad = jax.grad(lambda u: -log_posterior_fn(u))

        @jax.jit
        def amul(v):
            # A v = sqrt(imm) ⊙ H (sqrt(imm) ⊙ v), H = Hessian of -log post.
            sv = s * v
            hsv = jax.jvp(neg_grad, (u_map,), (sv,))[1]
            return s * hsv

        if verbose:
            print(f"Assessing IMM via preconditioned curvature "
                  f"(ndim={u_map.shape[0]}, dtype={u_map.dtype})...")

        _ = amul(jnp.ones_like(u_map)).block_until_ready()

        # diag(A) via Hutchinson: E[v ⊙ Av] = diag(A).
        rng = jax.random.PRNGKey(rng_seed)
        keys = jax.random.split(rng, n_diag_samples)
        diag_acc = jnp.zeros_like(u_map)
        for i in range(n_diag_samples):
            v = 2.0 * jax.random.bernoulli(
                keys[i], 0.5, shape=u_map.shape).astype(u_map.dtype) - 1.0
            diag_acc = diag_acc + v * amul(v)
        diag_A = diag_acc / n_diag_samples
        diag_A.block_until_ready()

        # lambda_max(A) via power iteration.
        key_v = jax.random.split(rng, 1)[0]
        v = jax.random.normal(key_v, shape=u_map.shape, dtype=u_map.dtype)
        v = v / jnp.linalg.norm(v)
        lam_max = jnp.array(0.0, dtype=u_map.dtype)
        for _ in range(n_power_iter):
            w = amul(v)
            lam_max = jnp.dot(v, w)
            nrm = jnp.linalg.norm(w)
            v = w / jnp.where(nrm > 0, nrm, 1.0)
        # The stiffest direction, mapped back to bare-bijection u (where the
        # axes are parameters x pixels): the sampling direction is s*v.
        _, top_dir_u = jax.jvp(unconstrain_fn.z_to_u, (u_map,), (s * v,))
        top_dir_u = np.asarray(top_dir_u, dtype=np.float64)

        # lambda_min(A) via power iteration on the shifted PSD operator
        # B = shift*I - A  (top eigenvalue of B = shift - lambda_min(A)).
        shift = 1.05 * lam_max
        v = jax.random.normal(jax.random.split(key_v, 1)[0],
                              shape=u_map.shape, dtype=u_map.dtype)
        v = v / jnp.linalg.norm(v)
        mu_max = jnp.array(0.0, dtype=u_map.dtype)
        for _ in range(n_power_iter):
            w = shift * v - amul(v)
            mu_max = jnp.dot(v, w)
            nrm = jnp.linalg.norm(w)
            v = w / jnp.where(nrm > 0, nrm, 1.0)
        lam_min = shift - mu_max

    lam_max = float(lam_max)
    lam_min = float(lam_min)
    diag_A_np = np.asarray(diag_A)
    diag_mean = float(np.mean(diag_A_np))
    diag_std = float(np.std(diag_A_np))
    # Power iteration returns the eigenvalue of largest MAGNITUDE. If it is
    # negative, H is indefinite at u_map (not a mode) and the shifted
    # iteration for lambda_min is meaningless.
    indefinite = lam_max <= 0
    cond = (lam_max / lam_min if (lam_min > 0 and not indefinite)
            else np.inf)
    # NUTS trajectory ~ pi/2 * sqrt(cond) leapfrog steps; tree depth ~ log2.
    implied_depth = (int(np.ceil(np.log2(max(1.0, 0.5 * np.pi * np.sqrt(cond)))))
                     if np.isfinite(cond) else None)

    by_param, top_entries = _describe_direction(model, top_dir_u)
    shared_share = sum(by_param.get(n, 0.0) for n in model._shared_param_names)

    if verbose:
        print(f"  diag(A): mean={diag_mean:.3f} (target 1.0), "
              f"std={diag_std:.3f}, "
              f"range=[{float(diag_A_np.min()):.3f}, {float(diag_A_np.max()):.3f}]")
        print(f"  lambda_max(A)={lam_max:.3e}, lambda_min(A)={lam_min:.3e}")
        print(f"  effective condition cond(A)={cond:.3e}")
        if implied_depth is not None:
            print(f"  implied NUTS tree depth ~ {implied_depth} "
                  f"(saturation likely if this exceeds max_tree_depth)")
        # Actionable diagnosis. The headline signals are cond(A) / implied
        # tree depth; diag(A) mean is a secondary scale check. Advice is
        # tailored to whether a block (mass_chol) is in use.
        using_block = mass_chol is not None
        well_conditioned = (np.isfinite(cond) and lam_min > 0
                            and cond < 100.0
                            and implied_depth is not None
                            and implied_depth <= 5)
        if indefinite:
            print(f"  *** Largest-magnitude eigenvalue is NEGATIVE "
                  f"({lam_max:.3e}): H is indefinite, u_map is not a local "
                  "mode along the direction below (often a parameter "
                  "stalled in a sigmoid tail at a prior bound that the data "
                  "push against). lambda_min / cond are meaningless; fix the "
                  "optimum first. ***")
        elif not np.isfinite(cond) or lam_min <= 0:
            print("  *** lambda_min <= 0: H is not PSD at u_map "
                  "(not a mode, or float32 noise) — optimize further / "
                  "increase n_power_iter. ***")
        elif well_conditioned:
            note = ""
            if abs(diag_mean - 1.0) > 1.0:
                note = (f" (diag(A) mean={diag_mean:.2f}≠1 → steps a bit "
                        f"{'small' if diag_mean > 1 else 'large'}, minor)")
            print(f"  -> GOOD: cond={cond:.1f}, implied tree depth "
                  f"~{implied_depth} (≤ typical max_tree_depth). "
                  f"NUTS should mix.{note}")
        elif diag_mean < 0.2:
            if using_block:
                print("  -> diag(A) ≪ 1: directions are over-shrunk — the GMRF "
                      "prior is likely double-counted (block add_prior_diag=True "
                      "AND whiten_gmrf). Re-estimate the block with "
                      "add_gmrf_diag=False (keep add_bijection_diag=True) for "
                      "the whitened params.")
            else:
                print("  -> diag(A) ≪ 1: the IMM over-shrinks; re-estimate at a "
                      "better-converged u_map.")
        elif diag_mean > 5.0:
            print("  -> diag(A) ≫ 1: under-preconditioned / poorly scaled "
                  "(e.g. identity, or a diagonal estimate that is off).")
        elif cond >= 100.0 and shared_share > 0.5:
            print("  -> the stiffest direction lies on the SHARED parameters, "
                  "which mass_chol does not cover: add a dense shared block "
                  "(estimate_shared_block -> run_jax_nuts(..., "
                  "shared_coupling=block)).")
        elif cond >= 100.0:
            if using_block:
                print("  -> cond still high with a block: residual correlation "
                      "is cross-pixel (spatial). Add whiten_gmrf — with the "
                      "block estimated via add_gmrf_diag=False (keep "
                      "add_bijection_diag=True) for the whitened params to "
                      "avoid double-counting the prior.")
            else:
                print("  -> diag(A)~1 but cond≫1: leftover ill-conditioning is "
                      "OFF-DIAGONAL (intra-pixel correlation). A better diagonal "
                      "won't help — add mass_chol (estimate_gn_block_diag_imm"
                      "[_fast]) and/or whiten_gmrf.")
        else:
            print("  -> acceptable: moderately conditioned.")

    if verbose and by_param:
        theta_np = np.asarray(model.theta, dtype=np.float64)
        what = ("negative-curvature direction" if indefinite
                else "stiffest direction (lambda_max)")
        print(f"  {what}, share of |d|^2 in bare u:")
        print("    " + ", ".join(f"{k}: {v:.2f}" for k, v in by_param.items()
                                 if v >= 0.01))
        print("    largest entries:")
        for name, pixel, comp, share, idx in top_entries:
            where = f" pixel (y={pixel[0]}, x={pixel[1]})" if pixel else ""
            part = f"[{comp}]" if comp is not None else ""
            print(f"      {name}{part}{where}: share {share:.3f}, "
                  f"value {theta_np[idx]:.4g}")

    return {
        "diag_A_mean": diag_mean,
        "diag_A_std": diag_std,
        "diag_A": diag_A_np,
        "lambda_max": lam_max,
        "lambda_min": lam_min,
        "cond": cond,
        "implied_max_tree_depth": implied_depth,
        "indefinite": indefinite,
        "top_direction_u": top_dir_u,
        "top_direction_by_param": by_param,
        "top_direction_entries": top_entries,
    }


def estimate_block_diag_inverse_mass_matrix(observations, model, sps,
                                            u_map=None,
                                            spatial_priors=None,
                                            n_samples=64,
                                            jitter=1e-3,
                                            rng_seed=0,
                                            estimation_dtype="float32",
                                            verbose=True):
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
                                  pixel_block_indices, layout):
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
    """
    from ..models.spatial_priors import GMRFPrior, RadialAGNPrior  # avoid cycle

    n_pix = pixel_block_indices.shape[0]
    n_block = pixel_block_indices.shape[1]
    u_np = np.asarray(u_map, dtype=np.float64)
    ndim = u_np.shape[0]

    # ---- Bijection types per dim (must mirror build_log_posterior_fn) ----
    all_lo = np.full(ndim, -np.inf)
    all_hi = np.full(ndim, np.inf)
    for k, inds in theta_index.items():
        prior = model.config_dict[k]["prior"]
        try:
            lo, hi = prior.bounds()
            all_lo[inds] = np.atleast_1d(lo)
            all_hi[inds] = np.atleast_1d(hi)
        except (NotImplementedError, AttributeError):
            pass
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
                    if name not in theta_index:
                        continue
                    npp = model._spatial_n_per_pixel.get(name, 1)
                    gmrf_q[name] = gmrf_q.get(name, 0.0) + prior.precision(
                        name, model.config_dict, npp)

    # RadialAGNPrior: -0.5 * (r / r_scale)^2 * (x - off)^2 per pixel, so its
    # theta-space Hessian is diagonal with weight (r / r_scale)^2.
    radial_w = {}
    if spatial_priors is not None:
        yy, xx = np.meshgrid(np.arange(n_y, dtype=np.float64),
                             np.arange(n_x, dtype=np.float64), indexing="ij")
        for prior in spatial_priors.priors:
            if not isinstance(prior, RadialAGNPrior):
                continue
            (cy, cx), _ = prior._resolve_center(
                theta_np, theta_index, model._spatial_param_names,
                model.config_dict, n_y, n_x)
            w_r = (((yy - float(cy)) ** 2 + (xx - float(cx)) ** 2)
                   / prior.r_scale ** 2).reshape(-1)
            for name in prior.param_names:
                if name in theta_index and name in model._spatial_param_names:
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


def _gn_parameter_prior_blocks(model, constrain_fn, u_map,
                               pixel_block_indices):
    """Return negative-log parameter-prior Hessian blocks in ``u`` space.

    This is kept separate from the Gauss--Newton data term because configured
    Prospector priors need not be Gaussian.  Differentiating the actual JAX
    prior also captures the chain rule through each parameter bijection.
    """
    from ..models.jax_priors import build_parameter_log_prior

    log_prior_theta = build_parameter_log_prior(
        model.config_dict, model.theta_index)

    def neg_log_prior_u(u):
        return -log_prior_theta(constrain_fn(u))

    u = jnp.asarray(u_map, dtype=_float_dtype())
    grad_fn = jax.grad(neg_log_prior_u)
    flat_indices = jnp.asarray(pixel_block_indices).reshape(-1)

    # Every supported parameter prior and every bare bijection is scalar and
    # separable.  The Hessian is therefore diagonal, so H @ 1 returns its full
    # diagonal in a single Hessian-vector product.
    _, diagonal = jax.jvp(grad_fn, (u,), (jnp.ones_like(u),))
    diagonal = diagonal[flat_indices]
    n_pix, n_block = pixel_block_indices.shape
    blocks = np.zeros((n_pix, n_block, n_block), dtype=np.float64)
    diag_index = np.arange(n_block)
    blocks[:, diag_index, diag_index] = np.asarray(diagonal).reshape(
        n_pix, n_block)
    return blocks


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
                                verbose=True):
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
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    # float32 estimation (default) bounds peak GPU memory; the GN blocks are a
    # preconditioner, so single precision is plenty. The returned mass_chol/IMM
    # are upcast for sampling if x64 is on.
    with use_float_dtype(est_dtype):
        _, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors)

        spatial_names = model._spatial_param_names
        spatial_npp = model._spatial_n_per_pixel
        theta_index = model.theta_index
        n_pix = model._n_pix
        n_y = model.pixel_grid.n_y
        n_x = model.pixel_grid.n_x

        pixel_block_indices, layout = _build_pixel_block_indices(
            spatial_names, spatial_npp, theta_index, n_pix)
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

        obs_unc_flat = []
        obs_mask_flat = []
        for obs in observations:
            obs_unc_flat.append(np.asarray(obs.uncertainty).reshape(-1))
            obs_mask_flat.append(np.asarray(obs.mask).reshape(-1))
        obs_unc_concat = jnp.array(np.concatenate(obs_unc_flat), dtype=_float_dtype())
        obs_mask_concat = jnp.array(np.concatenate(obs_mask_flat), dtype=bool)
        sig_safe = jnp.where(obs_mask_concat, obs_unc_concat, 1.0)

        # Build a flat sigma-weighted predict in u-space.
        from ..models.jax_scene_model import jax_predict
        shared_names = model._shared_param_names
        config_dict = model.config_dict

        def predict_flat_u(u):
            theta = constrain_fn(u)
            preds = jax_predict(
                theta, sps, obs_data_list,
                shared_names, spatial_names,
                theta_index, config_dict, n_y, n_x,
                combined_filter_matrix)
            flat = jnp.concatenate([p.reshape(-1) for p in preds])
            return jnp.where(obs_mask_concat, flat / sig_safe, 0.0)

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
    mask = jnp.asarray(obs.mask, dtype=bool)
    unc = jnp.asarray(obs.uncertainty, dtype=dtype)
    return jnp.where(mask, 1.0 / jnp.where(mask, unc, 1.0) ** 2, 0.0)


def _psd_clip(X):
    """Symmetrize and clip negative eigenvalues; return (X_psd, clipped_sum)."""
    ev, Q = np.linalg.eigh(0.5 * (X + X.T))
    clipped = float(-ev[ev < 0].sum())
    return (Q * np.maximum(ev, 0.0)) @ Q.T, clipped


def _estimate_shared_coupling(observations, model, sps, u_map, constrain_fn,
                              log_prior_u, G_pix, w_diag,
                              pixel_block_indices, layout, weights, rcond,
                              verbose):
    """Shared-spatial coupling ``K`` and combined-direction curvature ``S``.

    Backs ``estimate_gn_block_diag_imm_fast(..., shared_coupling=True)``;
    see its docstring for the construction. All small linear algebra runs in
    float64 on the host; only the derivative passes and the imaging operator
    run on the device at the estimation dtype.
    """
    from ..models.jax_scene_model import (_compute_filter_fluxes,
                                          _project_image, _free_shared_indices)

    shared_idx, shared_layout = _free_shared_indices(
        model._shared_param_names, model.theta_index)
    n_s = int(shared_idx.size)
    if n_s == 0:
        raise ValueError("shared_coupling=True but the model has no free "
                         "shared parameters")
    n_pix, n_block = pixel_block_indices.shape
    n_y, n_x = model.pixel_grid.n_y, model.pixel_grid.n_x
    obs_data_list = model._obs_data_cache
    dtype = u_map.dtype
    ndim = u_map.shape[0]
    labels = [f"{name}[{c}]" if model.config_dict[name].get("N", 1) > 1
              else name for name, c in shared_layout]

    # --- h = d phot / d u_s: n_shared sequential forward-mode passes ---
    def photometry(u):
        return _compute_filter_fluxes(
            constrain_fn(u), sps, model._shared_param_names,
            model._spatial_param_names, model.theta_index, model.config_dict,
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
    _, bij_add = _gn_prior_diag_contributions(
        model, u_map, None, model.theta_index, n_y, n_x,
        pixel_block_indices, layout)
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
    S_data = J_r @ J_r.T
    J_h = weighted_images(h)
    A_data = J_h @ J_h.T  # conditional (all pixels fixed), for diagnostics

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
    ev_S = np.linalg.eigvalsh(0.5 * (S + S.T))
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
              f"(cond {cond_S:.3e}, jitter {jitter:.1e})")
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
    if not np.isfinite(cond_S) or cond_S > 1e8:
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
                                    verbose=True):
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
    from ..models.jax_scene_model import _compute_filter_fluxes, _project_image

    if coupling_weights not in ("coherent", "diagonal"):
        raise ValueError("coupling_weights must be 'coherent' or 'diagonal', "
                         f"got {coupling_weights!r}")
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    est_dtype = _resolve_estimation_dtype(estimation_dtype)

    with use_float_dtype(est_dtype):
        # Bare-bijection coordinates (no whiten / mass_chol), matching the slow
        # estimator: the GN block lives in this unconstrained u-space.
        bare_log_posterior, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors)

        spatial_names = model._spatial_param_names
        spatial_npp = model._spatial_n_per_pixel
        shared_names = model._shared_param_names
        theta_index = model.theta_index
        config_dict = model.config_dict
        n_pix = model._n_pix
        n_y = model.pixel_grid.n_y
        n_x = model.pixel_grid.n_x

        pixel_block_indices, layout = _build_pixel_block_indices(
            spatial_names, spatial_npp, theta_index, n_pix)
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
                theta, sps, shared_names, spatial_names,
                theta_index, config_dict, combined_filter_matrix, n_pix=n_pix)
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
        H_blocks = jnp.einsum("pfj,pf,pfk->pjk", G_pix, w, G_pix)

    H_blocks = np.asarray(H_blocks, dtype=np.float64)

    _add_gmrf = add_prior_diag if add_gmrf_diag is None else add_gmrf_diag
    _add_bij = add_prior_diag if add_bijection_diag is None else add_bijection_diag
    if add_prior_diag:
        H_blocks += _gn_parameter_prior_blocks(
            model, constrain_fn, u_map, pixel_block_indices)
    if _add_gmrf or _add_bij:
        gmrf_add, bij_add = _gn_prior_diag_contributions(
            model, u_map, spatial_priors, theta_index, n_y, n_x,
            pixel_block_indices, layout)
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
                coupling_rcond, verbose)
    return chol.astype(np.float32), inv_blocks.astype(np.float32), info


def estimate_shared_block(observations, model, sps, u_map=None,
                          spatial_priors=None, min_curvature=1.0,
                          estimation_dtype="float32", verbose=True):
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

    Returns
    -------
    block : dict
        ``K`` (zeros), ``L_S``, ``shared_indices``, ``shared_param_layout``,
        ``block_param_layout`` (the ``shared_coupling`` contract), plus
        ``H_shared`` (the exact symmetrized Hessian block), ``eigenvalues``
        and ``n_floored``.
    """
    from ..models.jax_scene_model import _free_shared_indices

    if not np.isfinite(min_curvature) or min_curvature <= 0:
        raise ValueError("min_curvature must be finite and positive")
    if spatial_priors is not None and not isinstance(spatial_priors,
                                                     SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)
    shared_idx, shared_layout = _free_shared_indices(
        model._shared_param_names, model.theta_index)
    n_s = int(shared_idx.size)
    if n_s == 0:
        raise ValueError("the model has no free shared parameters")

    est_dtype = _resolve_estimation_dtype(estimation_dtype)
    with use_float_dtype(est_dtype):
        log_posterior_fn, _, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors)
        if u_map is None:
            u_map = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
        else:
            u_map = jnp.asarray(u_map, dtype=_float_dtype())
        neg_grad = jax.grad(lambda u: -log_posterior_fn(u))

        # Same jitted-HVP pattern as assess_inverse_mass_matrix; one call per
        # shared parameter (sequential, no lax.map).
        @jax.jit
        def hvp(v):
            return jax.jvp(neg_grad, (u_map,), (v,))[1]

        if verbose:
            print(f"Shared block: exact Hessian via {n_s} HVPs "
                  f"(ndim={u_map.shape[0]}, dtype={u_map.dtype})...")
        t0 = time.time()
        rows = []
        for i in shared_idx:
            e = jnp.zeros_like(u_map).at[int(i)].set(1.0)
            rows.append(np.asarray(hvp(e), dtype=np.float64)[shared_idx])
    H = np.stack(rows)
    H = 0.5 * (H + H.T)
    ev, Q = np.linalg.eigh(H)
    n_floored = int(np.sum(ev < min_curvature))
    L_S = np.linalg.cholesky((Q * np.maximum(ev, min_curvature)) @ Q.T)

    _, layout = _build_pixel_block_indices(
        model._spatial_param_names, model._spatial_n_per_pixel,
        model.theta_index, model._n_pix)

    if verbose:
        labels = [f"{name}[{c}]" if model.config_dict[name].get("N", 1) > 1
                  else name for name, c in shared_layout]
        print(f"  done in {time.time() - t0:.1f}s")
        print(f"  eigenvalues: [{ev[0]:.3e}, {ev[-1]:.3e}]; {n_floored} "
              f"floored at {min_curvature:g}")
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
    }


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


def run_jax_nuts(observations, model, sps,
                 spatial_priors=None,
                 num_warmup=500,
                 num_samples=1000,
                 initial_step_size=0.01,
                 max_tree_depth=10,
                 target_acceptance=0.80,
                 is_mass_matrix_diagonal=True,
                 initial_inverse_mass_matrix=None,
                 whiten_gmrf=None,
                 mass_chol=None,
                 shared_coupling=None,
                 adapt_imm_with_mass_chol=False,
                 center_at_init=True,
                 rng_seed=0,
                 verbose=True,
                 warmup_only=False,
                 warmup_result=None,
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
        Number of warmup (adaptation) steps. Default: 500.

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

    rng_seed : int, optional
        Random seed. Default: 0.

    verbose : bool, optional
        Print progress. Default: True.

    warmup_only : bool, optional
        If True, run only window adaptation and return tuned sampler
        parameters and final warmup state. Default: False.

    warmup_result : dict, optional
        Output from a previous warmup-only run. If provided, warmup is
        skipped and production starts from this tuned state.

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

    duration : float
        Wall time in seconds.
    """
    # Wrap list of priors in a SpatialPriorSet if needed
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    # Resolve the centering reference. When resuming from a warmup_result,
    # the original reference MUST be reused (the warmup state lives in those
    # coordinates); otherwise center on the model's current theta.
    if warmup_result is not None:
        u_ref = warmup_result.get("u_ref", None)
        whiten_gmrf, mass_chol, shared_coupling = _resolve_resume_transforms(
            warmup_result, whiten_gmrf, mass_chol, shared_coupling)
    elif center_at_init:
        u_ref = "init"
    else:
        u_ref = None

    # Build the log-posterior (in sampling space, possibly with whitening,
    # per-pixel block-IMM reparameterization, and centering) and bijections.
    log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors,
        whiten_gmrf=whiten_gmrf, mass_chol=mass_chol,
        shared_coupling=shared_coupling, u_ref=u_ref)
    u_ref = getattr(log_posterior_fn, "u_ref", None)
    lnp_offset = float(getattr(log_posterior_fn, "lnp_offset", 0.0))
    has_reparam = bool(whiten_gmrf) or (mass_chol is not None) or (u_ref is not None)
    if has_reparam and verbose:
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
        if u_ref is not None:
            bits.append(f"centered at reference (lnp offset "
                        f"{lnp_offset:+.4e})")
        print("Reparameterization: " + "; ".join(bits))
        if mass_chol is not None and initial_inverse_mass_matrix is None and (
                not is_mass_matrix_diagonal or num_warmup > 0):
            print("  (mass_chol absorbs the block IMM; sampler IMM stays "
                  "identity unless overridden)")

    ndim = model.ndim
    if verbose:
        print(f"JAX NUTS: {ndim} free parameters, "
              f"{num_warmup} warmup + {num_samples} samples")

    # Initialize: map current physical parameters to unconstrained space
    initial_position = unconstrain_fn(
        jnp.array(model.theta, dtype=_float_dtype()))

    rng_key = jax.random.PRNGKey(rng_seed)

    t_start = time.time()

    # When mass_chol absorbs the block IMM, the optimal IMM in sampling space
    # is ~identity. Default to identity + step-size-only adaptation rather
    # than re-learning what mass_chol already encodes. The exception is
    # ``adapt_imm_with_mass_chol``: there we *want* window adaptation to learn a
    # diagonal IMM on top of the block reparam, mopping up the residual scaling
    # the per-pixel blocks miss (e.g. inflating wide/flat directions' steps).
    if (mass_chol is not None and initial_inverse_mass_matrix is None
            and warmup_result is None and not adapt_imm_with_mass_chol):
        initial_inverse_mass_matrix = np.ones(ndim, dtype=np.float32)
        if verbose:
            print("  Defaulting sampler IMM to identity (mass_chol active).")
    elif (mass_chol is not None and adapt_imm_with_mass_chol
            and initial_inverse_mass_matrix is None and warmup_result is None
            and verbose):
        print("  mass_chol active + adapt_imm_with_mass_chol=True: running "
              "window adaptation for a diagonal IMM on top of the block "
              "reparam.")

    if warmup_result is not None:
        # Reuse tuned warmup state/parameters from a previous run
        last_state = warmup_result["last_state"]
        adapted_step_size = warmup_result["step_size"]
        inverse_mass_matrix = warmup_result["inverse_mass_matrix"]
        warmup_info = warmup_result.get("warmup_info", None)
        rng_key = warmup_result.get("rng_key", rng_key)

    elif initial_inverse_mass_matrix is not None:
        # --- Step-size-only adaptation with user-supplied IMM ---
        if verbose:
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

        rng_key, warmup_rng = jax.random.split(rng_key)
        warmup_keys = jax.random.split(warmup_rng, num_warmup)

        report_every = max(1, num_warmup // 20)
        for i in range(num_warmup):
            # Run each warmup step at the running (non-averaged) step size; the
            # averaged value is only used for production. da_state.log_step_size is
            # the same state field window_adaptation reads for its running step.
            step_size_j = jnp.asarray(np.exp(da_state.log_step_size), dtype=_float_dtype())
            state, info = warmup_step(state, warmup_keys[i], step_size_j)
            accept = float(info.acceptance_rate)
            n_leap = int(info.num_integration_steps)
            is_div = int(info.is_divergent)
            accept_hist.append(accept)
            div_hist.append(is_div)
            nstep_hist.append(n_leap)
            # update() takes the acceptance rate directly (computes the error internally)
            da_state = da_update(da_state, info.acceptance_rate)

            if verbose and (i + 1) % report_every == 0:
                print(f"    warmup {i+1:4d}/{num_warmup}: "
                      f"accept={accept:.3f}, step={float(step_size_j):.3e}, "
                      f"n_leap={n_leap}, div={is_div}")

        # Polyak-averaged step size (final()), not the last running value.
        adapted_step_size = jnp.asarray(da_final(da_state), dtype=_float_dtype())
        inverse_mass_matrix = imm_j
        last_state = state

        from types import SimpleNamespace
        warmup_info = SimpleNamespace(
            is_divergent=np.asarray(div_hist),
            acceptance_rate=np.asarray(accept_hist),
            num_integration_steps=np.asarray(nstep_hist),
        )

    else:
        # --- Warmup with window adaptation (BlackJAX default) ---
        if verbose:
            print("Running window adaptation...")

        warmup_kwargs = dict(
            initial_step_size=initial_step_size,
            target_acceptance_rate=target_acceptance,
            is_mass_matrix_diagonal=is_mass_matrix_diagonal,
            max_num_doublings=max_tree_depth,
        )
        sig = inspect.signature(blackjax.window_adaptation)
        if "progress_bar" in sig.parameters:
            warmup_kwargs["progress_bar"] = verbose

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

    if verbose:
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

    if warmup_only:
        warmup_duration = time.time() - t_start
        if verbose:
            print(f"  Warmup wall time: {warmup_duration:.1f}s")
        result = {
            "step_size": adapted_step_size,
            "inverse_mass_matrix": inverse_mass_matrix,
            "last_state": last_state,
            "warmup_info": warmup_info,
            "rng_key": rng_key,
            "constrain_fn": constrain_fn,
            "u_ref": u_ref,
            "lnp_offset": lnp_offset,
            # The warmup state lives in these sampling coordinates; resuming
            # re-uses (or validates against) exactly this transform.
            "whiten_gmrf": dict(whiten_gmrf or {}),
            "mass_chol": (None if mass_chol is None
                          else np.asarray(mass_chol)),
            "shared_coupling": shared_coupling,
        }
        return result, warmup_duration

    # --- Production sampling ---
    if verbose:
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
        _, key = xs
        state, info = kernel.step(key, state)
        return state, (state.position, state.logdensity, info.num_integration_steps,
                       info.is_divergent, info.acceptance_rate)

    sample_xs = (jnp.arange(num_samples), keys)
    if verbose and HAS_TQDM:
        wrapped_scan_fn = _tqdm_progress_bar_scan(num_samples)(scan_fn)
        final_state, (positions, log_densities, num_steps,
                      divergences, acceptance_rates) = jax.lax.scan(
            wrapped_scan_fn, last_state, sample_xs)
    else:
        final_state, (positions, log_densities, num_steps,
                      divergences, acceptance_rates) = jax.lax.scan(
            scan_fn, last_state, sample_xs)

    t_end = time.time()
    duration = t_end - t_start

    # Pull arrays from device to host before further processing to free GPU memory.
    positions = np.asarray(positions)
    log_densities = np.asarray(log_densities)
    num_steps = np.asarray(num_steps)
    divergences = np.asarray(divergences)
    acceptance_rates = np.asarray(acceptance_rates)

    # Fraction of trajectories that hit the tree-depth ceiling. A NUTS
    # trajectory terminates either at a U-turn or after 2^max_tree_depth - 1
    # leapfrog steps. A high saturation fraction means chains "never U-turn":
    # the sampler is crawling (step size too small for the geometry/precision)
    # rather than mixing, and ESS/convergence will be poor no matter how long
    # you run. Typical fixes, in order of impact: enable float64
    # (jax.config.update("jax_enable_x64", True)), whiten GMRF params + use a
    # block IMM (mass_chol), and start from a MAP. See docs/review/sampling.rst.
    max_steps = 2 ** max_tree_depth - 1
    frac_maxed = float(np.mean(num_steps >= max_steps))

    if verbose:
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
                  "is crawling, not mixing. Try jax_enable_x64=True, GMRF "
                  "whitening + mass_chol, and a MAP start (see docs).")
        print(f"  Wall time: {duration:.1f}s")

    # Map samples from unconstrained back to physical parameter space.
    # Run on CPU: a vmapped (num_samples, ndim) allocation can OOM the GPU,
    # and the constrain bijection is cheap element-wise math.
    if verbose:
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
    }

    return result, duration
