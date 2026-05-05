"""
jax_sampling.py -- BlackJAX NUTS sampling for Prospector 2D.

Provides gradient-based posterior sampling using the No-U-Turn Sampler
(NUTS) from BlackJAX, with automatic step size and mass matrix adaptation.
"""

import time
import inspect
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


__all__ = ["run_jax_nuts", "run_jax_optimize"]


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




def run_jax_optimize(observations, model, sps,
                     spatial_priors=None,
                     method="L-BFGS-B",
                     maxiter=500,
                     tol=1e-4,
                     verbose=True,
                     **min_opts):
    """Find the MAP estimate via gradient-based optimization.

    Uses JAX autodiff for exact gradients and ``scipy.optimize.minimize``
    for the optimizer (no extra dependencies). Optimization is performed
    in the same unconstrained space used by NUTS, so the returned ``u_map``
    can be handed directly to ``run_jax_nuts`` as an initial position.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        Same as ``run_jax_nuts``.

    method : str, optional
        scipy.optimize method. Default ``"L-BFGS-B"`` (quasi-Newton, well
        suited to high-dim correlated posteriors). ``"trust-ncg"`` or
        ``"Newton-CG"`` also work but require more memory.

    maxiter : int, optional
        Maximum optimizer iterations. Default 500.

    tol : float, optional
        Convergence tolerance on log-posterior. Default 1e-4.

    verbose : bool, optional
        Print progress every 10 iterations. Default True.

    **min_opts :
        Extra options forwarded to ``scipy.optimize.minimize`` ``options``.

    Returns
    -------
    result : dict
        Dictionary with keys:

        - ``"theta_map"`` : ndarray, MAP estimate in physical parameter space
        - ``"u_map"`` : ndarray, MAP in unconstrained space (pass as
          ``initial_position`` to NUTS via ``model.theta = theta_map``)
        - ``"log_posterior"`` : float, log-posterior at MAP
        - ``"n_iter"`` : int, number of optimizer iterations used
        - ``"n_fev"`` : int, number of function evaluations
        - ``"success"`` : bool, scipy convergence flag
        - ``"message"`` : str, scipy termination message
        - ``"scipy_result"`` : full ``OptimizeResult`` for inspection
        - ``"history"`` : list of (iter, log_posterior) tuples
        - ``"constrain_fn"`` : the bijection (useful for post-hoc analysis)

    duration : float
        Wall time in seconds.
    """
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors)

    ndim = model.ndim
    if verbose:
        print(f"JAX MAP optimization: {ndim} free parameters, "
              f"method={method}, maxiter={maxiter}")

    # JIT a combined value+grad of -log_posterior (we minimize)
    @jax.jit
    def neg_value_and_grad(u):
        val, grad = jax.value_and_grad(log_posterior_fn)(u)
        return -val, -grad

    # Initial position in unconstrained space
    u0 = unconstrain_fn(jnp.array(model.theta, dtype=jnp.float32))
    u0_np = np.asarray(u0, dtype=np.float64)

    # Trigger compilation on init (separates compile time from optimize time)
    t_compile = time.time()
    val0, _ = neg_value_and_grad(u0)
    val0.block_until_ready()
    t_compile = time.time() - t_compile
    if verbose:
        print(f"  JIT compile + first eval: {t_compile:.1f}s, "
              f"initial -lnP = {float(val0):.4e}")

    history = []

    def scipy_objective(u_np):
        u_j = jnp.asarray(u_np, dtype=jnp.float32)
        val, grad = neg_value_and_grad(u_j)
        return float(np.asarray(val, dtype=np.float64)), \
               np.asarray(grad, dtype=np.float64)

    def callback(u_np, *args):
        # Some scipy methods pass (xk, OptimizeResult); accept either signature.
        val, _ = scipy_objective(u_np)
        history.append((len(history), val))
        if verbose and len(history) % 10 == 0:
            print(f"    iter {len(history):4d}: -lnP = {val:.6e}")

    options = dict(maxiter=maxiter, disp=False)
    options.update(min_opts)

    t_start = time.time()
    res = minimize(
        scipy_objective, u0_np,
        jac=True, method=method, tol=tol,
        callback=callback, options=options,
    )
    duration = time.time() - t_start

    u_map = jnp.asarray(res.x, dtype=jnp.float32)
    theta_map = np.asarray(constrain_fn(u_map))
    final_lnp = float(-res.fun)

    if verbose:
        print(f"  Converged: {res.success} ({res.message})")
        print(f"  Final lnP = {final_lnp:.6e}, iters = {res.nit}, fevals = {res.nfev}")
        print(f"  Wall time: {duration:.1f}s")

    result = {
        "theta_map": theta_map,
        "u_map": np.asarray(u_map),
        "log_posterior": final_lnp,
        "n_iter": int(res.nit),
        "n_fev": int(res.nfev),
        "success": bool(res.success),
        "message": str(res.message),
        "scipy_result": res,
        "history": history,
        "constrain_fn": constrain_fn,
    }
    return result, duration


def run_jax_nuts(observations, model, sps,
                 spatial_priors=None,
                 num_warmup=500,
                 num_samples=1000,
                 initial_step_size=0.01,
                 max_tree_depth=10,
                 target_acceptance=0.80,
                 is_mass_matrix_diagonal=True,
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

    sps : JaxSpeculatorBasis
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

    # Build the log-posterior (in unconstrained space) and bijections
    log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors)

    ndim = model.ndim
    if verbose:
        print(f"JAX NUTS: {ndim} free parameters, "
              f"{num_warmup} warmup + {num_samples} samples")

    # Initialize: map current physical parameters to unconstrained space
    initial_position = unconstrain_fn(
        jnp.array(model.theta, dtype=jnp.float32))

    rng_key = jax.random.PRNGKey(rng_seed)

    t_start = time.time()

    if warmup_result is None:
        # --- Warmup with window adaptation ---
        if verbose:
            print("Running window adaptation...")

        # Check if BlackJAX supports progress_bar in window_adaptation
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
    else:
        # Reuse tuned warmup state/parameters from a previous run
        last_state = warmup_result["last_state"]
        adapted_step_size = warmup_result["step_size"]
        inverse_mass_matrix = warmup_result["inverse_mass_matrix"]
        warmup_info = warmup_result.get("warmup_info", None)
        rng_key = warmup_result.get("rng_key", rng_key)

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

    if verbose:
        mean_accept = float(jnp.mean(acceptance_rates))
        n_divergent = int(jnp.sum(divergences))
        print(f"  Mean acceptance rate: {mean_accept:.3f}")
        print(f"  Divergences: {n_divergent} / {num_samples}")
        print(f"  Wall time: {duration:.1f}s")

    # Map samples from unconstrained back to physical parameter space
    constrained_samples = jax.vmap(constrain_fn)(positions)

    result = {
        "samples": np.array(constrained_samples),
        "log_posterior": np.array(log_densities),
        "step_size": float(adapted_step_size),
        "inverse_mass_matrix": np.array(inverse_mass_matrix),
        "acceptance_rate": np.array(acceptance_rates),
        "num_steps": np.array(num_steps),
        "divergences": np.array(divergences),
    }

    return result, duration
