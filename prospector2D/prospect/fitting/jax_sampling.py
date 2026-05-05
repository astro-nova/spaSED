"""
jax_sampling.py -- BlackJAX NUTS sampling for Prospector 2D.

Provides gradient-based posterior sampling using the No-U-Turn Sampler
(NUTS) from BlackJAX, with automatic step size and mass matrix adaptation.
"""

import time
import inspect
import numpy as np

import jax
import jax.numpy as jnp
import blackjax

try:
    from tqdm.auto import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

from ..models.spatial_priors import SpatialPriorSet


__all__ = ["run_jax_nuts"]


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


def _step_size_only_warmup(rng_key, log_posterior_fn, initial_position,
                           inverse_mass_matrix, num_steps,
                           initial_step_size, target_accept,
                           max_tree_depth):
    """Run NUTS with a fixed mass matrix, adapting only step size via
    dual averaging.

    Used after Pathfinder has supplied a good inverse mass matrix:
    skipping mass-matrix windows turns hours of warmup into seconds.
    """
    from blackjax.adaptation.step_size import dual_averaging_adaptation

    da_init, da_update, da_final = dual_averaging_adaptation(target=target_accept)
    da_state = da_init(initial_step_size)

    nuts_state = blackjax.mcmc.nuts.init(initial_position, log_posterior_fn)
    nuts_kernel = blackjax.mcmc.nuts.build_kernel()

    def warmup_step(carry, key):
        nuts_state, da_state = carry
        step_size = jnp.exp(da_state.log_step_size)
        new_state, info = nuts_kernel(
            key, nuts_state, log_posterior_fn,
            step_size, inverse_mass_matrix,
            max_tree_depth)
        new_da = da_update(da_state, info.acceptance_rate)
        return (new_state, new_da), info

    keys = jax.random.split(rng_key, num_steps)
    (final_nuts, final_da), info = jax.lax.scan(
        warmup_step, (nuts_state, da_state), keys)

    final_step_size = da_final(final_da)
    return final_nuts, float(final_step_size), info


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
                 pathfinder_result=None,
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

    pathfinder_result : dict, optional
        Output from :py:func:`run_pathfinder`. If provided, window
        adaptation is skipped — Pathfinder's mean is used as the initial
        position and Pathfinder's covariance as the inverse mass matrix.
        Only ``num_warmup`` steps of step-size-only dual-averaging
        adaptation are run on top. Use ``num_warmup=0`` to skip
        adaptation entirely. Mutually exclusive with ``warmup_result``.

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

    if pathfinder_result is not None and warmup_result is not None:
        raise ValueError(
            "Pass either pathfinder_result or warmup_result, not both.")

    if pathfinder_result is not None:
        # --- Pathfinder warm-start: skip window adaptation, only adapt
        #     step size with the Pathfinder covariance held fixed. ---
        if verbose:
            print("Using Pathfinder warm-start "
                  f"(skipping window adaptation, {num_warmup} step-size steps)")

        initial_position = jnp.array(pathfinder_result["mean"],
                                      dtype=jnp.float32)
        inverse_mass_matrix = jnp.array(pathfinder_result["cov"],
                                         dtype=jnp.float32)

        rng_key, sa_key = jax.random.split(rng_key)
        if num_warmup > 0:
            last_state, adapted_step_size, w_info = _step_size_only_warmup(
                sa_key, log_posterior_fn, initial_position,
                inverse_mass_matrix,
                num_steps=num_warmup,
                initial_step_size=initial_step_size,
                target_accept=target_acceptance,
                max_tree_depth=max_tree_depth,
            )
            warmup_info = w_info
        else:
            adapted_step_size = float(initial_step_size)
            last_state = blackjax.mcmc.nuts.init(
                initial_position, log_posterior_fn)
            warmup_info = None
    elif warmup_result is None:
        # --- Warmup with window adaptation ---
        if verbose:
            print("Running window adaptation...")

        # Check if BlackJAX supports progress_bar in window_adaptation
        warmup_kwargs = dict(
            initial_step_size=initial_step_size,
            target_acceptance_rate=target_acceptance,
            is_mass_matrix_diagonal=is_mass_matrix_diagonal,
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
