"""
jax_sampling.py -- BlackJAX NUTS sampling for Prospector 2D.

Provides gradient-based posterior sampling using the No-U-Turn Sampler
(NUTS) from BlackJAX, with automatic step size and mass matrix adaptation.
"""

import time
import numpy as np

import jax
import jax.numpy as jnp
import blackjax

from ..models.spatial_priors import SpatialPriorSet


__all__ = ["run_jax_nuts"]


def run_jax_nuts(observations, model, sps,
                 spatial_priors=None,
                 num_warmup=500,
                 num_samples=1000,
                 initial_step_size=0.01,
                 max_tree_depth=10,
                 target_acceptance=0.80,
                 rng_seed=0,
                 verbose=True,
                 **kwargs):
    """Run BlackJAX NUTS sampling on the JAX scene model.

    Performs window adaptation (step size + diagonal mass matrix) during
    warmup, then runs production sampling with fixed tuning parameters.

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

    rng_seed : int, optional
        Random seed. Default: 0.

    verbose : bool, optional
        Print progress. Default: True.

    Returns
    -------
    result : dict
        Dictionary with keys:

        - ``"samples"`` : ndarray of shape ``(num_samples, ndim)``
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

    # Build the log-posterior function
    log_posterior_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors)

    ndim = model.ndim
    if verbose:
        print(f"JAX NUTS: {ndim} free parameters, "
              f"{num_warmup} warmup + {num_samples} samples")

    # Initialize from current model state
    initial_position = jnp.array(model.theta, dtype=jnp.float32)

    rng_key = jax.random.PRNGKey(rng_seed)

    # --- Warmup with window adaptation ---
    t_start = time.time()

    if verbose:
        print("Running window adaptation...")

    warmup = blackjax.window_adaptation(
        blackjax.nuts,
        log_posterior_fn,
        num_steps=num_warmup,
        initial_step_size=initial_step_size,
        target_acceptance_rate=target_acceptance,
    )

    rng_key, warmup_key = jax.random.split(rng_key)
    (last_state, tuned_params), warmup_info = warmup.run(
        warmup_key, initial_position)

    adapted_step_size = tuned_params["step_size"]
    inverse_mass_matrix = tuned_params["inverse_mass_matrix"]

    if verbose:
        print(f"  Adapted step size: {float(adapted_step_size):.6f}")
        print(f"  Inverse mass matrix shape: {inverse_mass_matrix.shape}")

    # --- Production sampling ---
    if verbose:
        print("Running production sampling...")

    kernel = blackjax.nuts(
        log_posterior_fn,
        step_size=adapted_step_size,
        inverse_mass_matrix=inverse_mass_matrix,
    )

    @jax.jit
    def one_step(state, rng_key):
        state, info = kernel.step(rng_key, state)
        return state, (state, info)

    # Run the chain
    rng_key, sample_key = jax.random.split(rng_key)
    keys = jax.random.split(sample_key, num_samples)

    state = last_state
    all_states = []
    all_info = []

    # Use jax.lax.scan for efficient sampling
    def scan_fn(state, key):
        state, info = kernel.step(key, state)
        return state, (state.position, state.logdensity, info.num_integration_steps,
                       info.is_divergent, info.acceptance_rate)

    final_state, (positions, log_densities, num_steps,
                  divergences, acceptance_rates) = jax.lax.scan(
        scan_fn, last_state, keys)

    t_end = time.time()
    duration = t_end - t_start

    if verbose:
        mean_accept = float(jnp.mean(acceptance_rates))
        n_divergent = int(jnp.sum(divergences))
        print(f"  Mean acceptance rate: {mean_accept:.3f}")
        print(f"  Divergences: {n_divergent} / {num_samples}")
        print(f"  Wall time: {duration:.1f}s")

    result = {
        "samples": np.array(positions),
        "log_posterior": np.array(log_densities),
        "step_size": float(adapted_step_size),
        "inverse_mass_matrix": np.array(inverse_mass_matrix),
        "acceptance_rate": np.array(acceptance_rates),
        "num_steps": np.array(num_steps),
        "divergences": np.array(divergences),
    }

    return result, duration
