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
    from tqdm.auto import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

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

    # Check if BlackJAX supports progress_bar in window_adaptation
    warmup_kwargs = dict(
        initial_step_size=initial_step_size,
        target_acceptance_rate=target_acceptance,
    )
    sig = inspect.signature(blackjax.window_adaptation)
    if "progress_bar" in sig.parameters:
        warmup_kwargs["progress_bar"] = verbose and HAS_TQDM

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

    # Run the chain
    rng_key, sample_key = jax.random.split(rng_key)
    keys = jax.random.split(sample_key, num_samples)

    state = last_state

    # Use jax.lax.scan for efficient sampling
    def scan_fn(state, key):
        state, info = kernel.step(key, state)
        return state, (state.position, state.logdensity, info.num_integration_steps,
                       info.is_divergent, info.acceptance_rate)

    # Sample in batches to allow progress updates
    batch_size = min(50, num_samples)
    n_batches = (num_samples + batch_size - 1) // batch_size

    all_positions = []
    all_log_densities = []
    all_num_steps = []
    all_divergences = []
    all_acceptance = []

    if verbose and HAS_TQDM:
        pbar = tqdm(total=num_samples, desc="Sampling", unit="samples")
    else:
        pbar = None

    state = last_state
    for batch_idx in range(n_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, num_samples)
        batch_keys = keys[batch_start:batch_end]

        state, (positions, log_densities, num_steps,
                divergences, acceptance_rates) = jax.lax.scan(
            scan_fn, state, batch_keys)

        all_positions.append(np.array(positions))
        all_log_densities.append(np.array(log_densities))
        all_num_steps.append(np.array(num_steps))
        all_divergences.append(np.array(divergences))
        all_acceptance.append(np.array(acceptance_rates))

        if pbar is not None:
            pbar.update(batch_end - batch_start)
            # Show running stats in postfix
            n_div = sum(d.sum() for d in all_divergences)
            mean_acc = np.mean(np.concatenate(all_acceptance))
            pbar.set_postfix({"div": int(n_div), "acc": f"{mean_acc:.2f}"})

    if pbar is not None:
        pbar.close()

    positions = np.concatenate(all_positions, axis=0)
    log_densities = np.concatenate(all_log_densities, axis=0)
    num_steps = np.concatenate(all_num_steps, axis=0)
    divergences = np.concatenate(all_divergences, axis=0)
    acceptance_rates = np.concatenate(all_acceptance, axis=0)

    t_end = time.time()
    duration = t_end - t_start

    if verbose:
        mean_accept = float(np.mean(acceptance_rates))
        n_divergent = int(np.sum(divergences))
        print(f"  Mean acceptance rate: {mean_accept:.3f}")
        print(f"  Divergences: {n_divergent} / {num_samples}")
        print(f"  Wall time: {duration:.1f}s")

    result = {
        "samples": positions,
        "log_posterior": log_densities,
        "step_size": float(adapted_step_size),
        "inverse_mass_matrix": np.array(inverse_mass_matrix),
        "acceptance_rate": acceptance_rates,
        "num_steps": num_steps,
        "divergences": divergences,
    }

    return result, duration
