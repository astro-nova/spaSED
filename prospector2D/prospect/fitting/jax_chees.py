"""
jax_chees.py -- Adaptive HMC via ChEES for Prospector 2D.

ChEES (Hoffman+ 2021) adapts the HMC trajectory length and step size
on the fly across a population of parallel chains, sidestepping the
NUTS treedepth ceiling. Best paired with a Pathfinder-supplied
inverse mass matrix — ChEES does not learn correlation structure.

Use this only if Pathfinder + NUTS still hits ``max_tree_depth`` after
warmup. For most problems, plain ``run_jax_nuts(pathfinder_result=...)``
is enough; ChEES adds memory cost (multiple chains held in parallel)
and another moving part.
"""

import time
import numpy as np

import jax
import jax.numpy as jnp
import blackjax

from ..models.spatial_priors import SpatialPriorSet


__all__ = ["run_jax_chees"]


def run_jax_chees(observations, model, sps,
                  spatial_priors=None,
                  num_chains=8,
                  num_warmup=500,
                  num_samples=1000,
                  initial_step_size=0.01,
                  target_acceptance=0.65,
                  rng_seed=0,
                  pathfinder_result=None,
                  init_jitter=0.1,
                  verbose=True,
                  **kwargs):
    """Run BlackJAX ChEES-HMC sampling on the JAX scene model.

    Adapts dynamic-HMC step size and trajectory length across
    ``num_chains`` parallel chains during warmup, then runs production
    with the tuned parameters. If ``pathfinder_result`` is provided, its
    covariance is used as the inverse mass matrix and chains are
    initialized from Pathfinder samples (highly recommended for
    correlation-dominated posteriors).

    Parameters
    ----------
    observations : list of ImageObservation
    model : JaxSceneModel
    sps : JaxSpeculatorBasis
    spatial_priors : SpatialPriorSet or list, optional

    num_chains : int, optional
        Number of parallel chains. ChEES needs >= 4 to estimate the
        adaptation criterion well. Default 8.

    num_warmup : int, optional
        Number of warmup adaptation steps. Default 500.

    num_samples : int, optional
        Number of production samples per chain. Default 1000.

    initial_step_size : float, optional
        Initial step size (adapted). Default 0.01.

    target_acceptance : float, optional
        Target acceptance rate. ChEES typically targets ~0.65 (lower
        than NUTS's 0.80). Default 0.65.

    pathfinder_result : dict, optional
        Output from :py:func:`run_pathfinder`. If provided: chains init
        from Pathfinder samples and the ChEES inverse mass matrix is
        Pathfinder's covariance.

    init_jitter : float, optional
        Std of Gaussian jitter on per-chain inits when not using
        Pathfinder. Default 0.1.

    rng_seed : int, optional
    verbose : bool, optional

    Returns
    -------
    result : dict
        Keys: ``samples`` (num_chains, num_samples, ndim) in physical
        space, ``log_posterior``, ``step_size``, ``trajectory_length``,
        ``inverse_mass_matrix``, ``acceptance_rate``, ``divergences``.

    duration : float
        Wall time in seconds.
    """
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    log_posterior_fn, constrain_fn, _ = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors)

    ndim = model.ndim
    if verbose:
        print(f"JAX ChEES-HMC: {ndim} parameters, {num_chains} chains, "
              f"{num_warmup} warmup + {num_samples} samples/chain")

    rng_key = jax.random.PRNGKey(rng_seed)

    # ---- Initial positions for parallel chains ----
    rng_key, init_key = jax.random.split(rng_key)
    if pathfinder_result is not None:
        pf_samples = np.asarray(pathfinder_result["samples_unconstrained"])
        if pf_samples.shape[0] < num_chains:
            raise ValueError(
                f"Pathfinder returned {pf_samples.shape[0]} samples but "
                f"{num_chains} chain inits requested. Re-run pathfinder "
                f"with num_cov_samples >= num_chains.")
        idx = np.random.default_rng(rng_seed).choice(
            pf_samples.shape[0], size=num_chains, replace=False)
        initial_positions = jnp.array(pf_samples[idx], dtype=jnp.float32)
        inverse_mass_matrix = jnp.array(pathfinder_result["cov"],
                                         dtype=jnp.float32)
        if verbose:
            print("  Initialized from Pathfinder samples")
    else:
        from ..models.spatial_priors import SpatialPriorSet  # noqa
        # Build inits from current model.theta in unconstrained space
        # (caller has already set sensible parameters).
        _, _, unconstrain_fn = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors)
        base = unconstrain_fn(jnp.array(model.theta, dtype=jnp.float32))
        jitter = jax.random.normal(init_key, (num_chains, ndim),
                                    dtype=jnp.float32) * init_jitter
        initial_positions = base[None, :] + jitter
        inverse_mass_matrix = jnp.ones(ndim, dtype=jnp.float32)
        if verbose:
            print(f"  Initialized from model.theta + jitter (std={init_jitter})")

    t_start = time.time()

    # ---- ChEES warmup adaptation ----
    if verbose:
        print("Running ChEES adaptation...")

    optim_kwargs = {}
    # ChEES needs an optax optimizer for trajectory-length adaptation.
    try:
        import optax
        optim_kwargs["optim"] = optax.adam(1e-3)
    except ImportError:
        pass  # rely on blackjax default if optax not installed

    warmup = blackjax.chees_adaptation(
        log_posterior_fn,
        num_chains=num_chains,
        target_acceptance_rate=target_acceptance,
        **optim_kwargs,
    )

    rng_key, warmup_key = jax.random.split(rng_key)
    (last_states, tuned_params), warmup_info = warmup.run(
        warmup_key, initial_positions,
        step_size=initial_step_size,
        num_steps=num_warmup,
    )

    adapted_step_size = float(np.asarray(tuned_params["step_size"]).mean())
    trajectory_length = float(np.asarray(tuned_params["trajectory_length"]).mean())
    if verbose:
        print(f"  Adapted step size: {adapted_step_size:.3e}")
        print(f"  Adapted trajectory length: {trajectory_length:.3e}")

    # ---- Production sampling ----
    if verbose:
        print("Running production sampling...")

    kernel = blackjax.dynamic_hmc(
        log_posterior_fn,
        step_size=tuned_params["step_size"],
        inverse_mass_matrix=inverse_mass_matrix,
        integration_steps_fn=lambda key: jnp.asarray(
            tuned_params["trajectory_length"] / tuned_params["step_size"],
            dtype=jnp.int32),
    )

    def one_step(states, key):
        keys = jax.random.split(key, num_chains)
        new_states, infos = jax.vmap(kernel.step)(keys, states)
        return new_states, (new_states.position, new_states.logdensity,
                             infos.acceptance_rate, infos.is_divergent)

    rng_key, sample_key = jax.random.split(rng_key)
    keys = jax.random.split(sample_key, num_samples)
    final_states, (positions, log_densities, accept, div) = jax.lax.scan(
        one_step, last_states, keys)

    # positions has shape (num_samples, num_chains, ndim).
    # Transpose to (num_chains, num_samples, ndim) for chain-major output.
    positions = jnp.transpose(positions, (1, 0, 2))
    log_densities = jnp.transpose(log_densities, (1, 0))
    accept = jnp.transpose(accept, (1, 0))
    div = jnp.transpose(div, (1, 0))

    duration = time.time() - t_start

    # Map every sample (in unconstrained space) back to physical params.
    constrained = jax.vmap(jax.vmap(constrain_fn))(positions)

    if verbose:
        print(f"  Mean acceptance rate: {float(jnp.mean(accept)):.3f}")
        print(f"  Total divergences: {int(jnp.sum(div))}")
        print(f"  Wall time: {duration:.1f}s")

    return {
        "samples": np.array(constrained),
        "log_posterior": np.array(log_densities),
        "step_size": adapted_step_size,
        "trajectory_length": trajectory_length,
        "inverse_mass_matrix": np.array(inverse_mass_matrix),
        "acceptance_rate": np.array(accept),
        "divergences": np.array(div),
    }, duration
