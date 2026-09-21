"""
jax_chees.py -- Adaptive HMC via ChEES for Prospector 2D.

ChEES (Hoffman+ 2021) adapts the HMC trajectory length and step size
on the fly across a population of parallel chains, sidestepping the
NUTS treedepth ceiling.

Use this only if NUTS still hits ``max_tree_depth`` after warmup.
ChEES adds memory cost (multiple chains held in parallel) and another
moving part.
"""

import time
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
from ..utils.jax_dtype import float_dtype as _float_dtype
from .jax_sampling import _constrain_samples_on_cpu


__all__ = ["run_jax_chees"]


def run_jax_chees(observations, model, sps,
                  spatial_priors=None,
                  num_chains=8,
                  num_warmup=500,
                  num_samples=1000,
                  initial_step_size=0.01,
                  target_acceptance=0.65,
                  initial_inverse_mass_matrix=None,
                  whiten_gmrf=None,
                  mass_chol=None,
                  center_at_init=True,
                  rng_seed=0,
                  init_jitter=0.1,
                  verbose=True,
                  **kwargs):
    """Run BlackJAX ChEES-HMC sampling on the JAX scene model.

    Adapts dynamic-HMC step size and trajectory length across
    ``num_chains`` parallel chains during warmup, then runs production
    with the tuned parameters.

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

    initial_inverse_mass_matrix : array-like, optional
        Identity vector or matrix. BlackJAX ChEES adaptation currently fixes
        the warmup metric to identity, so non-identity values are rejected to
        avoid using inconsistent metrics for warmup and production. If None,
        defaults to ``jnp.ones(ndim)``.

    whiten_gmrf : dict, optional
        Forwarded to :func:`JaxSceneModel.build_log_posterior_fn` to
        enable 2D-DCT GMRF whitening of named spatial parameters.

    mass_chol : ndarray, optional
        Forwarded to :func:`JaxSceneModel.build_log_posterior_fn` to
        enable per-pixel block-IMM reparameterization. When supplied
        without ``initial_inverse_mass_matrix``, the sampler IMM
        defaults to identity (the block IMM is already absorbed).

    center_at_init : bool, optional
        If True (default), recenter the sampling space and likelihood on
        the model's current ``theta`` (delta-chi2 form; see
        ``JaxSceneModel.build_log_posterior_fn``). Posterior unchanged;
        ``log_posterior`` values are relative to the reference (the
        dropped constant is returned as ``"lnp_offset"``).

    init_jitter : float, optional
        Std of Gaussian jitter on per-chain inits. Default 0.1.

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

    log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors,
        whiten_gmrf=whiten_gmrf, mass_chol=mass_chol,
        u_ref="init" if center_at_init else None)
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
        if u_ref is not None:
            bits.append(f"centered at reference (lnp offset {lnp_offset:+.4e})")
        print("Reparameterization: " + "; ".join(bits))

    ndim = model.ndim
    if verbose:
        print(f"JAX ChEES-HMC: {ndim} parameters, {num_chains} chains, "
              f"{num_warmup} warmup + {num_samples} samples/chain")

    rng_key = jax.random.PRNGKey(rng_seed)

    # BlackJAX 1.x ChEES adaptation fixes the warmup metric to identity and
    # does not accept a user metric.  Refuse a different production metric:
    # adapting one geometry and sampling another invalidates the tuning.
    if initial_inverse_mass_matrix is None:
        # mass_chol absorbs the block IMM; identity is the right default.
        inverse_mass_matrix = jnp.ones(ndim, dtype=_float_dtype())
        imm_source = ("identity (mass_chol active)" if mass_chol is not None
                      else "ones")
    else:
        inverse_mass_matrix = jnp.asarray(initial_inverse_mass_matrix,
                                          dtype=_float_dtype())
        imm_source = f"user-supplied {tuple(inverse_mass_matrix.shape)}"
        supplied = np.asarray(initial_inverse_mass_matrix)
        identity = (np.ones(ndim) if supplied.ndim == 1 else np.eye(ndim))
        if supplied.shape != identity.shape or not np.allclose(supplied, identity):
            raise ValueError(
                "BlackJAX ChEES adaptation uses an identity inverse mass "
                "matrix during warmup; a non-identity "
                "initial_inverse_mass_matrix cannot be used consistently")

    # ---- Initial positions for parallel chains ----
    rng_key, init_key = jax.random.split(rng_key)
    # Build inits from current model.theta in unconstrained coordinates.
    base = unconstrain_fn(jnp.array(model.theta, dtype=_float_dtype()))
    jitter = jax.random.normal(init_key, (num_chains, ndim),
                                dtype=_float_dtype()) * init_jitter
    initial_positions = base[None, :] + jitter
    if verbose:
        print(f"  Initialized from model.theta + jitter (std={init_jitter})")
        print(f"  Inverse mass matrix: {imm_source}")

    t_start = time.time()

    # ---- ChEES warmup adaptation ----
    if verbose:
        print("Running ChEES adaptation...")

    try:
        import optax
        optim = optax.adam(1e-3)
    except ImportError:
        optim = None

    warmup = blackjax.chees_adaptation(
        log_posterior_fn,
        num_chains=num_chains,
        target_acceptance_rate=target_acceptance,
    )

    rng_key, warmup_key = jax.random.split(rng_key)
    run_kwargs = dict(
        step_size=initial_step_size,
        num_steps=num_warmup,
    )
    if optim is not None:
        run_kwargs["optim"] = optim

    (last_states, tuned_params), warmup_info = warmup.run(
        warmup_key, initial_positions, **run_kwargs)

    if verbose:
        print(f"  ChEES tuned_params keys: {list(tuned_params.keys())}")

    adapted_step_size = float(np.asarray(tuned_params["step_size"]).mean())
    if "trajectory_length" in tuned_params:
        trajectory_length = float(np.asarray(tuned_params["trajectory_length"]).mean())
    elif "integration_steps" in tuned_params:
        trajectory_length = float(np.asarray(tuned_params["integration_steps"]).mean()) * adapted_step_size
    elif "integration_steps_fn" in tuned_params:
        fn = tuned_params["integration_steps_fn"]
        next_arg_fn = tuned_params["next_random_arg_fn"]
        arg = jnp.asarray(0, dtype=jnp.int32)
        steps_list = []
        for _ in range(64):
            steps_list.append(int(fn(arg)))
            arg = next_arg_fn(arg)
        steps_samples = np.asarray(steps_list)
        mean_steps = float(steps_samples.mean())
        trajectory_length = mean_steps * adapted_step_size
    else:
        trajectory_length = float("nan")
        steps_samples = None
    if verbose:
        print(f"  Adapted step size: {adapted_step_size:.3e}")
        print(f"  Adapted trajectory length: {trajectory_length:.3e}")
        if "integration_steps_fn" in tuned_params:
            print(f"  Integration steps: mean={mean_steps:.1f}, "
                  f"range=[{steps_samples.min()}, {steps_samples.max()}], "
                  f"median={int(np.median(steps_samples))}")

    # ---- Production sampling ----
    if verbose:
        print("Running production sampling...")

    # Handle different trajectory_length key names across BlackJAX versions
    traj_len = tuned_params.get("trajectory_length",
                                tuned_params.get("integration_steps", 1.0))

    kernel = blackjax.dynamic_hmc(
        log_posterior_fn,
        step_size=tuned_params["step_size"],
        inverse_mass_matrix=inverse_mass_matrix,
        next_random_arg_fn=tuned_params["next_random_arg_fn"],
        integration_steps_fn=tuned_params["integration_steps_fn"],
    )

    if verbose and HAS_TQDM:
        pbar = _tqdm(total=num_samples, desc="ChEES production sampling")

        def pbar_callback(step):
            pbar.update(1)

        def scan_fn(states, xs):
            step_idx, key = xs
            keys = jax.random.split(key, num_chains)
            new_states, infos = jax.vmap(kernel.step)(keys, states)
            jax.debug.callback(pbar_callback, step_idx)
            return new_states, (new_states.position, new_states.logdensity,
                                 infos.acceptance_rate, infos.is_divergent)
    else:
        def scan_fn(states, key):
            keys = jax.random.split(key, num_chains)
            new_states, infos = jax.vmap(kernel.step)(keys, states)
            return new_states, (new_states.position, new_states.logdensity,
                                 infos.acceptance_rate, infos.is_divergent)

    rng_key, sample_key = jax.random.split(rng_key)
    keys = jax.random.split(sample_key, num_samples)

    # For verbose mode, scan expects (step_idx, key) tuples
    if verbose and HAS_TQDM:
        sample_xs = (jnp.arange(num_samples), keys)
    else:
        sample_xs = keys

    final_states, (positions, log_densities, accept, div) = jax.lax.scan(
        scan_fn, last_states, sample_xs)

    if verbose and HAS_TQDM:
        pbar.close()

    # Move results to CPU to free GPU memory, then reorder to chain-major.
    # Original layout from scan is (num_samples, num_chains, ...); use numpy
    # transpose to keep arrays on host (jnp.transpose would push back to GPU).
    positions = np.transpose(np.asarray(positions), (1, 0, 2))
    log_densities = np.transpose(np.asarray(log_densities), (1, 0))
    accept = np.transpose(np.asarray(accept), (1, 0))
    div = np.transpose(np.asarray(div), (1, 0))

    duration = time.time() - t_start

    # Map every sample (in unconstrained space) back to physical params.
    # Run on CPU: a vmapped (num_chains*num_samples, ndim) allocation can
    # OOM the GPU, and constrain is cheap element-wise math.
    if verbose:
        print("Constraining samples to physical space (on CPU)...")

    # Preserve the sampling precision through the nonlinear constraint map.
    flat = positions.reshape(num_chains * num_samples, ndim)
    constrained_flat = _constrain_samples_on_cpu(flat, constrain_fn)
    constrained = constrained_flat.reshape(num_chains, num_samples, ndim)

    if verbose:
        print(f"  Mean acceptance rate: {float(np.mean(accept)):.3f}")
        print(f"  Total divergences: {int(np.sum(div))}")
        print(f"  Wall time: {duration:.1f}s")

    return {
        "samples": constrained,
        "log_posterior": log_densities,
        "step_size": adapted_step_size,
        "trajectory_length": trajectory_length,
        "inverse_mass_matrix": np.asarray(inverse_mass_matrix),
        "acceptance_rate": accept,
        "divergences": div,
        "u_ref": u_ref,
        "lnp_offset": lnp_offset,
    }, duration
