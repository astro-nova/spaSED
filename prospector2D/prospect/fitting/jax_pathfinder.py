"""
jax_pathfinder.py -- BlackJAX Pathfinder warm-start for NUTS.

Pathfinder (Zhang+ 2021) runs L-BFGS optimization and uses the inverse
Hessian estimate at each iteration to construct a Gaussian approximation
to the posterior. The best Gaussian (by ELBO) yields approximate
posterior samples and a covariance matrix that can be used as a NUTS
inverse mass matrix.

This sidesteps the slow window-adaptation phase that dominates warmup
when the posterior is strongly correlated: L-BFGS picks up the dominant
correlation modes in tens of optimizer iterations, where empirical mass
matrix estimation needs hundreds of effective samples.

Use the returned dict with ``run_jax_nuts(..., pathfinder_result=...)``.
"""

import time
import numpy as np

import jax
import jax.numpy as jnp
import blackjax

from ..models.spatial_priors import SpatialPriorSet


__all__ = ["run_pathfinder"]


def run_pathfinder(observations, model, sps,
                   spatial_priors=None,
                   num_paths=4,
                   num_samples_per_path=200,
                   num_cov_samples=None,
                   pathfinder_maxiter=200,
                   maxcor=10,
                   maxls=20,
                   ftol=1e-5,
                   gtol=1e-8,
                   init_jitter=0.5,
                   ridge=1e-6,
                   rng_seed=0,
                   verbose=True):
    """Run multi-path Pathfinder VI to warm-start NUTS.

    For each of ``num_paths`` random initializations, runs L-BFGS to
    construct a Gaussian approximation to the posterior. The path with
    the highest ELBO is selected; its empirical mean and covariance
    (computed from samples drawn from the analytic Gaussian) are
    suitable as a NUTS init point and inverse mass matrix.

    Parameters
    ----------
    observations : list of ImageObservation
    model : JaxSceneModel
    sps : JaxSpeculatorBasis
    spatial_priors : SpatialPriorSet or list, optional

    num_paths : int, optional
        Number of independent L-BFGS runs from perturbed inits. Best
        ELBO wins. Default 4.

    num_samples_per_path : int, optional
        Number of samples drawn from each path's Gaussian during
        Pathfinder's internal ELBO evaluation. Default 200.

    num_cov_samples : int or None, optional
        Number of samples drawn from the winning Gaussian to build the
        empirical covariance handed to NUTS. Defaults to
        ``max(2 * ndim, 2000)`` so the empirical covariance is
        full-rank.

    pathfinder_maxiter : int, optional
        L-BFGS iteration cap per path. Default 200.

    maxcor : int, optional
        L-BFGS history rank — also caps the rank of the off-diagonal
        correction in the Gaussian approximation. Default 10.

    maxls : int, optional
        Maximum line search iterations per L-BFGS step. **This is the
        dominant memory lever**: the inner line search is a
        ``lax.scan`` of length ``maxls`` holding the forward model's
        activation buffers, so memory scales linearly with ``maxls``.
        BlackJAX's default of 1000 will OOM on most realistic forward
        models. Default 20 (standard L-BFGS practice).

    init_jitter : float, optional
        Std of Gaussian noise added to ``model.theta`` (in unconstrained
        space) for paths beyond the first. Default 0.5.

    ridge : float, optional
        Diagonal regularization added to the empirical covariance,
        scaled as ``ridge * (trace/ndim) * I``, to ensure positive
        definiteness. Default 1e-6.

    rng_seed : int, optional
    verbose : bool, optional

    Returns
    -------
    result : dict
        Keys:

        - ``"mean"`` : (ndim,) mean in **unconstrained** space.
        - ``"cov"`` : (ndim, ndim) empirical covariance, ridge-regularized.
        - ``"samples_unconstrained"`` : (N, ndim) samples used for cov.
        - ``"samples_constrained"`` : (N, ndim) in physical space.
        - ``"elbos"`` : list of ELBOs across paths.
        - ``"best_path"`` : index of the winning path.
        - ``"log_posterior_at_mean"`` : float, log p(theta | data) at mean.
        - ``"constrain_fn"`` : callable, unconstrained -> physical.
        - ``"unconstrain_fn"`` : callable, physical -> unconstrained.

    duration : float
        Wall time in seconds.
    """
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)

    log_posterior_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors)

    ndim = model.ndim
    if num_cov_samples is None:
        num_cov_samples = max(2 * ndim, 2000)

    if verbose:
        print(f"Pathfinder: {ndim} parameters, {num_paths} paths, "
              f"maxiter={pathfinder_maxiter}, maxcor={maxcor}")

    base_init = unconstrain_fn(jnp.array(model.theta, dtype=jnp.float32))
    rng_key = jax.random.PRNGKey(rng_seed)

    t_start = time.time()

    # BlackJAX 1.2 exposes Pathfinder via blackjax.vi.pathfinder.
    pf = blackjax.vi.pathfinder

    states = []
    elbos = []
    for path_idx in range(num_paths):
        rng_key, jitter_key, run_key = jax.random.split(rng_key, 3)
        if verbose:
            t_path = time.time()
            print(f"  Path {path_idx}: starting "
                  f"(JIT compile may take several minutes on CPU)...",
                  flush=True)
        if path_idx == 0:
            init_pos = base_init
        else:
            init_pos = base_init + init_jitter * jax.random.normal(
                jitter_key, base_init.shape, dtype=base_init.dtype)

        try:
            state, _ = pf.approximate(
                run_key, log_posterior_fn, init_pos,
                num_samples=num_samples_per_path,
                maxiter=pathfinder_maxiter,
                maxcor=maxcor,
                maxls=maxls,
                ftol=ftol,
                gtol=gtol,
            )
        except TypeError:
            # Some BlackJAX versions don't accept all kwargs; retry minimal.
            state, _ = pf.approximate(
                run_key, log_posterior_fn, init_pos,
                num_samples=num_samples_per_path,
                maxiter=pathfinder_maxiter,
                maxcor=maxcor,
                maxls=maxls,
            )

        elbo_val = float(np.asarray(state.elbo))
        if not np.isfinite(elbo_val):
            if verbose:
                print(f"  Path {path_idx}: ELBO = {elbo_val}, skipping")
            continue
        elbos.append(elbo_val)
        states.append(state)
        if verbose:
            print(f"  Path {path_idx}: ELBO = {elbo_val:.3e} "
                  f"({time.time() - t_path:.1f}s)", flush=True)

    if not states:
        raise RuntimeError("Pathfinder failed on all paths (no finite ELBOs).")

    best_idx = int(np.argmax(elbos))
    best_state = states[best_idx]
    if verbose:
        print(f"  Best path: {best_idx} (ELBO = {elbos[best_idx]:.3e})")

    # Draw a large sample from the winning Gaussian for the covariance.
    rng_key, sample_key = jax.random.split(rng_key)
    drawn = pf.sample(sample_key, best_state, num_samples=num_cov_samples)
    # `pf.sample` may return either samples or (samples, log_q).
    if isinstance(drawn, tuple):
        samples_uncon = drawn[0]
    else:
        samples_uncon = drawn
    samples_uncon = np.asarray(samples_uncon)

    mean = samples_uncon.mean(axis=0)
    cov = np.cov(samples_uncon, rowvar=False).astype(np.float32)

    # Ridge for positive-definiteness.
    trace = float(np.trace(cov))
    if trace > 0:
        cov = cov + ridge * (trace / ndim) * np.eye(ndim, dtype=np.float32)
    else:
        cov = cov + ridge * np.eye(ndim, dtype=np.float32)

    log_posterior_at_mean = float(log_posterior_fn(jnp.array(mean, dtype=jnp.float32)))

    samples_con = np.array(jax.vmap(constrain_fn)(jnp.array(samples_uncon, dtype=jnp.float32)))

    duration = time.time() - t_start

    if verbose:
        eigs = np.linalg.eigvalsh(cov)
        cond = float(eigs[-1] / max(eigs[0], 1e-30))
        print(f"  Cov eigenvalue range: [{eigs[0]:.3e}, {eigs[-1]:.3e}]  "
              f"condition number: {cond:.3e}")
        print(f"  log p at mean: {log_posterior_at_mean:.3e}")
        print(f"  Wall time: {duration:.1f}s")

    return {
        "mean": mean.astype(np.float32),
        "cov": cov,
        "samples_unconstrained": samples_uncon,
        "samples_constrained": samples_con,
        "elbos": elbos,
        "best_path": best_idx,
        "log_posterior_at_mean": log_posterior_at_mean,
        "constrain_fn": constrain_fn,
        "unconstrain_fn": unconstrain_fn,
    }, duration
