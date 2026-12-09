"""
jax_batched.py -- batched NUTS chains at fixed temperatures (experimental).

``B`` chains advance in lockstep through one vmapped NUTS kernel, each with
its own start, its own inverse temperature ``beta`` (target ``prior x
likelihood**beta``) and its own step size (dual averaging during warmup).
They share the sampling coordinates (reference centring, ``mass_chol``,
coarse correction) of :func:`~spased.fitting.jax_sampling.run_jax_nuts`, and
can run the same collective slice moves. With the photometry emulator one
GPU evaluates many chains for little more than the cost of one (69x69:
3.2 ms per chain at B = 1, 0.62 at B = 16).

Written for the fixed-temperature exploration test in
todo/mcmc_investigation_new.md: at which temperature, if any, do chains from
different starts explore the same distribution of the regional summaries?
:func:`compare_starts` answers that from the result.

Lockstep cost: NUTS builds trees of different lengths in different chains;
the batch waits for the longest. ``result["lockstep_efficiency"]`` (mean /
max leapfrog steps per iteration) measures the loss.
"""

import os
import pickle
import time

import numpy as np
import jax
import jax.numpy as jnp
import blackjax

from ..priors import SpatialPriorSet
from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity

__all__ = ["run_batched_nuts", "compare_starts", "global_sampler_preflight"]


def run_batched_nuts(observations, model, sps, init_thetas, spatial_priors=None,
                     beta=1.0, mass_chol=None, coarse_correction=None,
                     shared_coupling=None, amplitude_map=None, num_warmup=300, num_samples=500, initial_step_size=0.05,
                     target_acceptance=0.8, max_tree_depth=10,
                     slice_moves="auto", slice_patterns_per_sweep=5, slice_width=0.1,
                     slice_max_steps=8, regions=None, keep_every=10,
                     time_budget=None, checkpoint_path=None, checkpoint_every=100,
                     rng_seed=0, verbose=None):
    """Run ``B`` NUTS chains in lockstep at fixed temperatures.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        As for :func:`run_jax_nuts`. Sampling is centred on ``model.theta``
        (the reference the transforms were built at).
    init_thetas : (B, ndim) array
        Physical starting points, e.g. multistart optima or exact prior draws.
    beta : float or (B,) array
        Inverse temperature of each chain. Default 1.
    mass_chol, coarse_correction, shared_coupling, amplitude_map :
        Shared transforms (``prepare_sampling``); for one temperature far
        from 1 build them with ``beta=`` (``estimate_gn_block_diag_imm_fast``,
        ``estimate_coarse_correction``), or take one band of
        ``build_tempered_preconditioners``.
    num_warmup, num_samples : int
        Iterations with step-size adaptation (per chain, dual averaging), then
        with the averaged step sizes fixed.
    slice_moves : "auto", True, None, dict or ndarray
        Collective slice moves after every iteration, as in ``run_jax_nuts``
        (in physical coordinates on each chain's tempered density).
    regions : dict, optional
        Regions for the regional-mean summaries (default: core/mid/outer).
    keep_every : int
        Keep every n-th production draw (physical) in ``samples``.
    time_budget : float, optional
        Seconds; stop after the iteration that exceeds it (the result says so).
    checkpoint_path : str, optional
        Pickle the partial result there every ``checkpoint_every`` iterations.

    Returns
    -------
    dict
        ``summaries`` (n_iter, B, n_summ) regional means per iteration,
        ``summary_names``, ``log_likelihood`` (n_iter, B; relative to the
        reference), ``samples`` (n_kept, B, ndim), ``beta``, ``step_size``
        (B,), ``acceptance``, ``n_leapfrog``, ``divergent`` (n_iter, B),
        ``lockstep_efficiency`` (n_iter,), ``seconds`` (n_iter,),
        ``n_warmup`` (iterations of warmup actually run), ``position``
        (final sampling coordinates) and ``stopped_early``.
    """
    from ..fitting.jax_sampling import (_tempered_log_posterior, _physical_move_box,
                               _slice_sweep, make_slice_patterns)
    from ..fitting.diagnostics import summary_matrix
    from blackjax.adaptation.step_size import dual_averaging_adaptation

    lvl = verbosity(verbose, model)
    if spatial_priors is not None and not isinstance(spatial_priors, SpatialPriorSet):
        spatial_priors = SpatialPriorSet(spatial_priors)
    dtype = _float_dtype()
    init_thetas = np.atleast_2d(np.asarray(init_thetas, dtype=float))
    B, ndim = init_thetas.shape
    if ndim != model.ndim:
        raise ValueError(f"init_thetas must have {model.ndim} columns")
    betas = np.broadcast_to(np.asarray(beta, dtype=float), (B,)).copy()

    lp, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors, mass_chol=mass_chol,
        coarse_correction=coarse_correction, shared_coupling=shared_coupling,
        amplitude_map=amplitude_map, u_ref="init")
    log_like = lp.log_likelihood
    phys = lp.physical
    lo_m, hi_m = _physical_move_box(phys.bounds)
    imm = jnp.ones(ndim, dtype=dtype)

    def logdensity_for(b):
        def logdens(u):
            # one evaluation of the sampling transform for both parts
            a, v = lp.log_prior_and_likelihood(u)
            return a + b * v
        return logdens

    def init_one(u, b):
        return blackjax.mcmc.nuts.init(u, logdensity_for(b))

    def step_one(key, state, eps, b):
        kernel = blackjax.nuts(logdensity_for(b), eps, imm,
                               max_num_doublings=int(max_tree_depth))
        return kernel.step(key, state)

    init_b = jax.jit(jax.vmap(init_one))
    step_b = jax.jit(jax.vmap(step_one))

    # collective slice moves on each chain's tempered physical density
    slice_b = None
    if isinstance(slice_moves, str):
        if slice_moves != "auto":
            raise ValueError(f"slice_moves: unknown option {slice_moves!r}")
        slice_moves = True if any(n in model.theta_index
                                  for n in model.layout.spatial_names) else None
    if slice_moves is not None and slice_moves is not False:
        if slice_moves is True:
            slice_moves = make_slice_patterns(model)
        P = np.asarray(slice_moves["patterns"] if isinstance(slice_moves, dict)
                       else slice_moves, dtype=np.float32)
        P_j = jnp.asarray(P, dtype=dtype)
        n_per = int(max(1, min(slice_patterns_per_sweep, P.shape[0])))
        w_j = jnp.asarray(slice_width, dtype=dtype)

        def slice_one(key, u, b):
            theta = constrain_fn(u)
            dens = lambda th: phys.log_prior(th) + b * phys.log_likelihood(th)
            theta_new, _, _ = _slice_sweep(key, theta, P_j, n_per, dens, lo_m, hi_m,
                                           w_j, int(slice_max_steps))
            return u + (unconstrain_fn(theta_new) - unconstrain_fn(theta))

        slice_b = jax.jit(jax.vmap(slice_one))

    A, snames = summary_matrix(model, regions=regions)
    A_j = jnp.asarray(A, dtype=dtype)

    @jax.jit
    def observe(U, b):
        th = jax.vmap(constrain_fn)(U)
        return th @ A_j, jax.vmap(log_like)(U), th

    da_init, da_update, da_final = dual_averaging_adaptation(target_acceptance)
    da_state = jax.vmap(lambda _: da_init(jnp.asarray(initial_step_size, dtype)))(
        jnp.arange(B))
    da_update_b = jax.jit(jax.vmap(da_update))
    da_final_b = jax.jit(jax.vmap(da_final))

    b_j = jnp.asarray(betas, dtype=dtype)
    U = jax.vmap(unconstrain_fn)(jnp.asarray(init_thetas, dtype=dtype))
    states = init_b(U, b_j)
    if not np.all(np.isfinite(np.asarray(states.logdensity))):
        raise FloatingPointError("run_batched_nuts: non-finite log density at a start "
                                 "(outside the prior box?)")

    key = jax.random.PRNGKey(int(rng_seed))
    n_total = int(num_warmup) + int(num_samples)
    rec = {k: [] for k in ("summaries", "log_likelihood", "acceptance", "n_leapfrog",
                           "divergent", "lockstep_efficiency", "seconds")}
    samples = []
    eps = jnp.exp(da_state.log_step_size)
    eps_final = None
    t_start = time.time()
    stopped = False
    n_warm_done = 0

    def result(final=False):
        out = {k: np.asarray(v) for k, v in rec.items()}
        out.update({"summary_names": snames, "beta": betas,
                    "samples": (np.stack(samples) if samples
                                else np.zeros((0, B, ndim), np.float32)),
                    "step_size": np.asarray(eps_final if eps_final is not None else eps),
                    "n_warmup": n_warm_done, "position": np.asarray(states.position),
                    "stopped_early": stopped, "u_ref": lp.u_ref,
                    "keep_every": int(keep_every)})
        return out

    bar = None
    if lvl >= 1:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=n_total, desc=f"batched NUTS ({B} chains)")
        except ImportError:
            pass
    for i in range(n_total):
        t0 = time.time()
        key, k_nuts, k_slice = jax.random.split(key, 3)
        warm = i < int(num_warmup)
        if not warm and eps_final is None:
            eps_final = da_final_b(da_state)
            eps = eps_final
        states, info = step_b(jax.random.split(k_nuts, B), states, eps, b_j)
        if warm:
            da_state = da_update_b(da_state, info.acceptance_rate)
            eps = jnp.exp(da_state.log_step_size)
        if slice_b is not None:
            U = slice_b(jax.random.split(k_slice, B), states.position, b_j)
            states = init_b(U, b_j)
        S, LL, TH = observe(states.position, b_j)
        nl = np.asarray(info.num_integration_steps)
        rec["summaries"].append(np.asarray(S))
        rec["log_likelihood"].append(np.asarray(LL))
        rec["acceptance"].append(np.asarray(info.acceptance_rate))
        rec["n_leapfrog"].append(nl)
        rec["divergent"].append(np.asarray(info.is_divergent))
        rec["lockstep_efficiency"].append(float(nl.mean() / max(nl.max(), 1)))
        if warm:
            n_warm_done = i + 1
        elif (i - int(num_warmup)) % int(keep_every) == 0:
            samples.append(np.asarray(TH, dtype=np.float32))
        rec["seconds"].append(time.time() - t0)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(refresh=False,
                            accept=f"{np.mean(rec['acceptance'][-20:]):.2f}",
                            n_leap=f"{nl.mean():.0f}/{nl.max()}",
                            lockstep=f"{np.mean(rec['lockstep_efficiency'][-20:]):.2f}",
                            div=int(np.sum(rec["divergent"])))
        if checkpoint_path and (i + 1) % int(checkpoint_every) == 0:
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(result(), f)
            os.replace(tmp, checkpoint_path)
        if time_budget is not None and time.time() - t_start > float(time_budget):
            stopped = True
            break
    if bar is not None:
        bar.close()
    out = result(final=True)
    if checkpoint_path:
        with open(checkpoint_path, "wb") as f:
            pickle.dump(out, f)
    if lvl >= 1:
        n_it = len(rec["seconds"])
        sec = np.asarray(rec["seconds"])
        nl = np.asarray(rec["n_leapfrog"], dtype=float)
        print(f"[batched NUTS] {n_it} iterations ({n_warm_done} warmup) in "
              f"{sec.sum() / 60:.1f} min{' (time budget reached)' if stopped else ''}: "
              f"{sec.mean():.2f} s per iteration, leapfrog mean {nl.mean():.0f} / "
              f"max per iteration {nl.max(axis=1).mean():.0f} (lockstep efficiency "
              f"{np.mean(rec['lockstep_efficiency']):.2f}), "
              f"{int(np.sum(rec['divergent']))} divergences")
        for b in np.unique(betas):
            sel = betas == b
            print(f"   beta {b:g}: step size {np.asarray(out['step_size'])[sel].round(4)}, "
                  f"acceptance {np.mean(np.asarray(rec['acceptance'])[n_warm_done:, sel]) if n_it > n_warm_done else np.nan:.2f}")
    return out


def compare_starts(result, burn=None, by_beta=True, n_show=8, verbose=True):
    """Do chains from different starts explore the same distribution?

    For each temperature (chains with equal ``beta``), the rank-normalized
    split R-hat across chains of every regional summary over the production
    iterations (or after ``burn``), the per-chain means of the worst
    summaries, and of the log-likelihood. R-hat near 1 indicates agreement
    in these measured summaries over the retained window, not proof of
    global exploration or unimodality. Disagreement alone does not establish
    distinct posterior modes.

    Returns
    -------
    dict beta -> {"rhat" (n_summ,), "names", "chain_means" (B_beta, n_summ),
    "loglike_rhat"}
    """
    from ..fitting.diagnostics import split_rhat
    S = np.asarray(result["summaries"], dtype=float)          # (n_iter, B, n_summ)
    LL = np.asarray(result["log_likelihood"], dtype=float)
    names = list(result["summary_names"])
    start = int(result["n_warmup"]) if burn is None else int(burn)
    S, LL = S[start:], LL[start:]
    betas = np.asarray(result["beta"], dtype=float)
    out = {}
    groups = np.unique(betas) if by_beta else [None]
    for b in groups:
        sel = np.ones(len(betas), bool) if b is None else betas == b
        if S.shape[0] < 8 or sel.sum() < 2:
            continue
        rh = np.array([split_rhat(S[:, sel, k].T) for k in range(S.shape[2])])
        rl = split_rhat(LL[:, sel].T)
        means = S[:, sel].mean(axis=0)
        out[b] = {"rhat": rh, "names": names, "chain_means": means, "loglike_rhat": rl}
        if verbose:
            order = np.argsort(-np.nan_to_num(rh, nan=np.inf))[:n_show]
            print(f"[compare starts] beta {b if b is not None else 'all'}: "
                  f"{int(sel.sum())} chains, {S.shape[0]} iterations; max R-hat "
                  f"{np.nanmax(rh):.2f} (log-likelihood {rl:.2f}); worst summaries, "
                  "per-chain means:")
            for k in order:
                print(f"   {names[k]:>18s}  R-hat {rh[k]:6.2f}  "
                      + "  ".join(f"{v:8.3g}" for v in means[:, k]))
    return out


def global_sampler_preflight(observations, model, sps, spatial_priors=None,
                             build_emulator=True, n_random=4000, verbose=True):
    """Can the global-sampling tools run on this model? One report per image.

    Checks, with the same rules for every image: (1) exact independent prior
    draws (the reference for tempering / replica exchange; which prior
    structure blocks them otherwise), (2) the photometry emulator (builds, its
    terms, accuracy at random points over the prior box), (3) the free
    parameter families (shared spectral parameters, multi-component
    parameters, AGN amplitudes) so unsupported combinations show up before a
    long run.

    Returns
    -------
    dict
        ``exact_prior`` (bool), ``exact_prior_reason`` (str or None),
        ``emulator`` (PhotometryEmulator or None), ``emulator_error`` (str or
        None), ``emulator_accuracy`` (validation dict or None), ``free``
        (name -> (scope, components)).
    """
    from ..fitting.prior_draws import _exact_prior_plan, _as_prior_set
    from ..models.photometry_emulator import (build_photometry_emulator,
                                              validate_photometry_emulator)
    layout = model.layout
    out = {"free": {}}
    for name in model.theta_index:
        spatial = name in layout.spatial_names
        out["free"][name] = ("spatial" if spatial else "shared",
                             int(layout.n_per_pixel[name]) if spatial else
                             int(np.size(model.params[name])))
    plan, reason = _exact_prior_plan(model, _as_prior_set(spatial_priors))
    out["exact_prior"] = plan is not None
    out["exact_prior_reason"] = reason
    out["emulator"], out["emulator_error"], out["emulator_accuracy"] = None, None, None
    if build_emulator:
        saved = getattr(model, "emulator", None)
        model.emulator = None
        try:
            emu = build_photometry_emulator(model, observations, sps, verbose=False)
            out["emulator"] = emu
            out["emulator_accuracy"] = validate_photometry_emulator(
                emu, model, observations, sps, n_random=n_random, verbose=False)
        except (NotImplementedError, ValueError, FloatingPointError) as exc:
            out["emulator_error"] = f"{type(exc).__name__}: {exc}"
        finally:
            model.emulator = saved
    if verbose:
        print("[preflight] free parameters: " + ", ".join(
            f"{k} ({v[0]}{'' if v[0] == 'shared' and v[1] == 1 else f' x{v[1]}'})"
            for k, v in out["free"].items()))
        print("[preflight] exact prior draws (reference for tempering): "
              + ("yes" if out["exact_prior"] else f"NO - {reason}"))
        if out["emulator"] is not None:
            print("[preflight] emulator: " + out["emulator"].describe().replace("\n", "\n    "))
            acc = out["emulator_accuracy"]["random"]
            print("[preflight] emulator error at random points over the prior box, every "
                  "band: |dF| in units of the band's smallest pixel sigma where F < 10 sigma, "
                  "|d ln F| where F >= sigma:")
            for b, name in enumerate(out["emulator"].band_names):
                print(f"   {name:>12s}  F < 10 sigma ({100 * acc['faint_fraction'][b]:.0f}%): "
                      f"|dF|/sigma p99 {acc['dsigma_p99'][b]:.1e} max {acc['dsigma_max'][b]:.1e};"
                      f"  F >= sigma ({100 * acc['measurable_fraction'][b]:.0f}%): |d ln F| p99 "
                      f"{acc['p99'][b]:.1e} max {acc['max'][b]:.1e}")
        elif build_emulator:
            print(f"[preflight] emulator: not available - {out['emulator_error']}")
    return out
