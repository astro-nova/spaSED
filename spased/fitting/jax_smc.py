"""
jax_smc.py -- adaptive tempered SMC (experimental benchmark).

Sequential Monte Carlo along the path

    pi_beta(x) ∝ exp(base(x) + beta * loglike(x)),   beta: 0 -> 1,

starting from particles that are exact draws of ``exp(base)``, with
Metropolis-corrected HMC rejuvenation at every temperature. Written for the
"tempered SMC versus regional NUTS" test in nuts_geometry_investigation.md;
production defaults do not use it.

- One particle already saturates the GPU, so particles are moved in small
  batches (``batch_size``, default 1); weights, resampling and tuning are
  always computed over the whole population.
- Each particle's random numbers depend only on (seed, temperature index,
  particle index), so the batch size changes memory use and nothing else
  statistically.
- Weights, ESS and the temperature bisection are computed on the host in
  float64; the forward model stays float32.

Entry points:

- :func:`tempered_smc`: the generic sampler (any ``base``/``loglike``).
- :func:`sample_joint_prior`: independent draws of the scene model's full
  joint prior (parameter priors x spatial priors, e.g. GMRF), by prior-only
  NUTS. These are the beta = 0 population for likelihood tempering.
- :func:`make_region_classifier`: assigns particles to posterior regions by
  physical summaries (regional means), with an "unclassified" bucket.
- :func:`run_tempered_smc`: the scene-model wrapper (same coordinates and
  transforms as the NUTS chains).
"""

import os
import time
import pickle

import numpy as np
import jax
import jax.numpy as jnp

from ..priors import SpatialPriorSet, GMRFPrior
from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity

__all__ = ["tempered_smc", "sample_joint_prior", "draw_exact_prior",
           "make_region_classifier",
           "summary_matrix", "run_tempered_smc", "load_smc_checkpoint"]

_HIGHEST = jax.lax.Precision.HIGHEST


# ---------------------------------------------------------------------------
# Host-side population statistics (float64)
# ---------------------------------------------------------------------------

def _log_weights(dbeta, ll):
    lw = dbeta * ll
    return np.where(np.isfinite(lw), lw, -np.inf)


def _normalized(lw):
    m = np.max(lw)
    if not np.isfinite(m):
        raise FloatingPointError("tempered_smc: every particle has a "
                                 "non-finite log-likelihood")
    w = np.exp(lw - m)
    return w / w.sum()


def _ess_fraction(w):
    return 1.0 / (len(w) * np.sum(w ** 2))


def _next_dbeta(ll, beta, target_ess):
    """Largest temperature increment with ESS >= target_ess (a fraction)."""
    remaining = 1.0 - beta
    if _ess_fraction(_normalized(_log_weights(remaining, ll))) >= target_ess:
        return remaining
    lo, hi = 0.0, remaining
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _ess_fraction(_normalized(_log_weights(mid, ll))) >= target_ess:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-12 * hi:
            break
    # lo == 0 only when even a vanishing step fails the target (non-finite
    # particles); take the tiny step and let resampling remove them.
    return lo if lo > 0 else hi


def _systematic_resample(rng, w):
    n = len(w)
    c = np.cumsum(w)
    c[-1] = 1.0
    u = (rng.uniform() + np.arange(n)) / n
    return np.minimum(np.searchsorted(c, u), n - 1)


def _logmeanexp(lw):
    m = np.max(lw)
    return float(m + np.log(np.mean(np.exp(lw - m))))


def _peak_memory_bytes():
    try:
        stats = jax.devices()[0].memory_stats() or {}
        return int(stats.get("peak_bytes_in_use", -1))
    except Exception:
        return -1


def _save_pickle(path, obj):
    tmp = f"{path}.tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def load_smc_checkpoint(path):
    """Load a checkpoint written by :func:`tempered_smc` (pass it as ``resume``)."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# Generic tempered SMC
# ---------------------------------------------------------------------------

def tempered_smc(log_base_fn, log_like_fn, init_positions, *,
                 target_ess=0.8, num_moves=2, num_leapfrog=20,
                 step_size=0.1, target_acceptance=0.7, mass="auto",
                 mass_basis=None, mass_rank=None, prior_proposal_fn=None,
                 num_imh=2, imh_min_accept=0.01, batch_size=1, rng_seed=0,
                 observe_fn=None, region_names=None, summary_names=None,
                 max_temperatures=None, time_budget=None,
                 checkpoint_path=None, checkpoint_every=1800.0,
                 resume=None, meta=None, verbose=1):
    """Adaptive tempered SMC with HMC rejuvenation.

    Targets ``pi_beta ∝ exp(log_base_fn(x) + beta * log_like_fn(x))``.
    At each temperature: choose the next beta by bisection so that the
    incremental weights keep an ESS of ``target_ess * N``; reweight
    (accumulating log Z); resample systematically over the whole population;
    optionally refresh particles with independence-Metropolis moves from the
    exact base distribution (``prior_proposal_fn``); then apply
    ``num_moves`` Metropolis-corrected HMC moves of ``num_leapfrog``
    leapfrog steps to every particle at the new beta.

    Parameters
    ----------
    log_base_fn, log_like_fn : callable
        ``x (D,) -> scalar`` JAX functions. ``init_positions`` must be exact
        (independent) draws of the normalized ``exp(log_base_fn)``; its
        normalizing constant is not needed (``log Z`` is then
        ``log E_base[exp(loglike)]``).
    init_positions : array ``(N, D)``
    target_ess : float
        ESS fraction kept per temperature. Default 0.8.
    num_moves, num_leapfrog : int
        HMC moves per temperature and leapfrog steps per move (each step is
        one gradient). Per temperature, every particle costs
        ``1 + num_moves * num_leapfrog`` gradients.
    step_size : float
        Initial leapfrog step (in units of the mass scaling); adapted after
        every temperature from the mean acceptance towards
        ``target_acceptance``, conservatively: when more than 2% of the
        moves diverged, the step drops to 0.7x and a ceiling is set at 0.9x
        the step that diverged; otherwise it changes by ``exp(acc -
        target)`` clipped to [0.5, 1.1], never above the ceiling, which
        relaxes by 5% per temperature (the stable step can change with
        beta). Each move draws its step from ``[0.8, 1.2] * step_size``.
    mass : "auto", "basis", "lowrank", "robust", "particles" or "identity"
        Inverse mass matrix ``D^1/2 (I + V (lam - 1) V^T) D^1/2``,
        re-estimated at every temperature from the reweighted population so
        it follows the changing geometry along the path.
        ``"basis"``: ``V`` spans the fixed directions ``mass_basis`` (e.g.
        map levels and the lowest spatial modes); ``lam`` is the
        population's covariance within that span (in ``D``-scaled units,
        eigenvalues shrunk for sampling noise and floored at 1); ``D`` is
        the per-coordinate variance left after removing the span. Wide
        collective directions get their population scale and the narrow
        texture its own; a diagonal metric sized to the marginal spread
        diverges along the narrow directions.
        ``"lowrank"``: ``V`` = the top ``mass_rank`` principal components
        learned from the particles. Only for ``D`` well below ``N``: with
        ``D >> N`` the sample components are mostly noise, with eigenvalues
        ~``D / N`` even for an identity covariance.
        ``"robust"``: diagonal, squared MAD scale of the resampled
        population. ``"particles"``: diagonal, reweighted variance.
        ``"auto"`` (default): ``"basis"`` if ``mass_basis`` is given, else
        ``"lowrank"`` if ``D <= N / 2``, else ``"robust"``.
    mass_basis : array ``(D, k)``, optional
        Directions for ``"basis"`` (need not be orthonormal).
    mass_rank : int, optional
        Components in the ``"lowrank"`` metric. Default ``min(32, N // 4)``.
    prior_proposal_fn : callable, optional
        ``(numpy Generator, n) -> (n, D)`` exact independent draws of the
        normalized ``exp(log_base_fn)`` (likelihood tempering from the
        prior). Enables ``num_imh`` independence-Metropolis rounds per
        temperature: propose a fresh draw ``x'`` for every particle and
        accept with probability ``min(1, exp(beta (L(x') - L(x))))`` (the
        base densities cancel). One likelihood evaluation per proposal, no
        gradients; accepted particles get a new founder id. Early in the
        path almost every proposal is accepted, which keeps the population
        diverse while the HMC moves are still poorly tuned. The rounds stop
        for good once a temperature's acceptance falls below
        ``imh_min_accept``.
    batch_size : int
        Particles moved at once (vmapped). Memory only.
    rng_seed : int
    observe_fn : callable, optional
        ``positions (n, D) device array -> dict`` with optional
        ``"labels"`` (int ``(n,)``, -1 = unclassified) and ``"summaries"``
        (``(n, m)``). Called on the population before every reweighting,
        before and after the HMC moves, and at the end; drives the
        region-occupancy log and the movement diagnostics: per summary, the
        correlation across particles between its values before and after
        a temperature's HMC moves (near 1: the moves barely change it) and
        the median absolute change in units of its population sd.
    region_names : list of str, optional
        Names of labels 0, 1, ...
    summary_names : list of str, optional
        Names of the summaries, for the log.
    max_temperatures : int, optional
        Stop (``status="incomplete"``) after this many temperatures in total.
    time_budget : float, optional
        Seconds (total over resumes); stops after the temperature that
        exceeds it.
    checkpoint_path : str, optional
        Pickle the full state there every ``checkpoint_every`` seconds and
        at the end (atomic replace). Resume with
        ``resume=load_smc_checkpoint(path)``.
    resume : dict, optional
        A checkpoint (or a previous result) to continue from. The functions
        must be the same; the RNG continues deterministically.
    meta : dict, optional
        Stored unchanged in checkpoints and the result (configuration,
        transforms).
    verbose : int

    Returns
    -------
    result : dict
        ``status`` ("complete" or "incomplete"), ``beta``, ``log_z`` (the
        accumulated estimate, relative to the constants of ``log_like_fn``),
        ``positions`` (current population, equal weights), ``log_like``,
        ``log_base``, ``founders`` (initial ancestor of each particle),
        ``history`` (one dict per temperature), ``final`` (when complete:
        the last reweighting to beta = 1 -- ``weights``, ``positions`` and
        ``labels`` before that resampling; ``region_probabilities`` is the
        sum of those normalized weights per region), ``region_occupancy``
        (label fractions of the final equal-weight population), ``n_grad``,
        ``elapsed``, ``meta`` and the settings to resume.
    """
    dtype = _float_dtype()
    lvl = verbosity(verbose)
    batch_size = int(max(1, batch_size))
    names = list(region_names or [])
    tqdm = None
    if lvl >= 1:
        try:
            from tqdm.auto import tqdm
        except ImportError:
            pass

    def _say(msg):
        if tqdm is not None:
            tqdm.write(msg)
        else:
            print(msg, flush=True)

    def _target(x, beta):
        b = log_base_fn(x)
        l = log_like_fn(x)
        return b + beta * l, (b, l)

    vg = jax.value_and_grad(_target, has_aux=True)

    def _move_one(key, x, beta, eps, d, V, lam):
        # Inverse mass M^-1 = S (I + V a V^T) S, S = diag(sqrt(d)), V with
        # orthonormal columns, a = lam - 1 >= 0 (k = 0 columns: diagonal).
        (lp, (b, l)), g = vg(x, beta)
        sd = jnp.sqrt(d)
        a = lam - 1.0
        bfac = lam ** -0.5 - 1.0

        def vt(q):
            return jnp.matmul(q, V, precision=_HIGHEST)

        def v(c):
            return jnp.matmul(V, c, precision=_HIGHEST)

        def minv(p):
            q = sd * p
            return sd * (q + v(a * vt(q)))

        def kinetic(p):
            q = sd * p
            c = vt(q)
            return 0.5 * (jnp.sum(q * q) + jnp.sum(a * c * c))

        def one_move(carry, k):
            x0, lp0, b0, l0, g0 = carry
            k_mom, k_eps, k_acc = jax.random.split(k, 3)
            e = eps * jax.random.uniform(k_eps, (), dtype, 0.8, 1.2)
            z = jax.random.normal(k_mom, x0.shape, dtype)
            p0 = (z + v(bfac * vt(z))) / sd          # p ~ N(0, M)

            def leap(_, s):
                x1, p1, lp1, b1, l1, g1 = s
                p1 = p1 + 0.5 * e * g1
                x1 = x1 + e * minv(p1)
                (lp1, (b1, l1)), g1 = vg(x1, beta)
                p1 = p1 + 0.5 * e * g1
                return x1, p1, lp1, b1, l1, g1

            x1, p1, lp1, b1, l1, g1 = jax.lax.fori_loop(
                0, num_leapfrog, leap, (x0, p0, lp0, b0, l0, g0))
            log_ratio = ((lp1 - kinetic(p1)) - (lp0 - kinetic(p0)))
            finite = jnp.isfinite(log_ratio)
            log_ratio = jnp.where(finite, log_ratio, -jnp.inf)
            acc_prob = jnp.exp(jnp.minimum(log_ratio, 0.0))
            accept = jax.random.uniform(k_acc, (), dtype) < acc_prob
            divergent = (~finite) | (log_ratio < -1000.0)
            new = jax.tree_util.tree_map(
                lambda a, c: jnp.where(accept, a, c),
                (x1, lp1, b1, l1, g1), (x0, lp0, b0, l0, g0))
            return new, (acc_prob, divergent)

        keys = jax.random.split(key, num_moves)
        (x1, _lp, b1, l1, _g), (acc, div) = jax.lax.scan(
            one_move, (x, lp, b, l, g), keys)
        jump = jnp.sqrt(jnp.mean((x1 - x) ** 2 / d))
        return x1, b1, l1, jnp.mean(acc), jnp.sum(div), jump

    move_batch = jax.jit(jax.vmap(_move_one,
                                  in_axes=(0, 0, None, None, None, None, None)))

    def _floor(var):
        tiny = jnp.asarray(1e6 * jnp.finfo(dtype).tiny, dtype)
        return jnp.maximum(var, jnp.maximum(1e-6 * jnp.median(var), tiny))

    def _spike_shrink(ev, gamma):
        """Population spike from a sample eigenvalue (unit noise; Baik &
        Silverstein): eigenvalues inside the noise bulk map to 1."""
        thr = (1.0 + jnp.sqrt(gamma)) ** 2
        t = ev + 1.0 - gamma
        spike = 0.5 * (t + jnp.sqrt(jnp.maximum(t * t - 4.0 * ev, 0.0)))
        return jnp.where(ev > thr, spike, 1.0)

    def _weighted_metric(pos, w):
        """(d, V, lam) from the reweighted population (before resampling)."""
        n_p, n_dim = pos.shape
        empty = (jnp.zeros((n_dim, 0), dtype), jnp.zeros((0,), dtype))
        if mass == "identity":
            return (jnp.ones((n_dim,), dtype),) + empty
        w_j = jnp.asarray(w, dtype=dtype)
        mu = jnp.matmul(w_j, pos, precision=_HIGHEST)
        Xw = jnp.sqrt(w_j)[:, None] * (pos - mu)
        if mass == "particles":
            return (_floor(jnp.sum(Xw ** 2, axis=0)),) + empty
        if mass == "basis":
            n_eff = 1.0 / float(np.sum(np.asarray(w) ** 2))
            P = jnp.matmul(Xw, basis_q, precision=_HIGHEST)
            Xr = Xw - jnp.matmul(P, basis_q.T, precision=_HIGHEST)
            d = _floor(jnp.sum(Xr ** 2, axis=0))
            sd = jnp.sqrt(d)
            Q, _ = jnp.linalg.qr(basis_q / sd[:, None])
            Pt = jnp.matmul(Xw / sd, Q, precision=_HIGHEST)
            ev, U = jnp.linalg.eigh(jnp.matmul(Pt.T, Pt, precision=_HIGHEST))
            lam = _spike_shrink(ev, Q.shape[1] / max(n_eff, 1.0))
            return d, jnp.matmul(Q, U, precision=_HIGHEST), jnp.maximum(lam, 1.0)
        k = int(mass_rank) if mass_rank else min(32, max(1, n_p // 4))
        k = max(0, min(k, n_p - 2, n_dim // 2))
        _, _, Vt = jnp.linalg.svd(Xw, full_matrices=False)
        Vk = Vt[:k].T
        Xr = Xw - jnp.matmul(jnp.matmul(Xw, Vk, precision=_HIGHEST), Vk.T,
                             precision=_HIGHEST)
        d = _floor(jnp.sum(Xr ** 2, axis=0))
        _, S2, Vt2 = jnp.linalg.svd(Xw / jnp.sqrt(d), full_matrices=False)
        return d, Vt2[:k].T, jnp.maximum(S2[:k] ** 2, 1.0)
    eval_batch = jax.jit(jax.vmap(lambda x: (log_base_fn(x), log_like_fn(x))))

    def _batches(n):
        for i in range(0, n, batch_size):
            idx = np.arange(i, i + batch_size)
            yield idx, np.minimum(idx, n - 1), idx < n   # padded to full size

    def _evaluate(pos, desc="[smc] initial evaluation"):
        n = pos.shape[0]
        b_out, l_out = np.empty(n), np.empty(n)
        bar = (tqdm(total=n, desc=desc, leave=False)
               if tqdm is not None else None)
        for idx, safe, valid in _batches(n):
            b, l = eval_batch(pos[safe])
            b_out[idx[valid]] = np.asarray(b, dtype=np.float64)[valid]
            l_out[idx[valid]] = np.asarray(l, dtype=np.float64)[valid]
            if bar is not None:
                bar.update(int(valid.sum()))
        if bar is not None:
            bar.close()
        return b_out, l_out

    def _observe(pos):
        if observe_fn is None:
            return None, None
        out = observe_fn(pos) or {}
        lab = out.get("labels")
        summ = out.get("summaries")
        return (None if lab is None else np.asarray(lab, dtype=int),
                None if summ is None else np.asarray(summ, dtype=np.float64))

    def _occupancy(labels, w):
        if labels is None:
            return None
        occ = {}
        for k in np.unique(labels):
            name = ("unclassified" if k < 0 else
                    (names[k] if k < len(names) else f"region {k}"))
            occ[name] = float(np.sum(w[labels == k]))
        return occ

    # ---- initial state or resume ----
    t_start = time.time()
    if resume is not None:
        st = resume
        pos = jnp.asarray(st["positions"], dtype=dtype)
        base = np.asarray(st["log_base"], dtype=np.float64)
        ll = np.asarray(st["log_like"], dtype=np.float64)
        beta, log_z = float(st["beta"]), float(st["log_z"])
        eps = float(st["step_size"])
        founders = np.array(st["founders"])
        next_founder = int(st.get("next_founder", founders.max() + 1))
        imh_on = bool(st.get("imh_on", True))
        n_forward = int(st.get("n_forward", 0))
        eps_ceiling = float(st.get("eps_ceiling", np.inf))
        prev_acc = st.get("prev_acc")
        history = list(st["history"])
        t = int(st["n_temperatures"])
        n_grad = int(st["n_grad"])
        elapsed_before = float(st["elapsed"])
        rng_seed = int(st["rng_seed"])
        final = st.get("final")
        if meta is None:
            meta = st.get("meta")
        n, ndim = pos.shape
        if lvl >= 1:
            _say(f"[smc] resuming at temperature {t}, beta = {beta:.4e}, "
                 f"log Z = {log_z:.2f}")
    else:
        pos = jnp.asarray(init_positions, dtype=dtype)
        n, ndim = pos.shape
        base, ll = _evaluate(pos)
        beta, log_z, eps = 0.0, 0.0, float(step_size)
        founders = np.arange(n)
        next_founder, imh_on, n_forward = n, True, n
        eps_ceiling, prev_acc = np.inf, None
        history, t, n_grad, elapsed_before = [], 0, 0, 0.0
        final = None
        if lvl >= 1:
            n_bad = int(np.sum(~np.isfinite(ll)))
            _say(f"[smc] {n} particles x {ndim} dims; "
                 f"{num_moves} x {num_leapfrog} leapfrog per temperature "
                 f"({n * (1 + num_moves * num_leapfrog)} gradients); "
                 f"target ESS {target_ess:.2f}N"
                 + (f"; {n_bad} non-finite initial log-likelihoods" if n_bad else ""))
    base_key = jax.random.PRNGKey(int(rng_seed))
    last_ckpt = time.time()
    status = "complete" if beta >= 1.0 else "incomplete"

    def _state():
        return {"positions": np.asarray(pos), "log_base": base, "log_like": ll,
                "beta": beta, "log_z": log_z, "step_size": eps,
                "founders": founders, "next_founder": next_founder,
                "imh_on": imh_on, "n_forward": n_forward,
                "eps_ceiling": eps_ceiling, "prev_acc": prev_acc,
                "history": history, "n_temperatures": t, "n_grad": n_grad,
                "elapsed": elapsed_before + time.time() - t_start,
                "rng_seed": int(rng_seed), "final": final, "meta": meta,
                "status": status,
                "settings": dict(target_ess=target_ess, num_moves=num_moves,
                                 num_leapfrog=num_leapfrog,
                                 target_acceptance=target_acceptance,
                                 mass=mass, mass_rank=mass_rank,
                                 num_imh=num_imh, imh_min_accept=imh_min_accept,
                                 batch_size=batch_size)}

    if mass == "auto":
        mass = ("basis" if mass_basis is not None
                else "lowrank" if ndim <= n // 2 else "robust")
    if mass not in ("basis", "lowrank", "robust", "particles", "identity"):
        raise ValueError(f"tempered_smc: unknown mass option {mass!r}")
    if mass == "basis":
        if mass_basis is None:
            raise ValueError("tempered_smc: mass='basis' needs mass_basis")
        basis_q, _ = jnp.linalg.qr(jnp.asarray(mass_basis, dtype=dtype))

    budget_bar = None
    if tqdm is not None:
        if time_budget is not None:
            budget_bar = tqdm(total=round(float(time_budget) / 3600, 2),
                              initial=round(elapsed_before / 3600, 2),
                              desc="[smc] time budget", unit="h",
                              bar_format="{desc}: {percentage:3.0f}%|{bar}| "
                                         "{n:.2f}/{total:.2f} h{postfix}")
        else:
            budget_bar = tqdm(desc="[smc] temperatures", initial=t, unit="T")
    recent_dt = []
    cache = None                       # _observe(pos) for the current pos

    while beta < 1.0:
        elapsed = elapsed_before + time.time() - t_start
        if time_budget is not None and elapsed >= time_budget:
            break
        if max_temperatures is not None and t >= max_temperatures:
            break
        t0 = time.time()

        # ---- reweight to the next temperature ----
        labels_pre, summ_pre = cache if cache is not None else _observe(pos)
        cache = None
        dbeta = _next_dbeta(ll, beta, target_ess)
        beta_new = 1.0 if 1.0 - (beta + dbeta) < 1e-12 else beta + dbeta
        dbeta = beta_new - beta
        lw = _log_weights(dbeta, ll)
        w = _normalized(lw)
        ess = _ess_fraction(w)
        log_z_inc = _logmeanexp(lw)
        log_z += log_z_inc
        occ_w = _occupancy(labels_pre, w)

        if mass != "robust":
            m_d, m_V, m_lam = _weighted_metric(pos, w)

        if beta_new >= 1.0:
            final = {"weights": w, "positions": np.asarray(pos),
                     "log_like": ll.copy(), "labels": labels_pre,
                     "summaries": summ_pre,
                     "region_probabilities": occ_w}

        # ---- resample (whole population) ----
        rng = np.random.default_rng([int(rng_seed), t])
        anc = _systematic_resample(rng, w)
        n_unique = int(np.unique(anc).size)
        anc_j = jnp.asarray(anc)
        pos = pos[anc_j]
        base, ll = base[anc], ll[anc]
        founders = founders[anc]
        if mass == "robust":
            # resampled population: duplicates are its weights
            med = jnp.median(pos, axis=0)
            var = (1.4826 * jnp.median(jnp.abs(pos - med), axis=0)) ** 2
            floor = 1e-6 * jnp.median(var)
            m_d = jnp.where(var > floor, var, jnp.maximum(
                jnp.var(pos, axis=0), floor))
            m_V = jnp.zeros((ndim, 0), dtype)
            m_lam = jnp.zeros((0,), dtype)

        # ---- independence Metropolis from the exact base distribution ----
        imh_acc = None
        refreshed = np.zeros(n, dtype=bool)
        if prior_proposal_fn is not None and imh_on and num_imh > 0:
            n_acc_imh = 0
            for j in range(int(num_imh)):
                rng_p = np.random.default_rng([int(rng_seed), t, 1, j])
                prop = jnp.asarray(prior_proposal_fn(rng_p, n), dtype=dtype)
                pb, pl = _evaluate(prop, desc=f"[smc {t + 1}] prior proposals")
                n_forward += n
                log_a = np.where(np.isfinite(pl), beta_new * (pl - ll), -np.inf)
                take = np.log(rng_p.uniform(size=n)) < log_a
                if take.any():
                    pos = jnp.where(jnp.asarray(take)[:, None], prop, pos)
                    base = np.where(take, pb, base)
                    ll = np.where(take, pl, ll)
                    founders[take] = next_founder + np.arange(int(take.sum()))
                    refreshed |= take
                    next_founder += int(take.sum())
                n_acc_imh += int(take.sum())
            imh_acc = n_acc_imh / (n * int(num_imh))
            if imh_acc < imh_min_accept:
                imh_on = False

        # ---- HMC rejuvenation at beta_new ----
        _, summ_before = _observe(pos)
        prev_res = (None if prev_acc is None
                    else np.where(refreshed, 1.0, np.asarray(prev_acc)[anc]))
        key_t = jax.random.fold_in(base_key, t)
        beta_j = jnp.asarray(beta_new, dtype=dtype)
        eps_j = jnp.asarray(eps, dtype=dtype)
        acc = np.empty(n)
        div = np.zeros(n, dtype=int)
        jump = np.empty(n)
        new_pos = []
        pbar = (tqdm(total=n, leave=False,
                     desc=f"[smc {t + 1}] moves at beta {beta_new:.2e}")
                if tqdm is not None else None)
        for idx, safe, valid in _batches(n):
            keys = jax.vmap(lambda i: jax.random.fold_in(key_t, i))(
                jnp.asarray(safe))
            x1, b1, l1, a1, d1, j1 = move_batch(keys, pos[safe], beta_j,
                                                eps_j, m_d, m_V, m_lam)
            new_pos.append(x1[np.flatnonzero(valid)])
            base[idx[valid]] = np.asarray(b1, dtype=np.float64)[valid]
            ll[idx[valid]] = np.asarray(l1, dtype=np.float64)[valid]
            acc[idx[valid]] = np.asarray(a1, dtype=np.float64)[valid]
            div[idx[valid]] = np.asarray(d1)[valid]
            jump[idx[valid]] = np.asarray(j1, dtype=np.float64)[valid]
            if pbar is not None:
                pbar.update(int(valid.sum()))
        if pbar is not None:
            pbar.close()
        pos = jnp.concatenate(new_pos, axis=0)
        cache = _observe(pos)
        summ_after = cache[1]
        corr = move = None
        if summ_before is not None and summ_after is not None:
            sd_b = summ_before.std(axis=0)
            sd_a = summ_after.std(axis=0)
            cov = ((summ_before - summ_before.mean(0))
                   * (summ_after - summ_after.mean(0))).mean(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                corr = cov / (sd_b * sd_a)
                move = np.median(np.abs(summ_after - summ_before), axis=0) / sd_b
        stuck = (int(np.sum((acc < 0.05) & (prev_res < 0.05)))
                 if prev_res is not None else 0)
        prev_acc = acc.copy()
        n_grad += n * (1 + num_moves * num_leapfrog)
        beta = beta_new
        t += 1

        # ---- diagnostics and tuning ----
        acc_mean = float(np.mean(acc))
        eps_used = eps
        # Gentle: the stability edge is sharp (accept-all just below it,
        # divergences just above), so a fast increase oscillates across it.
        if div.sum() > 0.02 * n * num_moves:
            eps_ceiling = 0.9 * eps_used
            eps = 0.7 * eps_used
        else:
            eps = eps_used * float(np.exp(np.clip(
                acc_mean - target_acceptance, np.log(0.5), np.log(1.1))))
            eps = min(eps, eps_ceiling)
            eps_ceiling *= 1.05
        finite_ll = ll[np.isfinite(ll)]
        heat_capacity = float(beta ** 2 * np.var(finite_ll)) if finite_ll.size > 1 else np.nan
        projected = (float(np.log(1.0 / beta) * np.sqrt(heat_capacity)
                           / np.sqrt(-np.log(target_ess)))
                     if 0 < beta < 1 and np.isfinite(heat_capacity) else 0.0)
        dt = time.time() - t0
        rec = {"t": t, "beta": beta, "dbeta": dbeta, "dlog_beta": (
                   float(np.log(beta / (beta - dbeta))) if beta - dbeta > 0 else np.inf),
               "log_z_inc": log_z_inc, "log_z": log_z, "ess_pre": ess,
               "n_unique_ancestors": n_unique,
               "n_unique_founders": int(np.unique(founders).size),
               "acceptance_mean": acc_mean, "acceptance_min": float(np.min(acc)),
               "divergences": int(div.sum()), "step_size": eps_used,
               "jump_median": float(np.median(jump)),
               "mass_diag_median": float(jnp.median(m_d)),
               "mass_top_ratio": (float(m_lam[0]) if m_lam.shape[0] else 1.0),
               "heat_capacity": heat_capacity,
               "projected_remaining": projected,
               "occupancy_weighted": occ_w,
               "summary_means_weighted": (None if summ_pre is None
                                          else (w @ summ_pre)),
               "log_like_mean": float(np.mean(finite_ll)) if finite_ll.size else np.nan,
               "imh_acceptance": imh_acc, "n_forward": n_forward,
               "stuck": stuck, "eps_ceiling": eps_ceiling,
               "acc_particles": acc.astype(np.float32),
               "ancestors": anc.astype(np.int32),
               "summary_corr": corr, "summary_move": move,
               "n_grad": n_grad, "seconds": dt,
               "elapsed": elapsed_before + time.time() - t_start,
               "peak_memory_bytes": _peak_memory_bytes()}
        history.append(rec)
        if lvl >= 1:
            occ_s = ("" if occ_w is None else " occ " + ", ".join(
                f"{k} {v:.2f}" for k, v in occ_w.items()))
            _say(f"[smc {t:4d}] beta {beta:.3e} (dlnb {rec['dlog_beta']:.3g}) "
                 f"ESS {ess:.2f} uniq {n_unique} found {rec['n_unique_founders']} "
                 f"acc {acc_mean:.2f} (min {rec['acceptance_min']:.2f}) "
                 f"div {rec['divergences']} eps {eps_used:.3g} "
                 f"jump {rec['jump_median']:.2g} C {heat_capacity:.3g} "
                 + ("" if imh_acc is None else f"imh {imh_acc:.2f} ")
                 + f"stuck {stuck} "
                 + ("" if corr is None or not np.isfinite(corr).any() else
                    "slowest {} r {:.2f} ".format(
                        (summary_names[int(np.nanargmax(corr))]
                         if summary_names else f"#{int(np.nanargmax(corr))}"),
                        float(np.nanmax(corr))))
                 + f"proj {projected:.0f} logZ {log_z:.1f}{occ_s} "
                 f"[{dt:.0f} s]")
        recent_dt = (recent_dt + [dt])[-10:]
        if budget_bar is not None:
            need_h = projected * float(np.mean(recent_dt)) / 3600
            budget_bar.update(round(dt / 3600, 4) if time_budget is not None else 1)
            budget_bar.set_postfix_str(
                f"T {t}, beta {beta:.2e}, proj {projected:.0f} T "
                f"(~{need_h:.1f} h more)")

        status = "complete" if beta >= 1.0 else "incomplete"
        if checkpoint_path and (time.time() - last_ckpt >= checkpoint_every):
            _save_pickle(checkpoint_path, _state())
            last_ckpt = time.time()

    if budget_bar is not None:
        budget_bar.close()
    labels_end, summ_end = cache if cache is not None else _observe(pos)
    status = "complete" if beta >= 1.0 else "incomplete"
    result = _state()
    result.update({
        "labels": labels_end, "summaries": summ_end,
        "region_occupancy": _occupancy(labels_end, np.full(n, 1.0 / n)),
        "region_names": names,
    })
    if checkpoint_path:
        _save_pickle(checkpoint_path, result)
    if lvl >= 1:
        if status == "complete":
            msg = f"[smc] reached beta = 1 after {t} temperatures"
            if final is not None and final["region_probabilities"] is not None:
                msg += "; region probabilities " + ", ".join(
                    f"{k} {v:.3f}" for k, v in final["region_probabilities"].items())
        else:
            msg = (f"[smc] stopped INCOMPLETE at beta = {beta:.4e} after {t} "
                   "temperatures: the particles are not posterior draws")
        _say(msg + f" ({result['elapsed'] / 3600:.2f} h, {n_grad} gradients)")
    return result


# ---------------------------------------------------------------------------
# Scene-model helpers
# ---------------------------------------------------------------------------

def summary_matrix(model, regions=None, params=None):
    """Linear map from physical theta to regional summaries.

    Returns ``A`` ``(ndim, n_summ)`` and the summary names: every free shared
    parameter, and the mean of every free spatial parameter (each component)
    over each region (default: the core / mid / outer annuli of
    :func:`~spased.fitting.diagnostics.compare_chains`). ``theta @ A`` gives
    the summaries.
    """
    from .diagnostics import _default_regions
    layout = model.layout
    n_y, n_x = layout.grid_shape
    if regions is None:
        regions = _default_regions(model)
    cols, names = [], []
    all_idx = np.arange(model.ndim)
    for name in layout.shared_names:
        if name not in model.theta_index or (params and name not in params):
            continue
        idx = all_idx[model.theta_index[name]].reshape(-1)
        for c, i in enumerate(idx):
            col = np.zeros(model.ndim)
            col[i] = 1.0
            cols.append(col)
            names.append(name if idx.size == 1 else f"{name}_{c}")
    for name in layout.spatial_names:
        if name not in model.theta_index or (params and name not in params):
            continue
        shape = layout.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        field = all_idx[model.theta_index[name]].reshape(n_y, n_x, n_comp)
        for rname, mask in regions.items():
            mask = np.asarray(mask, dtype=bool).reshape(n_y, n_x)
            if not mask.any():
                continue
            for c in range(n_comp):
                col = np.zeros(model.ndim)
                col[field[mask, c]] = 1.0 / mask.sum()
                cols.append(col)
                names.append(f"{name}[{rname}]" if n_comp == 1
                             else f"{name}_{c}[{rname}]")
    return np.stack(cols, axis=1), names


def _physical_draws(ref):
    if isinstance(ref, dict):
        ref = ref["samples"] if "samples" in ref else ref["trace"]
    return np.asarray(ref, dtype=np.float64)


def make_region_classifier(model, region_refs, regions=None, params=None,
                           threshold=5.0, n_last=None):
    """Classify physical draws into posterior regions by regional summaries.

    Parameters
    ----------
    region_refs : dict name -> draws
        Per region: a :func:`run_jax_nuts` result (``"samples"``), a warmup
        result (``"trace"``) or a physical array ``(n_draws, ndim)``, e.g.
        the settled part of each region's chain.
    regions, params :
        Spatial regions and parameters for :func:`summary_matrix`.
    threshold : float
        A draw belongs to the nearest region if its largest standardized
        summary distance to it (``max_j |S_j - mean_j| / sd_j``, using that
        region's chain mean and sd) is below ``threshold``; otherwise it is
        unclassified (label -1). Note that the sd of a slowly mixing chain is
        an underestimate; check ``distances`` before trusting the labels.
    n_last : int, optional
        Use only the last ``n_last`` draws of each reference.

    Returns
    -------
    clf : dict
        ``A``, ``summary_names``, ``region_names``, ``centers``, ``scales``,
        ``threshold`` and the callables ``distances(S) -> (n, K)`` and
        ``classify(S) -> labels`` on summaries ``S = theta @ A``.
    """
    A, snames = summary_matrix(model, regions=regions, params=params)
    rnames, centers, scales = [], [], []
    for label, ref in region_refs.items():
        draws = _physical_draws(ref)
        if n_last:
            draws = draws[-int(n_last):]
        S = draws @ A
        rnames.append(str(label))
        centers.append(S.mean(axis=0))
        scales.append(S.std(axis=0, ddof=1))
    centers = np.stack(centers)
    scales = np.stack(scales)
    scales = np.maximum(scales, 1e-6 * np.maximum(np.abs(centers), 1.0))

    def distances(S):
        S = np.asarray(S, dtype=np.float64)
        return np.max(np.abs(S[:, None, :] - centers[None]) / scales[None],
                      axis=2)

    def classify(S):
        d = distances(S)
        k = np.argmin(d, axis=1)
        return np.where(d[np.arange(d.shape[0]), k] < threshold, k, -1)

    return {"A": A, "summary_names": snames, "region_names": rnames,
            "centers": centers, "scales": scales, "threshold": float(threshold),
            "distances": distances, "classify": classify}


def _is_a(obj, cls):
    """``isinstance`` by class name along the MRO.

    Robust to module reloads (e.g. notebook autoreload), after which objects
    built earlier are instances of a previous copy of the class.
    """
    return isinstance(obj, cls) or any(
        c.__name__ == cls.__name__ and c.__module__ == cls.__module__
        for c in type(obj).__mro__)


def _as_prior_set(spatial_priors):
    """A :class:`SpatialPriorSet` (or None), unwrapping a reloaded-class set."""
    if spatial_priors is None or isinstance(spatial_priors, SpatialPriorSet):
        return spatial_priors
    if _is_a(spatial_priors, SpatialPriorSet):
        return SpatialPriorSet(list(spatial_priors.priors))
    return SpatialPriorSet(spatial_priors)


def _gmrf_smoothing(spatial_priors, model):
    out = {}
    if spatial_priors is None:
        return out
    for p in spatial_priors.priors:
        if _is_a(p, GMRFPrior):
            for name, lam in p.smoothing.items():
                if name in model.theta_index and name in model.layout.spatial_names:
                    out[name] = out.get(name, 0.0) + float(lam)
    return out


def _u_of_theta(theta, lo, hi):
    """Bare-bijection u of theta (numpy, elementwise; matches the model's bijection)."""
    fl, fh = np.isfinite(lo), np.isfinite(hi)
    w = np.where(fl & fh, hi - lo, 1.0)
    t = np.clip((theta - np.where(fl, lo, 0.0)) / w, 1e-12, 1 - 1e-12)
    return np.where(fl & fh, np.log(t) - np.log1p(-t),
           np.where(fl, np.log(np.maximum(theta - np.where(fl, lo, 0.0), 1e-30)),
           np.where(fh, -np.log(np.maximum(np.where(fh, hi, 0.0) - theta, 1e-30)),
                    theta)))


def _dtheta_du(theta, lo, hi):
    """Derivative of the bijection at theta (numpy, elementwise)."""
    fl, fh = np.isfinite(lo), np.isfinite(hi)
    w = np.where(fl & fh, hi - lo, 1.0)
    t = np.clip((theta - np.where(fl, lo, 0.0)) / w, 1e-6, 1 - 1e-6)
    return np.where(fl & fh, w * t * (1 - t),
           np.where(fl, theta - np.where(fl, lo, 0.0),
           np.where(fh, np.where(fh, hi, 0.0) - theta, 1.0)))


def _sample_box_gmrf(n, n_y, n_x, a, b, alpha, rng, max_tries=None):
    """Exact, independent draws of one map from
    ``p(x) ∝ exp(-alpha/2 x^T L x) 1{a <= x_i <= b}``.

    ``L`` is the 4-neighbour grid Laplacian with each edge once (the
    :class:`GMRFPrior` convention) and ``alpha = lambda / s^2``. Write
    ``x = m 1 + r`` with ``mean(r) = 0``: ``L 1 = 0``, so the energy depends
    on ``r`` only, and ``r`` restricted to the zero-mean subspace is a proper
    Gaussian, diagonal in the orthonormal 2D DCT (eigenvalues
    ``4 sin^2(pi k_y / 2 n_y) + 4 sin^2(pi k_x / 2 n_x)``). Proposing
    ``m ~ U(a, b)`` independently gives a density proportional to the target
    on the slab ``a <= mean(x) <= b``, which contains the box, so accepting
    the maps inside the box is exact rejection sampling. With ``m``
    integrated out: accept ``r`` with probability
    ``max(0, (b - a) - (max r - min r)) / (b - a)``, then draw ``m``
    uniformly on ``[a - min r, b - max r]``. Drawing a feasible ``m`` for
    every ``r`` without that acceptance step would be wrong.

    Returns ``(x, acceptance)`` with ``x`` of shape ``(n, n_y, n_x)``.
    """
    from scipy.fft import idctn
    width = float(b) - float(a)
    if alpha <= 0:
        return rng.uniform(a, b, size=(n, n_y, n_x)), 1.0
    ky = np.arange(n_y)[:, None]
    kx = np.arange(n_x)[None, :]
    mu = (4 * np.sin(np.pi * ky / (2 * n_y)) ** 2
          + 4 * np.sin(np.pi * kx / (2 * n_x)) ** 2)
    scale = np.zeros_like(mu)
    scale[mu > 0] = 1.0 / np.sqrt(alpha * mu[mu > 0])   # constant mode: 0
    max_tries = max_tries or 10000 * n
    out, n_out, tried = [], 0, 0
    while n_out < n:
        m = max(2 * (n - n_out), 64)
        r = idctn(rng.normal(size=(m, n_y, n_x)) * scale, type=2,
                  norm="ortho", axes=(1, 2))
        r_lo, r_hi = r.min(axis=(1, 2)), r.max(axis=(1, 2))
        keep = rng.uniform(size=m) * width < np.maximum(0.0, width - (r_hi - r_lo))
        tried += m
        if keep.any():
            level = rng.uniform(a - r_lo[keep], b - r_hi[keep])
            out.append(r[keep] + level[:, None, None])
            n_out += int(keep.sum())
        if tried >= max_tries and n_out < n:
            raise RuntimeError(
                f"box-GMRF rejection: {n_out} of {n} draws after {tried} "
                "proposals; the smoothing is too weak for the box")
    return np.concatenate(out)[:n], n_out / tried


def _radial_centers(prior, model, theta):
    """AGN centre ``(cy, cx)`` per draw, each ``(n,)``, as RadialAGNPrior resolves it."""
    n = theta.shape[0]
    n_y, n_x = model.layout.grid_shape
    if prior.center is None:
        return np.full(n, (n_y - 1) / 2.0), np.full(n, (n_x - 1) / 2.0)
    out = []
    for c in prior.center:
        if not isinstance(c, str):
            out.append(np.full(n, float(c)))
        elif c in model.theta_index:
            out.append(np.asarray(theta[:, model.theta_index[c]]).reshape(n))
        else:
            out.append(np.full(n, float(np.asarray(model.params[c]).reshape(()))))
    return tuple(out)


def _sample_radial(theta, model, prior, name, c, sel, lo, hi, rng):
    """Exact draws of one RadialAGNPrior map given each draw's centre.

    Given the centre, each pixel is ``N(off, r_scale^2 / r_i^2)`` truncated to
    its prior range, independently (a pixel exactly on the centre is uniform).
    With a free centre the prior's per-pixel normalisation makes the
    centre's marginal its own (TopHat) prior, so drawing the centre first
    and then the pixels is exact.
    """
    from scipy.stats import truncnorm
    n_y, n_x = model.layout.grid_shape
    npp = int(model.layout.n_per_pixel[name])
    cy, cx = _radial_centers(prior, model, theta)
    yy, xx = np.mgrid[0:n_y, 0:n_x]
    r2 = ((yy.reshape(-1)[None, :] - cy[:, None]) ** 2
          + (xx.reshape(-1)[None, :] - cx[:, None]) ** 2)
    w = r2 / prior.r_scale ** 2                                  # (n, n_pix)
    if name in prior.off_values:
        off = np.broadcast_to(np.asarray(prior.off_values[name], dtype=float),
                              (n_y, n_x, npp))[..., c].reshape(-1)
    else:
        off = lo
    off = np.broadcast_to(off, w.shape)
    lo_b, hi_b = np.broadcast_to(lo, w.shape), np.broadcast_to(hi, w.shape)
    x = rng.uniform(lo_b, hi_b)
    m = w > 0
    sd = 1.0 / np.sqrt(w[m])
    x[m] = truncnorm.rvs((lo_b[m] - off[m]) / sd, (hi_b[m] - off[m]) / sd,
                         loc=off[m], scale=sd, random_state=rng)
    return x


def _exact_prior_plan(model, spatial_priors):
    """Plan for exact prior draws, or ``(None, reason)``.

    Applies when every free parameter has a Uniform/TopHat prior and the
    spatial priors are :class:`GMRFPrior` and/or :class:`RadialAGNPrior`,
    with no parameter under both (nor under two radial priors). A GMRF map
    needs the same bounds in every pixel. The joint prior is then a product
    of uniform shared parameters (including a free AGN centre), independent
    box-truncated GMRF maps, and radial maps whose pixels are independent
    truncated normals given the centre.
    """
    from ..priors.distributions import Uniform
    from ..priors.agn_prior import RadialAGNPrior
    radial = {}
    if spatial_priors is not None:
        for p in spatial_priors.priors:
            if _is_a(p, RadialAGNPrior):
                for name in p.param_names:
                    if name in model.layout.spatial_names and name in model.theta_index:
                        if name in radial:
                            return None, f"{name} has two RadialAGNPriors"
                        radial[name] = p
            elif not _is_a(p, GMRFPrior):
                return None, f"spatial prior {type(p).__name__}"
    smoothing = _gmrf_smoothing(spatial_priors, model)
    layout = model.layout
    n_y, n_x = layout.grid_shape
    lo, hi = layout.bounds()
    all_idx = np.arange(model.ndim)
    plan = []
    for name, index in model.theta_index.items():
        spec = layout.spec(name)
        if not _is_a(spec.prior, Uniform):
            return None, f"{name} has a {type(spec.prior).__name__} prior"
        idx = all_idx[index].reshape(-1)
        if not (np.all(np.isfinite(lo[idx])) and np.all(np.isfinite(hi[idx]))):
            return None, f"{name} has unbounded components"
        if name not in layout.spatial_names:
            plan.append(("shared", name, None, idx, lo[idx], hi[idx], 0.0))
            continue
        npp = int(layout.n_per_pixel[name])
        idx3 = idx.reshape(n_y, n_x, npp)
        if name in radial:
            if smoothing.get(name, 0.0) > 0:
                return None, (f"{name} has both a GMRF and a RadialAGNPrior "
                              "(no exact draws)")
            for c in range(npp):
                sel = idx3[..., c].reshape(-1)
                plan.append(("radial", name, c, sel, lo[sel], hi[sel], radial[name]))
            continue
        prec = GMRFPrior({name: smoothing.get(name, 0.0)}).precision(name, layout)
        for c in range(npp):
            sel = idx3[..., c].reshape(-1)
            if np.ptp(lo[sel]) > 0 or np.ptp(hi[sel]) > 0:
                return None, f"{name} bounds vary across pixels"
            plan.append(("spatial", name, c, sel, float(lo[sel[0]]),
                         float(hi[sel[0]]), float(np.ravel(prec)[c])))
    return plan, None


def draw_exact_prior(model, spatial_priors, n, rng):
    """Exact independent prior draws (physical theta ``(n, ndim)``).

    Raises ``ValueError`` if :func:`_exact_prior_plan` does not apply.
    Returns ``(theta, acceptance)`` with the rejection rate per GMRF map.
    """
    spatial_priors = _as_prior_set(spatial_priors)
    plan, reason = _exact_prior_plan(model, spatial_priors)
    if plan is None:
        raise ValueError(f"exact prior draws do not apply ({reason})")
    layout = model.layout
    n_y, n_x = layout.grid_shape
    theta = np.full((n, model.ndim), np.nan)
    acceptance = {}
    # shared parameters (incl. a free AGN centre) and GMRF maps first; the
    # radial maps depend on the centre
    for kind, name, c, idx, a, b, extra in plan:
        if kind == "shared":
            theta[:, idx] = rng.uniform(a, b, size=(n, idx.size))
        elif kind == "spatial":
            x, rate = _sample_box_gmrf(n, n_y, n_x, a, b, extra, rng)
            theta[:, idx] = x.reshape(n, -1)
            acceptance[name if layout.n_per_pixel[name] == 1 else f"{name}_{c}"] = rate
    for kind, name, c, idx, a, b, extra in plan:
        if kind == "radial":
            theta[:, idx] = _sample_radial(theta, model, extra, name, c, idx, a, b, rng)
    return theta, acceptance


def _prior_starts(model, smoothing, n, rng):
    """Approximate prior draws in bare-bijection u, as chain starts.

    Per parameter (and component): a map-wide level -- a uniform fraction of
    the bounds for bounded parameters, the median +- 2 prior scales
    otherwise -- plus, for spatial parameters, texture: a GMRF draw at the
    prior's own precision (constant mode removed) for smoothed parameters,
    independent prior-scale noise for the others, mapped to u by the
    bijection's local derivative. Every mode then starts with roughly its
    prior spread across chains, so the cross-chain variance is a usable
    first metric.
    """
    from ..priors.gmrf_prior import gmrf_whiten_inverse
    layout = model.layout
    n_y, n_x = layout.grid_shape
    lo, hi = layout.bounds()
    scales = layout.prior_scales()
    theta = np.asarray(model.theta, dtype=np.float64)
    u = np.tile(_u_of_theta(theta, lo, hi), (n, 1))
    all_idx = np.arange(model.ndim)
    for name, index in model.theta_index.items():
        idx = all_idx[index].reshape(-1)
        spatial = name in layout.spatial_names
        npp = int(layout.n_per_pixel[name]) if spatial else 1
        comp = np.arange(idx.size) % npp if spatial else np.arange(idx.size)
        level = np.empty((n, idx.size))
        for c in np.unique(comp):
            sel = comp == c
            l, h = lo[idx[sel]], hi[idx[sel]]
            if np.all(np.isfinite(l) & np.isfinite(h)):
                f = rng.uniform(0.02, 0.98, size=(n, 1))
                level[:, sel] = l + f * (h - l)
            else:
                v = (np.median(theta[idx[sel]])
                     + scales[idx[sel][0]] * rng.uniform(-2, 2, size=(n, 1)))
                v = np.where(np.isfinite(l), np.maximum(v, l + 1e-3 * scales[idx[sel]]), v)
                v = np.where(np.isfinite(h), np.minimum(v, h - 1e-3 * scales[idx[sel]]), v)
                level[:, sel] = v
        u_level = _u_of_theta(level, lo[idx], hi[idx])
        if spatial:
            if name in smoothing:
                prec = GMRFPrior({name: smoothing[name]}).precision(name, layout)
                z = rng.normal(size=(n, idx.size))
                noise = np.stack([np.asarray(gmrf_whiten_inverse(
                    jnp.asarray(z[k], dtype=_float_dtype()), prec, n_y, n_x,
                    n_per_pixel=npp, zero_mode_var=0.0)) for k in range(n)])
            else:
                noise = rng.normal(size=(n, idx.size)) * scales[idx]
            u_level = u_level + noise / _dtheta_du(level, lo[idx], hi[idx])
        u[:, idx] = u_level
    return u


def sample_joint_prior(observations, model, sps, spatial_priors=None,
                       n_draws=128, method="auto", num_adapt=600,
                       adapt_rounds=3, num_steps=3000, max_tree_depth=6,
                       target_acceptance=0.8, trace_every=10, regions=None,
                       rng_seed=0, verbose=None):
    """Independent draws of the scene model's full joint prior.

    ``method="exact"`` (used by ``"auto"`` whenever it applies): when every
    free parameter has a TopHat/Uniform prior and the spatial priors are
    :class:`GMRFPrior` and/or :class:`RadialAGNPrior` on different
    parameters (:func:`_exact_prior_plan`), the joint prior factorizes and
    is drawn exactly (:func:`draw_exact_prior`): shared parameters (incl. a
    free AGN centre) uniformly, each GMRF map by rejection
    (:func:`_sample_box_gmrf`; acceptance ~65% at lambda = 50, ~75% at
    lambda = 100 on 69x69), each radial map pixel by pixel given the centre
    (:func:`_sample_radial`). No chains, no convergence check;
    ``acceptance`` reports the rejection rate per GMRF map.

    ``method="nuts"`` (the fallback for other priors) runs ``n_draws``
    prior-only NUTS chains in parallel (vmapped; the prior
    costs nothing next to the forward model) and keeps each chain's final
    state. The density is exactly the prior part of the sampler's posterior
    (parameter priors x spatial priors x bijection Jacobian), so the draws
    are the beta = 0 population for likelihood tempering.

    **Coordinates.** Each free spatial parameter is sampled through its
    orthonormal 2D DCT (in bare-bijection u), so every spatial mode -- the
    map-wide level, the gradients across the map, the texture -- is one
    coordinate, and a *diagonal* inverse mass matrix gives each mode its own
    scale. That matters because under a GMRF prior the map-wide level is
    held only by the bounds and is ~sqrt(n_pix) times wider than the
    texture; in pixel (or GMRF-whitened) coordinates a diagonal metric
    cannot scale it, and chains random-walk the level for thousands of
    iterations. The per-mode variances are the variance over all chains and
    iterations of each adaptation round (``adapt_rounds`` rounds of
    ``num_adapt / adapt_rounds`` iterations), with the step size from dual
    averaging on the chains' mean acceptance.

    Chains start from approximate prior draws (:func:`_prior_starts`:
    dispersed map levels plus GMRF texture). Check ``max_rhat`` (split R-hat
    across chains over the second half of the run, on regional-mean
    summaries) before using the draws; increase ``num_steps`` if it is above
    ~1.01.

    Parameters
    ----------
    max_tree_depth : int
        Default 6 (at most 63 leapfrog steps). The chains run in lockstep,
        so every iteration costs the longest tree among them.

    Returns
    -------
    prior : dict
        ``u`` (bare-bijection unconstrained draws, ``(n_draws, ndim)``),
        ``theta`` (physical), ``summary_trace`` ``(n_records, n_draws,
        n_summ)``, ``summary_names``, ``rhat`` and ``ess`` (name -> value),
        ``max_rhat``, ``step_size``, ``inverse_mass_matrix`` (per DCT
        coordinate), ``mean_steps``, ``max_steps_fraction_saturated``,
        ``divergences``, ``seconds``.
    """
    import blackjax
    from blackjax.adaptation.step_size import dual_averaging_adaptation
    from ..priors.gmrf_prior import _dct2_spatial, _idct2_spatial
    from .diagnostics import split_rhat, _ess

    lvl = verbosity(verbose, model)
    spatial_priors = _as_prior_set(spatial_priors)
    dtype = _float_dtype()
    t0 = time.time()
    layout = model.layout
    n_y, n_x = layout.grid_shape
    ndim = model.ndim

    if method not in ("auto", "exact", "nuts"):
        raise ValueError(f"sample_joint_prior: unknown method {method!r}")
    plan, reason = (_exact_prior_plan(model, spatial_priors)
                    if method != "nuts" else (None, "method='nuts'"))
    if method == "exact" and plan is None:
        raise ValueError(f"sample_joint_prior: exact draws do not apply ({reason})")
    if plan is not None:
        theta, acceptance = draw_exact_prior(
            model, spatial_priors, n_draws, np.random.default_rng(rng_seed))
        lo, hi = layout.bounds()
        out = {"u": _u_of_theta(theta, lo, hi), "theta": theta,
               "method": "exact", "acceptance": acceptance, "max_rhat": None,
               "seconds": time.time() - t0}
        if lvl >= 1:
            print(f"[prior] {n_draws} exact independent draws in "
                  f"{out['seconds']:.1f} s; acceptance "
                  + ", ".join(f"{k} {v:.2f}" for k, v in acceptance.items()))
        return out
    if lvl >= 1:
        print(f"[prior] exact draws do not apply ({reason}); prior-only NUTS")

    lp_fn, constrain_fn, _ = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors)
    log_prior_u = lp_fn.log_prior          # bare u: no reparameterization

    fields = []
    for name in layout.spatial_names:
        if name in model.theta_index:
            fields.append((jnp.asarray(np.arange(ndim)[model.theta_index[name]]),
                           int(layout.n_per_pixel[name])))

    def y_to_u(y):
        u = y
        for idx, npp in fields:
            u = u.at[idx].set(_idct2_spatial(
                y[idx].reshape(n_y, n_x, npp)).reshape(-1))
        return u

    def u_to_y(u):
        y = u
        for idx, npp in fields:
            y = y.at[idx].set(_dct2_spatial(
                u[idx].reshape(n_y, n_x, npp)).reshape(-1))
        return y

    def logdensity(y):                      # orthonormal map: unit Jacobian
        return log_prior_u(y_to_u(y))

    rng = np.random.default_rng(rng_seed)
    u0 = _prior_starts(model, _gmrf_smoothing(spatial_priors, model), n_draws, rng)
    y0 = jax.vmap(u_to_y)(jnp.asarray(u0, dtype=dtype))

    def _floor(var):
        return jnp.maximum(var, 1e-6 * jnp.median(var))

    imm = _floor(jnp.var(y0, axis=0))
    states = jax.vmap(lambda p: blackjax.mcmc.nuts.init(p, logdensity))(y0)

    @jax.jit
    def step(keys, states, eps, imm):
        kern = blackjax.nuts(logdensity, eps, imm, max_num_doublings=max_tree_depth)
        return jax.vmap(kern.step)(keys, states)

    A, snames = summary_matrix(model, regions=regions)
    A_j = jnp.asarray(A, dtype=dtype)
    summarize = jax.jit(lambda P: jnp.matmul(
        jax.vmap(lambda y: constrain_fn(y_to_u(y)))(P), A_j, precision=_HIGHEST))

    bar = None
    total = int(num_adapt) + int(num_steps)
    if lvl >= 1:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=total, desc=f"[prior] {n_draws} chains, adapting")
        except ImportError:
            pass
    key = jax.random.PRNGKey(rng_seed)
    saturated = 2 ** int(max_tree_depth) - 1
    n_steps, n_max, n_div = [], [], 0
    eps = 0.5

    def _record(info, i, phase):
        nonlocal n_div
        n_steps.append(float(jnp.mean(info.num_integration_steps)))
        n_max.append(int(jnp.max(info.num_integration_steps)))
        n_div += int(jnp.sum(info.is_divergent))
        if bar is not None:
            bar.update(1)
            if i % 20 == 0:
                bar.set_postfix(eps=f"{eps:.3g}", leapfrog=f"{np.mean(n_steps[-100:]):.0f}",
                                max=int(np.max(n_max[-100:])), div=n_div)
        elif lvl >= 1 and (i + 1) % max(1, total // 10) == 0:
            print(f"[prior] {phase} {i + 1}/{total} ({np.mean(n_steps[-100:]):.0f} "
                  f"leapfrog/step, max {np.max(n_max[-100:])}, "
                  f"{time.time() - t0:.0f} s)", flush=True)

    # ---- adaptation rounds: per-mode variance across chains + step size ----
    per_round = max(1, int(num_adapt) // max(1, int(adapt_rounds)))
    it = 0
    for r in range(int(adapt_rounds) if num_adapt else 0):
        da_init, da_update, da_final = dual_averaging_adaptation(target_acceptance)
        da = da_init(eps)
        s1 = jnp.zeros((ndim,), dtype)
        s2 = jnp.zeros((ndim,), dtype)
        n_acc = 0
        for j in range(per_round):
            key, sub = jax.random.split(key)
            eps = float(np.exp(da.log_step_size))
            states, info = step(jax.random.split(sub, n_draws), states,
                                jnp.asarray(eps, dtype), imm)
            da = da_update(da, jnp.mean(info.acceptance_rate))
            if j >= per_round // 2:          # second half of the round
                s1 = s1 + jnp.sum(states.position, axis=0)
                s2 = s2 + jnp.sum(states.position ** 2, axis=0)
                n_acc += n_draws
            _record(info, it, "adapt")
            it += 1
        mean = s1 / n_acc
        imm = _floor(s2 / n_acc - mean ** 2)
        eps = float(da_final(da))
    if bar is not None:
        bar.set_description(f"[prior] {n_draws} chains, sampling")

    # ---- sampling ----
    eps_j = jnp.asarray(eps, dtype)
    trace = []
    n_adapt_steps = len(n_steps)
    for i in range(int(num_steps)):
        key, sub = jax.random.split(key)
        states, info = step(jax.random.split(sub, n_draws), states, eps_j, imm)
        if trace_every and (i % int(trace_every) == 0 or i == num_steps - 1):
            trace.append(np.asarray(summarize(states.position), dtype=np.float64))
        _record(info, it, "sample")
        it += 1
    if bar is not None:
        bar.close()

    trace = np.stack(trace)                       # (n_rec, n_draws, n_summ)
    second = trace[trace.shape[0] // 2:]
    rhat = {nm: split_rhat(second[:, :, j].T) for j, nm in enumerate(snames)}
    ess = {nm: _ess(second[:, :, j].T) for j, nm in enumerate(snames)}
    u = np.asarray(jax.vmap(y_to_u)(states.position))
    theta = np.asarray(jax.vmap(constrain_fn)(jnp.asarray(u, dtype=dtype)))
    max_rhat = float(np.nanmax(list(rhat.values())))
    n_max_s = np.asarray(n_max[n_adapt_steps:])
    out = {"u": u, "theta": theta, "summary_trace": trace,
           "summary_names": snames, "rhat": rhat, "ess": ess,
           "max_rhat": max_rhat, "method": "nuts", "step_size": eps,
           "inverse_mass_matrix": np.asarray(imm),
           "mean_steps": float(np.mean(n_steps[n_adapt_steps:])),
           "max_steps_fraction_saturated": float(np.mean(n_max_s >= saturated)),
           "divergences": n_div, "seconds": time.time() - t0}
    if lvl >= 1:
        worst = sorted(rhat.items(), key=lambda kv: -np.nan_to_num(kv[1]))[:4]
        print(f"[prior] {n_draws} draws in {out['seconds'] / 60:.1f} min; "
              f"max split R-hat {max_rhat:.3f} (worst: "
              + ", ".join(f"{k} {v:.3f}" for k, v in worst)
              + f"); min ESS {np.nanmin(list(ess.values())):.0f}; "
              f"step {eps:.3g}, {out['mean_steps']:.0f} leapfrog/step, "
              f"{100 * out['max_steps_fraction_saturated']:.0f}% iterations "
              f"saturated; {n_div} divergences")
        if max_rhat > 1.01:
            print("[prior] WARNING: chains have not mixed; the draws are not "
                  "independent prior draws. Increase num_steps.")
    return out


def _smooth_mode_basis(model, u_to_z, u_ref, n_modes=3):
    """Map levels and the lowest spatial modes, as sampler-coordinate directions.

    Per free spatial parameter (and component): the ``n_modes x n_modes``
    lowest orthonormal 2D DCT modes (the first is the map-wide level) in
    bare-bijection u; plus a unit vector per free shared parameter. Mapped
    through the sampler's linear reparameterization (centering, ``mass_chol``,
    coarse correction). Returns ``(ndim, k)``.
    """
    layout = model.layout
    n_y, n_x = layout.grid_shape
    ndim = model.ndim

    def dct_vec(n, k):
        v = np.cos(np.pi * k * (2 * np.arange(n) + 1) / (2 * n))
        return v / np.linalg.norm(v)

    all_idx = np.arange(ndim)
    dirs = []
    for name, index in model.theta_index.items():
        idx = all_idx[index].reshape(-1)
        if name not in layout.spatial_names:
            for i in idx:
                e = np.zeros(ndim)
                e[i] = 1.0
                dirs.append(e)
            continue
        npp = int(layout.n_per_pixel[name])
        idx3 = idx.reshape(n_y, n_x, npp)
        for c in range(npp):
            for ky in range(min(n_modes, n_y)):
                for kx in range(min(n_modes, n_x)):
                    e = np.zeros(ndim)
                    e[idx3[..., c].reshape(-1)] = np.outer(
                        dct_vec(n_y, ky), dct_vec(n_x, kx)).reshape(-1)
                    dirs.append(e)
    dtype = _float_dtype()
    u0 = jnp.zeros((ndim,), dtype) if u_ref is None else jnp.asarray(u_ref, dtype)
    z0 = u_to_z(u0)
    to_z = jax.jit(jax.vmap(lambda du: u_to_z(u0 + du) - z0))
    return np.asarray(to_z(jnp.asarray(np.stack(dirs), dtype))).T


def _transforms(transforms):
    t = dict(transforms or {})
    return {"u_ref": t.get("u_ref"),
            "whiten_gmrf": t.get("whiten_gmrf") or None,
            "mass_chol": t.get("mass_chol"),
            "shared_coupling": t.get("shared_coupling"),
            "coarse_correction": t.get("coarse_correction")}


def run_tempered_smc(observations, model, sps, spatial_priors=None,
                     transforms=None, init="prior", prior_draws=None,
                     n_particles=None, reference_scale=1.0,
                     classifier=None, mass_modes=3, prior_moves=True,
                     rng_seed=0, verbose=None, **smc_kwargs):
    """Tempered SMC on the scene model, in the NUTS chains' coordinates.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        As for :func:`~spased.fitting.jax_sampling.run_jax_nuts`.
    transforms : dict
        Where the sampling coordinates come from: a ``run_jax_nuts`` warmup
        result or ``continue_from`` dict (its ``u_ref``, ``mass_chol``,
        ``coarse_correction``, ... are reused), or the ``prepare_sampling``
        output (centred on ``model.theta``, which it leaves at the
        reference). Linear transforms only change the coordinates, not the
        target.
    init : "prior" or "reference"
        ``"prior"``: likelihood tempering ``prior x L^beta`` from
        ``prior_draws`` (:func:`sample_joint_prior` output, or physical
        draws ``(N, ndim)``). ``"reference"``: bridge from
        ``q = N(0, reference_scale^2 I)`` in the sampling coordinates (the
        local Laplace approximation at the reference), ``q^(1-beta)
        posterior^beta``; cheap to start but q covers one region, so other
        regions may be missed.
    n_particles : int, optional
        Use the first ``n_particles`` prior draws (default all), or the
        number of q draws for ``"reference"`` (default 128).
    classifier : dict, optional
        :func:`make_region_classifier` output; enables region occupancy and
        summary logs.
    mass_modes : int
        The HMC metric (``mass="basis"``) gets the ``mass_modes x
        mass_modes`` lowest spatial modes of every map (incl. its level)
        and the shared parameters as its collective directions
        (:func:`_smooth_mode_basis`). Default 3.
    prior_moves : bool
        Independence-Metropolis moves from the exact base distribution:
        exact prior draws (:func:`draw_exact_prior`, when it applies) for
        ``init="prior"``, q draws for ``"reference"``. Default True.
    **smc_kwargs :
        Passed to :func:`tempered_smc` (``target_ess``, ``num_moves``,
        ``num_leapfrog``, ``step_size``, ``batch_size``, ``time_budget``,
        ``checkpoint_path``, ``resume``, ...).

    Returns
    -------
    result : dict
        :func:`tempered_smc` output plus ``theta`` (physical final
        particles), ``final_theta`` (physical particles of the final
        reweighting, with ``result["final"]["weights"]``), ``distances``
        (final particles to each region), ``lnp_offset`` and the
        transforms in ``meta``.
    """
    from ..models.jax_scene_model import array_fingerprint

    lvl = verbosity(verbose, model)
    spatial_priors = _as_prior_set(spatial_priors)
    tr = _transforms(transforms)
    u_ref = tr["u_ref"] if tr["u_ref"] is not None else "init"
    lp_fn, constrain_fn, unconstrain_fn = model.build_log_posterior_fn(
        observations, sps, spatial_priors=spatial_priors,
        whiten_gmrf=tr["whiten_gmrf"], mass_chol=tr["mass_chol"],
        shared_coupling=tr["shared_coupling"],
        coarse_correction=tr["coarse_correction"], u_ref=u_ref)
    dtype = _float_dtype()
    u_to_z = getattr(unconstrain_fn, "u_to_z", lambda u: u)
    ndim = model.ndim

    if init == "prior":
        if prior_draws is None:
            raise ValueError("run_tempered_smc(init='prior') needs prior_draws "
                             "(from sample_joint_prior)")
        if isinstance(prior_draws, dict):
            u = jnp.asarray(prior_draws["u"], dtype=dtype)
            if n_particles:
                u = u[:int(n_particles)]
            x0 = jax.vmap(u_to_z)(u)
        else:
            th = jnp.asarray(prior_draws, dtype=dtype)
            if n_particles:
                th = th[:int(n_particles)]
            x0 = jax.vmap(unconstrain_fn)(th)
        log_base_fn, log_like_fn = lp_fn.log_prior, lp_fn.log_likelihood
    elif init == "reference":
        n = int(n_particles or 128)
        c = float(reference_scale)
        x0 = c * jax.random.normal(jax.random.PRNGKey(rng_seed + 7919),
                                   (n, ndim), dtype)
        log_norm = -0.5 * ndim * np.log(2 * np.pi * c ** 2)

        def log_base_fn(x):
            return -0.5 * jnp.sum(x ** 2) / c ** 2 + log_norm

        def log_like_fn(x):
            return lp_fn(x) - log_base_fn(x)
    else:
        raise ValueError(f"run_tempered_smc: unknown init {init!r}")

    smc_kwargs.setdefault("mass_basis", _smooth_mode_basis(
        model, u_to_z, lp_fn.u_ref, n_modes=int(mass_modes)))
    if prior_moves and "prior_proposal_fn" not in smc_kwargs:
        if init == "reference":
            def prior_proposal_fn(rng, n):
                return reference_scale * rng.standard_normal((n, ndim))
            smc_kwargs["prior_proposal_fn"] = prior_proposal_fn
        elif _exact_prior_plan(model, spatial_priors)[0] is not None:
            lo_b, hi_b = model.layout.bounds()
            to_z = jax.jit(jax.vmap(u_to_z))

            def prior_proposal_fn(rng, n):
                th, _ = draw_exact_prior(model, spatial_priors, n, rng)
                return to_z(jnp.asarray(_u_of_theta(th, lo_b, hi_b), dtype))
            smc_kwargs["prior_proposal_fn"] = prior_proposal_fn
        elif lvl >= 1:
            print("[smc] no exact prior sampler for this model: prior "
                  "proposal moves off")

    # Regional-mean summaries always (movement diagnostics); region labels
    # only with a classifier.
    if classifier is not None:
        A, snames = classifier["A"], classifier["summary_names"]
        names = classifier["region_names"]
    else:
        A, snames = summary_matrix(model)
        names = None
    A_j = jnp.asarray(A, dtype=dtype)
    summarize = jax.jit(lambda P: jnp.matmul(jax.vmap(constrain_fn)(P), A_j,
                                             precision=_HIGHEST))

    def observe_fn(P):
        S = np.asarray(summarize(P), dtype=np.float64)
        out = {"summaries": S}
        if classifier is not None:
            out["labels"] = classifier["classify"](S)
        return out

    # Measured on the 69x69 fit: the stable HMC step there is ~0.02.
    smc_kwargs.setdefault("step_size", 0.02)

    meta = {"init": init, "reference_scale": reference_scale,
            "u_ref": np.asarray(lp_fn.u_ref) if lp_fn.u_ref is not None else None,
            "u_ref_fingerprint": array_fingerprint(lp_fn.u_ref),
            "lnp_offset": float(lp_fn.lnp_offset),
            "transforms": {k: v for k, v in tr.items() if k != "u_ref"},
            "summary_names": snames,
            "ndim": ndim}
    resume = smc_kwargs.get("resume")
    if resume is not None and resume.get("meta"):
        old = resume["meta"]
        if (old.get("u_ref_fingerprint") != meta["u_ref_fingerprint"]
                or old.get("init") != init):
            raise ValueError("run_tempered_smc: resume checkpoint was made with "
                             "a different reference/init; pass the same transforms")
    res = tempered_smc(log_base_fn, log_like_fn, x0, observe_fn=observe_fn,
                       region_names=names, summary_names=snames,
                       rng_seed=rng_seed, meta=meta, verbose=lvl, **smc_kwargs)

    to_theta = jax.jit(jax.vmap(constrain_fn))
    res["theta"] = np.asarray(to_theta(jnp.asarray(res["positions"], dtype=dtype)))
    if res.get("final") is not None:
        res["final_theta"] = np.asarray(
            to_theta(jnp.asarray(res["final"]["positions"], dtype=dtype)))
    if classifier is not None and res.get("summaries") is not None:
        res["distances"] = classifier["distances"](res["summaries"])
    res["lnp_offset"] = float(lp_fn.lnp_offset)
    return res
