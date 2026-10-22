"""
jax_smc2.py -- adaptive tempered SMC on the production kernel (development; the SMC screen).

Design and review: ``todo/smc_screen_design.md`` (2026-10-22). Not part of the production path. The October 3
SMC (:mod:`spased.dev.jax_smc`) is left untouched.

Path ``pi_beta ∝ q(theta) exp(beta V(theta))``, beta: 0 -> 1, q the driver's exact reference (exact joint prior
draws). Per step:

1. the next temperature: the largest step whose conditional ESS fraction (Zhou, Johansen & Aston 2016), computed
   with the current unequal weights, is >= ``cess_target``; float32-representable (the target receives float32),
   no minimum step (a step that cannot advance is a numerical stop);
2. reweight with the incoming normalized weights (log R = logsumexp(log W + delta V)); log evidence += log R;
3. systematic resampling when ESS = 1 / sum W^2 < ``ess_resample`` N (then W = 1/N, else the unequal weights carry);
4. mutation at the new temperature: a FIXED number of full production sweeps (no state-dependent stopping);
5. checkpoint. A step whose reweighting/resampling is done but whose mutation is not is stored as *pending* with its
   mutation seed; resume replays that mutation with the same seed and never repeats a reweighting or resampling.

Host arithmetic is float64 in log space. Region labels (optional ``labeler``) are evaluation only: they never choose
temperatures, mutation lengths or resampling.

Entry points: the host primitives (:func:`normalize_log_weights`, :func:`ess`, :func:`cess_fraction`,
:func:`next_beta`, :func:`reweight`, :func:`systematic_resample`), the loop :func:`smc_run` (generic: any init /
mutate callables), and :func:`lane_mutator` (mutation as fixed-temperature lanes of the production driver at explicit
temperatures, borrowing a compatible slot's frozen settings from an exploration pilot).
"""

import os
import pickle
import time

import numpy as np
from scipy.special import logsumexp

__all__ = ["SMCStop", "normalize_log_weights", "ess", "cess_fraction", "next_beta", "reweight",
           "systematic_resample", "smc_run", "lane_mutator", "lane_evaluator", "exact_prior_init",
           "load_smc_checkpoint"]


class SMCStop(RuntimeError):
    """A hard stop of the screen (numerical, bookkeeping); the message names the reason."""


# ---------------------------------------------------------------------------
# host primitives (float64, log space)
# ---------------------------------------------------------------------------

def normalize_log_weights(logw):
    logw = np.asarray(logw, float)
    return logw - logsumexp(logw)


def ess(logW):
    """ESS = 1 / sum W_i^2 of normalized log weights."""
    return float(np.exp(-logsumexp(2.0 * np.asarray(logW, float))))


def cess_fraction(logW, V, delta):
    """Conditional ESS fraction of a step ``delta`` (Zhou et al. 2016):
    (sum_i W_i e^{a_i})^2 / sum_i W_i e^{2 a_i}, a = delta V, W normalized."""
    a = float(delta) * np.asarray(V, float)
    logW = np.asarray(logW, float)
    return float(np.exp(2.0 * logsumexp(logW + a) - logsumexp(logW + 2.0 * a)))


def _f32(b):
    """The float32 value the target receives, as a float64 (never above b)."""
    x = np.float32(b)
    if float(x) > b:
        x = np.nextafter(x, np.float32(-np.inf))
    return float(x)


def next_beta(logW, V, beta, cess_target=0.8, beta_end=1.0, iters=200):
    """The next temperature (float32-representable, <= beta_end) with conditional ESS fraction >= ``cess_target``:
    the endpoint if it qualifies, else bisection on the step. Raises :class:`SMCStop` if no representable step above
    ``beta`` qualifies. Returns ``(beta_new, cess)``."""
    beta = float(beta)
    if not np.all(np.isfinite(V)):
        raise SMCStop("non-finite V in the population")
    end = _f32(beta_end) if _f32(beta_end) == beta_end else float(beta_end)
    if cess_fraction(logW, V, end - beta) >= cess_target:
        return end, cess_fraction(logW, V, end - beta)
    lo, hi = 0.0, end - beta
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        if cess_fraction(logW, V, mid) >= cess_target:
            lo = mid
        else:
            hi = mid
    b_new = _f32(beta + lo)
    if not b_new > beta:
        raise SMCStop(f"no float32-representable temperature step above beta = {beta!r} meets "
                      f"CESS >= {cess_target} (largest admissible step {lo:.3g})")
    c = cess_fraction(logW, V, b_new - beta)
    if c < cess_target - 1e-9:
        raise SMCStop(f"bookkeeping: snapped step has CESS {c:.6f} < {cess_target}")
    return b_new, c


def reweight(logW, V, delta):
    """Reweight normalized log weights by ``delta * V``. Returns ``(logW_new normalized, log R)``,
    log R = log sum_i W_i e^{delta V_i} (the evidence increment)."""
    a = float(delta) * np.asarray(V, float)
    if not np.all(np.isfinite(a)):
        raise SMCStop("non-finite incremental weights")
    t = np.asarray(logW, float) + a
    logR = float(logsumexp(t))
    if not np.isfinite(logR):
        raise SMCStop("all incremental weights zero")
    return t - logR, logR


def systematic_resample(logW, rng):
    """Parent indices by systematic resampling of normalized log weights."""
    W = np.exp(np.asarray(logW, float))
    N = len(W)
    c = np.cumsum(W)
    c[-1] = 1.0
    u = (rng.random() + np.arange(N)) / N
    return np.searchsorted(c, u, side="left").astype(int)


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------

def _save(path, obj):
    if path is None:
        return
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def load_smc_checkpoint(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _family_stats(logW, roots):
    W = np.exp(logW)
    fam = np.bincount(roots, weights=W)
    fam = fam[fam > 0]
    a = fam / fam.sum()
    return {"n_roots": int(len(a)), "family_ess": float(1.0 / np.sum(a ** 2)), "largest_family": float(a.max())}


def _label_stats(logW, labels):
    if labels is None:
        return None
    W = np.exp(logW)
    out = {}
    for l in np.unique(labels):
        m = labels == l
        w = W[m]
        out[int(l)] = {"mass": float(w.sum()), "count": int(m.sum()),
                       "ess": float(w.sum() ** 2 / np.sum(w ** 2)) if w.sum() > 0 else 0.0}
    return out


def _movement(S_pre, S_trace, scale, parents_after):
    """Per-summary pre/post correlation and standardized squared displacement at each recorded sweep; spread of
    children of one parent (after resampling) relative to the population sd, at the last recorded sweep."""
    if S_pre is None or not S_trace:
        return None
    out = {}
    sc = np.where(np.asarray(scale, float) > 0, np.asarray(scale, float), 1.0)
    for k, S in sorted(S_trace.items()):
        corr = np.array([np.corrcoef(S_pre[:, j], S[:, j])[0, 1] if np.std(S_pre[:, j]) > 0 and np.std(S[:, j]) > 0
                         else np.nan for j in range(S.shape[1])])
        msd = np.mean(((S - S_pre) / sc) ** 2, axis=0)
        out[int(k)] = {"corr": corr, "msd": msd}
    if parents_after is not None:
        S_last = S_trace[max(S_trace)]
        fam_sd = []
        for p in np.unique(parents_after):
            m = parents_after == p
            if m.sum() > 1:
                fam_sd.append(S_last[m].std(0))
        if fam_sd:
            out["duplicate_spread"] = np.mean(fam_sd, axis=0) / (S_last.std(0) + 1e-30)
    return out


def smc_run(init, mutate, n_particles, k_sweeps=20, cess_target=0.8, ess_resample=0.5, beta_end=1.0,
            seed=0, checkpoint_path=None, time_budget=None, labeler=None, summary_scale=None, verbose=1):
    """Adaptive tempered SMC with checkpoint / exact resume.

    Parameters
    ----------
    init : callable ``(n, rng) -> dict(theta, V, S)``
        N independent exact draws of q at beta = 0 with their V and summaries (S may be None).
    mutate : callable ``(theta, beta, k_sweeps, seed, deadline) -> dict(theta, V, S, S_trace, diag) or None``
        A fixed number of pi_beta-invariant sweeps; ``None`` if stopped by the deadline (the step stays pending).
        ``S_trace``: {sweep: summaries} at recorded sweeps (optional).
    n_particles, k_sweeps, cess_target, ess_resample, beta_end : the screen settings (frozen in the checkpoint).
    seed : int
        Host stream (resampling, mutation seeds).
    checkpoint_path : str, optional
        Resumed if it exists (the stored settings win; a mismatch raises).
    time_budget : float, optional
        Seconds for this call.
    labeler : callable ``(S, V) -> labels``, optional
        Evaluation-only labels per particle.
    summary_scale : array, optional
        Frozen per-summary scale for displacement diagnostics (e.g. the pilot's ``sd_ref``).

    Returns
    -------
    dict: the state (``status`` "done" / "stopped" / "stopped: <reason>"), with ``theta``, ``logW``, ``log_Z``,
    ``beta``, ``records`` (one per step), ``parents`` (per resampling), ``roots``.
    """
    settings = {"n_particles": int(n_particles), "k_sweeps": int(k_sweeps), "cess_target": float(cess_target),
                "ess_resample": float(ess_resample), "beta_end": float(beta_end), "seed": int(seed)}
    deadline = None if time_budget is None else time.time() + float(time_budget)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        st = load_smc_checkpoint(checkpoint_path)
        if st["settings"] != settings:
            raise SMCStop(f"checkpoint settings {st['settings']} differ from {settings}")
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng_state"]
    else:
        rng = np.random.default_rng(int(seed))
        t0 = time.time()
        p0 = init(int(n_particles), rng)
        N = int(n_particles)
        st = {"settings": settings, "status": "running", "step": 0, "beta": 0.0,
              "theta": np.asarray(p0["theta"], np.float32), "V": np.asarray(p0["V"], float),
              "S": None if p0.get("S") is None else np.asarray(p0["S"], float),
              "logW": np.full(N, -np.log(N)), "log_Z": 0.0, "roots": np.arange(N), "parents": [],
              "records": [], "pending": None, "seconds": time.time() - t0}
        st["rng_state"] = rng.bit_generator.state
        _save(checkpoint_path, st)
    N = settings["n_particles"]
    while True:
        if st["pending"] is None:
            if st["beta"] >= settings["beta_end"]:
                st["status"] = "done"
                break
            if deadline is not None and time.time() > deadline:
                st["status"] = "stopped"
                break
            try:
                b_new, cess = next_beta(st["logW"], st["V"], st["beta"], settings["cess_target"],
                                        settings["beta_end"])
                logW, logR = reweight(st["logW"], st["V"], b_new - st["beta"])
            except SMCStop as err:
                st["status"] = f"stopped: {err}"
                break
            ess_before = ess(logW)
            parents = None
            if ess_before < settings["ess_resample"] * N:
                parents = systematic_resample(logW, rng)
                st["theta"], st["V"] = st["theta"][parents], st["V"][parents]
                st["S"] = None if st["S"] is None else st["S"][parents]
                st["roots"] = st["roots"][parents]
                logW = np.full(N, -np.log(N))
                st["parents"].append(parents)
            st["logW"] = logW
            st["log_Z"] += logR
            st["pending"] = {"beta_new": b_new, "delta": b_new - st["beta"], "cess": cess, "logR": logR,
                             "ess_before": ess_before, "ess_after": ess(logW), "resampled": parents is not None,
                             "n_distinct_parents": None if parents is None else int(len(np.unique(parents))),
                             "parents": parents, "mut_seed": int(rng.integers(0, 2 ** 62))}
            st["rng_state"] = rng.bit_generator.state
            _save(checkpoint_path, st)
        pend = st["pending"]
        t0 = time.time()
        out = mutate(st["theta"], pend["beta_new"], settings["k_sweeps"], pend["mut_seed"], deadline)
        if out is None:
            st["status"] = "stopped"
            break
        S_pre = st["S"]
        st["theta"] = np.asarray(out["theta"], np.float32)
        st["V"] = np.asarray(out["V"], float)
        st["S"] = None if out.get("S") is None else np.asarray(out["S"], float)
        if not np.all(np.isfinite(st["V"])):
            st["status"] = "stopped: non-finite V after mutation"
            _save(checkpoint_path, st)
            break
        st["beta"] = pend["beta_new"]
        st["step"] += 1
        sec = time.time() - t0
        st["seconds"] += sec
        scale = (summary_scale if summary_scale is not None else
                 (None if S_pre is None else S_pre.std(0)))
        rec = {k: pend[k] for k in ("beta_new", "delta", "cess", "logR", "ess_before", "ess_after", "resampled",
                                    "n_distinct_parents")}
        rec.update(step=st["step"], log_Z=st["log_Z"], seconds=sec, diag=out.get("diag"),
                   **_family_stats(st["logW"], st["roots"]),
                   labels=_label_stats(st["logW"], None if labeler is None or st["S"] is None
                                       else np.asarray(labeler(st["S"], st["V"]))),
                   movement=_movement(S_pre, out.get("S_trace"), scale, pend["parents"]),
                   V_quantiles=np.percentile(st["V"], [5, 50, 95]))
        st["records"].append(rec)
        st["pending"] = None
        _save(checkpoint_path, st)
        if verbose:
            print(f"[smc] step {st['step']:4d}: beta {st['beta']:.6g} (CESS {rec['cess']:.2f}), ESS "
                  f"{rec['ess_before']:.0f}{' -> resampled' if rec['resampled'] else ''}, log Z {st['log_Z']:.3f}, "
                  f"families {rec['n_roots']} (largest {rec['largest_family']:.2f}), {sec:.1f} s", flush=True)
    _save(checkpoint_path, st)
    return st


# ---------------------------------------------------------------------------
# mutation as fixed-temperature lanes of the production driver
# ---------------------------------------------------------------------------

def lane_mutator(pilot, run_lanes, record_sweeps=(2, 5, 10, 20), independence="pilot", verbose=0):
    """Mutation for :func:`smc_run`: all particles run as fixed-temperature lanes of the driver at the requested
    temperature, borrowing one slot's frozen settings (step size, adapted metric, matched integration time) from
    the exploration ``pilot`` (a production result of the same target and preconditioners).

    - Source slot: among the pilot's positive slots in the same preconditioner band as the requested beta (bands
      are assigned by nearest ln beta, as the driver does), the nearest in ln beta: the inherited metric is in the
      coordinates the lane will use. No compatible slot -> :class:`SMCStop`.
    - Target temperature: the requested beta for every lane (``continue_from["betas"]``, which the driver uses for
      the tempered target, slices and independence acceptance).
    - Independence proposals (exact q proposals, acceptance min(0, beta [V' - V])): eligible iff beta <= the
      pilot's frozen eligibility bound (its hottest contiguous slots with the mask on), ``independence="pilot"``;
      ``False`` disables them.
    - Random streams: the lanes' JAX key and host stream come from ``seed`` (not the pilot's keys).
    - Slot 0 (the driver's reference slot) is auxiliary: its states never enter the population.

    ``run_lanes(continue_from, num_sweeps, deadline) -> result`` runs the driver with ``exchange=False``,
    ``region=None``, ``trace_every=1`` (e.g. :func:`spased.fitting.production.run_production_ladder` with the
    scene arguments, or :func:`spased.fitting.jax_pt.replica_exchange` with a toy target); it should return a
    result with ``stopped_early`` when the deadline cut it short.
    """
    from ..fitting.jax_pt import fixed_temperature_start, _assign_bands
    betas_p = np.asarray(pilot["betas"], float)
    band_betas = np.asarray(pilot["band_betas"], float)
    band_p = _assign_bands(betas_p, band_betas)
    mask_p = np.asarray(pilot["state"].get("independence_mask", np.zeros(len(betas_p), bool)), bool)
    k = 1
    while k < len(betas_p) and mask_p[k]:
        k += 1
    beta_ind = float(betas_p[k - 1]) if (independence == "pilot" and k > 1) else 0.0

    def source_slot(beta):
        b = int(_assign_bands([beta], band_betas)[0])
        cand = np.flatnonzero((band_p == b) & (betas_p > 0))
        cand = cand[cand >= 1]
        if not len(cand):
            raise SMCStop(f"no pilot slot in band {b} for beta = {beta:.6g}")
        return int(cand[np.argmin(np.abs(np.log(betas_p[cand]) - np.log(beta)))])

    def mutate(theta, beta, k_sweeps, seed, deadline):
        theta = np.asarray(theta)
        n = len(theta)
        s = source_slot(float(beta))
        start = fixed_temperature_start(pilot, np.full(n, s), theta, phase="production")
        start["betas"] = np.asarray(start["betas"], float).copy()
        start["betas"][1:] = float(beta)
        st = start["state"]
        st["independence_mask"] = np.concatenate([[False], np.full(n, 0.0 < beta <= beta_ind)])
        r = np.random.default_rng(int(seed))
        st["key"] = r.integers(0, 2 ** 31, 2).astype(np.uint32)
        st["rng_state"] = np.random.default_rng(int(r.integers(0, 2 ** 62))).bit_generator.state
        res = run_lanes(start, int(k_sweeps), deadline)
        if res.get("stopped_early"):
            return None
        fin = res["state"]
        if np.asarray(res["betas"])[1:].size and not np.allclose(np.asarray(res["betas"])[1:], np.float32(beta)):
            raise SMCStop("the driver did not keep the requested temperature")
        out = {"theta": np.asarray(fin["theta"])[1:], "V": np.asarray(fin["V"], float)[1:],
               "S": None if fin.get("S") is None else np.asarray(fin["S"], float)[1:]}
        summ = res.get("summaries")
        if summ is not None and len(summ):
            summ = np.asarray(summ, float)
            out["S_trace"] = {int(j): summ[j - 1, 1:] for j in record_sweeps if 1 <= j <= len(summ)}
        acc = np.asarray(res.get("acceptance", np.zeros((0, n + 1))), float)
        nl = np.asarray(res.get("n_leapfrog", np.zeros((0, n + 1))), float)
        ip = np.asarray(res.get("independence_p", np.zeros((0, n + 1))), float)
        out["diag"] = {"source_slot": s, "source_beta": float(betas_p[s]), "band": int(band_p[s]),
                       "independence": bool(0.0 < beta <= beta_ind),
                       "acceptance": float(np.nanmean(acc[:, 1:])) if acc.size else np.nan,
                       "n_leapfrog": float(np.nanmean(nl[:, 1:])) if nl.size else np.nan,
                       "independence_acceptance": float(np.nanmean(ip[:, 1:])) if ip.size and
                       np.isfinite(ip[:, 1:]).any() else np.nan,
                       "seconds": float(np.sum(res.get("seconds", [0.0])))}
        return out

    mutate.beta_independence = beta_ind
    mutate.source_slot = source_slot
    return mutate


def lane_evaluator(pilot, run_lanes):
    """``(theta) -> (V, S)`` by a zero-sweep lane call (the driver evaluates new states at the start of a call;
    V does not depend on the temperature). For the beta = 0 population."""
    from ..fitting.jax_pt import fixed_temperature_start
    s = int(np.argmax(np.asarray(pilot["betas"], float)))

    def evaluate(theta):
        theta = np.asarray(theta)
        res = run_lanes(fixed_temperature_start(pilot, np.full(len(theta), s), theta, phase="production"), 0, None)
        fin = res["state"]
        if fin.get("V") is None:
            raise SMCStop("the zero-sweep lane call returned no V")
        return (np.asarray(fin["V"], float)[1:],
                None if fin.get("S") is None else np.asarray(fin["S"], float)[1:])
    return evaluate


def exact_prior_init(model, spatial_priors, evaluate):
    """``init`` for :func:`smc_run` on a scene whose driver reference is the exact joint prior (q = prior):
    N independent exact prior draws (:func:`spased.fitting.prior_draws.draw_exact_prior`) and their V and summaries
    (``evaluate``, e.g. :func:`lane_evaluator`). Check first that the pilot's reference is the full prior."""
    from ..fitting.prior_draws import draw_exact_prior

    def init(n, rng):
        theta, _ = draw_exact_prior(model, spatial_priors, int(n), rng)
        V, S = evaluate(theta)
        return {"theta": theta, "V": V, "S": S}
    return init
