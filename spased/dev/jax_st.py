"""
jax_st.py -- non-reversible simulated tempering (NRST; experimental, N3).

``M`` chains walk the temperature levels ``0 = beta_0 < ... < beta_{K-1} =
1`` of a converted replica-exchange ladder (Biron-Lattes, Campbell &
Bouchard-Côté 2023, arXiv:2309.05578; design: ``todo/n3_nrst_design.md``).
Each chain ``j`` has a physical state ``x_j``, a level ``i_j`` and a
direction ``e_j`` in ``{-1, +1}``; the extended target is a product over
chains of

    pi(x, i, e) ∝ q(x) exp(beta_i V(x) - c_i) / 2,

``c_i ≈ ln Z(beta_i)`` the level log-weights. Conditional on the level, ``x``
follows ``pi_i`` exactly for any fixed ``c``; weight errors change level
occupancy and mixing only. Every sweep:

1. chains at level 0 get a fresh exact draw from ``q``;
2. independence proposals from ``q`` at the hot levels the replica-exchange
   warmup marked;
3. the local kernels (fixed-length HMC or MAMS plus collective slice moves)
   in the level's preconditioner band, metric, step size and integration
   time, with a leapfrog count per chain (its own jitter); chains are sorted
   by level into lockstep batches (execution only);
4. every chain proposes ``i -> i + e``, accepted with ``min(1, exp((beta_{i+e}
   - beta_i) V - (c_{i+e} - c_i)))``; the direction flips on rejection.

Procedure: the replica-exchange warmup (:mod:`.jax_pt`) adapts the ladder and
every per-temperature setting; :func:`st_start_from_pt` converts its result
(a level subset at a target edge rejection, BAR weights, dispersed chain
starts); :func:`simulated_tempering` adapts the weights only
(Rao-Blackwellized stochastic approximation, Tan 2017), validates them
frozen, then runs production with everything frozen. Regeneration happens at
the lifted atom: a sweep that starts at level 0 moving down. Tours (first
``beta = 1`` arrival after a regeneration), round trips and regeneration
cycles are counted per chain from the first production regeneration on.

:func:`compare_tempering` compares a replica-exchange and a simulated
tempering run at matched wall time (tour rates with their uncertainty, and
``beta = 1`` ESS by a ratio estimator over wall-time blocks, the same for
both drivers).
"""

import copy
import os
import pickle
import time

import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import expit

from ..utils.jax_dtype import float_dtype as _float_dtype
from ..utils.verbosity import verbosity
from ..fitting.jax_pt import (DRIVER_REVISION, _ensure_compilation_cache, _make_hmc_kernel,
                     _make_mams_kernel, _make_observer, _note)

__all__ = ["st_start_from_pt", "simulated_tempering", "run_simulated_tempering",
           "bar_log_ratio", "ratio_ess", "st_report", "compare_tempering"]


# ---------------------------------------------------------------------------
# conversion from a replica-exchange run
# ---------------------------------------------------------------------------

def bar_log_ratio(w0, w1, iters=200, a0=None, a1=None):
    """Bennett acceptance ratio estimate of ``ln(Z_1 / Z_0)``.

    ``w0``: ``ln(pi~_1 / pi~_0)`` at draws from ``pi_0``; ``w1``: the same
    log ratio at draws from ``pi_1`` (``-inf`` allowed: a draw outside the
    other density's support). ``a0``, ``a1``: optional weights per draw
    (effective-sample weights for correlated draws; default 1). Solves
    ``sum_0 a expit(w - d - m) = sum_1 a expit(d - w + m)``,
    ``m = ln(sum a0 / sum a1)``, by bisection (the left side falls and the
    right side rises with ``d``)."""
    w0 = np.asarray(w0, dtype=float).ravel()
    w1 = np.asarray(w1, dtype=float).ravel()
    a0 = np.ones_like(w0) if a0 is None else np.asarray(a0, dtype=float).ravel()
    a1 = np.ones_like(w1) if a1 is None else np.asarray(a1, dtype=float).ravel()
    ok0, ok1 = ~np.isnan(w0), ~np.isnan(w1)
    w0, w1, a0, a1 = w0[ok0], w1[ok1], a0[ok0], a1[ok1]
    if w0.size == 0 or w1.size == 0:
        raise ValueError("bar_log_ratio: needs draws from both densities")
    fin = np.concatenate([w0[np.isfinite(w0)], w1[np.isfinite(w1)]])
    if fin.size == 0:
        raise ValueError("bar_log_ratio: no finite log ratio")
    m = np.log(a0.sum() / a1.sum())
    lo, hi = fin.min() - 50.0, fin.max() + 50.0
    for _ in range(int(iters)):
        mid = 0.5 * (lo + hi)
        if (a0 * expit(w0 - mid - m)).sum() - (a1 * expit(mid - w1 + m)).sum() > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _edge_acceptance(Va, Vb, dbeta, dc):
    """Mean level-move acceptance up (draws ``Va`` at the lower level) and
    down (draws ``Vb`` at the upper level) for a temperature step ``dbeta``
    and weight step ``dc``."""
    with np.errstate(invalid="ignore", over="ignore"):
        lu = dbeta * np.asarray(Va, dtype=float) - dc
        ld = dc - dbeta * np.asarray(Vb, dtype=float)
    lu = np.where(np.isnan(lu), -np.inf, lu)
    ld = np.where(np.isnan(ld), -np.inf, ld)
    return (float(np.mean(np.exp(np.minimum(0.0, lu)))),
            float(np.mean(np.exp(np.minimum(0.0, ld)))))


def st_start_from_pt(pt_result, n_chains=16, edge_rejection=0.5, burn_fraction=0.25,
                     states="auto", verbose=True):
    """Simulated-tempering start from a replica-exchange result (stage 2).

    Parameters
    ----------
    pt_result : dict
        A result or checkpoint of :func:`.jax_pt.run_replica_exchange` (or
        :func:`.jax_pt.replica_exchange`) whose warmup has finished, run with
        a fixed-length local kernel (``"hmc"`` or ``"mams"``).
    n_chains : int
        ``M``, the number of chains.
    edge_rejection : float
        Levels are a subset of the final ladder, chosen greedily from
        ``beta = 0`` up: each next level is the furthest slot whose estimated
        level-move rejection ``1 - (up + down) / 2`` from the current level is
        at most ``edge_rejection``; ``beta = 1`` is always kept. Where even
        the adjacent slot exceeds it, that edge is kept and flagged
        (``edges["over_threshold"]``).
    burn_fraction : float
        Leading fraction of the last warmup phase's sweeps left out of the
        weight and edge estimates.
    states : "auto" or array (n_slots, ndim)
        Chain states per slot. ``"auto"``: the result's ``warmup_end``
        snapshot, else its first production ladder snapshot
        (``ladder_samples[0]``, taken after a production sweep; the start
        records ``pt_production_from`` so that comparisons start the
        replica-exchange production there too).

    Every level inherits its slot's preconditioner band, step size,
    integration time, adapted metric and independence flag. The level
    weights are BAR estimates of ``ln Z`` between adjacent slots from the
    ``V`` records of the last warmup phase on the final ladder (the
    step-size phase), summed over the slots between kept levels. Chain ``j``
    starts at level ``round(j (K - 1) / (M - 1))`` (both ends included) in
    that slot's state, directions alternating.

    Returns
    -------
    dict
        The ``start`` for :func:`simulated_tempering` /
        :func:`run_simulated_tempering`.
    """
    res = pt_result
    st = res["state"]
    if st.get("phase") == "warmup":
        raise ValueError("st_start_from_pt: the replica-exchange warmup has not finished")
    betas = np.asarray(res["betas"], dtype=float)
    N = len(betas)
    settings = dict(res.get("settings", {}))
    kernel = settings.get("local_kernel", "nuts")
    if kernel not in ("hmc", "mams"):
        raise ValueError("st_start_from_pt: needs a run with a fixed-length local kernel "
                         f"('hmc' or 'mams'; this one used {kernel!r}): the integration "
                         "times are inherited per level")
    if st.get("T_hmc") is None:
        raise ValueError("st_start_from_pt: the run has no calibrated integration times")
    T = np.asarray(st["T_hmc"], dtype=float)

    Vtr = None
    for rd in reversed(res.get("rounds", [])):
        tr = rd.get("trace") or {}
        b = np.asarray(rd.get("betas", []), dtype=float)
        if len(b) == N and np.allclose(b, betas) and len(tr.get("V", [])):
            Vtr = np.asarray(tr["V"], dtype=float)
            break
    if Vtr is None:
        raise ValueError("st_start_from_pt: no warmup phase on the final ladder with V records")
    Vtr = Vtr[int(np.floor(float(burn_fraction) * len(Vtr))):]
    if len(Vtr) < 8:
        raise ValueError(f"st_start_from_pt: only {len(Vtr)} sweeps for the weights")

    # BAR between adjacent slots
    dlz = np.zeros(N - 1)
    for k in range(N - 1):
        db = betas[k + 1] - betas[k]
        with np.errstate(invalid="ignore"):
            dlz[k] = bar_log_ratio(db * Vtr[:, k], db * Vtr[:, k + 1])
    logz = np.concatenate([[0.0], np.cumsum(dlz)])

    def edge(a, b):
        return _edge_acceptance(Vtr[:, a], Vtr[:, b], betas[b] - betas[a], logz[b] - logz[a])

    r_max = float(edge_rejection)
    slots, over = [0], []
    a = 0
    while a < N - 1:
        best = None
        for b in range(a + 1, N):
            up, down = edge(a, b)
            if 1.0 - 0.5 * (up + down) <= r_max:
                best = b
            else:
                break
        if best is None:
            best = a + 1
            over.append(len(slots) - 1)
        slots.append(best)
        a = best
    slots = np.asarray(slots, dtype=int)
    K = len(slots)
    ups, downs = np.zeros(K - 1), np.zeros(K - 1)
    for e in range(K - 1):
        ups[e], downs[e] = edge(slots[e], slots[e + 1])

    ndim = int(res.get("ndim", np.asarray(st["theta"]).shape[1]))
    met = dict(st.get("metric") or {})
    k_rank = int(settings.get("metric_rank", 0))
    if met.get("sig") is not None:
        metric = {k: np.asarray(met[k], dtype=np.float32)[slots] for k in ("sig", "U", "s")}
    else:
        metric = {"sig": np.ones((K, ndim), np.float32),
                  "U": np.zeros((K, ndim, k_rank), np.float32),
                  "s": np.zeros((K, k_rank), np.float32)}

    pt_from = 0
    if isinstance(states, str):
        if states != "auto":
            raise ValueError("states must be 'auto' or an array")
        we = res.get("warmup_end")
        if we is not None and np.allclose(np.asarray(we["betas"], dtype=float), betas):
            TH_all, source = np.asarray(we["theta"]), "warmup_end"
        elif len(res.get("ladder_samples", [])):
            TH_all = np.asarray(res["ladder_samples"][0])
            sw = int(np.asarray(res["ladder_sweeps"])[0])
            source = f"ladder_samples[0] (after production sweep {sw})"
            pt_from = sw + 1
        else:
            raise ValueError("st_start_from_pt: the result has neither a warmup_end snapshot "
                             "nor production ladder snapshots; pass states=")
    else:
        TH_all, source = np.asarray(states), "given"
        if TH_all.shape[0] != N:
            raise ValueError("st_start_from_pt: states needs one row per slot")

    M = int(n_chains)
    if M < 1:
        raise ValueError("n_chains must be >= 1")
    lev = np.round(np.arange(M) * (K - 1) / max(M - 1, 1)).astype(int)
    dirn = np.where(np.arange(M) % 2 == 0, 1, -1)
    indep = np.asarray(st.get("independence_mask", np.zeros(N, bool)), dtype=bool)
    band_of = np.asarray(res["band_of_slot"], dtype=int)

    start = {"kind": "nrst_start", "betas": betas[slots].copy(), "c": logz[slots] - logz[0],
             "step_size": np.asarray(res["step_size"], dtype=float)[slots],
             "T_hmc": T[slots].copy(), "band_of_level": band_of[slots],
             "independence": indep[slots], "metric": metric,
             "sd_ref": np.asarray(st["sd_ref"], dtype=float),
             "band_betas": np.asarray(res["band_betas"], dtype=float), "ndim": ndim,
             "settings": {k: settings.get(k) for k in
                          ("local_kernel", "hmc_length", "hmc_length_scale", "hmc_jitter",
                           "n_local", "max_tree_depth", "metric", "metric_rank")},
             "theta": np.asarray(TH_all[slots[lev]], dtype=np.float32),
             "pt_V": Vtr[:, slots].astype(np.float32),
             "level": lev, "direction": dirn,
             "start_info": {"state_source": source, "pt_production_from": pt_from,
                            "pt_slots": slots, "pt_betas": betas, "pt_log_z": logz,
                            "n_weight_sweeps": len(Vtr), "edge_rejection": r_max,
                            "edges": {"accept_up": ups, "accept_down": downs,
                                      "rejection": 1.0 - 0.5 * (ups + downs),
                                      "over_threshold": np.asarray(over, dtype=int)},
                            "pt_driver_revision": settings.get("driver_revision")}}
    for k in ("theta_ref", "preconditioners", "reference", "summary_names"):
        if k in res:
            start[k] = res[k]
    if verbose:
        rj = start["start_info"]["edges"]["rejection"]
        asym = np.abs(np.log(np.maximum(ups, 1e-12) / np.maximum(downs, 1e-12)))
        print(f"[simulated tempering] {K} levels from {N} slots (edge rejection <= {r_max:g}: "
              f"mean {rj.mean():.2f}, max {rj.max():.2f}"
              + (f"; {len(over)} edges over the threshold" if over else "")
              + f"); BAR ln Z(1) - ln Z(0) = {logz[-1] - logz[0]:.1f} from {len(Vtr)} sweeps; "
              f"max |ln(up / down)| per edge {asym.max():.2f}; {M} chains from {source}")
    return start


# ---------------------------------------------------------------------------
# generic core
# ---------------------------------------------------------------------------

def _stacked_band_arrays(bands):
    """Every band's arrays stacked (one kernel for all bands, each chain
    selecting its band's arrays); None for a single band."""
    if len(bands) < 2:
        return None
    par = [b.get("parametric") for b in bands]
    if any(p is None for p in par) or any(p["signature"] != par[0]["signature"] for p in par):
        raise ValueError("simulated tempering mixes preconditioner bands in one batch: every "
                         "band needs the same parametric form (scene targets provide it)")
    shapes = [jax.tree.map(lambda a: (np.shape(a), str(jnp.asarray(a).dtype)), p["P"])
              for p in par]
    if any(sh != shapes[0] for sh in shapes):
        raise ValueError("simulated tempering: the bands' arrays differ in shape")
    return jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]),
                        *[p["P"] for p in par])


def _directional(a, K):
    """Per-edge mean level-move acceptance up and down from a phase's
    accumulators, and the level occupancy they imply. With exact weights the
    two are equal in expectation (both are ``(1 / Z w) ∫ min(w_k pi~_k,
    w_{k+1} pi~_{k+1})`` up to the normalizer of their own level), so
    ``ln(up / down)`` estimates the edge's occupancy-weight error and its
    cumulative sum the log occupancy of each level relative to level 0
    (assuming each level's states follow its distribution)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        up = a["up_sum"] / a["up_n"]
        dn = a["down_sum"] / a["down_n"]
        vu = np.maximum(a["up_sq"] / a["up_n"] - up ** 2, 0.0)
        vd = np.maximum(a["down_sq"] / a["down_n"] - dn ** 2, 0.0)
        tested = (a["up_n"] > 0) & (a["down_n"] > 0) & (up > 0) & (dn > 0)
        r = np.where(tested, np.log(up / dn), 0.0)
        vr = np.where(tested, vu / (a["up_n"] * up ** 2) + vd / (a["down_n"] * dn ** 2), 0.0)
    delta = np.concatenate([[0.0], np.cumsum(r)])
    lme = np.log(np.mean(np.exp(delta - delta.max()))) + delta.max()
    return {"accept_up": up, "accept_down": dn, "edge_tested": tested,
            "log_occupancy_implied": delta - lme,
            "log_occupancy_se": np.sqrt(np.concatenate([[0.0], np.cumsum(vr)])),
            "attempts_up": a["up_n"].copy(), "attempts_down": a["down_n"].copy()}


def _memory(a, names, min_n=5):
    """Origin memory per level group: mean summaries of chains whose last
    end was the reference minus those whose last end was ``beta = 1``, in
    units of the group's pooled sd; largest absolute value per group."""
    n = a["mem_n"]
    G = n.shape[0]
    out = np.full(G, np.nan)
    which = [None] * G
    for g in range(G):
        if n[g, 0] < min_n or n[g, 1] < min_n:
            continue
        m = a["mem_sum"][g] / n[g][:, None]
        tot = n[g].sum()
        mu = a["mem_sum"][g].sum(0) / tot
        var = a["mem_sq"][g].sum(0) / tot - mu ** 2
        sd = np.sqrt(np.maximum(var, 0.0))
        with np.errstate(invalid="ignore", divide="ignore"):
            z = np.where(sd > 0, (m[0] - m[1]) / sd, 0.0)
        i = int(np.argmax(np.abs(z)))
        out[g], which[g] = float(z[i]), names[i]
    return {"memory": out, "memory_summary": which}


def _cluster_ess(v, cluster):
    """Effective sample size of the mean of ``v`` from the cluster-robust
    variance (clusters independent, any correlation within a cluster):
    ``n^2 var(v) / sum_j n_j^2 (mean_j - mean)^2``, in ``[1, n]``. Draws that
    barely move within a cluster count about once per cluster; a single
    cluster, which gives no check, counts once."""
    v = np.asarray(v, dtype=np.float64)
    n = v.size
    if n < 2:
        return float(n)
    ids, inv, n_j = np.unique(cluster, return_inverse=True, return_counts=True)
    if len(ids) == 1:
        return 1.0
    m = v.mean()
    s2 = np.mean((v - m) ** 2)
    if s2 <= 0.0:
        return float(n)
    mean_j = np.bincount(inv, weights=v) / n_j
    num = np.sum((n_j * (mean_j - m)) ** 2)
    if num <= 0.0:
        return float(len(ids))
    return float(np.clip(s2 * n * n / num, 1.0, n))


def _level_samples(pt_V, bar, K, pt_blocks=10):
    """``V`` draws per level with effective-sample weights: the conversion's
    replica-exchange samples (columns of ``pt_V``; clusters: ``pt_blocks``
    consecutive blocks of sweeps) and every state visited at the level in
    the weight rounds (``bar``: per sweep, each chain's level before the
    level move and its ``V`` after the local moves; clusters: chains). Each
    source's draws at a level share the weight ``ESS / n`` (``_cluster_ess``):
    states visited by chains slower than the ladder are draws from their
    level but strongly correlated, and unweighted they swamp the conversion's
    samples (N3a; ``test_bar_weights_survive_chains_slower_than_the_ladder``).
    Returns per level ``(V, weights)``."""
    vals = [[] for _ in range(K)]
    wts = [[] for _ in range(K)]

    def add(k, v, cl):
        ok = ~np.isnan(v)
        v, cl = v[ok], cl[ok]
        if v.size:
            vals[k].append(v)
            wts[k].append(np.full(v.size, _cluster_ess(v, cl) / v.size))

    n_pt = len(pt_V)
    if n_pt:
        blk = np.arange(n_pt) * int(pt_blocks) // n_pt
        for k in range(K):
            add(k, np.asarray(pt_V[:, k], dtype=np.float64), blk)
    if bar["lev"]:
        L = np.stack(bar["lev"]).astype(int)                 # (sweeps, M)
        Vs = np.stack(bar["V"]).astype(np.float64)
        chain = np.broadcast_to(np.arange(L.shape[1]), L.shape)
        for k in range(K):
            s = L == k
            add(k, Vs[s], chain[s])
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0)
    return [(cat(vals[k]), cat(wts[k])) for k in range(K)]


def _bar_weights(betas, samples, c_prev, min_n=2):
    """Level log-weights ``c`` (``c_0 = 0``) by weighted BAR between adjacent
    levels (``samples``: per level ``(V, weights)``, ``_level_samples``); an
    edge without ``min_n`` draws at both ends (or without a finite log ratio)
    keeps its previous difference. Returns ``(c, draws per level, effective
    draws per level)``."""
    K = len(betas)
    c = np.zeros(K)
    for e in range(K - 1):
        (a, wa), (b, wb) = samples[e], samples[e + 1]
        d = c_prev[e + 1] - c_prev[e]
        if len(a) >= min_n and len(b) >= min_n:
            db = betas[e + 1] - betas[e]
            try:
                with np.errstate(invalid="ignore"):
                    d = bar_log_ratio(db * a, db * b, a0=wa, a1=wb)
            except ValueError:
                pass
        c[e + 1] = c[e] + d
    return (c, np.array([len(x) for x, _ in samples]),
            np.array([float(np.sum(w)) for _, w in samples]))


def _copy_prod(prod):
    """Production bookkeeping copied for a continuation (the run updates its
    arrays in place and appends to its lists; several runs may continue from
    one in-memory result). Stored states are never modified, so the record
    lists are copied shallowly."""
    if prod is None:
        return None
    out = {k: (np.array(v, copy=True) if isinstance(v, np.ndarray)
               else list(v) if isinstance(v, list) else v)
           for k, v in prod.items() if k != "rec"}
    out["rec"] = {k: list(v) for k, v in prod["rec"].items()}
    return out


_REC_KEYS = ("level", "direction", "V", "level_p", "proposed", "acceptance", "n_leapfrog",
             "divergent", "independence_p", "seconds", "clock", "groups", "top_count",
             "top_sum", "top_sumsq", "summaries", "summary_sweeps", "summary_levels",
             "samples", "sample_sweeps", "sample_chains", "ladder_samples", "ladder_levels",
             "ladder_sweeps")


def simulated_tempering(target, start=None, continue_from=None, weight_rounds=(64, 128, 256),
                        weight_method="bar", validate_sweeps=256, num_sweeps=1000, batch_size=8,
                        keep_every=5, keep_ladder_every=None, trace_every=5, gain=0.3,
                        occupancy_groups=8, occupancy_range=(0.5, 2.0), min_tested_fraction=0.5,
                        max_extensions=1, memory_threshold=1.0,
                        min_tours=10, time_budget=None, checkpoint_path=None,
                        checkpoint_every=100, stop_after_sweeps=None, call_start=None,
                        compilation_cache=True, result_extras=None, rng_seed=0, verbose=1):
    """Non-reversible simulated tempering on a generic target.

    Parameters
    ----------
    target : dict
        As for :func:`.jax_pt.replica_exchange` (the same bands, ``V_theta``,
        ``sample_reference``, slice moves and summaries). Several bands need
        their ``parametric`` form (one kernel, chains of different bands in a
        batch).
    start : dict
        From :func:`st_start_from_pt` (levels, per-level settings, weights,
        chain states). Exactly one of ``start`` and ``continue_from``.
    continue_from : dict
        A previous result or checkpoint: continue exactly where it stopped
        (in weight adaptation, validation or production; ``num_sweeps``
        production sweeps in this call).
    weight_rounds : sequence of int
        Sweeps of the weight-adaptation rounds; the weights freeze after the
        last one.
    weight_method : {"bar", "sa"}
        ``"bar"`` (default): at the end of every round, ``c`` is re-estimated
        by BAR between adjacent levels from every state visited at each level
        so far (``V`` after the local moves), pooled with the conversion's
        replica-exchange samples (``start["pt_V"]``). The conditional at a
        level does not depend on the weights, so these are draws from each
        level whatever the weights were when they were taken; the estimate
        needs no traversal of the ladder. Each source's draws at a level are
        weighted by its cluster effective sample size over its draw count
        (chains for the visited states, blocks of sweeps for the conversion
        samples): chains slower than the ladder carry nearly the same state
        across many visits. ``"sa"``: Rao-Blackwellized
        stochastic approximation on occupancy (Tan 2017): after every sweep
        ``c_k += gamma_t K (mean_j p_j(k) - 1/K)``, ``p_j(k) =
        softmax_k(beta_k V_j - c_k)``, gain ``gamma_0 (1 + t / t0)^-0.6``
        (``gamma_0 = gain M / K``, ``t0 = K / M``) and ``1 / (1 / gamma_{t_s}
        + t - t_s)`` in the last round, frozen at the mean over its second
        half. With chains slower than the ladder (the TNG galaxy, N3a) the
        occupancy update follows where the chains happen to be and degrades
        good weights. Both follow the states the chains actually visit:
        origin memory biases either.
    validate_sweeps : int
        Sweeps with the frozen weights before production (not production
        samples). Passes when at least ``min_tested_fraction`` of the edges
        were attempted both ways and the occupancy implied by the directional
        acceptance over those edges is within ``occupancy_range`` times
        uniform at every level (beyond 2 standard errors counts as outside);
        untested edges and whether level moves reached both ends are
        reported (chains slower than the ladder need not cross it in a short
        validation). On failure:
        one more last-stage round of double length and validation again, up
        to ``max_extensions`` (only when this run adapted the weights; weights
        given without ``weight_rounds`` stay as given); then
        ``weights_unsettled`` (production runs as a diagnostic). The directly measured occupancy in
        ``occupancy_groups`` level groups and the origin-memory monitor are
        reported, flagged beyond ``occupancy_range`` and
        ``memory_threshold`` (sd units), not gated.
    num_sweeps : int
        Production sweeps in this call.
    batch_size : int
        Maximum chains per kernel call; ``ceil(M / batch_size)`` equal
        batches of chains sorted by level, padded to one compiled size. Each
        batch runs to its longest chain's leapfrog count, so splitting the
        ladder into sorted batches keeps the hot levels from waiting for the
        cold ones (N3a, TNG galaxy: one batch of 16 had lockstep efficiency
        0.35).
    keep_every, keep_ladder_every, trace_every : int
        Production storage: every ``keep_every``-th ``beta = 1`` visit of
        each chain (state, sweep, chain), every chain's state and level every
        ``keep_ladder_every`` sweeps (None: never), every chain's summaries
        every ``trace_every`` sweeps. Per sweep: levels, directions, ``V``,
        level-move acceptance, local acceptance, leapfrog counts, seconds,
        the wall clock since the start, and the count, sum and sum of squares
        of the summaries at ``beta = 1`` (for :func:`ratio_ess`).
    min_tours : int
        Fewer production tours set ``exploration_unresolved``.
    time_budget, checkpoint_path, checkpoint_every, stop_after_sweeps,
    call_start, compilation_cache, result_extras :
        As for :func:`.jax_pt.replica_exchange`.

    Returns
    -------
    dict
        The frozen per-level settings (``betas``, ``c``, ``step_size``,
        ``T_hmc``, ``band_of_level``, ``independence``, ``metric``),
        ``rounds`` (per adaptation / validation phase: weights, directional
        acceptance, implied and measured occupancy, memory, trace),
        ``validation``, ``weights_unsettled``; production records;
        ``tours``, ``round_trips``, ``cycles`` (rows: chain, start sweep, end
        sweep, reached ``beta = 1``), ``tour_records`` (chain, sweep,
        regeneration sweep), ``open_cycles``; ``exploration_unresolved`` and
        ``unresolved_reasons``; ``timing``; ``state`` (for
        ``continue_from``); ``stopped_early``.
    """
    lvl = verbosity(verbose)
    call_start = time.time() if call_start is None else float(call_start)
    if compilation_cache:
        _ensure_compilation_cache(lvl >= 2)
    if (start is None) == (continue_from is None):
        raise ValueError("simulated_tempering: pass exactly one of start and continue_from")
    src = start if continue_from is None else continue_from
    dtype = _float_dtype()
    ndim = int(target["ndim"])
    bands = list(target["bands"])
    band_betas = np.array([float(b["beta"]) for b in bands])
    if not np.allclose(np.asarray(src["band_betas"], dtype=float), band_betas):
        raise ValueError("simulated_tempering: the target's preconditioner bands differ from "
                         "the start's")
    V_theta = target["V_theta"]
    batch_size = int(batch_size)
    cache = target.setdefault("_compiled", {})

    def cached(key, make):
        if key not in cache:
            cache[key] = make()
        return cache[key]

    observe_all, names = cached(("observer", batch_size),
                                lambda: _make_observer(target, batch_size))
    A_sum = target.get("summary_matrix")
    A_sum = np.eye(ndim) if A_sum is None else np.asarray(A_sum, dtype=np.float64)
    A_dev = jnp.asarray(A_sum, dtype=dtype)
    n_s = A_sum.shape[1]
    extras = dict(result_extras or {})

    # ---- frozen per-level settings -------------------------------------------
    betas = np.asarray(src["betas"], dtype=float)
    K = len(betas)
    if K < 2 or betas[0] != 0.0 or betas[-1] != 1.0 or np.any(np.diff(betas) <= 0):
        raise ValueError("simulated_tempering: levels must rise strictly from 0 to 1")
    eps_l = np.asarray(src["step_size"], dtype=float)
    T_l = np.asarray(src["T_hmc"], dtype=float).copy()
    band_l = np.asarray(src["band_of_level"], dtype=int)
    indep_l = np.asarray(src["independence"], dtype=bool)
    met = src["metric"]
    sig_l, U_l, s_l = (np.asarray(met[k], dtype=np.float32) for k in ("sig", "U", "s"))
    k_rank = U_l.shape[-1]
    cfg = dict(src["settings"])
    kind = cfg.get("local_kernel")
    if kind not in ("hmc", "mams"):
        raise ValueError("simulated_tempering: needs a fixed-length local kernel ('hmc' or 'mams')")
    scale = 1.0 if cfg.get("hmc_length") == "adapt" else float(cfg.get("hmc_length_scale") or 1.0)
    jitter = float(cfg.get("hmc_jitter") if cfg.get("hmc_jitter") is not None else 0.5)
    n_local = int(cfg.get("n_local") or 1)
    max_L = 2 ** int(cfg.get("max_tree_depth") or 10) - 1
    ok_T = np.isfinite(T_l[1:]) & (T_l[1:] > 0)
    if not ok_T.any():
        raise ValueError("simulated_tempering: no finite integration time")
    T_l[1:] = np.where(ok_T, T_l[1:], np.median(T_l[1:][ok_T]))
    with np.errstate(invalid="ignore", divide="ignore"):
        L_base = scale * T_l / eps_l                 # level 0 runs no kernel

    if weight_method not in ("bar", "sa"):
        raise ValueError("weight_method must be 'bar' or 'sa'")
    pt_V = np.asarray(src.get("pt_V", np.zeros((0, K))), dtype=np.float64).reshape(-1, K)

    band_P = _stacked_band_arrays(bands)
    make = _make_mams_kernel if kind == "mams" else _make_hmc_kernel
    local_fn = cached((kind, "lanes", "shared" if band_P is not None else 0, n_local),
                      lambda: make(bands[0], target.get("slice"), V_theta, n_local, dtype,
                                   False, parametric=band_P is not None, summary=A_dev,
                                   per_lane=True))
    seen_shapes = cache.setdefault("shapes", set())
    eps_d, b_d = jnp.asarray(eps_l, dtype=dtype), jnp.asarray(betas, dtype=dtype)
    sig_d, U_d, s_d = (jnp.asarray(x, dtype=dtype) for x in (sig_l, U_l, s_l))
    band_d = jnp.asarray(np.maximum(band_l, 0), dtype=jnp.int32)
    slices_on = "on" if target.get("slice") is not None else "off"

    G = max(1, min(int(occupancy_groups), K))
    grp_of_level = np.zeros(K, dtype=int)
    for gi, idx in enumerate(np.array_split(np.arange(K), G)):
        grp_of_level[idx] = gi
    occ_lo, occ_hi = (float(x) for x in occupancy_range)

    # ---- state ---------------------------------------------------------------
    if continue_from is None:
        rng = np.random.default_rng(int(rng_seed))
        key = jax.random.PRNGKey(int(rng_seed))
        TH = jnp.asarray(start["theta"], dtype=dtype)
        lev = np.asarray(start["level"], dtype=int).copy()
        dirn = np.asarray(start["direction"], dtype=int).copy()
        M = TH.shape[0]
        if len(lev) != M or len(dirn) != M or lev.min() < 0 or lev.max() >= K:
            raise ValueError("simulated_tempering: start levels and states disagree")
        V, S = observe_all(TH)
        V, S = np.array(V, dtype=float), np.array(S, dtype=float)
        if not np.all(np.isfinite(V[lev > 0])):
            raise FloatingPointError("simulated_tempering: non-finite V at a start")
        c = np.asarray(start["c"], dtype=float).copy()
        c -= c[0]
        last_end = np.full(M, -1)
        plan = [{"kind": "adapt", "n": int(n), "stage2": i == len(weight_rounds) - 1}
                for i, n in enumerate(weight_rounds) if int(n) > 0]
        if plan and not plan[-1]["stage2"]:
            plan[-1]["stage2"] = True
        if int(validate_sweeps) > 0:
            plan.append({"kind": "validate", "n": int(validate_sweeps)})
        warm = {"plan": plan, "pos": 0, "sweep": 0, "acc": None,
                "sa": {"t": 0, "t_s": None, "g_s": None}, "extensions": 0,
                "bar": {"lev": [], "V": []}}
        phase = "warmup" if plan else "production"
        rounds, validation, unsettled = [], None, False
        prod = None
        elapsed0, n_done = 0.0, 0
        timing = {}
        start_info = dict(start.get("start_info") or {})
    else:
        stt = continue_from["state"]
        rng = np.random.default_rng()
        rng.bit_generator.state = stt["rng_state"]
        key = jnp.asarray(stt["key"])
        TH = jnp.asarray(stt["theta"], dtype=dtype)
        lev = np.array(stt["level"], dtype=int)
        dirn = np.array(stt["direction"], dtype=int)
        M = TH.shape[0]
        V = np.array(stt["V"], dtype=float)
        S = np.array(stt["S"], dtype=float)
        c = np.array(stt["c"], dtype=float)
        last_end = np.array(stt["last_end"], dtype=int)
        warm = copy.deepcopy(stt["warm"])
        warm.setdefault("bar", {"lev": [], "V": []})
        phase = stt["phase"]
        rounds = list(continue_from.get("rounds", []))
        validation = continue_from.get("validation")
        unsettled = bool(continue_from.get("weights_unsettled", False))
        prod = _copy_prod(stt.get("prod"))
        elapsed0 = float(stt.get("elapsed", 0.0))
        n_done = int(stt.get("sweep", 0))
        timing = dict(continue_from.get("timing", {}))
        start_info = dict(continue_from.get("start_info") or {})
    for k_ in ("setup", "compile", "warmup", "production"):
        timing.setdefault(k_, 0.0)
    n_b = int(np.ceil(M / batch_size))
    P = int(np.ceil(M / n_b))
    if lvl >= 1:
        _note(f"[simulated tempering] driver revision {DRIVER_REVISION}, {M} chains on {K} "
              f"levels, local kernel {kind} (per-chain leapfrog count), slice moves "
              f"{slices_on}, {n_b} batch(es) of {P}; phase {phase}")

    cnt = {"sweeps": 0}
    stopped = False
    overrun = 0.0
    first_sweep = [True]

    def clock():
        return elapsed0 + (time.time() - call_start)

    def out_of_time():
        nonlocal overrun
        if stop_after_sweeps is not None and cnt["sweeps"] >= int(stop_after_sweeps):
            return True
        if time_budget is not None:
            el = time.time() - call_start
            if el > float(time_budget):
                overrun = el - float(time_budget)
                return True
        return False

    def new_acc():
        return {"occ": np.zeros(K), "occ_measured_sweeps": 0,
                "up_sum": np.zeros(K - 1), "up_sq": np.zeros(K - 1), "up_n": np.zeros(K - 1),
                "down_sum": np.zeros(K - 1), "down_sq": np.zeros(K - 1),
                "down_n": np.zeros(K - 1), "arrive_bottom": 0, "arrive_top": 0,
                "mem_sum": np.zeros((G, 2, n_s)), "mem_sq": np.zeros((G, 2, n_s)),
                "mem_n": np.zeros((G, 2)), "c_sum": np.zeros(K), "c_n": 0,
                "seconds": 0.0, "c_start": c.copy(),
                "trace": {"c": [], "level": [], "seconds": [], "acceptance": [],
                          "n_leapfrog": [], "level_p": []}}

    def new_prod():
        return {"last_regen": np.full(M, -1), "armed": np.zeros(M, bool),
                "toured": np.zeros(M, bool), "top_visits": np.zeros(M, dtype=int),
                "cycles": [], "tours": [], "round_trips": 0, "n": 0,
                "rec": {k_: [] for k_ in _REC_KEYS}}

    def sa_gain(stage2):
        sa = warm["sa"]
        t = sa["t"]
        g1 = float(gain) * M / K * (1.0 + t / (K / M)) ** -0.6
        if not stage2:
            return g1
        if sa["t_s"] is None:
            sa["t_s"], sa["g_s"] = t, g1
        return 1.0 / (1.0 / sa["g_s"] + (t - sa["t_s"]))

    def sa_update(stage2):
        ok = np.isfinite(V)
        if not ok.any():
            return
        lg = np.where(betas[None, :] > 0, betas[None, :] * V[ok, None], 0.0) - c[None, :]
        lg = lg - lg.max(axis=1, keepdims=True)
        p = np.exp(lg)
        p /= p.sum(axis=1, keepdims=True)
        c[:] = c + sa_gain(stage2) * K * (p.mean(axis=0) - 1.0 / K)
        c[:] = c - c[0]
        warm["sa"]["t"] += 1

    def run_sweep(adapt_stage):
        """One sweep. ``adapt_stage``: None (frozen weights) or the
        adaptation stage (False: first stage, True: last)."""
        nonlocal key, TH
        if first_sweep[0]:
            timing["setup"] += time.time() - call_start
            first_sweep[0] = False
        t0 = time.time()
        lev0 = lev.copy()
        dir0 = dirn.copy()
        regen = (lev0 == 0) & (dir0 == -1)
        key, k_loc = jax.random.split(key)
        # 1. refresh at the reference
        z = np.flatnonzero(lev0 == 0)
        if z.size:
            dr = jnp.asarray(np.asarray(target["sample_reference"](rng, z.size)), dtype=dtype)
            TH = TH.at[jnp.asarray(z)].set(dr)
            Vz, Sz = observe_all(dr)
            V[z], S[z] = Vz, Sz
        # 2. independence proposals at the marked hot levels
        indep_p = np.full(M, np.nan)
        ii = np.flatnonzero((lev0 > 0) & indep_l[lev0])
        if ii.size:
            prop = jnp.asarray(np.asarray(target["sample_reference"](rng, ii.size)), dtype=dtype)
            Vp, Sp = observe_all(prop)
            with np.errstate(invalid="ignore"):
                logr = betas[lev0[ii]] * (Vp - V[ii])
            logr = np.where(np.isnan(logr), -np.inf, logr)
            indep_p[ii] = np.exp(np.minimum(0.0, logr))
            take = np.log(rng.uniform(size=ii.size)) < logr
            if take.any():
                a_ = ii[take]
                TH = TH.at[jnp.asarray(a_)].set(prop[jnp.asarray(np.flatnonzero(take))])
                V[a_], S[a_] = Vp[take], Sp[take]
        # 3. local moves, a leapfrog count per chain (its own jitter)
        acc = np.full(M, np.nan)
        nl = np.zeros(M, dtype=np.int32)
        dv = np.zeros(M, dtype=bool)
        u = rng.uniform(size=M)
        with np.errstate(invalid="ignore"):
            Lc = np.round(L_base[lev0] * (1.0 + jitter * (2.0 * u - 1.0)))
        Lc = np.where(lev0 > 0, np.clip(np.nan_to_num(Lc, nan=1.0), 1, max_L), 0).astype(np.int32)
        act = np.flatnonzero(lev0 > 0)
        order = act[np.argsort(lev0[act], kind="stable")]
        grp, comp = [], 0.0
        for i in range(0, len(order), P):
            idx = order[i:i + P]
            pidx = np.concatenate([idx, np.full(P - len(idx), idx[-1])])
            lv = jnp.asarray(lev0[pidx])
            k_loc, kg = jax.random.split(k_loc)
            shape = ("st", kind, "shared" if band_P is not None else 0, P, k_rank)
            if lvl >= 1 and shape not in seen_shapes:
                _note(f"[simulated tempering] compiling the local move ({kind}, per-chain "
                      f"leapfrog), batch {P} (once per shape; can take a few minutes)")
            tg = time.time()
            args = (jax.random.split(kg, P), TH[jnp.asarray(pidx)], eps_d[lv], b_d[lv],
                    jnp.asarray(Lc[pidx], dtype=jnp.int32), sig_d[lv], U_d[lv], s_d[lv])
            extra = (band_P, band_d[lv]) if band_P is not None else ()
            try:
                res = local_fn(*args, *extra)
            except Exception as err:
                if "RESOURCE_EXHAUSTED" not in str(err):
                    raise
                raise MemoryError(
                    f"simulated tempering: out of GPU memory in a batch of {P} chains; pass a "
                    f"smaller batch_size (e.g. {max(1, P // 2)}). The result or checkpoint "
                    "this call continued from is unchanged; rerun from it.") from err
            k = len(idx)
            a_, n_, d_ = np.asarray(res[1], float), np.asarray(res[2]), np.asarray(res[3])
            TH = TH.at[jnp.asarray(idx)].set(res[0][:k])
            V[idx] = np.asarray(res[5][:k], dtype=np.float64)
            S[idx] = np.asarray(res[6][:k], dtype=np.float64)
            acc[idx], nl[idx], dv[idx] = a_[:k], n_[:k], d_[:k]
            dt = time.time() - tg
            compiled = shape not in seen_shapes
            seen_shapes.add(shape)
            if compiled:
                timing["compile"] += dt
                comp += dt
            grp.append((int(P), int(k), int(n_.max()), float(dt), bool(compiled)))
        V[:] = np.where(np.isfinite(V), V, -np.inf)
        # 4. weight adaptation (warmup only)
        if adapt_stage is not None and weight_method == "sa":
            sa_update(bool(adapt_stage))
        # 5. lifted level move
        prop_l = lev0 + dir0
        valid = (prop_l >= 0) & (prop_l < K)
        pc = np.clip(prop_l, 0, K - 1)
        with np.errstate(invalid="ignore"):
            logr = (betas[pc] - betas[lev0]) * V - (c[pc] - c[lev0])
        logr = np.where(valid & ~np.isnan(logr), logr, -np.inf)
        p_lev = np.exp(np.minimum(0.0, logr))
        move = np.log(rng.uniform(size=M)) < logr
        lev[:] = np.where(move, pc, lev0)
        dirn[:] = np.where(move, dir0, -dir0)
        cnt["sweeps"] += 1
        return {"lev0": lev0, "dir0": dir0, "valid": valid, "p_lev": p_lev, "move": move,
                "regen": regen, "acceptance": acc, "n_leapfrog": nl, "divergent": dv,
                "independence_p": indep_p, "groups": grp, "seconds": time.time() - t0,
                "compile_seconds": comp}

    def accumulate(a, out, polyak):
        """Phase accumulators at the end of a sweep (levels after the move)."""
        np.add.at(a["occ"], lev, 1)
        a["occ_measured_sweeps"] += 1
        up = out["valid"] & (out["dir0"] == 1)
        dn = out["valid"] & (out["dir0"] == -1)
        e_up, e_dn = out["lev0"][up], out["lev0"][dn] - 1
        p = out["p_lev"]
        np.add.at(a["up_sum"], e_up, p[up])
        np.add.at(a["up_sq"], e_up, p[up] ** 2)
        np.add.at(a["up_n"], e_up, 1)
        np.add.at(a["down_sum"], e_dn, p[dn])
        np.add.at(a["down_sq"], e_dn, p[dn] ** 2)
        np.add.at(a["down_n"], e_dn, 1)
        a["arrive_bottom"] += int(np.sum(out["move"] & (lev == 0)))
        a["arrive_top"] += int(np.sum(out["move"] & (lev == K - 1)))
        for origin in (0, 1):
            m = np.flatnonzero(last_end == origin)
            if m.size:
                g = grp_of_level[lev[m]]
                o = np.full(m.size, origin)
                np.add.at(a["mem_sum"], (g, o), S[m])
                np.add.at(a["mem_sq"], (g, o), S[m] ** 2)
                np.add.at(a["mem_n"], (g, o), 1)
        if polyak:
            a["c_sum"] += c
            a["c_n"] += 1
        tr = a["trace"]
        tr["c"].append(c.astype(np.float32))
        tr["level"].append(lev.astype(np.int16))
        tr["seconds"].append(out["seconds"])
        tr["acceptance"].append(out["acceptance"].astype(np.float32))
        tr["n_leapfrog"].append(out["n_leapfrog"])
        tr["level_p"].append(out["p_lev"].astype(np.float32))
        a["seconds"] += out["seconds"]

    def update_last_end():
        last_end[lev == 0] = 0
        last_end[lev == K - 1] = 1

    def finish_phase(ph, a):
        nonlocal validation, unsettled
        info = {"kind": ph["kind"], "n_sweeps": int(ph["n"]), "stage2": ph.get("stage2"),
                "extension": bool(ph.get("extension", False)), "seconds": a["seconds"],
                "trace": {k_: np.asarray(v) for k_, v in a["trace"].items()}}
        info.update(_directional(a, K))
        info.update(_memory(a, names))
        tot = max(a["occ"].sum(), 1.0)
        info["occupancy"] = a["occ"] / tot
        occ_g = np.array([a["occ"][grp_of_level == g].sum() / tot for g in range(G)])
        exp_g = np.array([np.mean(grp_of_level == g) for g in range(G)])
        info["occupancy_groups"] = occ_g / exp_g
        info["occupancy_uneven"] = bool(np.any((occ_g / exp_g < occ_lo) | (occ_g / exp_g > occ_hi)))
        info["memory_flag"] = bool(np.nanmax(np.abs(info["memory"]), initial=0.0)
                                   > float(memory_threshold))
        nxt = warm["plan"][warm["pos"] + 1] if warm["pos"] + 1 < len(warm["plan"]) else None
        if ph["kind"] == "adapt":
            info["c_start"] = a["c_start"]
            prev_adapt = next((r for r in reversed(rounds) if r["kind"] == "adapt"), None)
            ref_c = prev_adapt["c_end"] if prev_adapt is not None else a["c_start"]
            if weight_method == "sa":
                info["gain"] = sa_gain(bool(ph.get("stage2")))
                if a["c_n"]:
                    info["c_polyak"] = a["c_sum"] / a["c_n"]
                if nxt is None or nxt["kind"] == "validate":
                    if a["c_n"]:
                        c[:] = info["c_polyak"] - info["c_polyak"][0]
            else:
                c_new, n_lev, ess_lev = _bar_weights(betas, _level_samples(pt_V, warm["bar"], K), c)
                c[:] = c_new
                info["c_bar"], info["bar_samples"], info["bar_ess"] = c_new.copy(), n_lev, ess_lev
            info["c_end"] = c.copy()
            dc = c - ref_c
            info["delta_c_max"] = float(np.max(np.abs(dc)))
            info["delta_c_rms"] = float(np.sqrt(np.mean(dc ** 2)))
            if nxt is None or nxt["kind"] == "validate":
                info["frozen"] = True
            if lvl >= 1:
                print(f"[simulated tempering] weight round ("
                      + (f"BAR from {int(info['bar_samples'].min())} - "
                         f"{int(np.median(info['bar_samples']))} draws per level (min - median), "
                         f"effective {info['bar_ess'].min():.0f} - {np.median(info['bar_ess']):.0f}"
                         if weight_method == "bar" else
                         ('occupancy SA, last stage' if ph.get('stage2') else 'occupancy SA, first stage'))
                      + (", extension" if info["extension"] else "")
                      + f"): {ph['n']} sweeps in {a['seconds'] / 60:.1f} min; weights moved "
                      f"max {info['delta_c_max']:.2f} / rms {info['delta_c_rms']:.2f} nat; "
                      f"measured occupancy per group {np.round(info['occupancy_groups'], 2).tolist()}"
                      + ("; weights frozen" if info.get("frozen") else ""))
        else:
            reasons = []
            tested = info["edge_tested"]
            info["tested_fraction"] = float(tested.mean())
            info["ends_reached"] = (a["arrive_bottom"] > 0, a["arrive_top"] > 0)
            if tested.mean() < float(min_tested_fraction):
                reasons.append(f"only {int(tested.sum())} of {len(tested)} edges attempted in both "
                               f"directions (< {float(min_tested_fraction):g})")
            lo_, se = info["log_occupancy_implied"], info["log_occupancy_se"]
            bad = (lo_ - 2 * se > np.log(occ_hi)) | (lo_ + 2 * se < np.log(occ_lo))
            if bad.any():
                reasons.append(f"occupancy implied by directional acceptance outside "
                               f"[{occ_lo:g}, {occ_hi:g}] x uniform at {int(bad.sum())} levels "
                               f"(range {np.exp(lo_.min()):.2f} - {np.exp(lo_.max()):.2f})")
            info["passed"] = not reasons
            info["reasons"] = reasons
            validation = info
            adapted = [p_ for p_ in warm["plan"][:warm["pos"]] if p_["kind"] == "adapt"]
            if not reasons:
                unsettled = False
            elif adapted and warm["extensions"] < int(max_extensions):
                # (weights given without adaptation rounds stay as given)
                last_n = adapted[-1]["n"]
                warm["plan"][warm["pos"] + 1:warm["pos"] + 1] = [
                    {"kind": "adapt", "n": 2 * int(last_n), "stage2": True, "extension": True},
                    {"kind": "validate", "n": int(ph["n"])}]
                warm["extensions"] += 1
            else:
                unsettled = True
            if lvl >= 1:
                print(f"[simulated tempering] validation ({ph['n']} sweeps, frozen weights): "
                      + ("passed" if not reasons else "FAILED: " + "; ".join(reasons))
                      + f"; implied occupancy {np.exp(lo_.min()):.2f} - {np.exp(lo_.max()):.2f} "
                      f"x uniform over {int(tested.sum())}/{len(tested)} tested edges; ends reached "
                      f"{'reference ' if info['ends_reached'][0] else ''}"
                      f"{'beta=1' if info['ends_reached'][1] else ''}"
                      f"{'' if any(info['ends_reached']) else 'neither'}; measured per group "
                      f"{np.round(info['occupancy_groups'], 2).tolist()}"
                      + (f"; origin memory up to {np.nanmax(np.abs(info['memory'])):.2f} sd"
                         if np.isfinite(info["memory"]).any() else "")
                      + ("; extending the last weight round" if reasons and not unsettled
                         else ""))
        rounds.append(info)

    def make_result():
        out = {"kind": "nrst", "betas": betas.copy(), "c": c.copy(), "n_chains": M,
               "n_levels": K, "band_betas": band_betas, "step_size": eps_l,
               "T_hmc": T_l, "band_of_level": band_l, "independence": indep_l,
               "metric": {"sig": sig_l, "U": U_l, "s": s_l},
               "sd_ref": np.asarray(src["sd_ref"], dtype=float), "ndim": ndim,
               "pt_V": pt_V.astype(np.float32),
               "settings": {**cfg, "batch_size": batch_size, "weight_rounds": list(weight_rounds),
                            "weight_method": weight_method,
                            "min_tested_fraction": float(min_tested_fraction),
                            "validate_sweeps": int(validate_sweeps), "gain": float(gain),
                            "occupancy_groups": G, "occupancy_range": [occ_lo, occ_hi],
                            "max_extensions": int(max_extensions),
                            "memory_threshold": float(memory_threshold),
                            "keep_every": int(keep_every), "keep_ladder_every": keep_ladder_every,
                            "trace_every": int(trace_every), "min_tours": int(min_tours),
                            "driver_revision": DRIVER_REVISION},
               "rounds": rounds, "validation": validation, "weights_unsettled": unsettled,
               "timing": dict(timing), "summary_names": list(names), "start_info": start_info}
        reasons = []
        if unsettled:
            reasons.append("weights_unsettled: validation failed after the extensions")
        elif validation is None:
            reasons.append("weights not validated")
        if len(start_info.get("edges", {}).get("over_threshold", [])):
            reasons.append("edges over the rejection threshold at conversion")
        if prod is not None:
            rec = prod["rec"]
            for k_, v in rec.items():
                if k_ in ("samples", "ladder_samples"):
                    out[k_] = (np.stack(v) if v else np.zeros(
                        (0,) + ((ndim,) if k_ == "samples" else (M, ndim)), np.float32))
                elif k_ == "groups":
                    out[k_] = list(v)
                else:
                    out[k_] = np.asarray(v)
            out["tours"] = len(prod["tours"])
            out["round_trips"] = int(prod["round_trips"])
            out["cycles"] = np.asarray(prod["cycles"], dtype=int).reshape(-1, 4)
            out["tour_records"] = np.asarray(prod["tours"], dtype=int).reshape(-1, 3)
            out["open_cycles"] = int(np.sum(prod["last_regen"] >= 0))
            if out["tours"] < int(min_tours):
                reasons.append(f"{out['tours']} tours < {int(min_tours)}")
        out["exploration_unresolved"] = bool(reasons)
        out["unresolved_reasons"] = reasons
        out["state"] = {"phase": phase, "theta": np.asarray(TH), "V": V.copy(), "S": S.copy(),
                        "level": lev.copy(), "direction": dirn.copy(), "c": c.copy(),
                        "last_end": last_end.copy(), "warm": warm, "prod": prod,
                        "key": np.asarray(key), "rng_state": rng.bit_generator.state,
                        "sweep": n_done, "elapsed": clock()}
        out["stopped_early"] = stopped
        out["budget_overrun"] = float(overrun)
        out.update(extras)
        return out

    def save():
        if checkpoint_path:
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(make_result(), f)
            os.replace(tmp, checkpoint_path)

    def stop_message(where):
        if lvl >= 1:
            print(f"[simulated tempering] stopped in {where} after {cnt['sweeps']} sweeps in this "
                  f"call ({(time.time() - call_start) / 60:.1f} min"
                  + (f"; budget overrun {overrun:.0f} s by the last operation" if overrun > 0
                     else "")
                  + "); continue with continue_from=<this result or the checkpoint>")

    def bar_for(total, initial, desc):
        if lvl < 1:
            return None
        try:
            from tqdm.auto import tqdm
            return tqdm(total=total, initial=initial, desc=desc)
        except ImportError:                              # pragma: no cover
            return None

    # ---- warmup: weight rounds and validation ----------------------------------
    while phase == "warmup" and warm["pos"] < len(warm["plan"]):
        ph = warm["plan"][warm["pos"]]
        if warm["acc"] is None:
            warm["acc"] = new_acc()
        a = warm["acc"]
        adapting = ph["kind"] == "adapt"
        n_ph = int(ph["n"])
        end = n_ph
        if stop_after_sweeps is not None:
            end = min(n_ph, warm["sweep"] + max(int(stop_after_sweeps) - cnt["sweeps"], 0))
        bar = bar_for(end, warm["sweep"], f"NRST {'weights' if adapting else 'validation'} "
                                          f"({M} chains, {K} levels)")
        for s in range(warm["sweep"], n_ph):
            if out_of_time():
                stopped = True
                if bar is not None:
                    bar.close()
                warm["sweep"] = s
                save()
                stop_message("warmup")
                return make_result()
            out = run_sweep(bool(ph.get("stage2")) if adapting else None)
            n_done += 1
            if adapting:
                warm["bar"]["lev"].append(out["lev0"].astype(np.int16))
                warm["bar"]["V"].append(V.astype(np.float32))
            timing["warmup"] += out["seconds"] - out["compile_seconds"]
            accumulate(a, out, polyak=adapting and s >= n_ph // 2)
            update_last_end()
            warm["sweep"] = s + 1
            if bar is not None:
                bar.update(1)
                bar.set_postfix(refresh=False, s_per_sweep=f"{out['seconds']:.1f}",
                                leapfrog=f"{np.max(out['n_leapfrog'])}",
                                occupied=f"{len(np.unique(lev))}/{K}")
            if checkpoint_path and (s + 1) % int(checkpoint_every) == 0 and s + 1 < n_ph:
                save()
        if bar is not None:
            bar.close()
        finish_phase(ph, a)
        warm["pos"] += 1
        warm["sweep"] = 0
        warm["acc"] = None
        save()
    if phase == "warmup":
        phase = "production"
        prod = new_prod()           # arrivals and cycles count from production on

    # ---- production -----------------------------------------------------------
    if prod is None:
        prod = new_prod()
    rec = prod["rec"]
    bar = bar_for(int(num_sweeps) if stop_after_sweeps is None
                  else min(int(num_sweeps), max(int(stop_after_sweeps) - cnt["sweeps"], 0)), 0,
                  f"NRST production ({M} chains, {K} levels)")
    for s in range(int(num_sweeps)):
        if out_of_time():
            stopped = True
            break
        j = prod["n"]
        out = run_sweep(None)
        n_done += 1
        timing["production"] += out["seconds"] - out["compile_seconds"]
        # regenerations (at the lifted atom, at the start of this sweep)
        for ch in np.flatnonzero(out["regen"]):
            if prod["last_regen"][ch] >= 0:
                prod["cycles"].append((int(ch), int(prod["last_regen"][ch]), j,
                                       int(prod["toured"][ch])))
                if prod["toured"][ch]:
                    prod["round_trips"] += 1
            prod["last_regen"][ch] = j
            prod["armed"][ch] = True
            prod["toured"][ch] = False
        # first beta = 1 arrival since the chain's last regeneration
        arrived = np.flatnonzero((lev == K - 1) & (out["lev0"] != K - 1) & prod["armed"])
        for ch in arrived:
            prod["tours"].append((int(ch), j, int(prod["last_regen"][ch])))
            prod["armed"][ch] = False
            prod["toured"][ch] = True
        update_last_end()
        top = np.flatnonzero(lev == K - 1)
        rec["level"].append(lev.astype(np.int16))
        rec["direction"].append(dirn.astype(np.int8))
        rec["V"].append(V.astype(np.float32))
        rec["level_p"].append(out["p_lev"].astype(np.float32))
        rec["proposed"].append(out["dir0"].astype(np.int8))
        rec["acceptance"].append(out["acceptance"].astype(np.float32))
        rec["n_leapfrog"].append(out["n_leapfrog"])
        rec["divergent"].append(out["divergent"])
        rec["independence_p"].append(out["independence_p"].astype(np.float32))
        rec["seconds"].append(out["seconds"])
        rec["clock"].append(clock())
        rec["groups"].append(out["groups"])
        rec["top_count"].append(len(top))
        rec["top_sum"].append(S[top].sum(axis=0))
        rec["top_sumsq"].append((S[top] ** 2).sum(axis=0))
        if j % int(trace_every) == 0:
            rec["summaries"].append(S.astype(np.float32))
            rec["summary_sweeps"].append(j)
            rec["summary_levels"].append(lev.astype(np.int16))
        if top.size:
            prod["top_visits"][top] += 1
            keep = top[(prod["top_visits"][top] - 1) % int(keep_every) == 0]
            if keep.size:
                th_np = np.asarray(TH[jnp.asarray(keep)], dtype=np.float32)
                for r_, ch in enumerate(keep):
                    rec["samples"].append(th_np[r_])
                    rec["sample_sweeps"].append(j)
                    rec["sample_chains"].append(int(ch))
        if keep_ladder_every and j % int(keep_ladder_every) == 0:
            rec["ladder_samples"].append(np.asarray(TH, dtype=np.float32))
            rec["ladder_levels"].append(lev.astype(np.int16))
            rec["ladder_sweeps"].append(j)
        prod["n"] += 1
        if bar is not None:
            bar.update(1)
            bar.set_postfix(refresh=False, tours=len(prod["tours"]),
                            trips=prod["round_trips"], top=len(top),
                            s_per_sweep=f"{out['seconds']:.1f}")
        if checkpoint_path and (s + 1) % int(checkpoint_every) == 0:
            save()
    if bar is not None:
        bar.close()
    result = make_result()
    save()
    if stopped:
        stop_message("production")
    if lvl >= 1 and prod["n"] > 0:
        st_report(result)
    return result


# ---------------------------------------------------------------------------
# scene model
# ---------------------------------------------------------------------------

def run_simulated_tempering(observations, model, sps, spatial_priors=None, start=None,
                            continue_from=None, reference="auto", slice_moves="auto",
                            slice_patterns_per_sweep=5, slice_width=0.1, slice_max_steps=8,
                            regions=None, reuse_kernels=True, verbose=None, **kwargs):
    """Simulated tempering for a scene model, converted from a replica-exchange run.

    ``start`` from :func:`st_start_from_pt` (or ``continue_from`` a previous
    result). The target is built as in :func:`.jax_pt.run_replica_exchange`
    with the replica-exchange run's preconditioners (stored in the start);
    pass the scene settings (``reference``, ``slice_moves``, ``regions``,
    ...) that run used. ``model.theta`` must be that run's reference
    (``model.set_parameters(start["theta_ref"])``) and ``model.emulator`` set
    as there. ``**kwargs`` go to :func:`simulated_tempering`
    (``num_sweeps``, ``time_budget``, ``checkpoint_path``, ...).
    """
    from ..fitting.prior_draws import _as_prior_set
    from ..fitting.jax_pt import _cached_scene_target
    call_start = time.time()
    lvl = verbosity(verbose, model)
    src = start if continue_from is None else continue_from
    if src is None:
        raise ValueError("run_simulated_tempering: pass start (st_start_from_pt) or continue_from")
    if "theta_ref" not in src or "preconditioners" not in src:
        raise ValueError("run_simulated_tempering: the start comes from a run without "
                         "theta_ref / preconditioners (convert a run_replica_exchange result)")
    theta_ref = np.asarray(model.theta, dtype=float)
    if not np.allclose(np.asarray(src["theta_ref"]), theta_ref, rtol=0, atol=1e-6):
        raise ValueError("run_simulated_tempering: model.theta is not the reference the "
                         "replica-exchange run was centred on "
                         "(model.set_parameters(start['theta_ref']))")
    priors_arg = spatial_priors
    spatial_priors = _as_prior_set(spatial_priors)
    target, extras = _cached_scene_target(
        observations, model, sps, priors_arg, spatial_priors, src["preconditioners"],
        tuple(float(b) for b in src["band_betas"]), reference, slice_moves,
        slice_patterns_per_sweep, slice_width, slice_max_steps, regions, None,
        reuse_kernels, lvl)
    kwargs.setdefault("call_start", call_start)
    return simulated_tempering(target, start=start, continue_from=continue_from,
                               result_extras=extras, verbose=lvl, **kwargs)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def ratio_ess(t_end, counts, sums, sumsqs, n_blocks, total_time=None):
    """``beta = 1`` posterior means and ESS by the ratio estimator over
    wall-time blocks (the same for replica exchange and simulated tempering).

    Per sweep: its end time ``t_end`` (seconds from the start of the
    compared stretch), the number of ``beta = 1`` states ``counts`` and their
    summaries' sum and sum of squares. With ``B`` equal wall-time blocks,
    ``S_b`` / ``N_b`` the summed summaries / counts in block ``b``:
    ``mu = sum S_b / sum N_b``, ``R_b = S_b - mu N_b``, ``Var(mu) = B
    s_R^2 / (sum N_b)^2``, ``ESS = Var_pi(h) / Var(mu)``. Empty blocks stay
    in. Returns a dict with ``mu``, ``var_pi``, ``var_mu``, ``ess`` (per
    summary), ``n`` (total count) and ``empty_blocks``."""
    t_end = np.asarray(t_end, dtype=float)
    counts = np.asarray(counts, dtype=float)
    sums = np.asarray(sums, dtype=float)
    sumsqs = np.asarray(sumsqs, dtype=float)
    B = int(n_blocks)
    T = float(total_time if total_time is not None else t_end.max())
    b = np.clip(np.floor(t_end / T * B).astype(int), 0, B - 1)
    Nb = np.bincount(b, weights=counts, minlength=B)
    Sb = np.zeros((B, sums.shape[1]))
    np.add.at(Sb, b, sums)
    n = Nb.sum()
    if n == 0:
        nan = np.full(sums.shape[1], np.nan)
        return {"mu": nan, "var_pi": nan, "var_mu": nan, "ess": np.zeros(sums.shape[1]),
                "n": 0.0, "empty_blocks": B}
    mu = Sb.sum(0) / n
    R = Sb - mu * Nb[:, None]
    var_mu = B * R.var(axis=0, ddof=1) / n ** 2
    var_pi = np.maximum(sumsqs.sum(0) / n - mu ** 2, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        ess = np.where(var_mu > 0, var_pi / var_mu, np.nan)
    return {"mu": mu, "var_pi": var_pi, "var_mu": var_mu, "ess": ess, "n": float(n),
            "empty_blocks": int(np.sum(Nb == 0))}


def st_report(result, verbose=True):
    """Summary of a simulated-tempering result: levels, cost, tours, round
    trips, regeneration cycles, occupancy and level-move acceptance in
    production, the validation, and unresolved reasons."""
    K, M = int(result["n_levels"]), int(result["n_chains"])
    rep = {"n_levels": K, "n_chains": M}
    sec = np.asarray(result.get("seconds", []), dtype=float)
    lev = np.asarray(result.get("level", []))
    if len(sec):
        rep["s_per_sweep"] = float(np.median(sec))
        rep["hours"] = float(sec.sum() / 3600)
        rep["tours"] = int(result.get("tours", 0))
        rep["round_trips"] = int(result.get("round_trips", 0))
        cyc = np.asarray(result.get("cycles", np.zeros((0, 4))))
        rep["cycles"] = len(cyc)
        rep["cycles_reaching_top"] = int(cyc[:, 3].sum()) if len(cyc) else 0
        occ = np.bincount(lev.ravel().astype(int), minlength=K) / max(lev.size, 1)
        rep["occupancy_min_max"] = (float(occ.min() * K), float(occ.max() * K))
        rep["top_per_sweep"] = float(np.mean(np.asarray(result["top_count"], dtype=float)))
        tr = np.asarray(result.get("tour_records", np.zeros((0, 3))))
        rep["first_tour_hours"] = (float(np.asarray(result["clock"])[tr[0, 1]] / 3600)
                                   if len(tr) else None)
        rep["tours_per_hour"] = rep["tours"] / max(rep["hours"], 1e-9)
    val = result.get("validation")
    rep["validation"] = None if val is None else bool(val.get("passed"))
    rep["unresolved_reasons"] = list(result.get("unresolved_reasons", []))
    if verbose:
        print(f"[simulated tempering] {M} chains, {K} levels"
              + (f"; production {len(sec)} sweeps, {rep['hours']:.2f} h at "
                 f"{rep['s_per_sweep']:.2f} s/sweep; tours {rep['tours']} "
                 f"({rep['tours_per_hour']:.2f}/h, first after "
                 + (f"{rep['first_tour_hours']:.2f} h" if rep['first_tour_hours'] is not None
                    else "-")
                 + f"), round trips {rep['round_trips']}, regeneration cycles {rep['cycles']} "
                 f"({rep['cycles_reaching_top']} reaching beta = 1); occupancy x uniform "
                 f"{rep['occupancy_min_max'][0]:.2f} - {rep['occupancy_min_max'][1]:.2f}; "
                 f"{rep['top_per_sweep']:.2f} chains at beta = 1 per sweep" if len(sec) else "")
              + "; validation " + ("passed" if rep["validation"] else
                                   "not run" if rep["validation"] is None else "FAILED")
              + (("; unresolved: " + "; ".join(rep["unresolved_reasons"]))
                 if rep["unresolved_reasons"] else ""))
    return rep


def _rate_blocks(event_times, total, n_blocks):
    """Events per hour over ``total`` seconds with a block standard error."""
    B = int(n_blocks)
    ev = np.asarray(event_times, dtype=float)
    cnt = np.bincount(np.clip((ev / total * B).astype(int), 0, B - 1), minlength=B)
    h = total / 3600
    se = np.sqrt(B * cnt.var(ddof=1)) / h if B > 1 else np.nan
    return len(ev) / h, se


def compare_tempering(pt_result, st_result, hours=None, blocks=(10, 20, 40), timing_factor=1.0,
                      pt_from=None, verbose=True):
    """Replica exchange against simulated tempering at matched wall time.

    Clocks: replica exchange from its production sweep ``pt_from`` (default:
    the simulated-tempering start's ``pt_production_from``, so that both
    begin from the same states), production seconds divided by
    ``timing_factor`` (e.g. 1.13 for a run made before an execution
    speedup: a historical benchmark); simulated tempering from its start,
    compilation, weight adaptation and validation included. Both are cut at
    ``hours`` (default: the shorter run).

    Reported per driver: tours and the time to the first, tours per hour
    with a standard error (simulated tempering: regenerative, from the
    completed cycles of all chains; replica exchange: wall-time blocks),
    and ``beta = 1`` ESS per hour by :func:`ratio_ess` at every block count
    in ``blocks`` (minimum and median over the summaries, the slowest
    named). The ESS is ``resolved`` when its minimum varies by at most 2x
    across ``blocks`` and (simulated tempering) at least 5 regeneration
    cycles reached ``beta = 1``; the tour comparison is ``conclusive`` with
    at least 5 tours in all and finite errors. Mean agreement per summary
    (``|mu_ST - mu_PT| / sqrt(var_ST + var_PT)``, middle block count) is a
    diagnostic: agreement does not prove coverage, and disagreement can mean
    one driver found a region the other missed.
    """
    names = list(st_result.get("summary_names") or pt_result.get("summary_names") or [])
    M = int(st_result["n_chains"])
    if pt_from is None:
        pt_from = int((st_result.get("start_info") or {}).get("pt_production_from", 0))
    pt_sec = np.asarray(pt_result["seconds"], dtype=float)[pt_from:] / float(timing_factor)
    pt_clock = np.cumsum(pt_sec)
    st_clock = np.asarray(st_result["clock"], dtype=float)
    if not len(pt_clock) or not len(st_clock):
        raise ValueError("compare_tempering: both runs need production sweeps")
    H = float(hours) * 3600 if hours is not None else min(pt_clock[-1], st_clock[-1])
    n_pt = int(np.searchsorted(pt_clock, H, side="right"))
    n_st = int(np.searchsorted(st_clock, H, side="right"))
    st_prod0 = st_clock[0] - float(np.asarray(st_result["seconds"])[0])
    if n_st < 2 or n_pt < 2:
        raise ValueError(f"compare_tempering: fewer than 2 production sweeps of a driver within "
                         f"{H / 3600:.2f} h (simulated tempering spent {st_prod0 / 3600:.2f} h "
                         "before production)")
    if "top_summaries" not in pt_result:
        raise ValueError("compare_tempering: the replica-exchange result has no per-sweep "
                         "beta = 1 summaries (top_summaries)")

    out = {"hours": H / 3600, "pt_sweeps": n_pt, "st_sweeps": n_st, "timing_factor": timing_factor,
           "pt_from": pt_from, "st_overhead_hours": st_prod0 / 3600}
    # tours
    tsw = np.asarray(pt_result.get("tour_sweeps", []), dtype=int)
    tsw = tsw[(tsw >= pt_from) & (tsw < pt_from + n_pt)] - pt_from
    pt_tt = pt_clock[tsw] if len(tsw) else np.zeros(0)
    tr = np.asarray(st_result.get("tour_records", np.zeros((0, 3))), dtype=int).reshape(-1, 3)
    tr = tr[tr[:, 1] < n_st]
    st_tt = st_clock[tr[:, 1]] if len(tr) else np.zeros(0)
    pt_rate, pt_se = _rate_blocks(pt_tt, H, blocks[0])
    cyc = np.asarray(st_result.get("cycles", np.zeros((0, 4))), dtype=float).reshape(-1, 4)
    cyc = cyc[cyc[:, 2] < n_st]
    st_rate = len(st_tt) / (H / 3600)
    st_se = np.nan
    if len(cyc) >= 5:
        # tours per chain-sweep over i.i.d. regeneration cycles (ratio
        # estimator), scaled to the window's M x n_st chain-sweeps
        d, y = cyc[:, 2] - cyc[:, 1], cyc[:, 3]
        r = y.sum() / d.sum()
        se_r = np.sqrt(np.sum((y - r * d) ** 2)) / d.sum()
        st_se = se_r * M * n_st / (H / 3600)
    out["tours"] = {"pt": len(pt_tt), "st": len(st_tt),
                    "pt_first_hours": float(pt_tt[0] / 3600) if len(pt_tt) else None,
                    "st_first_hours": float(st_tt[0] / 3600) if len(st_tt) else None,
                    "pt_per_hour": pt_rate, "pt_se": pt_se, "st_per_hour": st_rate, "st_se": st_se,
                    "st_cycles": len(cyc), "st_cycles_reaching_top": int(cyc[:, 3].sum())}
    out["tours"]["conclusive"] = bool(len(pt_tt) + len(st_tt) >= 5 and np.isfinite(pt_se)
                                      and np.isfinite(st_se))
    # beta = 1 ESS
    top = np.asarray(pt_result["top_summaries"], dtype=float)[pt_from:pt_from + n_pt]
    pt_args = (pt_clock[:n_pt], np.ones(n_pt), top, top ** 2)
    st_args = (st_clock[:n_st] - st_prod0, np.asarray(st_result["top_count"], float)[:n_st],
               np.asarray(st_result["top_sum"], float)[:n_st],
               np.asarray(st_result["top_sumsq"], float)[:n_st])
    ess = {"pt": {}, "st": {}}
    for B in blocks:
        ess["pt"][B] = ratio_ess(*pt_args, B, total_time=H)
        ess["st"][B] = ratio_ess(*st_args, B, total_time=H - st_prod0)
    h = H / 3600
    for drv in ("pt", "st"):
        mins = [np.nanmin(ess[drv][B]["ess"]) for B in blocks]
        mid = ess[drv][blocks[len(blocks) // 2]]
        e = mid["ess"] / h
        order = np.argsort(np.nan_to_num(e, nan=np.inf))
        ok = np.all(np.isfinite(mins)) and max(mins) <= 2 * max(min(mins), 1e-12)
        if drv == "st":
            ok = ok and out["tours"]["st_cycles_reaching_top"] >= 5
        out[f"ess_{drv}"] = {"min_per_hour": float(np.nanmin(e)), "median_per_hour":
                             float(np.nanmedian(e)), "slowest": [names[i] if i < len(names)
                                                                 else str(i) for i in order[:3]],
                             "min_by_blocks": dict(zip(blocks, [float(m) / h for m in mins])),
                             "resolved": bool(ok), "per_hour": e}
    out["ess_ratio_min"] = out["ess_st"]["min_per_hour"] / max(out["ess_pt"]["min_per_hour"], 1e-12)
    mid_B = blocks[len(blocks) // 2]
    a, b = ess["st"][mid_B], ess["pt"][mid_B]
    with np.errstate(invalid="ignore", divide="ignore"):
        zmu = np.abs(a["mu"] - b["mu"]) / np.sqrt(a["var_mu"] + b["var_mu"])
    out["mean_agreement_z"] = zmu
    if verbose:
        t = out["tours"]
        print(f"[compare] matched {out['hours']:.2f} h: replica exchange {n_pt} sweeps "
              f"(from production sweep {pt_from}" + (f", times / {timing_factor:g}"
                                                     if timing_factor != 1 else "")
              + f"), simulated tempering {n_st} sweeps after {out['st_overhead_hours']:.2f} h "
              "of compilation, weight adaptation and validation")
        print(f"  tours: PT {t['pt']} ({t['pt_per_hour']:.2f} ± {t['pt_se']:.2f}/h, first "
              + (f"{t['pt_first_hours']:.2f} h" if t["pt_first_hours"] is not None else "-")
              + f"), ST {t['st']} ({t['st_per_hour']:.2f} ± {t['st_se']:.2f}/h, first "
              + (f"{t['st_first_hours']:.2f} h" if t["st_first_hours"] is not None else "-")
              + f"; {t['st_cycles']} cycles, {t['st_cycles_reaching_top']} reaching beta = 1)"
              + ("" if t["conclusive"] else "  [inconclusive]"))
        for drv, lab in (("pt", "PT"), ("st", "ST")):
            e = out[f"ess_{drv}"]
            print(f"  beta = 1 ESS/h {lab}: min {e['min_per_hour']:.1f} ({', '.join(e['slowest'])}), "
                  f"median {e['median_per_hour']:.1f}; min by blocks "
                  + ", ".join(f"{B}: {v:.1f}" for B, v in e["min_by_blocks"].items())
                  + ("" if e["resolved"] else "  [unresolved]"))
        print(f"  ESS ratio (slowest, ST / PT) {out['ess_ratio_min']:.2f}; mean agreement "
              f"max |z| {np.nanmax(zmu):.1f} ({names[int(np.nanargmax(zmu))] if len(names) else ''})")
    return out
