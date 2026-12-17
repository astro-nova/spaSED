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

Waste-free variant (Dau & Chopin 2022; design and review ``todo/waste_free_smc_design.md``, 2026-10-26):
:func:`smc_run_wastefree` (M multinomial seeds of N = M x P states every step, every chain state kept, a terminal
sampling phase at beta_end), :func:`multinomial_resample`, :func:`lane_chain_mutator` (the same lanes, returning every
sweep's state) and :func:`wastefree_terminal_samples`.
"""

import os
import pickle
import time

import numpy as np
from scipy.special import logsumexp

__all__ = ["SMCStop", "normalize_log_weights", "ess", "cess_fraction", "next_beta", "reweight",
           "systematic_resample", "multinomial_resample", "smc_run", "smc_run_wastefree",
           "wastefree_terminal_samples", "wastefree_stage_log", "wastefree_branch_path", "branch_wastefree",
           "lane_mutator", "lane_chain_mutator", "lane_evaluator", "exact_prior_init",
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


def systematic_resample(logW, rng, m=None):
    """Parent indices by systematic resampling of normalized log weights: ``m`` of them (default N, S1's form)."""
    W = np.exp(np.asarray(logW, float))
    N = len(W)
    m = N if m is None else int(m)
    c = np.cumsum(W)
    c[-1] = 1.0
    u = (rng.random() + np.arange(m)) / m
    return np.searchsorted(c, u, side="left").astype(int)


def multinomial_resample(logW, m, rng):
    """``m`` parent indices drawn independently, with replacement, from normalized log weights (multinomial: the
    waste-free seeds, Dau & Chopin 2022 Algorithm 2)."""
    W = np.exp(np.asarray(logW, float) - logsumexp(logW))
    return rng.choice(len(W), size=int(m), replace=True, p=W / W.sum()).astype(int)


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
            seed=0, checkpoint_path=None, time_budget=None, labeler=None, summary_scale=None, verbose=1,
            progress=True):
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
    progress : bool
        A tqdm bar over completed steps (the step count is not known in advance) with beta, ESS, families and the
        last step's time; per-step lines (``verbose``) are written above it.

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
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(initial=st["step"], unit="step", desc=f"SMC (N = {N}) to beta {settings['beta_end']:g}")
            bar.set_postfix_str(f"beta {st['beta']:.4g}")
        except ImportError:
            pass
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
            msg = (f"[smc] step {st['step']:4d}: beta {st['beta']:.6g} (CESS {rec['cess']:.2f}), ESS "
                   f"{rec['ess_before']:.0f}{' -> resampled' if rec['resampled'] else ''}, log Z {st['log_Z']:.3f}, "
                   f"families {rec['n_roots']} (largest {rec['largest_family']:.2f}), {sec:.1f} s")
            bar.write(msg) if bar is not None else print(msg, flush=True)
        if bar is not None:
            bar.update(1)
            bar.set_postfix_str(f"beta {st['beta']:.4g}, ESS {rec['ess_before']:.0f}, families {rec['n_roots']}, "
                                f"{sec:.0f} s/step")
    if bar is not None:
        bar.set_postfix_str(f"beta {st['beta']:.4g}, {st['status']}")
        bar.close()
    _save(checkpoint_path, st)
    return st


# ---------------------------------------------------------------------------
# waste-free SMC (Dau & Chopin 2022; design todo/waste_free_smc_design.md)
# ---------------------------------------------------------------------------

def _label_counts(labels):
    return None if labels is None else {int(l): int(n) for l, n in zip(*np.unique(labels, return_counts=True))}


def _chain_crossings(labels, M, P):
    """Label changes along the chains of a chain-major population: counts, and a mask of the states after their
    chain's first change (to follow whether crossings are selected as seeds next step)."""
    L = np.asarray(labels).reshape(M, P)
    changed = L[:, 1:] != L[:, :-1]
    after = np.concatenate([np.zeros((M, 1), bool), np.cumsum(changed, 1) > 0], 1).reshape(-1)
    pairs = {}
    for a, b in zip(L[:, :-1][changed], L[:, 1:][changed]):
        pairs[f"{int(a)}->{int(b)}"] = pairs.get(f"{int(a)}->{int(b)}", 0) + 1
    return {"chains": int(changed.any(1).sum()), "changes": int(changed.sum()), "pairs": pairs}, after


def _write_stage(path, k, st, logW, seeds, beta_new, terminal=False, p_next=-1):
    """``<checkpoint>.stage_<k>.npz``: the population a step selects from (S, V, roots, weights after reweighting)
    and its seeds; evaluation-only labelings can be applied afterwards. ``P_pop``: the chain length of that population
    (chain-major, ``len(V) / M``); ``P_next``: the chain length its seeds start (-1 for the terminal phase)."""
    S = np.zeros((len(st["V"]), 0), np.float32) if st["S"] is None else np.asarray(st["S"], np.float32)
    np.savez(f"{path}.stage_{k:04d}.npz", S=S, V=np.asarray(st["V"], float), roots=np.asarray(st["roots"]),
             logW=np.asarray(logW, float), seeds=np.asarray(seeds), beta=float(st["beta"]), beta_new=float(beta_new),
             terminal=bool(terminal), P_pop=int(len(st["V"]) // st["settings"]["n_seeds"]), P_next=int(p_next))


def _chain_schedule(chain_length):
    """``chain_length`` as ``[[beta_from, P], ...]``: an int is one entry from 0; otherwise pairs with ``beta_from``
    starting at 0 and increasing, ``P >= 1``. A step with new temperature ``beta_new`` uses the last entry with
    ``beta_from <= beta_new``."""
    if isinstance(chain_length, (int, np.integer)):
        out = [[0.0, int(chain_length)]]
    else:
        out = [[float(b), int(p)] for b, p in chain_length]
    if (not out or out[0][0] != 0.0 or any(p < 1 for _, p in out)
            or any(b2 <= b1 for (b1, _), (b2, _) in zip(out[:-1], out[1:]))):
        raise ValueError(f"chain_length {chain_length!r}: an int >= 1, or (beta_from, P) pairs from beta 0, "
                         "increasing, P >= 1")
    return out


def _chain_length_at(sched, beta):
    return int([p for b, p in sched if b <= beta][-1])


def wastefree_branch_path(checkpoint_path, beta):
    """The branch checkpoint :func:`smc_run_wastefree` writes for ``branch_at`` entry ``beta``."""
    return f"{checkpoint_path}.branch_{float(beta):g}.pkl"


def branch_wastefree(branch_path, checkpoint_path, chain_length=None, beta_end=None, reseed=None):
    """A new waste-free run continuing from a branch checkpoint (``branch_at`` of :func:`smc_run_wastefree`).

    The branch is the complete state before the selection of the first step with new temperature >= the branch beta
    (population, weights, log Z, roots, records, RNG state), so resuming it with :func:`smc_run_wastefree` (same
    ``init`` / ``move`` and the settings stored here) continues exactly. Allowed changes: ``chain_length`` (a schedule
    that gives every completed step the chain length it used, and the same initial P), ``beta_end`` (>= the branch's
    beta; adaptive schedules only) and ``reseed`` (a fresh RNG stream; without it branches share the stream, i.e. they
    are paired: same seeds at their first step when the weights agree, not independent repetitions). Stage logs of
    the branch go under ``checkpoint_path``; the shared history's stage logs stay under the base run's path.
    Writes ``checkpoint_path`` (refuses to overwrite) and returns the state.
    """
    st = load_smc_checkpoint(branch_path)
    if st.get("pending") is not None or st["phase"] != "tempering":
        raise SMCStop(f"{branch_path} is not a branch point (pending step or phase {st['phase']!r})")
    if os.path.exists(checkpoint_path):
        raise SMCStop(f"{checkpoint_path} exists: a branch never overwrites a run")
    s = dict(st["settings"])
    if chain_length is not None:
        old, new = _chain_schedule(s["chain_length"]), _chain_schedule(chain_length)
        if new[0][1] != old[0][1]:
            raise SMCStop(f"initial chain length {new[0][1]} differs from the run's {old[0][1]}")
        for r in st["records"]:
            used = r.get("chain_length", _chain_length_at(old, r["beta_new"]))
            if _chain_length_at(new, r["beta_new"]) != used:
                raise SMCStop(f"chain_length {chain_length!r} gives step {r['step']} (beta {r['beta_new']:.6g}) "
                              f"P = {_chain_length_at(new, r['beta_new'])}, it used {used}")
        s["chain_length"] = (int(chain_length) if isinstance(chain_length, (int, np.integer))
                             else [list(e) for e in new])
    if beta_end is not None:
        if s["betas"] is not None or float(beta_end) < st["beta"]:
            raise SMCStop(f"beta_end {beta_end} with a fixed schedule or below the branch's beta {st['beta']:.6g}")
        s["beta_end"] = float(beta_end)
    if reseed is not None:
        st["rng_state"] = np.random.default_rng(int(reseed)).bit_generator.state
    st["settings"] = s
    st["status"] = "running"
    st["branch"] = {"from": os.path.abspath(branch_path), "step": st["step"], "beta": st["beta"],
                    "reseed": None if reseed is None else int(reseed)}
    _save(checkpoint_path, st)
    return st


def wastefree_stage_log(checkpoint_path):
    """The per-step populations written by :func:`smc_run_wastefree` with ``log_stages=True``, in step order (the last
    entry is the terminal phase's selection when it started)."""
    import glob
    out = []
    for fn in sorted(glob.glob(f"{checkpoint_path}.stage_*.npz")):
        with np.load(fn) as z:
            out.append({k: z[k] for k in z.files})
    return out


def _chain_movement(S_chain):
    """Per summary, for chains ``(M, P, J)``: pooled within-chain sd / population sd, and the seed-to-last correlation
    across chains (diagnostics, not autocorrelation times)."""
    M, P, J = S_chain.shape
    pop = S_chain.reshape(-1, J).std(0, ddof=1)
    within = np.sqrt(((S_chain - S_chain.mean(1, keepdims=True)) ** 2).sum((0, 1)) / max(M * (P - 1), 1))
    first, last = S_chain[:, 0], S_chain[:, -1]
    corr = np.array([np.corrcoef(first[:, j], last[:, j])[0, 1] if first[:, j].std() > 0 and last[:, j].std() > 0
                     else np.nan for j in range(J)])
    return {"within_over_population_sd": within / np.where(pop > 0, pop, np.nan), "seed_last_corr": corr}


def smc_run_wastefree(init, move, n_seeds, chain_length, cess_target=0.8, beta_end=1.0, seed=0, betas=None,
                      terminal=None, terminal_chunk=10, checkpoint_path=None, time_budget=None, labeler=None,
                      verbose=1, progress=True, seed_scheme="multinomial", log_stages=False, branch_at=None,
                      stop_at_branch=False):
    """Waste-free tempered SMC with checkpoint / exact resume and a terminal sampling phase.

    Population: N = M x P states (M = ``n_seeds``, P = ``chain_length``), stored chain-major: state ``m * P + t`` is
    position ``t`` of chain ``m`` (``t = 0`` its seed), all with weight 1 / N after every move. Initialization: N
    independent draws of q (``init``), one root ID each. Per step:

    1. next temperature: CESS >= ``cess_target`` over all N states (:func:`next_beta`), or the next entry of a fixed
       schedule ``betas``;
    2. reweight all N states by exp(+delta V) (:func:`reweight`); log Z += log R; weighted label / family statistics
       are recorded here, before resampling;
    3. M seeds by resampling the N weighted states: multinomial (:func:`multinomial_resample`, the paper's form) or
       systematic M-of-N (:func:`systematic_resample` with ``m = M``; ``seed_scheme``). Both are unbiased (expected
       count M W_i), so log Z-hat and the weighting are unchanged; systematic seeds are not independent, so the
       between-chain conditional SE no longer has its multinomial reading;
    4. each seed starts a chain of P - 1 sweeps at the new temperature (``move``); the seed and its P - 1 post-sweep
       states (rejections repeat states) form the new population with equal weights. P = 1: resampling only.
    5. checkpoint; a step whose reweighting and seed selection are done but whose move is not is stored as pending and
       replayed with its stored seeds and move seed (never re-drawn).

    Terminal phase (``terminal = {"n_seeds": M_end, "n_sweeps": P_end, "burn": B_end}``), after beta_end: M_end seeds
    by multinomial resampling of the final population, P_end additional sweeps per chain at beta_end in chunks of
    ``terminal_chunk`` (chunk c's move seed derives from the phase seed and c; restarting lanes between chunks is exact),
    sweeps B_end + 1 .. P_end kept as the posterior sample, each with weight 1 / (M_end (P_end - B_end)). With a
    checkpoint the kept states go to ``<checkpoint>.terminal_<c>.npy`` files; read them with
    :func:`wastefree_terminal_samples`. No evidence increment in this phase.

    Parameters
    ----------
    init : callable ``(n, rng) -> dict(theta, V, S)``
        n independent exact draws of q with their V and summaries (S may be None).
    move : callable ``(theta, beta, k_sweeps, seed, deadline) -> dict(theta, V, S, diag) or None``
        k pi_beta-invariant sweeps from each row of ``theta``, returning every post-sweep state: ``theta``
        ``(n, k, ndim)``, ``V`` ``(n, k)``, ``S`` ``(n, k, J)`` or None (e.g. :func:`lane_chain_mutator`); ``None`` if
        stopped by the deadline.
    n_seeds, chain_length, cess_target, beta_end, betas, terminal, terminal_chunk, seed, seed_scheme : the frozen
        settings (``seed_scheme`` "multinomial" | "systematic", also for the terminal seeds; checkpoints written before
        the option existed are multinomial).
    checkpoint_path, time_budget, labeler, verbose, progress : as :func:`smc_run`. With a ``labeler`` each record also
        holds ``seed_labels`` (seed counts per label), ``seeds_post_crossing`` (seeds taken from chain states after a
        label change) and ``crossings`` (label changes along this step's chains).
    log_stages : bool
        Write each step's selection population to ``<checkpoint>.stage_<k>.npz`` (:func:`wastefree_stage_log`);
        needs ``checkpoint_path``. Diagnostics only.
    chain_length : int or sequence of (beta_from, P)
        P for every step, or a predetermined schedule: a step with new temperature beta_new uses the last P with
        beta_from <= beta_new (beta_from starts at 0, which also sets the initial N = M P). The population of a step is
        M x P_k states; each record holds its ``chain_length``. Not adaptive: the schedule is a frozen setting.
    branch_at : sequence of float, optional
        Before the selection of the first step with beta_new >= b, write the complete state to
        :func:`wastefree_branch_path` (once per b; needs ``checkpoint_path``); :func:`branch_wastefree` continues
        from it with a changed chain-length schedule. ``stop_at_branch``: stop after writing it (status
        "stopped: branch ..."); rerunning continues the base run.

    Returns
    -------
    dict: the state (``status`` "done" / "stopped" / "stopped: <reason>", ``phase`` "tempering" / "terminal" /
    "done"), with ``theta``, ``V``, ``S``, ``logW``, ``log_Z``, ``beta``, ``roots``, ``seeds`` (per step), ``records``
    and ``terminal`` (the terminal phase's chain states, traces and kept-state files).
    """
    M = int(n_seeds)
    if M < 1:
        raise ValueError("n_seeds must be >= 1")
    csched = _chain_schedule(chain_length)
    P = csched[0][1]
    N = M * P
    branch_at = [float(b) for b in (branch_at or ())]
    if branch_at and checkpoint_path is None:
        raise ValueError("branch_at needs checkpoint_path")
    sched = None if betas is None else [_f32(float(b)) for b in betas]      # the values the target receives
    if sched is not None and (not sched or sched[-1] != _f32(float(beta_end))
                              or any(b2 <= b1 for b1, b2 in zip([0.0] + sched[:-1], sched))):
        raise ValueError("betas must increase (float32-distinct) from above 0 and end at beta_end")
    term = None if terminal is None else {k: int(terminal[k]) for k in ("n_seeds", "n_sweeps", "burn")}
    if term is not None and not (term["n_seeds"] >= 1 and 0 <= term["burn"] < term["n_sweeps"]):
        raise ValueError("terminal needs n_seeds >= 1 and 0 <= burn < n_sweeps")
    if seed_scheme not in ("multinomial", "systematic"):
        raise ValueError(f"seed_scheme {seed_scheme!r}: 'multinomial' or 'systematic'")
    if log_stages and checkpoint_path is None:
        raise ValueError("log_stages needs checkpoint_path")
    settings = {"n_seeds": M,
                "chain_length": (int(chain_length) if isinstance(chain_length, (int, np.integer))
                                 else [list(e) for e in csched]), "cess_target": float(cess_target), "beta_end": float(beta_end),
                "seed": int(seed), "betas": sched, "terminal": term, "terminal_chunk": int(terminal_chunk),
                "seed_scheme": seed_scheme}
    deadline = None if time_budget is None else time.time() + float(time_budget)
    if checkpoint_path is not None and os.path.exists(checkpoint_path):
        st = load_smc_checkpoint(checkpoint_path)
        st["settings"].setdefault("seed_scheme", "multinomial")             # checkpoints from before the option
        if st["settings"] != settings:
            raise SMCStop(f"checkpoint settings {st['settings']} differ from {settings}")
        if st["status"] == "done":
            return st
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng_state"]
    else:
        rng = np.random.default_rng(int(seed))
        t0 = time.time()
        p0 = init(N, rng)
        st = {"settings": settings, "status": "running", "phase": "tempering", "step": 0, "beta": 0.0,
              "theta": np.asarray(p0["theta"], np.float32), "V": np.asarray(p0["V"], float),
              "S": None if p0.get("S") is None else np.asarray(p0["S"], float),
              "logW": np.full(N, -np.log(N)), "log_Z": 0.0, "roots": np.arange(N), "seeds": [], "records": [],
              "pending": None, "terminal": None, "seconds": time.time() - t0}
        if len(st["theta"]) != N or len(st["V"]) != N:
            raise SMCStop(f"init returned {len(st['theta'])} states for N = {N}")
        st["rng_state"] = rng.bit_generator.state
        _save(checkpoint_path, st)
    st["status"] = "running"
    labels_of = lambda S, V: None if labeler is None or S is None else np.asarray(labeler(S, V))
    pick = ((lambda lw, m: multinomial_resample(lw, m, rng)) if seed_scheme == "multinomial"
            else (lambda lw, m: systematic_resample(lw, rng, m)))
    bar = None
    if progress:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(initial=st["step"], unit="step", desc=f"waste-free SMC (M = {M}, P = {chain_length})")
        except ImportError:
            pass

    def say(msg):
        if verbose:
            bar.write(msg) if bar is not None else print(msg, flush=True)

    # ---- tempering --------------------------------------------------------
    while st["phase"] == "tempering":
        if st["pending"] is None:
            if (st["step"] >= len(sched)) if sched is not None else (st["beta"] >= settings["beta_end"]):
                st["phase"] = "terminal" if term is not None else "done"
                break
            if deadline is not None and time.time() > deadline:
                st["status"] = "stopped"
                break
            try:
                if sched is None:
                    b_new, cess = next_beta(st["logW"], st["V"], st["beta"], settings["cess_target"],
                                            settings["beta_end"])
                else:
                    b_new = sched[st["step"]]
                    cess = cess_fraction(st["logW"], st["V"], b_new - st["beta"])
                logW, logR = reweight(st["logW"], st["V"], b_new - st["beta"])
            except SMCStop as err:
                st["status"] = f"stopped: {err}"
                break
            new_branch = [b for b in branch_at if b_new >= b and b not in st.setdefault("branches", [])]
            if new_branch:                                   # the state before this step's selection, complete
                st["branches"].extend(new_branch)
                for b in new_branch:
                    _save(wastefree_branch_path(checkpoint_path, b), st)
                _save(checkpoint_path, st)
                say(f"[wf-smc] branch checkpoint(s) at beta {', '.join(f'{b:g}' for b in new_branch)} before step "
                    f"{st['step'] + 1} (beta_new {b_new:.6g})")
                if stop_at_branch:
                    st["status"] = f"stopped: branch at beta {new_branch[-1]:g}"
                    break
            Pk = _chain_length_at(csched, b_new)
            seeds = pick(logW, M)
            lab = labels_of(st["S"], st["V"])
            post = st.get("post_crossing")
            st["pending"] = {"beta_new": b_new, "delta": b_new - st["beta"], "cess": cess, "logR": logR,
                             "ess_before": ess(logW), "labels_weighted": _label_stats(logW, lab),
                             "seed_labels": None if lab is None else _label_counts(lab[seeds]),
                             "seeds_post_crossing": None if post is None else int(post[seeds].sum()),
                             "family_weighted": _family_stats(logW, st["roots"]), "seeds": seeds,
                             "n_distinct_seeds": int(len(np.unique(seeds))), "mut_seed": int(rng.integers(0, 2 ** 62)),
                             "chain_length": Pk}
            if log_stages:
                _write_stage(checkpoint_path, st["step"], st, logW, seeds, b_new, p_next=Pk)
            st["rng_state"] = rng.bit_generator.state
            _save(checkpoint_path, st)
        pend = st["pending"]
        seeds = pend["seeds"]
        Pk = int(pend.get("chain_length", P))                # checkpoints from before the schedule: fixed P
        Nk = M * Pk
        t0 = time.time()
        th0, V0 = st["theta"][seeds], st["V"][seeds]
        S0 = None if st["S"] is None else st["S"][seeds]
        diag = None
        if Pk > 1:
            out = move(th0, pend["beta_new"], Pk - 1, pend["mut_seed"], deadline)
            if out is None:
                st["status"] = "stopped"
                break
            th = np.concatenate([th0[:, None], np.asarray(out["theta"], np.float32)], 1)
            Vn = np.concatenate([V0[:, None], np.asarray(out["V"], float)], 1)
            Sn = (None if S0 is None or out.get("S") is None else
                  np.concatenate([S0[:, None], np.asarray(out["S"], float)], 1))
            diag = out.get("diag")
        else:
            th, Vn, Sn = th0[:, None], V0[:, None], None if S0 is None else S0[:, None]
        if th.shape[:2] != (M, Pk) or Vn.shape != (M, Pk):
            raise SMCStop(f"the move returned chains of shape {th.shape[:2]} / {Vn.shape}, expected ({M}, {Pk})")
        if not np.all(np.isfinite(Vn)):
            st["status"] = "stopped: non-finite V after the move"
            _save(checkpoint_path, st)
            break
        st["theta"] = th.reshape(Nk, th.shape[-1])
        st["V"] = Vn.reshape(Nk)
        st["S"] = None if Sn is None else Sn.reshape(Nk, Sn.shape[-1])
        st["roots"] = np.repeat(st["roots"][seeds], Pk)
        st["seeds"].append(seeds)
        st["logW"] = np.full(Nk, -np.log(Nk))
        st["log_Z"] += pend["logR"]
        st["beta"] = pend["beta_new"]
        st["step"] += 1
        sec = time.time() - t0
        st["seconds"] += sec
        lab_new = labels_of(st["S"], st["V"])
        cross = None
        if lab_new is not None and Pk > 1:
            cross, st["post_crossing"] = _chain_crossings(lab_new, M, Pk)
        else:
            st["post_crossing"] = None
        rec = {k: pend[k] for k in ("beta_new", "delta", "cess", "logR", "ess_before", "labels_weighted",
                                    "family_weighted", "n_distinct_seeds")}
        rec.update({k: pend.get(k) for k in ("seed_labels", "seeds_post_crossing")})
        rec.update(step=st["step"], log_Z=st["log_Z"], seconds=sec, diag=diag, crossings=cross, chain_length=Pk,
                   **_family_stats(st["logW"], st["roots"]),
                   labels=_label_stats(st["logW"], lab_new),
                   movement=None if Sn is None or Pk < 2 else _chain_movement(Sn),
                   V_quantiles=np.percentile(st["V"], [5, 50, 95]))
        st["records"].append(rec)
        st["pending"] = None
        _save(checkpoint_path, st)
        say(f"[wf-smc] step {st['step']:4d}: beta {st['beta']:.6g} (CESS {rec['cess']:.2f}, P {Pk}), ESS before "
            f"{rec['ess_before']:.0f}, {rec['n_distinct_seeds']} distinct seeds, log Z {st['log_Z']:.3f}, roots "
            f"{rec['n_roots']} (largest {rec['largest_family']:.2f}), {sec:.1f} s")
        if bar is not None:
            bar.update(1)
            bar.set_postfix_str(f"beta {st['beta']:.4g}, {sec:.0f} s/step")

    # ---- terminal phase at beta_end ----------------------------------------
    while st["phase"] == "terminal" and st["status"] == "running":
        T = st["terminal"]
        if T is None:
            seeds = pick(st["logW"], term["n_seeds"])
            if log_stages:
                _write_stage(checkpoint_path, st["step"], st, st["logW"], seeds, st["beta"], terminal=True)
            T = st["terminal"] = {"seeds": seeds, "roots": st["roots"][seeds], "theta": st["theta"][seeds].copy(),
                                  "done": 0, "chunk_seed": int(rng.integers(0, 2 ** 62)), "kept": [],
                                  "kept_sweeps": [], "V": [], "S": [], "sweeps": [], "acceptance": [],
                                  "n_leapfrog": [], "seconds": 0.0}
            st["rng_state"] = rng.bit_generator.state
            _save(checkpoint_path, st)
        if T["done"] >= term["n_sweeps"]:
            st["phase"] = "done"
            break
        if deadline is not None and time.time() > deadline:
            st["status"] = "stopped"
            break
        c = T["done"] // settings["terminal_chunk"]
        k = min(settings["terminal_chunk"], term["n_sweeps"] - T["done"])
        t0 = time.time()
        out = move(T["theta"], st["beta"], k,
                   int(np.random.default_rng([T["chunk_seed"], c]).integers(0, 2 ** 62)), deadline)
        if out is None:
            st["status"] = "stopped"
            break
        th = np.asarray(out["theta"], np.float32)
        if th.shape[:2] != (term["n_seeds"], k):
            raise SMCStop(f"the terminal move returned {th.shape[:2]}, expected ({term['n_seeds']}, {k})")
        sw = T["done"] + 1 + np.arange(k)
        keep = sw > term["burn"]
        if keep.any():
            if checkpoint_path is not None:
                fn = f"{checkpoint_path}.terminal_{c:04d}.npy"
                np.save(fn, th[:, keep])
                T["kept"].append(os.path.basename(fn))
            else:
                T["kept"].append(th[:, keep])
            T["kept_sweeps"].append(sw[keep])
        T["V"].append(np.asarray(out["V"], float))
        if out.get("S") is not None:
            T["S"].append(np.asarray(out["S"], float))
        T["sweeps"].append(sw)
        dg = out.get("diag") or {}
        T["acceptance"].append(dg.get("acceptance", np.nan))
        T["n_leapfrog"].append(dg.get("n_leapfrog", np.nan))
        T["theta"] = th[:, -1]
        T["done"] += k
        sec = time.time() - t0
        T["seconds"] += sec
        st["seconds"] += sec
        _save(checkpoint_path, st)
        say(f"[wf-smc] terminal sweeps {T['done']} / {term['n_sweeps']} (keep > {term['burn']}), {sec:.1f} s")
    if st["phase"] == "done":
        st["status"] = "done"
    if bar is not None:
        bar.set_postfix_str(f"beta {st['beta']:.4g}, {st['phase']}, {st['status']}")
        bar.close()
    _save(checkpoint_path, st)
    return st


def wastefree_terminal_samples(st, checkpoint_path=None):
    """The terminal posterior sample of :func:`smc_run_wastefree`: ``theta`` ``(n, ndim)`` float32 (chain-major: all
    kept sweeps of chain 0, then chain 1, ...), equal ``weights`` (sum 1), and per state its ``chain``, ``sweep``
    (1-based within the phase) and ``root``; ``S`` and ``V`` of the kept sweeps when recorded; ``complete`` False if
    the phase stopped early (a partial sample, not a shorter run's result)."""
    T = st["terminal"]
    if T is None or not T["kept"]:
        raise SMCStop("no terminal states kept yet")
    base = "" if checkpoint_path is None else os.path.dirname(checkpoint_path)
    th = np.concatenate([np.load(os.path.join(base, a)) if isinstance(a, str) else a for a in T["kept"]], axis=1)
    sw = np.concatenate(T["kept_sweeps"])
    n_ch, n_kept = th.shape[:2]
    all_sw = np.concatenate(T["sweeps"])
    sel = np.isin(all_sw, sw)
    out = {"theta": th.reshape(-1, th.shape[-1]), "chain": np.repeat(np.arange(n_ch), n_kept),
           "sweep": np.tile(sw, n_ch), "root": np.repeat(np.asarray(T["roots"]), n_kept),
           "weights": np.full(n_ch * n_kept, 1.0 / (n_ch * n_kept)),
           "complete": T["done"] >= st["settings"]["terminal"]["n_sweeps"],
           "V": np.concatenate(T["V"], axis=1)[:, sel].reshape(-1)}
    if T["S"]:
        S_all = np.concatenate(T["S"], axis=1)[:, sel]
        out["S"] = S_all.reshape(-1, S_all.shape[-1])
    return out
# ---------------------------------------------------------------------------

def _lane_runner(pilot, run_lanes, independence="pilot"):
    """The lane machinery shared by :func:`lane_mutator` and :func:`lane_chain_mutator`: ``(source_slot, beta_ind,
    run)``, ``run(theta, beta, k_sweeps, seed, deadline) -> (result, source slot)`` or ``None`` when stopped early."""
    from .regional.jax_pt import fixed_temperature_start, _assign_bands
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

    def run(theta, beta, k_sweeps, seed, deadline):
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
        if np.asarray(res["betas"])[1:].size and not np.allclose(np.asarray(res["betas"])[1:], np.float32(beta)):
            raise SMCStop("the driver did not keep the requested temperature")
        return res, s

    def diag(res, s, beta, n):
        acc = np.asarray(res.get("acceptance", np.zeros((0, n + 1))), float)
        nl = np.asarray(res.get("n_leapfrog", np.zeros((0, n + 1))), float)
        ip = np.asarray(res.get("independence_p", np.zeros((0, n + 1))), float)
        return {"source_slot": s, "source_beta": float(betas_p[s]), "band": int(band_p[s]),
                "independence": bool(0.0 < beta <= beta_ind),
                "acceptance": float(np.nanmean(acc[:, 1:])) if acc.size else np.nan,
                "n_leapfrog": float(np.nanmean(nl[:, 1:])) if nl.size else np.nan,
                "independence_acceptance": float(np.nanmean(ip[:, 1:])) if ip.size and
                np.isfinite(ip[:, 1:]).any() else np.nan,
                "seconds": float(np.sum(res.get("seconds", [0.0])))}

    run.diag = diag
    return source_slot, beta_ind, run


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
    ``region=None``, ``trace_every=1`` (e.g. :func:`spased.dev.regional.production.run_production_ladder` with the
    scene arguments, or :func:`spased.dev.regional.jax_pt.replica_exchange` with a toy target); it should return a
    result with ``stopped_early`` when the deadline cut it short.
    """
    source_slot, beta_ind, run = _lane_runner(pilot, run_lanes, independence)

    def mutate(theta, beta, k_sweeps, seed, deadline):
        n = len(theta)
        got = run(theta, beta, k_sweeps, seed, deadline)
        if got is None:
            return None
        res, s = got
        fin = res["state"]
        out = {"theta": np.asarray(fin["theta"])[1:], "V": np.asarray(fin["V"], float)[1:],
               "S": None if fin.get("S") is None else np.asarray(fin["S"], float)[1:]}
        summ = res.get("summaries")
        if summ is not None and len(summ):
            summ = np.asarray(summ, float)
            out["S_trace"] = {int(j): summ[j - 1, 1:] for j in record_sweeps if 1 <= j <= len(summ)}
        out["diag"] = run.diag(res, s, beta, n)
        return out

    mutate.beta_independence = beta_ind
    mutate.source_slot = source_slot
    return mutate


def lane_chain_mutator(pilot, run_lanes, independence="pilot"):
    """Move for :func:`smc_run_wastefree`: the same lanes as :func:`lane_mutator` (frozen source-slot settings at the
    requested temperature, own random streams, slot 0 excluded), returning every sweep's state, not only the endpoint.

    ``run_lanes`` must keep every sweep: ``keep_ladder_every=1`` and ``trace_every=1`` (besides ``exchange=False``,
    ``region=None``). Returns ``move(theta, beta, k_sweeps, seed, deadline) -> dict`` with ``theta``
    ``(n, k_sweeps, ndim)`` float32, ``V`` ``(n, k_sweeps)`` and ``S`` ``(n, k_sweeps, J)`` (or None): the states after
    sweeps 1..k_sweeps (the driver's per-sweep record 0 is the state after the first sweep; the starting states are not
    included), and ``diag``; ``None`` when stopped early. The last stored sweep is checked against the final state.
    """
    source_slot, beta_ind, run = _lane_runner(pilot, run_lanes, independence)

    def move(theta, beta, k_sweeps, seed, deadline):
        n, k = len(theta), int(k_sweeps)
        got = run(theta, beta, k, seed, deadline)
        if got is None:
            return None
        res, s = got
        LS = np.asarray(res.get("ladder_samples", []), np.float32)
        V = np.asarray(res.get("V", []), float)
        if LS.ndim != 3 or len(LS) != k or len(V) != k:
            raise SMCStop(f"the lane runner kept {len(LS)} states and {len(V)} V rows for {k} sweeps: run it with "
                          "keep_ladder_every=1 and trace_every=1")
        if not np.array_equal(LS[-1, 1:], np.asarray(res["state"]["theta"], np.float32)[1:]):
            raise SMCStop("the last kept sweep is not the final lane state (record alignment)")
        summ = res.get("summaries")
        S = None
        if summ is not None and len(summ):
            summ = np.asarray(summ, float)
            if len(summ) != k:
                raise SMCStop(f"{len(summ)} summary rows for {k} sweeps: run the lanes with trace_every=1")
            S = np.transpose(summ[:, 1:], (1, 0, 2))
        return {"theta": np.transpose(LS[:, 1:], (1, 0, 2)), "V": V[:, 1:].T, "S": S, "diag": run.diag(res, s, beta, n)}

    move.beta_independence = beta_ind
    move.source_slot = source_slot
    return move


def lane_evaluator(pilot, run_lanes):
    """``(theta) -> (V, S)`` by a zero-sweep lane call (the driver evaluates new states at the start of a call;
    V does not depend on the temperature). For the beta = 0 population."""
    from .regional.jax_pt import fixed_temperature_start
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
