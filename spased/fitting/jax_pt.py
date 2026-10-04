"""
jax_pt.py -- adaptive non-reversible replica exchange (experimental).

One global sampler for posteriors with several separated regions, adapting
itself by the same rules on every image (mcmc_investigation_new.md, current
development decision and section 8). ``N`` replicas at inverse temperatures
``0 = beta_0 < ... < beta_{N-1} = 1`` target

    pi_beta(theta) ∝ q(theta)^(1 - beta) [p(theta) L(theta)]^beta
                   = q(theta) exp(beta V(theta)),   V = ln L + ln p - ln q,

with ``q`` an independently sampleable reference (the prior itself when its
joint draws are exact, ``V = ln L``). Every sweep:

1. the ``beta = 0`` replica is replaced by a fresh draw from ``q``;
2. every other replica takes NUTS transitions (batched, lockstep, in the
   coordinates of the preconditioner band nearest its temperature) and
   optional collective slice moves;
3. neighbours swap states with the deterministic even/odd (DEO) schedule,
   accepted with probability ``min(1, exp((beta_{i+1} - beta_i)(V_i - V_{i+1})))``.

Swaps exchange *physical* states; each replica maps its state into its own
band's sampling coordinates before moving, so replicas with different
preconditioners exchange correctly (the swap ratio involves only ``V``, a
density ratio, which does not depend on coordinates).

Warmup runs in rounds of doubling length (Syed et al. 2021, JRSS-B 84, 321):
after each round the ladder is respaced so that every neighbour pair has the
same estimated rejection rate, and (``n_replicas="auto"``) the number of
replicas is set from the estimated global communication barrier ``Lambda``
by one rule, ``N = ceil(Lambda / target_rejection) + 1``. Step sizes adapt
per replica by dual averaging. A last phase adapts step sizes on the final
ladder; production then runs with everything frozen. Output: the ``beta = 1``
sample stream, the replicas' temperature paths (round trips, tours from the
reference to ``beta = 1``), per-pair rejection rates and ``Lambda``, and
regional-summary traces per temperature.

:func:`replica_exchange` is the generic core (target given as functions);
:func:`run_replica_exchange` builds the target for a :class:`JaxSceneModel`.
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

__all__ = ["replica_exchange", "run_replica_exchange", "build_tempered_preconditioners",
           "pt_feasibility", "project_pt_cost", "pt_report", "compare_pt_runs",
           "pt_emulator_check"]

_HIGHEST = jax.lax.Precision.HIGHEST

# dual averaging (Hoffman & Gelman 2014; blackjax defaults)
_DA_GAMMA, _DA_T0, _DA_KAPPA = 0.05, 10.0, 0.75


def _da_init(eps):
    eps = np.asarray(eps, dtype=float)
    return {"mu": np.log(10.0 * eps), "log_eps": np.log(eps),
            "log_eps_bar": np.log(eps), "h_bar": np.zeros_like(eps),
            "t": np.zeros_like(eps)}


def _da_update(da, acc, target, mask):
    acc = np.where(np.isfinite(acc), acc, 0.0)
    t = da["t"] + mask
    eta = np.where(mask, 1.0 / (t + _DA_T0), 0.0)
    da["h_bar"] = (1 - eta) * da["h_bar"] + eta * (target - acc)
    log_eps = da["mu"] - np.sqrt(t) / _DA_GAMMA * da["h_bar"]
    da["log_eps"] = np.where(mask, log_eps, da["log_eps"])
    w = np.where(mask, np.maximum(t, 1.0) ** (-_DA_KAPPA), 0.0)
    da["log_eps_bar"] = w * da["log_eps"] + (1 - w) * da["log_eps_bar"]
    da["t"] = t


def _initial_ladder(n, beta_1):
    return np.concatenate([[0.0], np.geomspace(beta_1, 1.0, n - 1)])


def _respace_ladder(betas, rejection, n_new):
    """Ladder with equal estimated rejection per pair (Syed et al. 2021).

    The cumulative rejection ``Lambda(beta)`` is known at the current
    temperatures; between them it is interpolated linearly in ``beta`` on
    the first interval and in ``ln beta`` above (the ladders are close to
    geometric). The new temperatures sit at equal steps of ``Lambda``.
    """
    r = np.maximum(np.nan_to_num(np.asarray(rejection, float), nan=1.0), 1e-4)
    cum = np.concatenate([[0.0], np.cumsum(r)])
    targets = np.linspace(0.0, cum[-1], int(n_new))
    i = np.clip(np.searchsorted(cum, targets, side="right") - 1, 0, len(r) - 1)
    f = np.clip((targets - cum[i]) / r[i], 0.0, 1.0)
    lo, hi = betas[i], betas[i + 1]
    new = np.where(i == 0, f * hi,
                   np.exp(np.log(np.maximum(lo, 1e-300))
                          + f * (np.log(hi) - np.log(np.maximum(lo, 1e-300)))))
    new[0], new[-1] = 0.0, 1.0
    return np.maximum.accumulate(new)


def _nearest_slots(new_betas, old_betas):
    """Old slot closest in ln beta to every new slot (slot 0 -> slot 0)."""
    out = np.zeros(len(new_betas), dtype=int)
    lo = np.log(old_betas[1:])
    for k, b in enumerate(new_betas):
        if b > 0:
            out[k] = 1 + int(np.argmin(np.abs(lo - np.log(b))))
    return out


def _assign_bands(betas, band_betas):
    """Preconditioner band per slot: nearest in ln beta (slot 0: none)."""
    lb = np.log(np.asarray(band_betas, float))
    return np.array([-1 if b <= 0 else int(np.argmin(np.abs(lb - np.log(b))))
                     for b in betas])


def _groups(band_of, batch_size):
    """Consecutive slots of one band, in chunks of at most ``batch_size``."""
    groups, cur, cur_band = [], [], None
    for k in range(1, len(band_of)):
        if cur and (band_of[k] != cur_band or len(cur) == batch_size):
            groups.append((cur_band, np.asarray(cur)))
            cur = []
        cur_band = band_of[k]
        cur.append(k)
    if cur:
        groups.append((cur_band, np.asarray(cur)))
    return groups


def _padded(n, batch_size):
    """Batch size used for ``n`` replicas: a multiple of ``batch_size / 4``
    (bounds the number of compiled sizes per band to four)."""
    g = max(1, int(batch_size) // 4)
    return min(int(batch_size), int(np.ceil(n / g)) * g)


def _make_observer(target, batch_size):
    """``observe_all(TH) -> (V, summaries)`` in padded batches (NumPy float64;
    non-finite V as -inf), and the summary names."""
    dtype = _float_dtype()
    ndim = int(target["ndim"])
    V_theta = target["V_theta"]
    A = target.get("summary_matrix")
    names = target.get("summary_names")
    if A is None:
        A = np.eye(ndim)
        names = [f"theta[{i}]" for i in range(ndim)]
    A_j = jnp.asarray(A, dtype=dtype)

    @jax.jit
    def _observe(TH):
        return jax.vmap(V_theta)(TH), jnp.matmul(TH, A_j, precision=_HIGHEST)

    def observe_all(TH):
        n = TH.shape[0]
        V, S = [], []
        for i in range(0, n, batch_size):
            idx = np.arange(i, min(n, i + batch_size))
            pidx = np.concatenate([idx, np.full(batch_size - len(idx), idx[-1])])
            v, s = _observe(TH[pidx])
            V.append(np.asarray(v, dtype=np.float64)[:len(idx)])
            S.append(np.asarray(s, dtype=np.float64)[:len(idx)])
        V = np.concatenate(V)
        return np.where(np.isfinite(V), V, -np.inf), np.concatenate(S)

    return observe_all, list(names)


def _make_local_kernel(band, slice_cfg, V_theta, n_local, max_tree_depth, ndim, dtype):
    """Vmapped local move for one preconditioner band: ``n_local`` NUTS
    transitions on ``log_ref(u) + beta V(u)`` from the physical state, then
    optional collective slice moves in physical coordinates."""
    to_u, to_theta = band["to_u"], band["to_theta"]
    log_ref, V = band["log_ref"], band["V"]
    tempered = band.get("tempered")       # one transform evaluation for both parts
    imm = jnp.ones(ndim, dtype=dtype)

    def one(key, theta, eps, b):
        if tempered is not None:
            logdens = lambda u: tempered(u, b)
        else:
            logdens = lambda u: log_ref(u) + b * V(u)
        kernel = blackjax.nuts(logdens, eps, imm, max_num_doublings=int(max_tree_depth))
        state = blackjax.mcmc.nuts.init(to_u(theta), logdens)
        k_nuts, k_slice = jax.random.split(key)

        def body(carry, k):
            st, acc, nl, dv = carry
            st, info = kernel.step(k, st)
            return (st, acc + info.acceptance_rate,
                    nl + info.num_integration_steps.astype(jnp.int32),
                    dv | info.is_divergent), None

        init = (state, jnp.zeros((), dtype), jnp.zeros((), jnp.int32),
                jnp.zeros((), bool))
        (state, acc, nl, dv), _ = jax.lax.scan(
            body, init, jax.random.split(k_nuts, int(n_local)))
        theta = to_theta(state.position)
        if slice_cfg is not None:
            from .jax_sampling import _slice_sweep
            phys_ref = slice_cfg["phys_log_ref"]
            dens = lambda th: phys_ref(th) + b * V_theta(th)
            theta, _, _ = _slice_sweep(k_slice, theta, slice_cfg["patterns"],
                                       slice_cfg["n_per"], dens, slice_cfg["lo"],
                                       slice_cfg["hi"], slice_cfg["width"],
                                       slice_cfg["max_steps"])
        return theta, acc / n_local, nl, dv

    return jax.jit(jax.vmap(one))


def replica_exchange(target, init_theta=None, n_replicas="auto", initial_replicas=16,
                     target_rejection=0.3, min_replicas=4, max_replicas=256,
                     warmup_rounds=(16, 32, 64, 128), step_adapt_sweeps=64,
                     num_sweeps=1000, n_local=1, initial_step_size=0.05,
                     target_acceptance=0.8, max_tree_depth=10, batch_size=32,
                     keep_every=10, keep_ladder_every=None, trace_every=5,
                     min_round_trips=10, time_budget=None, checkpoint_path=None,
                     checkpoint_every=50, continue_from=None, result_extras=None,
                     rng_seed=0, verbose=1):
    """Adaptive non-reversible replica exchange on a generic target.

    Parameters
    ----------
    target : dict
        ``ndim``; ``bands``: list of preconditioner bands, each a dict with
        ``beta`` (> 0, the temperature it was built for), ``to_u`` /
        ``to_theta`` (physical <-> sampling coordinates, JAX), ``log_ref(u)``
        (``ln q`` at ``theta(u)`` plus the log-Jacobian of ``theta(u)``,
        up to a constant) and ``V(u)``; ``V_theta(theta)`` (the same ``V``
        in physical coordinates, used for swaps); ``sample_reference(rng,
        n)`` -> ``(n, ndim)`` independent physical draws from ``q`` (NumPy
        ``Generator``). Optional: ``summary_matrix`` ``(ndim, n_summ)`` and
        ``summary_names`` (default: theta itself); ``slice`` (dict:
        ``patterns``, ``n_per``, ``width``, ``max_steps``, ``lo``, ``hi``,
        ``phys_log_ref(theta)``) for collective slice moves.
    init_theta : (ndim,) or (k, ndim) array, optional
        Physical starting states for the replicas with ``beta > 0`` (rows
        used cyclically). Default: reference draws.
    n_replicas : "auto" or int
        ``"auto"``: after each warmup round ``N = ceil(Lambda /
        target_rejection) + 1``, clipped to ``[min_replicas, max_replicas]``
        (``ladder_capped`` in the result when the cap binds). An int fixes
        ``N``; the temperatures still adapt.
    initial_replicas : int
        ``N`` for the first round with ``"auto"``. The first ladder is
        geometric from ``beta_1 = 1 / sd(V)`` over reference draws (at most
        0.1) to 1.
    target_rejection : float
        Rejection per neighbour pair the replica count aims at. 0.3 trades a
        round-trip rate within ~30% of the infinite-ladder limit against
        ``~Lambda / 0.3`` replicas.
    warmup_rounds : sequence of int
        Sweeps per adaptation round (ladder respaced after each).
    step_adapt_sweeps : int
        Sweeps adapting step sizes on the final ladder.
    num_sweeps : int
        Production sweeps (everything frozen).
    n_local : int
        NUTS transitions per replica per sweep.
    batch_size : int
        Replicas evaluated together (GPU memory bound); groups never mix
        preconditioner bands.
    keep_every, keep_ladder_every, trace_every : int
        Keep the ``beta = 1`` state every ``keep_every`` production sweeps,
        every replica's state every ``keep_ladder_every`` (None: never), and
        every replica's summaries every ``trace_every`` (the ``beta = 1``
        summaries and every replica's ``V`` are kept every sweep).
    min_round_trips : int
        Fewer production round trips set ``exploration_unresolved``.
    time_budget : float, optional
        Seconds of production; stops after the sweep that exceeds it.
    checkpoint_path : str, optional
        Pickle the result there after each warmup round and every
        ``checkpoint_every`` production sweeps.
    continue_from : dict, optional
        A previous result (or checkpoint) after warmup: continue production
        exactly for ``num_sweeps`` more sweeps.
    result_extras : dict, optional
        Added to every result and checkpoint.

    Returns
    -------
    dict
        ``betas``, ``step_size``, ``band_of_slot``, ``rounds`` (per warmup
        round: ladder, rejection, ``Lambda``, sweeps, seconds), ``rejection``
        (production, per pair), ``Lambda``, ``round_trips``, ``tours``
        (arrivals at ``beta = 1`` of replicas that last visited the
        reference) and ``tour_sweeps``; per production sweep ``V`` (n, N),
        ``identity`` (n, N), ``acceptance``, ``n_leapfrog``, ``divergent``,
        ``swap_prob`` (n, N - 1; NaN where not attempted),
        ``top_summaries`` (n, n_summ), ``lockstep_efficiency``,
        ``seconds``; ``summaries`` (n / trace_every, N, n_summ);
        ``samples`` (``beta = 1`` states) with ``sample_sweeps``;
        ``ladder_samples`` with ``ladder_sweeps``; ``exploration_unresolved``
        and ``unresolved_reasons``; ``state`` (for ``continue_from``).
    """
    lvl = verbosity(verbose)
    dtype = _float_dtype()
    ndim = int(target["ndim"])
    bands = list(target["bands"])
    band_betas = np.array([float(b["beta"]) for b in bands])
    if np.any(band_betas <= 0):
        raise ValueError("replica_exchange: preconditioner bands need beta > 0")
    V_theta = target["V_theta"]
    batch_size = int(batch_size)
    observe_all, names = _make_observer(target, batch_size)

    local_fns = [_make_local_kernel(b, target.get("slice"), V_theta, int(n_local),
                                    max_tree_depth, ndim, dtype) for b in bands]

    # ---- state -------------------------------------------------------------
    if continue_from is not None:
        st = dict(continue_from["state"])
        if st.get("phase") != "production":
            raise ValueError("continue_from: only results after warmup can be continued")
        if not np.allclose(np.asarray(continue_from["band_betas"]), band_betas):
            raise ValueError("continue_from: the preconditioner bands differ")
        rng = np.random.default_rng()
        rng.bit_generator.state = st["rng_state"]
        key = jnp.asarray(st["key"])
        betas = np.asarray(continue_from["betas"], dtype=float)
        eps = np.asarray(continue_from["step_size"], dtype=float)
        TH = jnp.asarray(st["theta"], dtype=dtype)
        V = np.asarray(st["V"], dtype=float)
        ident = np.asarray(st["identity"]).copy()
        last_end = np.asarray(st["last_end"]).copy()
        rounds = list(continue_from["rounds"])
        prev = continue_from
    else:
        rng = np.random.default_rng(int(rng_seed))
        key = jax.random.PRNGKey(int(rng_seed))
        n0 = (min(int(initial_replicas), int(max_replicas)) if n_replicas == "auto"
              else int(n_replicas))
        if n0 < 3:
            raise ValueError("replica_exchange: need at least 3 replicas")
        probe = np.asarray(target["sample_reference"](rng, max(32, batch_size)))
        Vq, _ = observe_all(jnp.asarray(probe, dtype=dtype))
        Vq = Vq[np.isfinite(Vq)]
        sd = float(np.std(Vq)) if Vq.size > 1 else 0.0
        beta_1 = min(0.1, 1.0 / sd) if sd > 0 else 0.1
        betas = _initial_ladder(n0, beta_1)
        eps = np.full(n0, float(initial_step_size))
        if init_theta is None:
            starts = np.asarray(target["sample_reference"](rng, n0 - 1))
        else:
            starts = np.atleast_2d(np.asarray(init_theta, dtype=float))
            starts = starts[np.arange(n0 - 1) % len(starts)]
        TH = jnp.asarray(np.concatenate([probe[:1], starts]), dtype=dtype)
        V, _ = observe_all(TH)
        if not np.all(np.isfinite(V[1:])):
            raise FloatingPointError("replica_exchange: non-finite V at a start")
        ident = np.arange(n0)
        last_end = np.full(n0, -1)
        rounds = []
        prev = None
        if lvl >= 1:
            print(f"[replica exchange] reference sd(V) = {sd:.3g}: first ladder "
                  f"{n0} replicas, geometric from beta_1 = {beta_1:.3g}")

    cnt = {"round_trips": 0, "tours": 0}
    tour_sweeps = []
    rec = None

    def run_sweep(sweep_index, da):
        """One sweep (refresh, local moves, DEO swaps); returns its records."""
        nonlocal key, TH, V, ident
        N = len(betas)
        t0 = time.time()
        key, k_loc = jax.random.split(key)
        th0 = np.asarray(target["sample_reference"](rng, 1))[0]
        TH = TH.at[0].set(jnp.asarray(th0, dtype=dtype))
        acc = np.full(N, np.nan)
        nl = np.zeros(N, dtype=np.int32)
        dv = np.zeros(N, dtype=bool)
        useful = padded = 0
        for band, idx in groups:
            P = _padded(len(idx), batch_size)
            pidx = np.concatenate([idx, np.full(P - len(idx), idx[-1])])
            k_loc, kg = jax.random.split(k_loc)
            th_new, a, n, d = local_fns[band](
                jax.random.split(kg, P), TH[pidx],
                jnp.asarray(eps[pidx], dtype=dtype), jnp.asarray(betas[pidx], dtype=dtype))
            TH = TH.at[idx].set(th_new[:len(idx)])
            a, n, d = np.asarray(a, float), np.asarray(n), np.asarray(d)
            k = len(idx)
            acc[idx], nl[idx], dv[idx] = a[:k], n[:k], d[:k]
            useful += int(n[:k].sum())
            padded += int(P * max(int(n.max()), 1))
        V, S = observe_all(TH)
        if da is not None:
            _da_update(da, acc, float(target_acceptance), np.arange(N) > 0)
            eps[:] = np.exp(da["log_eps"])
        # DEO swaps
        pairs = np.arange(sweep_index % 2, N - 1, 2)
        logr = (betas[pairs + 1] - betas[pairs]) * (V[pairs] - V[pairs + 1])
        logr = np.where(np.isfinite(logr), logr, -np.inf)
        p_acc = np.exp(np.minimum(0.0, logr))
        accept = rng.uniform(size=len(pairs)) < p_acc
        if accept.any():
            perm = np.arange(N)
            i = pairs[accept]
            perm[i], perm[i + 1] = i + 1, i
            TH = TH[jnp.asarray(perm)]
            V, S, ident = V[perm], S[perm], ident[perm]
        swap_prob = np.full(N - 1, np.nan)
        swap_prob[pairs] = p_acc
        # temperature paths
        bottom, top = ident[0], ident[-1]
        trip = last_end[bottom] == 1
        last_end[bottom] = 0
        tour = last_end[top] == 0
        last_end[top] = 1
        return {"V": V.copy(), "S": S, "identity": ident.copy(), "acceptance": acc,
                "n_leapfrog": nl, "divergent": dv, "swap_prob": swap_prob,
                "lockstep": useful / max(padded, 1), "trip": bool(trip),
                "tour": bool(tour), "seconds": time.time() - t0}

    def make_result(phase):
        out = {"betas": betas.copy(), "n_replicas": len(betas),
               "step_size": eps.copy(), "band_betas": band_betas,
               "band_of_slot": band_of.copy(), "rounds": rounds,
               "summary_names": list(names), "ndim": ndim,
               "settings": {"target_rejection": float(target_rejection),
                            "n_replicas": n_replicas, "max_replicas": int(max_replicas),
                            "n_local": int(n_local), "max_tree_depth": int(max_tree_depth),
                            "batch_size": batch_size, "keep_every": int(keep_every),
                            "keep_ladder_every": keep_ladder_every,
                            "trace_every": int(trace_every),
                            "target_acceptance": float(target_acceptance)},
               "ladder_capped": any(r.get("capped", False) for r in rounds)}
        if rec is not None:
            for k, v in rec.items():
                if k in ("samples", "ladder_samples"):
                    out[k] = (np.stack(v) if v else
                              np.zeros((0,) + ((ndim,) if k == "samples"
                                               else (len(betas), ndim)), np.float32))
                else:
                    out[k] = np.asarray(v)
            rej_n = out["swap_prob"]
            with np.errstate(invalid="ignore"):
                out["rejection"] = (1.0 - np.nanmean(rej_n, axis=0)
                                    if len(rej_n) else np.full(len(betas) - 1, np.nan))
            out["Lambda"] = float(np.nansum(out["rejection"]))
            out["round_trips"] = cnt["round_trips"]
            out["tours"] = cnt["tours"]
            out["tour_sweeps"] = np.asarray(tour_sweeps, dtype=int)
            reasons = []
            if cnt["round_trips"] < int(min_round_trips):
                reasons.append(f"{cnt['round_trips']} round trips < {int(min_round_trips)}")
            if out["ladder_capped"]:
                reasons.append("replica count capped at max_replicas: the ladder is "
                               "sparser than the rule asks")
            out["exploration_unresolved"] = bool(reasons)
            out["unresolved_reasons"] = reasons
        out["state"] = {"phase": phase, "theta": np.asarray(TH), "V": V.copy(),
                        "identity": ident.copy(), "last_end": last_end.copy(),
                        "key": np.asarray(key), "rng_state": rng.bit_generator.state,
                        "sweep": n_done}
        out["stopped_early"] = stopped
        if result_extras:
            out.update(result_extras)
        return out

    def save(phase):
        if checkpoint_path:
            tmp = checkpoint_path + ".tmp"
            with open(tmp, "wb") as f:
                pickle.dump(make_result(phase), f)
            os.replace(tmp, checkpoint_path)

    stopped = False
    n_done = 0 if prev is None else int(prev["state"]["sweep"])
    band_of = _assign_bands(betas, band_betas)
    groups = _groups(band_of, batch_size)

    # ---- warmup: ladder rounds, then step sizes on the final ladder ---------
    if continue_from is None:
        phases = [(int(n), True) for n in warmup_rounds] + [(int(step_adapt_sweeps), False)]
        for r, (n_sw, respace) in enumerate(phases):
            if n_sw <= 0:
                continue
            N = len(betas)
            da = _da_init(eps)
            sp, accs, nls, Vs = [], [], [], []
            t0 = time.time()
            ident = np.arange(N)
            last_end = np.full(N, -1)
            trips = 0
            rbar = None
            if lvl >= 1:
                try:
                    from tqdm.auto import tqdm
                    rbar = tqdm(total=n_sw, desc=(f"PT round {r} ({N} replicas)" if respace
                                                  else f"PT step sizes ({N} replicas)"))
                except ImportError:
                    pass
            for s in range(n_sw):
                out = run_sweep(n_done, da)
                n_done += 1
                sp.append(out["swap_prob"])
                accs.append(out["acceptance"])
                nls.append(out["n_leapfrog"])
                Vs.append(out["V"])
                trips += out["trip"]
                if rbar is not None:
                    rbar.update(1)
                    rbar.set_postfix(refresh=False, s_per_sweep=f"{out['seconds']:.1f}",
                                     leapfrog=f"{np.mean(out['n_leapfrog'][1:]):.0f}/"
                                              f"{np.max(out['n_leapfrog'][1:])}",
                                     acc1=f"{out['acceptance'][-1]:.2f}",
                                     lockstep=f"{out['lockstep']:.2f}")
            if rbar is not None:
                rbar.close()
            eps = np.exp(da["log_eps_bar"])
            with np.errstate(invalid="ignore"):
                rej = 1.0 - np.nanmean(np.asarray(sp), axis=0)
            rej = np.where(np.isfinite(rej), rej, 1.0)
            Lam = float(rej.sum())
            info = {"betas": betas.copy(), "rejection": rej, "Lambda": Lam,
                    "n_sweeps": n_sw, "seconds": time.time() - t0,
                    "step_size": eps.copy(), "round_trips": trips,
                    "acceptance": np.nanmean(np.asarray(accs), axis=0),
                    "n_leapfrog": np.mean(np.asarray(nls), axis=0),
                    "V_mean": np.mean(np.asarray(Vs), axis=0),
                    "V_sd": np.std(np.asarray(Vs), axis=0),
                    "respaced": respace}
            if respace:
                if n_replicas == "auto":
                    want = int(np.ceil(Lam / float(target_rejection))) + 1
                    N_new = int(np.clip(want, max(3, int(min_replicas)), int(max_replicas)))
                    info["capped"] = want > int(max_replicas)
                else:
                    N_new = N
                new = _respace_ladder(betas, rej, N_new)
                src = _nearest_slots(new, betas)
                pos_old, pos_new = np.log(betas[1:]), np.log(new[1:])
                eps_new = np.concatenate([[eps[0]], np.exp(np.interp(
                    pos_new, pos_old, np.log(eps[1:])))])
                TH = TH[jnp.asarray(src)]
                V = V[src]
                betas, eps = new, eps_new
                band_of = _assign_bands(betas, band_betas)
                groups = _groups(band_of, batch_size)
                info["n_replicas_next"] = N_new
            rounds.append(info)
            if lvl >= 1:
                acc_top = info["acceptance"][-1]
                print(f"[replica exchange] {'round ' + str(r) if respace else 'step sizes'}: "
                      f"{N} replicas, {n_sw} sweeps in {info['seconds'] / 60:.1f} min; "
                      f"Lambda = {Lam:.2f}, max pair rejection {rej.max():.2f}, "
                      f"{trips} round trips; beta=1 acceptance {acc_top:.2f}, "
                      f"leapfrog {info['n_leapfrog'][1:].mean():.0f}"
                      + (f" -> {len(betas)} replicas" if respace else "")
                      + (" (capped)" if info.get("capped") else ""))
            save("warmup")
        ident = np.arange(len(betas))
        last_end = np.full(len(betas), -1)

    # ---- production ---------------------------------------------------------
    keys = ("V", "identity", "acceptance", "n_leapfrog", "divergent", "swap_prob",
            "top_summaries", "lockstep_efficiency", "seconds", "summaries",
            "summary_sweeps", "samples", "sample_sweeps", "ladder_samples",
            "ladder_sweeps")
    rec = {k: [] for k in keys}
    if prev is not None:
        for k in keys:
            if k in prev and len(prev[k]):
                rec[k] = list(prev[k])
        cnt["round_trips"] = int(prev.get("round_trips", 0))
        cnt["tours"] = int(prev.get("tours", 0))
        tour_sweeps = list(prev.get("tour_sweeps", []))
    n_prod0 = len(rec["V"])
    bar = None
    if lvl >= 1:
        try:
            from tqdm.auto import tqdm
            bar = tqdm(total=int(num_sweeps), desc=f"replica exchange ({len(betas)} replicas)")
        except ImportError:
            pass
    t_start = time.time()
    for s in range(int(num_sweeps)):
        j = n_prod0 + s                       # production sweep index
        out = run_sweep(n_done, None)
        n_done += 1
        cnt["round_trips"] += out["trip"]
        if out["tour"]:
            cnt["tours"] += 1
            tour_sweeps.append(j)
        for k in ("V", "identity", "acceptance", "n_leapfrog", "divergent", "swap_prob"):
            rec[k].append(np.asarray(out[k], dtype=np.float32 if k in
                                     ("V", "acceptance", "swap_prob") else None))
        rec["top_summaries"].append(np.asarray(out["S"][-1], dtype=np.float32))
        rec["lockstep_efficiency"].append(out["lockstep"])
        rec["seconds"].append(out["seconds"])
        if j % int(trace_every) == 0:
            rec["summaries"].append(np.asarray(out["S"], dtype=np.float32))
            rec["summary_sweeps"].append(j)
        if j % int(keep_every) == 0:
            rec["samples"].append(np.asarray(TH[-1], dtype=np.float32))
            rec["sample_sweeps"].append(j)
        if keep_ladder_every and j % int(keep_ladder_every) == 0:
            rec["ladder_samples"].append(np.asarray(TH, dtype=np.float32))
            rec["ladder_sweeps"].append(j)
        if bar is not None:
            bar.update(1)
            bar.set_postfix(refresh=False, trips=cnt["round_trips"], tours=cnt["tours"],
                            acc1=f"{out['acceptance'][-1]:.2f}",
                            lockstep=f"{out['lockstep']:.2f}")
        if checkpoint_path and (s + 1) % int(checkpoint_every) == 0:
            save("production")
        if time_budget is not None and time.time() - t_start > float(time_budget):
            stopped = True
            break
    if bar is not None:
        bar.close()
    result = make_result("production")
    save("production")
    if lvl >= 1 and int(num_sweeps) > 0:
        pt_report(result)
    return result


# ---------------------------------------------------------------------------
# scene model
# ---------------------------------------------------------------------------

def build_tempered_preconditioners(observations, model, sps, spatial_priors=None,
                                   betas=(1.0, 0.1, 0.01, 0.001), patch=5,
                                   shared_block="auto", amplitude="auto", amplitude_kwargs=None,
                                   curvature="gauss-newton", gn_kwargs=None, verbose=None):
    """Per-temperature preconditioners for :func:`run_replica_exchange`.

    At every ``beta``, for the target ``prior x likelihood**beta`` at
    ``model.theta`` (the reference the run is centred on): the per-pixel
    blocks (:func:`~spased.fitting.jax_sampling.estimate_gn_block_diag_imm_fast`),
    a dense block for the free shared parameters
    (:func:`~spased.fitting.jax_sampling.estimate_shared_block`: exact
    Hessian, eigenvalues floored at 1, so a weakly constrained shared
    direction keeps unit scale) and the coarse correction built on both
    (:func:`~spased.fitting.jax_sampling.estimate_coarse_correction`).
    Replicas use the band nearest their temperature in ``ln beta``.

    All of it is built in the flux-level coordinates of the amplitude
    parameters (:func:`~spased.models.amplitude_map.build_amplitude_map`,
    scaled to each ``beta``), which the bands then sample in.

    Parameters
    ----------
    shared_block : "auto" or bool
        ``"auto"``: whenever the model has free shared parameters.
    amplitude : "auto" or bool
        Flux-level coordinates for the free spatial parameters the spectral
        model declares as amplitudes. ``"auto"``: whenever there are any;
        ``True`` raises if there are none.
    amplitude_kwargs : dict, optional
        Passed to ``build_amplitude_map`` (e.g. ``shared="reference"``).
    curvature : {"gauss-newton", "exact"}
        Curvature of the shared block and coarse correction. Default
        ``"gauss-newton"``: the likelihood part is PSD by construction and
        the prior part is PSD-projected, so bands built away from their own
        mode (every tempered band at ``model.theta``) get a valid metric;
        coarse modes are stretched at most ``max_stretch`` (30) times beyond
        the per-pixel blocks. ``"exact"``: Hessian products (only right at a
        mode).

    Returns
    -------
    list of dict ``{"beta", "mass_chol", "shared_coupling", "coarse_correction",
    "amplitude_map"}``
    """
    from .jax_sampling import (estimate_gn_block_diag_imm_fast, estimate_coarse_correction,
                               estimate_shared_block)
    from ..models.amplitude_map import build_amplitude_map
    lvl = verbosity(verbose, model)
    if shared_block == "auto":
        shared_block = any(n in model.theta_index for n in model.layout.shared_names)
    amap = None
    if amplitude:
        amap = build_amplitude_map(observations, model, sps, beta=1.0, verbose=lvl >= 1,
                                   **(amplitude_kwargs or {}))
        if not amap["names"]:
            if amplitude is True:
                raise ValueError("amplitude=True: the model has no free spatial "
                                 "amplitude parameter")
            amap = None
    out = []
    for b in betas:
        t0 = time.time()
        # the spatial response does not depend on beta; only the scale does
        am = None if amap is None else dict(amap, beta=float(b))
        mass_chol, _, _ = estimate_gn_block_diag_imm_fast(
            observations, model, sps, spatial_priors=spatial_priors, beta=float(b),
            amplitude_map=am, verbose=lvl >= 2, **(gn_kwargs or {}))
        sc = (estimate_shared_block(observations, model, sps, spatial_priors=spatial_priors,
                                    beta=float(b), amplitude_map=am, curvature=curvature,
                                    verbose=lvl >= 2)
              if shared_block else None)
        cc = estimate_coarse_correction(
            observations, model, sps, mass_chol=mass_chol, spatial_priors=spatial_priors,
            shared_coupling=sc, patch=patch, beta=float(b), progress=lvl >= 1,
            amplitude_map=am, curvature=curvature, verbose=lvl >= 2)
        out.append({"beta": float(b), "mass_chol": np.asarray(mass_chol),
                    "shared_coupling": sc, "coarse_correction": cc, "amplitude_map": am})
        if lvl >= 1:
            ev = cc["eigenvalues"]
            print(f"[preconditioners] beta = {b:g}: built in {(time.time() - t0) / 60:.1f} "
                  f"min; coarse curvature eigenvalues {ev[0]:.3g} ... {ev[-1]:.3g}"
                  + (f", {cc['n_negative']} non-positive (left at the per-pixel metric)"
                     if cc["n_negative"] else "")
                  + (f", {cc['n_floored']} floored" if cc.get("n_floored") else "")
                  + (f"; shared block eigenvalues {sc['eigenvalues'][0]:.3g} ... "
                     f"{sc['eigenvalues'][-1]:.3g} ({sc['n_floored']} floored at 1)"
                     if sc is not None else ""))
    return out


def _scene_reference(model, spatial_priors, reference):
    """Spatial priors of the reference ``q`` and those left to the ratio.

    ``q`` is the joint prior when its draws are exact. Otherwise ``q`` keeps
    the GMRF priors and the radial priors on parameters without a GMRF, and
    the other spatial priors move into ``V`` (``ln p - ln q``), tempered
    with the likelihood. Anything still not exactly sampleable is an
    explicit implementation requirement.
    """
    from .jax_smc import _exact_prior_plan, _gmrf_smoothing, _is_a
    from ..priors.gmrf_prior import GMRFPrior
    from ..priors.agn_prior import RadialAGNPrior
    plan, reason = _exact_prior_plan(model, spatial_priors)
    if plan is not None:
        return spatial_priors, [], "exact joint prior draws (q = prior)"
    if reference == "prior":
        raise NotImplementedError(f"exact prior draws do not apply ({reason})")
    smoothing = _gmrf_smoothing(spatial_priors, model)
    kept, omitted = [], []
    for p in (spatial_priors.priors if spatial_priors is not None else []):
        if _is_a(p, GMRFPrior):
            kept.append(p)
        elif _is_a(p, RadialAGNPrior) and not any(
                smoothing.get(n, 0.0) > 0 for n in p.param_names):
            kept.append(p)
        else:
            omitted.append(p)
    q_set = SpatialPriorSet(kept) if kept else None
    plan, reason_q = _exact_prior_plan(model, q_set)
    if plan is None or not omitted:
        raise NotImplementedError(
            "replica exchange needs an independently sampleable reference covering "
            f"the prior's support: exact joint prior draws do not apply ({reason})"
            + (f", nor without {', '.join(type(p).__name__ for p in omitted)} "
               f"({reason_q})" if omitted else "")
            + ". A sampler for this prior structure has to be implemented; the "
            "scientific prior is not changed to suit the sampler.")
    desc = ("q = prior without " + ", ".join(type(p).__name__ for p in omitted)
            + f" (exact prior draws do not apply: {reason}); the omitted terms are "
            "tempered with the likelihood")
    return q_set, omitted, desc


def _scene_target(observations, model, sps, spatial_priors, preconditioners,
                  precondition_betas=(1.0, 0.1, 0.01, 0.001), reference="auto",
                  slice_moves="auto", slice_patterns_per_sweep=5, slice_width=0.1,
                  slice_max_steps=8, regions=None, verbose=None):
    """The :func:`replica_exchange` target of a scene model, and the result
    extras (reference description, preconditioners, reference point)."""
    from .jax_smc import summary_matrix, draw_exact_prior
    from .jax_sampling import _physical_move_box, make_slice_patterns
    lvl = verbosity(verbose, model)
    dtype = _float_dtype()
    theta_ref = np.asarray(model.theta, dtype=float)
    q_priors, omitted, ref_desc = _scene_reference(model, spatial_priors, reference)
    if lvl >= 1:
        print(f"[replica exchange] reference: {ref_desc}")
    if preconditioners is None:
        preconditioners = build_tempered_preconditioners(
            observations, model, sps, spatial_priors=spatial_priors,
            betas=precondition_betas, verbose=verbose)
    elif isinstance(preconditioners, str):
        if preconditioners != "identity":
            raise ValueError(f"preconditioners: unknown option {preconditioners!r}")
        preconditioners = [{"beta": 1.0, "mass_chol": None, "coarse_correction": None}]

    R = None
    if omitted:
        lp_q, _, _ = model.build_log_posterior_fn(observations, sps,
                                                  spatial_priors=q_priors, u_ref="init")
    bands, phys = [], None
    for pc in preconditioners:
        lp, con, uncon = model.build_log_posterior_fn(
            observations, sps, spatial_priors=spatial_priors,
            mass_chol=pc.get("mass_chol"), shared_coupling=pc.get("shared_coupling"),
            coarse_correction=pc.get("coarse_correction"),
            amplitude_map=pc.get("amplitude_map"), u_ref="init")
        cc = pc.get("coarse_correction")
        if cc is not None and not np.allclose(np.asarray(cc["u_ref"]),
                                              np.asarray(lp.u_ref), atol=1e-4):
            raise ValueError(f"preconditioner beta={pc['beta']}: built at a different "
                             "reference than model.theta")
        if phys is None:
            phys = lp.physical
            if omitted:
                R = (lambda th, a=lp_q.physical.log_prior, b=phys.log_prior:
                     a(th) - b(th))
        if R is None:
            log_ref, V = lp.log_prior, lp.log_likelihood

            def tempered(u, b, lp=lp):
                a, v = lp.log_prior_and_likelihood(u)
                return a + b * v
        else:
            log_ref = lambda u, lp=lp, con=con: lp.log_prior(u) + R(con(u))
            V = lambda u, lp=lp, con=con: lp.log_likelihood(u) - R(con(u))

            def tempered(u, b, lp=lp, con=con):
                a, v = lp.log_prior_and_likelihood(u)
                r = R(con(u))
                return a + r + b * (v - r)
        bands.append({"beta": float(pc["beta"]), "to_u": uncon, "to_theta": con,
                      "log_ref": log_ref, "V": V, "tempered": tempered})
    if R is None:
        V_theta, phys_log_ref = phys.log_likelihood, phys.log_prior
    else:
        V_theta = lambda th: phys.log_likelihood(th) - R(th)
        phys_log_ref = lambda th: phys.log_prior(th) + R(th)

    lo_m, hi_m = _physical_move_box(phys.bounds)
    lo_np, hi_np = np.asarray(lo_m, dtype=float), np.asarray(hi_m, dtype=float)

    def sample_reference(rng, n):
        th, _ = draw_exact_prior(model, q_priors, int(n), rng)
        # endpoints have no finite sampling coordinate: stay a hair inside
        return np.clip(th, lo_np, hi_np)

    slice_cfg = None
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
        slice_cfg = {"patterns": jnp.asarray(P, dtype=dtype),
                     "n_per": int(max(1, min(slice_patterns_per_sweep, P.shape[0]))),
                     "width": jnp.asarray(slice_width, dtype=dtype),
                     "max_steps": int(slice_max_steps), "lo": lo_m, "hi": hi_m,
                     "phys_log_ref": phys_log_ref}

    A, snames = summary_matrix(model, regions=regions)
    target = {"ndim": model.ndim, "bands": bands, "V_theta": V_theta,
              "sample_reference": sample_reference, "summary_matrix": A,
              "summary_names": snames, "slice": slice_cfg}
    extras = {"reference": ref_desc, "preconditioners": preconditioners,
              "theta_ref": theta_ref}
    return target, extras


def run_replica_exchange(observations, model, sps, spatial_priors=None,
                         preconditioners=None, precondition_betas=(1.0, 0.1, 0.01, 0.001),
                         reference="auto", slice_moves="auto", slice_patterns_per_sweep=5,
                         slice_width=0.1, slice_max_steps=8, regions=None,
                         continue_from=None, verbose=None, **kwargs):
    """Adaptive non-reversible replica exchange for a scene model.

    The same rules on every image: the reference, ladder, replica count,
    step sizes and per-temperature preconditioners are chosen by the
    procedure (:func:`replica_exchange`). Set ``model.emulator`` first (the
    photometry emulator makes batched replicas cheap); ``model.theta`` is the
    centring reference (e.g. the Jacobian-adjusted optimum from
    ``prepare_sampling``) and the start of every replica above ``beta = 0``.

    Parameters
    ----------
    observations, model, sps, spatial_priors :
        As for :func:`run_jax_nuts`.
    preconditioners : list of dict, "identity" or None
        ``{"beta", "mass_chol", "shared_coupling", "coarse_correction"}`` per
        band (missing keys: none), e.g. from
        :func:`build_tempered_preconditioners` (built at ``model.theta``).
        None builds them at ``precondition_betas``; ``"identity"``: one band,
        no preconditioning.
    reference : "auto" or "prior"
        ``"auto"``: exact joint prior draws when they apply, otherwise the
        prior without the spatial priors that block exact draws, with those
        tempered as part of ``V``; raises ``NotImplementedError`` if no such
        reference exists. ``"prior"``: exact prior draws or an error.
    slice_moves : "auto", None, True, dict or ndarray
        Collective slice moves after the NUTS transitions, as in
        :func:`run_batched_nuts`.
    regions : dict, optional
        Regions for the regional-mean summaries.
    continue_from : dict, optional
        A previous result: continue production (preconditioners and
        reference point are taken from it and checked against the model).
    **kwargs :
        Passed to :func:`replica_exchange` (``num_sweeps``, ``batch_size``,
        ``time_budget``, ``checkpoint_path``, ...).

    Returns
    -------
    dict
        As :func:`replica_exchange`, plus ``reference`` (description),
        ``preconditioners`` and ``theta_ref``.
    """
    from .jax_smc import _as_prior_set
    lvl = verbosity(verbose, model)
    spatial_priors = _as_prior_set(spatial_priors)
    theta_ref = np.asarray(model.theta, dtype=float)
    if continue_from is not None:
        if not np.allclose(np.asarray(continue_from["theta_ref"]), theta_ref,
                           rtol=0, atol=1e-6):
            raise ValueError("continue_from: model.theta is not the reference this run "
                             "was centred on (model.set_parameters(result['theta_ref']))")
        if preconditioners is None:
            preconditioners = continue_from["preconditioners"]
    if lvl >= 1 and getattr(model, "emulator", None) is None:
        print("[replica exchange] note: no photometry emulator (model.emulator); "
              "every replica runs the exact spectral model")

    target, extras = _scene_target(
        observations, model, sps, spatial_priors, preconditioners,
        precondition_betas=precondition_betas, reference=reference,
        slice_moves=slice_moves, slice_patterns_per_sweep=slice_patterns_per_sweep,
        slice_width=slice_width, slice_max_steps=slice_max_steps, regions=regions,
        verbose=lvl)
    return replica_exchange(target, init_theta=theta_ref, continue_from=continue_from,
                            result_extras=extras, verbose=lvl, **kwargs)


# ---------------------------------------------------------------------------
# diagnostics
# ---------------------------------------------------------------------------

def project_pt_cost(result, target_rejection=0.3, warmup_sweeps=(16, 32, 64, 128, 64),
                    round_trips=10, verbose=True):
    """Projected cost of a full run from the warmup rounds of a short one.

    From the last ladder round: the communication barrier ``Lambda`` (a
    lower bound if a pair rejects almost always: the ladder was too sparse
    to resolve it), the replica count the rule asks for, the seconds per
    replica per sweep, and with equal rejection ``r = Lambda / (N - 1)`` per
    pair the non-reversible round-trip rate ``1 / (2 + 2 (N - 1) r / (1 - r))``
    per sweep (Syed et al. 2021; ideal: local moves fully relax between
    swaps, so real runs are slower). Wall time scales linearly with replicas
    beyond one batch.

    Returns
    -------
    dict
        ``Lambda`` per round, ``saturated``, ``n_replicas``, ``sec_per_replica_sweep``,
        ``sec_per_sweep``, ``round_trip_rate`` (per sweep), ``hours_warmup``,
        ``hours_per_round_trip``, ``hours_total`` (warmup + ``round_trips``).
    """
    rounds = [r for r in result["rounds"] if r.get("respaced")]
    if not rounds:
        raise ValueError("project_pt_cost: the result has no ladder rounds")
    last = rounds[-1]
    lam = float(last["Lambda"])
    rej = np.asarray(last["rejection"])
    N_rounds = len(last["betas"])
    N = max(3, int(np.ceil(lam / float(target_rejection))) + 1)
    sec_rep = float(last["seconds"]) / (int(last["n_sweeps"]) * (N_rounds - 1))
    r = lam / max(N - 1, 1)
    rate = 1.0 / (2.0 + 2.0 * (N - 1) * r / (1.0 - r)) if r < 1 else 0.0
    sec_sweep = sec_rep * (N - 1)
    out = {"Lambda": [float(x["Lambda"]) for x in rounds],
           "saturated": bool(np.any(rej > 0.95)), "n_replicas": N,
           "sec_per_replica_sweep": sec_rep, "sec_per_sweep": sec_sweep,
           "round_trip_rate": rate,
           "hours_warmup": sec_sweep * sum(warmup_sweeps) / 3600,
           "hours_per_round_trip": (sec_sweep / rate / 3600) if rate > 0 else np.inf}
    out["hours_total"] = out["hours_warmup"] + int(round_trips) * out["hours_per_round_trip"]
    if verbose:
        acc = np.asarray(last["acceptance"])[1:]
        nl = np.asarray(last["n_leapfrog"])[1:]
        print(f"[feasibility] Lambda per round: "
              + ", ".join(f"{x:.1f}" for x in out["Lambda"])
              + (" (some pair rejects > 95%: Lambda is a lower bound)"
                 if out["saturated"] else ""))
        print(f"   last round ({N_rounds} replicas): {sec_rep:.2f} s per replica per sweep, "
              f"leapfrog per replica {nl.min():.0f}-{nl.max():.0f}, acceptance "
              f"{np.nanmin(acc):.2f}-{np.nanmax(acc):.2f}")
        print(f"   projected: {N} replicas, {sec_sweep:.0f} s per sweep, ideal round-trip "
              f"rate {rate:.3f} per sweep -> {out['hours_per_round_trip']:.1f} h per round "
              f"trip; warmup {out['hours_warmup']:.1f} h; warmup + {int(round_trips)} round "
              f"trips {out['hours_total']:.1f} h")
    return out


def pt_feasibility(observations, model, sps, spatial_priors=None, preconditioners=None,
                   rounds=(8, 16, 32), max_replicas=64, verbose=None, **kwargs):
    """Short replica-exchange run that projects the cost of a full one.

    Runs only the ladder-adaptation rounds (``rounds`` sweeps; replicas capped
    at ``max_replicas`` so the test stays short) with the same rules as
    :func:`run_replica_exchange`, then :func:`project_pt_cost`. Each round
    prints its time as it finishes; stop early if the first round is already
    too slow. Lambda across rounds shows whether the estimate has settled
    (replicas start at ``model.theta`` and relax during these rounds).

    Returns
    -------
    (result, projection)
    """
    kwargs.setdefault("num_sweeps", 0)
    res = run_replica_exchange(observations, model, sps, spatial_priors=spatial_priors,
                               preconditioners=preconditioners, warmup_rounds=rounds,
                               step_adapt_sweeps=0, max_replicas=max_replicas,
                               verbose=verbose, **kwargs)
    return res, project_pt_cost(res, target_rejection=kwargs.get("target_rejection", 0.3),
                                verbose=verbosity(verbose, model) >= 1)


def pt_report(result, verbose=True):
    """Communication, local mixing and exploration of a replica-exchange run.

    Reports the ladder and its communication (``Lambda``, per-pair rejection,
    round trips and tours per hour), local mixing at ``beta = 1``
    (acceptance, leapfrog steps, divergences, bulk ESS of every regional
    summary over the production stream) and whether excursions change the
    physical state: for each tour (a replica arriving at ``beta = 1`` from
    the reference), the largest standardized change of any summary at
    ``beta = 1``, against the same for ordinary sweeps. Tours that leave the
    summaries where they were are round trips without exploration.

    Returns
    -------
    dict
        ``Lambda``, ``rejection``, ``round_trips``, ``tours``, ``hours``,
        ``ess`` (per summary), ``min_ess``, ``tour_jump`` and ``sweep_jump``
        (medians of the largest standardized change), ``exploration_unresolved``,
        ``unresolved_reasons``.
    """
    from .diagnostics import _ess
    betas = np.asarray(result["betas"])
    rej = np.asarray(result.get("rejection", np.full(len(betas) - 1, np.nan)))
    S1 = np.asarray(result.get("top_summaries", np.zeros((0, 0))), dtype=float)
    hours = float(np.sum(result.get("seconds", []))) / 3600
    names = list(result["summary_names"])
    out = {"Lambda": result.get("Lambda", np.nan), "rejection": rej,
           "round_trips": result.get("round_trips", 0), "tours": result.get("tours", 0),
           "hours": hours, "exploration_unresolved": result.get("exploration_unresolved"),
           "unresolved_reasons": result.get("unresolved_reasons", [])}
    n = S1.shape[0]
    if n >= 8:
        ess = np.array([_ess(S1[None, :, k]) for k in range(S1.shape[1])])
        sd = np.maximum(S1.std(axis=0), 1e-12)
        jumps = np.max(np.abs(np.diff(S1, axis=0)) / sd, axis=1)      # (n - 1,)
        ts = np.asarray(result.get("tour_sweeps", []), dtype=int)
        ts = ts[(ts >= 1) & (ts < n)]
        out.update({"ess": ess, "min_ess": float(np.nanmin(ess)),
                    "worst_summary": names[int(np.nanargmin(ess))],
                    "tour_jump": float(np.median(jumps[ts - 1])) if ts.size else np.nan,
                    "sweep_jump": float(np.median(jumps))})
    if verbose:
        N = len(betas)
        print(f"[replica exchange] {N} replicas, beta_1 = {betas[1]:.3g}; production "
              f"{n} sweeps in {hours:.2f} h"
              + (" (time budget reached)" if result.get("stopped_early") else ""))
        if np.any(np.isfinite(rej)):
            k = int(np.nanargmax(rej))
            print(f"   communication: Lambda = {out['Lambda']:.2f}; pair rejection mean "
                  f"{np.nanmean(rej):.2f}, max {rej[k]:.2f} (beta {betas[k]:.3g} -> "
                  f"{betas[k + 1]:.3g}); {out['round_trips']} round trips, "
                  f"{out['tours']} tours" + (f" ({out['round_trips'] / hours:.1f} round "
                                             f"trips per hour)" if hours > 0 else ""))
        if n:
            acc = np.asarray(result["acceptance"], dtype=float)
            nl = np.asarray(result["n_leapfrog"], dtype=float)
            print(f"   beta = 1: acceptance {np.nanmean(acc[:, -1]):.2f}, step size "
                  f"{result['step_size'][-1]:.3g}, leapfrog {nl[:, -1].mean():.0f}; all "
                  f"replicas: {int(np.sum(result['divergent']))} divergences, lockstep "
                  f"efficiency {np.mean(result['lockstep_efficiency']):.2f}, "
                  f"{np.mean(result['seconds']):.2f} s per sweep")
        if "ess" in out:
            print(f"   beta = 1 bulk ESS: min {out['min_ess']:.0f} ({out['worst_summary']}), "
                  f"median {np.nanmedian(out['ess']):.0f} of {n} sweeps"
                  + (f" ({out['min_ess'] / hours:.1f} per hour)" if hours > 0 else ""))
            print(f"   excursions: largest standardized summary change at a tour arrival "
                  f"(median) {out['tour_jump']:.2f}, at an ordinary sweep "
                  f"{out['sweep_jump']:.2f}")
        if out["exploration_unresolved"]:
            print("   EXPLORATION UNRESOLVED: " + "; ".join(out["unresolved_reasons"]))
        elif out["exploration_unresolved"] is not None:
            print("   single-run criteria met; compare independent runs "
                  "(compare_pt_runs) before trusting region probabilities")
    return out


def compare_pt_runs(results, burn=0, rhat_threshold=1.01, n_show=8, verbose=True):
    """Do independent replica-exchange runs agree at ``beta = 1``?

    Rank-normalized split R-hat across runs (each run one chain, trimmed to a
    common length) of every regional summary of the ``beta = 1`` stream, and
    the per-run means of the worst summaries.

    Returns
    -------
    dict
        ``rhat`` (n_summ,), ``names``, ``run_means`` (n_runs, n_summ),
        ``max_rhat`` and ``agree`` (``max_rhat <= rhat_threshold``).
    """
    from .diagnostics import split_rhat
    S = [np.asarray(r["top_summaries"], dtype=float)[int(burn):] for r in results]
    n = min(len(s) for s in S)
    S = np.stack([s[:n] for s in S])                    # (runs, n, n_summ)
    names = list(results[0]["summary_names"])
    rh = np.array([split_rhat(S[:, :, k]) for k in range(S.shape[2])])
    out = {"rhat": rh, "names": names, "run_means": S.mean(axis=1),
           "max_rhat": float(np.nanmax(rh)),
           "agree": bool(np.nanmax(rh) <= rhat_threshold)}
    if verbose:
        print(f"[compare runs] {len(results)} runs x {n} sweeps: max R-hat "
              f"{out['max_rhat']:.3f} ({'agree' if out['agree'] else 'DISAGREE'} at "
              f"{rhat_threshold}); worst summaries, per-run means:")
        for k in np.argsort(-np.nan_to_num(rh, nan=np.inf))[:n_show]:
            print(f"   {names[k]:>18s}  R-hat {rh[k]:6.3f}  "
                  + "  ".join(f"{v:8.3g}" for v in out["run_means"][:, k]))
    return out


def pt_emulator_check(result, model, observations, sm, emu, batch_size=8, verbose=True):
    """Emulator error on the configurations a run visited, per temperature.

    For every stored ladder snapshot (``keep_ladder_every``) the difference
    ``Delta = ln L_exact - ln L_emu``; replica ``k`` targets ``beta_k Delta``
    too far from a constant if ``sd(beta_k Delta)`` over its snapshots is not
    small. Also the importance weights of the ``beta = 1`` draws
    (:func:`emulator_log_weights`).

    Returns
    -------
    dict
        ``sd_tempered`` (N,) (NaN without snapshots), ``beta1`` (the
        ``emulator_log_weights`` result for the ``beta = 1`` draws).
    """
    from ..models.photometry_emulator import emulator_log_weights
    betas = np.asarray(result["betas"])
    out = {"sd_tempered": np.full(len(betas), np.nan)}
    snaps = np.asarray(result.get("ladder_samples", np.zeros((0,))))
    if snaps.ndim == 3 and len(snaps) >= 2:
        d = emulator_log_weights(snaps.reshape(-1, snaps.shape[-1]), model, observations,
                                 sm, emu, batch_size=batch_size, verbose=False)["log_ratio"]
        d = d.reshape(snaps.shape[0], snaps.shape[1])
        out["sd_tempered"] = np.std(betas[None] * d, axis=0)
    out["beta1"] = emulator_log_weights(result["samples"], model, observations, sm, emu,
                                        batch_size=batch_size, verbose=False)
    if verbose:
        if np.any(np.isfinite(out["sd_tempered"])):
            k = int(np.nanargmax(out["sd_tempered"]))
            print(f"[emulator] sd(beta x (lnL_exact - lnL_emu)) over ladder snapshots: max "
                  f"{out['sd_tempered'][k]:.3f} at beta {betas[k]:.3g}, median "
                  f"{np.nanmedian(out['sd_tempered']):.3f}")
        w = out["beta1"]
        print(f"[emulator] beta = 1 draws: sd(log w) = {w['sd']:.3f}, importance ESS "
              f"{100 * w['ess_fraction']:.0f}%")
    return out
