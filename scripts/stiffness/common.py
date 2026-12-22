"""Shared pieces of the stiffness-remedy runners (toy_arms.py, reduced_arms.py; todo/stiffness_remedy_design.md §§ 2, 5, 6).

- ``settings``: arm A's mock settings for an arm ("none" / "capped" / "retry").
- ``lambda_spread``: lambda_max of states in one metric built from given states' moments (design § 5.1 preflight).
- ``mechanism``: does a finished run meet stiff states and failures? Its cold rung's entering states' lambda_max
  under the run's own frozen cold metric, cross-tabulated with the cold rung's cap / energy-divergence flags of the
  following sweep (design § 5.1: "report failures by entering curvature under each fitted metric").
- ``timing`` / ``lengths``: the matched total-time procedure (design § 6): a short timing run per arm (seed 1,
  ``n_timing`` production sweeps), W_a = the time before production (warmup, calibration, validation), c_a = seconds
  per production sweep; budget T = W_none + 4,096 c_none (the baseline's planned run, the design's production length);
  n_a = floor((T - W_a) / c_a); an arm with n_a below ``N_TIMING`` is flagged infeasible (n_production None; the run
  stage refuses it) instead of being forced to N_TIMING (review 2026-12-20). W_a comes from the driver's production
  start timestamp, which is taken after held-out evaluation and closing validation. The lengths are precommitted before
  the comparison runs and bound to the driver version and arm settings; the actual elapsed times are reported with the
  scores. Exploratory: warmup time varies by seed and compilation caches are shared.
- ``checkpoint_matches``: a checkpoint is accepted as an arm's run (skipped when finished, scored) only when written by
  this driver version with this arm's settings, seed, production length and filling policy.
- ``stiff_failures``: cold-rung failures cross-tabulated with a cheap stiff-state label of every entering state; the
  failure mechanism counts as exercised only when the stiff states' failure rate is bounded above the other states'
  (one-sided exact bounds at the readiness level, 3 sigma, reused as a draft).
- ``fill_control``: the filling control branched from identical frozen inputs (design § 2): one baseline run stopped
  at the freeze, copied, and continued with production filling on and off from the same ladder, metric, step
  distribution, entering states and key schedule (``production_fill``); timing and per-sweep work are compared.
"""
import dataclasses
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

N_TIMING = 256          # production sweeps of a timing run (a cost choice for an exploratory measurement)
PLANNED = 4096          # the baseline's planned production length (the mock runs' n_production)
# Tolerable runaway rate per transition for validation: 5% (user, 2026-12-20), set by overnight.sh as the environment
# variable MAX_RUNAWAY (the same value the screen gets); unset (running a script directly), every remedy arm's
# validation is unresolved and the arms are ineligible. Recorded in every checkpoint's settings (validation_max_runaway).
MAX_RUNAWAY = float(os.environ["MAX_RUNAWAY"]) if os.environ.get("MAX_RUNAWAY") else None


def settings(nr, arm, seed, n_production=PLANNED, **kw):
    s = nr.NRPTSettings(n_rounds=10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2, batch_size=16,
                        resident=True, rungs_per_band=3, record_warmup=False, keep_every=1,
                        n_production=int(n_production), seed=int(seed), step_ceiling=arm,
                        calibration_on_fail="warn", validation_max_runaway=MAX_RUNAWAY, **kw)
    if MAX_RUNAWAY is not None and "validation_sweeps" not in kw:
        # Validation window long enough for the verdict at the tolerable rate (user, 2026-12-20): the driver keeps one
        # held-out state per calibration_every sweeps, and a pass needs step_calibration.min_transitions_for(rate,
        # sigma) runaway-free ones (129 at 5% / 3 sigma -> 129 x 16 = 2064 sweeps). Runs only in the capped / retry arms.
        from spased.dev import step_calibration as sc
        n_ho = sc.min_transitions_for(MAX_RUNAWAY, s.validation_sigma)
        s = dataclasses.replace(s, validation_sweeps=int(n_ho) * int(s.calibration_every))
    return s


def warmup_sweeps(s):
    return sum(s.round_sweeps(r) for r in range(1, int(s.n_rounds))) + s.round_sweeps(s.n_rounds) // 2


def _cold_metric(nr, target, st):
    from spased.dev import smc_mutation as sm
    from spased.dev import step_calibration as sc
    from spased.dev.scalable_metric import make_structured_ops
    s = dataclasses.replace(nr._run_settings(st), resident=False)
    space = sm._space(target, False)
    k = len(st["betas"]) - 1
    slot = int(st["slot_of"][k])
    met = nr._Metrics(space, s, st["betas"], np.array([int(st["slot_rung"][slot])]), [st["sources"][slot]],
                      verbose=False)
    ops_fn = make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))
    return space, met, sc.lanczos_fn(space, ops_fn, 40), sc.to_z_fn(space, ops_fn), float(st["betas"][k])


def _lams(met, lan, toz, states, beta, B=16, seed=0):
    import jax
    import jax.numpy as jnp
    from spased.utils.jax_dtype import float_dtype
    dtype = float_dtype()
    out, res = [], []
    for b0 in range(0, len(states), B):
        th = states[b0:b0 + B]
        pad = np.concatenate([th, np.repeat(th[-1:], B - len(th), 0)])
        Md, cd = met.get(np.zeros(B, int))
        Z = toz(jnp.asarray(pad, dtype), Md, cd)
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jnp.arange(b0, b0 + B))
        l_, r_, _ = lan(Z, keys, Md, cd, jnp.full(B, beta, dtype))
        out.append(np.asarray(l_)[:len(th)])
        res.append(np.asarray(r_)[:len(th)])
    return np.concatenate(out), np.concatenate(res)


def lambda_spread(nr, target, states_for_metric, states, s):
    """lambda_max of ``states`` in the M1 metric built (at beta 1) from ``states_for_metric``'s moments."""
    from spased.dev import smc_mutation as sm
    from spased.dev import step_calibration as sc
    from spased.dev.scalable_metric import make_structured_ops
    s = dataclasses.replace(s, resident=False)
    space = sm._space(target, False)
    met = nr._Metrics(space, s, np.array([0.0, 1.0]), np.array([1]), [("states", np.asarray(states_for_metric))],
                      verbose=False)
    ops_fn = make_structured_ops(space["metric_parts"]["structure"], s.kind, int(s.patch))
    return _lams(met, sc.lanczos_fn(space, ops_fn, 40), sc.to_z_fn(space, ops_fn), np.asarray(states, np.float32), 1.0)


def mechanism(nr, target, st, n_states=64):
    """Failures at the cold rung by the entering state's lambda_max under the run's own frozen cold metric."""
    P = st["prod"]
    X = np.asarray(np.stack(P["cold"]), np.float32)
    N = len(st["betas"])
    fail = (np.stack(P["cap"]).astype(bool) | np.stack(P["ediv"]).astype(bool))[:, N - 1]
    idx = np.linspace(0, len(X) - 2, n_states).round().astype(int)          # entering state of sweep idx + 1
    space, met, lan, toz, beta = _cold_metric(nr, target, st)
    lam, res = _lams(met, lan, toz, X[idx], beta)
    nxt = fail[idx + 1]
    ok = res <= 1e-2
    terc = np.quantile(lam[ok], [1 / 3, 2 / 3]) if ok.sum() >= 3 else [np.nan, np.nan]
    rows = []
    for lo_, hi_, lab in ((-np.inf, terc[0], "low"), (terc[0], terc[1], "mid"), (terc[1], np.inf, "high")):
        m = ok & (lam > lo_) & (lam <= hi_)
        rows.append((lab, int(m.sum()), float(nxt[m].mean()) if m.any() else np.nan,
                     float(np.median(lam[m])) if m.any() else np.nan))
    return {"failures_total": int(fail.sum()), "sweeps": int(len(fail)), "lambda": lam, "resid": res,
            "by_tercile": rows, "unresolved": int((~ok).sum())}


def print_mechanism(label, m):
    print(f"  {label}: cold-rung failures (cap or energy divergence) {m['failures_total']} of {m['sweeps']} sweeps; "
          f"by entering lambda_max tercile (own frozen metric; {m['unresolved']} unresolved eigenpairs): "
          + "; ".join(f"{lab} (median {med:.3g}, {n} states) {fr:.2f}" for lab, n, fr, med in m["by_tercile"]))


def checkpoint_matches(nr, st, s):
    """(ok, reason): ``st`` was written by this driver version with settings ``s`` (recording settings aside), its
    production length and filling policy included."""
    if st.get("version") != nr.VERSION:
        return False, f"driver version {st.get('version')} (now {nr.VERSION})"
    have = nr._with_defaults(st["settings"])
    want = s.to_dict()
    if nr._without_recording(have) != nr._without_recording(want):
        diff = sorted(k for k in nr._without_recording(want) if have.get(k) != want.get(k))
        return False, f"other settings {diff}"
    for k in ("n_production", "production_fill", "calibration_on_fail"):
        if have.get(k) != want.get(k):
            return False, f"other {k} ({have.get(k)} vs {want.get(k)})"
    return True, ""


def stiff_failures(nr, st, stiff_fn, sigma=3.0):
    """Cold-rung failures (cap or energy divergence) of each production sweep by whether its entering cold state is
    stiff (``stiff_fn``); "exercised" is True when the stiff failure rate's lower bound exceeds the other states' upper
    bound, False when no failure occurs in stiff states, otherwise None (unresolved)."""
    from spased.dev import step_calibration as sc
    P = st["prod"]
    X = np.asarray(np.stack(P["cold"]))
    N = len(st["betas"])
    fail = (np.stack(P["cap"]).astype(bool) | np.stack(P["ediv"]).astype(bool))[:, N - 1]
    stiff = np.asarray(stiff_fn(X[:-1]), bool)                   # entering state of sweep i + 1
    f = fail[1:]
    ks, ns = int(f[stiff].sum()), int(stiff.sum())
    ko, no = int(f[~stiff].sum()), int((~stiff).sum())
    lo_s = sc.clopper_pearson(ks, ns, sigma)[0] if ns else np.nan
    up_o = sc.clopper_pearson(ko, no, sigma)[1] if no else np.nan
    ex = (False if ks == 0 else True if (np.isfinite(lo_s) and np.isfinite(up_o) and lo_s > up_o) else None)
    return {"stiff": (ks, ns), "other": (ko, no), "exercised": ex, "sigma": sigma}


def timing(nr, target, init_fn, out, arms):
    """Short timing runs (seed 1, ``N_TIMING`` production sweeps) per arm; writes ``out / 'timing.json'``."""
    out.mkdir(parents=True, exist_ok=True)
    rec = {}
    for arm in arms:
        p = out / f"timing_{arm}.pkl"
        st = nr.run_nrpt(target, settings(nr, arm, 1, N_TIMING), init_theta=init_fn(1), checkpoint_path=str(p),
                         verbose=1)
        P = st["prod"]
        W = float(P["t0"])
        c = (float(st["seconds"]) - W) / max(len(P["V"]), 1)
        rec[arm] = {"W": W, "c": c, "status": st["status"], "validation_pass": (st.get("validation") or {}).get("pass_all"),
                    "stage_seconds": st.get("stage_seconds"), "settings": settings(nr, arm, 1, N_TIMING).to_dict()}
        print(f"[timing] {arm}: before production {W / 60:.1f} min, {c:.3f} s per production sweep")
    T = rec["none"]["W"] + PLANNED * rec["none"]["c"]
    for arm in arms:
        n_a = int(np.floor((T - rec[arm]["W"]) / rec[arm]["c"]))
        rec[arm]["feasible"] = bool(n_a >= N_TIMING)
        rec[arm]["n_production"] = n_a if n_a >= N_TIMING else None
        if n_a < N_TIMING:
            print(f"[timing] {arm}: INFEASIBLE within the budget ({n_a} production sweeps < {N_TIMING})")
    rec["budget_seconds"] = T
    rec["version"] = nr.VERSION
    (out / "timing.json").write_text(json.dumps(rec, indent=1))
    print(f"[timing] budget T = W_none + {PLANNED} c_none = {T / 3600:.2f} h; production lengths "
          + ", ".join(f"{a} {rec[a]['n_production'] or 'infeasible'}" for a in arms) + f" -> {out / 'timing.json'}")
    return rec


def lengths(out, nr=None):
    """The precommitted production lengths ({arm: n or None when infeasible}); refused when the timing was measured
    with another driver version."""
    p = out / "timing.json"
    if not p.exists():
        raise SystemExit(f"no {p}: run the timing stage first (matched total time, design § 6)")
    d = json.loads(p.read_text())
    if nr is not None and d.get("version") != nr.VERSION:
        raise SystemExit(f"{p} was measured with driver {d.get('version')} (now {nr.VERSION}): rerun the timing stage")
    return {k: v["n_production"] for k, v in d.items() if isinstance(v, dict)}


def fill_control(nr, target, init_fn, out, n_sweeps=N_TIMING):
    """Baseline seed 1 to the freeze, then production with filling on and off from the identical frozen state."""
    out.mkdir(parents=True, exist_ok=True)
    s = settings(nr, "none", 1, n_sweeps)
    base = out / "control_freeze.pkl"
    if not base.exists():
        st = nr.run_nrpt(target, s, init_theta=init_fn(1), checkpoint_path=str(base), stop_after_sweeps=warmup_sweeps(s),
                         verbose=1)
        assert st["phase"] == "production" and st["sweep"] == 0, "the control must start exactly at the freeze"
    res = {}
    for lab, pf in (("fill", True), ("nofill", False)):
        p = out / f"control_{lab}.pkl"
        if not p.exists():
            shutil.copy(base, p)
        t0 = time.time()
        st = nr.run_nrpt(target, dataclasses.replace(s, production_fill=pf), init_theta=init_fn(1),
                         checkpoint_path=str(p), verbose=0)
        P = st["prod"]
        tb = P.get("time") or {}
        ntr = np.stack(P["ntr"]).astype(float)
        res[lab] = {"seconds": float(st["seconds"] - P["t0"]), "call_seconds": time.time() - t0,
                    "steps": int(tb.get("steps", 0)), "transitions_per_sweep": float(ntr[:, 1:].mean()),
                    "cold_acceptance": float(np.stack(P["acc"]).astype(float)[:, -1].mean())}
    print("[fill control] from one frozen state, " + "; ".join(
        f"{k}: {v['seconds']:.0f} s, {v['steps']} leapfrog steps, {v['transitions_per_sweep']:.2f} transitions per "
        f"sweep, cold acceptance {v['cold_acceptance']:.2f}" for k, v in res.items()))
    (out / "fill_control.json").write_text(json.dumps(res, indent=1))
    return res
