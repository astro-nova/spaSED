"""NRPT with the shared physical kernel (spased.dev.nrpt_physical; design todo/nrpt_shared_kernel.md).

CPU checks: DEO swap acceptance and bookkeeping; round-trip counting on a synthetic index sequence; a known answer on
the linear-Gaussian grid target of test_scalable_metric (cold-rung means and sds; the box is +-5 sd, so the Gaussian
moments are exact); exact stop / resume. Tolerances and run lengths are test parameters, not method settings.
"""
import dataclasses

import numpy as np
import pytest

from spased.dev.jax_smc2 import SMCStop

from spased.dev import nrpt_physical as nr
from test_scalable_metric import _linear_grid_target


def test_deo_swap_acceptance_and_bookkeeping():
    betas = np.array([0.0, 0.2, 0.5, 1.0])
    V = np.array([-1.0, -5.0, -2.0, -3.0])
    theta = np.arange(8, dtype=np.float32).reshape(4, 2)
    rep = np.arange(4)
    rng = np.random.default_rng(0)
    u = np.random.default_rng(0).uniform(size=3)
    a = nr._swap(theta.copy(), V.copy(), rep.copy(), betas, 0, rng)
    # even parity: pairs (0, 1) and (2, 3); acceptance min(1, exp((b_{k+1} - b_k)(V_k - V_{k+1})))
    p01 = min(1.0, np.exp((0.2 - 0.0) * (-1.0 + 5.0)))
    p23 = min(1.0, np.exp((1.0 - 0.5) * (-2.0 + 3.0)))
    np.testing.assert_allclose(a[[0, 2]], [p01, p23])
    assert np.isnan(a[1])
    th, Vv, rp = theta.copy(), V.copy(), rep.copy()
    nr._swap(th, Vv, rp, betas, 0, np.random.default_rng(0))
    for k, p in ((0, p01), (2, p23)):
        swapped = u[k] < p
        assert (rp[k] == k + 1) == swapped and (Vv[k] == V[k + 1]) == swapped
        np.testing.assert_array_equal(th[k], theta[k + 1] if swapped else theta[k])
    # a pair that strongly prefers to stay: tiny acceptance
    a2 = nr._swap(theta.copy(), np.array([0.0, 100.0, 0.0, 0.0]), rep.copy(), betas, 0, np.random.default_rng(1))
    assert a2[0] < 1e-6


def test_round_trip_counting():
    # 3 rungs (rows: the replica at rung 0, 1, 2 per sweep); replica 0 completes three trips, replica 1 one
    hist = np.array([[0, 1, 2], [1, 0, 2], [1, 2, 0], [0, 2, 1], [2, 1, 0], [0, 1, 2], [1, 2, 0], [0, 1, 2]])
    total, per = nr.round_trips(hist, 3)
    # replica 0: bottom (t0), top (t2), bottom (t3) -> 1; top (t4), bottom (t5) -> 2; top (t6), bottom (t7) -> 3
    assert per[0] == 3 and per[1] == 1
    assert total == per.sum()


def _small_settings(**kw):
    base = dict(n_rounds=5, n_chains_initial=5, n_production=300, n_reference=256, batch_size=8, max_collisions=None,
                keep_every=5, checkpoint_every=10, seed=3, min_round_sweeps=2)      # short rounds keep the tests fast
    base.update(kw)
    return nr.NRPTSettings(**base)


def test_known_answer_on_the_linear_grid_target():
    t = _linear_grid_target(tag="lin_nrpt")
    tr = t["truth"]
    st = nr.run_nrpt(t, _small_settings(), init_theta=tr["mean"], verbose=0, progress=False)
    assert st["status"] == "done", st["status"]
    P = st["prod"]
    cold = np.stack(P["cold"]).astype(np.float64)                   # every keep_every-th cold state
    # all production cold states from the summaries would be correlated; the stored ones are thinned
    m, sd = cold.mean(0), cold.std(0)
    z = (m - tr["mean"]) / tr["sd"]
    assert np.all(np.abs(z) < 0.5), z
    assert np.all((sd / tr["sd"] > 0.6) & (sd / tr["sd"] < 1.5)), sd / tr["sd"]
    rep = nr.nrpt_report(st, t, verbose=False)
    assert rep["production_sweeps"] == 300 and np.isfinite(rep["Lambda"])
    assert len(st["rounds"]) == 5 and st["rounds"][-1]["N_next"] == len(st["betas"])
    assert st["betas"][0] == 0.0 and st["betas"][-1] == 1.0 and np.all(np.diff(st["betas"]) > 0)
    # the report's new records: three tau estimators, movement / E[eps L] per rung, timing by phase
    c = rep["cold"]["V"]
    assert all(k in c for k in ("geyer", "tukey_hanning", "batch_means", "ess"))
    assert np.all(np.isfinite(rep["acc_prob"][1:])) and np.all(rep["movement"][1:] >= 0)
    assert np.all(np.isfinite(rep["mean_T"][1:]))
    tp = rep["production_time"]
    assert tp["n"] == 300 and tp["calls"] == 300 * -(-(len(st["betas"]) - 1) // 8) and tp["kernel"] > 0
    full, last = st["rounds"][:-1], st["rounds"][-1]
    assert all(r_["time"]["tuned"]["n"] == 2 ** r_["round"] // 2 for r_ in full)
    assert last["pilot_only"] and last["time"]["pilot"]["n"] == 2 ** 5 // 2 and last["time"]["tuned"]["n"] == 0
    assert 0 < rep["warmup_hours"] < rep["total_hours"]
    # lockstep filling (default since 2026-11-25a): transitions per rung and sweep recorded, acceptance as fractions,
    # leapfrog steps counted per transition
    ntr = np.stack(P["ntr"])
    assert ntr.shape == (300, len(st["betas"])) and np.all(ntr >= 1) and np.any(ntr[:, 1:] > 1)
    acc = np.stack(P["acc"]).astype(float)
    assert np.all((acc >= 0) & (acc <= 1))
    assert tp["steps"] >= 300 * (len(st["betas"]) - 1)


def test_step_limit_and_fill_settings_and_the_earlier_rule_still_runs():
    """step_limit / fill: validated; the defaults are "none" / True (user 2026-11-25); the earlier rule
    ("pilot_divergence", one transition per sweep) still runs to a finite result on the known-answer target."""
    s = nr.NRPTSettings()
    assert s.step_limit == "none" and s.fill is True
    with pytest.raises(ValueError):
        nr.NRPTSettings(step_limit="x")
    t = _linear_grid_target(tag="lin_nrpt_old_rule")
    tr = t["truth"]
    st = nr.run_nrpt(t, _small_settings(n_rounds=4, n_production=100, step_limit="pilot_divergence", fill=False),
                     init_theta=tr["mean"], verbose=0, progress=False)
    assert st["status"] == "done"
    assert np.all(np.stack(st["prod"]["ntr"]) == 1)
    assert np.stack(st["prod"]["acc"]).dtype == bool
    assert np.all(np.isfinite(np.stack(st["prod"]["V"])))


def test_production_starts_at_the_last_pilot_with_everything_frozen(tmp_path):
    """Review 2026-11-23: production runs the (eps, L) distributions with the ladder and metrics they were calibrated
    under, from the end of the last round's pilot half (n_production counted from there). Stop exactly at the freeze,
    snapshot, finish: nothing is rebuilt, respaced or retuned, and the result equals an uninterrupted run."""
    t = _linear_grid_target(tag="lin_nrpt_freeze")
    s = _small_settings(n_rounds=3, n_production=12)                # rounds 1-2: 2 + 4 sweeps; round 3: pilot 4
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "freeze.pkl")
    mid = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                      stop_after_sweeps=10)
    assert mid["phase"] == "production" and mid["sweep"] == 0 and mid["rounds"][-1]["pilot_only"]
    snap = nr.load_checkpoint(ck)                                   # an independent copy of the frozen state
    end = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    assert end["status"] == "done" and len(end["prod"]["V"]) == 12
    assert [r_["sweeps"] for r_ in end["rounds"]] == [2, 4, 4]
    last = end["rounds"][-1]
    assert last["round"] == 3 and last["frozen"] and last["N_next"] == last["N"] == len(end["betas"])
    np.testing.assert_array_equal(end["betas"], snap["betas"])
    np.testing.assert_array_equal(end["betas"], last["betas"])
    np.testing.assert_array_equal(np.asarray(end["slot_of"]), np.asarray(snap["slot_of"]))
    for (k1, x1), (k2, x2) in zip(end["sources"], snap["sources"]):
        assert k1 == k2
        for a, b in zip(x1, x2):
            np.testing.assert_array_equal(a, b)
    for d1, d2 in zip(end["dist"], snap["dist"]):
        assert (d1 is None) == (d2 is None)
        if d1 is not None:
            for kk in d2:
                np.testing.assert_array_equal(d1[kk], d2[kk])
    # exact across the boundary: stopping at the freeze changes nothing
    np.testing.assert_allclose(end["theta"], ref["theta"], atol=1e-6)
    np.testing.assert_allclose(np.stack(end["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-6, atol=1e-6)


def test_swap_parity_continues_across_the_freeze():
    """n_rounds 1: one pilot sweep (parity 0), then production must start with parity 1 (DEO alternation kept)."""
    t = _linear_grid_target(tag="lin_nrpt_parity")
    st = nr.run_nrpt(t, _small_settings(n_rounds=1, n_production=4), init_theta=t["truth"]["mean"], verbose=0,
                     progress=False)
    assert st["parity0"] == 1 and len(st["betas"]) >= 3
    a0, a1 = st["prod"]["swap"][0], st["prod"]["swap"][1]
    assert np.isnan(a0[0]) and np.isfinite(a0[1])                    # odd pairs first
    assert np.isfinite(a1[0]) and np.isnan(a1[1])


def test_tau_estimators_on_ar1_known_answers():
    """AR(1) x_t = phi x_{t-1} + sqrt(1 - phi^2) e_t: integrated time (1 + phi) / (1 - phi), i.e. tau = that / 2 in
    this convention (an uncorrelated chain has 1/2). Batch means and Tukey-Hanning (nonreversible-valid) and Geyer."""
    from spased.dev.smc_mutation import tau_geyer_ims, tau_tukey_hanning
    rng = np.random.default_rng(11)
    n = 200_000
    for phi in (0.0, 0.8):
        e = rng.standard_normal(n)
        x = np.empty(n)
        x[0] = e[0]
        c = np.sqrt(1.0 - phi ** 2)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + c * e[i]
        tau = 0.5 * (1.0 + phi) / (1.0 - phi)
        for est in (nr.tau_batch_means(x), tau_tukey_hanning(x[None, :]), tau_geyer_ims(x[None, :])):
            assert abs(est / tau - 1.0) < 0.25, (phi, est, tau)
    assert np.isnan(nr.tau_batch_means(np.ones(100))) and np.isnan(nr.tau_batch_means(np.zeros(1)))


def test_exact_stop_and_resume(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_resume")
    s = _small_settings(n_rounds=3, n_production=20)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "nrpt.pkl")
    st = None
    for _ in range(100):
        st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                         stop_after_sweeps=7)
        if st["status"] == "done":
            break
    assert st["status"] == "done"
    np.testing.assert_allclose(st["theta"], ref["theta"], atol=1e-6)
    np.testing.assert_allclose(np.stack(st["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(np.stack(st["prod"]["origin"]), np.stack(ref["prod"]["origin"]))
    np.testing.assert_array_equal(np.stack(st["prod"]["birth"]), np.stack(ref["prod"]["birth"]))
    assert [w["round"] for w in st["warm"]] == [w["round"] for w in ref["warm"]]
    with pytest.raises(ValueError):
        nr.NRPTSettings(kind="x")


def test_resume_may_change_the_storage_settings_only(tmp_path):
    """keep_every / snapshot_every may change on resume (user 2026-11-25): the sampling is unchanged, the cold states
    carry their production sweeps (back-filled for older checkpoints), the change is logged; other settings refused."""
    t = _linear_grid_target(tag="lin_nrpt_keep")
    s = _small_settings(n_rounds=3, n_production=40, keep_every=10)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "nrpt.pkl")
    kw = dict(init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    st = None
    for _ in range(100):                                            # into production under keep_every 10
        st = nr.run_nrpt(t, s, stop_after_sweeps=7, **kw)
        if st["prod"] is not None and len(st["prod"]["V"]) >= 12:
            break
    n_before = len(st["prod"]["V"])
    old = nr.load_checkpoint(ck)                                    # a checkpoint from before the sweep record
    old["prod"].pop("cold_sweep")
    nr._save(ck, old)
    with pytest.raises(SMCStop, match="settings or version differ"):
        nr.run_nrpt(t, _small_settings(n_rounds=3, n_production=40, keep_every=10, seed=4), **kw)
    s2 = _small_settings(n_rounds=3, n_production=40, keep_every=1, snapshot_every=8)
    end = nr.run_nrpt(t, s2, **kw)
    assert end["status"] == "done"
    np.testing.assert_allclose(np.stack(end["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-6, atol=1e-6)
    expect = [j for j in range(n_before) if j % 10 == 0] + list(range(n_before, 40))
    assert end["prod"]["cold_sweep"] == expect
    assert len(end["prod"]["cold"]) == len(expect)
    assert end["settings"]["keep_every"] == 1 and end["settings"]["snapshot_every"] == 8
    assert {c["setting"] for c in end["recording_changes"]} == {"keep_every", "snapshot_every"}
    assert all(c["production_sweep"] == n_before for c in end["recording_changes"])


def test_resume_refuses_a_different_target(tmp_path):
    """A resumed run must use the posterior it was started with (2026-11-24/25). Combined fingerprint only: a
    different one is accepted when V at the checkpoint's states recomputes the same (a rebuilt [S0] target), refused
    when V differs. Per-part records: a different preconditioner part is ignored, any other part refused. A
    checkpoint without the record adopts the resuming target."""
    import jax.numpy as jnp
    t = _linear_grid_target(tag="lin_nrpt_fp")
    t["fingerprint"] = "A"
    s = _small_settings(n_rounds=3, n_production=20)
    ck = str(tmp_path / "nrpt.pkl")
    kw = dict(init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False, stop_after_sweeps=5)
    st = nr.run_nrpt(t, s, **kw)
    assert st["target_fingerprint"] == "A" and st["target_parts"] is None
    st = nr.run_nrpt(dict(t, fingerprint="B", _nrpt_compiled={}), s, **kw)   # same V: a rebuilt target
    assert st["target_fingerprint"] == "A"
    V0 = t["V_theta"]
    t_other = dict(t, fingerprint="C", V_theta=lambda x: V0(x) + 5.0 * jnp.sum(x), _nrpt_compiled={})
    with pytest.raises(SMCStop, match="target differs"):
        nr.run_nrpt(t_other, s, **kw)
    old = nr.load_checkpoint(ck)                                    # a checkpoint from before the record
    old.pop("target_fingerprint")
    nr._save(ck, old)
    st = nr.run_nrpt(dict(t, fingerprint="B", _nrpt_compiled={}), s, **kw)
    assert st["target_fingerprint"] == "B"
    # per-part records (scene targets from 2026-11-25)
    parts = {"model": "m", "observations": "o", "preconditioners": "p1"}
    ck2 = str(tmp_path / "nrpt_parts.pkl")
    kw2 = dict(kw, checkpoint_path=ck2)
    st = nr.run_nrpt(dict(t, fingerprint_parts=parts, _nrpt_compiled={}), s, **kw2)
    assert st["target_parts"] == parts
    nr.run_nrpt(dict(t, fingerprint="B", fingerprint_parts=dict(parts, preconditioners="p2"), _nrpt_compiled={}),
                s, **kw2)
    with pytest.raises(SMCStop, match=r"\['model'\]"):
        nr.run_nrpt(dict(t, fingerprint_parts=dict(parts, model="m2"), _nrpt_compiled={}), s, **kw2)


def test_metric_slots_per_rung_and_bands():
    slot_of, slot_rung = nr._assign_slots(6, None)
    assert slot_of.tolist() == [-1, 0, 1, 2, 3, 4] and slot_rung.tolist() == [1, 2, 3, 4, 5]
    slot_of, slot_rung = nr._assign_slots(8, 3)                      # rungs 1..7 in 3 adjacent groups
    assert slot_of.tolist() == [-1, 0, 0, 0, 1, 1, 2, 2]
    assert all(slot_of[r] == j for j, r in enumerate(slot_rung))     # each slot built at one of its own rungs
    assert nr._assign_slots(4, 10)[0].tolist() == [-1, 0, 1, 2]       # more bands than rungs: one per rung


def test_banded_metrics_run_and_resume_consistently(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_bands")
    s = _small_settings(n_rounds=3, n_production=20, metric_bands=2)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    assert ref["status"] == "done" and len(ref["sources"]) == min(2, len(ref["betas"]) - 1)
    ck = str(tmp_path / "nrpt_bands.pkl")
    st = None
    for _ in range(100):
        st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                         stop_after_sweeps=7)
        if st["status"] == "done":
            break
    np.testing.assert_allclose(st["theta"], ref["theta"], atol=1e-6)


def test_rungs_per_band_settings():
    s = nr.NRPTSettings(rungs_per_band=3)
    assert s.bands(11) == 4 and s.bands(4) == 1                     # ceil(10 / 3), ceil(3 / 3)
    assert nr.NRPTSettings().bands(11) is None
    with pytest.raises(ValueError):
        nr.NRPTSettings(rungs_per_band=3, metric_bands=4)


def test_dual_averaging_settings():
    with pytest.raises(ValueError):
        nr.NRPTSettings(step_rule="dual_averaging")                 # no default target: the user's choice
    with pytest.raises(ValueError):
        nr.NRPTSettings(target_accept=0.9)                          # a target only with dual averaging
    with pytest.raises(ValueError):
        nr.NRPTSettings(step_rule="x")
    assert nr.NRPTSettings(step_rule="dual_averaging", target_accept=0.9).dual_averaging


def test_dual_averaging_keeps_the_pilot_L_distribution_and_freezes_eps(tmp_path):
    """Stage 2 (review 2026-11-23): DA calibrates eps only; L keeps the last pilot's distribution (values and
    probabilities); the full last round runs, then ladder / metrics / steps freeze; production eps per rung is the
    averaged iterate; production acceptance probability near the target on a Gaussian (test tolerance 0.1)."""
    t = _linear_grid_target(tag="lin_nrpt_da")
    s = _small_settings(n_rounds=7, n_production=200, step_rule="dual_averaging", target_accept=0.9)
    ck = str(tmp_path / "da.pkl")
    n_pilot_end = sum(2 ** r for r in range(1, 7)) + 2 ** 7 // 2   # rounds 1-6 in full + round 7's pilot half
    mid = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                      stop_after_sweeps=n_pilot_end)
    assert mid["round"] == 7 and mid["sweep"] == 2 ** 7 // 2 and mid["da"] is not None and mid["da"]["m"] == 0
    pilot_dist = [None if d_ is None else {kk: np.array(v, copy=True) for kk, v in d_.items()}
                  for d_ in nr.load_checkpoint(ck)["dist"]]
    st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    assert st["status"] == "done" and len(st["prod"]["V"]) == 200
    last = st["rounds"][-1]
    assert last["frozen"] and not last["pilot_only"] and last["sweeps"] == 2 ** 7 and last["da_steps"] == 2 ** 6
    for k in range(1, len(st["betas"])):
        d1, d0 = st["dist"][k], pilot_dist[k]
        np.testing.assert_array_equal(d1["L"], d0["L"])
        np.testing.assert_array_equal(d1["p"], d0["p"])
        np.testing.assert_allclose(d1["eps"], last["da_eps"][k], rtol=1e-12)
    rep = nr.nrpt_report(st, t, verbose=False)
    assert abs(np.nanmedian(rep["acc_prob"][1:]) - 0.9) < 0.1, rep["acc_prob"]
    cold = np.stack(st["prod"]["cold"]).astype(np.float64)
    z = (cold.mean(0) - t["truth"]["mean"]) / t["truth"]["sd"]
    assert np.all(np.abs(z) < 0.5), z


def test_dual_averaging_exact_stop_and_resume(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_da_resume")
    s = _small_settings(n_rounds=4, n_production=20, step_rule="dual_averaging", target_accept=0.85)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "da_resume.pkl")
    st = None
    for _ in range(100):
        st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                         stop_after_sweeps=5)
        if st["status"] == "done":
            break
    assert st["status"] == "done"
    np.testing.assert_allclose(st["theta"], ref["theta"], atol=1e-6)
    np.testing.assert_allclose(np.stack(st["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-6, atol=1e-6)


def test_transition_target_is_the_analytic_mixture():
    """The stage-2 transition target: V(theta) minus the analytic beta = 1 mixture log density is one constant at
    points from both components (float32 V: tolerance relative to |V|); the s classifier labels them correctly;
    occupancy_at(1) = p2 and the transition lies near the cold end."""
    from scipy.stats import multivariate_normal
    import jax
    import jax.numpy as jnp
    from nrpt_targets import transition_target, component_two
    t = transition_target(p2=0.3)
    tr = t["truth"]
    rng = np.random.default_rng(0)
    X = np.concatenate([rng.multivariate_normal(m, C, size=20)
                        for m, C in zip(tr["component_means"], tr["component_covs"])])
    lab = np.repeat([0, 1], 20)
    Vx = np.asarray(jax.vmap(t["V_theta"])(jnp.asarray(X, jnp.float32)), np.float64)
    logp = np.array([np.logaddexp(*[np.log(w) + multivariate_normal(m, C).logpdf(x) for w, m, C in
                                    zip([1 - tr["p2"], tr["p2"]], tr["component_means"], tr["component_covs"])])
                     for x in X])
    diff = Vx - logp
    assert np.ptp(diff) < 1e-5 * np.abs(Vx).max() + 1e-2, (np.ptp(diff), np.abs(Vx).max())
    assert np.array_equal(component_two(X, tr), lab == 1)
    assert abs(tr["occupancy_at"](1.0) - 0.3) < 1e-9
    occ = [tr["occupancy_at"](b) for b in (0.25, 0.5, 0.75, 1.0)]
    assert np.all(np.diff(occ) > 0) and occ[1] < 0.5 * occ[-1], occ   # rises steeply toward the cold end


def _typed_ladder(T=2000, N=12, p=0.8, seed=5):
    """A ladder with a known front: replicas 0-5 (type H) may sit only at rungs <= 7, replicas 6-11 (type C) only at
    rungs >= 4; a DEO swap is accepted with probability p if both replicas stay allowed, else 0. No replica can cross
    the band [3, 8] (H never reaches 8, C never reaches 3), while the pairs inside it still swap often."""
    rng = np.random.default_rng(seed)
    typ = np.array([0] * 6 + [1] * 6)
    lo, hi = np.array([0, 4]), np.array([7, N - 1])
    rep = np.arange(N)
    reps, swaps = [], []
    for t in range(T):
        a = np.full(N - 1, np.nan)
        for k in range(t % 2, N - 1, 2):
            i, j = rep[k], rep[k + 1]                                   # i moves up to k + 1, j down to k
            ok = lo[typ[i]] <= k + 1 <= hi[typ[i]] and lo[typ[j]] <= k <= hi[typ[j]]
            a[k] = p if ok else 0.0
            if rng.uniform() < a[k]:
                rep[k], rep[k + 1] = j, i
        reps.append(rep.copy())
        swaps.append(a)
    return np.stack(reps), np.stack(swaps), typ


def test_ladder_split_finds_a_known_front_and_its_lineages():
    rep, swap, typ = _typed_ladder()
    out = nr.ladder_split(rep, swap, n_null=4, seed=1)
    top = out["bands"][0]
    assert (top["a"], top["b"]) == (3, 8), out["bands"][:3]
    assert top["p0"] < 1e-6 and out["null"][3, 8] > 10
    assert top["p_rel"] < 1e-6 and 0.1 < out["baseline"][5] < 3.0        # elsewhere transport ~ the null
    assert out["obs"][4, 8] > 0 and out["obs"][3, 7] > 0                # the immediate sub-bands are traversed
    by_rung, by_rep = nr.lineage_sides(rep, 3, 8)
    seen = by_rep[-1] != 0
    assert seen.sum() >= 10
    np.testing.assert_array_equal(by_rep[-1][seen], np.where(typ[seen] == 0, -1, 1))
    assert by_rung.shape == rep.shape


def test_ladder_split_null_traverses_an_unblocked_ladder():
    rng = np.random.default_rng(2)
    T, N = 1500, 8
    rep, reps, swaps = np.arange(N), [], []
    for t in range(T):
        a = np.full(N - 1, np.nan)
        for k in range(t % 2, N - 1, 2):
            a[k] = 0.7
            if rng.uniform() < 0.7:
                rep[[k, k + 1]] = rep[[k + 1, k]]
        reps.append(rep.copy())
        swaps.append(a)
    out = nr.ladder_split(np.stack(reps), np.stack(swaps), n_null=4, seed=1)
    assert out["obs"][0, N - 1] > 0                                    # the whole ladder is traversed
    assert all(b["p0"] > 1e-3 and b["p_rel"] > 1e-3 for b in out["bands"])   # no front


def test_fixed_beta_chains_use_the_frozen_kernel_and_resume_exactly(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_fixed")
    tr = t["truth"]
    st = nr.run_nrpt(t, _small_settings(n_production=50), init_theta=tr["mean"], verbose=0, progress=False)
    N = len(st["betas"])
    rungs = np.full(8, N - 1)
    th0 = np.repeat(st["theta"][-1:], 8, axis=0)
    ref = nr.run_fixed_beta(t, st, rungs, th0, 300, seed=4, verbose=0, progress=False)
    assert ref["status"] == "done" and np.stack(ref["rec"]["V"]).shape == (300, 8)
    X = np.stack(ref["rec"]["S"])                                       # summaries of the chains
    assert X.shape[:2] == (300, 8)
    assert np.mean(np.stack(ref["rec"]["accp"])) > 0.3                 # the frozen cold kernel moves
    # the recorded V is the target's V of the recorded states
    import jax
    import jax.numpy as jnp
    Vf = jax.jit(jax.vmap(t["V_theta"]))
    np.testing.assert_allclose(np.asarray(Vf(jnp.asarray(ref["theta"]))), ref["V"], rtol=1e-5, atol=1e-4)
    ck = str(tmp_path / "fixed.pkl")
    for _ in range(100):                                                # stop / resume every 37 sweeps
        part = nr.run_fixed_beta(t, st, rungs, th0, 300, seed=4, checkpoint_path=ck, verbose=0, progress=False,
                                 stop_after_sweeps=37)
        if part["status"] == "done":
            break
    assert part["status"] == "done" and part["sweep"] == 300
    end = nr.run_fixed_beta(t, st, rungs, th0, 300, seed=4, checkpoint_path=ck, verbose=0, progress=False)
    np.testing.assert_allclose(end["theta"], ref["theta"], atol=1e-6)
    # extendable (user 2026-12-11): the finished 300-sweep record asked for 360 continues and equals a 360-sweep run
    ref360 = nr.run_fixed_beta(t, st, rungs, th0, 360, seed=4, verbose=0, progress=False)
    np.testing.assert_allclose(np.stack(ref360["rec"]["V"])[:300], np.stack(ref["rec"]["V"]), rtol=1e-5, atol=1e-4)
    ext = nr.run_fixed_beta(t, st, rungs, th0, 360, seed=4, checkpoint_path=ck, verbose=0, progress=False)
    assert ext["status"] == "done" and ext["sweep"] == 360 and len(ext["rec"]["V"]) == 360
    assert ext["length_changes"] == [{"old": 300, "new": 360, "sweep": 300}]
    np.testing.assert_allclose(ext["theta"], ref360["theta"], atol=1e-6)
    same = nr.run_fixed_beta(t, st, rungs, th0, 360, seed=4, checkpoint_path=ck, verbose=0, progress=False)
    assert same["sweep"] == 360 and len(same["rec"]["V"]) == 360     # asked again: nothing more runs
    with pytest.raises(ValueError):                                     # below the sweeps done
        nr.run_fixed_beta(t, st, rungs, th0, 200, seed=4, checkpoint_path=ck, verbose=0, progress=False)
    with pytest.raises(Exception):                                      # another seed: another record
        nr.run_fixed_beta(t, st, rungs, th0, 360, seed=5, checkpoint_path=ck, verbose=0, progress=False)


def test_rebuilt_rung_kernel_plumbing_and_pilot(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_rebuilt")
    tr = t["truth"]
    st = nr.run_nrpt(t, _small_settings(n_production=200, keep_every=2), init_theta=tr["mean"], verbose=0,
                     progress=False)
    N = len(st["betas"])
    C = 8
    rungs = np.full(C, N - 1)
    th0 = np.repeat(st["theta"][-1:], C, axis=0)
    # the frozen cold slot and step distribution passed as a "rebuilt" kernel reproduce the frozen arm exactly
    slot = int(st["slot_of"][N - 1])
    assert int(st["slot_rung"][slot]) == N - 1                      # one slot per rung (metric_bands None)
    own = {"rung": N - 1, "beta": float(st["betas"][-1]), "build_rung": int(st["slot_rung"][slot]),
           "source": st["sources"][slot], "dist": st["dist"][N - 1]}
    own["digest"] = nr._kernel_digest(own)
    ref = nr.run_fixed_beta(t, st, rungs, th0, 40, seed=2, verbose=0, progress=False)
    via = nr.run_fixed_beta(t, st, rungs, th0, 40, seed=2, verbose=0, progress=False, kernel=own)
    # the same chains up to float32 rounding (observed 6e-7 after 40 sweeps): the metric is rebuilt from the same
    # float64 moments, but the device is not bitwise reproducible (the resume test above also allows 1e-6) and the
    # slot stack has another shape. A flipped accept / reject would show as a difference of order the step: a failure.
    np.testing.assert_allclose(via["theta"], ref["theta"], rtol=0, atol=1e-5)
    np.testing.assert_array_equal(np.stack(via["rec"]["L"]), np.stack(ref["rec"]["L"]))   # same (eps, L) draws
    assert all(len(ref["rec"][k]) == 40 for k in ("cap", "eps", "L", "ntr"))
    # a rebuilt kernel: metric from the production cold states, pilot under the run's rules (default length)
    cold = np.stack(st["prod"]["cold"]).astype(np.float64)
    kr = nr.rebuild_rung_kernel(t, st, N - 1, cold, th0, seed=1, verbose=0, progress=False)
    assert kr["n_pilot"] == 2 ** 5 // 2 and len(kr["pilot"]["eps"]) == kr["n_pilot"]
    assert np.all(kr["pilot"]["eps"] <= kr["eps_max"]) and np.all(kr["pilot"]["L"] <= kr["L_max"])
    assert kr["eps_max"] == st["eps_max"][N - 1] and kr["L_max"] == st["L_max"][N - 1]
    assert kr["build_rung"] == int(st["slot_rung"][slot])             # built where the run built the slot
    np.testing.assert_allclose(np.sum(kr["dist"]["p"]), 1.0)
    c, Ca = kr["source"][1]
    np.testing.assert_allclose(c, cold.mean(0), rtol=1e-10, atol=1e-12)
    kr2 = nr.rebuild_rung_kernel(t, st, N - 1, cold, th0, seed=1, verbose=0, progress=False)
    # reproducible: the same pilot draws and moments exactly; the kernel's outputs (and so the selection weights) to
    # float32 rounding (the device is not bitwise reproducible; the digest, a hash of the bytes, may differ: the cell
    # saves the kernel once and reloads it)
    for kk in ("eps", "L"):
        np.testing.assert_array_equal(kr2["pilot"][kk], kr["pilot"][kk])
    np.testing.assert_array_equal(kr2["source"][1][1], kr["source"][1][1])
    np.testing.assert_allclose(kr2["pilot"]["dH"], kr["pilot"]["dH"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(kr2["dist"]["p"], kr["dist"]["p"], rtol=1e-3, atol=1e-6)
    run = nr.run_fixed_beta(t, st, rungs, th0, 100, seed=2, verbose=0, progress=False, kernel=kr)
    assert run["status"] == "done" and np.mean(np.stack(run["rec"]["accp"])) > 0.3
    # checkpoints carry the kernel: a different kernel does not resume another's record
    ck = str(tmp_path / "rebuilt.pkl")
    nr.run_fixed_beta(t, st, rungs, th0, 100, seed=2, checkpoint_path=ck, verbose=0, progress=False, kernel=kr,
                      stop_after_sweeps=10)
    with pytest.raises(Exception):
        nr.run_fixed_beta(t, st, rungs, th0, 100, seed=2, checkpoint_path=ck, verbose=0, progress=False)
    with pytest.raises(ValueError):
        nr.run_fixed_beta(t, st, np.full(C, N - 2), th0, 10, verbose=0, progress=False, kernel=kr)


def test_rebuilt_kernel_with_banded_slots_is_built_at_the_slot_beta():
    """Banded metric slots (as in the QSO-mock run: the cold rung's slot built at the band's middle rung): a kernel
    with the run's own slot moments and build rung reproduces the frozen arm; the rebuild uses the slot's build rung."""
    t = _linear_grid_target(tag="lin_nrpt_rebuilt_bands")
    # one band over all rungs: its slot is built at the middle rung, below the cold rung whenever N - 1 >= 3 (a band of
    # two rungs is built at its upper rung, which would be the cold rung itself)
    st = nr.run_nrpt(t, _small_settings(n_rounds=3, n_production=20, metric_bands=1), init_theta=t["truth"]["mean"],
                     verbose=0, progress=False)
    N = len(st["betas"])
    slot = int(st["slot_of"][N - 1])
    b_rung = int(st["slot_rung"][slot])
    assert b_rung != N - 1, "the test needs the cold slot built at another rung"
    C = 8
    rungs = np.full(C, N - 1)
    th0 = np.repeat(st["theta"][-1:], C, axis=0)
    own = {"rung": N - 1, "beta": float(st["betas"][-1]), "build_rung": b_rung, "source": st["sources"][slot],
           "dist": st["dist"][N - 1]}
    own["digest"] = nr._kernel_digest(own)
    ref = nr.run_fixed_beta(t, st, rungs, th0, 30, seed=2, verbose=0, progress=False)
    via = nr.run_fixed_beta(t, st, rungs, th0, 30, seed=2, verbose=0, progress=False, kernel=own)
    np.testing.assert_allclose(via["theta"], ref["theta"], rtol=0, atol=1e-5)   # float32 rounding, as above
    cold = np.stack(st["prod"]["cold"]).astype(np.float64)
    kr = nr.rebuild_rung_kernel(t, st, N - 1, cold, th0, seed=1, verbose=0, progress=False)
    assert kr["build_rung"] == b_rung and kr["build_beta"] == float(st["betas"][b_rung])


def test_lineage_origins_warmup_records_and_snapshots():
    """2026-11-23 recording: every state carries its origin (0 start copy, 1 initial reference draw, 2 rung-0 draw
    during the run) through kernel steps, swaps (a permutation) and respacing; per-sweep warmup records; snapshots at
    round ends, the freeze, every snapshot_every production sweeps and the end."""
    t = _linear_grid_target(tag="lin_nrpt_origin")
    s = _small_settings(n_rounds=3, n_production=12, snapshot_every=4)
    st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    P = st["prod"]
    O = np.stack(P["origin"]).astype(int)
    assert O.shape == (12, len(st["betas"])) and set(np.unique(O)) <= {0, 1, 2}
    # records are taken AFTER the sweep's swaps: rung 0's fresh draw (origin 2) may have been swapped up to rung 1,
    # so rung 0 itself can show any origin; the check is that one sweep = rung 0 reset to 2, then a permutation
    assert np.all(np.any(O == 2, axis=1))                               # the sweep's fresh draw is somewhere
    for i in range(1, len(O)):
        prev = O[i - 1].copy()
        prev[0] = 2
        assert sorted(prev) == sorted(O[i])
    Bt = np.stack(P["birth"])
    assert np.all(Bt[O == 2] >= 0) and np.all(Bt[O != 2] == -1)
    # warmup records: rounds 1-2 in full (2 + 4 sweeps), round 3's pilot half (4 sweeps)
    assert [len(w["V"]) for w in st["warm"]] == [2, 4, 4]
    assert np.stack(st["warm"][0]["S"]).shape[0] == 2
    first = np.asarray(st["warm"][0]["origin"][0], int)
    if st["n_hot_initial"] < len(st["warm"][0]["betas"]) - 1:
        assert np.any(first == 0)                                       # copies of the start at the cold end
    labels = [sn["label"] for sn in st["snaps"]]
    assert labels == ["round 1 end", "round 2 end", "freeze (round 3)", "production sweep 4", "production sweep 8",
                      "production sweep 12"], labels
    assert st["snaps"][-1]["theta"].shape == st["theta"].shape
    prof = nr.origin_profile(st)
    np.testing.assert_allclose(prof.sum(axis=1), 1.0)


def test_swap_carries_per_state_records():
    betas = np.array([0.0, 0.5, 1.0])
    theta = np.arange(6, dtype=np.float32).reshape(3, 2)
    V = np.array([0.0, 10.0, -10.0])                                    # pair (1, 2) at parity 1 always swaps
    rep, org = np.arange(3), np.array([2, 0, 1], np.int8)
    nr._swap(theta, V, rep, betas, 1, np.random.default_rng(0), carry=(org,))
    np.testing.assert_array_equal(rep, [0, 2, 1])
    np.testing.assert_array_equal(org, [2, 1, 0])


# ---------------------------------------------------------------------------------------------------------------------
# the warmup readiness check (todo/nrpt_readiness.md, revised 2026-12-17; spased/dev/readiness.py)
# ---------------------------------------------------------------------------------------------------------------------

def _same_chain(a, b):
    np.testing.assert_array_equal(a["betas"], b["betas"])
    np.testing.assert_allclose(a["theta"], b["theta"], atol=1e-6)
    np.testing.assert_allclose(np.stack(a["prod"]["V"]), np.stack(b["prod"]["V"]), rtol=1e-6, atol=1e-6)


def test_readiness_settings_are_checked():
    with pytest.raises(ValueError):
        nr.NRPTSettings(readiness="maybe")
    with pytest.raises(ValueError):
        nr.NRPTSettings(readiness="diagnostic", step_rule="dual_averaging", target_accept=0.9)
    with pytest.raises(ValueError):
        nr.NRPTSettings(readiness="active", readiness_sigma=0.0)
    s = nr.NRPTSettings(readiness="active", readiness_extra_sweeps=8)
    assert s.readiness_sigma == 3.0 and s.readiness_warn_sigma == 2.0 and not s.readiness_accept   # user 2026-12-17


def test_readiness_diagnostic_records_the_tests_and_changes_nothing():
    t = _linear_grid_target(tag="lin_nrpt_ready_diag")
    s_off = _small_settings(n_rounds=5, n_production=20)
    s_diag = _small_settings(n_rounds=5, n_production=20, readiness="diagnostic")
    off = nr.run_nrpt(t, s_off, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    diag = nr.run_nrpt(t, s_diag, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    assert diag["status"] == "done"
    _same_chain(off, diag)
    rec = diag["readiness"]
    assert len(rec) == 1 and rec[0]["W"] == 16 and rec[0]["decision"] in ("ready", "drift", "mismatch", "invalid")
    assert rec[0]["build"] in rec[0]["band"] and len(diag["betas"]) - 1 in rec[0]["band"]
    assert 0.0 <= rec[0]["trend"]["p_overall"] <= 1.0 and 0.0 <= rec[0]["centre"]["p"] <= 1.0
    assert np.isfinite(rec[0]["T"]["d_mean"])                         # the seven scores kept as diagnostics
    assert "readiness" not in off


def test_readiness_active_that_never_acts_freezes_as_before():
    t = _linear_grid_target(tag="lin_nrpt_ready_pass")
    s_off = _small_settings(n_rounds=5, n_production=20)
    s_act = _small_settings(n_rounds=5, n_production=20, readiness="active", readiness_sigma=1e9)
    off = nr.run_nrpt(t, s_off, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    act = nr.run_nrpt(t, s_act, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    assert act["status"] == "done" and act["readiness"][-1]["decision"] == "ready"
    _same_chain(off, act)                                              # a passing look adds no sweep


def test_readiness_failing_look_rebuilds_spends_the_budget_and_resumes(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_ready_drift")
    kw = dict(n_rounds=4, n_production=8, readiness="active", readiness_sigma=1e-9)   # every look fails
    n_pil = 2 ** 4 // 2
    ck = str(tmp_path / "ready.pkl")
    st = nr.run_nrpt(t, _small_settings(readiness_extra_sweeps=n_pil, **kw), init_theta=t["truth"]["mean"],
                     checkpoint_path=ck, verbose=0, progress=False)
    assert st["status"] == "warmup unresolved" and st["prod"] is None
    rec = st["readiness"]
    assert all(r_["decision"] in ("drift", "mismatch") for r_ in rec) and [r_["attempt"] for r_ in rec] == [0, 1]
    assert rec[0]["rebuilt_from"] in ("late half", "window") and "rebuilt_from" not in rec[1]
    assert st["readiness_extra_used"] == n_pil and st["readiness_pending"] in ("drift", "mismatch")
    assert [w["attempt"] for w in st["warm"]][-2:] == [0, 1]
    assert st["rounds"][-1]["readiness_attempt"] == 0 and st["rounds"][-1]["pilot_only"]
    assert len(st["betas"]) == len(st["rounds"][-1]["betas"])         # the ladder is kept
    # the same budget: nothing to continue
    st2 = nr.run_nrpt(t, _small_settings(readiness_extra_sweeps=n_pil, **kw), init_theta=t["truth"]["mean"],
                      checkpoint_path=ck, verbose=0, progress=False)
    assert st2["status"] == "warmup unresolved" and len(st2["readiness"]) == 2
    # a larger budget continues the pending rebuild: one more recalibration pilot and look
    st3 = nr.run_nrpt(t, _small_settings(readiness_extra_sweeps=2 * n_pil, **kw), init_theta=t["truth"]["mean"],
                      checkpoint_path=ck, verbose=0, progress=False)
    assert st3["status"] == "warmup unresolved" and len(st3["readiness"]) == 3
    assert st3["readiness_extra_used"] == 2 * n_pil
    assert any(c.get("setting") == "readiness_extra_sweeps" for c in st3["length_changes"])
    # the user continues anyway: freeze and production, with the warnings kept
    st4 = nr.run_nrpt(t, _small_settings(readiness_extra_sweeps=2 * n_pil, readiness_accept=True, **kw),
                      init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    assert st4["status"] == "done" and len(st4["prod"]["V"]) == 8
    assert st4["readiness_warning"][0].startswith("accepted by the user")


def test_readiness_recalibration_stops_and_resumes_exactly(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_ready_resume")
    s = _small_settings(n_rounds=4, n_production=8, readiness="active", readiness_sigma=1e-9,
                        readiness_extra_sweeps=2 ** 4 // 2)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "ready_resume.pkl")
    st = None
    for _ in range(100):
        st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                         stop_after_sweeps=3)
        if st["status"] != "stopped":
            break
    assert st["status"] == ref["status"] == "warmup unresolved"
    np.testing.assert_allclose(st["theta"], ref["theta"], atol=1e-6)
    for a, b in zip(st["readiness"], ref["readiness"]):
        assert a["decision"] == b["decision"]
        np.testing.assert_allclose(a["trend"]["p_overall"], b["trend"]["p_overall"], rtol=1e-5)
        np.testing.assert_allclose(a["centre"]["D2"], b["centre"]["D2"], rtol=1e-5)


def test_checkpoint_without_the_readiness_settings_resumes(tmp_path):
    t = _linear_grid_target(tag="lin_nrpt_ready_old")
    s = _small_settings(n_rounds=3, n_production=10)
    ck = str(tmp_path / "old.pkl")
    st = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    for k in ("readiness", "readiness_sigma", "readiness_warn_sigma", "readiness_accept", "readiness_extra_sweeps"):
        st["settings"].pop(k)                                         # as written before 2026-12-17
    nr._save(ck, st)
    more = nr.run_nrpt(t, _small_settings(n_rounds=3, n_production=14), init_theta=t["truth"]["mean"],
                       checkpoint_path=ck, verbose=0, progress=False)
    assert more["status"] == "done" and len(more["prod"]["V"]) == 14


def test_rebuilt_kernel_from_given_moments_equals_the_one_from_states():
    """rebuild_rung_kernel(moments=(c, C_a)) (2026-12-17, for X9: the moments from a fixed-beta run's summaries): the
    same source as from the states those moments describe, the same pilot draws, and a runnable kernel."""
    t = _linear_grid_target(tag="lin_nrpt_rebuilt_mom")
    st = nr.run_nrpt(t, _small_settings(n_production=100, keep_every=2), init_theta=t["truth"]["mean"], verbose=0,
                     progress=False)
    N = len(st["betas"])
    th0 = np.repeat(st["theta"][-1:], 8, axis=0)
    cold = np.stack(st["prod"]["cold"]).astype(np.float64)
    k_s = nr.rebuild_rung_kernel(t, st, N - 1, cold, th0, seed=1, verbose=0, progress=False)
    c, Ca = k_s["source"][1]
    k_m = nr.rebuild_rung_kernel(t, st, N - 1, None, th0, seed=1, verbose=0, progress=False, moments=(c, Ca))
    np.testing.assert_array_equal(k_m["source"][1][0], c)
    np.testing.assert_allclose(k_m["source"][1][1], Ca, rtol=1e-12)
    for kk in ("eps", "L"):
        np.testing.assert_array_equal(k_m["pilot"][kk], k_s["pilot"][kk])
    assert k_m["n_states"] is None and k_s["n_states"] == len(cold)
    run = nr.run_fixed_beta(t, st, np.full(8, N - 1), th0, 30, seed=2, verbose=0, progress=False, kernel=k_m)
    assert run["status"] == "done"
    with pytest.raises(ValueError):
        nr.rebuild_rung_kernel(t, st, N - 1, cold, th0, verbose=0, progress=False, moments=(c, Ca))


def test_tau_profile_on_ar1_and_a_random_walk():
    rng = np.random.default_rng(12)
    n, C, phi = 8192, 8, 0.8
    e = rng.standard_normal((C, n))
    x = np.empty((C, n))
    x[:, 0] = e[:, 0]
    for i in range(1, n):
        x[:, i] = phi * x[:, i - 1] + np.sqrt(1 - phi ** 2) * e[:, i]
    pr = nr.tau_profile(x)
    assert pr["resolved"] and abs(pr["tau"][-1] / (0.5 * (1 + phi) / (1 - phi)) - 1) < 0.35, pr
    rw = np.cumsum(rng.standard_normal((C, 4096)), axis=1)         # no finite correlation time
    pr = nr.tau_profile(rw)
    assert not pr["resolved"] and pr["tau"][-1] > pr["tau"][0]


def test_tau_resolved_on_the_x8_profiles():
    """Review 2026-12-17: the quasar's fixed-beta profiles ([X8]) still rise; the one-doubling rule called X2's
    56.7 -> 85.5 (4 batches) resolved. Both must be unresolved; a plateau is resolved."""
    b = [128, 64, 32, 16, 8, 4]                                       # batches per chain at b = 16 ... 512 (2,048 sweeps)
    assert not nr.tau_resolved([5.0, 9.0, 16.7, 31.4, 58.7, 111.6], b)        # X1
    assert not nr.tau_resolved([5.8, 10.7, 19.1, 33.5, 56.7, 85.5], b)        # X2
    assert nr.tau_resolved([2.45, 3.36, 4.0, 4.29, 4.27, 4.64], b)            # an AR(1) plateau
    assert not nr.tau_resolved([4.0, 4.2], [8, 4])                            # too short to judge


def test_early_rounds_have_a_minimum_length_and_old_checkpoints_keep_theirs(tmp_path):
    """Rounds of 2 and 4 sweeps resized the ladder from one or two swaps per pair (2026-12-22)."""
    s = _small_settings(n_rounds=6, min_round_sweeps=32)
    assert [s.round_sweeps(r) for r in range(1, 7)] == [32, 32, 32, 32, 32, 64]
    assert [dataclasses.replace(s, min_round_sweeps=2).round_sweeps(r) for r in range(1, 7)] == [2, 4, 8, 16, 32, 64]
    t = _linear_grid_target(tag="lin_min_round")
    st = nr.run_nrpt(t, _small_settings(n_rounds=3, n_production=20, min_round_sweeps=8), init_theta=t["truth"]["mean"],
                     verbose=0, progress=False)
    assert [r["sweeps"] for r in st["rounds"]] == [8, 8, 4]             # the last round: its pilot half only
    # a checkpoint from before the setting resumes as the chain it was
    old = _small_settings(n_rounds=3, n_production=20, min_round_sweeps=2)
    full = nr.run_nrpt(t, old, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    p = str(tmp_path / "old.pkl")
    nr.run_nrpt(t, dataclasses.replace(old, n_production=10), init_theta=t["truth"]["mean"], checkpoint_path=p, verbose=0,
                progress=False)
    ck = nr.load_checkpoint(p)
    del ck["settings"]["min_round_sweeps"]
    nr._save(p, ck)
    assert nr._run_settings(ck).min_round_sweeps == 2
    again = nr.run_nrpt(t, old, init_theta=t["truth"]["mean"], checkpoint_path=p, verbose=0, progress=False)
    np.testing.assert_array_equal(again["theta"], full["theta"])


def test_several_metrics_per_slot_keep_the_answer_and_resume_exactly(tmp_path):
    """n_metrics = 3 (2026-12-23): the known answer, metrics that really differ and are really used, exact stop and resume."""
    t = _linear_grid_target(tag="lin_nrpt_metrics")
    s = _small_settings(n_rounds=7, n_production=1500, n_metrics=3, rungs_per_band=2)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    n = len(ref["slot_rung"])
    assert len(ref["sources"]) == 3 * n and ref["rounds"][-2]["metrics_from_groups"] > 0
    cov = [src[1][1] for src in ref["sources"]]
    assert any(not np.allclose(cov[j], cov[n + j]) for j in range(n))
    X = np.stack(ref["prod"]["cold"])[::1]
    z = (X.mean(0) - t["truth"]["mean"]) / t["truth"]["sd"]
    assert np.max(np.abs(z)) < 0.35 and np.all(np.abs(X.std(0) / t["truth"]["sd"] - 1) < 0.3)
    short = _small_settings(n_rounds=3, n_production=20, n_metrics=3, rungs_per_band=2)
    one = nr.run_nrpt(t, short, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    st, ck = None, str(tmp_path / "nrpt.pkl")
    for _ in range(100):
        st = nr.run_nrpt(t, short, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False, stop_after_sweeps=7)
        if st["status"] == "done":
            break
    np.testing.assert_allclose(np.stack(st["prod"]["V"]), np.stack(one["prod"]["V"]), rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError, match="several metrics"):
        nr.run_fixed_beta(t, one, np.array([1]), one["theta"][1:2], 2)
