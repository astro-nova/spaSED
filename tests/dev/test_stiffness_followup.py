"""Follow-up review. From the repository root run python -m pytest -q /path/to/test_stiffness_followup.py --tb=short."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

root = Path.cwd()
sys.path[:0] = [str(root / p) for p in (".", "tests/dev", "tests", "scripts/stiffness", "tests/mock_galaxy")]
from spased.dev import nrpt_physical as nr, step_calibration as sc

def test_multibatch_screen(tmp_path, monkeypatch):
    import spased.fitting
    import calibration_screen as screen, cascade_replay
    from spased.dev import smc_mutation as sm
    from nrpt_targets import funnel_target
    t = funnel_target(n=3)
    x = t['truth']['reference_draws'](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    s = nr.NRPTSettings(n_rounds=5, n_chains_initial=5, n_reference=256, n_production=256,
                        keep_every=1, batch_size=16, max_collisions=100, seed=4)
    st = nr.run_nrpt(t, s, init_theta=x, verbose=0, progress=False, checkpoint_path=str(tmp_path/'toy.pkl'))
    assert st['status'] == 'done'
    monkeypatch.setattr(screen, "HERE", tmp_path)
    monkeypatch.setattr(cascade_replay, "RUNS", {'A': ('toy.pkl', '.', None)})
    model = SimpleNamespace(components=None, spatial_priors=None, set_parameters=lambda x: None)
    monkeypatch.setattr(spased.fitting, "load_result", lambda *a: SimpleNamespace(model=model, observations=None, best_start=x))
    monkeypatch.setattr(sm, 'scene_target', lambda *a, **k: t)
    monkeypatch.setattr(sys, "argv", ['calibration_screen.py'])
    try:
        screen.main()
    except SystemExit as e:
        assert e.code in (0, 1)  # either scientific verdict is allowed here
    assert (tmp_path / 'calibration_screen.pkl').exists()


def test_paired_retry_replay_and_resume(tmp_path, monkeypatch):
    import pickle
    import calibration_screen as screen
    saved = _screen(tmp_path, monkeypatch, ["A"], ["--max-runaway", "0.05"])
    source = tmp_path / 'calibration_screen.pkl'
    original = source.read_bytes()
    assert "replay_retry" not in pickle.loads(original)["args"]
    assert saved[0]["n_val"] == 129 and saved[-1]["verdict"] == "unresolved"
    monkeypatch.setattr(sys, "argv", ['calibration_screen.py', '--replay-retry'])
    monkeypatch.setattr(sc, "calibrate", lambda *a: pytest.fail("recalibrated"))
    screen.main()
    assert source.read_bytes() == original
    replay = (tmp_path / "calibration_retry.pkl").read_bytes()
    records = pickle.loads(replay)["records"]
    assert len(records) == len(saved) == 3
    for block in saved:
        row = records[block["run"], block["block"]]
        np.testing.assert_array_equal(row["val_idx"], block["val_idx"])
        arms = row["arms"]
        # Later blocks can have fewer distinct states than requested. No batch padding should survive.
        for arm in arms.values():
            assert arm["accepted"].shape == (block["n_val"],)
        u, c, d = arms["uncapped"], arms["capped"], arms["retry"]
        info = d["diagnostics"]
        np.testing.assert_array_equal(info["elig"], ~u["accepted"] & c["changed"])
        np.testing.assert_array_equal(d["accepted"], u["accepted"] | info["take"])
        np.testing.assert_array_equal(d["runaway"], u["runaway"] & ~info["take"])
        assert d["L"].sum() == u["L"].sum() + d["cost"]["actual"]
        assert d["movement"] >= 0
        fixed, ad = arms["fixed"], arms["adaptive"]
        np.testing.assert_array_equal(ad["L"], fixed["L"])
        assert np.unique(ad["L"]).size == 1 and ad["L"][0] > 0
        assert np.all(ad["switches"] < ad["L"])
        np.testing.assert_allclose(ad["small_eps"], np.minimum(ad["original_eps"], row["eps_cap"]))
        assert not np.any(ad["invalid"] & ad["accepted"])
        for arm in (fixed, ad):
            assert np.isfinite(arm["movement"]) and arm["movement"] >= 0
    with monkeypatch.context() as guard:
        guard.setattr(screen, "retry_transition", lambda *a: pytest.fail("repeated a finished replay"))
        screen.main()
    assert (tmp_path / "calibration_retry.pkl").read_bytes() == replay
    changed = pickle.loads(original)
    changed["records"][0]["k_val"] += 1
    source.write_bytes(pickle.dumps(changed))
    with pytest.raises(SystemExit, match="runaway counts differ"):
        screen.main()
    assert (tmp_path / "calibration_retry.pkl").read_bytes() == replay

def test_zero_held_out_movement_is_unresolved():
    n = 512
    P = {k: [np.array([False, False])] * n for k in ("ediv", "cap")}
    P["acc"] = [np.array([True, True])] * n
    st = {"prod": P, "betas": [0, 1],
          "ceiling": {"status": [None, sc.STATUS_OK], "n_cal": 32, "k_runaway": [0, 0]}}
    ho = dict(n=32, k_runaway=[0, 0], alpha=[np.nan, 1.], objective=[np.nan, 0.])
    assert not nr._close_validation(st, nr.NRPTSettings(step_ceiling="capped"), n, False, held_out=ho)

def test_nonfinite_candidate_cannot_win():
    # One rejected non-finite proposal at the largest candidate, a finite moving alternative below it.
    def kernel(keys, th, eps, *args):
        o = [np.zeros(2)] * 13
        failed = np.array([float(eps[0]) > .4, False])
        o[3], o[5], o[6] = (~failed).astype(float), ~failed, failed
        o[12] = np.where(failed[:, None], np.nan, np.asarray(th) + .1)
        return o
    res = sc.calibrate(kernel, lambda *a: (np.ones(2), np.zeros(2), np.zeros(2)), lambda x,*a:x,
                       lambda slots: (None,None), np.array([-1,0]), np.array([0.,1.]),
                       np.arange(4).reshape(2,2,1), [None,dict(eps=[.5], L=[1], p=[1.])],
                       np.array([0,4]), [1], lambda tag,n:np.arange(n), np.random.default_rng(1),
                       2, 1, lambda x:x, np.float32, .01)
    if res['status'][1] == sc.STATUS_OK:
        j = res['candidates'][1].index(res['eps_cap'][1])
        assert np.isfinite(res['objective'][1][j]), res['objective'][1]

def test_failed_funnel_stops(tmp_path, monkeypatch):
    import dynesty_reference as dr
    monkeypatch.setattr(dr, 'OUT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['dynesty_reference.py','--target','funnel','--n','3',
                                    '--seeds','0','--nlive','30','--maxcall','50'])
    with pytest.raises(SystemExit) as exc:
        dr.main()
    assert exc.value.code != 0

def test_missing_reference_seed(tmp_path, monkeypatch):
    import reduced_arms as ra
    monkeypatch.setattr(ra, 'WD', tmp_path)
    (tmp_path/'dynesty_status.json').write_text(json.dumps(dict(passed=True, seeds=[0,1,2])))
    for i in [0,93]:
        np.savez(tmp_path/f'dynesty_reduced_seed{i}.npz', equal=np.ones((2,3))*i)
    groups, why = ra.reference_groups()
    assert groups is None, groups

def test_no_ineligible_run_in_aggregate(capsys):
    import scoring
    def record(ess, valid):
        return dict(summaries={'s': dict(ess_per_second=ess, collective=True, tau_resolved=True, stats={})},
                    total_hours=1, cold=dict(acceptance=.9,cap=0,energy_div=0),
                    validation_pass=valid, eligible_for_comparison=valid)
    scoring.print_table({('retry',1):record(1.,True), ('retry',2):record(99.,False)}, ['s'])
    assert '50 [1, 99]' not in capsys.readouterr().out


# ---- regression tests added with the fixes (2026-12-20) -------------------------------------------------------------

def _screen(tmp_path, monkeypatch, runs, argv):
    import spased.fitting
    import calibration_screen as screen, cascade_replay, pickle
    from spased.dev import smc_mutation as sm
    from nrpt_targets import funnel_target
    t = funnel_target(n=3)
    x = t['truth']['reference_draws'](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    ck = tmp_path / 'toy.pkl'
    if not ck.exists():
        s = nr.NRPTSettings(n_rounds=5, n_chains_initial=5, n_reference=256, n_production=256,
                            keep_every=1, batch_size=16, max_collisions=100, seed=4)
        nr.run_nrpt(t, s, init_theta=x, verbose=0, progress=False, checkpoint_path=str(ck))
    monkeypatch.setattr(screen, "HERE", tmp_path)
    monkeypatch.setattr(cascade_replay, "RUNS", {r: ('toy.pkl', '.', None) for r in runs})
    model = SimpleNamespace(components=None, spatial_priors=None, set_parameters=lambda x: None)
    monkeypatch.setattr(spased.fitting, "load_result", lambda *a: SimpleNamespace(model=model, observations=None, best_start=x))
    monkeypatch.setattr(sm, 'scene_target', lambda *a, **k: t)
    monkeypatch.setattr(sys, "argv", ['calibration_screen.py'] + argv)
    try:
        screen.main()
    except SystemExit:
        pass
    return pickle.load(open(tmp_path / 'calibration_screen.pkl', 'rb'))["records"]


def test_screen_streams_are_per_run_and_independent_of_selection(tmp_path, monkeypatch):
    """Two equal-length run names on one checkpoint get different streams; a run's results do not depend on which
    other runs are selected or their order; partial batches (n_cal, n_val not multiples of the batch size)."""
    import calibration_screen as screen
    assert screen.run_id("A") != screen.run_id("B") and screen.run_id("A") < 2 ** 28
    args = ['--blocks', '3', '--n-cal', '20', '--n-val', '40', '--max-runaway', '0.05']
    both = _screen(tmp_path, monkeypatch, ['A', 'B'], args)
    only_b = _screen(tmp_path, monkeypatch, ['B'], args)
    rec = lambda rs, run: [r for r in rs if r["run"] == run]
    assert len(rec(both, 'A')) == 2 and len(rec(both, 'B')) == 2
    for x, y in zip(rec(both, 'B'), rec(only_b, 'B')):
        assert x["status"] == y["status"]
        np.testing.assert_array_equal(x["calibration"]["lambda"][1], y["calibration"]["lambda"][1])
        if "lam_val" in x:
            np.testing.assert_array_equal(x["lam_val"], y["lam_val"])
            assert x["k_val"] == y["k_val"] and x["objective_capped"] == y["objective_capped"]
    a0, b0 = rec(both, 'A')[0], rec(both, 'B')[0]
    assert not np.array_equal(a0["calibration"]["lambda"][1], b0["calibration"]["lambda"][1])
    for r in both:                                    # the verdict follows the rate rule and the movement check
        if "rate_verdict" in r:
            assert r["verdict"] in ("pass", "fail", "unresolved")
            assert (r["verdict"] == "pass") == (r["rate_verdict"] == "pass" and not r["reasons"])


def test_paired_scores_partial_and_total_failure():
    al = np.array([0.0, 0.5, 0.0])
    dA = np.array([[np.nan], [1.0], [np.inf]])            # rejected non-finite proposals contribute nothing
    S, obj = sc.paired_scores(al, dA, np.array([2, 2, 2]), np.array([1.0]))
    assert np.isclose(obj, 0.5 / 6)
    S, obj = sc.paired_scores(np.zeros(3), dA, np.array([2, 2, 2]), np.array([1.0]))
    assert obj == 0.0                                     # total failure: no movement (callers need obj > 0)
    with pytest.raises(ValueError):
        sc.paired_scores(np.array([0.1, 0.5, 0.0]), dA, np.array([2, 2, 2]), np.array([1.0]))


def test_rate_verdict_needs_a_tolerable_rate_and_precision():
    assert sc.rate_verdict(0, 32, None, 3.0)[0] == "unresolved"
    assert sc.rate_verdict(8, 32, 0.05, 3.0)[0] == "fail"          # 8/32 no longer passes
    assert sc.rate_verdict(0, 32, 0.05, 3.0)[0] == "unresolved"    # too few transitions to bound 5%
    n = sc.min_transitions_for(0.05, 3.0)
    assert sc.rate_verdict(0, n, 0.05, 3.0)[0] == "pass" and sc.rate_verdict(0, n - 1, 0.05, 3.0)[0] == "unresolved"


def _toy(mode, **kw):
    base = dict(n_rounds=5, n_chains_initial=5, n_production=24, n_reference=256, batch_size=8, max_collisions=100,
                keep_every=1, checkpoint_every=10, seed=4, step_ceiling=mode, calibration_every=2,
                validation_sweeps=16, calibration_on_fail="warn")
    base.update(kw)
    return nr.NRPTSettings(**base)


def test_held_out_delay_changes_setup_cost_only(tmp_path, monkeypatch):
    """A fake clock jumps 1000 s inside the held-out evaluation: the time before production (t0) carries it, the
    production seconds do not, and the stage time records it."""
    import time as _time
    from nrpt_targets import funnel_target
    t = funnel_target(tag="funnel_clock", n=3)
    x0 = t["truth"]["reference_draws"](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    off = [0.0]
    monkeypatch.setattr(nr, "time", SimpleNamespace(time=lambda: _time.time() + off[0], perf_counter=_time.perf_counter))
    orig = nr._held_out_fallback

    def slow(*a, **k):
        off[0] += 1000.0
        return orig(*a, **k)
    monkeypatch.setattr(nr, "_held_out_fallback", slow)
    st = nr.run_nrpt(t, _toy("capped"), init_theta=x0, verbose=0, progress=False)
    P = st["prod"]
    assert st["status"] == "done" and off[0] == 1000.0
    assert P["t0"] >= 1000.0
    assert st["seconds"] - P["t0"] < 1000.0
    assert st["stage_seconds"]["held_out_and_close"] >= 1000.0


def test_disabled_retries_equal_unfilled_hmc_on_identical_frozen_inputs(tmp_path):
    """From one retry-arm checkpoint at the freeze: retries disabled (no finite ceiling) reproduce the ordinary
    unfilled chain ("none", production_fill False) sweep for sweep."""
    import dataclasses
    import shutil
    from nrpt_targets import funnel_target
    t = funnel_target(tag="funnel_noretry", n=3)
    x0 = t["truth"]["reference_draws"](np.random.default_rng(0), 1)[0][0].astype(np.float32)
    s = _toy("retry")
    n_warm = sum(s.round_sweeps(r) for r in range(1, 5)) + s.round_sweeps(5) // 2
    ck = tmp_path / "freeze.pkl"
    st = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=str(ck), verbose=0, progress=False, stop_after_sweeps=n_warm)
    assert st["phase"] == "production" and st["sweep"] == 0 and st.get("ceiling") is not None
    a, b = tmp_path / "a.pkl", tmp_path / "b.pkl"
    sa = nr.load_checkpoint(str(ck))
    sa["validated"] = True
    sa["ceiling"]["eps_cap"] = np.full(len(sa["betas"]), np.inf)
    nr._save(str(a), sa)
    sb = nr.load_checkpoint(str(ck))
    sb["validated"] = True
    sb["settings"]["step_ceiling"] = "none"
    sb["settings"]["production_fill"] = False
    nr._save(str(b), sb)
    ra = nr.run_nrpt(t, s, init_theta=x0, checkpoint_path=str(a), verbose=0, progress=False)
    rb = nr.run_nrpt(t, dataclasses.replace(s, step_ceiling="none", production_fill=False), init_theta=x0,
                     checkpoint_path=str(b), verbose=0, progress=False)
    assert ra["status"] == rb["status"] == "done"
    assert not np.stack(ra["prod"]["r_elig"]).any()
    assert ra["prod"]["time"].get("steps_retry", 0) == 0
    np.testing.assert_array_equal(np.stack(ra["prod"]["V"]), np.stack(rb["prod"]["V"]))
    np.testing.assert_array_equal(np.stack(ra["prod"]["cold"]), np.stack(rb["prod"]["cold"]))


def test_g4_never_passes_automatically_and_flags_a_persistent_offset():
    import reproducibility as rp
    from spased.fitting.diagnostics import split_rhat
    rng = np.random.default_rng(3)

    def ar1(n, phi, mu):
        e = rng.standard_normal(n)
        x = np.zeros(n)
        for i in range(1, n):
            x[i] = phi * x[i - 1] + e[i]
        return mu + x * np.sqrt(1 - phi ** 2)
    X = np.stack([ar1(4096, 0.5, mu) for mu in (0.0, 0.0, 0.0, 0.2)])      # small persistent offset in one run
    g = rp.g4_reading(nr, split_rhat, X)
    assert g["rhat"] < rp.RHAT_MAX and g["max_z"] > 3                      # R-hat misses what the MC errors show
    v = rp.g4_overall({"x": g}, complete=True)
    assert v == "PENDING REVIEW" and v != "PASS"
    assert rp.g4_overall({"x": g}, complete=False) is None
    Y = np.stack([ar1(4096, 0.5, mu) for mu in (0.0, 0.0, 0.0, 1.0)])      # a large discrepancy
    assert rp.g4_overall({"y": rp.g4_reading(nr, split_rhat, Y)}, complete=True) == "FAIL"


def test_timing_flags_infeasible_arms(tmp_path, monkeypatch):
    import common
    rec = {"none": (100.0, 1.0), "capped": (100.0, 1.0), "retry": (5000.0, 1.0)}

    def fake_run(target, s, init_theta=None, checkpoint_path=None, verbose=0):
        W, c = rec[s.step_ceiling]
        return {"prod": {"t0": W, "V": [0] * common.N_TIMING}, "seconds": W + c * common.N_TIMING, "status": "done"}
    fake_nr = SimpleNamespace(run_nrpt=fake_run, NRPTSettings=nr.NRPTSettings, VERSION=nr.VERSION)
    out = common.timing(fake_nr, None, lambda seed: None, tmp_path, ["none", "capped", "retry"])
    assert out["none"]["n_production"] == common.PLANNED and out["retry"]["n_production"] is None
    assert common.lengths(tmp_path, nr)["retry"] is None


def test_dynesty_duplicate_seeds_refused(tmp_path, monkeypatch):
    import dynesty_reference as dr
    monkeypatch.setattr(dr, 'OUT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['dynesty_reference.py', '--target', 'funnel', '--n', '3', '--seeds', '0', '0'])
    with pytest.raises(SystemExit) as exc:
        dr.main()
    assert exc.value.code != 0


def test_reduced_reference_refuses_without_funnel_validation(tmp_path, monkeypatch):
    import dynesty_reference as dr
    monkeypatch.setattr(dr, 'OUT', tmp_path)
    monkeypatch.setattr(sys, 'argv', ['dynesty_reference.py', '--target', 'reduced', '--seeds', '0', '1',
                                      '--workdir', str(tmp_path)])
    with pytest.raises(SystemExit) as exc:
        dr.main()
    assert "not validated on the funnel" in str(exc.value.code)


def test_chain_quantile_se_matches_the_empirical_scatter():
    """Review 2026-12-20: batch medians overstated the error 2.3-2.7x on heavy-tailed funnel summaries. The
    indicator-variance x Hall-Sheather sparsity estimate stays within the batch-length profile's conservative bias
    (about 1.1-1.2 on means) on independent exact chains and on AR(1) chains."""
    import funnel_reference as fr
    import scoring
    spec = fr.funnel_spec()
    D, _ = fr.reference_draws(spec, np.random.default_rng(11), 1024 * 96)
    for nm in ("s", "map mean", "broad mode", "pixel corner"):
        x = fr.summaries(spec, D)[nm].reshape(96, 1024)
        for q in (0.16, 0.5, 0.84):
            emp = np.quantile(x, q, axis=1).std(ddof=1)
            est = np.median([scoring.quantile_se(nr, xi, q)[0] for xi in x])
            assert 0.85 < est / emp < 1.5, (nm, q, est / emp)
    rng = np.random.default_rng(0)
    C = []
    for _ in range(96):
        e = rng.standard_normal(4096)
        c = np.zeros(4096)
        for i in range(1, 4096):
            c[i] = 0.9 * c[i - 1] + e[i]
        C.append(c)
    emp = np.std([np.quantile(c, 0.5) for c in C], ddof=1)
    est = np.median([scoring.quantile_se(nr, c, 0.5)[0] for c in C])
    assert 0.85 < est / emp < 1.5, est / emp
