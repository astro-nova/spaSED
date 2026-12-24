"""The workflow's NRPT (spased.inference.nrpt): the same chain as the development driver, records outside the
checkpoint, warmup as its own step, extension, execution settings on resume, named quantities, and fixed-temperature
chains bound to their run by content. CPU; tolerances and run lengths are test parameters, not method settings."""
import os
import pickle

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from spased.inference import nrpt as nr                            # noqa: E402
from spased.inference.errors import SamplerStop                     # noqa: E402
from inference_targets import linear_grid_target, dev_linear_grid_target   # noqa: E402


def _small(**kw):
    base = dict(n_rounds=5, n_chains_initial=5, n_production=300, n_reference=256, batch_size=8, max_collisions=None,
                keep_every=5, checkpoint_every=10, seed=3, min_round_sweeps=2)       # short rounds keep the tests fast
    base.update(kw)
    return nr.NRPTSettings(**base)


def test_same_chain_as_the_development_driver():
    """The copy changed only records and bookkeeping: with the same target functions and settings, the development
    driver and this one run the same chain (states and V at every production sweep, ladder, step distributions)."""
    from spased.dev import nrpt_physical as dev
    s = dict(n_rounds=4, n_chains_initial=5, n_production=40, n_reference=256, batch_size=8, max_collisions=None,
             keep_every=5, checkpoint_every=10, seed=7, min_round_sweeps=8)
    t_new, t_dev = linear_grid_target("same_new"), dev_linear_grid_target("same_dev")
    a = nr.run_nrpt(t_new, nr.NRPTSettings(**s), init_theta=t_new["truth"]["mean"], verbose=0, progress=False)
    b = dev.run_nrpt(t_dev, dev.NRPTSettings(**s), init_theta=t_dev["truth"]["mean"], verbose=0, progress=False)
    assert [r["sweeps"] for r in a["rounds"]] == [r["sweeps"] for r in b["rounds"]] == [8, 8, 8, 8]
    np.testing.assert_array_equal(a["betas"], b["betas"])
    np.testing.assert_allclose(np.stack(a["prod"]["V"]), np.stack(b["prod"]["V"]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(a["theta"], b["theta"], atol=1e-6)
    np.testing.assert_allclose(np.asarray(a["prod"]["cold"]), np.stack(b["prod"]["cold"]), atol=1e-6)
    np.testing.assert_array_equal(np.asarray(a["prod"]["rep"]), np.stack(b["prod"]["rep"]))
    for d1, d2 in zip(a["dist"], b["dist"]):
        assert (d1 is None) == (d2 is None)
        if d1 is not None:
            np.testing.assert_allclose(d1["eps"], d2["eps"], rtol=1e-6)
            np.testing.assert_array_equal(d1["L"], d2["L"])


def test_log_coordinates_run_the_development_chain_and_resume_exactly(tmp_path):
    """``coordinates="declared"``: the same chain as the development driver, whose Jacobian, metric and known answer are
    tested in tests/dev/test_log_coordinates.py; exact stop and resume; other declarations are refused. Runs from
    before the setting keep their identity."""
    from dev.test_log_coordinates import ratio_target
    from spased.dev import nrpt_physical as dev
    from spased.inference.target import make_target
    td = ratio_target()
    cfg = td["slice"]
    t = make_target(td["V_theta"], td["sample_reference"], td["ndim"], log_reference=cfg["phys_log_ref"], lo=cfg["lo"],
                    hi=cfg["hi"], collective=td["collective"], metric_parts=td["metric_parts"], fingerprint="ratio")
    t["log_coordinates"] = dict(td["log_coordinates"])
    s = dict(n_rounds=5, n_chains_initial=5, n_production=60, n_reference=256, batch_size=8, max_collisions=100,
             keep_every=1, checkpoint_every=10, seed=4, min_round_sweeps=8, coordinates="declared")
    x0 = np.array([1.0, 2.0, 2.2, 2.4, 2.6], np.float32)
    kw = dict(init_theta=x0, verbose=0, progress=False)
    a = nr.run_nrpt(t, nr.NRPTSettings(**s), **kw)
    b = dev.run_nrpt(td, dev.NRPTSettings(**s), **kw)
    np.testing.assert_allclose(a["betas"], b["betas"], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(a["prod"]["cold"]), np.stack(b["prod"]["cold"]), rtol=1e-5)
    assert a["log_coordinates"] == ["t", "a"]
    ck = str(tmp_path / "log.pkl")
    nr.run_nrpt(t, nr.NRPTSettings(**s), checkpoint_path=ck, stop_after_sweeps=35, **kw)
    end = nr.run_nrpt(t, nr.NRPTSettings(**s), checkpoint_path=ck, **kw)
    np.testing.assert_array_equal(end["theta"], a["theta"])
    with pytest.raises(SamplerStop, match="settings or version differ"):
        nr.run_nrpt(t, nr.NRPTSettings(**{**s, "coordinates": "physical"}), checkpoint_path=ck, **kw)
    t["log_coordinates"] = {"names": ["t"], "idx": np.array([0])}
    t["_compiled"].clear()
    with pytest.raises(SamplerStop, match="components now declare"):
        nr.run_nrpt(t, nr.NRPTSettings(**s), checkpoint_path=ck, **kw)
    assert "coordinates" not in nr._identity_settings(nr.NRPTSettings(coordinates="physical").to_dict())


def test_scene_target_reads_the_declared_coordinates(tmp_path, monkeypatch):
    from toy_scene import make_toy_scene
    from spased.dev.smc_mutation import scene_log_coordinates as dev_version
    from spased.inference.target import scene_log_coordinates
    model, _, sps = make_toy_scene(tmp_path, monkeypatch, ["logmass", "tage", "dust2"])
    a, b = scene_log_coordinates(model, sps), dev_version(model, sps)
    assert a["names"] == b["names"] and sorted(a["names"]) == ["tage", "tau"]
    np.testing.assert_array_equal(a["idx"], b["idx"])
    lo, hi = (np.array(x, float) for x in model.layout.bounds())
    lo[model.theta_index["tau"]] = 0.0
    monkeypatch.setattr(model.layout, "bounds", lambda: (lo, hi))
    with pytest.raises(ValueError, match="'tau'.*above zero"):
        scene_log_coordinates(model, sps)


def test_known_answer_and_records_outside_the_checkpoint(tmp_path):
    t = linear_grid_target("known", quantities=True)
    tr = t["truth"]
    ck = str(tmp_path / "run.pkl")
    st = nr.run_nrpt(t, _small(), init_theta=tr["mean"], checkpoint_path=ck, verbose=0, progress=False)
    assert st["status"] == "done"
    cold = np.asarray(st["prod"]["cold"], np.float64)
    z = (cold.mean(0) - tr["mean"]) / tr["sd"]
    assert np.all(np.abs(z) < 0.5), z
    # the checkpoint holds no per-sweep records; the records file does
    import pickle
    with open(ck, "rb") as f:
        raw = pickle.load(f)
    assert raw["storage"] == nr.STORAGE_VERSION and set(raw["prod"]) == {"time", "transfer0", "t0"}
    assert "warm" not in raw and "snaps" not in raw
    assert os.path.exists(nr.records_path(ck)) and raw["record_counts"]["production"] == 300
    back = nr.load_checkpoint(ck)
    assert len(back["prod"]["V"]) == 300 and len(back["prod"]["cold"]) == 60
    np.testing.assert_array_equal(back["prod"]["cold_sweep"], np.arange(0, 300, 5))
    # named quantities for every rung and sweep
    Q = np.asarray(back["prod"]["Q"])
    assert Q.shape == (300, len(st["betas"]), 2)
    np.testing.assert_allclose(Q[::5, -1, 0], cold[:, 0], rtol=1e-5, atol=1e-6)
    assert [w["round"] for w in back["warm"]] == [1, 2, 3, 4, 5] and back["warm"][0]["Q"].shape[2] == 2
    rep = nr.nrpt_report(back, verbose=False)
    assert "quantity offset" in rep["cold"] and rep["production_sweeps"] == 300


def test_a_checkpoint_without_its_records_is_not_continued(tmp_path):
    t = linear_grid_target("lost")
    ck = str(tmp_path / "run.pkl")
    st = nr.run_nrpt(t, _small(), init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    os.remove(nr.records_path(ck))
    n = st["settings"]["n_production"]
    with pytest.raises(SamplerStop, match="records"):
        nr.run_nrpt(t, _small(n_production=n + 10), init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0,
                    progress=False)


def test_stop_at_freeze_then_production_is_the_uninterrupted_chain(tmp_path):
    t = linear_grid_target("freeze")
    s = _small(n_rounds=3, n_production=12)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "f.pkl")
    w = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                    stop_at_freeze=True)
    assert w["status"] == "frozen" and w["phase"] == "production" and w["sweep"] == 0
    again = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                        stop_at_freeze=True)
    assert again["status"] == "frozen" and again["sweep"] == 0            # a frozen run is not continued
    end = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    assert end["status"] == "done"
    np.testing.assert_allclose(end["theta"], ref["theta"], atol=1e-6)
    np.testing.assert_allclose(np.asarray(end["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-6, atol=1e-6)


def test_exact_stop_resume_and_extension_of_a_finished_run(tmp_path):
    """Exact in 7-sweep calls; then a finished 20-sweep run asked for 35 continues and equals a 35-sweep run
    (production is extendable; the length is never part of the run's identity)."""
    t = linear_grid_target("resume")
    s20, s35 = _small(n_rounds=3, n_production=20), _small(n_rounds=3, n_production=35)
    ref35 = nr.run_nrpt(t, s35, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "r.pkl")
    st = None
    for _ in range(100):
        st = nr.run_nrpt(t, s20, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False,
                         stop_after_sweeps=7)
        if st["status"] == "done":
            break
    assert st["status"] == "done" and len(st["prod"]["V"]) == 20
    np.testing.assert_allclose(np.asarray(st["prod"]["V"]), np.stack(ref35["prod"]["V"])[:20], rtol=1e-6, atol=1e-6)
    ext = nr.run_nrpt(t, s35, init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    assert ext["status"] == "done" and len(ext["prod"]["V"]) == 35
    assert ext["length_changes"][-1]["old"] == 20 and ext["length_changes"][-1]["new"] == 35
    np.testing.assert_allclose(ext["theta"], ref35["theta"], atol=1e-6)
    np.testing.assert_allclose(np.asarray(ext["prod"]["V"]), np.stack(ref35["prod"]["V"]), rtol=1e-6, atol=1e-6)
    with pytest.raises(ValueError):                                     # below the sweeps done
        nr.run_nrpt(t, _small(n_rounds=3, n_production=10), init_theta=t["truth"]["mean"], checkpoint_path=ck,
                    verbose=0, progress=False)


def test_execution_settings_may_change_on_resume_and_the_method_may_not(tmp_path):
    t = linear_grid_target("exec")
    s = _small(n_rounds=3, n_production=30, keep_every=10, checkpoint_every=10)
    ref = nr.run_nrpt(t, s, init_theta=t["truth"]["mean"], verbose=0, progress=False)
    ck = str(tmp_path / "e.pkl")
    kw = dict(init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    nr.run_nrpt(t, s, stop_after_sweeps=15, **kw)
    with pytest.raises(SamplerStop, match="settings or version differ"):
        nr.run_nrpt(t, _small(n_rounds=3, n_production=30, seed=4), **kw)
    s2 = _small(n_rounds=3, n_production=30, keep_every=1, checkpoint_every=3, snapshot_every=8, resident=False,
                record_warmup=False)
    end = nr.run_nrpt(t, s2, **kw)
    assert end["status"] == "done"
    np.testing.assert_allclose(np.asarray(end["prod"]["V"]), np.stack(ref["prod"]["V"]), rtol=1e-6, atol=1e-6)
    changed = {c["setting"] for c in end["recording_changes"]}
    assert {"keep_every", "checkpoint_every", "snapshot_every", "resident", "record_warmup"} <= changed


def test_a_run_from_before_min_round_sweeps_keeps_its_rounds_and_extends(tmp_path):
    """New runs get rounds of at least 32 sweeps; a checkpoint or configuration saved without the setting is the run it
    was: same identity, same chain when extended."""
    from spased.inference.backends import get_backend
    from spased.fitting.config import InferenceConfig, ExecutionConfig
    nrpt, ex = get_backend("nrpt"), ExecutionConfig(workdir=str(tmp_path))
    sec = InferenceConfig.load_default().sampler_section()
    new = nrpt.settings(sec, ex, 0)
    assert [new.round_sweeps(r) for r in (1, 5, 6)] == [32, 32, 64] and nrpt.identity(new)["min_round_sweeps"] == 32
    assert (new.production, new.explore_sweeps, new.chains, new.coordinates, new.max_collisions) == ("chains", 1024, 16, "declared", 100)
    for name in ("min_round_sweeps", "coordinates", "production", "n_explore", "n_chains"):
        del sec[name]
    old = nrpt.settings(sec, ex, 0)
    assert old.round_sweeps(1) == 2 and old.coordinates == "physical" and old.ladder().production_sweeps == 1024
    assert not {"min_round_sweeps", "coordinates", "production", "n_explore", "n_chains"} & set(nrpt.identity(old))
    t, ck = linear_grid_target("before"), str(tmp_path / "old.pkl")
    kw = dict(init_theta=t["truth"]["mean"], verbose=0, progress=False)
    before = dict(n_rounds=3, coordinates="physical")
    full = nr.run_nrpt(t, _small(**before, n_production=20), **kw)
    nr.run_nrpt(t, _small(**before, n_production=10), checkpoint_path=ck, **kw)
    with open(ck, "rb") as f:
        st = pickle.load(f)
    del st["settings"]["min_round_sweeps"], st["settings"]["coordinates"]
    with open(ck, "wb") as f:
        pickle.dump(st, f)
    more = nr.run_nrpt(t, _small(**before, n_production=20), checkpoint_path=ck, **kw)
    np.testing.assert_allclose(np.asarray(more["prod"]["V"]), np.stack(full["prod"]["V"]), rtol=1e-6, atol=1e-6)
    with pytest.raises(SamplerStop, match="settings or version differ"):
        nr.run_nrpt(t, _small(**before, n_production=20, min_round_sweeps=32), checkpoint_path=ck, **kw)


def test_resume_refuses_another_target_and_other_quantities(tmp_path):
    t = linear_grid_target("tgt", quantities=True)
    t["fingerprint_parts"] = {"model": "m", "observations": "o", "preconditioners": "p1"}
    s = _small(n_rounds=3, n_production=20)
    ck = str(tmp_path / "t.pkl")
    kw = dict(init_theta=t["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False, stop_after_sweeps=5)
    nr.run_nrpt(t, s, **kw)
    other = linear_grid_target("tgt", quantities=True)
    other["fingerprint_parts"] = {"model": "m2", "observations": "o", "preconditioners": "p1"}
    with pytest.raises(SamplerStop, match=r"\['model'\]"):
        nr.run_nrpt(other, s, **kw)
    same_but_bands = linear_grid_target("tgt", quantities=True)
    same_but_bands["fingerprint_parts"] = {"model": "m", "observations": "o", "preconditioners": "p2"}
    nr.run_nrpt(same_but_bands, s, **kw)                               # the unused part may differ
    no_q = linear_grid_target("tgt", quantities=False)
    no_q["fingerprint_parts"] = dict(t["fingerprint_parts"])
    with pytest.raises(SamplerStop, match="quantities"):
        nr.run_nrpt(no_q, s, **kw)


def test_a_development_checkpoint_is_read_not_continued(tmp_path):
    from spased.dev import nrpt_physical as dev
    t_dev = dev_linear_grid_target("legacy")
    ck = str(tmp_path / "dev.pkl")
    dev.run_nrpt(t_dev, dev.NRPTSettings(min_round_sweeps=2, n_rounds=2, n_chains_initial=5, n_production=6, n_reference=256,
                                         batch_size=8, max_collisions=None, seed=1),
                 init_theta=t_dev["truth"]["mean"], checkpoint_path=ck, verbose=0, progress=False)
    st = nr.load_checkpoint(ck)
    assert len(st["prod"]["V"]) == 6 and "storage" not in st          # read as it is
    t = linear_grid_target("legacy")
    with pytest.raises(SamplerStop, match="development driver"):
        nr.run_nrpt(t, _small(n_rounds=2, n_production=6), init_theta=t["truth"]["mean"], checkpoint_path=ck,
                    verbose=0, progress=False)


def test_fixed_beta_identity_is_by_content(tmp_path):
    """Two starts with the same sum (which the development signature could not tell apart) are different records;
    the parent run, seed and kernel are part of the identity; the length is not."""
    t = linear_grid_target("fixed")
    st = nr.run_nrpt(t, _small(n_rounds=3, n_production=30), init_theta=t["truth"]["mean"], verbose=0,
                     progress=False)
    N = len(st["betas"])
    rungs = np.full(4, N - 1)
    th0 = np.repeat(st["theta"][-1:], 4, axis=0)
    th1 = th0.copy()
    th1[0, 0] += 0.01
    th1[1, 0] -= 0.01                                                   # the same sum, other starts
    assert np.isclose(th0.sum(), th1.sum())
    ck = str(tmp_path / "fx.pkl")
    a = nr.run_fixed_beta(t, st, rungs, th0, 20, seed=2, checkpoint_path=ck, verbose=0, progress=False)
    assert a["status"] == "done" and a["signature"]["parent"] == nr.run_digest(st)
    with pytest.raises(SamplerStop, match="starts"):
        nr.run_fixed_beta(t, st, rungs, th1, 20, seed=2, checkpoint_path=ck, verbose=0, progress=False)
    with pytest.raises(SamplerStop, match="seed"):
        nr.run_fixed_beta(t, st, rungs, th0, 20, seed=3, checkpoint_path=ck, verbose=0, progress=False)
    more = nr.run_fixed_beta(t, st, rungs, th0, 30, seed=2, checkpoint_path=ck, verbose=0, progress=False)
    assert more["sweep"] == 30 and more["length_changes"] == [{"old": 20, "new": 30, "sweep": 20}]
    other = linear_grid_target("fixed")
    other["fingerprint_parts"] = {"model": "x"}
    st_parts = dict(st, target_parts={"model": "y"})
    with pytest.raises(SamplerStop, match="target differs"):
        nr.run_fixed_beta(other, st_parts, rungs, th0, 10, seed=2, verbose=0, progress=False)


def test_explore_then_sample_known_answer_resume_and_extension(tmp_path):
    """The chains at beta = 1 start from the exploration's cold states, move as run_fixed_beta's do, stop, resume and extend
    exactly, give the known posterior, and belong to their ladder."""
    t = linear_grid_target("chains", quantities=True)
    tr = t["truth"]
    at = nr.start_sweeps(60, 8)
    st = nr.run_nrpt(t, _small(n_production=60, keep_every=7), init_theta=tr["mean"], starts_at=at, verbose=0, progress=False)
    starts = nr.chain_starts(st)
    assert len(at) == 8 and at[0] == 0 and at[-1] == 59 and len(np.unique(starts, axis=0)) > 4
    kw = dict(keep_every=5, checkpoint_every=4, verbose=0, progress=False)
    full = nr.run_chains(t, st, starts, 300, **kw)
    ref = nr.run_fixed_beta(t, st, np.full(8, len(st["betas"]) - 1), starts, 300, verbose=0, progress=False)
    np.testing.assert_array_equal(full["rec"]["V"], np.stack(ref["rec"]["V"]))
    np.testing.assert_array_equal(full["theta"], ref["theta"])
    x = full["kept"].reshape(-1, full["kept"].shape[-1]).astype(float)
    assert full["kept"].shape[:2] == (60, 8)
    assert np.all(np.abs((x.mean(0) - tr["mean"]) / tr["sd"]) < 0.3) and np.all(np.abs(x.std(0) / tr["sd"] - 1) < 0.25)
    ck = str(tmp_path / "chains.pkl")
    a = nr.run_chains(t, st, starts, 100, checkpoint_path=ck, stop_after_sweeps=33, **kw)
    assert a["status"] == "stopped" and a["sweep"] == 33
    b = nr.run_chains(t, st, starts, 100, checkpoint_path=ck, **kw)
    c = nr.run_chains(t, st, starts, 300, checkpoint_path=ck, **kw)
    assert b["status"] == c["status"] == "done" and len(b["rec"]["V"]) == 100
    np.testing.assert_array_equal(c["rec"]["V"], full["rec"]["V"])
    np.testing.assert_array_equal(nr.load_chains(ck)["kept"], full["kept"])
    with pytest.raises(ValueError, match="below"):
        nr.run_chains(t, st, starts, 200, checkpoint_path=ck, **kw)
    with pytest.raises(SamplerStop, match="starts"):
        nr.run_chains(t, st, starts[::-1], 300, checkpoint_path=ck, **kw)
