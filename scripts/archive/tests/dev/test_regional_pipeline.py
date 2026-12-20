"""The old six-stage pipeline (frozen in spased.dev.regional on 2026-12-17) and its numpy pieces.

Unit tests with known answers for the kinetic-set rule (spased.dev.regional.msm),
the weight machinery (spased.dev.regional.hierarchy), the sampling configuration
and the per-sweep store; then the benchmark-free end-to-end smoke test on the
toy scene of test_replica_exchange.py: every stage, a stop and resume between
stages, unthinned sample storage, weight normalization and partition coverage.
"""
import os

import numpy as np
import pytest

from spased.dev.regional import hierarchy as H
from spased.dev.regional.msm import kinetic_sets


# ---------------------------------------------------------------------------
# kinetic sets
# ---------------------------------------------------------------------------

def _switching(n_lanes, n_t, p_switch, sep, rng, d=3):
    """Lanes switching rarely between two well-separated Gaussian states."""
    trajs, states = [], []
    for _ in range(n_lanes):
        s = np.zeros(n_t, int)
        s[0] = rng.integers(2)
        for t in range(1, n_t):
            s[t] = 1 - s[t - 1] if rng.uniform() < p_switch else s[t - 1]
        x = rng.normal(size=(n_t, d))
        x[:, 0] += sep * s
        trajs.append(x)
        states.append(s)
    return trajs, states


def test_kinetic_sets_finds_two_metastable_states():
    rng = np.random.default_rng(0)
    trajs, states = _switching(8, 600, 0.002, 8.0, rng)
    ks = kinetic_sets(trajs, lag=5, tica_lag=5, n_micro=20, gap_min=10.0)
    assert ks["n_sets"] == 2 and ks["gap"] >= 10
    lab, st = np.concatenate(ks["labels"]), np.concatenate(states)
    agree = max(np.mean(lab == st), np.mean(lab == 1 - st))
    assert agree > 0.97


def test_kinetic_sets_allows_one_set():
    """Fast-mixing data: no spectral gap, so one set (FR1b's largest-gap rule
    would have forced two)."""
    rng = np.random.default_rng(1)
    trajs = [rng.normal(size=(500, 3)) for _ in range(8)]
    ks = kinetic_sets(trajs, lag=5, tica_lag=5, n_micro=20, gap_min=10.0)
    assert ks["n_sets"] == 1 and ks["split_by"] is None


def test_kinetic_sets_disconnected_lanes_are_separate():
    rng = np.random.default_rng(2)
    trajs = [rng.normal(size=(400, 3)) + (20.0 if k % 2 else 0.0) for k in range(8)]
    ks = kinetic_sets(trajs, lag=5, tica_lag=5, n_micro=20)
    assert ks["n_sets"] == 2 and "components" in ks["split_by"]


# ---------------------------------------------------------------------------
# weight machinery
# ---------------------------------------------------------------------------

def test_bar_and_ladder_sum_on_a_tempered_gaussian():
    """prior N(0, s^2), V = -x^2 / 2: ln Z(beta) = -0.5 ln(1 + beta s^2)."""
    rng = np.random.default_rng(3)
    s = 3.0
    betas = np.geomspace(0.01, 1.0, 12)
    sd = 1.0 / np.sqrt(1.0 / s ** 2 + betas)
    V = -0.5 * (rng.normal(size=(4000, len(betas))) * sd) ** 2
    est = H.ladder_sum([V], betas)
    truth = -0.5 * np.log1p(s ** 2) + 0.5 * np.log1p(0.01 * s ** 2)
    assert abs(est - truth) < 0.05, (est, truth)


def test_ladder_sum_ragged_matches_equal_samples():
    """Unequal per-rung samples (an unrestricted ladder's in-region states) give
    the same free energy as the equal-sample estimator."""
    rng = np.random.default_rng(6)
    s = 3.0
    betas = np.geomspace(0.01, 1.0, 12)
    sd = 1.0 / np.sqrt(1.0 / s ** 2 + betas)
    V = [-0.5 * (rng.normal(size=int(n)) * w) ** 2
         for n, w in zip(rng.integers(1500, 4000, len(betas)), sd)]
    truth = -0.5 * np.log1p(s ** 2) + 0.5 * np.log1p(0.01 * s ** 2)
    assert abs(H.ladder_sum_ragged(V, betas) - truth) < 0.05


def test_dominance_bound_drops_only_negligible_leaves():
    """SR1c-like numbers: D = 11.46 +- 0.46 -> w_up ~ 4e-5 < 0.3%: dropped; a
    49 / 51 pair is never dropped however precise."""
    rng = np.random.default_rng(7)
    lz = {0: 0.0, 1: -11.46}
    boots = [{0: 0.0, 1: -11.46 + 0.46 * rng.normal()} for _ in range(400)]
    dom = H.dominance(lz, boots, tol=0.003, z=3.0)
    assert dom["dropped"] == [1] and dom["w_up"][1] < 1e-4
    close = {0: np.log(0.51), 1: np.log(0.49)}
    dom2 = H.dominance(close, [close] * 50, tol=0.003, z=3.0)
    assert dom2["dropped"] == []
    # combined omitted probability: two leaves of 0.2% each, only one fits in 0.3%
    three = {0: 0.0, 1: np.log(0.002), 2: np.log(0.002)}
    dom3 = H.dominance(three, [three] * 50, tol=0.003, z=3.0)
    assert len(dom3["dropped"]) == 1 and dom3["omitted_upper"] <= 0.003


def test_bar_overlap():
    rng = np.random.default_rng(8)
    x0, x1 = rng.normal(size=2000), rng.normal(size=2000)
    # identical ensembles (u1 = u0): overlap ~ 0.5; far apart: ~ 0
    assert abs(H.bar_overlap(np.zeros(2000), np.zeros(2000), 0.0) - 0.5) < 1e-9
    wf, wr = 20 * x0 - 200.0, -(20 * x1 + 200.0)
    assert H.bar_overlap(wf, wr, H.bar(wf, wr)) < 0.01


def test_committed_crossings_ignore_flicker():
    lab = np.array([0] * 10 + [1] + [0] * 10 + [1] * 10 + [0] * 10)[:, None]
    assert H.committed_crossings(lab, [0], [1], dwell=5) == (1, 1)


def test_tree_merges_by_measured_communication():
    """Leaves 0 and 1 exchange at the colder rung, 2 joins only at the hot one."""
    rng = np.random.default_rng(4)

    def lanes(pairs, n_t=400):
        out = np.zeros((n_t, 8), int)
        for j in range(8):
            a, b = pairs[j % len(pairs)]
            x = a
            for t in range(n_t):
                if t % 20 == 0:
                    x = b if x == a else a
                out[t, j] = x
        return out
    hot = lanes([(0, 2), (1, 2), (0, 1)])
    cold = lanes([(0, 1)])
    tree = H.build_tree([0, 1, 2], [hot, cold], [0.05, 0.5], n_cross=5, dwell=5)
    assert tree["roots"] == [4]
    first = tree["nodes"][3]
    assert set(first["children"]) == {0, 1} and first["anchor_rung"] == 1
    assert tree["nodes"][4]["anchor_rung"] == 0


def test_freeze_split_and_region_constraints_partition():
    from spased.dev.regional.jax_pt import region_constraint, _region_inside_np
    rng = np.random.default_rng(5)
    X = np.concatenate([rng.normal(size=(300, 3)), rng.normal(size=(300, 3)) + [6, 0, 0]])
    y = np.repeat([0, 1], 300)
    lane = np.tile(np.arange(10), 60)
    kind, m, acc = H.freeze_split(X, y, lane)
    assert kind == "lda" and min(acc["lda"]) >= 0.98
    S, V = X[:, :2], X[:, 2]
    ins = [_region_inside_np(S, V, {k: np.asarray([c[k]]) for k in c})
           for c in (region_constraint(m, kind, -1), region_constraint(m, kind, 1))]
    assert np.all(ins[0] ^ ins[1])                       # disjoint and covering


def test_freeze_split_folds_by_class():
    """A class in one lane cannot be validated (NaN fold); two lanes of it
    are dealt to both folds even when their ids have the same parity."""
    rng = np.random.default_rng(6)
    X = np.concatenate([rng.normal(size=(300, 3)), rng.normal(size=(300, 3)) + [6, 0, 0]])
    y = np.repeat([0, 1], 300)
    lane = np.concatenate([np.tile(np.arange(10), 30), np.full(300, 10)])
    kind, _, acc = H.freeze_split(X, y, lane)
    assert kind is None and np.isnan(acc["lda"]).any() and np.nanmin(acc["lda"]) >= 0.98
    lane[300:] = np.where(np.arange(300) % 2, 10, 12)
    kind, _, acc = H.freeze_split(X, y, lane)
    assert kind == "lda" and np.all(np.isfinite(acc["lda"]))


def test_leaf_log_z_and_weights():
    nodes = {0: {"children": ()}, 1: {"children": ()}, 2: {"children": ()},
             3: {"children": (0, 1)}, 4: {"children": (3, 2)}}
    alp = {4: (np.log(0.25), np.log(0.75)), 3: (np.log(0.5), np.log(0.5))}
    seg = {3: 1.0, 2: 0.0, 0: 0.5, 1: -0.5}
    lz = H.leaf_log_z({"nodes": nodes}, 4, alp, seg)
    np.testing.assert_allclose(lz[0], np.log(0.25) + 1.0 + np.log(0.5) + 0.5)
    np.testing.assert_allclose(lz[2], np.log(0.75))
    out = H.combine_weights(lz, [lz, lz], {0: 10, 1: 5, 2: 1})
    assert out["complete"] and abs(sum(out["weights"].values()) - 1) < 1e-12
    tot = sum(out["sample_weight"][l] * n for l, n in {0: 10, 1: 5, 2: 1}.items())
    assert abs(tot - 1) < 1e-12
    inc = H.combine_weights(lz, [], {}, unresolved=["segment 2"])
    assert not inc["complete"] and inc["weights"] is None


# ---------------------------------------------------------------------------
# end to end on the toy scene
# ---------------------------------------------------------------------------

jax = pytest.importorskip("jax")
pytest.importorskip("blackjax")

SMOKE = {
    "initialization": {"lift_maxiter": 20},
    "exploration": {"n_explore": 40, "n_disc_lanes": 4, "n_disc": 40, "disc_burn": 5,
                    "pool_stride": 2, "n_heat_lanes": 2, "min_candidate_lanes": 6,
                    "splitting": {"msm_lag": 1, "tica_lag": 1, "n_micro": 6, "n_cross": 1,
                                  "dwell": 1, "acc_min": 0.8}},
    "sampling": {"n_anchor_lanes": 4, "chunk": 10, "min_settle": 10, "max_settle": 20,
                 "anchor_tol": 1e9, "ladder_tol": 1e9, "min_tours": 0, "n_prod": 10,
                 "ladder_patience": 20, "overlap_min": 0.0, "dominance_boot": 5},
    "uncertainty": {"block": 5, "n_boot": 5, "n_windows": 2},
    "kernel": {"n_replicas": 5, "batch_size": 4, "max_tree_depth": 3},
    "warmup": {"rounds": [16], "step_adapt_sweeps": 8},
    "preconditioners": {"betas": [1.0, 0.01], "patch": 2},
    "storage": {"min_free_gb": 0.0},
}


def _merge(a, b):
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and k in out else v
    return out


def _config(wd, over=None):
    from spased.dev.regional.config import BasicConfig, SamplingConfig, PipelineConfig
    return PipelineConfig(BasicConfig(workdir=wd),
                          SamplingConfig.from_dict(_merge(SMOKE, over or {})))


def _through_warmup(model, obs, sm, wd, cfg):
    from spased.dev.regional.stages import prepare_model, fit_integrated, initialize_model, warmup
    prepared = prepare_model(obs, model=model, workdir=wd, emulator="none", config=cfg)
    integ = fit_integrated(prepared, source=None)
    init = initialize_model(prepared, integ, method="configured")
    assert init.adjusted.shape == (1, model.ndim)
    return warmup(init)


def test_sampling_config_refuses_unknown_and_mistyped_keys():
    from spased.dev.regional.config import SamplingConfig
    with pytest.raises(KeyError):
        SamplingConfig.from_dict({"exploration": {"n_explor": 10}})
    with pytest.raises(TypeError):
        SamplingConfig.from_dict({"kernel": {"metric_rank": "16"}})
    with pytest.raises(ValueError):
        SamplingConfig.from_dict({"storage": {"save_every_step": False}})
    c = SamplingConfig.from_dict({"kernel": {"n_replicas": 12}})
    assert c.production_settings()["n_replicas"] == 12
    assert c.differences(SamplingConfig.load_default()) == ["kernel.n_replicas"]


def test_sample_store_appends_every_sweep_and_resumes_without_duplicates(tmp_path):
    pytest.importorskip("h5py")
    from spased.fitting.storage import SampleStore, read_run, read_refs
    path = str(tmp_path / "s.h5")
    st = SampleStore(path, "run", flush_every=3)
    st.begin(0, ndim=2, summary_names=["a"])
    betas = np.array([0.0, 0.5, 1.0])
    for k in range(7):
        st.append("production", -1, betas, k, k, np.full((3, 2), k), np.arange(3.0),
                  np.zeros((3, 1)), np.arange(3), np.ones(3), np.zeros(3, bool), 0.1)
    st.flush()
    st2 = SampleStore(path, "run")
    st2.begin(5, ndim=2)                       # the checkpoint being resumed had 5 sweeps
    rec = read_run([path], "run", ("theta",), slots=2)
    np.testing.assert_array_equal(rec["prod_index"], np.arange(5))
    np.testing.assert_array_equal(rec["theta"][:, 0], np.arange(5))
    th = read_refs([path], {"run": np.array(["run"] * 3), "prod_index": np.array([4, 1, 4]),
                            "slot": np.array([1, 2, 0])})
    np.testing.assert_array_equal(th[:, 0], [4, 1, 4])


def test_futility_rule_and_colder_starts():
    """A flat disagreement far beyond tolerance is futile, a shrinking one is
    not; restricted-run starts come from the hottest rung not hotter than the
    slot (never a hot state at a cold slot)."""
    from spased.dev.regional.engine import Engine
    from spased.dev.regional.config import SamplingConfig

    class Fake:
        S = SamplingConfig.load_default().engine_settings()

    f, key = Fake(), ("segment", 1)
    f.ST = {"log": [(key, 300 + 100 * i, {"d": 330.0 - i, "se": 3.0}) for i in range(5)]}
    assert Engine.futile(f, key)
    f.ST = {"log": [(key, 300 + 100 * i, {"d": 330.0 * 0.6 ** i, "se": 3.0}) for i in range(5)]}
    assert Engine.futile(f, key) is None
    f.ST = {"log": [(key, 300, {"d": 330.0, "se": 3.0})]}
    assert Engine.futile(f, key) is None                # too few checks
    sb = np.array([0.0065, 0.0466, 0.28, 0.28, 1.0, 1.0])
    q = np.arange(6)
    np.testing.assert_array_equal(Engine.nearest_colder(f, q, 0.3, sb), [4, 5])
    np.testing.assert_array_equal(Engine.nearest_colder(f, q, 0.28, sb), [2, 3])
    np.testing.assert_array_equal(Engine.nearest_colder(f, q[:2], 0.5, sb), [1])


def test_fingerprint_sees_every_prior():
    """A change in any of several priors changes the fingerprint (freed temporary
    attribute dicts must not be mistaken for already-hashed objects)."""
    from spased.utils.fingerprint import fingerprint
    from spased.priors.distributions import TopHat

    def cfg(hi_b, hi_c):
        out = {"a": {"prior": TopHat(mini=0, maxi=1)}, "b": {"prior": TopHat(mini=0, maxi=hi_b)},
               "c": {"prior": TopHat(mini=0, maxi=hi_c)}}
        for v in out.values():
            vars(v["prior"])
        return out
    base = fingerprint(cfg(1.0, 1.0))
    assert fingerprint(cfg(1.0, 1.0)) == base
    assert fingerprint(cfg(2.0, 1.0)) != base
    assert fingerprint(cfg(1.0, 2.0)) != base


def test_components_fingerprint_sees_settings_and_tables():
    """Spectral models that differ only in a setting describe() does not list (the break of a
    broken-power-law disk) get different fingerprints; equal models the same one, also after an
    evaluation (backend caches are not content)."""
    from spased.utils.fingerprint import components_fingerprint
    from spased.spectral.base import ModelComponents
    from spased.spectral.agn import AGNDisk
    wave = np.logspace(3, 5, 300)

    def make(break_wave):
        return ModelComponents([AGNDisk(template="broken_powerlaw", break_wave=break_wave,
                                        normalization="absolute")], wave=wave)
    a, b, a2 = make(4000.0), make(6000.0), make(4000.0)
    assert repr(a) == repr(b)                     # the description alone cannot tell them apart
    assert components_fingerprint(a) != components_fingerprint(b)
    assert components_fingerprint(a) == components_fingerprint(a2)
    a.evaluate({name: np.array([8.0 if name == "log_lagn_5500" else spec.default])
                for name, spec in a.parameters.items()}, n_pix=1)
    assert components_fingerprint(a) == components_fingerprint(a2)


def test_last_warmup_segment_failures(tmp_path):
    """The warmup assessment reads the final segment's divergence flags only (every slot but the
    reference); a run without a warmup segment gives None (unassessed, never a pass)."""
    pytest.importorskip("h5py")
    from spased.fitting.storage import SampleStore, read_last_segment_failures
    path = str(tmp_path / "w.h5")
    st = SampleStore(path, "explore", flush_every=100)
    st.begin(0, ndim=2, summary_names=["a"])
    betas = np.array([0.0, 0.5, 1.0])
    sweep = 0
    for rnd, flags in ((0, [False, True, True]), (1, [True, False, True])):
        for _ in range(4):
            st.append("warmup", rnd, betas, sweep, -1, np.zeros((3, 2)), np.zeros(3),
                      np.zeros((3, 1)), np.arange(3), np.ones(3), np.array(flags), 0.1)
            sweep += 1
    st.flush()
    fin = read_last_segment_failures([path], "explore", "warmup")
    assert fin == {"failures": 4, "attempts": 8, "sweeps": (4, 7)}
    assert read_last_segment_failures([path], "explore", "production") is None
    assert read_last_segment_failures([str(tmp_path / "missing.h5")], "explore", "warmup") is None


def _fake_fit(monkeypatch, complete):
    """A FitResult with three stored draws and stand-in quantities (row i -> 10 i)."""
    from types import SimpleNamespace
    from spased.fitting import quantities as Q
    from spased.dev.regional.results import FitResult
    monkeypatch.setattr(Q, "resolve_quantities", lambda model, q, verbose=False:
                        [SimpleNamespace(name="q")])
    monkeypatch.setattr(Q, "evaluate_quantities", lambda model, qs, th: 10.0 * th[:, :1])
    fit = object.__new__(FitResult)
    fit._cache = {"samples": np.arange(3.0)[:, None] * np.ones((1, 2))}
    fit.combined = ({"complete": True, "sample_weight": [0.1, 0.0, 0.9],
                     "sample_leaf": np.array([0, 1, 2])} if complete else
                    {"complete": False, "conditional_leaf": np.array([0, 1, 1])})
    fit._model_result = SimpleNamespace(_model=SimpleNamespace(
        layout=SimpleNamespace(free_names=["a", "b"])))
    return fit


def test_export_resamples_every_field_together(monkeypatch):
    """An equal-weight export applies one draw index to theta, leaf and every quantity, and gives
    uniform weights; unresolved results export their conditional samples and refuse a resample."""
    fit = _fake_fit(monkeypatch, complete=True)
    out = fit.export(quantities=["q"], equal_weight=True, n=5, seed=1)
    idx = out["draw_index"]
    assert len(idx) == 5 and not np.any(idx == 1)          # the zero-weight draw is never drawn
    np.testing.assert_array_equal(out["theta"][:, 0], idx)
    np.testing.assert_array_equal(out["leaf"], idx)
    np.testing.assert_array_equal(out["quantities"]["q"], 10.0 * idx)
    np.testing.assert_allclose(out["weight"], np.full(5, 0.2))
    cond = _fake_fit(monkeypatch, complete=False)
    out = cond.export(quantities=["q"])
    assert out["weight"] is None and not out["complete"]
    np.testing.assert_array_equal(out["leaf"], [0, 1, 1])
    with pytest.raises(ValueError, match="unresolved"):
        cond.export(equal_weight=True)


def test_restricted_runs_get_independent_streams():
    """Runs started from one source get their own JAX key and host generator per tag
    (the two ladders of a segment must not share random numbers), reproducibly."""
    from spased.dev.regional.engine import _reseed
    src = {"key": np.zeros(2, np.uint32), "rng_state": np.random.default_rng(0).bit_generator.state}
    a, b, a2 = ({"state": dict(src)} for _ in range(3))
    _reseed(a, 7, "segment_3_A.pkl"), _reseed(b, 7, "segment_3_B.pkl"), _reseed(a2, 7, "segment_3_A.pkl")
    assert not np.array_equal(a["state"]["key"], b["state"]["key"])
    assert a["state"]["key"].dtype == np.uint32 and a["state"]["key"].shape == (2,)

    def draw(start):
        r = np.random.default_rng()
        r.bit_generator.state = start["state"]["rng_state"]
        return r.random(4)
    assert not np.allclose(draw(a), draw(b))
    np.testing.assert_array_equal(draw(a), draw(a2))
    np.testing.assert_array_equal(a["state"]["key"], a2["state"]["key"])


def test_archiving_exploration_keeps_the_engine(tmp_path):
    """Changed exploration run settings archive stages 5-6 but leave the engine (and its
    stored warmup end) in place, with a copy in the revision; a new warmup moves it."""
    from spased.dev.regional.stages import _archive
    wd = str(tmp_path)
    eng = tmp_path / "restart" / "engine"
    eng.mkdir(parents=True)
    (eng / "warmup_end.pkl").write_bytes(b"x")
    (tmp_path / "05_exploration.h5").write_bytes(b"y")
    dest = _archive(wd, [5, 6], note="test")
    assert (eng / "warmup_end.pkl").exists()
    assert os.path.exists(os.path.join(dest, "engine", "warmup_end.pkl"))
    assert os.path.exists(os.path.join(dest, "05_exploration.h5"))
    assert not (tmp_path / "05_exploration.h5").exists()
    dest2 = _archive(wd, [4, 5, 6], note="test")
    assert not eng.exists() and os.path.exists(os.path.join(dest2, "engine", "warmup_end.pkl"))


@pytest.fixture
def toy(tmp_path, monkeypatch):
    from toy_scene import make_toy_scene as _make_scene
    return _make_scene(tmp_path, monkeypatch, ["logmass", "tage", "tau", "logzsol", "dust2"])


def test_run_time_total_drops_archived_stages(tmp_path):
    """2026-11-23: the run's time is kept per stage; a revision removes the archived stages' time from the
    total (it counts the work behind the current results); an older total-only file is kept until stage 1 is
    archived."""
    import json
    from spased.dev.regional import stages as stg
    wd = str(tmp_path)
    path = os.path.join(wd, "restart", "time_used.json")
    os.makedirs(os.path.dirname(path))
    json.dump({"seconds": 100.0, "by_stage": {"1": 60.0, "2": 30.0, "3": 10.0}}, open(path, "w"))
    stg._archive(wd, range(2, 7), note="test")
    rec = json.load(open(path))
    assert rec["by_stage"] == {"1": 60.0} and rec["seconds"] == 60.0
    json.dump({"seconds": 500.0}, open(path, "w"))                      # an older, total-only record
    assert stg._time_record(wd)[1] == {"before per-stage records": 500.0}
    stg._archive(wd, range(3, 7), note="test")
    assert json.load(open(path))["seconds"] == 500.0                   # kept: stage 1 not archived
    stg._archive(wd, range(1, 7), note="test")
    assert json.load(open(path))["seconds"] == 0.0


def test_custom_init_map_overrides_the_start(toy, tmp_path):
    """Stage 3's custom_init_map (2026-11-23): its entries replace those parameters in the start (a map, or one
    value for a whole spatial field), are validated against the prior, and are refused with method='custom'."""
    from spased.dev.regional.config import BasicConfig, PipelineConfig, SamplingConfig
    from spased.dev.regional.stages import prepare_model, fit_integrated, initialize_model
    model, obs, sm = toy
    wd = str(tmp_path / "pipe_map")
    cfg = PipelineConfig(BasicConfig(workdir=wd, refine_amplitudes=False), SamplingConfig.from_dict(SMOKE))
    prepared = prepare_model(obs, model=model, workdir=wd, emulator="none", config=cfg)
    integ = fit_integrated(prepared, source=None)
    lay = model.layout
    shp = tuple(lay.spec("dust2").shape)
    lo, hi = (np.asarray(x, float).reshape(shp) for x in lay.field_bounds("dust2"))
    frac = np.linspace(0.0, 1.0, int(np.prod(shp))).reshape(shp)
    dmap = lo + (0.25 + 0.5 * frac) * (hi - lo)                       # a varying map inside the prior
    tval = float(np.mean(lay.field_bounds("tage")))
    init = initialize_model(prepared, integ, method="configured",
                            custom_init_map={"dust2": dmap, "tage": tval}, config=cfg)
    got = lay.unpack(init.original[-1], xp=np)
    np.testing.assert_allclose(got["dust2"], dmap)
    np.testing.assert_allclose(np.ravel(got["tage"]), tval)
    assert init.selection["custom_init_map"] == ["dust2", "tage"]
    with pytest.raises(ValueError):
        initialize_model(prepared, integ, method="configured", custom_init_map={"dust2": hi.max() + 1.0},
                         config=cfg, rerun=True)
    with pytest.raises(ValueError):
        initialize_model(prepared, integ, method="custom", init_values={}, custom_init_map={"dust2": dmap},
                         config=cfg, rerun=True)
    # refine_fields: only the named amplitude maps are refined; unknown names refused
    from spased.fitting.integrated import fit_amplitudes, amplitude_names
    amps = sorted(amplitude_names(model, model.components))
    th0 = init.original[-1]
    th1, _, out = fit_amplitudes(model, prepared.observations, model.components, th0[None],
                                 spatial_priors=model.spatial_priors, maxiter=3, progress=False, fields=amps[:1])
    assert out[0]["fields"] == amps[:1]
    others = [n for n in lay.free_names if n not in amps[:1]]
    for n in others:
        np.testing.assert_array_equal(lay.unpack(th1[0], xp=np)[n], lay.unpack(th0, xp=np)[n])
    with pytest.raises(ValueError):
        fit_amplitudes(model, prepared.observations, model.components, th0[None], fields=["not_a_map"],
                       progress=False)


def test_pipeline_single_region_with_resume(toy, tmp_path, monkeypatch):
    """Six stages; exploration stops (simulated) and resumes; one region,
    weight 1, every exploration sweep stored and referenced; saved results
    are read back instead of recomputed."""
    from spased.dev.regional import engine as en
    from spased.dev.regional.stages import explore, sample
    from spased.dev.regional.results import load_result, FitResult
    model, obs, sm = toy
    wd = str(tmp_path / "pipe")
    cfg = _config(wd)
    adapted = _through_warmup(model, obs, sm, wd, cfg)
    assert adapted.status == "finished" and adapted.summary_info["finished"]
    monkeypatch.setattr(en, "kinetic_sets", lambda trajs, **kw: _fake_sets(trajs, 1))
    real = en.Engine.discover
    monkeypatch.setattr(en.Engine, "discover", lambda self: False)
    first = explore(adapted)
    assert first.status == "stopped"
    monkeypatch.setattr(en.Engine, "discover", real)
    disc = explore(adapted)
    assert disc.status == "finished" and disc.readiness["n_candidates"] == 1
    fit = sample(disc)
    assert isinstance(fit, FitResult) and fit.complete
    assert fit.combined["weights"] == {0: 1.0}
    th = fit.samples()
    assert th.shape == (SMOKE["exploration"]["n_explore"], model.ndim)   # every sweep
    np.testing.assert_allclose(fit.sample_weight.sum(), 1.0)
    again = load_result(wd, 6)
    np.testing.assert_array_equal(again.samples(), th)
    assert sample(disc).created == fit.created           # read back, not recomputed
    # rerun=True recomputes with unchanged inputs and keeps the earlier outputs as a revision
    n_rev = len(os.listdir(os.path.join(wd, "revisions"))) if os.path.isdir(
        os.path.join(wd, "revisions")) else 0
    fit2 = sample(disc, rerun=True)
    assert fit2.created != fit.created and fit2.complete
    np.testing.assert_array_equal(fit2.samples(), th)    # one set: the same stored ladder
    disc2 = explore(adapted, rerun=True)
    assert disc2.created != disc.created and disc2.status == "finished"
    assert not os.path.exists(os.path.join(wd, "06_sampling.h5"))    # archived with stage 5
    assert len(os.listdir(os.path.join(wd, "revisions"))) == n_rev + 2


def _fake_sets(trajs, n_sets):
    """Stand-in kinetic sets: a median split of the first feature (n_sets 2)
    or one set; the pipeline's later stages run unchanged."""
    allx = np.concatenate(trajs)
    thr = np.median(allx[:, 0])
    labels = [(x[:, 0] > thr).astype(int) if n_sets == 2 else np.zeros(len(x), int) for x in trajs]
    return {"labels": labels, "membership": [np.ones(len(x)) for x in trajs], "n_sets": n_sets,
            "timescales": np.zeros(3), "gap": 0.0, "split_by": "test" if n_sets == 2 else None,
            "weak": [], "shares": [0.5, 0.5] if n_sets == 2 else [1.0]}


@pytest.mark.parametrize("reuse", ["ladder", "runs"])
def test_pipeline_two_regions_end_to_end(toy, tmp_path, monkeypatch, reuse):
    """Two (stand-in) kinetic sets at beta = 1: tree, frozen regions that
    partition the states, anchors and segments (from the exploration ladder,
    or restricted runs), weights that sum to 1 and per-sample weights over the
    stored cold samples; changed freezing rules rerun from the stored lanes."""
    from spased.dev.regional import engine as en
    from spased.dev.regional.stages import explore, sample
    from spased.dev.regional.results import _stage_path
    model, obs, sm = toy
    wd = str(tmp_path / "pipe2")
    monkeypatch.setattr(en, "kinetic_sets", lambda trajs, **kw: _fake_sets(trajs, 2))
    # acc_min 0: the stand-in median split on 4 toy lanes is a poor held-out classification
    # problem (0.56-0.74 by lane); this test checks the stages' plumbing, not the classifier
    over = {"exploration": {"splitting": {"acc_min": 0.0}},
            "sampling": {"ladder_min_frames": 4 if reuse == "ladder" else 10 ** 6}}
    cfg = _config(wd, over)
    adapted = _through_warmup(model, obs, sm, wd, cfg)
    disc = explore(adapted)
    assert disc.status == "finished", disc.assessment
    fit = sample(disc)
    res = fit.combined
    part = disc.partition
    assert "incomplete" not in part, part["incomplete"]
    leaves = part["leaves"]
    assert len(leaves) >= 2, f"the stand-in split did not freeze: {part.get('collapsed')}"
    # partition coverage: every pooled discovery state lies in exactly one leaf region
    files = {"warmup": _stage_path(wd, 4), "exploration": _stage_path(wd, 5),
             "sampling": _stage_path(wd, 6)}
    eng = en.Engine(obs, model, sm, None, str(tmp_path / "pipe2" / "restart" / "engine"), files,
                    {}, {})
    _, kept = eng.frames()
    S = kept["S"].reshape(-1, kept["S"].shape[-1])
    V = kept["V"].reshape(-1)
    inside = np.stack([en._inside(part["regions"][l], S, V) for l in leaves])
    assert np.all(inside.sum(0) == 1)
    sources = set(res.get("sources", {}).values()) - {"empty", None}
    if res["complete"] and sources:
        assert sources == ({"ladder"} if reuse == "ladder" else {"runs"}), res["sources"]
    if res["complete"]:
        assert abs(sum(res["weights"].values()) - 1) < 1e-9
        np.testing.assert_allclose(fit.sample_weight.sum(), 1.0)
        assert fit.samples().shape == (len(res["sample_leaf"]), model.ndim)
        for l in leaves:
            assert np.any(res["sample_leaf"] == l)
    else:
        assert res["weights"] is None and res["unresolved"]
    st = eng.ST
    assert st["confirm"] is not None and st["partition"]["confirm_labels"].shape[1] == len(
        st["confirm"]["lane_cand"])                     # min_candidate_lanes 6 > 4 discovery lanes
    if reuse == "runs":
        # rerun=True redoes stage 6 from the end of exploration: the stage-6 file is archived,
        # the restricted runs start afresh from the same frozen regions
        rows5 = en._n_rec(en._load(str(tmp_path / "pipe2" / "restart" / "engine" /
                                       "exploration_end_ladder.pkl")))
        fit_r = sample(disc, rerun=True)
        st_r = en._load(str(tmp_path / "pipe2" / "restart" / "engine" / "pipeline_state.pkl"))
        assert st_r["restarts"][-1]["stage"] == "exploration end"
        assert st_r["partition"]["leaves"] == leaves
        assert sorted(fit_r.combined.get("sources", {})) == sorted(res.get("sources", {}))
        if fit_r.combined["complete"]:
            assert abs(sum(fit_r.combined["weights"].values()) - 1) < 1e-9
        assert rows5 <= en._n_rec(en._load(str(tmp_path / "pipe2" / "restart" / "engine" /
                                               "explore.pkl")))
        # changed freezing rule (impossible accuracy) on the stored lanes: the root collapses ->
        # one coarse region, gated in stage 6 on the exploration ladder's mixing between its
        # candidates (no earlier GPU stage repeated)
        cfg2 = _config(wd, _merge(over, {"exploration": {"splitting": {"acc_min": 1.01}},
                                         "sampling": {"ladder_min_frames": 4}}))
        disc2 = explore(adapted, config=cfg2)
        part = disc2.partition
        root = part["root"]
        assert part["coarse_root"] and not part["single"] and part["leaves"] == [root]
        fit2 = sample(disc2, config=cfg2)
        again = fit2.combined
        if again["complete"]:
            assert again["weights"] == {root: 1.0} and len(fit2.samples()) > 0
            assert again["sources"][f"mix {root}"] == "ladder"
        else:
            assert again["unresolved"] == [f"mix {root}"]
        st = en._load(str(tmp_path / "pipe2" / "restart" / "engine" / "pipeline_state.pkl"))
        assert st["restarts"][-1]["stage"] == "freeze" and st["settings"]["acc_min"] == 1.01


def test_stage1_emulator_given_differently_is_the_same(tmp_path):
    """Stage 1 identifies the emulator by its contents (2026-11-24): a path to the emulator a saved result used,
    or "build" with the settings it was built with, keeps the saved result; anything else is a new input."""
    import pickle
    from spased.dev.regional.stages import _same_emulator
    from spased.models.photometry_emulator import PhotometryEmulator
    from spased.utils.fingerprint import emulator_fingerprint
    emu = PhotometryEmulator([], ["b"], 0.3, covered={"x": (0.0, 1.0)})
    path = str(tmp_path / "emu.pkl")
    with open(path, "wb") as f:
        pickle.dump(emu, f)
    old = {"emulator_content": emulator_fingerprint(emu), "emulator_build_settings": "S"}
    assert _same_emulator(old, path, "S2")                    # the same file: same, whatever the settings
    assert _same_emulator(old, "build", "S") and not _same_emulator(old, "build", "S2")
    assert not _same_emulator(old, "none", "S")
    other = PhotometryEmulator([], ["b"], 0.3, covered={"x": (0.0, 2.0)})
    with open(path, "wb") as f:
        pickle.dump(other, f)
    assert not _same_emulator(old, path, "S")                 # different contents
    assert _same_emulator({"emulator_content": "none"}, "none", "S")
    assert not _same_emulator({}, "build", "S")               # saved before the records: a new revision
