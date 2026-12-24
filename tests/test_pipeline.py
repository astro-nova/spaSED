"""The fitting workflow (spased.fitting): configuration layers, revisions and time records, stage-3 starts, and the
five stages end to end on the toy scene with NRPT: a warmup that stops and resumes, a frozen run inspected before
production, production that resumes, extends and restarts from the freeze, a second run and compare_runs, and
results read back. Run lengths and tolerances are test parameters, not method settings."""
import json
import os

import numpy as np
import pytest


# ---------------------------------------------------------------------------
# configuration (numpy + yaml)
# ---------------------------------------------------------------------------

def test_inference_config_refuses_unknown_and_mistyped_keys_and_reads_back(tmp_path):
    from spased.fitting import InferenceConfig
    with pytest.raises(KeyError):
        InferenceConfig.from_dict({"sampler": {"nrpt": {"n_round": 3}}})
    with pytest.raises(TypeError):
        InferenceConfig.from_dict({"sampler": {"nrpt": {"n_rounds": "3"}}})
    with pytest.raises(ValueError):
        InferenceConfig.from_dict({"sampler": {"nrpt": {"kind": "m9"}}})
    with pytest.raises(ValueError):
        InferenceConfig.from_dict({"sampler": {"method": "no_such_sampler"}})
    c = InferenceConfig.from_dict({"sampler": {"nrpt": {"n_rounds": 7}}}, seed=3)
    assert c.sampler_section()["n_rounds"] == 7 and c.seed == 3 and c.method == "nrpt"
    assert c.differences(InferenceConfig.load_default()) == ["sampler.nrpt.n_rounds"]
    path = str(tmp_path / "saved.yaml")
    c.save(path)
    back = InferenceConfig.load(path)
    assert back.resolved() == c.resolved() and back.seed == 3 and InferenceConfig.load(path, seed=5).seed == 5


def test_execution_settings_are_refused_in_the_sampler_section():
    from spased.fitting import InferenceConfig, ExecutionConfig
    from spased.inference.backends import get_backend
    b = get_backend("nrpt")
    sec = InferenceConfig.load_default().sampler_section()
    s = b.settings(sec, ExecutionConfig(keep_every=3, resident=False), seed=5)
    assert s.keep_every == 3 and not s.resident and s.seed == 5
    ident = b.identity(s)
    assert "keep_every" not in ident and "n_production" not in ident and ident["seed"] == 5
    with pytest.raises(KeyError):
        b.settings(dict(sec, keep_every=2), ExecutionConfig(), seed=0)


def test_legacy_config_converts_and_keeps_the_stage_fingerprints():
    """Stage 1-3 results saved before 2026-12-17 hold the old PipelineConfig: it is read through the frozen copy,
    converted, and the sections stages 1-3 fingerprint are the same (saved results are reused)."""
    from spased.dev.regional.config import BasicConfig, SamplingConfig, PipelineConfig
    from spased.fitting.config import FitConfig
    from spased.fitting.results import _Unpickler, _upgrade_config
    from spased.fitting.stages import _section
    from spased.utils.fingerprint import fingerprint
    old = PipelineConfig(BasicConfig(workdir="w", integrated_error_floor=0.03, seed=4, report_fields=["logmass"]),
                         SamplingConfig.load_default())
    new = FitConfig.from_legacy(old)
    assert new.seed == 4 and new.science.integrated_error_floor == 0.03 and new.execution.workdir == "w"
    for sec in ("emulator", "integrated", "initialization"):
        assert fingerprint(_section(new, sec)) == fingerprint({sec: old.sampling.resolved()[sec]})
    import io
    import pickle
    u = _Unpickler(io.BytesIO(pickle.dumps(0)))
    assert u.find_class("spased.fitting.config", "PipelineConfig") is PipelineConfig

    class R:
        pass
    r = R()
    r.config = old
    assert isinstance(_upgrade_config(r).config, FitConfig)


def test_revisions_move_runs_and_drop_their_time(tmp_path):
    """A stage 1-3 revision moves every run (they depend on it) and the old six-stage files; a run revision moves
    only that run; the archived stages' time leaves the fit's total."""
    from spased.fitting import stages as stg
    wd = str(tmp_path)
    path = os.path.join(wd, "restart", "time_used.json")
    os.makedirs(os.path.join(wd, "runs", "main"))
    os.makedirs(os.path.join(wd, "runs", "second"))
    os.makedirs(os.path.join(wd, "restart", "engine"))
    (tmp_path / "05_exploration.h5").write_bytes(b"x")
    json.dump({"seconds": 100.0, "by_stage": {"1": 10.0, "2": 10.0, "3": 10.0, "4:main": 30.0, "5:main": 20.0,
                                              "4:second": 20.0}}, open(path, "w"))
    stg._archive_run(wd, "second", note="test")
    assert not os.path.exists(os.path.join(wd, "runs", "second")) and os.path.exists(os.path.join(wd, "runs", "main"))
    assert "4:second" not in json.load(open(path))["by_stage"]
    dest = stg._archive(wd, range(3, 4), note="test")
    assert not os.path.exists(os.path.join(wd, "runs")) and os.path.exists(os.path.join(dest, "runs", "main"))
    assert os.path.exists(os.path.join(dest, "05_exploration.h5")) and os.path.exists(os.path.join(dest, "restart",
                                                                                                 "engine"))
    rec = json.load(open(path))
    assert rec["by_stage"] == {"1": 10.0, "2": 10.0} and rec["seconds"] == 20.0


def test_stage1_emulator_given_differently_is_the_same(tmp_path):
    import pickle
    from spased.fitting.stages import _same_emulator
    from spased.models.photometry_emulator import PhotometryEmulator
    from spased.utils.fingerprint import emulator_fingerprint
    emu = PhotometryEmulator([], ["b"], 0.3, covered={"x": (0.0, 1.0)})
    path = str(tmp_path / "emu.pkl")
    with open(path, "wb") as f:
        pickle.dump(emu, f)
    old = {"emulator_content": emulator_fingerprint(emu), "emulator_build_settings": "S"}
    assert _same_emulator(old, path, "S2")
    assert _same_emulator(old, "build", "S") and not _same_emulator(old, "build", "S2")
    assert not _same_emulator(old, "none", "S")
    assert not _same_emulator({}, "build", "S")


# ---------------------------------------------------------------------------
# the workflow on the toy scene
# ---------------------------------------------------------------------------

jax = pytest.importorskip("jax")

SMOKE = {"initialization": {"lift_maxiter": 20, "optimize_maxiter": 20},
         "sampler": {"nrpt": {"n_rounds": 3, "min_round_sweeps": 2, "n_chains_initial": 4, "n_reference": 128, "batch_size": 4,
                              "n_production": 20}}}          # max_collisions stays: without it a barely warmed-up rung reflects 1e7 times a sweep


@pytest.fixture
def toy(tmp_path, monkeypatch):
    from toy_scene import make_toy_scene
    return make_toy_scene(tmp_path, monkeypatch, ["logmass", "tage", "tau", "logzsol", "dust2"])


def _config(wd, seed=0, **ex):
    from spased.fitting import FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig
    return FitConfig(science=ScienceConfig(report_quantities=["log_mass_formed", "mw_age"]),
                     inference=InferenceConfig.from_dict(SMOKE, seed=seed),
                     execution=ExecutionConfig(workdir=wd, checkpoint_every=5, keep_every=2, **ex))


def _through_initialization(model, obs, wd, cfg):
    from spased.fitting import prepare_model, fit_integrated, initialize_model
    prepared = prepare_model(obs, model=model, emulator="none", config=cfg)
    assert prepared.checks["sampler reference"]["status"] == "passed"
    assert prepared.preflight["free values"] == model.ndim
    integ = fit_integrated(prepared, source=None)
    return prepared, initialize_model(prepared, integ, method="configured")


def test_custom_init_map_and_joint_refinement(toy, tmp_path):
    from spased.fitting import prepare_model, fit_integrated, initialize_model
    from spased.fitting.integrated import fit_amplitudes, amplitude_names
    model, obs, sm = toy
    wd = str(tmp_path / "init")
    cfg = _config(wd)
    prepared = prepare_model(obs, model=model, emulator="none", config=cfg)
    integ = fit_integrated(prepared, source=None)
    lay = model.layout
    shp = tuple(lay.spec("dust2").shape)
    lo, hi = (np.asarray(x, float).reshape(shp) for x in lay.field_bounds("dust2"))
    dmap = lo + (0.25 + 0.5 * np.linspace(0.0, 1.0, int(np.prod(shp))).reshape(shp)) * (hi - lo)
    init = initialize_model(prepared, integ, method="configured", custom_init_map={"dust2": dmap}, refine=False)
    np.testing.assert_allclose(lay.unpack(init.original[-1], xp=np)["dust2"], dmap)
    assert init.best_index == len(init.starts) - 1 and init.start("best")[1] == init.best_index
    with pytest.raises(ValueError):
        initialize_model(prepared, integ, method="configured", custom_init_map={"dust2": hi.max() + 1.0},
                         refine=False, rerun=True)
    with pytest.raises(ValueError):
        initialize_model(prepared, integ, refine="everything")
    with pytest.warns(FutureWarning, match="deprecated"), pytest.raises(ValueError):     # no integrated fit here
        initialize_model(prepared, integ, method="dynesty_dispersed")
    amps = sorted(amplitude_names(model, model.components))
    th0 = init.original[-1]
    _, _, out = fit_amplitudes(model, prepared.observations, model.components, th0[None], maxiter=3, progress=False,
                               fields=amps[:1])
    assert out[0]["fields"] == amps[:1]
    # from far too bright, the first trial step puts every pixel on its lower bound; a start whose float32 rounding lands
    # just outside it (prior -inf) must still be refined
    name, f32 = amps[0], np.float32
    ix = np.arange(model.ndim)[model.theta_index[name]]
    lo, hi, sc = (np.asarray(b, float)[ix][0] for b in (*model.layout.bounds(), model.layout.prior_scales()))
    out_of_box = [c for c in np.linspace(hi - 0.3 * (hi - lo), hi - 0.1 * (hi - lo), 400)
                  if f32(c) + f32(sc) * f32((lo - c) / sc) < f32(lo)]
    th1 = np.array(th0, float)
    th1[ix] = out_of_box[0]
    th2, lnp, out = fit_amplitudes(model, prepared.observations, model.components, th1[None], maxiter=50, progress=False,
                                   fields=[name])
    assert out[0]["lnp_after"] > out[0]["lnp_before"] and not np.array_equal(th2[0][ix], th1[ix])
    # the default refinement goes on from the amplitude fit
    kw = dict(method="configured", custom_init_map={"dust2": dmap}, rerun=True)
    one = initialize_model(prepared, integ, refine="amplitudes", **kw)
    both = initialize_model(prepared, integ, **kw)
    assert both.lnp_after[-1] > one.lnp_after[-1] and both.outcomes[-1]["fields"] == sorted(lay.free_names)
    lo, hi = lay.bounds()
    assert np.all((both.best_start > lo) & (both.best_start < hi))


@pytest.mark.parametrize("u", [-40.0, 40.0])
def test_a_reference_on_the_prior_bounds_is_finite(toy, u, monkeypatch):
    """Re-centring on an optimum at a bound: the transform's float32 rounding must not leave the prior's support."""
    model, obs, sm = toy
    lo, hi = model.layout.bounds()
    eps = np.float32(1e-6)
    import spased.models.bounds as bounds
    original = bounds.BoundTransform.jax_functions

    def rounded(self, dtype):                               # one ulp outward, as happens for some bounds
        constrain, unconstrain, ldj = original(self, dtype)
        return (lambda v: constrain(v) * (1 + np.sign(u) * eps)), unconstrain, ldj
    monkeypatch.setattr(bounds.BoundTransform, "jax_functions", rounded)
    lp, _, _ = model.build_log_posterior_fn(obs, sm, spatial_priors=model.spatial_priors,
                                            u_ref=np.full(model.ndim, u, np.float32))
    assert np.isfinite(lp.physical.lnp_offset)


def _again(model, order=None, **init):
    """The toy model declared again: its spatial parameters in another order, or other ``init`` values."""
    from spased.models import Model
    lay = model.layout

    def entry(n):
        spec = lay.spec(n)
        return {"N": spec.n, "isfree": spec.free, "init": init.get(n, spec.init), "prior": spec.prior, "units": spec.units}
    return Model.from_configs({n: entry(n) for n in lay.shared_names}, {n: entry(n) for n in order or lay.spatial_names},
                              model.pixel_grid, components=model.components, verbose=False)


def test_saved_stages_follow_the_parameter_order_and_the_start_values(toy, tmp_path, capsys):
    """theta is stored without names, so another order or another configured start must not load the old stages;
    unchanged inputs must, also when they were saved before the two were part of the fingerprints (2026-12-23)."""
    from spased.fitting import prepare_model, initialize_model, load_result
    from spased.fitting.stages import _model_inputs_fingerprint, _section
    from spased.utils.fingerprint import fingerprint
    model, obs, sm = toy
    wd = str(tmp_path / "wf")
    cfg = _config(wd)

    def stages(m):
        prepared = prepare_model(obs, model=m, emulator="none", config=cfg)
        return prepared, initialize_model(prepared, None, method="configured", refine=False, config=cfg)
    first = stages(model)
    assert [r.created for r in stages(_again(model))] == [r.created for r in first]
    # the same two results as saved before
    old1, old3 = load_result(wd, 1), load_result(wd, 3)
    old1.inputs["fingerprint"] = fingerprint(_model_inputs_fingerprint(model, first[0].observations), "none",
                                             _section(cfg, "emulator"), cfg.science.integrated_error_floor)
    del old1.inputs["parts"]["parameter order"]
    old3.inputs["fingerprint"] = fingerprint(old1.inputs["fingerprint"], None, "configured", None, False,
                                             _section(cfg, "initialization"), cfg.seed)
    old1.save(), old3.save()
    assert [r.created for r in stages(_again(model))] == [r.created for r in first]
    # another start value: stage 1 stays, stage 3 starts there
    p, i = stages(_again(model, tau=2.0))
    assert p.created == first[0].created and i.created != first[1].created
    np.testing.assert_allclose(i.best_start[p.model.theta_index["tau"]], 2.0)
    # another order: nothing is reused, and the message names the reason
    order = ["logmass", "tau", "tage", "logzsol", "dust2"]
    capsys.readouterr()
    p, i = stages(_again(model, order))
    assert "changed parameter order)" in capsys.readouterr().out
    assert p.created != first[0].created and list(p.model.layout.free_names) == order
    np.testing.assert_allclose(i.best_start[p.model.theta_index["tage"]], 3.0)


def test_a_fit_result_keeps_its_own_samples(tmp_path, monkeypatch):
    """After an extension the earlier result still returns its own sweeps; a run cut short or replaced is refused."""
    from spased.fitting import FitResult
    from spased.inference import backends
    from spased.inference.samples import SampleSet
    chain = {"V": np.random.default_rng(0).normal(size=20)}

    class Stub(backends.SamplerBackend):
        """A run whose production is ``chain["V"]``, with every fifth state kept."""
        def state(self, run_dir):
            return chain

        def sample_set(self, state, label=""):
            n = len(state["V"])
            return SampleSet(theta=np.arange(n)[::5, None], sweep=np.arange(n)[::5], traces={"V": state["V"]},
                             trace_sweep=np.arange(n))
    monkeypatch.setitem(backends.BACKENDS, "stub", Stub())
    first = Stub().sample_set(chain)
    res = FitResult(str(tmp_path), None, None, "main", "stub", [], [], {}, None, {"sweeps": 20},
                    sample_digest=first.digest())

    def samples():
        res._cache.clear()
        return res.samples()
    chain["V"] = np.append(chain["V"], np.zeros(30))                   # extended
    assert len(Stub().sample_set(chain)) == 10 and len(samples()) == 4
    np.testing.assert_array_equal(samples().traces["V"], first.traces["V"])
    chain["V"] = chain["V"][:10]
    with pytest.raises(RuntimeError, match="holds 10"):
        samples()
    chain["V"] = np.ones(50)
    with pytest.raises(RuntimeError, match="restarted"):
        samples()


@pytest.mark.parametrize("production, chains", [("chains", 4), ("ladder", 1)])
def test_workflow_end_to_end_with_resume_extension_rerun_and_a_second_run(toy, tmp_path, monkeypatch, production, chains):
    """The default, explore then sample (batch_size 4: four chains), and the ladder's own states."""
    monkeypatch.setitem(SMOKE["sampler"]["nrpt"], "production", production)
    from spased.fitting import warmup, fit, load_result, compare_runs, WarmupResult, FitResult
    from spased.fitting.results import run_dir
    model, obs, sm = toy
    wd = str(tmp_path / "wf")
    cfg = _config(wd)
    prepared, initial = _through_initialization(model, obs, wd, cfg)
    # warmup stopped by a one-second allowance, then continued
    short = _config(wd, max_call_minutes=1.0 / 60.0)
    first = warmup(initial, config=short)
    assert isinstance(first, WarmupResult)
    adapted = warmup(initial, config=cfg) if first.status != "finished" else first
    assert adapted.status == "finished" and adapted.frozen
    assert os.path.exists(os.path.join(run_dir(wd, "main"), "frozen.pkl"))
    assert adapted.quantity_names == ["log_mass_formed", "mw_age"]
    assert adapted.summary["warmup_traces"]["log_mass_formed"].size > 0
    assert warmup(initial, config=cfg).created == adapted.created          # read back, not recomputed
    # production
    post = fit(adapted)
    assert isinstance(post, FitResult) and post.status == "finished"
    s = post.samples()
    assert s.theta.shape == (10 * chains, model.ndim) and s.n_sweeps == 20 and s.n_chains == chains   # keep_every 2, every sweep traced
    assert post.production.get("chains", 1) == chains and post.production["sweeps"] == 20
    names = [r["quantity"] for r in post.rows]
    assert names[:2] == ["log_mass_formed", "mw_age"] and names[-1] == "V"
    assert all(r["source"] == "every production sweep" for r in post.rows)
    assert "assessment" in post.quantity_table().columns
    ex = post.export(quantities=["log_mass_formed"])
    assert ex["theta"].shape == s.theta.shape and ex["quantities"]["log_mass_formed"].shape == (10 * chains,)
    assert fit(adapted).created == post.created                             # nothing more requested: read back
    # extension: the same chain continues
    longer = fit(adapted, n_production=30)
    assert longer.production["sweeps"] == 30
    np.testing.assert_allclose(longer.samples().first(20).traces["V"], s.traces["V"], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(post.samples().theta, s.theta)
    assert longer.report()
    with pytest.raises(ValueError):
        fit(adapted, n_production=10)                                       # below the sweeps done
    # rerun from the freeze: the same frozen chain again, the earlier production kept as a revision
    again = fit(adapted, rerun=True, n_production=20)
    np.testing.assert_allclose(again.samples().traces["V"], s.traces["V"], rtol=1e-6, atol=1e-6)
    assert any("runs" in os.listdir(os.path.join(wd, "revisions", r)) for r in os.listdir(os.path.join(wd,
                                                                                                    "revisions")))
    # results read back
    back = load_result(wd, 5, run="main")
    assert back.production["sweeps"] == 20 and back.samples().theta.shape == (10 * chains, model.ndim)
    # the method may not change between warmup and fit
    other = _config(wd)
    other.inference = type(cfg.inference).from_dict({"sampler": {"nrpt": dict(SMOKE["sampler"]["nrpt"],
                                                                              n_rounds=4)}})
    with pytest.raises(ValueError, match="differ from the warmup"):
        fit(adapted, config=other)
    # a second run (another seed) alongside, compared without pooling
    cfg2 = _config(wd, seed=1)
    adapted2 = warmup(initial, run="second", config=cfg2)
    post2 = fit(adapted2)
    assert post2.run == "second" and os.path.isdir(run_dir(wd, "second"))
    assert "second d" in compare_runs([again, post2]).columns


def test_lockstep_nested_sampling_keeps_the_evidence_and_reports_errors():
    """Stage 2's side-by-side proposals (``run_nested(batch=...)``): a Gaussian's known evidence, and a failing likelihood
    raises instead of leaving the other proposals waiting."""
    dynesty = pytest.importorskip("dynesty")
    from spased.fitting.integrated import _Lockstep
    n, s, calls = 4, 0.05, []

    def many(X):
        calls.append(len(X))
        return [float(v) for v in -0.5 * np.sum((X - 0.4) ** 2, 1) / s**2 - n * np.log(s * np.sqrt(2 * np.pi))]
    pool = _Lockstep(32)
    sampler = dynesty.NestedSampler(pool.batched(many), pool.batched(lambda U: U), n, nlive=200, sample="rwalk", pool=pool, queue_size=32,
                                    rstate=np.random.default_rng(1), use_pool={"update_bound": False})
    sampler.run_nested(dlogz=0.1, print_progress=False)
    assert abs(sampler.results.logz[-1]) < 4 * sampler.results.logzerr[-1]       # the likelihood is normalized: ln Z = 0
    assert np.mean(calls) > 16                                                   # they are evaluated together
    with pytest.raises(ZeroDivisionError):
        pool.map(pool.batched(lambda X: 1 / 0), np.zeros((40, n)))
    pool.close()
