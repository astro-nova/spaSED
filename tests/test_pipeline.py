"""The global-sampling pipeline (spased.fitting.pipeline) and its numpy pieces.

Unit tests with known answers for the kinetic-set rule (spased.fitting.msm)
and the weight machinery (spased.fitting.hierarchy); then the benchmark-free
end-to-end smoke test on the toy scene of test_replica_exchange.py: every
stage, a stop and resume between stages, sample storage, weight
normalization and partition coverage (the readiness gate of
todo/cleanup_review.md, C4-C6).
"""
import numpy as np
import pytest

from spased.fitting import hierarchy as H
from spased.fitting.msm import kinetic_sets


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
    from spased.fitting.jax_pt import region_constraint, _region_inside_np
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

SMOKE = dict(integrated=False, lift_maxiter=20, n_explore=40, keep_ladder_every=4, keep_every=2,
             n_disc_lanes=4, n_disc=40, disc_burn=5, disc_keep_every=2, msm_lag=1, tica_lag=1,
             n_micro=6, n_cross=1, dwell=1, acc_min=0.8, n_anchor_lanes=4, chunk=10,
             min_settle=10, max_settle=20, anchor_tol=1e9, ladder_tol=1e9, min_tours=0, n_prod=10,
             sample_every=2, block=5, n_boot=5, ladder_patience=20, overlap_min=0.0,
             dominance_boot=5, n_heat_lanes=2, min_candidate_lanes=6)
LADDER = dict(n_replicas=5, warmup_rounds=(16,), step_adapt_sweeps=8, batch_size=4,
              max_tree_depth=3)


def test_futility_rule_and_colder_starts():
    """A flat disagreement far beyond tolerance is futile, a shrinking one is
    not; restricted-run starts come from the hottest rung not hotter than the
    slot (never a hot state at a cold slot)."""
    from spased.fitting import pipeline as pl

    class Fake:
        S = dict(pl.PIPELINE_SETTINGS)

    f, key = Fake(), ("segment", 1)
    f.ST = {"log": [(key, 300 + 100 * i, {"d": 330.0 - i, "se": 3.0}) for i in range(5)]}
    assert pl._Pipeline.futile(f, key)
    f.ST = {"log": [(key, 300 + 100 * i, {"d": 330.0 * 0.6 ** i, "se": 3.0}) for i in range(5)]}
    assert pl._Pipeline.futile(f, key) is None
    f.ST = {"log": [(key, 300, {"d": 330.0, "se": 3.0})]}
    assert pl._Pipeline.futile(f, key) is None                # too few checks
    sb = np.array([0.0065, 0.0466, 0.28, 0.28, 1.0, 1.0])
    q = np.arange(6)
    np.testing.assert_array_equal(pl._Pipeline.nearest_colder(f, q, 0.3, sb), [4, 5])
    np.testing.assert_array_equal(pl._Pipeline.nearest_colder(f, q, 0.28, sb), [2, 3])
    np.testing.assert_array_equal(pl._Pipeline.nearest_colder(f, q[:2], 0.5, sb), [1])


@pytest.fixture
def toy(tmp_path, monkeypatch):
    from test_replica_exchange import _make_scene
    return _make_scene(tmp_path, monkeypatch, ["logmass", "tage", "tau", "logzsol", "dust2"])


def test_pipeline_single_region_with_resume(toy, tmp_path, monkeypatch):
    """Stops after exploration (simulated), resumes, ends with one region,
    weight 1 and the exploration's beta = 1 samples."""
    from spased.fitting import pipeline as pl
    model, obs, sm = toy
    wd = str(tmp_path / "pipe")
    monkeypatch.setattr(pl, "kinetic_sets", lambda trajs, **kw: _fake_sets(trajs, 1))
    real = pl._Pipeline.discover
    monkeypatch.setattr(pl._Pipeline, "discover", lambda self: False)
    first = pl.run_scene_pipeline(obs, model, sm, workdir=wd, settings=SMOKE,
                                  ladder_kwargs=LADDER, verbose=0)
    assert first["status"] == "stopped" and first["stage"] == "discover"
    monkeypatch.setattr(pl._Pipeline, "discover", real)
    res = pl.run_scene_pipeline(obs, model, sm, workdir=wd, ladder_kwargs=LADDER, verbose=0)
    assert res["status"] == "done" and res["complete"]
    assert res["weights"] == {0: 1.0}
    assert res["samples"].shape[1] == model.ndim and len(res["samples"]) > 0
    np.testing.assert_allclose(res["sample_weight"].sum(), 1.0)
    assert res["manifest"]["partition"]["single"]
    again = pl.load_pipeline_result(wd)
    np.testing.assert_array_equal(again["samples"], res["samples"])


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
    stored cold samples."""
    from spased.fitting import pipeline as pl
    from spased.fitting.jax_pt import _region_inside_np
    model, obs, sm = toy
    wd = str(tmp_path / "pipe2")
    monkeypatch.setattr(pl, "kinetic_sets", lambda trajs, **kw: _fake_sets(trajs, 2))
    extra = (dict(ladder_min_frames=4) if reuse == "ladder"
             else dict(ladder_min_frames=10 ** 6))         # no coverage: restricted runs alongside
    # acc_min 0: the stand-in median split on 4 toy lanes is a poor held-out classification
    # problem (0.56-0.74 by lane); this test checks the stages' plumbing, not the classifier
    # (test_freeze_split_and_region_constraints_partition does)
    res = pl.run_scene_pipeline(obs, model, sm, workdir=wd, settings=dict(SMOKE, acc_min=0.0, **extra),
                                ladder_kwargs=LADDER, verbose=0)
    assert res["status"] == "done"
    part = res["partition"]
    assert "incomplete" not in part, part["incomplete"]
    leaves = part["leaves"]
    assert len(leaves) >= 2, f"the stand-in split did not freeze: {part.get('collapsed')}"
    # partition coverage: every kept discovery state lies in exactly one leaf region
    pipe = pl._Pipeline(obs, model, sm, None, wd, None, LADDER, None, 0)
    _, kept = pipe.frames()
    S = kept["S"].reshape(-1, kept["S"].shape[-1])
    V = kept["V"].reshape(-1)
    inside = np.stack([pl._inside(part["regions"][l], S, V) for l in leaves])
    assert np.all(inside.sum(0) == 1)
    sources = set(res.get("sources", {}).values()) - {"empty", None}
    if res["complete"] and sources:
        assert sources == ({"ladder"} if reuse == "ladder" else {"runs"}), res["sources"]
    if res["complete"]:
        assert abs(sum(res["weights"].values()) - 1) < 1e-9
        np.testing.assert_allclose(res["sample_weight"].sum(), 1.0)
        assert res["samples"].shape == (len(res["sample_leaf"]), model.ndim)
        for l in leaves:
            assert np.any(res["sample_leaf"] == l)
    else:
        assert res["weights"] is None and res["unresolved"]
    st = pl._load(pl.os.path.join(wd, "pipeline_state.pkl"))
    assert st["confirm"] is not None and st["partition"]["confirm_labels"].shape[1] == len(
        st["confirm"]["lane_cand"])                     # min_candidate_lanes 6 > 4 discovery lanes
    if reuse == "runs":
        # rerun from the frozen regions on the stored data with an impossible accuracy
        # threshold: the root collapses -> one coarse region, gated in stage 4 on the
        # exploration ladder's mixing between its candidates (no earlier GPU stage repeated)
        again = pl.run_scene_pipeline(obs, model, sm, workdir=wd,
                                      settings={"acc_min": 1.01, "ladder_min_frames": 4},
                                      ladder_kwargs=LADDER, restart_from="freeze", verbose=0)
        assert again["status"] == "done"
        part = again["partition"]
        root = part["root"]
        assert part["coarse_root"] and not part["single"] and part["leaves"] == [root]
        if again["complete"]:
            assert again["weights"] == {root: 1.0} and len(again["samples"]) > 0
            assert again["sources"][f"mix {root}"] == "ladder"
        else:
            assert again["unresolved"] == [f"mix {root}"]
        st = pl._load(pl.os.path.join(wd, "pipeline_state.pkl"))
        assert st["restarts"][-1]["stage"] == "freeze" and st["settings"]["acc_min"] == 1.01
