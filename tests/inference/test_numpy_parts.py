"""The numpy-only pieces of spased.inference: records (HDF5 and in memory), autocorrelation times and the resolution
rule, the ladder helpers, the pilot rule, the SampleSet. No JAX needed."""
import numpy as np
import pytest

from spased.inference import records, autocorr, ladder, tuning
from spased.inference.samples import SampleSet
from spased.inference.errors import SamplerStop


@pytest.mark.parametrize("kind", ["h5", "memory"])
def test_records_append_flush_and_truncate_to_a_checkpoint(tmp_path, kind):
    if kind == "h5":
        pytest.importorskip("h5py")
    store = records.RecordStore(str(tmp_path / "r.records.h5")) if kind == "h5" else records.MemoryRecords()
    for i in range(5):
        store.append("production", {"V": np.arange(3.0) + i, "rep": np.arange(3, dtype=np.int16),
                                    "S": np.ones((3, 2))})
    store.set_attrs("warmup/round_01", round=1, betas=np.array([0.0, 0.5, 1.0]))
    for _ in range(4):
        store.append("warmup/round_01", {"V": np.zeros(3)})
    store.put_blob("snapshots/00000", {"theta": np.ones((3, 4))}, label="x", gsweep=3)
    counts = store.counts()                                    # what a checkpoint records
    assert counts["production"] == 5 and counts["warmup/round_01"] == 4 and "blob:snapshots/00000" in counts
    for _ in range(3):                                         # written after the checkpoint (a crash)
        store.append("production", {"V": np.zeros(3), "rep": np.zeros(3, np.int16), "S": np.zeros((3, 2))})
    store.put_blob("snapshots/00001", {"theta": np.zeros((3, 4))}, label="y", gsweep=9)
    store.flush()
    store.truncate(counts)                                     # the resume
    r = store.read("production")
    assert r["V"].shape == (5, 3) and r["S"].shape == (5, 3, 2)
    np.testing.assert_allclose(r["V"][-1], np.arange(3) + 4)
    assert store.blobs("snapshots/") == ["snapshots/00000"]
    assert store.attrs("warmup/round_01")["round"] == 1 and store.streams("warmup/") == ["warmup/round_01"]
    np.testing.assert_allclose(store.read("production", rows=[4, 0, 4])["V"][:, 0], [4, 0, 4])
    with pytest.raises(SamplerStop, match=r"production \(5 of 6\)"):       # rows the checkpoint counted are gone
        store.truncate({**counts, "production": 6})
    assert store.read("production")["V"].shape == (5, 3)       # refused before anything is changed
    with pytest.raises(ValueError):                            # a stream keeps its fields
        store.append("production", {"V": np.zeros(3)})


def test_resolution_rule_on_ar1_chains():
    rng = np.random.default_rng(0)
    white = autocorr.assess_trace(rng.normal(size=10000))
    assert white["resolved"] and abs(white["tau_max"] - 0.5) < 0.2
    for phi, n, ok in ((0.999, 4000, False), (0.99, 4000, False), (0.9, 40000, True)):
        x, e = np.zeros(n), rng.normal(size=n)
        for t in range(1, n):
            x[t] = phi * x[t - 1] + e[t]
        a = autocorr.assess_trace(x)
        assert a["resolved"] == ok, (phi, a)
        if not ok:
            assert "window" in a["reason"]
    assert not autocorr.assess_trace(np.ones(50))["resolved"]


def test_tau_estimators_known_answers():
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
        for est in (autocorr.tau_batch_means(x), autocorr.tau_tukey_hanning(x[None, :]),
                    autocorr.tau_geyer_ims(x[None, :])):
            assert abs(est / tau - 1.0) < 0.25, (phi, est, tau)


def test_ladder_respacing_and_round_trips():
    betas = np.array([0.0, 0.1, 0.5, 1.0])
    new = ladder.respace_ladder(betas, np.array([0.2, 0.5, 0.3]), 5)
    assert new[0] == 0 and new[-1] == 1 and np.all(np.diff(new) > 0)
    assert ladder.nearest_slots(new, betas)[0] == 0
    hist = np.array([[0, 1, 2], [1, 0, 2], [1, 2, 0], [0, 2, 1], [2, 1, 0], [0, 1, 2], [1, 2, 0], [0, 1, 2]])
    total, per = ladder.round_trips(hist, 3)
    assert per[0] == 3 and per[1] == 1 and total == per.sum()


def test_pilot_rule_and_its_failure():
    rng = np.random.default_rng(1)
    eps, L = rng.uniform(0, 0.2, 50), rng.integers(1, 20, 50)
    dH = eps ** 2 * 3
    dist, info = tuning.pretune_update(eps, L, dH, np.exp(-dH), eps * L, 20, tuning.PilotRule())
    np.testing.assert_allclose(dist["p"].sum(), 1.0)
    with pytest.raises(SamplerStop):
        tuning.pretune_update(eps, L, dH, np.zeros(50), eps * L, 20, tuning.PilotRule())


def test_sample_set_checks_shapes():
    s = SampleSet(theta=np.zeros((4, 3)), sweep=np.arange(4), traces={"V": np.zeros(10), "q": np.ones(10)},
                  trace_sweep=np.arange(10), quantity_names=["q"])
    assert len(s) == 4
    with pytest.raises(ValueError):
        SampleSet(theta=np.zeros((4, 3)), traces={"V": np.zeros(10), "q": np.ones(9)})
    with pytest.raises(ValueError):
        SampleSet(theta=np.zeros((4, 3)), weight=np.ones(3))


def test_several_chains_are_assessed_together():
    """Independent draws are counted over all chains; one chain that stays apart makes the quantity unresolved; a set keeps
    its chains through ``first``."""
    rng = np.random.default_rng(3)
    M, P, rho = 16, 4000, 0.8
    x = np.zeros((M, P))
    x[:, 0] = rng.normal(size=M)
    for t in range(1, P):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(size=M)
    a = autocorr.assess_trace(x)
    true = M * P * (1 - rho) / (1 + rho)
    assert a["resolved"] and a["n"] == M * P and 0.5 * true < a["ess"] < 1.2 * true
    apart = x.copy()
    apart[3] += 6.0
    b = autocorr.assess_trace(apart)
    assert autocorr.assess_trace(apart[3])["resolved"] and not b["resolved"] and b["ess"] < 100
    s = SampleSet(theta=np.zeros((M * 40, 2)), sweep=np.tile(np.arange(0, P, 100), M), chain=np.repeat(np.arange(M), 40),
                  traces={"V": x.reshape(-1)}, trace_sweep=np.tile(np.arange(P), M), trace_chain=np.repeat(np.arange(M), P))
    f = s.first(1000)
    assert (s.n_sweeps, f.n_sweeps, f.n_chains, len(f)) == (P, 1000, M, M * 10)
    np.testing.assert_array_equal(f.by_chain(f.traces["V"]), x[:, :1000])
    with pytest.raises(ValueError, match="chain"):
        SampleSet(theta=np.zeros((4, 2)), chain=[0, 1, 0, 1])
