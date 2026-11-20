"""NRPT with the shared physical kernel (spased.dev.nrpt_physical; design todo/nrpt_shared_kernel.md).

CPU checks: DEO swap acceptance and bookkeeping; round-trip counting on a synthetic index sequence; a known answer on
the linear-Gaussian grid target of test_scalable_metric (cold-rung means and sds; the box is +-5 sd, so the Gaussian
moments are exact); exact stop / resume. Tolerances and run lengths are test parameters, not method settings.
"""
import numpy as np
import pytest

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
                keep_every=5, checkpoint_every=10, seed=3)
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
    with pytest.raises(ValueError):
        nr.NRPTSettings(kind="x")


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
