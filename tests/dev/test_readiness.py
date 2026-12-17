"""Warmup readiness statistics (spased/dev/readiness.py; design todo/nrpt_readiness.md § 5 'Algebra' and the
decision table). numpy only."""
import numpy as np
import pytest

from spased.dev import readiness as rd


def test_block_lengths():
    assert rd.block_lengths(256) == (16, 32)          # the usual final pilot's half: 16 and 8 blocks
    assert rd.block_lengths(128) == (8, 16)           # M3's training half of a 256-sweep source
    assert rd.block_lengths(4) == (2, 4)
    assert rd.block_lengths(3) == (1, 2)


def _exact(n, k, rng):
    """n rows with sample mean exactly 0 and sample covariance (ddof 1) exactly I."""
    X = rng.standard_normal((n, k))
    X -= X.mean(0)
    L = np.linalg.cholesky(np.cov(X.T, ddof=1).reshape(k, k))
    return np.linalg.solve(L, X.T).T


def test_pure_displacement_and_scaled_covariance_give_g_and_h():
    rng = np.random.default_rng(0)
    k = 3
    A = rng.standard_normal((k, k))
    Ca = A @ A.T + k * np.eye(k)
    c = rng.standard_normal(k)
    delta = np.array([0.3, -0.2, 0.5])
    La = np.linalg.cholesky(Ca)
    a = c + delta + (La @ _exact(64, k, rng).T).T                    # window: mean c + delta, covariance Ca
    b = rd.build_rung(rd.whiten(a, c, Ca))
    assert np.isclose(b["g"] ** 2, delta @ np.linalg.solve(Ca, delta))
    assert abs(b["h"]) < 1e-10 and b["full_rank"]
    a4 = c + (2.0 * La @ _exact(64, k, rng).T).T                     # covariance 4 Ca: every sd doubles
    assert np.isclose(rd.build_rung(rd.whiten(a4, c, Ca))["h"], np.log(2.0))


def test_g_and_h_are_invariant_to_a_change_of_collective_coordinates():
    rng = np.random.default_rng(1)
    k = 4
    A = rng.standard_normal((k, k))
    Ca = A @ A.T + np.eye(k)
    c = rng.standard_normal(k)
    a = c + 0.4 + rng.standard_normal((40, k)) @ np.linalg.cholesky(1.7 * Ca).T
    M = rng.standard_normal((k, k)) + 3 * np.eye(k)                  # nonsingular
    b1 = rd.build_rung(rd.whiten(a, c, Ca))
    b2 = rd.build_rung(rd.whiten(a @ M.T, M @ c, M @ Ca @ M.T))
    assert np.isclose(b1["g"], b2["g"]) and np.isclose(b1["h"], b2["h"])


def test_a_ramp_gives_root_twelve_and_a_correlation_flip_is_seen():
    W = 512
    ramp = np.linspace(0.0, 1.0, W)[:, None]
    ro = rd.within_rung(ramp, names=["ramp"])
    assert abs(ro["d_mean"][0] - np.sqrt(12.0)) < 0.05
    rng = np.random.default_rng(2)
    n = W // 2
    z = _exact(n, 2, rng)
    E = np.column_stack([z[:, 0], 0.9 * z[:, 0] + np.sqrt(1 - 0.81) * z[:, 1]])
    z = _exact(n, 2, rng)
    F = np.column_stack([z[:, 0], -0.9 * z[:, 0] + np.sqrt(1 - 0.81) * z[:, 1]])
    ro = rd.within_rung(np.concatenate([E, F]), names=["a", "b"], pair_cols=[0, 1])
    assert np.allclose(ro["d_mean"], 0.0, atol=1e-12) and np.all(ro["d_var"] < 1e-10)
    assert np.isclose(ro["d_corr"][0], 1.8, atol=1e-9)


def test_immobile_and_periodic_traces_are_invalid():
    rng = np.random.default_rng(3)
    X = np.column_stack([rng.standard_normal(256), np.full(256, 2.0)])
    T, det = rd.scores([rd.within_rung(X, names=["free", "stuck"])])
    assert rd.decide(T, det)[0] == "invalid" and "immobile" in " ".join(det["problems"])
    alt = np.tile([1.0, -1.0], 128)[:, None]                         # period two: block means vanish
    T, det = rd.scores([rd.within_rung(alt, names=["alt"])])
    assert rd.decide(T, det)[0] == "invalid" and "periodicity" in " ".join(det["problems"])


def test_information_falls_with_correlation_time():
    rng = np.random.default_rng(4)
    W = 1024
    iid = rng.standard_normal(W)
    ar = np.zeros(W)
    for t in range(1, W):
        ar[t] = 0.95 * ar[t - 1] + rng.standard_normal()
    u_iid = rd.within_rung(iid[:, None])["u"][0]
    u_ar = rd.within_rung(ar[:, None])["u"][0]
    assert u_ar > 3 * u_iid


def test_decision_priority_and_diagnostic_mode():
    T = {"d_mean": 5.0, "d_var": 0.1, "d_corr": 0.1, "g": 9.0, "h": 0.1, "u": 3.0, "u_growth": 0.0}
    det = {"problems": [], "short_record": False}
    scales = {k: 1.0 for k in rd.SCORE_NAMES}
    assert rd.decide(T, det)[0] == "diagnostic"                      # no calibration: nothing acts
    assert rd.decide(T, det, scales, q=2.0)[0] == "drift"            # drift outranks mismatch and information
    assert rd.decide(dict(T, d_mean=1.0), det, scales, q=2.0)[0] == "mismatch"
    assert rd.decide(dict(T, d_mean=1.0, g=1.0), det, scales, q=2.0)[0] == "information_limited"
    assert rd.decide(dict(T, d_mean=1.0, g=1.0, u=1.0), det, scales, q=2.0)[0] == "ready"
    assert rd.decide(dict(T, d_mean=1.0, g=1.0, u=1.0), dict(det, short_record=True), scales,
                     q=2.0)[0] == "information_limited"
    assert rd.decide(T, dict(det, problems=["x"]), scales, q=2.0)[0] == "invalid"


def test_trailing_window_whole_pairs():
    X = np.arange(30)[:, None]
    w, dropped = rd.trailing_window(X)
    assert len(w) == 28 and dropped == 2 and w[0, 0] == 2
    with pytest.raises(ValueError):
        rd.trailing_window(X, W=10)


def test_sigma_from_p():
    assert abs(rd.sigma_from_p(0.0455) - 2.0) < 0.01 and abs(rd.sigma_from_p(0.0027) - 3.0) < 0.01


def test_trend_test_sees_a_drift_and_not_a_stationary_chain():
    rng = np.random.default_rng(5)
    W = 512
    flat = rng.standard_normal((W, 3))
    tr = rd.trend_test(flat, ["a", "b", "c"])
    assert tr["b"] == 16 and tr["batches"] == 32 and tr["sigma_overall"] < 3.0
    ramp = flat + np.linspace(0, 3, W)[:, None] * np.array([0.0, 1.0, 0.0])
    tr = rd.trend_test(ramp, ["a", "b", "c"])
    assert tr["worst"] == "b" and tr["sigma_overall"] > 4.0
    stuck = flat.copy()
    stuck[:, 2] = 1.0
    assert rd.trend_test(stuck, ["a", "b", "c"])["immobile"] == ["c"]


def test_centre_test_distance_and_p():
    rng = np.random.default_rng(6)
    A = rng.standard_normal((4000, 2))
    C = np.cov(A.T)
    ce = rd.centre_test(A, A.mean(0), C)
    assert ce["distance"] < 1e-9 and ce["p"] > 0.99
    ce = rd.centre_test(A, A.mean(0) - np.array([3.0, 0.0]) * A.std(0), C)
    assert abs(ce["distance"] - 3.0) < 0.1 and ce["sigma"] > 2.0 and abs(ce["offset_sd"][0] - 3.0) < 0.1


def test_centre_test_in_the_metric_widths_catches_a_narrow_off_centre_metric():
    """The quasar's case (user 2026-12-17): in the window's own spread the metric's centre looks plausible, in the
    metric's own (too narrow) widths the chain is far away."""
    rng = np.random.default_rng(8)
    A = rng.standard_normal((512, 9)) + 1.0                          # the chain: spread 1, centred 1 sd from the metric
    narrow = 0.05 * np.eye(9)                                        # the metric: centred at 0, sd 0.22
    ce = rd.centre_test(A, np.zeros(9), narrow)
    assert ce["sigma"] > 3.0 and ce["distance"] > 10.0
    assert ce["distance_window_sd"] < 4.0                              # unremarkable in the window's covariance
    assert rd.centre_test(A, A.mean(0), narrow)["sigma"] < 1e-6        # a centred metric is fine whatever its width


def test_check_flags_and_warnings():
    # stationary windows: a false drift alarm at 2 sigma about as often as nominal (4.6%, Bonferroni: fewer)
    flags = [rd.check(A, A, A.mean(0), np.cov(A.T))["drift"]
             for A in (np.random.default_rng(1000 + i).standard_normal((512, 3)) for i in range(400))]
    assert np.mean(flags) < 0.07
    A = np.random.default_rng(7).standard_normal((512, 3))
    assert not rd.check(A, A, A.mean(0), np.cov(A.T))["off_centre"]
    bad = rd.check(A + np.linspace(0, 5, 512)[:, None], A, A.mean(0) + 10.0, np.cov(A.T), ["a", "b", "c"])
    assert bad["drift"] and bad["off_centre"] and len(bad["warnings"]) == 2
    # between the levels (2 < sigma < 3): a warning, no action
    # (one coordinate: the Mahalanobis distance is the sigma; a seed without a trend warning)
    B = np.random.default_rng(100).standard_normal((512, 1))
    near = rd.check(B, B, B.mean(0) + 2.5 * B.std(0), np.cov(B.T).reshape(1, 1))
    assert 2.0 < near["centre"]["sigma"] < 3.0 and not near["off_centre"] and not near["drift"]
    assert len(near["warnings"]) == 1 and "below the action level" in near["warnings"][0]
