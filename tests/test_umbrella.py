"""Restrained windows along a CV (U0: jax_pt bias hook + jax_umbrella).

- the per-lane biased kernel samples the hand-built biased target (density
  identity, restrained Gaussian moments with re-adapted step sizes and
  metric, unbiased V in the records, refusals);
- MBAR recovers known free-energy differences and a region probability of
  a double well from independent window draws;
- a hidden bimodal coordinate independent of the CV, with each start set
  trapped in one of its modes, fails the scan (and passes when both start
  sets mix it);
- the CV rule and the window centres on a synthetic replica-exchange record;
- the name-free quench direction recovers a hidden offset combination across
  chains (held out on new chains), the next one once the first is excluded,
  and finds nothing slow without offsets.
"""
import numpy as np
import pytest

from spased.fitting.jax_umbrella import (mbar, overlap_matrix, umbrella_analysis, select_cv,
                                         window_centers, front_slot, tau_int, _restraint_u,
                                         quench_direction, ratio_along)


# ---------------------------------------------------------------------------
# NumPy: MBAR, the analysis and the CV rule
# ---------------------------------------------------------------------------

def _double_well(n_grid=20001, h=6.0, tilt=0.4):
    """Unnormalized p(s) = exp(-h (s^2 - 1)^2 + tilt s) on a grid (barrier ~h nats)."""
    s = np.linspace(-2.6, 2.6, n_grid)
    return s, -h * (s ** 2 - 1) ** 2 + tilt * s


def _window_draws(rng, s_grid, logp, centers, kappa, n):
    """Exact independent draws from p(s) exp(-kappa (s - c)^2 / 2) per window."""
    out = []
    for c, k in zip(centers, kappa):
        lw = logp - 0.5 * k * (s_grid - c) ** 2
        w = np.exp(lw - lw.max())
        cdf = np.cumsum(w)
        cdf /= cdf[-1]
        out.append(np.interp(rng.uniform(size=n), cdf, s_grid))
    return np.asarray(out)                                  # (W, n)


def test_mbar_free_energies_and_region_probability():
    rng = np.random.default_rng(0)
    s_grid, logp = _double_well()
    W = 14
    centers = np.linspace(-1.8, 1.8, W)
    ds = centers[1] - centers[0]
    kappa = np.full(W, 1.0 / ds ** 2)
    n = 1500
    X = _window_draws(rng, s_grid, logp, centers, kappa, n)
    s = X.ravel()
    u = _restraint_u(s, centers, kappa)
    f, lw = mbar(u, np.full(W, n))
    # exact f_k - f_0 = -ln(Z_k / Z_0), Z_k = int p(s) exp(-u_k(s)) ds
    ds_g = s_grid[1] - s_grid[0]
    lZ = np.array([np.log(np.sum(np.exp(logp - 0.5 * k * (s_grid - c) ** 2)) * ds_g)
                   for c, k in zip(centers, kappa)])
    np.testing.assert_allclose(f, -(lZ - lZ[0]), atol=0.08)
    O = overlap_matrix(u, np.full(W, n), f)
    np.testing.assert_allclose(O.sum(axis=1), 1.0, atol=1e-8)
    assert min(O[i, i + 1] for i in range(W - 1)) > 0.03
    # the analysis: two independent chains per window, one summary (the CV)
    rng2 = np.random.default_rng(1)
    X2 = _window_draws(rng2, s_grid, logp, centers, kappa, n)
    S = np.stack([X, X2], axis=1).reshape(2 * W, n).T[:, :, None]        # (n, 2W, 1)
    win = np.repeat(np.arange(W), 2)
    grp = np.tile([0, 1], W)
    out = umbrella_analysis(S, 0, centers[win], kappa[win], win, grp, names=["s"],
                            block=50, n_boot=100, verbose=False)
    assert out["verdict"] == "pass", out["reasons"]
    assert len(out["boundaries"]) == 1
    b = out["boundaries"][0]
    p_exact = np.exp(logp - logp.max())
    p_exact = p_exact[s_grid < b].sum() / p_exact.sum()
    assert abs(out["prob"][0] - p_exact) < max(3 * out["prob_sd"][0], 0.02), \
        (out["prob"][0], p_exact, out["prob_sd"][0])


def _hidden_coordinate_scan(trapped, seed=2):
    rng = np.random.default_rng(seed)
    s_grid = np.linspace(-4, 4, 8001)
    logp = -0.5 * s_grid ** 2                       # the CV: a standard normal
    W, n = 10, 600
    centers = np.linspace(-2.5, 2.5, W)
    kappa = np.full(W, 1.0 / (centers[1] - centers[0]) ** 2)
    win = np.repeat(np.arange(W), 2)
    grp = np.tile([0, 1], W)
    s = np.concatenate([_window_draws(rng, s_grid, logp, centers, kappa, n) for _ in (0, 1)])
    s = s.reshape(2, W, n).transpose(1, 0, 2).reshape(2 * W, n).T             # (n, 2W)
    # hidden y, independent of s, modes at -2 / +2 (equal weight)
    if trapped:          # each start set stays in one mode
        mode = np.where(grp == 0, -2.0, 2.0)[None, :]
    else:                # every chain visits both modes
        mode = np.where(rng.uniform(size=(n, 2 * W)) < 0.5, -2.0, 2.0)
    y = mode + 0.3 * rng.standard_normal((n, 2 * W))
    S = np.stack([s, y], axis=2)
    return umbrella_analysis(S, 0, centers[win], kappa[win], win, grp, names=["s", "y"],
                             block=30, n_boot=60, verbose=False)


def test_hidden_bimodal_coordinate_fails_the_scan():
    out = _hidden_coordinate_scan(trapped=True)
    assert out["verdict"] == "fail"
    assert any("y" in r for r in out["reasons"])
    assert np.all(np.abs(out["within_z"][:, 1]) > out["z_limit_within"])
    # the CV itself does not show it: its profile has one well
    assert len(out["boundaries"]) == 0
    mixed = _hidden_coordinate_scan(trapped=False)
    assert mixed["verdict"] == "pass", mixed["reasons"]


def test_relaxing_or_slow_summaries_are_not_hysteresis():
    """Start sets that converge (a gap decaying within the run) and a summary
    slower than the run are inconclusive, never a fail; the autocorrelation-
    aware errors keep a slow AR(1) summary from looking like a disagreement."""
    rng = np.random.default_rng(4)
    W, n = 8, 400
    centers = np.linspace(-1.5, 1.5, W)
    kappa = np.full(W, 1.0 / (centers[1] - centers[0]) ** 2)
    win = np.repeat(np.arange(W), 2)
    grp = np.tile([0, 1], W)
    s_grid = np.linspace(-4, 4, 8001)
    s = np.concatenate([_window_draws(rng, s_grid, -0.5 * s_grid ** 2, centers, kappa, n)
                        for _ in (0, 1)]).reshape(2, W, n).transpose(1, 0, 2).reshape(2 * W, n).T
    t = np.arange(n)[:, None]
    # relaxing: the two start sets begin at -/+3 and converge with time constant 40 sweeps
    y = np.where(grp == 0, -3.0, 3.0)[None, :] * np.exp(-t / 40.0) + 0.3 * rng.standard_normal((n, 2 * W))
    out = umbrella_analysis(np.stack([s, y], 2), 0, centers[win], kappa[win], win, grp,
                            names=["s", "y"], block=20, n_boot=40, verbose=False)
    assert out["verdict"] == "inconclusive", out["reasons"]
    assert any(k in r for r in out["reasons"]
               for k in ("stationary", "relaxing", "too slow", "not testable"))
    assert (out["drifting"][:, 1].any() or out["stationarity_untestable"][1]
            or not out["assessable"][1])
    # slow: an AR(1) summary with tau ~ 400 sweeps (about the run length), same law for both sets
    ar = np.zeros((n, 2 * W))
    for i in range(1, n):
        ar[i] = 0.995 * ar[i - 1] + 0.1 * rng.standard_normal(2 * W)
    out = umbrella_analysis(np.stack([s, ar], 2), 0, centers[win], kappa[win], win, grp,
                            names=["s", "slow"], block=20, n_boot=40, verbose=False)
    assert out["verdict"] == "inconclusive", out["reasons"]
    assert any("too slow" in r or "stationary" in r for r in out["reasons"])


def test_offset_on_untestable_summary_is_not_hysteresis():
    """A stable start-set offset on a summary with 5 <= n / tau < 10 (assessable, but 5 tau does
    not fit before the last half, so stationarity is not testable) is 'not yet a hysteresis
    reading': inconclusive, never fail. The same offset on a fast summary fails. tau is given
    to the analysis (the decision logic, separately from the estimator, whose noise near the
    n = 10 tau boundary decides which side a real summary lands on)."""
    rng = np.random.default_rng(7)
    W, n = 8, 400
    centers = np.linspace(-1.5, 1.5, W)
    kappa = np.full(W, 1.0 / (centers[1] - centers[0]) ** 2)
    win = np.repeat(np.arange(W), 2)
    grp = np.tile([0, 1], W)
    s_grid = np.linspace(-4, 4, 8001)
    s = np.concatenate([_window_draws(rng, s_grid, -0.5 * s_grid ** 2, centers, kappa, n)
                        for _ in (0, 1)]).reshape(2, W, n).transpose(1, 0, 2).reshape(2 * W, n).T
    phi = 0.97                                     # tau ~ 66: n / tau ~ 6
    ar = np.zeros((n, 2 * W))
    ar[0] = rng.standard_normal(2 * W)
    for i in range(1, n):
        ar[i] = phi * ar[i - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(2 * W)
    off = np.where(grp == 0, 0.0, 3.0)[None, :]
    out = umbrella_analysis(np.stack([s, ar + off], 2), 0, centers[win], kappa[win], win, grp,
                            names=["s", "y"], block=20, n_boot=30, tau=[1.0, 66.0], verbose=False)
    assert out["assessable"][1] and out["stationarity_untestable"][1]
    assert out["verdict"] == "inconclusive", out["reasons"]
    assert any("not yet a hysteresis" in r for r in out["reasons"])
    fast = off + 0.3 * rng.standard_normal((n, 2 * W))
    out = umbrella_analysis(np.stack([s, fast], 2), 0, centers[win], kappa[win], win, grp,
                            names=["s", "y"], block=20, n_boot=30, verbose=False)
    assert out["verdict"] == "fail", out["reasons"]


def test_stationary_slow_summary_is_not_flagged_as_drift():
    """Calibration of the stationarity check: stationary AR(1) chains with tau ~ 40 sweeps
    (n = 500, 32 chains; U2's situation) are not flagged as drifting, and the scan passes."""
    rng = np.random.default_rng(6)
    W, n = 16, 500
    centers = np.linspace(-2.0, 2.0, W)
    kappa = np.full(W, 1.0 / (centers[1] - centers[0]) ** 2)
    win = np.repeat(np.arange(W), 2)
    grp = np.tile([0, 1], W)
    s_grid = np.linspace(-5, 5, 10001)
    s = np.concatenate([_window_draws(rng, s_grid, -0.5 * s_grid ** 2, centers, kappa, n)
                        for _ in (0, 1)]).reshape(2, W, n).transpose(1, 0, 2).reshape(2 * W, n).T
    phi = 0.95                                     # tau = (1 + phi) / (1 - phi) = 39
    ar = np.zeros((n, 2 * W))
    ar[0] = rng.standard_normal(2 * W)            # started in the stationary distribution
    for i in range(1, n):
        ar[i] = phi * ar[i - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal(2 * W)
    out = umbrella_analysis(np.stack([s, ar], 2), 0, centers[win], kappa[win], win, grp,
                            names=["s", "ar"], block=25, n_boot=40, verbose=False)
    assert 15 < out["tau"][1] < 100, out["tau"]
    assert not out["drifting"].any(), out["reasons"]
    assert out["verdict"] == "pass", out["reasons"]


def test_kappa_rule_ignores_chains_in_transit():
    """A window with one settled chain and one still far away is not raised;
    a window whose chains both sit displaced is."""
    from spased.fitting.jax_umbrella import window_check, adjust_kappa
    rng = np.random.default_rng(5)
    n = 20
    c = np.array([0.0, 0.0, 1.0, 1.0])     # window spacing 1; chains 0, 1 in window 0, 2, 3 in window 1
    s = c[None, :] + 0.02 * rng.standard_normal((n, 4))
    s[:, 1] += 2.5                          # window 0: one chain in transit, one settled
    s[:, 2:] += 2.0                         # window 1: both displaced by two spacings
    S = np.zeros((n, 5, 1))
    S[:, 1:, 0] = s
    res = {"bias": {"cv": np.array([0]), "center": np.concatenate([[0.0], c])[:, None],
                    "kappa": np.concatenate([[0.0], np.ones(4)])[:, None],
                    "window": np.array([-1, 0, 0, 1, 1]), "group": np.array([-1, 0, 1, 0, 1])},
           "summaries": S, "acceptance": np.full((n, 5), 0.9), "seconds": np.ones(n),
           "step_size": np.full(5, 0.05)}
    chk = window_check(res, verbose=False)
    kap, raised = adjust_kappa(chk)
    assert raised.tolist() == [1], raised
    np.testing.assert_allclose(kap[1], 2.0 * 2.0, rtol=0.05)       # 2 kappa |d| / ds


def _synthetic_pt_record(seed=3, n=4000, N=6):
    """Replica identities with origin groups, per-slot summaries in which
    summary 1 carries the origin at slot 2, and a slow summary 2 at beta = 1."""
    rng = np.random.default_rng(seed)
    ident = np.empty((n, N), dtype=int)
    perm = np.arange(N)
    for t in range(n):
        k = rng.integers(0, N - 1)                 # one random neighbour swap per sweep
        perm[[k, k + 1]] = perm[[k + 1, k]]
        ident[t] = perm
    from spased.fitting.jax_umbrella import origin_labels
    lab = origin_labels({"identity": ident})
    sw = np.arange(0, n, 5)
    S = rng.standard_normal((len(sw), N, 3))
    S[:, 2, 1] += 2.0 * (lab[sw, 2] == 0)          # origin memory in summary 1 at slot 2
    top = rng.standard_normal((n, 3))
    ar = np.zeros(n)
    for t in range(1, n):
        ar[t] = 0.97 * ar[t - 1] + rng.standard_normal()
    top[:, 2] = ar                                  # slow at beta = 1
    return {"identity": ident, "summaries": S, "summary_sweeps": sw, "top_summaries": top,
            "summary_names": ["a", "b", "c"]}


def test_cv_rule_and_window_centers():
    res = _synthetic_pt_record()
    k, fup = front_slot(res)
    assert 1 <= k <= 4 and np.all((fup[1:-1] >= 0) & (fup[1:-1] <= 1))
    sel = select_cv(res, 2)
    assert sel["rule"] == "origin" and sel["name"] == "b", sel
    top = select_cv(res, 5)
    assert top["rule"] == "tau_int" and top["name"] == "c", top
    assert tau_int(res["top_summaries"][:, 2]) > 10 * tau_int(res["top_summaries"][:, 0])
    c, kap, ds = window_centers(res, 2, 0, n_windows=16)
    np.testing.assert_allclose(np.diff(c), ds)
    np.testing.assert_allclose(kap, 1.0 / ds ** 2)
    # 1st-99th percentile of the labelled records, one spacing of margin at each end
    from spased.fitting.jax_umbrella import origin_labels
    sw = res["summary_sweeps"]
    keep = sw >= int(0.2 * 4000)
    lab = origin_labels(res)[sw[keep], 2]
    q = np.quantile(res["summaries"][keep, 2, 0][lab >= 0], [0.01, 0.99])
    np.testing.assert_allclose([c[1], c[-2]], q, rtol=1e-10)


# ---------------------------------------------------------------------------
# JAX: the bias hook in the replica-exchange driver
# ---------------------------------------------------------------------------

def test_quench_direction_recovers_a_hidden_offset():
    """Two chain groups offset along a combination of correlated, differently
    scaled features: the direction separates them, its ratio holds on new
    chains, and without offsets nothing is slow."""
    rng = np.random.default_rng(0)
    J, M, n = 6, 24, 400
    L = np.eye(J) + 0.3 * rng.normal(size=(J, J))
    scale = np.array([1.0, 10.0, 0.1, 3.0, 1.0, 0.5])
    d = np.array([1.0, 0.0, -1.0, 0.0, 0.5, 0.0])
    grp = np.arange(M) >= M // 2

    def chains(offset):
        X = rng.normal(size=(n, M, J)) @ L.T + offset * np.where(grp, 1.0, -1.0)[None, :, None] * d
        return X * scale

    q = quench_direction(chains(5.0), toward=grp)
    p = q["chain_proj"]
    assert p[grp].min() > p[~grp].max()
    assert q["ratios"][0] > 10 and q["ratios"][1] < 0.5, q["ratios"]
    r, top = ratio_along(chains(5.0), q["weights"])
    assert r > 0.8 * top, (r, top)
    assert quench_direction(chains(0.0))["ratios"][0] < 0.5
    # a second, weaker split (even / odd chains) along another combination: found once the first
    # direction is excluded
    odd = np.arange(M) % 2 == 1
    e = np.array([0.0, 1.0, 0.0, 1.0, 0.0, -1.0])
    X2 = chains(5.0) + (2.0 * np.where(odd, 1.0, -1.0)[None, :, None] * e) * scale
    q1 = quench_direction(X2, toward=grp)
    q2 = quench_direction(X2, toward=odd, exclude=q1["weights"])
    p2 = q2["chain_proj"]
    assert p2[odd].min() > p2[~odd].max()


def _gaussian_target():
    jax = pytest.importorskip("jax")
    pytest.importorskip("blackjax")
    import jax.numpy as jnp
    from test_replica_exchange import _linear_band, _gaussian_reference
    d, tau = 4, 3.0
    rng = np.random.default_rng(0)
    C = 0.09 * (0.1 * np.eye(d) + 0.9 * np.ones((d, d)))
    m = rng.normal(size=d)
    P_like = np.linalg.inv(C)
    cov = np.linalg.inv(P_like + np.eye(d) / tau ** 2)
    mean = cov @ P_like @ m
    log_q, sample = _gaussian_reference(tau, d)
    P_j, m_j = jnp.asarray(P_like, jnp.float32), jnp.asarray(m, jnp.float32)
    V = lambda th: -0.5 * (th - m_j) @ P_j @ (th - m_j)
    A = np.concatenate([np.eye(d), np.full((d, 1), 1.0 / d), np.eye(d)[:, :1] - np.eye(d)[:, 1:2]],
                       axis=1)                              # theta, the mean, theta_0 - theta_1
    target = {"ndim": d, "V_theta": V, "sample_reference": sample,
              "bands": [_linear_band(1.0, mean, np.linalg.cholesky(cov), log_q, V),
                        _linear_band(0.01, np.zeros(d), np.full(d, tau), log_q, V)],
              "summary_matrix": A,
              "summary_names": [f"x{i}" for i in range(d)] + ["mean", "diff"]}
    return target, mean, cov, log_q, V, A


def test_biased_kernel_density_is_the_hand_built_target():
    target, mean, cov, log_q, V, A = _gaussian_target()
    import jax.numpy as jnp
    from spased.fitting.jax_pt import _lane_logdens, _restraint
    band = target["bands"][0]
    cv = jnp.asarray(A[:, 4:6], jnp.float32)
    c, k = jnp.asarray([0.3, -0.2], jnp.float32), jnp.asarray([5.0, 2.0], jnp.float32)
    u = jnp.asarray(np.random.default_rng(1).normal(size=4), jnp.float32)
    th = band["to_theta"](u)
    s = np.asarray(th) @ A[:, 4:6]
    hand = (float(log_q(th)) + 0.7 * float(V(th))
            - 0.5 * float(np.sum(np.asarray(k) * (s - np.asarray(c)) ** 2)))
    got = float(_lane_logdens(band, 0.7, (c, k), cv)(u))
    assert abs(got - hand) < 1e-4 * max(1.0, abs(hand))
    assert abs(float(_restraint(th, (c, k), cv))
               + 0.5 * float(np.sum(np.asarray(k) * (s - np.asarray(c)) ** 2))) < 1e-5


@pytest.mark.parametrize("form", ["index", "weights"])
def test_restrained_windows_sample_the_biased_target(form):
    """Two windows on the mean at beta = 1, two chains each, re-adapted from
    a fixed-temperature warmup start: each window's CV mean and variance are
    those of the restrained Gaussian, the unrestrained coordinates follow the
    exact conditional, recorded V is unbiased, the bias is inherited on
    continuation, and the refusals hold. ``form="weights"``: the same
    restraint given as summary weights (s' = 2 s, centres x 2, kappa / 4),
    with a second CV column left free (kappa 0), so the several-CV path runs."""
    target, mean, cov, log_q, V, A = _gaussian_target()
    from test_replica_exchange import SMALL
    from spased.fitting.jax_pt import replica_exchange
    from spased.fitting.jax_umbrella import umbrella_start, window_check
    kw = dict(SMALL, local_kernel="hmc", metric="lowrank", batch_size=4)
    base = replica_exchange(target, num_sweeps=200, rng_seed=3, **kw)
    N = base["n_replicas"]
    a = A[:, 4]
    m_s, v_s = a @ mean, a @ cov @ a
    centers = np.array([m_s - 1.5 * np.sqrt(v_s), m_s + 1.0 * np.sqrt(v_s)])
    kappa = np.full(2, 4.0 / v_s)
    th = np.asarray(base["state"]["theta"])[[N - 1] * 4]
    starts = {"theta": th, "window": np.array([0, 0, 1, 1]), "group": np.array([0, 1, 0, 1])}
    # the start lives at the top slot of base; fixed_temperature_start takes a production result
    if form == "index":
        start = umbrella_start(base, N - 1, starts, centers, kappa, cv=4, phase="warmup")
    else:
        w = np.zeros((np.asarray(base["summaries"]).shape[-1], 2))
        w[4, 0], w[0, 1] = 2.0, 1.0
        c2 = np.stack([2 * centers, np.full(2, 0.7)], axis=1)
        k2 = np.stack([kappa / 4, np.zeros(2)], axis=1)
        start = umbrella_start(base, N - 1, starts, c2, k2, cv=w, phase="warmup")
        assert start["bias"]["center"].shape == (5, 2) and start["bias"]["kappa"][0].tolist() == [0, 0]
    # the re-adaptation starts from the slot's adapted metric and integration time
    assert start["state"]["metric"].get("sig") is not None
    assert start["state"]["T_hmc"] is not None
    assert start["state"]["warm"]["inherit_adaptation"]
    with pytest.raises(ValueError):          # a restraint on the reference slot
        bad = dict(start, bias=dict(start["bias"], kappa=np.ones((5, 1))))
        replica_exchange(target, continue_from=bad, exchange=False, num_sweeps=2, **kw)
    with pytest.raises(ValueError):          # restraints need fixed temperatures
        replica_exchange(target, continue_from=start, exchange=True, num_sweeps=2, **kw)
    res = replica_exchange(target, continue_from=start, exchange=False, num_sweeps=1500,
                           trace_every=1, **dict(kw, warmup_rounds=(32, 64),
                                                 step_adapt_sweeps=32))
    assert res["bias"] is not None
    if form == "index":
        assert res["bias"]["cv"].tolist() == [4]
    else:
        assert "cv" not in res["bias"] and res["bias"]["cv_weights"][4, 0] == 2.0
    np.testing.assert_array_equal(res["bias"]["window"], [-1, 0, 0, 1, 1])
    S = np.asarray(res["summaries"])[200:]
    prec = 1.0 / v_s + kappa
    for w in (0, 1):
        ch = 1 + np.flatnonzero(starts["window"] == w)
        s = S[:, ch, 4].ravel()
        mu_w = (m_s / v_s + kappa[w] * centers[w]) / prec[w]
        sd_w = np.sqrt(1.0 / prec[w])
        assert abs(s.mean() - mu_w) < 0.15 * sd_w, (w, s.mean(), mu_w)
        assert abs(s.var() / sd_w ** 2 - 1) < 0.25, (w, s.var(), sd_w ** 2)
        # unrestrained coordinates: E[theta | s] is linear in s and unchanged by the bias
        x = S[:, ch, :4].reshape(-1, 4)
        expect = mean + cov @ a / v_s * (s.mean() - m_s)
        sd = np.sqrt(np.diag(cov))
        assert np.all(np.abs(x.mean(axis=0) - expect) < 0.2 * sd), (w, x.mean(0), expect)
    # recorded V is the unbiased V of the stored state
    th_end = np.asarray(res["state"]["theta"])
    V_end = np.array([float(V(t)) for t in th_end[1:]])
    np.testing.assert_allclose(res["state"]["V"][1:], V_end, rtol=1e-4, atol=1e-3)
    chk = window_check(res, settle=200, verbose=False)
    assert chk["mean_s"].shape == (2,)
    # continuation inherits the restraint
    more = replica_exchange(target, continue_from=res, exchange=False, num_sweeps=5,
                            trace_every=1, **kw)
    np.testing.assert_array_equal(more["bias"]["center"], res["bias"]["center"])
