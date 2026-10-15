# === U4 (AGN host, beta = 1): is the two-direction coordinate complete? A pull test along a 2-D path ===
# Before a full N-D umbrella scan (MBAR over windows in two CVs), test cheaply whether restraining BOTH slow
# directions converts the configurations, where U3's single CV did not.
#   CVs (no parameter names): s1 = the quench direction (U3's CV, from A3b's cold chains), s2 = the next
#   direction at a fixed s1 window (U3's settle run, s1 excluded); both in within-chain sd units.
#   Path: the straight line in (s1, s2) between the two clusters of A3b's quench states (2-means in the
#   plane): lambda = position along it (the profile CV), mu = the perpendicular offset.
#   Two arms in one run, identical starts and windows (N_WIN along the line, start set 0 = pilot-side
#   quench states, set 1 = U1-side): "1-D" restrains lambda only (mu free: a chain can move s1 alone, as in
#   U3); "2-D" also holds mu at the line (both directions must move together). kappa = KAPPA for both.
#   Run at the pilot's beta = 1 settings, no adaptation (as U3's settle), N_PULL sweeps, resumable.
# Reading (pre-registered): pilot-side chains reach their windows (|lambda - c| < 1 spacing) in the 2-D arm
# but stay displaced in the 1-D arm, and the residual direction of the 2-D arm at matched (lambda, mu) values
# holds out near its autocorrelation-only level (separated blocks) -> the two directions are a usable order
# parameter for the configurations explored so far (not proof of sufficiency): build the N-D umbrella (MBAR over both) and then
# B1. Both arms convert -> the stiffer pull alone suffices; the second direction is not what blocks.
# Neither converts, or a large third direction -> the order parameter is still incomplete (pixel-level
# structure): mode-aware tempering / mode jumping instead. Evaluation evidence only.
# STAGE: "plan" (CPU, seconds) -> "pull" (GPU, ~20-30 min; rerun to resume) -> "report" (CPU, any time).
# Needs model, obs_list, sm, spatial_priors; pt_pilot_agn.pkl, a3b_agn_states_cold_real.npy,
# u3_agn_plan.pkl, u3_agn_settle.pkl.
import os, pickle, numpy as np
import spased.fitting.jax_pt as jpt
import spased.fitting.jax_umbrella as ju
from spased.fitting.jax_smc import summary_matrix

assert TAG == "agn"
STAGE = "plan"
N_WIN, KAPPA, N_PULL, PULL_MIN = 8, 0.3, 300, 35
PLAN4, CK4 = "u4_agn_plan.pkl", "u4_agn_pull.pkl"
assert jpt.DRIVER_REVISION >= "2026-10-14a", jpt.DRIVER_REVISION
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
s_ = pt["settings"]
model.set_parameters(pt["theta_ref"])
A, names = summary_matrix(model)
J = len(names)
slot = int(pt["n_replicas"]) - 1
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(exchange=False, trace_every=1, keep_every=10, keep_ladder_every=10, independence=False)


def report(res, P):
    S, _, _, _, win, grp = ju._run_arrays(res)
    lam, mu = S[:, :, J], S[:, :, J + 1]
    n, ds, W = S.shape[0], float(P["spacing"]), int(P["n_win"])
    Vr = np.asarray(res["V"], float)[:, 1:]
    c_l = np.asarray(P["centers"])[:, 0]
    marks = [m for m in (10, n // 4, n // 2, 3 * n // 4, n) if m >= 10]
    print(f"{n} sweeps; (lambda - c)/ds at sweeps {marks} for set 0 | set 1; mu - mu0 (units) at the end; "
          f"V(set 0) - V(set 1) over the last quarter")
    q = max(n // 4, 1)
    for a_, lab in enumerate(("1-D (lambda only)", "2-D (lambda and mu)")):
        print(f"  arm {lab}:")
        reached = []
        for w_ in range(W):
            ww = w_ + a_ * W
            i0, i1 = (np.flatnonzero((win == ww) & (grp == g))[0] for g in (0, 1))
            pos = lambda i: " ".join(f"{(lam[m - 10:m, i].mean() - c_l[ww]) / ds:+6.2f}" for m in marks)
            d_end = (lam[-q:, i0].mean() - c_l[ww]) / ds
            if w_ >= 2:
                reached.append(abs(d_end) < 1.0)
            print(f"     window {w_} (c {c_l[ww]:6.1f}): set 0 {pos(i0)} | set 1 {pos(i1)} | mu "
                  f"{mu[-q:, i0].mean() - P['mu0']:+6.1f} / {mu[-q:, i1].mean() - P['mu0']:+6.1f} | dV "
                  f"{Vr[-q:, i0].mean() - Vr[-q:, i1].mean():+7.1f}")
        print(f"     pilot-side chains within 1 spacing of their centre at the end (windows 2-{W - 1}): "
              f"{int(np.sum(reached))}/{len(reached)}")
    # residual start dependence at MATCHED coordinate values (reviewer, 2026-10-14): every summary's linear
    # dependence on the actual (lambda, mu) values is removed (fitted on the pooled fit block of the arm),
    # then the next direction within windows; fit on records 40-65%, held out on 75-100% (separated
    # blocks), against the ratio autocorrelation alone gives (2 tau / n of the held-out projection)
    if n >= 40:
        f0, f1, h0 = int(0.4 * n), int(0.65 * n), int(0.75 * n)
        for a_, lab in enumerate(("1-D", "2-D")):
            lanes = np.flatnonzero((win >= a_ * W) & (win < (a_ + 1) * W))
            Sx = S[:, lanes, :J]
            X3 = np.stack([lam[:, lanes], mu[:, lanes], np.ones((n, len(lanes)))], axis=-1)
            coef, *_ = np.linalg.lstsq(X3[f0:f1].reshape(-1, 3), Sx[f0:f1].reshape(-1, J), rcond=None)
            R = Sx - X3 @ coef
            q3 = ju.quench_direction(R[f0:f1], strata=win[lanes], toward=grp[lanes] == 1, late=0.0,
                                     exclude=np.stack([P["w1"], P["w2"]]))
            r_ho, top_ho = ju.ratio_along(R[h0:], q3["weights"], strata=win[lanes], late=0.0)
            ph = R[h0:] @ q3["weights"]
            tau = float(ju.pooled_tau(ph[..., None])[0])
            top = np.argsort(-np.abs(np.nan_to_num(q3["corr"])))[:6]
            print(f"  {lab} arm, residual direction at matched (lambda, mu): in-sample "
                  f"{np.round(q3['ratios'][:3], 1).tolist()}; held out {r_ho:.1f} (autocorrelation alone: "
                  f"~{2 * tau / max(n - h0, 1):.2f}, tau {tau:.0f}); carried by "
                  + ", ".join(f"{names[j]} {q3['corr'][j]:+.2f}" for j in top))
    # neighbouring windows: overlap of the lambda distributions over the last half (both start sets)
    for a_, lab in enumerate(("1-D", "2-D")):
        ov = []
        for w_ in range(W - 1):
            x0 = lam[n // 2:, win == w_ + a_ * W].ravel()
            x1 = lam[n // 2:, win == w_ + 1 + a_ * W].ravel()
            edges = np.linspace(min(x0.min(), x1.min()), max(x0.max(), x1.max()), 41)
            h_0, _ = np.histogram(x0, edges)
            h_1, _ = np.histogram(x1, edges)
            ov.append(float(np.minimum(h_0 / h_0.sum(), h_1 / h_1.sum()).sum()))
        print(f"  {lab} arm, neighbour overlap of lambda (last half): " + " ".join(f"{o:.2f}" for o in ov))


def run(start, n_sweeps, budget_min, ck):
    cont = start
    if os.path.exists(ck):
        with open(ck, "rb") as f:
            cont = pickle.load(f)
        print(f"resuming from {ck}")
    return jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=cont,
                                    num_sweeps=n_sweeps, time_budget=60 * budget_min, checkpoint_path=ck, **kw)


if STAGE == "plan":
    with open("u3_agn_plan.pkl", "rb") as f:
        P3 = pickle.load(f)
    w1 = np.asarray(P3["cv"], float)
    with open("u3_agn_settle.pkl", "rb") as f:
        st3 = pickle.load(f)
    S3, _, _, _, win3, grp3 = ju._run_arrays(st3)
    q2 = ju.quench_direction(S3[50:125, :, :J], strata=win3, toward=grp3 == 1, late=0.0, exclude=w1)
    w2 = q2["weights"]
    print(f"s1 = U3's CV; s2 = the next direction at fixed s1 (ratio {q2['ratios'][0]:.1f} in-sample)")
    X = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
    X = X[len(X) // 2:]                                            # late half, (k, 24, ndim)
    u1_side = np.tile(np.r_[np.zeros(12, bool), np.ones(12, bool)], len(X))
    Z = X.reshape(-1, X.shape[-1])
    Zs = np.stack([Z @ (A @ w1), Z @ (A @ w2)], axis=1)
    cen = Zs[[np.argmin(Zs[:, 0]), np.argmax(Zs[:, 0])]].copy()   # 2-means in the (s1, s2) plane
    for _ in range(100):
        lab = np.argmin(((Zs[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
        cen = np.stack([Zs[lab == k].mean(0) for k in (0, 1)])
    L_k = int(np.argmax([np.sum((lab == k) & ~u1_side) for k in (0, 1)]))   # the pilot-side cluster
    a, b = cen[L_k], cen[1 - L_k]
    for k, nm in ((L_k, "pilot-side"), (1 - L_k, "other")):
        print(f"   cluster {nm}: (s1, s2) = ({cen[k][0]:.1f}, {cen[k][1]:.1f}); {np.sum((lab == k) & ~u1_side)} "
              f"pilot-start and {np.sum((lab == k) & u1_side)} U1-start states")
    u = (b - a) / np.linalg.norm(b - a)
    up = np.array([-u[1], u[0]])
    w_lam, w_mu = u[0] * w1 + u[1] * w2, up[0] * w1 + up[1] * w2
    lam_c = np.linspace(a @ u, b @ u, N_WIN)
    ds = float(lam_c[1] - lam_c[0])
    mu0 = float(a @ up)
    print(f"path: length {np.linalg.norm(b - a):.1f} within-chain sd, direction (s1, s2) = ({u[0]:+.2f}, "
          f"{u[1]:+.2f}); {N_WIN} windows, spacing {ds:.2f}; kappa {KAPPA} (force at one spacing "
          f"{KAPPA * ds:.2f} nats per unit)")
    a_lam = A @ w_lam
    pools = {0: Z[~u1_side], 1: Z[u1_side]}
    st = ju.window_starts(pt, slot, lambda T: T @ a_lam, lam_c, pools=pools)
    for g in (0, 1):
        m = st["group"] == g
        print(f"   start set {g}: |start lambda - centre| / ds median "
              f"{np.median(np.abs(st['start_cv'][m] - lam_c[st['window'][m]])) / ds:.2f}, max "
              f"{np.max(np.abs(st['start_cv'][m] - lam_c[st['window'][m]])) / ds:.1f}")
    starts = {"theta": np.concatenate([st["theta"], st["theta"]]),
              "window": np.concatenate([st["window"], st["window"] + N_WIN]),
              "group": np.concatenate([st["group"], st["group"]])}
    centers = np.stack([np.r_[lam_c, lam_c], np.full(2 * N_WIN, mu0)], axis=1)
    kappa = np.stack([np.full(2 * N_WIN, KAPPA), np.r_[np.zeros(N_WIN), np.full(N_WIN, KAPPA)]], axis=1)
    P = {"w1": w1, "w2": w2, "cv": np.stack([w_lam, w_mu], axis=1), "centers": centers, "kappa": kappa,
         "starts": starts, "spacing": ds, "mu0": mu0, "n_win": N_WIN, "a": a, "b": b}
    with open(PLAN4, "wb") as f:
        pickle.dump(P, f)
    print(f"saved {PLAN4}; 2 arms x {N_WIN} windows x 2 start sets = {4 * N_WIN} chains; next: STAGE = 'pull'")

elif STAGE == "pull":
    with open(PLAN4, "rb") as f:
        P = pickle.load(f)
    n_prev = 0
    if os.path.exists(CK4):
        with open(CK4, "rb") as f:
            n_prev = len(pickle.load(f)["V"])
    start = ju.umbrella_start(pt, slot, P["starts"], P["centers"], P["kappa"], P["cv"], phase="production")
    res = run(start, max(N_PULL - n_prev, 0), PULL_MIN, CK4)
    report(res, P)
    if len(res["V"]) < N_PULL:
        print(f"{len(res['V'])} of {N_PULL} sweeps in the budget: rerun 'pull' to continue")

elif STAGE == "report":
    with open(PLAN4, "rb") as f:
        P = pickle.load(f)
    with open(CK4, "rb") as f:
        report(pickle.load(f), P)
