# === U4 (AGN host, beta = 1): is the two-direction coordinate complete? A pull test along a 2-D path ===
# Before a full N-D umbrella scan (MBAR over windows in two CVs), test cheaply whether restraining BOTH slow
# directions converts the configurations, where U3's single CV did not.
#   CVs (no parameter names): s1 = the quench direction (U3's CV, from A3b's cold chains), s2 = the next
#   direction at a fixed s1 window (U3's settle run, s1 excluded); both in within-chain sd units.
#   Configurations: k-means of the unrestrained quench states (A3b cold, late half) in the (s1, s2) plane,
#   k by a fixed separation rule (K_MAX, SEP_MIN). Route: the minimum spanning tree of the cluster centres,
#   from the pilot-side cluster to the farthest one along the tree; N_WIN windows evenly spaced along it.
#   (The first plan run used two clusters and a straight line, then nodes from U3's restrained chains; U3
#   showed at least three regions, L ~ (77, 165), M ~ (89, 180), H ~ (113, 173), and pulled pilot-side
#   chains at P ~ (104, 157), so a single line or a node per window mixes regions.)
#   Two arms in one run, identical starts and windows (start set 0 = pilot-side quench states, set 1 =
#   U1-side): "1-D" restrains s1 only (s2 free, as in U3 but stiffer); "2-D" also restrains s2 to the route
#   (both directions must move together). kappa = KAPPA for both CVs.
#   Run at the pilot's beta = 1 settings, no adaptation (as U3's settle), N_PULL sweeps, resumable.
# Reading (pre-registered): pilot-side chains reach their windows (within 1 spacing of the centre in the
# plane) in the 2-D arm but stay displaced in the 1-D arm (s1 more than 1 spacing off), and the residual direction of the 2-D arm at matched (s1, s2) values
# holds out near its autocorrelation-only level (separated blocks) -> the two directions are a usable order
# parameter for the configurations explored so far (not proof of sufficiency): build the N-D umbrella (MBAR over both) and then
# B1. Both arms convert -> the stiffer pull alone suffices; the second direction is not what blocks.
# Neither converts, or a large third direction -> the order parameter is still incomplete (pixel-level
# structure): mode-aware tempering / mode jumping instead. Evaluation evidence only.
# STAGE: "plan" (CPU, seconds) -> "pull" (GPU, ~20-30 min; rerun to resume) -> "report" / "detail" (CPU).
# Needs model, obs_list, sm, spatial_priors; pt_pilot_agn.pkl, a3b_agn_states_cold_real.npy,
# u3_agn_plan.pkl, u3_agn_settle.pkl.
import os, pickle, numpy as np
import spased.fitting.jax_pt as jpt
import spased.fitting.jax_umbrella as ju
from spased.fitting.jax_smc import summary_matrix

assert TAG == "agn"
STAGE = "plan"
N_WIN, KAPPA, N_PULL, PULL_MIN = 8, 0.3, 300, 35
K_MAX, SEP_MIN = 4, 5.0               # configurations: at most K_MAX clusters, centres >= SEP_MIN sd apart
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
    c_l, c_m = np.asarray(P["centers"])[:, 0], np.asarray(P["centers"])[:, 1]
    marks = [m for m in (10, n // 4, n // 2, 3 * n // 4, n) if m >= 10]
    print(f"{n} sweeps; (s1 - c)/ds at sweeps {marks} for set 0 | set 1; s2 - centre (units) at the end; "
          f"V(set 0) - V(set 1) over the last quarter")
    q = max(n // 4, 1)
    for a_, lab in enumerate(("1-D (s1 only)", "2-D (s1 and s2 on the route)")):
        print(f"  arm {lab}:")
        reached = []
        for w_ in range(W):
            ww = w_ + a_ * W
            i0, i1 = (np.flatnonzero((win == ww) & (grp == g))[0] for g in (0, 1))
            pos = lambda i: " ".join(f"{(lam[m - 10:m, i].mean() - c_l[ww]) / ds:+6.2f}" for m in marks)
            d1 = (lam[-q:, i0].mean() - c_l[ww]) / ds
            d2 = np.hypot(d1, (mu[-q:, i0].mean() - c_m[ww]) / ds)
            if w_ >= 2:
                reached.append((abs(d1) < 1.0, d2 < 1.0))
            print(f"     window {w_} (c {c_l[ww]:6.1f}, {c_m[ww]:6.1f}): set 0 {pos(i0)} | set 1 {pos(i1)} | mu "
                  f"{mu[-q:, i0].mean() - c_m[ww]:+6.1f} / {mu[-q:, i1].mean() - c_m[ww]:+6.1f} | dV "
                  f"{Vr[-q:, i0].mean() - Vr[-q:, i1].mean():+7.1f}")
        rch = np.array(reached)
        print(f"     pilot-side chains within 1 spacing of their centre at the end (windows 2-{W - 1}): in s1 "
              f"{int(rch[:, 0].sum())}/{len(rch)}, in the plane {int(rch[:, 1].sum())}/{len(rch)}")
    # residual start dependence at MATCHED coordinate values (reviewer, 2026-10-14): every summary's linear
    # dependence on the actual (s1, s2) values is removed (fitted on the pooled fit block of the arm),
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
            print(f"  {lab} arm, residual direction at matched (s1, s2): in-sample "
                  f"{np.round(q3['ratios'][:3], 1).tolist()}; held out {r_ho:.1f} (autocorrelation alone: "
                  f"~{2 * tau / max(n - h0, 1):.2f}, tau {tau:.0f}); carried by "
                  + ", ".join(f"{names[j]} {q3['corr'][j]:+.2f}" for j in top))
    # neighbouring windows: overlap of the s1 distributions over the last half (both start sets)
    for a_, lab in enumerate(("1-D", "2-D")):
        ov = []
        for w_ in range(W - 1):
            x0 = lam[n // 2:, win == w_ + a_ * W].ravel()
            x1 = lam[n // 2:, win == w_ + 1 + a_ * W].ravel()
            edges = np.linspace(min(x0.min(), x1.min()), max(x0.max(), x1.max()), 41)
            h_0, _ = np.histogram(x0, edges)
            h_1, _ = np.histogram(x1, edges)
            ov.append(float(np.minimum(h_0 / h_0.sum(), h_1 / h_1.sum()).sum()))
        print(f"  {lab} arm, neighbour overlap of s1 (last half): " + " ".join(f"{o:.2f}" for o in ov))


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
    S3, _, c3, _, win3, grp3 = ju._run_arrays(st3)
    q2 = ju.quench_direction(S3[50:125, :, :J], strata=win3, toward=grp3 == 1, late=0.0, exclude=w1)
    w2 = q2["weights"]
    print(f"s1 = U3's CV; s2 = the next direction at fixed s1 (ratio {q2['ratios'][0]:.1f} in-sample)")
    # configurations: k-means of the UNRESTRAINED quench states (A3b cold, late half) in the (s1, s2) plane.
    # The same rule on any image: the largest k (<= K_MAX) whose clusters are all >= SEP_MIN within-chain
    # sd apart and each hold states of >= 2 chains. (The first plan run's 2-means hid a third region: U3's
    # U1-side chains in windows 4-9 sat at (s1, s2) ~ (89, 180), between the two clusters.)
    X = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
    X = X[len(X) // 2:]                                            # late half, (k, 24, ndim)
    n_k = len(X)
    chain = np.tile(np.arange(24), n_k)
    u1_side = chain >= 12
    Z = X.reshape(-1, X.shape[-1])
    Zs = np.stack([Z @ (A @ w1), Z @ (A @ w2)], axis=1)

    def kmeans(k):
        cen = [Zs[np.argmin(Zs[:, 0])]]
        for _ in range(1, k):                                     # farthest-point initialisation
            d = np.min(((Zs[:, None, :] - np.array(cen)[None]) ** 2).sum(-1), axis=1)
            cen.append(Zs[np.argmax(d)])
        cen = np.array(cen)
        for _ in range(200):
            lab = np.argmin(((Zs[:, None, :] - cen[None]) ** 2).sum(-1), axis=1)
            cen = np.stack([Zs[lab == j].mean(0) if np.any(lab == j) else cen[j] for j in range(k)])
        return cen, lab

    best = None
    for k in range(2, K_MAX + 1):
        cen, lab = kmeans(k)
        dmin = min(np.linalg.norm(cen[i] - cen[j]) for i in range(k) for j in range(i + 1, k))
        nch = [len(np.unique(chain[lab == j])) for j in range(k)]
        ok = dmin >= SEP_MIN and min(nch) >= 2
        print(f"   k = {k}: min centre distance {dmin:.1f}, chains per cluster {nch} -> "
              + ("accepted" if ok else "rejected"))
        for j in range(k):
            m = lab == j
            print(f"      ({cen[j][0]:6.1f}, {cen[j][1]:6.1f}): {np.sum(m & ~u1_side)} pilot-start and "
                  f"{np.sum(m & u1_side)} U1-start states; chains {np.unique(chain[m]).tolist()}")
        if ok:
            best = (cen, lab)
    if best is None:
        raise RuntimeError("no k passes the separation rule: the quench states form one configuration in "
                           "this plane; there is no route to test")
    cen, lab = best
    k = len(cen)
    # route: the minimum spanning tree of the cluster centres, from the pilot-side cluster to the cluster
    # farthest from it along the tree
    D = np.linalg.norm(cen[:, None] - cen[None], axis=-1)
    in_t, edges_t = [0], []
    while len(in_t) < k:
        i, j = min(((i, j) for i in in_t for j in range(k) if j not in in_t), key=lambda e: D[e])
        edges_t.append((i, j))
        in_t.append(j)
    adj = {i: [] for i in range(k)}
    for i, j in edges_t:
        adj[i].append(j)
        adj[j].append(i)
    start_c = int(np.argmax([np.sum((lab == j) & ~u1_side) for j in range(k)]))

    def tree_paths(src):
        out, stack = {src: [src]}, [src]
        while stack:
            i = stack.pop()
            for j in adj[i]:
                if j not in out:
                    out[j] = out[i] + [j]
                    stack.append(j)
        return out
    paths = tree_paths(start_c)
    length = lambda pth: sum(D[pth[i], pth[i + 1]] for i in range(len(pth) - 1))
    route = max(paths.values(), key=length)
    nodes = cen[route]
    seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
    t = np.linspace(0.0, seg[-1], N_WIN)
    win_c = np.stack([np.interp(t, seg, nodes[:, 0]), np.interp(t, seg, nodes[:, 1])], axis=1)
    ds = float(t[1] - t[0])
    print(f"route through clusters {route}: " + " -> ".join(f"({x:.1f}, {y:.1f})" for x, y in nodes)
          + f"; length {seg[-1]:.1f}, {N_WIN} windows {ds:.2f} apart along it")
    print("   window centres (s1, s2): " + " ".join(f"({x:.1f}, {y:.1f})" for x, y in win_c))
    print(f"kappa {KAPPA} on s1 in both arms and on s2 in the 2-D arm")
    # starts: per window and start set, the unused quench state nearest the window centre in the plane
    th_s, w_s, g_s, d_s = [], [], [], []
    used = np.zeros(len(Z), bool)
    for w_ in range(N_WIN):
        for g in (0, 1):
            cand = np.flatnonzero((u1_side == bool(g)) & ~used)
            i = cand[np.argmin(np.linalg.norm(Zs[cand] - win_c[w_], axis=1))]
            used[i] = True
            th_s.append(Z[i]); w_s.append(w_); g_s.append(g)
            d_s.append(np.linalg.norm(Zs[i] - win_c[w_]) / ds)
    d_s, g_s = np.array(d_s), np.array(g_s)
    for g in (0, 1):
        print(f"   start set {g}: distance from the window centre in the plane / spacing: median "
              f"{np.median(d_s[g_s == g]):.2f}, max {np.max(d_s[g_s == g]):.1f}")
    st = {"theta": np.array(th_s), "window": np.array(w_s), "group": g_s}
    lam_c, c2 = win_c[:, 0], win_c[:, 1]
    starts = {"theta": np.concatenate([st["theta"], st["theta"]]),
              "window": np.concatenate([st["window"], st["window"] + N_WIN]),
              "group": np.concatenate([st["group"], st["group"]])}
    centers = np.stack([np.r_[lam_c, lam_c], np.r_[c2, c2]], axis=1)
    kappa = np.stack([np.full(2 * N_WIN, KAPPA), np.r_[np.zeros(N_WIN), np.full(N_WIN, KAPPA)]], axis=1)
    P = {"w1": w1, "w2": w2, "cv": np.stack([w1, w2], axis=1), "centers": centers, "kappa": kappa,
         "starts": starts, "spacing": ds, "n_win": N_WIN, "clusters": cen, "route": route, "nodes": nodes}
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

elif STAGE == "detail":
    # CPU, seconds, on the saved pull: in the 2-D arm, the windows where BOTH start sets end within one
    # spacing of the centre in the plane (matched coordinate values), and there:
    #   - V(set 0) - V(set 1) per quarter of the run: shrinking -> the rest is still relaxing (time-limited,
    #     "unresolved"); flat -> start dependence at matched (s1, s2) that does not decay (another barrier);
    #   - the residual direction restricted to these windows (fit 40-65%, held out 75-100%, against 2 tau / n);
    #   - the summaries carrying it, per start set, in physical units (last quarter).
    with open(PLAN4, "rb") as f:
        P = pickle.load(f)
    with open(CK4, "rb") as f:
        res = pickle.load(f)
    S, _, _, _, win, grp = ju._run_arrays(res)
    s1v, s2v = S[:, :, J], S[:, :, J + 1]
    n, ds, W = S.shape[0], float(P["spacing"]), int(P["n_win"])
    q = n // 4
    Vr = np.asarray(res["V"], float)[:, 1:]
    cen = np.asarray(P["centers"])
    matched = []
    for w_ in range(W, 2 * W):
        i0, i1 = (np.flatnonzero((win == w_) & (grp == g))[0] for g in (0, 1))
        dd = [np.hypot(s1v[-q:, i].mean() - cen[w_, 0], s2v[-q:, i].mean() - cen[w_, 1]) / ds for i in (i0, i1)]
        if max(dd) < 1.0:
            matched.append((w_ - W, i0, i1))
    print(f"2-D arm: windows with both start sets within one spacing at the end: {[m[0] for m in matched]}")
    print("   V(set 0) - V(set 1) by quarter of the run (nats):")
    for w_, i0, i1 in matched:
        dq = [Vr[j * q:(j + 1) * q, i0].mean() - Vr[j * q:(j + 1) * q, i1].mean() for j in range(4)]
        sdq = np.sqrt(Vr[-q:, i0].var() + Vr[-q:, i1].var())
        print(f"     window {w_}: " + "  ".join(f"{x:+7.1f}" for x in dq) + f"   (sd of V within the last quarter "
              f"{sdq:.1f})")
    if len(matched) >= 2:
        lanes = np.array([i for _, i0, i1 in matched for i in (i0, i1)])
        Sx = S[:, lanes, :J]
        X3 = np.stack([s1v[:, lanes], s2v[:, lanes], np.ones((n, len(lanes)))], axis=-1)
        f0, f1, h0 = int(0.4 * n), int(0.65 * n), int(0.75 * n)
        coef, *_ = np.linalg.lstsq(X3[f0:f1].reshape(-1, 3), Sx[f0:f1].reshape(-1, J), rcond=None)
        R = Sx - X3 @ coef
        q3 = ju.quench_direction(R[f0:f1], strata=win[lanes], toward=grp[lanes] == 1, late=0.0,
                                 exclude=np.stack([P["w1"], P["w2"]]))
        r_ho, _ = ju.ratio_along(R[h0:], q3["weights"], strata=win[lanes], late=0.0)
        tau = float(ju.pooled_tau((R[h0:] @ q3["weights"])[..., None])[0])
        print(f"   residual direction in these windows: in-sample {np.round(q3['ratios'][:3], 1).tolist()}, held out "
              f"{r_ho:.1f} (autocorrelation alone ~{2 * tau / (n - h0):.2f}, tau {tau:.0f})")
        top = np.argsort(-np.abs(np.nan_to_num(q3["corr"])))[:8]
        print("   carrying summaries, last quarter, set 0 | set 1 (physical units):")
        for j in top:
            v = " ".join(f"w{w_} {S[-q:, i0, j].mean():+.3f} | {S[-q:, i1, j].mean():+.3f}" for w_, i0, i1 in matched)
            print(f"     {names[j]:28s} (corr {q3['corr'][j]:+.2f}): {v}")
