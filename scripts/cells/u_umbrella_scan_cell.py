# === U1 (TAG "agn": the front) / U2 (TAG "tng": beta = 1) / U3 (SCAN = "U3"): restrained-window scan ===
# Plan Phase 3c. U3 (AGN host, beta = 1): the CV is the quench direction (A3f: the between- vs within-chain
# eigenvector of A3b's cold chains, a combination of summaries chosen without parameter names; held out on
# A3b's mock chains), windows over the CV range of A3b's kept cold states, starts from them: group 0 = the
# chains started from pilot beta = 1 states, group 1 = those started from U1 states. Its own files (u3_*).
# Needs a3b_agn.pkl and a3b_agn_states_cold_real.npy. Same stages and rules as U1/U2.
# Each stage is a separate short call; run them in order, read the printout, and only then set the next STAGE. Every stage saves its result, so a later stage needs no rerun of the
# earlier ones (a cleared output loses nothing).
#   "plan"   (CPU, seconds): target slot (AGN: f_up closest to 0.5; TNG: the top slot), the CV by the
#            automatic rule, 16 window centres, kappa = 1/ds^2, two dispersed starts per window.
#   "timing" (GPU, ~5-10 min incl. compilation): 20 sweeps of the 32 restrained chains with the
#            pilot slot's own step size, metric and leapfrog count: seconds per sweep, acceptance under
#            the restraint, restraint displacement and mean force -> the frozen kappa (plan rule), and
#            the projected cost of the next stages.
#   "settle" (GPU, optional, ~15-25 min): N_SETTLE restrained sweeps at the pilot slot's settings with the
#            frozen kappa, when timing shows chains far from their windows (adapting in transit gave one
#            chain 511-1023 leapfrog trees in U3); per-chain positions over time (transit vs force
#            balance) and V by start set; 'adapt' then starts from the settled states.
#   "adapt"  (GPU, ~25 min on the AGN host; see the projection): fixed-temperature warmup per window
#            (step sizes, metric, integration times re-adapted with the restraint from the pilot
#            slot's, rounds WARM) from the timing run's end states, then N_SHORT production sweeps: the
#            per-window check and a preliminary look at start-set agreement (blocks of 10; not a
#            verdict). Stops resumably at its budget: rerun the stage to continue.
#   "full"   (GPU, capped at CAP_H; ask before more): continues the adapt run to SETTLE + KEEP
#            production sweeps, then the analysis and verdict (pass / fail = hysteresis / inconclusive).
#   "analyze" (CPU-safe, no sampling): the verdict again on the saved run, after SETTLE sweeps.
# Scans are evaluation evidence, never a stop rule (plan Phase 3c).
import os, pickle, time, numpy as np
import spased.dev.jax_pt_dev as jpt
import spased.dev.jax_umbrella as ju
from spased.fitting.diagnostics import summary_matrix

STAGE = "plan"                                    # "plan" -> "timing" [-> "settle"] -> "adapt" -> "full"
SCAN = None                                       # None: U1 / U2 by TAG; "U3": beta = 1, quench direction
N_WINDOWS, BURN = 16, 0.2
N_SETTLE, SETTLE_MIN = 200, 25                   # "settle" (optional, between "timing" and "adapt")
WARM, STEP_SWEEPS, N_SHORT = (16, 32), 16, 50     # "adapt"
SETTLE, KEEP, CAP_H = 100, 300, 1.5               # "full"
PRE = "u3" if SCAN == "U3" else "u"
PLAN, CK_T, CK_A = f"{PRE}_{TAG}_plan.pkl", f"{PRE}_{TAG}_timing.pkl", f"{PRE}_{TAG}_scan.pkl"
OUT_A = f"{PRE}_{TAG}_analysis.pkl"

assert jpt.DRIVER_REVISION >= ("2026-10-14a" if SCAN == "U3" else "2026-10-13a"), jpt.DRIVER_REVISION
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
s_ = pt["settings"]
model.set_parameters(pt["theta_ref"])
A, names = summary_matrix(model)
assert list(names) == list(pt["summary_names"]), "summary matrix differs from the pilot's"
kw = {k: s_[k] for k in ("local_kernel", "metric", "metric_rank", "metric_window", "metric_cutoff",
                         "metric_max_stretch", "metric_shrinkage", "hmc_length_scale",
                         "hmc_length_quantile", "hmc_jitter", "hmc_calibration_fraction",
                         "hmc_calibration_min", "hmc_length", "n_local", "max_tree_depth",
                         "target_acceptance", "batch_size") if k in s_}
kw.update(exchange=False, trace_every=1, keep_every=10, keep_ladder_every=10, independence=False)
s_pilot = float(np.median(pt["seconds"]))
print(f"pilot: {pt['n_replicas']} replicas, {s_pilot:.1f} s/sweep, kernel {kw.get('local_kernel')}, "
      f"metric {kw.get('metric')}, batch {kw.get('batch_size')}")


def run(start, n_sweeps, budget_min, ck=None, **extra):
    """One bounded call; resumes from ck when it exists."""
    cont = start
    if ck is not None and os.path.exists(ck):
        with open(ck, "rb") as f:
            cont = pickle.load(f)
        print(f"resuming from {ck}: phase {cont['state']['phase']}")
    return jpt.run_replica_exchange(obs_list, model, sm, spatial_priors, continue_from=cont,
                                    num_sweeps=n_sweeps, time_budget=60 * budget_min,
                                    checkpoint_path=ck, **dict(kw, **extra))


if STAGE == "plan" and SCAN == "U3":
    assert TAG == "agn", "U3 uses A3b's cold chains (AGN host); on the TNG galaxy run a3f's check first"
    N = int(pt["n_replicas"])
    slot = N - 1
    with open("a3b_agn.pkl", "rb") as f:
        a3b = pickle.load(f)
    assert list(a3b["names"]) == list(names), "A3b's summaries differ from the pilot's"
    origin = np.r_[np.ones(12, int), -np.ones(12, int)]     # A3b cold starts: pilot beta = 1, then U1
    q = ju.quench_direction(a3b["out"]["cold_real"]["S"], toward=origin < 0)
    r_mock, top_mock = ju.ratio_along(a3b["out"]["cold_mock"]["S"], q["weights"])
    print(f"U3 target: the top slot {slot}, beta = 1; CV = quench direction of A3b's cold_real chains: "
          f"between/within {q['ratios'][0]:.1f} (next {q['ratios'][1]:.1f}); held out on cold_mock "
          f"{r_mock:.1f} (its own top {top_mock:.1f})")
    top = np.argsort(-np.abs(np.nan_to_num(q["corr"])))[:8]
    print("   carried by: " + ", ".join(f"{names[j]} {q['corr'][j]:+.2f}" for j in top))
    wts = q["weights"]
    a = A @ wts                                    # the CV is theta @ a
    X = np.load("a3b_agn_states_cold_real.npy")    # (kept, 25, ndim); lane 0 = the reference slot
    pools = {0: X[:, 1:13].reshape(-1, X.shape[-1]), 1: X[:, 13:25].reshape(-1, X.shape[-1])}
    lo_b, hi_b = (np.asarray(x, float) for x in model.layout.bounds())
    cv_range = ju.cv_support(A, wts, lo_b, hi_b)
    s_pool = np.concatenate([pools[0] @ a, pools[1] @ a])
    centers, kappa, ds = ju.centers_from_values(s_pool, N_WINDOWS, cv_range=cv_range)
    print(f"windows: {N_WINDOWS} centres {centers[0]:.4g} .. {centers[-1]:.4g}, spacing {ds:.4g} "
          f"(within-chain sd at beta = 1 = 1), kappa {kappa[0]:.4g}")
    starts = ju.window_starts(pt, slot, lambda Z: Z @ a, centers, burn=BURN, pools=pools)
    for g, lab in ((0, "pilot beta = 1 starts"), (1, "U1 starts")):
        m = starts["group"] == g
        dd = np.abs(starts["start_cv"][m] - centers[starts["window"][m]]) / ds
        print(f"   group {g} ({lab}; pool CV {np.percentile(pools[g] @ a, 5):.1f} .. "
              f"{np.percentile(pools[g] @ a, 95):.1f}): |start CV - centre| / ds median {np.median(dd):.2f}, "
              f"max {dd.max():.1f}")
    with open(PLAN, "wb") as f:
        pickle.dump({"slot": slot, "cv": wts, "cv_name": "quench direction", "select": q, "centers": centers,
                     "kappa": kappa, "spacing": ds, "starts": starts}, f)
    print(f"saved {PLAN}; next: STAGE = 'timing'")

elif STAGE == "plan":
    N = int(pt["n_replicas"])
    if TAG == "agn":
        slot, fup = ju.front_slot(pt, burn=BURN)
        print(f"U1 target: slot {slot}, beta {pt['betas'][slot]:.4g} (f_up {fup[slot]:.2f}, closest to 0.5)")
    else:
        slot = N - 1
        print(f"U2 target: the top slot {slot}, beta = 1")
    sel = ju.select_cv(pt, slot, burn=BURN)
    order = np.argsort(-np.nan_to_num(sel["score"], nan=-np.inf))[:8]
    print(f"CV rule ({sel['rule']}; origin records {sel['n_records']}): chosen {sel['name']}")
    for j in order:
        print(f"   {names[j]:>24}: score {sel['score'][j]:6.2f}, tau_int at beta = 1 {sel['tau_beta1'][j]:6.1f}")
    j = sel["index"]
    lo_b, hi_b = (np.asarray(x, float) for x in model.layout.bounds())
    a = A[:, j]
    on = a > 0                                     # CV weights are non-negative (means, indicators)
    cv_range = ((float(a[on] @ lo_b[on]), float(a[on] @ hi_b[on]))
                if np.all(np.isfinite(lo_b[on])) and np.all(np.isfinite(hi_b[on])) else None)
    centers, kappa, ds = ju.window_centers(pt, slot, j, n_windows=N_WINDOWS, burn=BURN, cv_range=cv_range)
    print(f"windows: {N_WINDOWS} centres {centers[0]:.4g} .. {centers[-1]:.4g}, spacing {ds:.4g}, "
          f"kappa {kappa[0]:.4g}" + (f"; CV support {cv_range[0]:.4g} .. {cv_range[1]:.4g}" if cv_range else ""))
    # independently started states for a group the pilot lacks near the target (u_{TAG}_pool{g}.npy,
    # physical states (n, ndim)); otherwise the pilot's states within a factor 2 in beta
    POOLS = {g: np.load(f"u_{TAG}_pool{g}.npy") for g in (0, 1) if os.path.exists(f"u_{TAG}_pool{g}.npy")}
    try:
        starts = ju.window_starts(pt, slot, lambda X: X @ a, centers, burn=BURN, pools=POOLS)
    except ValueError as err:
        if os.path.exists(PLAN):
            os.remove(PLAN)                        # never let a later stage use a stale plan
        raise RuntimeError(f"{err}\n-> run scripts/cells/u_pool_cell.py first (it writes "
                           f"u_{TAG}_pool0.npy), then this 'plan' stage again; removed any old {PLAN}")
    for g in (0, 1):
        m = starts["group"] == g
        src = starts["source_slot"][m]
        where = (f"external pool u_{TAG}_pool{g}.npy" if starts["halfwidth"][g] is None else
                 f"source slots {src.min()}-{src.max()} (beta {pt['betas'][src.min()]:.3g}-"
                 f"{pt['betas'][src.max()]:.3g}; widened by {starts['halfwidth'][g]})")
        print(f"   starts of origin group {g} ({'reference' if g == 0 else 'beta = 1'}): {where}, "
              f"|start CV - centre| / ds median "
              f"{np.median(np.abs(starts['start_cv'][m] - centers[starts['window'][m]])) / ds:.2f}")
    with open(PLAN, "wb") as f:
        pickle.dump({"slot": slot, "cv": j, "cv_name": sel["name"], "select": sel, "centers": centers,
                     "kappa": kappa, "spacing": ds, "starts": starts}, f)
    print(f"saved {PLAN}; next: STAGE = 'timing'")

elif STAGE == "timing":
    with open(PLAN, "rb") as f:
        P = pickle.load(f)
    start = ju.umbrella_start(pt, P["slot"], P["starts"], P["centers"], P["kappa"], P["cv"],
                              phase="production")
    t0 = time.time()
    res = run(start, 20, 20)
    chk = ju.window_check(res, settle=5)
    kap_new, raised = ju.adjust_kappa(chk)
    t = res["timing"]
    sps = chk["seconds_per_sweep"]
    # NUTS calibration sweeps after every metric refit (each phase: max(min, fraction x length));
    # U1 measured: NUTS ~5-6x an HMC sweep, re-adapted HMC ~1.4x the pilot slot's
    frac, n_min = float(kw.get("hmc_calibration_fraction", 0.25)), int(kw.get("hmc_calibration_min", 4))
    n_cal = sum(max(n_min, int(np.ceil(frac * n))) for n in tuple(WARM) + (STEP_SWEEPS,))
    n_hmc = sum(WARM) + STEP_SWEEPS + N_SHORT - n_cal
    adapt_min = (1.4 * n_hmc + 6.0 * n_cal) * sps / 60 + 4.0          # + ~4 min compilation
    full_min = 1.4 * (SETTLE + KEEP - N_SHORT) * sps / 60
    print(f"\ntiming: compile {t['compile'] / 60:.1f} min, {sps:.2f} s/sweep for {len(P['starts']['theta'])} "
          f"chains (pilot: {s_pilot:.1f} s for {pt['n_replicas']}); acceptance median "
          f"{np.nanmedian(chk['acceptance']):.2f} (pilot slot step size, restraint on)")
    print(f"kappa rule: {len(raised)} window(s) raised" + (f" ({raised.tolist()})" if len(raised) else "")
          + f"; frozen kappa {np.round(kap_new, 4).tolist()}")
    print(f"projected: 'adapt' ~{adapt_min:.0f} min ({n_cal} NUTS calibration sweeps at ~6x), 'full' "
          f"~{full_min:.0f} min more (cap {60 * CAP_H:.0f})")
    P.update(kappa_frozen=kap_new, timing=chk, timing_theta=np.asarray(res["state"]["theta"])[1:],
             projected_min={"adapt": adapt_min, "full": full_min})
    with open(PLAN, "wb") as f:
        pickle.dump(P, f)
    with open(CK_T, "wb") as f:
        pickle.dump(res, f)
    print(f"saved {PLAN}, {CK_T}; next: STAGE = 'adapt'")

elif STAGE == "settle":
    # restrained chains at the pilot slot's own settings (no adaptation, frozen kappa) from the timing
    # run's end states, so that chains far from their window settle before 'adapt' (protocol rule;
    # U3: the pilot-side starts lag 4-10 spacings in the upper windows). Per chain, the position over
    # time separates transit (still moving) from force balance (stationary but displaced: that start
    # set resists the CV), and V by start set per window. Resumable; 'adapt' then starts from the
    # settled states (an earlier adapt checkpoint is kept as *_before_settle.pkl).
    CK_S = f"{PRE}_{TAG}_settle.pkl"
    with open(PLAN, "rb") as f:
        P = pickle.load(f)
    n_prev = 0
    if os.path.exists(CK_S):
        with open(CK_S, "rb") as f:
            n_prev = len(pickle.load(f)["V"])
    st = dict(P["starts"], theta=P["timing_theta"])
    start = ju.umbrella_start(pt, P["slot"], st, P["centers"], P["kappa_frozen"], P["cv"], phase="production")
    res = run(start, max(N_SETTLE - n_prev, 0), SETTLE_MIN, ck=CK_S)
    S, cvc, c, k, win, grp = ju._run_arrays(res)
    s, ds, n = S[:, :, cvc], float(P["spacing"]), S.shape[0]
    Vr = np.asarray(res["V"], float)[:, 1:]
    marks = [m for m in (10, n // 4, n // 2, 3 * n // 4, n) if m >= 10]
    print(f"\n{n} restrained sweeps; position (s - c)/ds of each start set, means of the 10 sweeps ending at "
          f"sweep {marks}; last: V(set 0) - V(set 1) over the last quarter")
    for w_ in range(int(win.max()) + 1):
        i0, i1 = (np.flatnonzero((win == w_) & (grp == g))[0] for g in (0, 1))
        pos = lambda i: " ".join(f"{(s[m - 10:m, i].mean() - c[i]) / ds:+6.2f}" for m in marks)
        dV = Vr[-max(n // 4, 1):, i0].mean() - Vr[-max(n // 4, 1):, i1].mean()
        print(f"   window {w_:2d} (c {c[i0]:6.1f}, kappa {k[i0]:.3g}): set 0 {pos(i0)} | set 1 {pos(i1)} | "
              f"dV {dV:+7.1f}")
    if n >= N_SETTLE:
        P["timing_theta"] = np.asarray(res["state"]["theta"])[1:]
        P["settled_sweeps"] = n
        with open(PLAN, "wb") as f:
            pickle.dump(P, f)
        if os.path.exists(CK_A):
            os.replace(CK_A, CK_A.replace(".pkl", "_before_settle.pkl"))
        print(f"settled states saved in {PLAN}; next: STAGE = 'adapt' (starts fresh from them)")
    else:
        print(f"{n} of {N_SETTLE} sweeps in the budget: rerun 'settle' to continue")

elif STAGE == "adapt":
    with open(PLAN, "rb") as f:
        P = pickle.load(f)
    st = dict(P["starts"], theta=P["timing_theta"])          # restrained 20 sweeps already
    start = ju.umbrella_start(pt, P["slot"], st, P["centers"], P["kappa_frozen"], P["cv"], phase="warmup")
    res = run(start, N_SHORT, max(20, 1.5 * P["projected_min"]["adapt"]), ck=CK_A,
              warmup_rounds=WARM, step_adapt_sweeps=STEP_SWEEPS)
    if res["state"]["phase"] != "production" or res.get("stopped_early"):
        print("stopped before the end of 'adapt' (time budget): rerun this stage to continue")
    else:
        chk = ju.window_check(res, settle=0)
        n_prod = len(res["V"])
        print(f"\n{n_prod} production sweeps; preliminary start-set comparison (blocks of 10, NOT a verdict):")
        ju.analyze_umbrella_run(res, settle=0, block=10, n_boot=50)
        print(f"next: STAGE = 'full' (~{(SETTLE + KEEP - n_prod) * chk['seconds_per_sweep'] / 60:.0f} min, "
              f"cap {60 * CAP_H:.0f} min)")

elif STAGE == "analyze":
    # analysis only (CPU-safe, no sampling): rerun the verdict on the saved run after an analysis
    # change, dropping the first SETTLE production sweeps (U1: 200; the U2 fresh validation: 700)
    with open(CK_A, "rb") as f:
        res = pickle.load(f)
    print(f"{CK_A}: {len(res['V'])} production sweeps; analysing after {SETTLE}")
    ju.window_check(res, settle=SETTLE)
    out = ju.analyze_umbrella_run(res, settle=SETTLE, block=25)
    with open(OUT_A, "wb") as f:
        pickle.dump(out, f)
    print(f"saved {OUT_A}")

elif STAGE == "full":
    with open(CK_A, "rb") as f:
        prev = pickle.load(f)
    n_prod = len(prev["V"])
    res = run(None, max(SETTLE + KEEP - n_prod, 0), 60 * CAP_H, ck=CK_A)
    n_prod = len(res["V"])
    if n_prod < SETTLE + KEEP:
        print(f"{n_prod} of {SETTLE + KEEP} sweeps in the cap: rerun 'full' only after asking (plan)")
    ju.window_check(res, settle=SETTLE)
    out = ju.analyze_umbrella_run(res, settle=SETTLE, block=25)
    with open(OUT_A, "wb") as f:
        pickle.dump(out, f)
    print(f"saved {OUT_A}")
