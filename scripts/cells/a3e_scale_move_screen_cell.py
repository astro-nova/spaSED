# === A3e: would a bound-anchored scale move (+G) reach across the AGN front? (before any +G code) ===
# The move: x_i -> l + g (x_i - l) for every free pixel of one bounded spatial field (component),
# g sampled by a slice on s = ln g with log density h(s) = ln pi_beta(T_s x) + n s (physical
# coordinates; prior incl. spatial priors and the tempered likelihood; n = scaled coordinates; the
# n s term is not tempered); proposals outside the prior box are rejected, never clipped.
# Part 1 (CPU, numpy, minutes): on stored front states (ladder snapshots at slots where P1's f_up is
#   between 0.15 and 0.85), per bounded spatial field and origin group: mean, sd, quantiles, bound
#   fractions, the scale-invariant shape sd / (mean - l) and the normalized pattern (x - l) / (mean - l)
#   (a scale move preserves both), and the feasible range of g per state (expansion is capped by the
#   pixel closest to the upper bound; contraction never is), against the g that would carry one
#   group's level to the other's.
# Part 2 (GPU or CPU-JAX, ~5-15 min; RUN_PROFILE): h(s) on a fine ln g grid (+-0.3, step 0.005) for a few states per
#   group and field at their slot's beta: the width of the region within 3 of the maximum (the
#   move's useful reach) and whether the other group's level lies inside it.
import pickle, numpy as np

PILOT = f"pt_pilot_{TAG}.pkl"
BURN, F_LO, F_HI = 0.2, 0.15, 0.85
RUN_PROFILE = False                      # True: Part 2 (needs model, obs_list, sm, spatial_priors, emulator)
N_PROFILE, N_GRID, REACH, S_HALF = 6, 121, 3.0, 0.3   # ln g grid: +-S_HALF around the state, step 0.005
with open(PILOT, "rb") as f:
    res = pickle.load(f)
with open(f"a3a_{TAG}.pkl", "rb") as f:
    a3a = pickle.load(f)
betas = np.asarray(res["betas"], float)
N = len(betas)
ID = np.asarray(res["identity"])
n_sw = len(ID)
T0 = int(BURN * n_sw)
last = np.full(N, -1)
LAB = np.empty_like(ID)
for t in range(n_sw):
    last[ID[t, 0]] = 0
    last[ID[t, -1]] = 1
    LAB[t] = last[ID[t]]
fup = np.asarray(a3a["f_up"], float)
front = np.flatnonzero((fup >= F_LO) & (fup <= F_HI))
LS = np.asarray(res["ladder_samples"])                   # (n_snap, N, ndim)
lsw = np.asarray(res["ladder_sweeps"], int)
ok = lsw >= T0
LS, lsw = LS[ok], lsw[ok]
print(f"front slots {front.tolist()} (beta {betas[front[0]]:.3g}-{betas[front[-1]]:.3g}, f_up "
      f"{F_LO}-{F_HI}); {len(lsw)} ladder snapshots after burn-in")
X, G, K = [], [], []                                     # states, origin label, slot
for i, t in enumerate(lsw):
    for k in front:
        if LAB[t, k] >= 0:
            X.append(LS[i, k]); G.append(LAB[t, k]); K.append(k)
X, G, K = np.asarray(X, float), np.asarray(G), np.asarray(K)
print(f"{len(X)} front states: {np.sum(G == 0)} reference-origin, {np.sum(G == 1)} beta=1-origin")

layout = model.layout
lo_b, hi_b = layout.bounds()
ny, nx = layout.grid_shape
fields = []
for name in layout.spatial_names:
    if name not in model.theta_index:
        continue
    idx = np.arange(model.ndim)[model.theta_index[name]]
    n_comp = len(idx) // (ny * nx)
    for c in range(n_comp):
        ii = idx.reshape(ny * nx, n_comp)[:, c]
        l, u = lo_b[ii][0], hi_b[ii][0]
        if np.isfinite(l):
            fields.append((f"{name}{'' if n_comp == 1 else f'_{c}'}", ii, l, u))

print(f"\n{'field':>16} {'grp':>3} {'mean':>7} {'sd':>6} {'q10/q50/q90':>20} {'@lo%':>5} {'@hi%':>5} "
      f"{'sd/(m-l)':>8} {'g_max med':>9} {'g needed':>8} {'feasible%':>9} {'pattern r':>9}")
summary = {}
for fname, ii, l, u in fields:
    x = X[:, ii]
    width = (u - l) if np.isfinite(u) else max(np.abs(l), 1.0)
    m = x.mean(1)
    sdv = x.std(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gmax = np.where(np.isfinite(u), np.min(np.where(x > l, (u - l) / (x - l), np.inf), axis=1), np.inf)
        shape = sdv / (m - l)
        patt = (x - l) / (m - l)[:, None]
    pat_mean = [patt[G == g].mean(0) for g in (0, 1)]
    r = np.corrcoef(pat_mean[0], pat_mean[1])[0, 1]
    lev = [m[G == g].mean() - l for g in (0, 1)]
    row = {}
    for g in (0, 1):
        s = G == g
        # g carrying this group's level to the other group's
        need = lev[1 - g] / max(lev[g], 1e-12)
        feas = np.mean(gmax[s] >= need) if need > 1 else 1.0
        q = np.quantile(x[s].mean(0), [0.1, 0.5, 0.9])
        at_lo = 100 * np.mean(x[s] < l + 0.01 * width)
        at_hi = 100 * np.mean(x[s] > u - 0.01 * width) if np.isfinite(u) else 0.0
        print(f"{fname:>16} {g:3d} {m[s].mean():7.3f} {sdv[s].mean():6.3f} "
              f"{q[0]:6.2f}/{q[1]:6.2f}/{q[2]:6.2f} {at_lo:5.1f} {at_hi:5.1f} {np.nanmean(shape[s]):8.3f} "
              f"{np.median(gmax[s]):9.2f} {need:8.2f} {100 * feas:9.0f} {r if g == 0 else np.nan:9.2f}")
        row[g] = {"mean": m[s].mean(), "shape": np.nanmean(shape[s]), "need": need, "feasible": feas,
                  "gmax_med": np.median(gmax[s])}
    summary[fname] = row
print("\nreading: a scale move fits where the groups differ in level but keep sd/(mean - l) and the "
      "pattern (r ~ 1); g needed > g_max (feasible% low) blocks the expansion direction; the contraction "
      "direction (g needed < 1) is never blocked by the upper bound")

if RUN_PROFILE:
    import jax, jax.numpy as jnp
    import spased.fitting.jax_pt as jpt
    from spased.fitting.prior_draws import _as_prior_set
    assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
    model.set_parameters(res["theta_ref"])
    target, _ = jpt._cached_scene_target(
        obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), res["preconditioners"],
        tuple(float(b) for b in res["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
    sl = target["slice"]
    lp_ref, V_th = jax.jit(jax.vmap(sl["phys_log_ref"])), jax.jit(jax.vmap(target["V_theta"]))
    box_lo, box_hi = np.asarray(sl["lo"], float), np.asarray(sl["hi"], float)
    rng = np.random.default_rng(0)
    profile = {"n_grid": N_GRID, "s_half": S_HALF, "reach": REACH}   # per field: (g, s_lo, s_hi, peak, target)
    print(f"\nPart 2: h(s) = ln q(T_s x) + beta V(T_s x) + n s along feasible s, {N_PROFILE} states per "
          f"group and field; reach = the s-range within {REACH} of the maximum")
    for fname, ii, l, u in fields:
        out = []
        for g in (0, 1):
            pick = rng.choice(np.flatnonzero(G == g), min(N_PROFILE, np.sum(G == g)), replace=False)
            for j in pick:
                x0 = X[j]
                d = x0[ii] - l
                pos = d > 0
                # feasible s: every scaled coordinate inside the box (no clipping)
                with np.errstate(divide="ignore"):
                    s_hi = np.min(np.log((box_hi[ii][pos] - l) / d[pos])) if np.isfinite(u) else 2.0
                    s_lo = np.max(np.log((box_lo[ii][pos] - l) / d[pos])) if np.any(box_lo[ii] > l) else -2.0
                s_lo, s_hi = max(s_lo, -S_HALF), min(s_hi, S_HALF)
                sgrid = np.linspace(s_lo, s_hi, N_GRID)
                TH = np.repeat(x0[None], N_GRID, 0)
                TH[:, ii] = l + np.exp(sgrid)[:, None] * d
                TH = jnp.asarray(TH, jnp.float32)
                b = betas[K[j]]
                h = (np.asarray(lp_ref(TH), float) + b * np.asarray(V_th(TH), float)
                     + len(ii) * sgrid)
                h = np.where(np.isfinite(h), h, -np.inf)
                near = sgrid[h >= h.max() - REACH]
                # (a reach of one grid point means narrower than the 0.005 spacing)
                target_s = np.log(summary[fname][g]["need"])
                out.append((g, near.min(), near.max(), sgrid[np.argmax(h)], target_s))
        o = np.asarray(out, float)
        profile[fname] = o
        for g in (0, 1):
            r_ = o[o[:, 0] == g]
            if len(r_):
                inside = np.mean((r_[:, 4] >= r_[:, 1]) & (r_[:, 4] <= r_[:, 2]))
                print(f"   {fname:>16} group {g}: reach width median {np.median(r_[:, 2] - r_[:, 1]):.3f}, "
                      f"in ln g [{np.median(r_[:, 1]):+.3f}, "
                      f"{np.median(r_[:, 2]):+.3f}], peak {np.median(r_[:, 3]):+.3f}; ln g to the other "
                      f"group's level {np.median(r_[:, 4]):+.3f}, inside the reach in {100 * inside:.0f}% of states")
with open(f"a3e_{TAG}.pkl", "wb") as f:
    pickle.dump({"front": front, "summary": summary,
                 "profile": profile if RUN_PROFILE else None}, f)
print(f"saved a3e_{TAG}.pkl")
