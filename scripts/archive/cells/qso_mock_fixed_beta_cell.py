# Fixed-beta comparison at the cold rung of the QSO-mock NRPT run (todo/qso_mock_cold_slow_mode.md, review 2: "test a
# rebuilt cold metric first"; user 2026-12-10). Question: is the slow PC1 direction (tage, M_total, dust, logzsol, L_AGN)
# slow because the frozen cold metric was built off-centre (8 production sd along PC1, during warmup relaxation), or is
# the kernel slow along PC1 even with a metric built where the cold rung samples?
# Arms (same starts, same sweeps, the same random streams = common random numbers; no swaps):
#   1 (control)  the run's frozen production kernel at rung N-1: its metric slot (rebuilt from the stored moments, as on
#                resume) and its frozen (eps, L) distribution (nr.run_fixed_beta).
#   2 (rebuilt)  the run's own construction with another metric source: M1 (the run's kind / patch) built at the beta
#                the run built the cold rung's slot at (its band's middle rung; slot 21 at rung 65, beta 0.906 here), so
#                the metric's centre and spread are the only difference, from the uniform moments of the production cold
#                states (`samples`), then a fresh Buchholz pilot at beta 1 under
#                the run's rules (its eps / L ranges for that rung, its pilot length 2**n_rounds / 2, pretune_update,
#                step_limit) from the same starts (nr.rebuild_rung_kernel). A DIAGNOSTIC: it uses production states,
#                so it is not a method; it tells whether a correctly centred metric would remove the slowness.
#   3 (later, only if arm 2 is still slow) the luminosity shear against arm 2 (not in this cell).
# Starts: production cold states at the production PC1 quantiles (i + 1/2) / C, i = 0..C-1 (a stratified draw from the
#   run's own cold distribution, extremes included as far as C allows). C = the run's batch size (one kernel call per
#   sweep; a cost choice, not a tuning). Sweeps: X_SWEEPS, set by the user ([X0] prints the cost; the run's production
#   length is the natural source, as in nrpt_front_cell [F2]).
# Scores ([X3], per arm, at matched sweeps and per wall hour): crossings of the production PC1 quartiles (levels from
#   the run's own production), per chain and in total; PC1 tau (Tukey-Hanning pooled over chains, batch means per
#   chain) and ESS / h; the first sweep at which each chain crosses the production median; the local tage step (rms per
#   sweep vs production's local HMC rms); acceptance, energy divergences, cap / boundary rejections, gradients per sweep.
# Pre-stated reading (no numeric threshold; the per-chain spread is printed so the comparison can be judged):
#   arm 2 clearly faster along PC1 (crossings / h, ESS / h, faster return of the extreme starts) -> the freeze put the
#     cold metric off-centre; the fix is the warmup / freeze rule (how the last metric's source is chosen), a method
#     change to be designed, not this production-built metric.
#   arms alike -> the metric centre is not the cause; the kernel is slow along PC1 at beta 1 -> arm 3 (shear), or the
#     direction needs a collective move.
#   arm 2 faster but its extreme starts still do not return within the run -> both: report both.
# Needs (same notebook): st_n (nr.load_checkpoint of the run), `samples` (its production cold states, keep_every 1),
#   `target` (scene_target_cell.py [S0], the same image), WORKDIR; and the namespace of todo/qso_mock_cold_checks.py
#   (pcS, Sq, top, cols, mu_s, sd_s, e_q, it: the summary-based PC1 axis and the tage column). CPU tests first:
#   pytest tests/dev/test_nrpt_physical.py -k "fixed_beta or rebuilt"
# One GPU job at a time: [X1] and [X2] are GPU, resumable (time caps per call).
import os
import numpy as np
from spased.dev import nrpt_physical as nr
from spased.dev.smc_mutation import tau_tukey_hanning, _space

# %% [X0] design and cost (CPU)
X_SWEEPS = None                 # sweeps per chain, both arms; source to state (e.g. the run's production length).
                                # Extendable: rerun [X1] / [X2] with a larger X_SWEEPS to continue the same records
P_n = st_n["prod"]
N_n = len(st_n["betas"])
T_n = len(P_n["S"])
assert len(samples) == T_n, "needs the production cold states with keep_every 1 (one per sweep)"
B_n = int(st_n["settings"]["batch_size"])
C_x = B_n
m0, s0 = pcS[:, top].mean(), pcS[:, top].std()
z_prod = (pcS[:, top] - m0) / s0                                         # production PC1, cold rung, sd units
q_lv = np.quantile(z_prod, [0.25, 0.5, 0.75])                            # crossing levels: production quartiles
q_st = (np.arange(C_x) + 0.5) / C_x
idx_x = np.array([int(np.argmin(np.abs(z_prod - np.quantile(z_prod, q)))) for q in q_st])
th0_x = np.asarray(samples, np.float32)[idx_x]
rungs_x = np.full(C_x, N_n - 1)
tp_n = P_n.get("time") or {}
s_call = tp_n["kernel"] / tp_n["calls"] if tp_n.get("calls") else np.nan
print(f"[X0] {C_x} chains at rung {N_n - 1} (beta {st_n['betas'][-1]:g}); starts at production sweeps {idx_x.tolist()}")
print(f"[X0] start PC1 (production sd): {np.round(z_prod[idx_x], 2).tolist()}; crossing levels {np.round(q_lv, 2)}")
n_pil_x = 2 ** int(st_n["settings"]["n_rounds"]) // 2                 # the run's last pilot length (draws)
print(f"[X0] production: {T_n} sweeps; ~{s_call:.2f} s per kernel call (production mean over all rungs; the cold rung's "
      f"L is longer, so more) -> ~{s_call * T_n / 3600:.2f} h per arm at {T_n} sweeps; arm 2 adds a metric build and a "
      f"pilot of {n_pil_x} draws ({-(-n_pil_x // C_x)} sweeps of {C_x} chains)")

# %% [X1] arm 1: the frozen kernel (GPU; resumable; X1_CAP_H the wall cap of this call)
X1_CAP_H = None
assert X_SWEEPS is not None and X1_CAP_H is not None, "set X_SWEEPS and X1_CAP_H after reading [X0]"
# the restarted stage 3 (2026-12-10): is this `target` the run's target? V is centred on stage 3's reference, so a new
# reference may shift V by a constant (same posterior; the kernels see no difference), nothing else. Check at the starts:
# V(now) - V(run) the same constant to float32 recomputation, and the summaries (the PC1 scores' input) unchanged.
# Tolerance: the driver's own float32 recomputation tolerance (nr._V_RECOMPUTE_TOL, its resume check), not a new number.
_, V_fn_x = nr._compiled(target, nr._run_settings(st_n), _space(target, False))
V_run = np.stack(P_n["V"])[idx_x, N_n - 1]
dV = nr._V_batched(V_fn_x, th0_x, B_n, nr._float_dtype()) - V_run
tol_V = 2 * nr._V_RECOMPUTE_TOL * (1.0 + np.max(np.abs(V_run)))
dS = np.max(np.abs(nr._summaries(target, th0_x).astype(np.float64)
                   - np.stack(P_n["S"])[idx_x, N_n - 1].astype(np.float64)))
print(f"[X1] V(now) - V(run) at the starts: mean {dV.mean():+.4g}, spread (max - min) {np.ptp(dV):.3g} (tolerance "
      f"{tol_V:.3g}); summaries max |difference| {dS:.3g}")
tol_S = nr._V_RECOMPUTE_TOL * (1.0 + np.max(np.abs(np.stack(P_n["S"])[idx_x, N_n - 1])))   # the same tolerance
if not (np.ptp(dV) <= tol_V and dS <= tol_S):
    raise RuntimeError("[X1] this target is not the run's target up to a constant in V (or its summaries differ): "
                       "stop and compare model / data / stage-3 reference before any GPU run")
X1_PATH = os.path.join(WORKDIR, "qso_fixed_frozen.pkl")
fx1 = nr.run_fixed_beta(target, st_n, rungs_x, th0_x, X_SWEEPS, seed=1, checkpoint_path=X1_PATH,
                        time_budget=3600 * X1_CAP_H)
print(f"[X1] status {fx1['status']}, sweep {fx1['sweep']} of {X_SWEEPS}, {fx1['seconds'] / 3600:.2f} h")

# %% [X2] arm 2: rebuilt cold metric + fresh pilot (GPU; the kernel is saved; the run resumes like [X1])
X2_CAP_H = None
assert X_SWEEPS is not None and X2_CAP_H is not None, "set X2_CAP_H"
K2_PATH = os.path.join(WORKDIR, "qso_fixed_rebuilt_kernel.pkl")
if os.path.exists(K2_PATH):
    kr2 = nr.load_checkpoint(K2_PATH)
else:
    kr2 = nr.rebuild_rung_kernel(target, st_n, N_n - 1, np.asarray(samples, np.float64), th0_x, seed=1)
    nr._save(K2_PATH, kr2)
fz = st_n["dist"][N_n - 1]
print(f"[X2] frozen: E[eps] {fz['p'] @ fz['eps']:.3g}, E[L] {fz['p'] @ fz['L']:.1f}, E[eps L] "
      f"{fz['p'] @ (fz['eps'] * fz['L']):.3g} | rebuilt: E[eps] {kr2['dist']['p'] @ kr2['dist']['eps']:.3g}, E[L] "
      f"{kr2['dist']['p'] @ kr2['dist']['L']:.1f}, E[eps L] {kr2['dist']['p'] @ (kr2['dist']['eps'] * kr2['dist']['L']):.3g}")
X2_PATH = os.path.join(WORKDIR, "qso_fixed_rebuilt.pkl")
fx2 = nr.run_fixed_beta(target, st_n, rungs_x, th0_x, X_SWEEPS, seed=1, checkpoint_path=X2_PATH,
                        time_budget=3600 * X2_CAP_H, kernel=kr2)
print(f"[X2] status {fx2['status']}, sweep {fx2['sweep']} of {X_SWEEPS}, {fx2['seconds'] / 3600:.2f} h "
      f"(+ metric {kr2['build_seconds'] / 60:.1f} min, pilot {kr2['pilot_seconds'] / 60:.1f} min)")

# %% [X3] reading (CPU)
fx1 = nr.load_checkpoint(X1_PATH)
fx2 = nr.load_checkpoint(X2_PATH)
kr2 = nr.load_checkpoint(K2_PATH)
n_x = min(fx1["sweep"], fx2["sweep"])                                    # matched sweeps
print(f"[X3] matched {n_x} sweeps x {C_x} chains. PC1 in production sd (production mean 0); levels {np.round(q_lv, 2)}")


def _arm(fx, label, setup_s=0.0):
    S = np.stack(fx["rec"]["S"])[:n_x].astype(np.float64)               # (n, C, Q)
    z = ((((S[..., cols] - mu_s) / sd_s) @ e_q) - m0) / s0               # (n, C)
    z = np.concatenate([z_prod[idx_x][None], z], axis=0)                 # with the start
    hours = fx["seconds"] * n_x / fx["sweep"] / 3600                     # this arm's wall time for n_x sweeps
    cross = np.array([[int(np.sum(np.diff(np.sign(z[:, c] - lv)) != 0)) for lv in q_lv] for c in range(C_x)])
    tau_th = tau_tukey_hanning(z[1:].T)
    tau_bm = np.array([nr.tau_batch_means(z[1:, c]) for c in range(C_x)])
    ess = n_x * C_x / (2 * tau_th) if np.isfinite(tau_th) else np.nan
    med_first = [int(np.argmax(np.diff(np.sign(z[:, c] - q_lv[1])) != 0)) + 1
                 if np.any(np.diff(np.sign(z[:, c] - q_lv[1])) != 0) else None for c in range(C_x)]
    tg = S[..., cols[it]]
    rms_tage = np.sqrt(np.mean(np.diff(np.concatenate([Sq[idx_x, top, it][None], tg]), axis=0) ** 2))
    acc = np.stack(fx["rec"]["accp"])[:n_x]
    ed = np.stack(fx["rec"]["ediv"])[:n_x]
    cap = np.stack(fx["rec"]["cap"])[:n_x] if fx["rec"].get("cap") else None
    grad = (np.stack(fx["rec"]["L"])[:n_x] * np.stack(fx["rec"]["ntr"])[:n_x]).mean() if fx["rec"].get("L") else np.nan
    print(f"\n[X3] {label}: {hours:.2f} h for {n_x} sweeps (+ setup {setup_s / 3600:.2f} h); gradients per chain-sweep "
          f"{grad:.0f}; acceptance {acc.mean():.2f}; energy divergences {int(ed.sum())}; cap / boundary rejections "
          f"{'n/a' if cap is None else f'{cap.mean():.3f}'}")
    print(f"      crossings of the quartiles: total {cross.sum()} ({cross.sum() / hours:.1f} / h, "
          f"{cross.sum() / (hours + setup_s / 3600):.1f} / h incl. setup); per chain (start z -> crossings of q25 q50 q75):")
    for c in range(C_x):
        print(f"        chain {c:2d}: start {z[0, c]:+5.2f}, end {z[-1, c]:+5.2f}, quarter means "
              + " ".join(f"{q.mean():+5.2f}" for q in np.array_split(z[1:, c], 4))
              + f"; crossings {cross[c].tolist()}; first median crossing "
              f"{med_first[c] if med_first[c] is not None else 'never'}")
    print(f"      PC1 tau: Tukey-Hanning pooled {tau_th:.1f} (ESS {ess:.1f}, {ess / hours:.1f} / h); batch means per chain "
          f"median {np.nanmedian(tau_bm):.1f} (range {np.nanmin(tau_bm):.1f}-{np.nanmax(tau_bm):.1f}); a tau near "
          f"n_x / (2 sqrt(n_x)) = {n_x / (2 * np.sqrt(n_x)):.0f} or above is unresolved at this length")
    print(f"      local tage step rms {rms_tage:.4f} per sweep (production local HMC: see checks section 2's 'rms local')")
    return dict(z=z, cross=cross, hours=hours, tau=tau_th, ess=ess)


r1 = _arm(fx1, "arm 1 frozen kernel")
r2 = _arm(fx2, "arm 2 rebuilt metric + pilot", kr2["build_seconds"] + kr2["pilot_seconds"])
print(f"\n[X3] arm 2 / arm 1: crossings per hour {r2['cross'].sum() / r2['hours'] / max(r1['cross'].sum() / r1['hours'], 1e-300):.2f}, "
      f"PC1 ESS per hour {(r2['ess'] / r2['hours']) / (r1['ess'] / r1['hours']):.2f}")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for a_, r_, t_ in ((ax[0], r1, "arm 1: frozen"), (ax[1], r2, "arm 2: rebuilt")):
    a_.plot(r_["z"], lw=0.6)
    for lv in q_lv:
        a_.axhline(lv, color="k", lw=0.5, ls=":")
    a_.set_title(t_)
    a_.set_xlabel("sweep")
ax[0].set_ylabel("PC1 (production sd)")

# %% [X4] where do the arms go? (CPU; same namespace as [X3] and todo/qso_mock_cold_checks.py; agent 2026-12-17)
# [X3] (2026-12-17) showed both arms drifting to +PC1: pooled quarter means arm 1 +0.13 +0.16 +0.29 +0.36, arm 2 +0.69
# +1.25 +1.49 +1.69 (starts' mean +0.01), still rising at sweep 1024. With a drift, the quartile crossings and the
# tau / ESS of [X3] are not speed measures. This prints, by eighth of the matched sweeps and pooled over chains:
# PC1 (the summary proxy, as [X3]), V against production (minus [X1]'s constant offset), and the named proxy
# quantities; then the exact quantities (shared values, log of the summed mass) and the exact PC1 at the final states,
# which also checks the proxy; and the step distributions of both kernels.
off_V = float(np.mean(dV)) if "dV" in globals() else 0.0                  # [X1]'s V(now) - V(run) at the starts
V_prod = np.stack(P_n["V"])[:, N_n - 1]
eighths = np.array_split(np.arange(n_x), 8)
print(f"[X4] production cold rung: V sd {V_prod.std():.1f}; proxies "
      + ", ".join(f"{nm} {Sq[:, top, j].mean():.3f} (sd {Sq[:, top, j].std():.3f})" for j, nm in enumerate(names_q)))
for fx, lab in ((fx1, "arm 1 frozen"), (fx2, "arm 2 rebuilt")):
    S = np.stack(fx["rec"]["S"])[:n_x].astype(np.float64)[..., cols]     # (n, C, Q), names_q order
    z = ((((S - mu_s) / sd_s) @ e_q) - m0) / s0
    V = np.stack(fx["rec"]["V"])[:n_x] - off_V
    print(f"\n[X4] {lab}, by eighth of {n_x} sweeps, pooled over {C_x} chains")
    print("  PC1 mean     " + " ".join(f"{z[b].mean():+7.2f}" for b in eighths))
    print("  PC1 sd       " + " ".join(f"{z[b].std():7.2f}" for b in eighths))
    print("  V - V_prod   " + " ".join(f"{V[b].mean() - V_prod.mean():+7.1f}" for b in eighths))
    for j, nm in enumerate(names_q):
        print(f"  {nm:>12s} " + " ".join(f"{S[b][..., j].mean():7.3f}" for b in eighths))
    th = np.asarray(fx["theta"], np.float64)                             # final states (C, d)
    if int(fx["sweep"]) == n_x:
        q_end = np.column_stack([th[:, sh], log_mtot(th)])
        pc_end = ((((q_end - mu_q) / sd_q) @ e_q) - pc_q.mean()) / pc_q.std()
        print(f"  final states, exact PC1 (production sd): mean {pc_end.mean():+.2f}, per chain "
              f"{np.round(pc_end, 2).tolist()}; proxy at the last sweep {np.round(z[-1], 2).tolist()}")
        print("  final states, exact: " + ", ".join(f"{nm} {q_end[:, j].mean():.3f} (sd {q_end[:, j].std():.3f})"
                                                  for j, nm in enumerate(names_q)))
    else:
        print(f"  (final states are at sweep {fx['sweep']}, not {n_x}: exact values skipped)")
q_prod = np.column_stack([np.asarray(samples, np.float64)[:, sh], log_mtot(samples)])
print("\n[X4] production, exact: " + ", ".join(f"{nm} {q_prod[:, j].mean():.3f} (sd {q_prod[:, j].std():.3f})"
                                             for j, nm in enumerate(names_q)))
fz = st_n["dist"][N_n - 1]
for d_, lab in ((fz, "frozen"), (kr2["dist"], "rebuilt")):
    p_ = np.asarray(d_["p"])
    print(f"[X4] {lab} steps: E[eps] {p_ @ d_['eps']:.3g}, E[L] {p_ @ d_['L']:.1f}, E[eps L] "
          f"{p_ @ (d_['eps'] * d_['L']):.3g}")

# %% [X4b] arm 2's whole record (CPU; agent 2026-12-17). [X3] / [X4] compare the arms at matched sweeps,
# n_x = min(sweeps of X1, X2) = 1,024 while X1 is not extended, so they never show X2's extension. This reads the X2
# checkpoint as it stands (written atomically, safe during the run): pooled PC1 and V per 256 sweeps. Needs the
# namespace of [X0] (m0, s0, P_n, N_n) and qso_mock_cold_checks.py (cols, mu_s, sd_s, e_q); off_V from [X4] if set.
fx2_all = nr.load_checkpoint(os.path.join(WORKDIR, "qso_fixed_rebuilt.pkl"))
S_all = np.stack(fx2_all["rec"]["S"]).astype(np.float64)[..., cols]
z_all = ((((S_all - mu_s) / sd_s) @ e_q) - m0) / s0
V_all = np.stack(fx2_all["rec"]["V"]) - (off_V if "off_V" in globals() else 0.0)
V_ref = np.stack(P_n["V"])[:, N_n - 1].mean()
blk = np.array_split(np.arange(len(z_all)), max(1, len(z_all) // 256))
print(f"[X4b] X2 at sweep {fx2_all['sweep']} of {fx2_all['n_sweeps']} ({fx2_all['status']}); per 256 sweeps, pooled "
      f"over {z_all.shape[1]} chains:")
print("  PC1 mean   " + " ".join(f"{z_all[b].mean():+6.2f}" for b in blk))
print("  PC1 sd     " + " ".join(f"{z_all[b].std():6.2f}" for b in blk))
print("  V - V_prod " + " ".join(f"{V_all[b].mean() - V_ref:+6.1f}" for b in blk))

# %% [X5] logmass morphology along PC1 (CPU, numpy / scipy; plan todo/12_17_plan.md section 1 step 2; agent 2026-12-17)
# Needs: model (the fit's layout), samples (production cold states), and todo/qso_mock_cold_checks.py's pix, sh,
# shared_names, mu_q, sd_q, e_q, pc_q (the exact PC1). [X5c] also reads the current X2 checkpoint. Safe beside a GPU
# run only in a separate kernel with os.environ["JAX_PLATFORMS"] = "cpu" set before anything imports JAX.
# Question: does the slow direction move the mass map uniformly (one level, which M1's mean coordinate already holds),
# or does it change the map's shape broadly (a low-frequency pattern M3's extra rows could hold) or locally?
# Per comparison: D = mean map of the upper-PC1 states - mean map of the lower-PC1 states (dex per pixel);
# uniform shift u = spatial mean of D; residual r = D - u; RMS of r; share of |r|^2 at 2-D orthonormal DCT
# frequencies max(ky, kx) <= K (K = 1: the 3 non-constant rows of the plan's 2 x 2 block; K = 2: the 8 of 3 x 3).
# Time halves repeat it on disjoint data; corr(r_half1, r_half2) says whether the pattern is repeatable. Caveat:
# production drifted along PC1 in time, so the quartiles are partly early vs late states and D can include any other
# slow relaxation.
from scipy.fft import dctn
import matplotlib.pyplot as plt

ny_g, nx_g = model.pixel_grid.n_y, model.pixel_grid.n_x
lo_b, hi_b = model.layout.bounds()
lo_m, hi_m = lo_b[pix].reshape(ny_g, nx_g), hi_b[pix].reshape(ny_g, nx_g)
X_p = np.asarray(samples, np.float64)
M_p = X_p[:, pix].reshape(-1, ny_g, nx_g)                                # production logmass maps (T, ny, nx)
z_p = (pc_q - pc_q.mean()) / pc_q.std()                                  # exact PC1, production sd
q25_p, q75_p = np.quantile(z_p, [0.25, 0.75])
kmax_g = np.maximum(*np.meshgrid(np.arange(ny_g), np.arange(nx_g), indexing="ij"))
K_list = list(range(1, max(ny_g, nx_g)))


def _decompose(D):
    u = float(D.mean())
    r = D - u
    c2 = dctn(r, norm="ortho") ** 2
    tot = float(c2.sum())
    frac = np.array([c2[kmax_g <= K].sum() / tot for K in K_list]) if tot > 0 else np.full(len(K_list), np.nan)
    return dict(u=u, r=r, rms=float(np.sqrt(np.mean(r ** 2))), frac=frac)


def _split(sel):
    lo_i, hi_i = sel & (z_p <= q25_p), sel & (z_p >= q75_p)
    out = dict(n_lo=int(lo_i.sum()), n_hi=int(hi_i.sum()))
    if out["n_lo"] and out["n_hi"]:
        out.update(_decompose(M_p[hi_i].mean(0) - M_p[lo_i].mean(0)))
        out["da"] = X_p[hi_i][:, sh].mean(0) - X_p[lo_i][:, sh].mean(0)
    return out


T_p = len(M_p)
blocks_p = {"all": np.ones(T_p, bool), "first half": np.arange(T_p) < T_p // 2, "second half": np.arange(T_p) >= T_p // 2}
res_p = {k: _split(v) for k, v in blocks_p.items()}
print(f"[X5a] production: {T_p} states; PC1 quartile levels {q25_p:+.2f} / {q75_p:+.2f} (production sd)")
for k, o in res_p.items():
    if "u" not in o:
        print(f"  {k:>11s}: lower {o['n_lo']} / upper {o['n_hi']} states: an extreme is missing (inconclusive)")
        continue
    print(f"  {k:>11s}: lower {o['n_lo']} / upper {o['n_hi']} states; uniform shift {o['u']:+.4f} dex, residual RMS "
          f"{o['rms']:.4f} dex (max |r| {np.abs(o['r']).max():.4f}); residual share at max(ky,kx) <= 1 / 2 / 3: "
          + " / ".join(f"{f:.2f}" for f in o["frac"][:3]))
    print("              shared upper - lower: " + ", ".join(f"{n} {d:+.4f}" for n, d in zip(shared_names, o["da"])))
if all("r" in res_p[k] for k in ("first half", "second half")):
    print(f"  residual pattern, corr(first half, second half) = "
          f"{np.corrcoef(res_p['first half']['r'].ravel(), res_p['second half']['r'].ravel())[0, 1]:+.2f}")

# [X5b] room for a uniform shift of the whole map inside the logmass bounds, per production state
room_dn = (M_p - lo_m).reshape(T_p, -1).min(1)
room_up = (hi_m - M_p).reshape(T_p, -1).min(1)
print(f"[X5b] logmass bounds {np.unique(lo_m)} .. {np.unique(hi_m)}; uniform room down (dex) quantiles 0/5/50%: "
      f"{np.quantile(room_dn, [0, 0.05, 0.5]).round(3).tolist()}; up: {np.quantile(room_up, [0, 0.05, 0.5]).round(3).tolist()}")

# [X5c] arm 2's current final states against production (16 states: rough; the X2 checkpoint is written atomically)
fx2_now = nr.load_checkpoint(os.path.join(WORKDIR, "qso_fixed_rebuilt.pkl"))
M_2 = np.asarray(fx2_now["theta"], np.float64)[:, pix].reshape(-1, ny_g, nx_g)
o2 = _decompose(M_2.mean(0) - M_p.mean(0))
se_p = M_p.std(0) / np.sqrt(len(M_2))                                   # per-pixel scale if the 16 were independent
print(f"[X5c] arm 2 at sweep {fx2_now['sweep']} ({len(M_2)} chains) - production mean: uniform shift {o2['u']:+.4f} dex, "
      f"residual RMS {o2['rms']:.4f} dex (independent-draw noise RMS ~{np.sqrt(np.mean(se_p ** 2)):.4f}); residual "
      f"share at max(ky,kx) <= 1 / 2 / 3: " + " / ".join(f"{f:.2f}" for f in o2["frac"][:3]))

fig, ax = plt.subplots(1, 5, figsize=(20, 3.8))
for a_, img, t_ in ((ax[0], M_p.mean(0), "production mean logmass"),
                    (ax[1], res_p["all"].get("r"), "PC1 upper - lower, uniform removed"),
                    (ax[2], res_p["first half"].get("r"), "first half"),
                    (ax[3], o2["r"], "arm 2 now - production, uniform removed")):
    if img is None:
        a_.set_visible(False)
        continue
    v = np.abs(img).max() if "removed" in t_ or "half" in t_ else None
    im = a_.imshow(img, origin="lower", cmap="RdBu_r" if v else "viridis", vmin=-v if v else None, vmax=v)
    plt.colorbar(im, ax=a_, fraction=0.046)
    a_.set_title(t_, fontsize=9)
for k, o in res_p.items():
    if "frac" in o:
        ax[4].plot(K_list, o["frac"], marker=".", label=f"PC1, {k}")
ax[4].plot(K_list, o2["frac"], marker=".", label="arm 2 - production")
ax[4].set_xlabel("max(ky, kx)")
ax[4].set_ylabel("share of residual power")
ax[4].legend(fontsize=8)
plt.tight_layout()

# %% [X6] reverse test: the frozen kernel (X1's) from X2's final states (GPU; resumable; agent 2026-12-17)
# Why: after 4,096 sweeps each, the two arms settle at different PC1 levels (pooled block means, production sd):
# X1 ~ +0.3 (eighths +0.15 ... +0.40), X2 ~ +1.5 (eighths +1.59 ... +1.68 after the first). Two correct kernels at the
# same beta share one stationary distribution, so either X1 has not explored (its PC1 tau, ~25-28 by Tukey-Hanning, is
# at the estimator's cap of ~32: unresolved) or one kernel samples a different distribution. Started from X2's final
# states (mean +1.76), the frozen kernel either holds them near X2's level (X1 had not explored: the posterior extends
# there) or brings them back towards +0.3 at roughly the rate X1 relaxed (the kernels disagree: find the cause before
# any arm B / C run). In between: extend (the run is extendable). Same seed as X1 (its random streams).
# Review 2026-12-17: seed=1 replays the random streams of X1 / X2 from sweep 0 while starting from X2's final
# states (which those streams helped produce); fresh randomness (another seed) would be cleaner. The run had
# started with seed 1, so it is kept and read as exploratory; a rerun or a second reverse test uses seed=6.
X6_SWEEPS = 2048                 # ~0.5 h at X1's 0.98 h per 4,096 sweeps; extendable
X6_CAP_H = 1
fx2 = nr.load_checkpoint(X2_PATH)
assert fx2["status"] == "done", fx2["status"]
th0_rev = np.asarray(fx2["theta"], np.float32)
X6_PATH = os.path.join(WORKDIR, "qso_fixed_frozen_from_rebuilt.pkl")
fx6 = nr.run_fixed_beta(target, st_n, rungs_x, th0_rev, X6_SWEEPS, seed=1, checkpoint_path=X6_PATH,
                        time_budget=3600 * X6_CAP_H)
print(f"[X6] status {fx6['status']}, sweep {fx6['sweep']} of {X6_SWEEPS}, {fx6['seconds'] / 3600:.2f} h")

# %% [X6r] reading (CPU): per 256 sweeps, pooled PC1 of X6 against the two arms' levels
S6 = np.stack(fx6["rec"]["S"]).astype(np.float64)[..., cols]
z6 = ((((S6 - mu_s) / sd_s) @ e_q) - m0) / s0
V6 = np.stack(fx6["rec"]["V"]) - (off_V if "off_V" in globals() else 0.0)
blk6 = np.array_split(np.arange(len(z6)), max(1, len(z6) // 256))
z_start = ((((nr._summaries(target, th0_rev).astype(np.float64)[:, cols] - mu_s) / sd_s) @ e_q) - m0) / s0
S1h = np.stack(fx1["rec"]["S"])[len(fx1["rec"]["S"]) // 2:].astype(np.float64)[..., cols]
z1_level = float(np.mean((((S1h - mu_s) / sd_s) @ e_q - m0) / s0))
print(f"[X6r] start (X2's final states): PC1 mean {z_start.mean():+.2f}; X1's level over its last half {z1_level:+.2f}")
print("  PC1 mean   " + " ".join(f"{z6[b].mean():+6.2f}" for b in blk6))
print("  PC1 sd     " + " ".join(f"{z6[b].std():6.2f}" for b in blk6))
print("  V - V_prod " + " ".join(f"{V6[b].mean() - np.stack(P_n['V'])[:, N_n - 1].mean():+6.1f}" for b in blk6))
print("  per chain, last quarter mean: " + " ".join(f"{v:+.2f}" for v in z6[-len(z6) // 4:].mean(axis=0)))

# %% [X7] the factor's round trip theta -> z -> theta under both arms' metrics (no sampling; minutes; agent 2026-12-17)
# Why: the kernel starts each transition from z0 = solve(theta - c) and evaluates the density at c + apply(z0), not at
# theta; an accepted proposal becomes c + apply(zL), a rejection keeps theta. The chain is exact only if
# apply(solve(x)) = x: any round-trip error is a deterministic nudge per transition that the accept test never sees.
# It grows with |theta - c|, and X1's metric centre lies ~8 production sd from its states (X2's in their middle), so
# a systematic error (e.g. a pull towards c) could leave X1 low. Here: the round trip's displacement under each arm's
# metric, at production states and the arms' final states; its relative size, and its component along the scored
# PC1 axis (production sd per transition, sign relative to the direction towards the metric's centre). Run in the
# main notebook (the same device and float32 path as the runs) after [X1]-[X4]; needs qso_mock_cold_checks.py's
# sh, log_mtot, mu_q, sd_q, e_q, pc_q.
# Reading: a relative error at float32 rounding (~1e-6) and a PC1 nudge many orders below 1.2 sd / (transitions in a
# correlation time) rules this out. A systematic nudge towards c of order 1e-3 sd per transition or more is a
# candidate cause of the X1 / X2 gap: then fix the factor's inverse before any arm B / C run.
import jax
import jax.numpy as jnp
from spased.dev import scalable_metric as smx

space_x = _space(target, False)
s_run = nr._run_settings(st_n)
st_struct = space_x["metric_parts"]["structure"]
slot_cold = int(st_n["slot_of"][N_n - 1])
beta_b = float(st_n["betas"][int(st_n["slot_rung"][slot_cold])])
srcs = {"X1 frozen": st_n["sources"][slot_cold][1], "X2 rebuilt": kr2["source"][1]}
states = {"production": np.asarray(samples, np.float32)[::64],
          "X1 end": np.asarray(nr.load_checkpoint(X1_PATH)["theta"], np.float32),
          "X2 end": np.asarray(nr.load_checkpoint(X2_PATH)["theta"], np.float32)}


def _pc1(X):
    q = np.column_stack([np.asarray(X, np.float64)[:, sh], log_mtot(X)])
    return ((((q - mu_q) / sd_q) @ e_q) - pc_q.mean()) / pc_q.std()


ntr_mean = {lab: float(np.mean(np.stack(nr.load_checkpoint(p)["rec"]["ntr"]))) for lab, p in
            (("X1 frozen", X1_PATH), ("X2 rebuilt", X2_PATH))}
dt = nr._float_dtype()
for lab, (c_, Ca_) in srcs.items():
    (M_x, c_j, _), _info = smx.build_structured_metric(space_x, None, None, beta_b, kind=s_run.kind,
                                                       patch=int(s_run.patch), moments=(c_, Ca_),
                                                       map_batch=s_run.batch_size)
    ops_x = smx.make_structured_ops(st_struct, s_run.kind, int(s_run.patch))(M_x)
    rt = jax.jit(jax.vmap(lambda th: c_j + ops_x["apply"](ops_x["solve"](th - c_j))))
    zc = float(_pc1(np.asarray(c_j, np.float64)[None])[0])
    print(f"\n[X7] {lab} metric (centre at PC1 {zc:+.2f} production sd; {ntr_mean[lab]:.2f} transitions per sweep)")
    for sl, X in states.items():
        Xr = np.concatenate([np.asarray(rt(jnp.asarray(X[i:i + 16], dt)), np.float64) for i in range(0, len(X), 16)])
        R = Xr - X.astype(np.float64)
        D = X.astype(np.float64) - np.asarray(c_j, np.float64)
        rel = np.linalg.norm(R, axis=1) / np.linalg.norm(D, axis=1)
        dpc = _pc1(Xr) - _pc1(X)                                     # PC1 nudge per transition (production sd)
        toward = np.sign(zc - _pc1(X))
        print(f"  {sl:10s}: |round-trip error| / |theta - c| median {np.median(rel):.2e} (max {rel.max():.2e}); "
              f"PC1 nudge mean {dpc.mean():+.2e}, mean towards the centre {np.mean(dpc * toward):+.2e}, "
              f"rms {np.sqrt(np.mean(dpc ** 2)):.2e} production sd per transition")

# %% [X8] start memory, chain agreement and correlation time at growing batch lengths (CPU; existing records;
# review 2026-12-17: "how strongly each arm's 16 chains still remember their starting positions")
# Per arm, PC1 (the summary proxy, as [X3]) over the whole record:
#   * start memory: corr(chain's start PC1, chain's mean PC1) in eight successive windows (well explored: -> 0);
#   * chain agreement over the second half: between-chain sd of the chain means against the pooled sd, the mean
#     within-chain variance against the pooled variance, and the rank-normalised split R-hat (Vehtari et al. 2021,
#     max of bulk and folded);
#   * tau by batch means at growing batch lengths b on each chain's second half, averaged over chains
#     (tau_b = b var(batch means) / (2 var)); still rising at the largest b: the correlation time is not resolved;
#   * identity: the runs' stored starts equal [X0]'s, X2's kernel digest equals the saved kernel's, the rungs' betas.
from scipy.stats import norm, rankdata


def _rhat_rank(ch):
    """Rank-normalised split R-hat of chains ``ch`` (m, n): the larger of bulk and folded."""
    h = ch.shape[1] // 2
    s = np.concatenate([ch[:, :h], ch[:, h:2 * h]])

    def rhat(c):
        m_, n_ = c.shape
        W_ = c.var(axis=1, ddof=1).mean()
        B_ = n_ * c.mean(axis=1).var(ddof=1)
        return float(np.sqrt(((n_ - 1) / n_ * W_ + B_ / n_) / W_))

    def zr(c):
        r = rankdata(c, method="average").reshape(c.shape)
        return norm.ppf((r - 0.375) / (c.size + 0.25))
    return max(rhat(zr(s)), rhat(zr(np.abs(s - np.median(s)))))


z_start8 = z_prod[idx_x]
for lab, path in (("X1 frozen", X1_PATH), ("X2 rebuilt", X2_PATH)):
    fx = nr.load_checkpoint(path)
    Sx = np.stack(fx["rec"]["S"]).astype(np.float64)[..., cols]
    zz = ((((Sx - mu_s) / sd_s) @ e_q) - m0) / s0                    # (n, C)
    n_ = len(zz)
    same_start = np.array_equal(np.asarray(fx["theta0"], np.float32), np.asarray(th0_x, np.float32))
    ident = f"starts equal [X0]'s: {same_start}; betas {np.unique(fx['betas']).tolist()}"
    if "X2" in lab:
        ident += f"; kernel digest matches the saved kernel: {fx['signature'][-1] == kr2['digest']}"
    print(f"\n[X8] {lab}: {n_} sweeps x {zz.shape[1]} chains; {ident}")
    wins = np.array_split(np.arange(n_), 8)
    print("  start memory corr(start, window mean) by eighth: "
          + " ".join(f"{np.corrcoef(z_start8, zz[w].mean(0))[0, 1]:+.2f}" for w in wins))
    sh2 = zz[n_ // 2:]
    cm = sh2.mean(0)
    print(f"  second half: between-chain sd of chain means {cm.std(ddof=1):.2f} vs pooled sd {sh2.std():.2f}; "
          f"mean within-chain var / pooled var {sh2.var(axis=0, ddof=1).mean() / sh2.var():.2f}; "
          f"rank-normalised split R-hat {_rhat_rank(sh2.T):.2f} (whole record {_rhat_rank(zz.T):.2f})")
    print("  chain means (second half): " + " ".join(f"{v:+.2f}" for v in cm))
    taus = []
    for b in (16, 32, 64, 128, 256, 512):
        m_b = len(sh2) // b
        if m_b < 2:
            break
        bm = sh2[len(sh2) - m_b * b:].reshape(m_b, b, -1).mean(axis=1)                    # (m_b, C)
        tau_b = b * bm.var(axis=0, ddof=1) / (2.0 * sh2.var(axis=0, ddof=1))
        taus.append(f"b {b} ({m_b} batches): {np.mean(tau_b):.1f}")
    print("  tau by batch length (mean over chains): " + "; ".join(taus))
