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
