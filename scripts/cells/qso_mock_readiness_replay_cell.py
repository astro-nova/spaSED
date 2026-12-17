# Readiness replay on the mock quasar's saved warmup (CPU, numpy; agent 2026-12-17)
# Design: todo/nrpt_readiness.md (revised 2026-12-17) § 5 "Quasar replay"; code spased/dev/readiness.py. Question: what
# do the readiness statistics say on a run known to have frozen mid-relaxation (todo/qso_mock_cold_slow_mode.md)?
# Diagnostic only: no thresholds exist yet; these scores, with the mock galaxy's arm A (readiness="diagnostic"), are the
# evidence for the first operating point (the user's choice).
#   [R1] round 10, the final pilot (512 sweeps): the window the check would assess before the freeze. Everything it needs
#        is stored: per-sweep post-swap summaries and V at every rung (st_n["warm"][-1]), the ladder and slot assignment
#        (unchanged by the freeze), and the frozen cold slot's source (c, C_a) (st_n["sources"]). Reconstructed fully.
#   [R2] rounds 8 and 9: their metric sources were not stored (only the final slots are), so no g / h; the within-rung
#        statistics on each half (pilot, tuned) separately at the round's top rung (the two halves use different
#        kernels and are never joined).
# Collective coordinates: the shared values and the logmass grid mean, found among the summary columns by matching the
# freeze snapshot's full states (refused if one is missing). Pre-stated expectation (not a threshold): round 10 shows
# drift (the pilot halves sat at about -3.7 and -0.8 production sd along PC1) and a large centre displacement g at the
# build rung (the source at about -8.2 production sd, width 0.60 along that axis).
# Needs: st_n (nr.load_checkpoint of the run, record_warmup True) and qso_mock_cold_checks.py's coll, lab_a.
import numpy as np
from spased.dev import readiness as rdm

# %% [R0] the records and the collective columns
warm = st_n["warm"]
r_last = max(w["round"] for w in warm)
W10 = [w for w in warm if w["round"] == r_last][-1]
N = len(st_n["betas"])
assert len(W10["betas"]) == N and np.allclose(W10["betas"], st_n["betas"]), "round 10's ladder is the frozen one"
S10 = np.stack(W10["S"]).astype(np.float64)                           # (W, N, n_summ), after each sweep's swaps
V10 = np.stack(W10["V"]).astype(np.float64)                           # (W, N)
snap = next(sn for sn in reversed(st_n["snaps"]) if sn["label"].startswith("freeze"))
a_snap = coll(np.asarray(snap["theta"], np.float64))                  # (N, k): the states after the last pilot sweep
cols_a = []
for j in range(a_snap.shape[1]):
    dev = np.max(np.abs(S10[-1] - a_snap[:, j:j + 1]), axis=0)
    i = int(np.argmin(dev))
    tol = 1e-4 * (1.0 + np.max(np.abs(a_snap[:, j])))                  # float32 summaries of the same states
    if dev[i] > tol:
        raise RuntimeError(f"[R0] collective coordinate {lab_a[j]} is not among the summaries (closest {dev[i]:.3g})")
    cols_a.append(i)
k = len(cols_a)
slot = int(st_n["slot_of"][N - 1])
band = [r for r in range(1, N) if int(st_n["slot_of"][r]) == slot]
build = int(st_n["slot_rung"][slot])
_, (c_src, Ca_src) = st_n["sources"][slot]
a_c = coll(np.asarray(c_src, np.float64)[None])[0]
names_s = [f"s{i}" for i in range(S10.shape[2])]
print(f"[R0] round {r_last}: {len(S10)} pilot sweeps, N {N}; cold band rungs {band} (slot {slot}, built at rung {build}, "
      f"beta {st_n['betas'][build]:.4g}); collective columns {dict(zip(lab_a, cols_a))}")

# %% [R1] round 10: the look the check would make before the freeze
rungs, build_res = [], None
for kr in band:
    A = S10[:, kr, cols_a]
    cols = [A, S10[:, kr, :], V10[:, kr:kr + 1]]
    names = list(lab_a) + names_s + ["V"]
    prod = None
    if kr == build:
        Z = rdm.whiten(A, a_c, Ca_src)
        build_res = rdm.build_rung(Z)
        prod = list(range(len(names), len(names) + k))
        cols.append(Z)
        names += [f"z{i}" for i in range(k)]
    rungs.append(rdm.within_rung(np.concatenate(cols, axis=1), names=[f"rung {kr}: {n_}" for n_ in names],
                                 pair_cols=list(range(k)), product_cols=prod))
T, det = rdm.scores(rungs, build_res)
dec, reasons = rdm.decide(T, det)
print(f"[R1] decision: {dec} ({'; '.join(reasons)})")
for kk in rdm.SCORE_NAMES:
    who = det["responsible"].get(kk)
    print(f"  {kk:9s} {T[kk]:9.3g}   {'' if who is None else who[1]}")
print(f"  short record (fewer than four blocks at a scale): {det['short_record']}")
if build_res is not None:
    # the displacement's physical direction: proportional to C_a^{-1} (mean a - D c), standardised by the source sd
    dmean = rungs[band.index(build)]["mean_F"][:k] * 0.5 + rungs[band.index(build)]["mean_E"][:k] * 0.5 - a_c
    phys = np.linalg.solve(Ca_src, dmean) * np.sqrt(np.diag(Ca_src))
    phys /= np.linalg.norm(phys)
    print("  g's direction in standardised collective coordinates: "
          + ", ".join(f"{n_} {v:+.2f}" for n_, v in zip(lab_a, phys) if abs(v) > 0.2))
    print(f"  per-rung d_mean of the collective coordinates (halves of the window):")
    for kr, ro in zip(band, rungs):
        print(f"    rung {kr}: " + ", ".join(f"{n_} {v:.2f}" for n_, v in zip(lab_a, ro["d_mean"][:k])))

# %% [R2] rounds 8 and 9: within-rung statistics per half at the top rung (no sources stored: no g / h)
for w in warm:
    if w["round"] not in (r_last - 2, r_last - 1):
        continue
    S_r = np.stack(w["S"]).astype(np.float64)
    V_r = np.stack(w["V"]).astype(np.float64)
    top = S_r.shape[1] - 1
    n_r = len(S_r)
    for half, sl in (("pilot", slice(0, n_r // 2)), ("tuned", slice(n_r // 2, n_r))):
        X = np.concatenate([S_r[sl, top][:, cols_a], V_r[sl, top:top + 1]], axis=1)
        Xw, dropped = rdm.trailing_window(X)
        if len(Xw) < 8:
            print(f"[R2] round {w['round']} {half}: {len(Xw)} sweeps, too short")
            continue
        ro = rdm.within_rung(Xw, names=list(lab_a) + ["V"], pair_cols=list(range(k)))
        Tr, dr = rdm.scores([ro])
        print(f"[R2] round {w['round']} {half} ({len(Xw)} sweeps at rung {top}): d_mean {Tr['d_mean']:.3g} "
              f"({dr['responsible'].get('d_mean', ('', ''))[1]}), d_var {Tr['d_var']:.3g}, d_corr {Tr['d_corr']:.3g}, "
              f"u {Tr['u']:.3g}; problems: {dr['problems'] or 'none'}")

# %% [R3] the two tests that act (user 2026-12-17: report p and sigma; warn beyond 2 sigma, act beyond 3 sigma)
chk = rdm.check(S10[:, N - 1, cols_a], S10[:, build, cols_a], a_c, Ca_src, list(lab_a), sigma_level=3.0, warn_level=2.0)
tr, ce = chk["trend"], chk["centre"]
print(f"[R3] trend at the cold rung (Spearman on {tr['batches']} batch means of {tr['b']} sweeps): overall p "
      f"{tr['p_overall']:.2g} ({tr['sigma_overall']:.1f} sigma, worst {tr['worst']})")
print("  per coordinate: " + ", ".join(f"{n_} rho {r:+.2f} ({sg:.1f} sigma)" for n_, r, sg in
                                       zip(tr["names"], tr["rho"], tr["sigma"])))
print(f"[R3] metric centre at the build rung: the window's mean {ce['distance']:.1f} metric widths away (Mahalanobis "
      f"in the metric's covariance), p {ce['p']:.2g} ({ce['sigma']:.1f} sigma); {ce['distance_window_sd']:.1f} in the "
      f"window's own covariance; offsets in metric sd: "
      + ", ".join(f"{n_} {v:+.1f}" for n_, v in zip(ce["names"], ce["offset_sd"])))
print(f"[R3] -> drift {chk['drift']}, off-centre {chk['off_centre']}, invalid {chk['invalid'] or 'no'}")
for w_ in chk["warnings"]:
    print(f"  WARNING: {w_}")
