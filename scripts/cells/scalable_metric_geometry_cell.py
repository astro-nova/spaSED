# === G: scalable-metric geometry comparison on the toy (no sampling) ===
# Design: todo/physical_kernel.md § Scalable metric, validation 2 (toy part); code: spased/dev/scalable_metric.py
# (CPU tests passed 2026-11-18). Run after smc_standalone_toy_cell.py [S0] (it needs `target`, `model`,
# `prepared`, `WORKDIR`, `_NAME`, `sm` = spased.dev.smc_mutation). One GPU job at a time; a few minutes.
#
# For each population and beta, from the same weighted samples:
# - the dense validation metric (physical_kernel.build_affine_metric: the reference) and the scalable candidates
#   M2 (per-pixel blocks + CDF 5/3 lifting), M1 (per-pixel blocks + dense 2 x 2-cell coarse level), B0 (DCT
#   benchmark), each with the completion, shared coupling and exact collective correction;
# - lambda: generalized eigenvalues of (Sigma_candidate, Sigma_dense). All 1 = the dense metric. kappa = max/min:
#   HMC in the candidate's coordinates on a target the dense metric whitens has condition kappa (cost ~ sqrt(kappa)
#   relative to the dense metric, in the Gaussian picture);
# - the contrast check (eigenvalues of F^T D F: 1 = the dense metric's conditional contrast geometry) and the
#   collective check (D_c A A^T D_c^T against C_a: exact by construction);
# - a cross-check of the matrix-free H0 against the dense metric (the dense metric's own contrast spectrum is 1);
# - each build's report (seconds, probes, block conditions, locality residuals, response mismatch).
# Populations: (a) beta = 1: the final population of SMC-S affine_dense_shear; (b) beta = 0: exact prior draws;
# (c) intermediate beta incl. the ridge window 0.1-0.35: NRPT's stored production rung samples in
# 05_exploration.h5 (diagnostic only, never a method input; user 2026-11-18). The rung choice (log-spaced, plus three
# in the ridge window) is a diagnostic choice, not a setting. Results -> WORKDIR/scalable_geometry_toy.json.

# %% [G0] setup
import json, os, time
import numpy as np
import scipy.linalg
from spased.dev import physical_kernel as pk
from spased.dev import scalable_metric as smet
from spased.dev.jax_smc2 import SMCStop
from spased.fitting.storage import read_run, run_segments

_cfg = target["slice"]
_mparts = dict(target["metric_parts"])
st_g = smet.scene_structure(prepared.observations, model, model.components, _mparts)
space_g = pk.make_space(_cfg["phys_log_ref"], target["V_theta"], _cfg["lo"], _cfg["hi"], target["ndim"],
                        metric_parts=dict(_mparts, structure=st_g), collective=target["collective"],
                        shear=target["shear"])
d_g = int(target["ndim"])
KINDS_G = ("m2", "m1", "b0")
print(f"ndim {d_g}: {st_g['n_pix']} pixels x {st_g['n_b']} slots {st_g['slot_names']} (q {st_g['q'].tolist()}), "
      f"{st_g['n_s']} shared; reach {st_g['reach']}; lifting levels "
      f"{len(smet.lifting_strides(st_g['n_y'], st_g['n_x']))}")

# %% [G1] populations
pops = []
_st_dense = sm.load_checkpoint(os.path.join(WORKDIR, _NAME["affine_dense_shear"] + ".pkl"))
assert _st_dense["status"] == "done", "the dense SMC-S run is not finished"
_fp = sm.final_population(_st_dense)
pops.append(("SMC-S dense final", 1.0, np.asarray(_fp["theta"], np.float32), np.asarray(_fp["weights"], float)))
_prior = np.asarray(target["sample_reference"](np.random.default_rng(20261118), 4096), np.float32)
pops.append(("exact prior draws", 0.0, _prior, np.ones(len(_prior))))
EXPLORE_H5 = os.path.join(WORKDIR, "05_exploration.h5")
_segs = [s_ for s_ in run_segments([EXPLORE_H5], "explore") if s_[2]["phase"] == "production"]
assert _segs, f"no production segments of 'explore' in {EXPLORE_H5}"
_ladder = np.asarray(_segs[0][2]["betas"], float)
_pos = np.flatnonzero(_ladder > 0)
_want = list(10 ** np.linspace(np.log10(_ladder[_pos].min()), 0.0, 7)) + [0.1, 0.19, 0.3]
_slots = sorted({int(_pos[np.argmin(np.abs(np.log(_ladder[_pos]) - np.log(b_)))]) for b_ in _want})
_r = read_run([EXPLORE_H5], "explore", fields=("theta",), phase="production", slots=_slots)
for j, s_ in enumerate(_slots):
    th_ = np.asarray(_r["theta"][:, j], np.float32)
    pops.append((f"NRPT rung {s_}", float(_ladder[s_]), th_, np.ones(len(th_))))
for lab, b_, th_, _w in pops:
    print(f"{lab:22s} beta {b_:9.4g}  n {len(th_)}")

# %% [G2] comparison (GPU or CPU, a few minutes); the candidates before the collective decoupling ([G5] after)


def _summary(lam):
    lam = np.sort(lam)
    return {"min": float(lam[0]), "max": float(lam[-1]), "kappa": float(lam[-1] / lam[0]),
            "within_x2": float(np.mean((lam > 0.5) & (lam < 2.0)))}


geo_rows = []
for lab, beta, th, w in pops:
    row = {"population": lab, "beta": beta, "n": int(len(th))}
    t0 = time.time()
    try:
        (Ad, _, _), _ = pk.build_affine_metric(space_g, th, w, beta)
    except SMCStop as e:
        row["dense"] = {"stop": str(e)}
        geo_rows.append(row)
        print(f"{lab}: dense metric stopped: {e}")
        continue
    Ad = np.asarray(Ad, np.float64)
    row["dense_seconds"] = time.time() - t0
    for kind in KINDS_G:
        t0 = time.time()
        try:
            (M, _, _), info, parts = smet.build_structured_metric(space_g, th, w, beta, kind=kind, return_parts=True,
                                                                  decouple=False)   # before the decoupling
        except SMCStop as e:
            row[kind] = {"stop": str(e)}
            continue
        ops = smet.make_structured_ops(st_g, kind)(M)
        A = smet.materialize(ops["apply"], d_g)
        lam = np.linalg.svd(scipy.linalg.solve_triangular(Ad, A, lower=True), compute_uv=False) ** 2
        H0 = smet.materialize(parts["h0"], d_g)
        ev_c = smet.contrast_spectrum_dense(A, H0, parts["Dc"])
        coll = smet.collective_check(ops, parts["Dc"])
        keep = {k: info[k] for k in ("build_seconds", "n_probes", "n_colours", "levels", "n_coarse",
                                     "K_max_block_condition", "B_max_block_condition", "coarse_condition",
                                     "photometry_locality_residual", "shear_locality_residual",
                                     "response_mismatch_noise_units") if k in info}
        row[kind] = {"lambda": _summary(lam), "contrast": _summary(ev_c),
                     "collective_rel_err": float(np.max(np.abs(coll - parts["Ca"])) / np.max(np.abs(parts["Ca"]))),
                     "seconds": time.time() - t0, **keep}
        if "dense_contrast" not in row:                 # matrix-free H0 vs the dense metric: should be all 1
            row["dense_contrast"] = _summary(smet.contrast_spectrum_dense(Ad, H0, parts["Dc"]))
    geo_rows.append(row)
    msg = [f"{lab} (beta {beta:.4g})"]
    for kind in KINDS_G:
        r_ = row.get(kind, {})
        if "stop" in r_:
            msg.append(f"{kind}: STOP")
        elif r_:
            msg.append(f"{kind}: kappa {r_['lambda']['kappa']:.3g} [{r_['lambda']['min']:.3g}, "
                       f"{r_['lambda']['max']:.3g}], x2 {r_['lambda']['within_x2']:.2f}; contrast "
                       f"[{r_['contrast']['min']:.3g}, {r_['contrast']['max']:.3g}]")
    print(" | ".join(msg))
with open(os.path.join(WORKDIR, "scalable_geometry_toy.json"), "w") as f:
    json.dump(geo_rows, f, indent=1, default=float)

# %% [G3] details (CPU): sanity checks and build reports per population
for row in geo_rows:
    dc = row.get("dense_contrast")
    dc_txt = "n/a" if dc is None else f"[{dc['min']:.4g}, {dc['max']:.4g}]"
    print(f"\n{row['population']} (beta {row['beta']:.4g}): dense-metric contrast check {dc_txt} "
          f"(1 = matrix-free H0 matches the dense metric)")
    for kind in KINDS_G:
        r_ = row.get(kind)
        if not r_:
            continue
        if "stop" in r_:
            print(f"  {kind}: {r_['stop']}")
            continue
        bs = r_.get("build_seconds", {})
        print(f"  {kind}: collective rel err {r_['collective_rel_err']:.2g}; build {bs.get('total', float('nan')):.2f} s "
              f"(probes {r_.get('n_probes')}, colours {r_.get('n_colours')}); block cond B "
              f"{r_.get('B_max_block_condition', float('nan')):.3g}, K {r_.get('K_max_block_condition', float('nan')):.3g}, "
              f"coarse {r_.get('coarse_condition', float('nan')):.3g}; locality phot "
              f"{r_.get('photometry_locality_residual', float('nan')):.2g}, shear "
              f"{r_.get('shear_locality_residual', float('nan')):.2g}; response mismatch "
              f"{r_.get('response_mismatch_noise_units', float('nan')):.2g} (noise units)")

# %% [G4] diagnosis (CPU + a few builds, ~1-2 min): is kappa >> the contrast spread the contrasts' regression on the
# collective coordinates? In the orthonormal basis [S | C] of span D_c^T and its complement, each metric has the same
# collective marginal (C_a, exact) and a conditional contrast covariance; they differ in the regression R = Cov(b, a)
# Cov(a)^{-1} of the contrasts b on the collective coordinates a. Per population and kind:
# - reg_mismatch = ||L^{-1} (R_cand - R_dense) C_a^{1/2}||_2, L L^T the dense conditional contrast covariance: the
#   regression error in conditional standard deviations per collective standard deviation (kappa grows ~ its 4th
#   power when large);
# - kappa_fixed_regression: kappa of a counterfactual metric with the candidate's conditional contrast covariance
#   but the dense regression (what an exact collective-contrast decoupling would leave);
# - M2's penalty where the likelihood dominates: the condition number of K^{-1/2} W^T W K^{-1/2} (R = I, one slot,
#   this grid), K the diagonal of W^T W.


def _basis(Dc):
    k = Dc.shape[0]
    Qf, _ = np.linalg.qr(Dc.T, mode="complete")
    return Qf[:, :k], Qf[:, k:]


def _blocks(Sigma, S, C):
    U = np.concatenate([S, C], axis=1)
    Sg = U.T @ Sigma @ U
    k = S.shape[1]
    Saa, Sba, Sbb = Sg[:k, :k], Sg[k:, :k], Sg[k:, k:]
    R = Sba @ np.linalg.inv(Saa)
    return Saa, R, Sbb - R @ Saa @ R.T


def _gen_kappa(Sig, Sig_ref):
    L = np.linalg.cholesky(0.5 * (Sig_ref + Sig_ref.T))
    lam = np.linalg.svd(scipy.linalg.solve_triangular(L, np.linalg.cholesky(0.5 * (Sig + Sig.T)), lower=True),
                        compute_uv=False) ** 2
    return float(lam.max() / lam.min())


diag_rows = []
for lab, beta, th, w in pops:
    (Ad, _, _), _ = pk.build_affine_metric(space_g, th, w, beta)
    Ad = np.asarray(Ad, np.float64)
    Sig_d = Ad @ Ad.T
    out = {"population": lab, "beta": beta}
    for kind in KINDS_G:
        try:
            (M, _, _), info, parts = smet.build_structured_metric(space_g, th, w, beta, kind=kind, return_parts=True,
                                                                  decouple=False)   # before the decoupling
        except SMCStop as e:
            out[kind] = {"stop": str(e)}
            continue
        A = smet.materialize(smet.make_structured_ops(st_g, kind)(M)["apply"], d_g)
        Sig_c = A @ A.T
        S, C = _basis(parts["Dc"])
        Caa, R_d, Cb_d = _blocks(Sig_d, S, C)
        _, R_c, Cb_c = _blocks(Sig_c, S, C)
        Lb = np.linalg.cholesky(0.5 * (Cb_d + Cb_d.T))
        mis = np.linalg.norm(scipy.linalg.solve_triangular(Lb, (R_c - R_d) @ np.linalg.cholesky(Caa), lower=True), 2)
        U = np.concatenate([S, C], axis=1)
        k = S.shape[1]
        Sg_fix = np.block([[Caa, Caa @ R_d.T], [R_d @ Caa, Cb_c + R_d @ Caa @ R_d.T]])
        out[kind] = {"kappa": _gen_kappa(Sig_c, Sig_d), "reg_mismatch": float(mis),
                     "kappa_fixed_regression": _gen_kappa(U @ Sg_fix @ U.T, Sig_d)}
    diag_rows.append(out)
    print(f"{lab:22s} beta {beta:9.4g} | " + " | ".join(
        f"{kd}: kappa {out[kd]['kappa']:.3g}, reg mismatch {out[kd]['reg_mismatch']:.3g}, "
        f"kappa w/ dense regression {out[kd]['kappa_fixed_regression']:.3g}" if "kappa" in out.get(kd, {}) else
        f"{kd}: STOP" for kd in KINDS_G))

_strides = smet.lifting_strides(st_g["n_y"], st_g["n_x"])
_n = st_g["n_pix"]
_W = smet.materialize(lambda v: smet.lift_synthesis(v.reshape(st_g["n_y"], st_g["n_x"], 1), _strides).reshape(-1), _n)
_G = _W.T @ _W
_s = 1.0 / np.sqrt(np.diag(_G))
_ev = np.linalg.eigvalsh(_s[:, None] * _G * _s[None, :])
print(f"\nM2 at R = I ({st_g['n_y']} x {st_g['n_x']}, {len(_strides)} levels): condition of the diagonally scaled "
      f"W^T W {(_ev.max() / _ev.min()):.3g} (eigenvalues {_ev.min():.3g} .. {_ev.max():.3g})")
with open(os.path.join(WORKDIR, "scalable_geometry_toy_diagnosis.json"), "w") as f:
    json.dump(diag_rows, f, indent=1, default=float)

# %% [G5] the collective decoupling (CPU + builds, a few minutes; after [G4]): M1 (now the leading candidate, review
# 2026-11-18) and B0 rebuilt with decouple=True (the default; CG stopping rule provisional: the float32 floor). Per
# population: kappa against the dense metric (expected: [G4]'s "kappa with the dense regression"), the true
# regression error mu after the decoupling (dense, the review's units: conditional sd weighted by the collective
# covariance) against the solver's estimate, the candidate's own mu before (true / estimated), CG iterations, the
# Ritz condition of the preconditioned operator and the decoupling's build time. M2 is parked (not rebuilt).
KINDS_G5 = ("m1", "b0")
_g4 = {r["population"]: r for r in diag_rows}
dec_rows = []
for lab, beta, th, w in pops:
    (Ad, _, _), _ = pk.build_affine_metric(space_g, th, w, beta)
    Ad = np.asarray(Ad, np.float64)
    Sig_d = Ad @ Ad.T
    out = {"population": lab, "beta": beta}
    for kind in KINDS_G5:
        try:
            (M, _, _), info, parts = smet.build_structured_metric(space_g, th, w, beta, kind=kind, return_parts=True)
        except SMCStop as e:
            out[kind] = {"stop": str(e)}
            continue
        A = smet.materialize(smet.make_structured_ops(st_g, kind)(M)["apply"], d_g)
        S, C = _basis(parts["Dc"])
        Caa, R_d, _ = _blocks(Sig_d, S, C)
        _, R_c, _ = _blocks(A @ A.T, S, C)
        H0 = smet.materialize(parts["h0"], d_g)
        Dm = C.T @ (0.5 * (H0 + H0.T)) @ C
        mu_true = np.linalg.norm(np.linalg.cholesky(Dm).T @ (R_c - R_d) @ np.linalg.cholesky(Caa), 2)
        rep = info["decoupling"]
        out[kind] = {"kappa": _gen_kappa(A @ A.T, Sig_d), "kappa_G4_fixed": _g4[lab][kind].get("kappa_fixed_regression"),
                     "mu_true": float(mu_true), "mu_estimate": rep["mu_estimate"],
                     "mu_before_true": _g4[lab][kind].get("reg_mismatch"),
                     "mu_before_estimate": rep["mu_candidate_estimate"], "iterations": rep["iterations"],
                     "kappa_ritz": rep["kappa_ritz"], "seconds": info["build_seconds"]["decoupling"]}
    dec_rows.append(out)
    print(f"{lab:22s} beta {beta:9.4g} | " + " | ".join(
        (f"{kd}: kappa {o['kappa']:.3g} (G4 fixed {o['kappa_G4_fixed']:.3g}); mu {o['mu_before_true']:.3g} -> "
         f"{o['mu_true']:.2g} (est {o['mu_before_estimate']:.3g} -> {o['mu_estimate']:.2g}); CG {o['iterations']} it, "
         f"kappa_ritz {o['kappa_ritz']:.3g}, {o['seconds']:.2f} s") if "kappa" in (o := out.get(kd, {})) else
        f"{kd}: STOP" for kd in KINDS_G5))
with open(os.path.join(WORKDIR, "scalable_geometry_toy_decoupled.json"), "w") as f:
    json.dump(dec_rows, f, indent=1, default=float)
