# SMC stage count on TNG from the finished NRPT run (todo/scaling_plan.md, Part A1). CPU, no new sampling.
# The NRPT checkpoint stores V at every rung (98 betas from 0 to 1) for every production sweep. SMC's tempering rule
# (standalone SMC: uniform weights after resampling, next beta where the ESS fraction of exp(delta V) falls to
# ess_target = 0.5) gives, at each rung's beta, the local step delta(beta) from that rung's V sample; the stage count
# is the integral of d beta / delta(beta) over [0, 1] (trapezoid over the rungs). Two versions: the EMPIRICAL step (the
# same ESS function SMC uses, on the rung's V values) and the Gaussian shortcut delta = sqrt(ln 2) / sd(V).
# Caveats: the rung samples are correlated sweeps of one replica stream (ESS of the sample < 1024); the empirical ESS
# at small fractions of the sample is noisy; SMC's population at a beta is not NRPT's rung sample, but both target
# the same pi_beta (same target V and reference), so this is a property of the path, not a transferred setting.
# Needs: the notebook setup (WORKDIR) of the TNG image and N_PATH of nrpt_physical_cell.py (the finished TNG run).
import os
import numpy as np
from spased.dev import nrpt_physical as nr
from spased.dev.jax_smc2 import cess_fraction

# %% [A1] stage count of SMC's rule along the NRPT run's ladder
ESS_TARGET = 0.5                                     # standalone SMC's ess_target default (SMCSettings, Dau & Chopin)
st_a1 = nr.load_checkpoint(N_PATH)
b_a1 = np.asarray(st_a1["betas"], np.float64)
Vp = np.stack(st_a1["prod"]["V"]).astype(np.float64)                     # (sweeps, N)
n_sw, N_a1 = Vp.shape
sdV = Vp.std(axis=0, ddof=1)
logW_u = np.full(n_sw, -np.log(n_sw))


def step_empirical(v):
    """Largest delta with ESS fraction of exp(delta v) >= ESS_TARGET (bisection; 1.0 if even delta = 1 qualifies)."""
    if cess_fraction(logW_u, v, 1.0) >= ESS_TARGET:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        lo, hi = (mid, hi) if cess_fraction(logW_u, v, mid) >= ESS_TARGET else (lo, mid)
    return lo


d_emp = np.array([step_empirical(Vp[:, k]) for k in range(N_a1)])
d_gau = np.sqrt(-np.log(ESS_TARGET)) / sdV
dens_e, dens_g = 1.0 / d_emp, 1.0 / d_gau                                 # stages per unit beta
cum_e = np.concatenate([[0.0], np.cumsum(0.5 * (dens_e[1:] + dens_e[:-1]) * np.diff(b_a1))])
cum_g = np.concatenate([[0.0], np.cumsum(0.5 * (dens_g[1:] + dens_g[:-1]) * np.diff(b_a1))])
print(f"[A1] {N_a1} rungs, {n_sw} production sweeps per rung; ESS target {ESS_TARGET}")
print(f"[A1] projected SMC stages from beta 0 to 1: empirical {cum_e[-1]:.0f}, Gaussian {cum_g[-1]:.0f} "
      f"(Lambda of the run {st_a1['rounds'][-1]['Lambda']:.1f}; sqrt(pi) Lambda / sqrt(ln 2) = "
      f"{np.sqrt(np.pi) * st_a1['rounds'][-1]['Lambda'] / np.sqrt(np.log(2)):.0f} for comparison)")
edges = [0.0, 1e-3, 1e-2, 1e-1, 1.0]
for lo_, hi_ in zip(edges[:-1], edges[1:]):
    se = np.interp(hi_, b_a1, cum_e) - np.interp(lo_, b_a1, cum_e)
    sg = np.interp(hi_, b_a1, cum_g) - np.interp(lo_, b_a1, cum_g)
    print(f"  beta {lo_:g}-{hi_:g}: empirical {se:6.1f} stages, Gaussian {sg:6.1f}")
# variation across time blocks of the production run (review 2026-11-23): the same calculation per quarter of the
# sweeps; the answer is CONDITIONAL on the configurations the checkpoint represents (its global coverage is unverified)
blk = np.array_split(np.arange(n_sw), 4)
tot_b = []
for ib in blk:
    lw_ = np.full(len(ib), -np.log(len(ib)))
    def se_(v, lw=lw_):
        if cess_fraction(lw, v, 1.0) >= ESS_TARGET:
            return 1.0
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if mid <= lo or mid >= hi:
                break
            lo, hi = (mid, hi) if cess_fraction(lw, v, mid) >= ESS_TARGET else (lo, mid)
        return lo
    de_ = 1.0 / np.array([se_(Vp[ib, k]) for k in range(N_a1)])
    dg_ = Vp[ib].std(axis=0, ddof=1) / np.sqrt(-np.log(ESS_TARGET))
    tot_b.append((float(np.sum(0.5 * (de_[1:] + de_[:-1]) * np.diff(b_a1))),
                  float(np.sum(0.5 * (dg_[1:] + dg_[:-1]) * np.diff(b_a1)))))
print("[A1] per quarter of the production sweeps (empirical / Gaussian): "
      + "; ".join(f"{e:.0f} / {g:.0f}" for e, g in tot_b)
      + "  -- conditional on the configurations the NRPT checkpoint represents")
print(f"{'rung':>4s} {'beta':>9s} {'sd(V)':>9s} {'step emp':>10s} {'step Gauss':>10s} {'emp/Gauss':>9s}")
for k in list(range(0, N_a1, max(1, N_a1 // 16))) + [N_a1 - 1]:
    print(f"{k:4d} {b_a1[k]:9.3g} {sdV[k]:9.3g} {d_emp[k]:10.3g} {d_gau[k]:10.3g} {d_emp[k] / d_gau[k]:9.2f}")

# %% [A1b] cross-check against the TNG SMC-S run's actual stages (affine_scalable, M 256; 13 stages to beta 1.4e-3,
# history 2026-11-18): predicted cumulative stage count at each of its committed betas vs its stage index
from spased.dev import smc_mutation as sm
p_smcs = os.path.join(WORKDIR, "smc_standalone_toy_affine_scalable.pkl")   # the cell's _NAME for affine_scalable
if os.path.exists(p_smcs):
    rec_s = sm.load_checkpoint(p_smcs)["records"]
    bs = np.array([r["beta_new"] for r in rec_s])
    print(f"[A1b] SMC-S records: {len(bs)} stages to beta {bs[-1]:.3g}")
    print(f"{'stage':>5s} {'beta':>10s} {'predicted (emp)':>16s} {'predicted (Gauss)':>18s}")
    for i, b in enumerate(bs, 1):
        print(f"{i:5d} {b:10.4g} {np.interp(b, b_a1, cum_e):16.1f} {np.interp(b, b_a1, cum_g):18.1f}")
    print("  (the first NRPT rungs above 0 are sparse near beta 0: the prediction there is coarse)")
else:
    print(f"[A1b] no SMC-S checkpoint at {p_smcs}: set p_smcs to the TNG SMC-S affine_scalable checkpoint")
