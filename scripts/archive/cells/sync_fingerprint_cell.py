# === SYNC0 (CPU, minutes): does the reworked code compute the same posterior as the code that ran P2 / P2b? ===
# Purpose (2026-10-22): the repository is synced to the six-stage rework after P2b. P2b's numbers (exploration ladder,
# frozen regions, segment sums, weights) stay comparable with later runs (the SMC screen, P3) only if the sampler's
# target is unchanged: V(theta) (log-likelihood relative to the reference point, as the driver evaluates it), the
# prior up to a constant, the parameter layout and the summary matrix.
# [PRE] runs on the OLD code (commit 6d0ddb8) before syncing; [POST] runs on the reworked code after syncing, with the
# reworked notebook setup (Model, ContinuityPrior(pixel_sigma=...), ...). Both in a CPU kernel (set
# os.environ["JAX_PLATFORMS"] = "cpu" before importing jax) after the notebook setup cell, so a GPU job is undisturbed.
# Needs obs_list, model (with its emulator), sm, spatial_priors, and WD = the P2 work directory.
# Pre-stated reading ([POST]): identical layout (ndim, free parameter order) and summary names; per state
# |dV| <= 0.05 nat + 1e-5 |V|; prior differences after removing the mean offset <= 0.05 nat + 1e-6 |ln p|; summaries
# |dS| <= 1e-4 (their own units). PASS -> P2/P2b results are comparable with runs on the reworked code. FAIL -> they
# are not; the printout names the term (likelihood, prior, layout, summaries) that changed.

import os
import pickle
import numpy as np
import jax

WD = WD if "WD" in globals() else "../data/manda-agn/obj800993163492677125/pipeline_test"
FILE = os.path.join(WD, "target_fingerprint_pre.npz")
N_SNAP, SLOTS_PICK = 8, 10                  # ladder snapshots x slots (spread over the ladder) + beta = 1 samples


def load(name):
    with open(os.path.join(WD, name), "rb") as f:
        return pickle.load(f)


def fingerprint(theta_ref, states):
    """V (driver target), physical log prior and summaries at the states, with model.theta = theta_ref."""
    from spased.dev.regional.jax_pt import _scene_target
    from spased.fitting.prior_draws import _as_prior_set
    sp = _as_prior_set(spatial_priors)                 # as run_replica_exchange does before _scene_target
    model.set_parameters(np.asarray(theta_ref, float))
    pcs = load("preconditioners.pkl") if os.path.exists(os.path.join(WD, "preconditioners.pkl")) else None
    target, _ = _scene_target(obs_list, model, sm, sp, pcs, verbose=0)
    lp, _, _ = model.build_log_posterior_fn(obs_list, sm, spatial_priors=sp, u_ref="init")
    V_f = jax.jit(jax.vmap(target["V_theta"]))
    P_f = jax.jit(jax.vmap(lp.physical.log_prior))
    V, P = [], []
    for i in range(0, len(states), 16):
        b = jax.numpy.asarray(states[i:i + 16], dtype=jax.numpy.float32)
        V.append(np.asarray(V_f(b), float)); P.append(np.asarray(P_f(b), float))
    A = np.asarray(target["summary_matrix"], float)
    return {"V": np.concatenate(V), "logp": np.concatenate(P), "S": np.asarray(states, float) @ A,
            "summary_names": np.asarray(target["summary_names"]), "ndim": int(model.ndim),
            "free_names": np.asarray(list(model.layout.free_names))}


# %% [PRE] on the OLD code, before syncing (writes target_fingerprint_pre.npz)
ex = load("explore.pkl")
LS = np.asarray(ex["ladder_samples"], np.float32)                      # (snapshots, slots, ndim)
snaps = np.linspace(0, len(LS) - 1, N_SNAP).round().astype(int)
slots = np.unique(np.linspace(1, LS.shape[1] - 1, SLOTS_PICK).round().astype(int))
states = np.concatenate([LS[snaps][:, slots].reshape(-1, LS.shape[-1]),
                         np.asarray(ex["samples"], np.float32)[::max(1, len(ex["samples"]) // 16)][:16]])
theta_ref = np.asarray(load("pipeline_state.pkl")["init"]["theta_ref"], float)
fp = fingerprint(theta_ref, states)
np.savez(FILE, states=states, theta_ref=theta_ref, **fp)
print(f"[PRE] saved {FILE}: {len(states)} states (slots {slots.tolist()}), V range {fp['V'].min():.4g} .. "
      f"{fp['V'].max():.4g}, ndim {fp['ndim']}, {len(fp['summary_names'])} summaries")
model.set_parameters(theta_ref)

# %% [POST] on the reworked code, after syncing (reads target_fingerprint_pre.npz)
pre = np.load(FILE, allow_pickle=True)
fp = fingerprint(pre["theta_ref"], pre["states"])
same_layout = (fp["ndim"] == int(pre["ndim"])) and list(fp["free_names"]) == list(pre["free_names"])
same_names = list(fp["summary_names"]) == list(pre["summary_names"])
dV = fp["V"] - pre["V"]
okV = np.abs(dV) <= 0.05 + 1e-5 * np.abs(pre["V"])
dp = (fp["logp"] - pre["logp"]) - np.mean(fp["logp"] - pre["logp"])
okP = np.abs(dp) <= 0.05 + 1e-6 * np.abs(pre["logp"])
dS = np.abs(fp["S"] - pre["S"]) if fp["S"].shape == pre["S"].shape else np.array([np.inf])
okS = bool(np.all(dS <= 1e-4))
print(f"[POST] layout identical {same_layout}; summary names identical {same_names}")
print(f"   V: max |dV| {np.max(np.abs(dV)):.3g} nat ({int((~okV).sum())} of {len(dV)} states beyond tolerance)")
print(f"   prior: mean offset {np.mean(fp['logp'] - pre['logp']):+.4g} nat (a constant is allowed), max |residual| "
      f"{np.max(np.abs(dp)):.3g} ({int((~okP).sum())} beyond tolerance)")
print(f"   summaries: max |dS| {np.max(dS):.3g}")
ok = same_layout and same_names and bool(okV.all()) and bool(okP.all()) and okS
print("   -> " + ("PASS: P2 / P2b results are comparable with runs on the reworked code" if ok else
                 "FAIL: not comparable; the term(s) above changed"))
model.set_parameters(pre["theta_ref"])
