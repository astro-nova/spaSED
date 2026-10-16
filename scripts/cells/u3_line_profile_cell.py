# === U3 follow-up (GPU, ~5 min incl. compilation): does a straight line connect the two configurations? ===
# U3 + the second-direction check: the beta = 1 configurations differ along at least two collective
# directions (the quench CV, and the logmass level with dust1), and moving along one does not bring the
# other. Candidate generic move: a slice move along the full difference vector between the two clusters
# of quench states, dtheta = mean(theta | high) - mean(theta | low) (clusters by 1-D 2-means of the states'
# quench-CV projections; per pixel, not uniform; learned in warmup and frozen in production). Such a line
# move crosses only if x + t dtheta, from a typical state of one configuration, reaches states of the
# other that are about as probable (a fixed-width interval with shrinkage can jump the barrier between).
# Here: ln pi(x + t dtheta) at beta = 1 (prior + V, physical theta, the prior box) for N_LINE states of
# each cluster, coarse over t in [-1.5, 1.5], then fine around t = 0 and around the far maximum.
# Printed per state: the far maximum relative to the start (gain), where it is (t*), the widths along the
# line within 1 nat of each maximum, the lowest point in between (barrier), the share of the line outside
# the prior box, and the crossing probability per attempt for an interval of width 3 placed at random.
# Reading (pre-registered): gain >= -3 nats with a far width >= 0.002 in both directions -> a frozen
# difference-line move is feasible (~1e-3 or more per attempt); far maxima tens of nats below the start
# -> the configurations are not translates along a line (pixel-level structure differs): straight moves
# fail, and driven moves with relaxation (NCMC) or curved paths remain. Diagnostics only.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; a3b_agn.pkl and
# a3b_agn_states_cold_real.npy.
import pickle, numpy as np, jax, jax.numpy as jnp
import spased.fitting.jax_pt as jpt
import spased.dev.jax_umbrella as ju
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.diagnostics import summary_matrix

assert TAG == "agn"
N_LINE, T_LO, T_HI, N_T, N_FINE, FINE, BATCH = 6, -1.5, 1.5, 241, 81, 0.03, 32
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pil = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator)"
model.set_parameters(pil["theta_ref"])
target, _ = jpt._cached_scene_target(
    obs_list, model, sm, spatial_priors, _as_prior_set(spatial_priors), pil["preconditioners"],
    tuple(float(b) for b in pil["band_betas"]), "auto", "auto", 5, 0.1, 8, None, None, True, 1)
sl = target["slice"]
f_lp = jax.jit(jax.vmap(lambda th: sl["phys_log_ref"](th) + target["V_theta"](th)))
f_V = jax.jit(jax.vmap(target["V_theta"]))
box_lo, box_hi = np.asarray(sl["lo"], float), np.asarray(sl["hi"], float)


def batched(f, TH):
    out = []
    for i in range(0, len(TH), BATCH):
        blk = TH[i:i + BATCH]
        n = len(blk)
        if n < BATCH:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH - n, axis=0)])
        out.append(np.asarray(f(jnp.asarray(blk, jnp.float32)), float)[:n])
    return np.concatenate(out)


def lp(TH):
    v = batched(f_lp, TH)
    inside = np.all((TH > box_lo) & (TH < box_hi), axis=1)
    return np.where(np.isfinite(v) & inside, v, -np.inf)


# ---- the two clusters of quench states and their difference vector ----
with open("a3b_agn.pkl", "rb") as f:
    d = pickle.load(f)
A, names = summary_matrix(model)
toward = np.r_[np.zeros(12, bool), np.ones(12, bool)]
q = ju.quench_direction(d["out"]["cold_real"]["S"], toward=toward)
X = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)     # (kept, 24, ndim)
X = X[len(X) // 2:].reshape(-1, X.shape[-1])                          # late half, pooled
s = X @ (A @ q["weights"])
c_lo, c_hi = s.min(), s.max()
for _ in range(100):
    thr = 0.5 * (c_lo + c_hi)
    c_lo, c_hi = s[s < thr].mean(), s[s >= thr].mean()
thr = 0.5 * (c_lo + c_hi)
L, H = X[s < thr], X[s >= thr]
dth = H.mean(0) - L.mean(0)
dS = dth @ A
top = np.argsort(-np.abs(dS))[:8]
print(f"clusters of {len(X)} late quench states along the CV: low {c_lo:.1f} ({len(L)} states), high "
      f"{c_hi:.1f} ({len(H)}), threshold {thr:.1f}")
print("   difference high - low, largest summary changes: "
      + ", ".join(f"{names[j]} {dS[j]:+.3f}" for j in top))
rng = np.random.default_rng(0)
for lab, P_ in (("low", L), ("high", H)):
    pick = P_[rng.choice(len(P_), min(24, len(P_)), replace=False)]
    print(f"   {lab}: ln pi median {np.median(lp(pick)):.1f}, V median {np.median(batched(f_V, pick)):.1f}")

# ---- density along the line ----
t = np.linspace(T_LO, T_HI, N_T)
step = t[1] - t[0]
print(f"\nln pi(x + t dtheta) - ln pi(x); coarse step {step:.4f}, fine step {2 * FINE / (N_FINE - 1):.5f}")
print("   direction  gain     t*    width0   width*   barrier  outside  p_cross/attempt")
summary = {}
for lab, P_, tgt in (("low -> high", L, 1.0), ("high -> low", H, -1.0)):
    rows = []
    for j in rng.choice(len(P_), N_LINE, replace=False):
        x0 = P_[j]
        h = lp(x0[None] + t[:, None] * dth[None])
        h0 = float(lp(x0[None])[0])
        far = np.abs(t - tgt) <= 0.5
        if not np.isfinite(h[far]).any():
            print(f"   {lab:11s}  far side entirely outside the prior box")
            rows.append((-np.inf, np.nan, 0.0, 0.0, np.nan, 1.0, 0.0))
            continue
        t_star = t[far][np.nanargmax(np.where(np.isfinite(h[far]), h[far], -np.inf))]
        tf0 = np.linspace(-FINE, FINE, N_FINE)
        tfs = t_star + np.linspace(-FINE, FINE, N_FINE)
        h_f0 = lp(x0[None] + tf0[:, None] * dth[None])
        h_fs = lp(x0[None] + tfs[:, None] * dth[None])
        fs = tfs[1] - tfs[0]
        gain = np.nanmax(h_fs) - h0
        w0 = fs * np.sum(h_f0 >= np.nanmax(h_f0) - 1.0)
        ws = fs * np.sum(h_fs >= np.nanmax(h_fs) - 1.0)
        between = (t >= min(0.0, t_star)) & (t <= max(0.0, t_star))
        barrier = np.min(h[between]) - h0
        outside = float(np.mean(~np.isfinite(h)))
        p_cross = fs * np.sum(h_fs >= h0 - 1.0) / (T_HI - T_LO)
        rows.append((gain, t_star, w0, ws, barrier, outside, p_cross))
        print(f"   {lab:11s} {gain:+7.1f} {t_star:+6.2f}  {w0:7.4f}  {ws:7.4f}  {barrier:+8.1f}  {outside:6.2f}  "
              f"{p_cross:.2e}")
    summary[lab] = np.array(rows)
with open("u3_line_profile.pkl", "wb") as f:
    pickle.dump({"dtheta": dth, "threshold": thr, "summary": summary, "t": t}, f)
print("saved u3_line_profile.pkl")
