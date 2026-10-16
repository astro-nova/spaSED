# === NS1b (AGN host; GPU minutes, evaluation only): the resolved configurations in integrated light, beside NS1's modes ===
# NS1 (2026-10-15) found a bimodal integrated posterior (dust1 ~0.8 with tau ~2.2, weight 0.51, against dust1 ~3 with
# tau ~9.4, weight 0.41; tage piled at its 0.05 Gyr bound), but its pre-stated comparison was flawed: (a) the L/H
# logzsol levels (-1.71 / -0.12) are UNWEIGHTED pixel means, not comparable with a light-weighted one-zone value; (b) 8-13%
# of every band is masked while the one-zone model predicts the whole footprint; (c) Gaussian-mixture components fitted
# bound pile-ups (BIC fell to k = 4). This cell asks the question directly, with the resolved configurations:
#   1. each stored state's own predicted photometry integrated over the SAME good pixels (and footprint overlap) as the
#      data -> integrated chi2 under NS1's integrated likelihood (2% floor): do the configurations differ in integrated
#      light at all? (no mask bias: model and data are summed over the same pixels);
#   2. comparable parameters: the shared ones (identical meaning in the one-zone model) and mass-weighted logzsol and
#      dust2, total log mass and total log L_AGN, by population, beside NS1's two main modes;
#   3. the mask correction NS1's data would need: the reference model's flux under the masks per band.
# Reading (descriptive): configurations indistinguishable in integrated light (chi2 within a few units, overlapping
# shared parameters) -> integrated nested sampling cannot seed them; distinct (and matching NS1's modes) -> it can.
# Needs the notebook setup (obs_list, sm, model with its emulator, spatial_priors, grid); pt_pilot_agn.pkl,
# c2c_agn_relax.pkl, g0_agn_diag.pkl, u4_agn_plan.pkl, a3b_agn.pkl, a3b_agn_states_cold_real.npy, ns1_agn_integrated.pkl.
# Saves ns1b_agn_configs.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm
from spased.fitting.prior_draws import _as_prior_set
from spased.likelihood.image_noise import image_noise

assert TAG == "agn"
ERR_FLOOR, N_PER, BATCH16, SEED16 = 0.02, 12, 8, 53
OUT16 = "ns1b_agn_configs.pkl"
rng16 = np.random.default_rng(SEED16)
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
with open("ns1_agn_integrated.pkl", "rb") as f:
    N1 = pickle.load(f)
model.set_parameters(pt["theta_ref"])
lay, tix = model.layout, model.theta_index

# ---- stored states with population labels (as CB1) ----
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
CN = {c: "LMHPQRS"[i] for i, c in enumerate(route)}
with open("a3b_agn.pkl", "rb") as f:
    Sa = np.asarray(pickle.load(f)["out"]["cold_real"]["S"], float)
la = np.argmin((((Sa[len(Sa) // 2:] @ Wcv)[..., None, :] - cen) ** 2).sum(-1), axis=-1)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
Xa = np.load("a3b_agn_states_cold_real.npy")[:, 1:].astype(float)
Xa = Xa[len(Xa) // 2:]
X1 = np.asarray(C["state"]["theta"], float)[1:]
pops = dict(G0["pops"])
lane = np.full(len(X1), "?", dtype=object)
for p in ("L", "H", "M'"):
    if p in pops:
        lane[np.asarray(pops[p])] = p
TH = np.concatenate([Xa.transpose(1, 0, 2).reshape(-1, Xa.shape[-1]), X1])
popl = np.concatenate([np.repeat([f"A3b {CN.get(c, c)}" for c in maj], Xa.shape[0]), [f"C2c {x}" for x in lane]])
pick = np.concatenate([rng16.choice(np.flatnonzero(popl == p), min(N_PER, int(np.sum(popl == p))), replace=False)
                       for p in sorted(set(popl)) if not p.endswith("?")])

# ---- integration weights per band (as NS1: footprint overlap x good pixels) and the integrated data ----
fp_y, fp_x = grid.n_y * grid.pixel_scale, grid.n_x * grid.pixel_scale


def overlap_1d(n, s, c_obs, width):
    centres = c_obs + (np.arange(n) - (n - 1) / 2) * s
    lo_, hi_ = np.maximum(centres - s / 2, -width / 2), np.minimum(centres + s / 2, width / 2)
    return np.clip(hi_ - lo_, 0, None) / s


bands = []
for obs in obs_list:
    noise = image_noise(obs, lay)
    w = np.asarray(noise.weight_image(obs), float)
    d = np.asarray(noise.flux_image(obs), float)
    oy, ox = obs.spatial_offset
    f = overlap_1d(d.shape[0], obs.pixel_scale, oy, fp_y)[:, None] * overlap_1d(d.shape[1], obs.pixel_scale, ox, fp_x)[None, :]
    good = w > 0
    F = float(np.sum((f * d)[good]))
    sig = float(np.hypot(np.sqrt(np.sum((f ** 2 / np.where(good, w, 1.0))[good])), ERR_FLOOR * abs(F)))
    bands.append(dict(name=obs.filter_name, f=f, good=good, sw=np.sqrt(w), F=F, sig=sig))

pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
# raw predictions on EVERY pixel: weighted_predictions returns sqrt(w) * prediction (zero on masked pixels), and the
# predictions do not depend on the noise, so build from copies of the observations with all pixels unmasked, unit
# weights and finite flux (the copies serve only to read predictions; no likelihood is used)
import copy
obs_raw = []
for obs in obs_list:
    o = copy.deepcopy(obs)
    o.mask = np.ones_like(np.asarray(obs.mask, bool))                   # internal convention: True = good
    o.uncertainty = np.ones_like(np.asarray(obs.uncertainty, float))
    o.flux = np.nan_to_num(np.asarray(obs.flux, float))
    obs_raw.append(o)
lp_raw, _, uncon_raw = model.build_log_posterior_fn(
    obs_raw, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
pred_v = jax.jit(jax.vmap(lambda th: lp_raw.weighted_predictions(uncon_raw(th))))       # = raw predictions (w = 1)


def integrated_pred(THs):
    """Per state and band: the predicted flux summed with the overlap weights over the good pixels, and over masked ones."""
    out_g, out_m = [], []
    for i in range(0, len(THs), BATCH16):
        blk = THs[i:i + BATCH16]
        k = len(blk)
        if k < BATCH16:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH16 - k, axis=0)])
        pr = pred_v(jnp.asarray(blk, jnp.float32))
        g_row, m_row = [], []
        for bd, x in zip(bands, pr):
            pred = np.asarray(x, float)[:k]
            g_row.append(np.sum(pred * (bd["f"] * bd["good"])[None], axis=(1, 2)))
            m_row.append(np.sum(pred * (bd["f"] * ~bd["good"])[None], axis=(1, 2)))
        out_g.append(np.stack(g_row, 1)), out_m.append(np.stack(m_row, 1))
    return np.concatenate(out_g), np.concatenate(out_m)


# ---- 3. the mask correction NS1's integrated data would need (reference state) ----
Fg_ref, Fm_ref = integrated_pred(np.asarray(pt["theta_ref"], float)[None])
print("=== integrated data vs the reference state's prediction; flux under the masks (what NS1 missed) ===")
for j, bd in enumerate(bands):
    print(f"   {bd['name']:12s} data (good pixels) {bd['F']:.4e}, reference on good pixels {Fg_ref[0, j]:.4e} "
          f"(ratio {Fg_ref[0, j] / bd['F']:.3f}); reference flux under masks {Fm_ref[0, j] / (Fg_ref[0, j] + Fm_ref[0, j]):.1%} "
          f"of its footprint total")

# ---- 1. integrated chi2 of the stored states ----
Fg, _ = integrated_pred(TH[pick])
Fd = np.array([b["F"] for b in bands])
Sd = np.array([b["sig"] for b in bands])
chi2 = np.sum(((Fg - Fd[None]) / Sd[None]) ** 2, axis=1)
print("\n=== 1. integrated chi2 of each population's stored states (8 bands; same pixels as the data; 2% floor) ===")
res16 = {"chi2": {}, "params": {}}
for p in sorted(set(popl[pick])):
    m = popl[pick] == p
    res16["chi2"][p] = chi2[m].tolist()
    resid = np.median((Fg[m] - Fd[None]) / Sd[None], axis=0)
    print(f"   {p:8s} chi2 median {np.median(chi2[m]):7.2f} (range {chi2[m].min():.2f}-{chi2[m].max():.2f}); median residuals "
          f"(sd) " + ", ".join(f"{b['name'].split('_')[-1]} {r:+.1f}" for b, r in zip(bands, resid)))

# ---- 2. comparable parameters ----
shared_free = [n for n in lay.shared_names if n in tix]
print("\n=== 2. comparable parameters by population (median), and NS1's main modes ===")
rows = {}
for p in sorted(set(popl[pick])):
    th = TH[pick][popl[pick] == p]
    lm = th[:, tix["logmass"]]
    wm = 10 ** (lm - lm.max(1, keepdims=True))
    row = {n: float(np.median(th[:, tix[n]].mean(1) if (tix[n].stop - tix[n].start) > 1 else th[:, tix[n]][:, 0]))
           for n in shared_free}
    row["logzsol (mass-wtd)"] = float(np.median((th[:, tix["logzsol"]] * wm).sum(1) / wm.sum(1)))
    row["dust2 (mass-wtd)"] = float(np.median((th[:, tix["dust2"]] * wm).sum(1) / wm.sum(1)))
    row["log total mass"] = float(np.median(np.log10(np.sum(10 ** lm, 1))))
    row["log total L_AGN"] = float(np.median(np.log10(np.sum(10 ** th[:, tix["log_lagn_5500"]], 1))))
    rows[p] = row
keys = list(next(iter(rows.values())).keys())
for k in keys:
    print(f"   {k:22s} " + "  ".join(f"{p} {rows[p][k]:+.3f}" for p in rows))
for c in N1["comps"][:2]:
    print(f"   NS1 mode (weight {c['weight']:.2f}): " + ", ".join(f"{n} {v:+.3f}" for n, v in c["mean"].items()))
res16["params"] = rows
with open(OUT16, "wb") as f:
    pickle.dump(res16, f)
print(f"saved {OUT16}")
