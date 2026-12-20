# === U1 check: is the start-set gap in the Hβ line ratios a narrow/broad split? (CPU, minutes) ===
# Review3: "parameter offsets alone do not establish that mechanism" -> compare the predicted
# photometry of each emitter between U1's two start sets, in the windows with the gap (1, 2) and a
# control window without it, in an aperture around the AGN with the PSF applied, against the
# observed aperture uncertainty.
#   - narrow/broad split supported: |delta(narrow)| and |delta(broad)| are many sigma, but
#     delta(narrow + broad) and delta(total) stay within ~1 sigma in every band;
#   - otherwise other emitters compensate (listed), or the start sets differ in the fit itself
#     (delta(total) beyond sigma: compare with the observed aperture photometry).
# Run in a kernel with JAX_PLATFORMS=cpu set before importing jax (the GPU runs U2 / A3b), with the
# AGN notebook's setup cells (model with emulator, obs_list, sm). Uncertainties assume independent
# pixels (M2/M3: the resampled AGN bands carry correlated noise, f ~ 0.6-1.5 per band).
import pickle, numpy as np
from photutils.aperture import CircularAperture

assert TAG == "agn"
WINDOWS, N_STATES, SETTLE, RADIUS = (1, 2, 8), 8, 200, 1.0      # RADIUS in arcsec
NARROW, BROAD = "agn_lines", "agn_broad"
with open("pt_pilot_agn.pkl", "rb") as f:
    pt = pickle.load(f)
with open("u_agn_scan.pkl", "rb") as f:
    res = pickle.load(f)
model.set_parameters(pt["theta_ref"])
names = list(res["summary_names"])
b = res["bias"]
win, grp = np.asarray(b["window"])[1:], np.asarray(b["group"])[1:]
LS = np.asarray(res["ladder_samples"])                          # (n_snap, 1 + n_chains, ndim)
lsw = np.asarray(res["ladder_sweeps"], int)
keep = np.flatnonzero(lsw >= SETTLE)
print(f"{len(keep)} kept state snapshots per chain after {SETTLE} sweeps")

# aperture centre: the brightest pixel of the AGN amplitude field in the mean kept state
mean_th = LS[keep, 1:].reshape(-1, LS.shape[-1]).mean(0)
amp = [n for n in model.layout.spatial_names if n in model.theta_index and "agn" in n and "log_l" in n]
if amp:
    fld = np.asarray(mean_th[model.theta_index[amp[0]]]).reshape(model.layout.grid_shape)
    pixel = tuple(int(i) for i in np.unravel_index(np.argmax(fld), fld.shape))
else:
    pixel = tuple(s // 2 for s in model.layout.grid_shape)
print(f"aperture: radius {RADIUS}\" at model pixel {pixel} (max of {amp[0] if amp else 'grid centre'})")

par = [j for j, n in enumerate(names) if n in ("log_hbeta_to_l5500", "log_lhbeta_broad_to_l5500")]
rows = {}
for w in WINDOWS:
    for g in (0, 1):
        c = int(np.flatnonzero((win == w) & (grp == g))[0])
        idx = keep[np.linspace(0, len(keep) - 1, N_STATES).astype(int)]
        comps, tot = [], []
        for i in idx:
            sed = model.predict_scene(np.asarray(LS[i, 1 + c], float), obs_list, sm).aperture_sed(
                CircularAperture((pixel[1], pixel[0]), r=RADIUS / model.pixel_grid.pixel_scale))
            cp = sed["component_phot"]
            comps.append({k: np.asarray(v, float) for k, v in cp.items() if np.ndim(v) == 1})
            tot.append(np.asarray(sed["phot"], float))
        rows[(w, g)] = {"comps": comps, "tot": np.asarray(tot), "obs": np.asarray(sed["phot_obs"], float),
                        "unc": np.asarray(sed["phot_unc"], float), "filters": list(sed["filter_names"])}
        print(f"window {w}, start set {g}: chain {c}, {len(idx)} states done", flush=True)
model.set_parameters(pt["theta_ref"])

from spased.fitting.diagnostics import summary_matrix
A, _ = summary_matrix(model)
for w in WINDOWS:
    r0, r1 = rows[(w, 0)], rows[(w, 1)]
    unc, filt = r0["unc"], r0["filters"]
    keys = [k for k in r0["comps"][0] if k not in ("total",)]
    m = {g: {k: np.mean([cc[k] for cc in rows[(w, g)]["comps"]], 0) for k in keys} for g in (0, 1)}
    s = {g: {k: np.std([cc[k] for cc in rows[(w, g)]["comps"]], 0) for k in keys} for g in (0, 1)}
    d = {k: (m[0][k] - m[1][k]) / unc for k in keys}
    lines = (m[0].get(NARROW, 0) + m[0].get(BROAD, 0)) - (m[1].get(NARROW, 0) + m[1].get(BROAD, 0))
    dtot = (r0["tot"].mean(0) - r1["tot"].mean(0)) / unc
    print(f"\n=== window {w} (centre {res['bias']['center'][1 + int(np.flatnonzero(win == w)[0]), 0]:.3f}) ===")
    th0 = LS[keep][:, 1 + np.flatnonzero((win == w) & (grp == 0))[0]]
    th1 = LS[keep][:, 1 + np.flatnonzero((win == w) & (grp == 1))[0]]
    for j in par:
        print(f"   {names[j]}: set 0 {np.mean(th0 @ A[:, j]):+.3f}, set 1 {np.mean(th1 @ A[:, j]):+.3f}")
    other = [k for k in keys if k not in (NARROW, BROAD)]
    print("   band        d(narrow)  d(broad)  d(n+b)  d(total)  largest other d (emitter)   "
          "(set 0 - set 1, in aperture sigma; residual (model-obs)/sigma set0 / set1)")
    for bnd in range(len(filt)):
        lo = max(other, key=lambda k: abs(d[k][bnd])) if other else "-"
        print(f"   {filt[bnd]:>10s} {d.get(NARROW, np.zeros(len(filt)))[bnd]:+9.2f} "
              f"{d.get(BROAD, np.zeros(len(filt)))[bnd]:+9.2f} {lines[bnd] / unc[bnd]:+7.2f} "
              f"{dtot[bnd]:+8.2f}  {d[lo][bnd] if other else 0:+7.2f} ({lo})   "
              f"{(r0['tot'].mean(0)[bnd] - r0['obs'][bnd]) / unc[bnd]:+6.2f} / "
              f"{(r1['tot'].mean(0)[bnd] - r1['obs'][bnd]) / unc[bnd]:+6.2f}")
    sd_lines = np.sqrt(np.mean([(s[g].get(NARROW, 0) ** 2 + s[g].get(BROAD, 0) ** 2) for g in (0, 1)], 0))
    print(f"   within-set spread of the line sum over states (median over bands): "
          f"{np.median(sd_lines / unc):.2f} sigma")
print("\nreading: a narrow/broad split shows as large opposite d(narrow), d(broad) with d(n+b) and "
      "d(total) within ~1 sigma in every band; a d(total) beyond sigma means the two start sets fit "
      "the aperture differently (see the residual columns)")
