# === QR1: QSOGenAGN resolution check on the fit grid (agent, 2026-11-18; first run 2026-11-18, reading revised) ===
# V1 "resolution" of todo/qsogen_integration.md. Same-grid parity is done (tests/test_qsogen_agn.py passed); this
# asks whether the chosen SPS wavelength grid samples QSOGen's spectrum finely enough for the band fluxes.
#   Grid: the scene's own trimmed fit grid (model._trimmed_spectral_model on the notebook's sm and observations), with
#         QSOGenAGN set up on the full sm grid first and copied as restrict_wave does (full-grid window anchors).
#   Reference: the same model on a fine grid = union of the template nodes, the filter nodes / (1+z) and the fit grid
#         inside the bands' rest range, each interval subdivided K times. QSOGen's own definition of the spectrum
#         between template nodes is linear interpolation, so this converges; the cell checks it by K -> 4K.
#   Photometry: the scene's convention (prepare_obs): transmission interpolated onto the grid, trapezoid
#         T dlambda / lambda in the observed frame, normalised by its sum; numpy float64 here, checked against
#         jax_scene_model._compute_filter_weights on the fit grid.
#   Draws: the AGN amplitude and the AGN channel's free screens from the notebook's priors (log_lagn_5500, dust2,
#         dust_index, dust_bump, dust4; uniform over their bounds), QSOGen shapes at the setup's (T21) values, t from
#         the M_i(z) rule at the fixed zred. AGN light alone, in maggies (the scene's distance terms).
#   Reading (user, 2026-11-18, revised after the first run): the band-flux error in units of the likelihood's
#         uncertainty, z = |dF| / sqrt(sigma_b^2 + (error_floor F)^2), sigma_b = the band's smallest good-pixel
#         uncertainty before the floor, F = the AGN flux (a lower bound on the pixel flux, so conservative). For bright
#         fluxes z = relative error / error_floor; far below the noise z = |dF| / sigma_b. Reading: max z << 1 per
#         band. The relative error is still printed (first run: up to 50% in g/r/VIS, only at extreme dust where the
#         AGN flux is e^-hundreds of its unattenuated value; at zero dust <= 0.1%, H 0.94% from [O III]/Hbeta on the
#         27 AA grid step). Convergence first: the K -> 4K change in z must be much smaller than the fit-grid z.
#   D1 note: QSOGen shape parameters are fixed here as in the setup; if D1 frees some (bbnorm, line scale, windows),
#         rerun with those added to PRIORS_EXTRA (the windows' edges move with the grid; QSOGen's index windows).
# Needs: the notebook setup with TAG == 'agn' and AGN_MODEL == 'qsogen' (sm, params, model, and an ObservationSet
# `obs` + `grid`, or an obs_list of model-grid ImageObservations). CPU, minutes.
# Output: qsogen_resolution_agn.pkl.
import copy
import pickle

import numpy as np
from tqdm.auto import tqdm

from spased.spectral import ModelComponents, QSOGenAGN
from spased.models.jax_scene_model import _compute_filter_weights, _spectral_distance_terms

assert TAG == 'agn' and AGN_MODEL == 'qsogen', "run with the AGN host and AGN_MODEL = 'qsogen'"

N_DRAWS = 512          # screen draws (cost/precision only; the reading uses the max over draws)
K_FINE = 8             # subdivisions of the reference grid; convergence checked against 4 * K_FINE
CHUNK = 16             # draws per evaluation (memory only: the 4K grid has ~1e5-1e6 points)
SEED = 20261118
PRIORS_EXTRA = {}      # D1 candidates, name -> prior with .bounds(), e.g. {"agn_bbnorm": Tophat(0, 10)}

zred = float(np.ravel(params["zred"]["init"])[0])
qso = next(c for c in sm.components if type(c).__name__ == "QSOGenAGN")
dust = next(c for c in sm.components if type(c).__name__ == "DustAttenuation")
igm = next((c for c in sm.components if type(c).__name__ == "IGMAbsorption"), None)
# model-grid observations: from the notebook's ObservationSet `obs` (pipeline set-up), else an obs_list of
# ImageObservations (older set-up)
if "obs" in globals() and hasattr(obs, "prepare"):
    qr_obs = obs.prepare(grid)
else:
    qr_obs = list(obs_list)
if not all(hasattr(o, "_filter") for o in qr_obs):
    raise TypeError("need model-grid ImageObservations: an ObservationSet `obs` (+ `grid`) or such an obs_list")
band_names = [getattr(o, "name", None) or o._filter.name for o in qr_obs]
floors = np.array([float(o.error_floor or 0.0) for o in qr_obs])
sigma_b = []                       # smallest good-pixel uncertainty before the floor [maggies]
for o in qr_obs:
    u = np.asarray(o.input_uncertainty(), dtype=float)
    good = np.asarray(o.good, dtype=bool) & np.isfinite(u) & (u > 0)
    sigma_b.append(float(u[good].min()))
sigma_b = np.array(sigma_b)
# L_nu [Lsun/Hz] -> maggies: the scene's continuum distance term (default luminosity distance from zred)
to_maggies = float(np.exp(float(_spectral_distance_terms(zred)[0])))

# --- [1] grids -----------------------------------------------------------------------------------------------
fit = model._trimmed_spectral_model(sm, qr_obs, zred, False)
fit_wave = np.asarray(sm.wave if fit is None else fit.wave, dtype=float)
print(f"fit grid: {fit_wave.size} points, {fit_wave.min():.0f}-{fit_wave.max():.0f} AA rest (z = {zred:g})")

filt = [(np.asarray(o._filter.wavelength, float), np.asarray(o._filter.transmission, float)) for o in qr_obs]
rest_lo = min(w[t > 0].min() for w, t in filt) / (1 + zred)
rest_hi = max(w[t > 0].max() for w, t in filt) / (1 + zred)


def fine_grid(k):
    nodes = np.concatenate([qso._tw, *(w / (1 + zred) for w, _ in filt), fit_wave])
    nodes = np.unique(nodes[(nodes >= rest_lo) & (nodes <= rest_hi)])
    steps = np.linspace(0.0, 1.0, k, endpoint=False)
    sub = nodes[:-1, None] + steps[None, :] * np.diff(nodes)[:, None]
    return np.unique(np.concatenate([sub.ravel(), nodes]))


def weights(wave_rest, fw, ft):
    """prepare_obs' filter weights in float64 (normalised)."""
    ow = wave_rest * (1 + zred)
    trans = np.interp(ow, fw, ft, left=0.0, right=0.0)
    dw = np.zeros_like(ow)
    dw[:-1] += np.diff(ow) / 2
    dw[1:] += np.diff(ow) / 2
    w = trans * dw / ow
    return w / w.sum()


W_fit = np.array([weights(fit_wave, fw, ft) for fw, ft in filt])            # (n_band, n_wave)
w_jax = np.array([np.asarray(_compute_filter_weights(fw, ft, fit_wave * (1 + zred)), dtype=float)
                  for fw, ft in filt])
w_jax /= w_jax.sum(axis=1, keepdims=True)
print(f"filter weights vs the scene's (float32): max |diff| / max weight = "
      f"{np.max(np.abs(W_fit - w_jax)) / np.max(W_fit):.1e}")

# --- [2] models ------------------------------------------------------------------------------------------------
comps = [qso, dust] + ([igm] if igm is not None else [])
full = ModelComponents([copy.deepcopy(c) for c in comps], wave=np.asarray(sm.wave, float))


def on_grid(wave):
    """The comparison model on ``wave`` as restrict_wave makes it (copies keep the full-grid anchors)."""
    cs = []
    for c in full.components:
        nc = copy.copy(c)
        nc._consts = {}
        if not np.all(np.isin(wave, full.wave)):
            nc._anchors = None          # a grid that is not a subset: anchors from that grid itself
        cs.append(nc)
    return ModelComponents(cs, wave=wave)


models = {"fit": on_grid(fit_wave), "fine": on_grid(fine_grid(K_FINE)), "fine4": on_grid(fine_grid(4 * K_FINE))}
W = {"fit": W_fit, **{k: np.array([weights(models[k].wave, fw, ft) for fw, ft in filt]) for k in ("fine", "fine4")}}
for k, m in models.items():
    print(f"{k:6s}: {m.wave.size} points")

# --- [3] draws and band fluxes ------------------------------------------------------------------------------------
free = {n: params[n]["prior"] for n in ("log_lagn_5500", "dust2", "dust_index", "dust_bump", "dust4")
        if n in params and params[n].get("free")}
free.update(PRIORS_EXTRA)
rng = np.random.default_rng(SEED)
draws = {n: rng.uniform(*(float(np.ravel(b)[0]) for b in pr.bounds()), N_DRAWS) for n, pr in free.items()}
fixed = {n: float(np.ravel(s["init"])[0]) for n, s in params.items()
         if n not in free and n in full.parameters and not full.parameters[n].shared and np.size(s["init"]) == 1}
print("drawn:", {n: (round(float(v.min()), 3), round(float(v.max()), 3)) for n, v in draws.items()})

flux = {k: np.zeros((N_DRAWS, len(qr_obs))) for k in models}
for i0 in tqdm(range(0, N_DRAWS, CHUNK), desc="QR1 band fluxes"):
    sl = slice(i0, min(i0 + CHUNK, N_DRAWS))
    n = sl.stop - sl.start
    p = {**{k: np.full(n, v) for k, v in fixed.items()}, **{k: v[sl] for k, v in draws.items()},
         "zred": zred, "igm_factor": float(np.ravel(params.get("igm_factor", {"init": 1.0})["init"])[0])}
    for k, m in models.items():
        lnu = m.evaluate(p, n_pix=n, xp=np).lnu                         # (n, n_wave), AGN only
        flux[k][sl] = (lnu @ W[k].T) * to_maggies                       # band fluxes [maggies]

# --- [4] reading ----------------------------------------------------------------------------------------------------
ref = flux["fine4"]
sig_tot = np.sqrt(sigma_b[None, :]**2 + (floors[None, :] * np.abs(ref))**2)   # the likelihood's uncertainty
z_fit = np.abs(flux["fit"] - ref) / sig_tot
z_conv = np.abs(flux["fine"] - ref) / sig_tot
with np.errstate(divide="ignore", invalid="ignore"):
    err_fit = (flux["fit"] - ref) / ref
    conv = (flux["fine"] - ref) / ref
rows = []
print(f"\n{'band':12s} {'max z fit':>10s} {'p99 z':>9s} {'max z conv':>11s} {'max|rel|':>9s} "
      f"{'sigma_b':>9s} {'floor':>6s}  worst draw")
for b, name in enumerate(band_names):
    i = int(np.argmax(z_fit[:, b]))
    zmax, zp99, zc = z_fit[i, b], np.percentile(z_fit[:, b], 99), np.max(z_conv[:, b])
    rows.append({"band": name, "max_z": zmax, "p99_z": zp99, "max_z_conv": zc,
                 "max_abs_rel_err": float(np.nanmax(np.abs(err_fit[:, b]))), "sigma_b": sigma_b[b],
                 "error_floor": floors[b], "worst": {k: float(v[i]) for k, v in draws.items()}})
    worst = ", ".join(f"{k} {float(v[i]):.2f}" for k, v in draws.items())
    print(f"{name:12s} {zmax:10.2e} {zp99:9.2e} {zc:11.2e} {rows[-1]['max_abs_rel_err']:9.2e} "
          f"{sigma_b[b]:9.2e} {floors[b]:6.3g}  {worst}")
unconverged = [r["band"] for r in rows if r["max_z_conv"] >= r["max_z"]]
if unconverged:
    print(f"\nreference not converged against the fit-grid error in {unconverged}: increase K_FINE and rerun")
print("\nReading (user): max z << 1 in every band (z = |dF| / sqrt(sigma_b^2 + (error_floor F)^2)).")

with open("qsogen_resolution_agn.pkl", "wb") as f:
    pickle.dump({"rows": rows, "zred": zred, "fit_wave": fit_wave, "n_fine": models["fine4"].wave.size,
                 "k_fine": K_FINE, "draws": draws, "fixed": fixed, "err_fit": err_fit, "conv": conv,
                 "z_fit": z_fit, "z_conv": z_conv, "flux": flux, "sigma_b": sigma_b, "to_maggies": to_maggies,
                 "band_names": band_names, "error_floor": floors, "seed": SEED,
                 "table_hash": qso.table_hash}, f)
print("saved qsogen_resolution_agn.pkl")
