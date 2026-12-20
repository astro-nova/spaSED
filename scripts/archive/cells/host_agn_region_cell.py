# Host vs AGN by region at beta = 1 (AGN host, Calzetti run; user 2026-11-26). Evaluation only (benchmark rule:
# nothing here feeds a method).
# Questions:
#  [H2] Does the young cold state's likelihood advantage over the old states come from the core (AGN-dominated, where
#       PSF / AGN-shape systematics could pull the shared SFH) or from the extended host (ring / outskirts)?
#  [H3] Is there point-like light at or near the AGN that the model leaves to the host instead of scattered AGN light
#       (e.g. a residual DECam registration offset in the UV bands)?
# Run inside nbs/"11 New pipeline - AGN results" (2026-11-27), after its setup cells: uses its `model`,
# `obs_list`, `lay`, `N_PATH` and the loaded checkpoint `st_n`. No scene target is built: tage etc. are read from
# theta, the AGN-off value is the prior's lower bound, and [H1] checks the images' chi2 against the V the run
# recorded for the same states. Leaves the notebook's `model` state unchanged ([H6] restores it). A few forward
# passes (GPU or CPU).
import numpy as np
from scipy import ndimage
from spased.fitting.results import _predictor

# %% [H0] states: the coldest young state and the coldest distinct old states of one snapshot
SOURCE = "round 8 end"      # a snapshot label in st_n["snaps"] (taken before respacing), or "current" (checkpoint states)
YOUNG_MAX, OLD_MIN = 0.5, 1.0     # tage [Gyr] separating the two kinds of state seen in warmup
N_OLD = 3                         # old states compared (the coldest distinct ones)
R_CORE, R_RING = 0.3, 1.2         # region radii ["] around the AGN centre (as the 2026-11-25 decomposition)
SHOW = ("tage", "tau", "logzsol", "log_agn_f_scat", "dust2", "dust4")   # printed per state (pixel mean for maps)

obs_ = obs_list
if SOURCE == "current":
    th_all, b_all, V_rec = (np.asarray(st_n["theta"], np.float64), np.asarray(st_n["betas"]),
                            np.asarray(st_n["V"], np.float64))
else:
    sp_ = [q for q in st_n.get("snaps", []) if q["label"] == SOURCE]
    assert sp_, f"no snapshot {SOURCE!r}; available: {[q['label'] for q in st_n.get('snaps', [])]}"
    th_all, b_all, V_rec = (np.asarray(sp_[-1]["theta"], np.float64), np.asarray(sp_[-1]["betas"]),
                            np.asarray(sp_[-1]["V"], np.float64))
assert th_all.shape[1] == model.ndim, "the snapshot's states do not match this model"
S_all = {n: th_all[:, model.theta_index[n]].reshape(len(th_all), -1).mean(axis=1) for n in SHOW if n in model.theta_index}
tage_ = S_all["tage"]
young_k = next((k for k in range(len(b_all) - 1, 0, -1) if tage_[k] < YOUNG_MAX), None)
seen_, old_k = set(), []
for k in range(len(b_all) - 1, 0, -1):            # coldest first; respacing copies states, so skip duplicates
    h_ = th_all[k].tobytes()
    if tage_[k] > OLD_MIN and h_ not in seen_:
        seen_.add(h_)
        old_k.append(k)
    if len(old_k) == N_OLD:
        break
assert young_k is not None and old_k, f"need one young and one old state; tage per rung {np.round(tage_, 3)}"
states_ = {"young": young_k, **{f"old{i + 1}": k for i, k in enumerate(old_k)}}
V_ = {lab: float(V_rec[k]) for lab, k in states_.items()}          # the run's own V (ln L up to a constant)


def _idx(name):
    return int(np.arange(model.ndim)[model.theta_index[name]][0])


i_L, i_yc, i_xc = _idx(src.luminosity), _idx(src.center[0]), _idx(src.center[1])
lo_ = np.asarray(lay.bounds()[0], float)
print(f"[H0] {N_PATH.rsplit('/', 1)[-1]}, {SOURCE}; AGN switched off at {src.luminosity} = {lo_[i_L]:.2f} "
      "(its lower bound)")
for lab, k in states_.items():
    th = th_all[k]
    print(f"  {lab:>6s}: rung {k:2d} beta {b_all[k]:.3g}; " + ", ".join(f"{n} {v[k]:.3g}" for n, v in S_all.items())
          + f"; log L {th[i_L]:.2f}, centre (y, x) ({th[i_yc]:.2f}, {th[i_xc]:.2f}) model px")

# %% [H1] images: full model, host only (AGN at its lower bound), AGN part = full - host
pred_ = _predictor(model, obs_, model.components)
img_ = {}
for lab, k in states_.items():
    th = th_all[k].copy()
    full = pred_(th)
    th_h = th.copy()
    th_h[i_L] = lo_[i_L]
    host = pred_(th_h)
    img_[lab] = {"full": full, "host": host, "agn": [f - h for f, h in zip(full, host)]}
grid_ = model.pixel_grid
yc0, xc0 = th_all[young_k][i_yc], th_all[young_k][i_xc]       # one region definition for every state


def radius_map(o, yc, xc):
    """Distance ["] of each observed pixel centre from the model-grid position (yc, xc), as the forward model aligns
    the grids (image_geometry.observation_to_model_pixel)."""
    ny, nx = np.shape(o.flux)
    off = getattr(o, "spatial_offset", (0.0, 0.0))
    y = off[0] + (np.arange(ny) - 0.5 * (ny - 1)) * o.pixel_scale
    x = off[1] + (np.arange(nx) - 0.5 * (nx - 1)) * o.pixel_scale
    cy = (yc - 0.5 * (grid_.shape[0] - 1)) * grid_.pixel_scale
    cx = (xc - 0.5 * (grid_.shape[1] - 1)) * grid_.pixel_scale
    return np.hypot(y[:, None] - cy, x[None, :] - cx)


regions_ = ("core", "ring", "outer")
reg_ = []
for o in obs_:
    r = radius_map(o, yc0, xc0)
    good = np.asarray(o.good, bool)
    reg_.append({"core": good & (r <= R_CORE), "ring": good & (r > R_CORE) & (r <= R_RING), "outer": good & (r > R_RING)})
# sanity: the images' chi2 difference against the run's recorded V (V = ln L up to a constant: dV = -dchi2 / 2)
chi_tot = {lab: sum(float(np.sum(((np.asarray(o.flux) - m) / np.asarray(o.uncertainty))[np.asarray(o.good, bool)] ** 2))
                    for o, m in zip(obs_, img_[lab]["full"])) for lab in states_}
for lab in states_:                                        # V_: recorded by the run ([H0])
    if lab != "young":
        print(f"[H1] check {lab}: -dchi2/2 (young - {lab}) {-(chi_tot['young'] - chi_tot[lab]) / 2:.1f}, "
              f"recorded dV {V_['young'] - V_[lab]:.1f} (should agree up to float32; if not, these images are not "
              "the run's likelihood)")

# %% [H2] chi2 by band and region; where the young state gains or loses against each old state
print(f"[H2] chi2 / N per region (core r <= {R_CORE}\", ring <= {R_RING}\", outer); d = chi2(young) - chi2(old): "
      "negative = young fits better")
D_ = {lab: {g: 0.0 for g in regions_} for lab in states_ if lab != "young"}
for b, o in enumerate(obs_):
    data, sig = np.asarray(o.flux), np.asarray(o.uncertainty)
    print(f"  {o.filter_name} (pixel {o.pixel_scale:.3g}\"; core pixels {int(reg_[b]['core'].sum())}):")
    for g in regions_:
        m_ = reg_[b][g]
        if not m_.any():
            continue
        c_ = {lab: float(np.sum(((data - img_[lab]["full"][b]) / sig)[m_] ** 2)) for lab in states_}
        sh_ = {lab: float(np.sum(img_[lab]["agn"][b][m_]) / max(np.sum(img_[lab]["full"][b][m_]), 1e-300))
               for lab in states_}
        rf_ = {lab: float(np.sum((data - img_[lab]["full"][b])[m_]) / max(np.sum(data[m_]), 1e-300)) for lab in states_}
        for lab in D_:
            D_[lab][g] += c_["young"] - c_[lab]
        n_ = int(m_.sum())
        print(f"    {g:5s} N {n_:5d}: " + ", ".join(f"{lab} {c_[lab] / n_:6.2f} (AGN {sh_[lab]:.2f}, resid {rf_[lab]:+.2f})"
                                               for lab in states_)
              + "; d " + ", ".join(f"{c_['young'] - c_[lab]:+.1f}" for lab in D_))
print("[H2] summed over bands, d = chi2(young) - chi2(old) per region (negative = young better):")
for lab, d in D_.items():
    print(f"  vs {lab}: " + ", ".join(f"{g} {d[g]:+.1f}" for g in regions_) + f"; total {sum(d.values()):+.1f}")

# %% [H3] point-like excess at / near the AGN: per band, the best positive amplitude of the state's own AGN image
# (PSF-shaped) on the residual within R_RING, scanned over sub-pixel shifts. A large gain at shift 0 = unexplained
# point-like light at the AGN (what scattered light could take); a clearly better gain at a shift = compact light off
# the quasar: an offset host component OR a registration offset of that band ([H4] separates the two). Spline
# shifts of pixel-integrated images: approximate.
SHIFT_MAX, SHIFT_STEP = 0.15, 0.025        # ["]
sh_grid = np.arange(-SHIFT_MAX, SHIFT_MAX + 1e-9, SHIFT_STEP)
for lab in states_:
    print(f"[H3] {lab}: band, gain chi2 at shift 0 / best (dy, dx)\" / gain there; added flux A / the state's AGN flux")
    for b, o in enumerate(obs_):
        agn = img_[lab]["agn"][b]
        if not np.sum(agn) > 0:
            print(f"    {o.filter_name}: no AGN light in this band")
            continue
        unit = agn / np.sum(agn)
        m_ = reg_[b]["core"] | reg_[b]["ring"]
        w = np.where(m_, 1.0 / np.asarray(o.uncertainty) ** 2, 0.0)
        res = np.where(m_, np.asarray(o.flux) - img_[lab]["full"][b], 0.0)
        best = (-np.inf, 0.0, 0.0, 0.0)
        g0 = a0 = None
        for dy in sh_grid:
            for dx in sh_grid:
                s = ndimage.shift(unit, (dy / o.pixel_scale, dx / o.pixel_scale), order=3, mode="constant")
                num, den = float(np.sum(w * res * s)), float(np.sum(w * s * s))
                A = max(num / den, 0.0) if den > 0 else 0.0           # scattered light only adds flux
                gain = A * num                                        # chi2 decrease at the best A >= 0
                if abs(dy) < 1e-9 and abs(dx) < 1e-9:
                    g0, a0 = gain, A
                if gain > best[0]:
                    best = (gain, dy, dx, A)
        print(f"    {o.filter_name:>20s}: {g0:8.1f} / ({best[1]:+.3f}, {best[2]:+.3f}) / {best[0]:8.1f}; "
              f"A {a0:.3g} at 0, {best[3]:.3g} at best ({best[3] / np.sum(agn):.2f} of the AGN's {np.sum(agn):.3g})")

# %% [H4] light centroids within R_AP of the quasar: data vs each state's model, per band (user 2026-11-26). If the UV
# (DECam g / r) light comes from an offset young host, its centroid sits off the quasar even under a ~1" PSF, which
# scattered light (at the quasar) cannot reproduce. A DECam registration error looks the same in g / r, but it shifts
# all four DECam bands alike (one shared phase since the remake): in i / z the quasar dominates, so their data centroid
# must match the models' there. Reading (pre-stated):
#   i / z data = models within ~2 sigma, g / r data off the quasar and matched by the young state, not the old ones
#     -> the UV offset is physical: a real spatial constraint behind the young host;
#   i / z data off the models by about the same vector as g / r -> DECam registration (fix the data, not the model);
#   VIS / NISP give each band's own check against the same quasar position.
R_AP = 1.5      # ["]: a few DECam PSF FWHM; the same aperture for data and models, so host light in it cancels


def offset_maps(o, yc, xc):
    """(dy, dx) ["] of each observed pixel centre from the model-grid position (yc, xc) (as radius_map)."""
    ny, nx = np.shape(o.flux)
    off = getattr(o, "spatial_offset", (0.0, 0.0))
    y = off[0] + (np.arange(ny) - 0.5 * (ny - 1)) * o.pixel_scale
    x = off[1] + (np.arange(nx) - 0.5 * (nx - 1)) * o.pixel_scale
    cy = (yc - 0.5 * (grid_.shape[0] - 1)) * grid_.pixel_scale
    cx = (xc - 0.5 * (grid_.shape[1] - 1)) * grid_.pixel_scale
    return np.broadcast_to(y[:, None] - cy, (ny, nx)), np.broadcast_to(x[None, :] - cx, (ny, nx))


def centroid(img, Y, X, m, sig=None):
    f = np.where(m, img, 0.0)
    F = float(np.sum(f))
    cy, cx = float(np.sum(f * Y)) / F, float(np.sum(f * X)) / F
    if sig is None:
        return cy, cx, np.nan, np.nan
    s2 = np.where(m, np.asarray(sig) ** 2, 0.0)
    return cy, cx, float(np.sqrt(np.sum(s2 * (Y - cy) ** 2))) / abs(F), float(np.sqrt(np.sum(s2 * (X - cx) ** 2))) / abs(F)


print(f"[H4] centroid (dy, dx) [\"] within {R_AP}\" of the quasar (the young state's centre); data +- noise sd; "
      "then data - model per state (in data sigma)")
for b, o in enumerate(obs_):
    Y, X = offset_maps(o, yc0, xc0)
    m_ = np.asarray(o.good, bool) & (np.hypot(Y, X) <= R_AP)
    dy, dx, sy, sx = centroid(np.asarray(o.flux), Y, X, m_, o.uncertainty)
    parts = []
    for lab in states_:
        my, mx, _, _ = centroid(img_[lab]["full"][b], Y, X, m_)
        parts.append(f"{lab} ({(dy - my) / sy:+5.1f}, {(dx - mx) / sx:+5.1f})")
    hy, hx, _, _ = centroid(img_["young"]["host"][b], Y, X, m_)
    print(f"  {o.filter_name:>20s}: data ({dy:+.3f} +- {sy:.3f}, {dx:+.3f} +- {sx:.3f}); young host only "
          f"({hy:+.3f}, {hx:+.3f}); data - model: " + ", ".join(parts))

# %% [H5] does the young advantage survive a free AGN spectrum shape? (user 2026-11-26: z = 2.22; i / z / Y = rest
# ~2200-3750 A, the quasar's small blue bump (UV Fe II, Mg II, Balmer continuum) inside QSOGen's fixed T21 line
# template; [H3] found 19-40% of the AGN flux missing there.) Per band, each state's AGN image is rescaled by the
# least-squares factor A_b >= 0 over all good pixels (host fixed), then [H2]'s region differences are recomputed.
# Pre-stated reading: the young advantage in the Y / z ring (and in total) largely gone -> the host age was absorbing
# the AGN template's shape error (the host's Balmer / 4000 A break sits at the Y / J boundary at this redshift);
# little change -> the age preference comes from the host itself. Caveat: the old states are from hotter rungs
# ([H2]'s temperature bias is unchanged); read the change in d, not its absolute value.
print("[H5] per-band AGN factors A_b (least squares, host fixed) per state:")
img5_, A5_ = {}, {}
for lab in states_:
    full5, A5 = [], []
    for b, o in enumerate(obs_):
        good = np.asarray(o.good, bool)
        w = np.where(good, 1.0 / np.asarray(o.uncertainty) ** 2, 0.0)
        agn, host = img_[lab]["agn"][b], img_[lab]["host"][b]
        res_h = np.where(good, np.asarray(o.flux) - host, 0.0)
        den = float(np.sum(w * agn * agn))
        A = max(float(np.sum(w * res_h * agn)) / den, 0.0) if den > 0 else 1.0
        A5.append(A)
        full5.append(host + A * agn)
    img5_[lab], A5_[lab] = full5, np.asarray(A5)
    print(f"  {lab:>6s}: " + ", ".join(f"{o.filter_name} {a:.2f}" for o, a in zip(obs_, A5)))
D5_ = {lab: {g: 0.0 for g in regions_} for lab in states_ if lab != "young"}
print("[H5] d = chi2(young) - chi2(old) per band and region with free A_b (before -> after):")
for b, o in enumerate(obs_):
    data, sig = np.asarray(o.flux), np.asarray(o.uncertainty)
    row = []
    for g in regions_:
        m_ = reg_[b][g]
        if not m_.any():
            continue
        c0 = {lab: float(np.sum(((data - img_[lab]["full"][b]) / sig)[m_] ** 2)) for lab in states_}
        c1 = {lab: float(np.sum(((data - img5_[lab][b]) / sig)[m_] ** 2)) for lab in states_}
        for lab in D5_:
            D5_[lab][g] += c1["young"] - c1[lab]
        row.append(f"{g} " + "/".join(f"{c0['young'] - c0[lab]:+.0f}->{c1['young'] - c1[lab]:+.0f}" for lab in D5_))
    print(f"  {o.filter_name:>20s}: " + "; ".join(row))
print("[H5] summed over bands (before -> after):")
for lab in D5_:
    print(f"  vs {lab}: " + ", ".join(f"{g} {D_[lab][g]:+.1f} -> {D5_[lab][g]:+.1f}" for g in regions_)
          + f"; total {sum(D_[lab].values()):+.1f} -> {sum(D5_[lab].values()):+.1f}")

# %% [H6] the fair comparison at beta = 1 (GPU; not during an [N1] call): the old states come from hotter rungs, so
# [H2] / [H5] mix the history preference with temperature (a state sampled at beta fits worse by ~k (1/beta - 1)
# chi2, k the data-constrained directions). Here each state's star-formation history is held fixed (FREEZE) and
# everything else (maps, dust, AGN amplitude / centre / screen, f_scat) is optimized at beta = 1 (L-BFGS-B, physical
# posterior). The difference of the optimized log posteriors / chi2 is a profile comparison of the two histories at
# their best: not a weight (no volume), but free of the temperature bias. Pre-stated reading: young better by >> the
# gains the optimizer found -> the data prefer the young history; within a few tens -> [H2]'s gap was mostly
# temperature. Region split as [H2]. model.theta is restored afterwards.
FREEZE = ["tage", "tau", "logzsol"]
H6_STATES = ["young", "old1"]             # add "old2" / "old3" for more old histories (minutes each)
H6_OPT = dict(maxiter=3000, n_recenter=5, verbose=False)
from spased.fitting.jax_sampling import run_jax_optimize

theta_keep_ = np.asarray(model.theta, np.float64).copy()
opt_ = {}
try:
    for lab in H6_STATES:
        model.set_parameters(th_all[states_[lab]])
        res, _ = run_jax_optimize(obs_, model, model.components, spatial_priors=model.spatial_priors,
                                  freeze=FREEZE, **H6_OPT)          # returns (result, duration)
        th_o = np.asarray(res["theta_map"], np.float64)
        ims = pred_(th_o)
        opt_[lab] = {"theta": th_o, "lnp": float(res["physical_log_posterior"]), "images": ims,
                     "chi2_start": chi_tot[lab],
                     "chi2": sum(float(np.sum(((np.asarray(o.flux) - m) / np.asarray(o.uncertainty))[np.asarray(o.good, bool)] ** 2))
                                 for o, m in zip(obs_, ims)),
                     "success": res.get("success"), "n_iter": res.get("n_iter")}
        print(f"[H6] {lab}: chi2 {opt_[lab]['chi2_start']:.1f} -> {opt_[lab]['chi2']:.1f} "
              f"(optimizer gain {(opt_[lab]['chi2_start'] - opt_[lab]['chi2']) / 2:.1f} in ln L); log posterior "
              f"{opt_[lab]['lnp']:.1f}; success {opt_[lab]['success']}, iterations {opt_[lab]['n_iter']}")
finally:
    model.set_parameters(theta_keep_)
for lab in opt_:
    if lab == "young":
        continue
    print(f"[H6] young - {lab} at beta = 1, histories fixed: d log posterior {opt_['young']['lnp'] - opt_[lab]['lnp']:+.1f}, "
          f"d ln L {-(opt_['young']['chi2'] - opt_[lab]['chi2']) / 2:+.1f}")
    d6 = {g: 0.0 for g in regions_}
    for b, o in enumerate(obs_):
        data, sig = np.asarray(o.flux), np.asarray(o.uncertainty)
        for g in regions_:
            m_ = reg_[b][g]
            d6[g] += float(np.sum(((data - opt_["young"]["images"][b]) / sig)[m_] ** 2)
                           - np.sum(((data - opt_[lab]["images"][b]) / sig)[m_] ** 2))
    print("      chi2(young) - chi2(" + lab + ") by region: " + ", ".join(f"{g} {d6[g]:+.1f}" for g in regions_))

# %% [H7] compact stellar light at the quasar (user 2026-11-27: is the young population the point source's misfit,
# its poorly resolved light in DECam / NISP given to stars?). On the model grid BEFORE the PSF, per band: the host's
# flux within R_CORE of the quasar centre (the young state's, as [H1]'s regions), as a fraction of that state's AGN
# flux in the band, next to [H5]'s missing-AGN factor A_b - 1 of the same state. Under a ~1" DECam / ~0.5" NISP PSF a
# compact host and the point source give the same image; VIS (rest 1700-2800 A, PSF ~0.2") is the band that can tell
# them apart. Pre-stated reading:
#   young: compact host / AGN high in DECam / NISP (where the old states need A_b > 1, i.e. quasar flux missing),
#   and its core chi2 in VIS no better than the old states' ([H2]) -> the young stars stand in for quasar flux;
#   young's compact host also wins the VIS core -> a compact young component the VIS morphology supports;
#   compact host / AGN similar for young and old -> the young preference is not about the point source ([H2]
#   ring / outer then holds it).
import jax
import jax.numpy as jnp
from spased.models.jax_scene_model import _compute_filter_fluxes, _float_dtype

model.prepare_obs(obs_, model.components)
_cfm7 = model._combined_filter_matrix
_phot7 = jax.jit(lambda th: _compute_filter_fluxes(th, model.components, lay, _cfm7))   # (n_pix, n_bands), pre-PSF
ny7, nx7 = lay.grid_shape
yy7, xx7 = np.indices((ny7, nx7))
r7 = np.hypot(yy7 - yc0, xx7 - xc0) * grid_.pixel_scale
core7 = (r7 <= R_CORE).ravel()
fr7 = {}
for lab, k in states_.items():
    th = th_all[k].copy()
    full = np.asarray(_phot7(jnp.asarray(th, _float_dtype())), float)
    th[i_L] = lo_[i_L]
    host = np.asarray(_phot7(jnp.asarray(th, _float_dtype())), float)
    agn_tot = (full - host).sum(axis=0)
    fr7[lab] = host[core7].sum(axis=0) / np.maximum(agn_tot, 1e-300)
print(f"[H7] host flux within {R_CORE}\" of the quasar (model grid, pre-PSF; {int(core7.sum())} pixels) / the "
      "state's AGN flux; [A_b - 1 from H5]")
print("  " + " " * 20 + "".join(f"{lab:>18s}" for lab in states_))
for b, o in enumerate(obs_):
    print(f"  {o.filter_name:>20s}" + "".join(f"{fr7[lab][b]:9.3f} [{A5_[lab][b] - 1:+6.2f}]" for lab in states_))


# %% [H8] follow-up on [H6] (user 2026-11-27: "can't an older population with lower dust2 fit too?"). Needs [H6]'s
# `opt_` (young and old1 with their star-formation histories fixed, everything else optimized).
#  [H8a] what the optimizer chose: shared parameters before -> after (did old1 keep a low dust2?).
#  [H8b] (H8_CONTINUE, GPU, minutes per state) [H6] stopped unconverged: continue both optimizations from where they
#        stopped and recompute the gap. Pre-stated reading: the gap shrinks to a few tens -> no real preference between
#        the histories; stays ~ +170 -> the young history fits better at its best.
#  [H8c] outer region (r > R_RING, where the quasar is a minor share): summed flux per band and colours, data vs each
#        optimized state's model; the data's host colour = data minus that state's AGN image. Pre-stated reading: the
#        data's host colours (VIS - J, J - H) match the young host and not the old one -> the outer host really is
#        UV-bright for its NIR light; matching both -> the outer region does not separate the histories.
H8_CONTINUE = True
H8_OPT = dict(H6_OPT)
COLOURS = [("DECAM_g", "EUCLID_VIS"), ("EUCLID_VIS", "EUCLID_Y"), ("EUCLID_VIS", "EUCLID_J"), ("EUCLID_Y", "EUCLID_J"),
           ("EUCLID_J", "EUCLID_H")]
assert "opt_" in globals() and opt_, "run [H6] first"


def _shared(th):
    th = np.asarray(th, float)
    return {n: float(np.mean(th[model.theta_index[n]])) for n in (*SHOW, src.luminosity) if n in model.theta_index}


def _chi2(images):
    return sum(float(np.sum(((np.asarray(o.flux) - m) / np.asarray(o.uncertainty))[np.asarray(o.good, bool)] ** 2))
               for o, m in zip(obs_, images))


def _host_images(th):
    th = np.asarray(th, float).copy()
    th[i_L] = lo_[i_L]
    return pred_(th)


print("[H8a] shared parameters: sampled state -> optimized with the history fixed ([H6])")
for lab in opt_:
    s0, s1 = _shared(th_all[states_[lab]]), _shared(opt_[lab]["theta"])
    print(f"  {lab:>6s}: " + ", ".join(f"{n} {s0[n]:.3g} -> {s1[n]:.3g}" for n in s0))

opt8_ = {lab: dict(v) for lab, v in opt_.items()}
if H8_CONTINUE:
    theta_keep8_ = np.asarray(model.theta, np.float64).copy()
    try:
        for lab in opt8_:
            model.set_parameters(opt8_[lab]["theta"])
            res, _ = run_jax_optimize(obs_, model, model.components, spatial_priors=model.spatial_priors,
                                      freeze=FREEZE, **H8_OPT)          # returns (result, duration)
            th2 = np.asarray(res["theta_map"], np.float64)
            ims2 = pred_(th2)
            c_old = opt8_[lab]["chi2"]
            opt8_[lab].update(theta=th2, images=ims2, chi2=_chi2(ims2), lnp=float(res["physical_log_posterior"]),
                              success=res.get("success"), n_iter=res.get("n_iter"))
            print(f"[H8b] {lab}: chi2 {c_old:.1f} -> {opt8_[lab]['chi2']:.1f}; log posterior {opt8_[lab]['lnp']:.1f}; "
                  f"success {opt8_[lab]['success']}, iterations {opt8_[lab]['n_iter']}")
    finally:
        model.set_parameters(theta_keep8_)
    for lab in opt8_:
        if lab != "young":
            print(f"[H8b] young - {lab}: d ln L {-(opt8_['young']['chi2'] - opt8_[lab]['chi2']) / 2:+.1f} "
                  f"([H6]: {-(opt_['young']['chi2'] - opt_[lab]['chi2']) / 2:+.1f}); d log posterior "
                  f"{opt8_['young']['lnp'] - opt8_[lab]['lnp']:+.1f}")
        print(f"        {lab} after: " + ", ".join(f"{n} {v:.3g}" for n, v in _shared(opt8_[lab]["theta"]).items()))

# [H8c] outer region: flux sums, AB magnitudes and colours
names8 = [o.filter_name for o in obs_]
host8 = {lab: _host_images(v["theta"]) for lab, v in opt8_.items()}
F8 = {}                     # per band: data, its sd, and per state the full model, host, AGN sums in the outer region
for b, o in enumerate(obs_):
    m_ = reg_[b]["outer"]
    data, sig = np.asarray(o.flux), np.asarray(o.uncertainty)
    F8[o.filter_name] = {"data": float(data[m_].sum()), "sd": float(np.sqrt(np.sum(sig[m_] ** 2))),
                         **{lab: {"full": float(opt8_[lab]["images"][b][m_].sum()), "host": float(host8[lab][b][m_].sum())}
                            for lab in opt8_}}
    for lab in opt8_:
        F8[o.filter_name][lab]["agn"] = F8[o.filter_name][lab]["full"] - F8[o.filter_name][lab]["host"]


def _mag(f):
    return -2.5 * np.log10(f) if f > 0 else np.nan


print(f"[H8c] outer region (r > {R_RING}\"), AB mag of the summed flux: data +- sd; per optimized state: model (AGN share)")
for n in names8:
    e = F8[n]
    print(f"  {n:>12s}: data {_mag(e['data']):6.2f} +- {1.0857 * e['sd'] / max(e['data'], 1e-300):.2f}; "
          + ", ".join(f"{lab} {_mag(e[lab]['full']):6.2f} ({e[lab]['agn'] / max(e[lab]['full'], 1e-300):.2f})"
                      for lab in opt8_))
print("[H8c] host colours in the outer region: data - that state's AGN  vs  that state's host model")
for a, c in COLOURS:
    if a not in F8 or c not in F8:
        continue
    ea, ec = F8[a], F8[c]
    sd = 1.0857 * np.hypot(ea["sd"] / max(ea["data"], 1e-300), ec["sd"] / max(ec["data"], 1e-300))
    row = []
    for lab in opt8_:
        dh = _mag(ea["data"] - ea[lab]["agn"]) - _mag(ec["data"] - ec[lab]["agn"])
        mh = _mag(ea[lab]["host"]) - _mag(ec[lab]["host"])
        row.append(f"{lab}: data host {dh:+.2f} vs model host {mh:+.2f}")
    print(f"  {a} - {c} (data total {_mag(ea['data']) - _mag(ec['data']):+.2f} +- {sd:.2f}): " + "; ".join(row))
