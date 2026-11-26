# Host vs AGN by region at beta = 1 (AGN host, Calzetti run; user 2026-11-26). Evaluation only (benchmark rule:
# nothing here feeds a method).
# Questions:
#  [H2] Does the young cold state's likelihood advantage over the old states come from the core (AGN-dominated, where
#       PSF / AGN-shape systematics could pull the shared SFH) or from the extended host (ring / outskirts)?
#  [H3] Is there point-like light at or near the AGN that the model leaves to the host instead of scattered AGN light
#       (e.g. a residual DECam registration offset in the UV bands)?
# Needs: the notebook setup + stages 1-3 (`prepared`, `model`), [S0] `target`, the NRPT cell's `N_PATH`.
# A few forward passes (GPU or CPU).
import numpy as np
from scipy import ndimage
from spased.dev import nrpt_physical as nr
from spased.fitting.results import _predictor

# %% [H0] states: the coldest young state and the coldest distinct old states of one snapshot
SOURCE = "round 8 end"      # a snapshot label in st["snaps"] (taken before respacing), or "current" (checkpoint states)
YOUNG_MAX, OLD_MIN = 0.5, 1.0     # tage [Gyr] separating the two kinds of state seen in warmup
N_OLD = 3                         # old states compared (the coldest distinct ones)
R_CORE, R_RING = 0.3, 1.2         # region radii ["] around the AGN centre (as the 2026-11-25 decomposition)

st_ = nr.load_checkpoint(N_PATH)
if SOURCE == "current":
    th_all, b_all = np.asarray(st_["theta"], np.float64), np.asarray(st_["betas"])
else:
    sp_ = [q for q in st_.get("snaps", []) if q["label"] == SOURCE]
    assert sp_, f"no snapshot {SOURCE!r}; available: {[q['label'] for q in st_.get('snaps', [])]}"
    th_all, b_all = np.asarray(sp_[-1]["theta"], np.float64), np.asarray(sp_[-1]["betas"])
sn_ = nr.summary_names(target)
S_all = nr._summaries(target, th_all)
col_ = {n: sn_.index(n) for n in ("tage", "tau", "logzsol", "log_agn_f_scat", "dust4") if n in sn_}
tage_ = S_all[:, col_["tage"]]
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


def _idx(name):
    return int(np.arange(model.ndim)[model.theta_index[name]][0])


i_L, i_yc, i_xc = _idx("log_lagn_5500_total"), _idx("log_lagn_5500_yc"), _idx("log_lagn_5500_xc")
lo_ = np.asarray(target["slice"]["lo"], float)
print(f"[H0] {SOURCE}; AGN switched off at log_lagn_5500_total = {lo_[i_L]:.2f} (its lower bound)")
for lab, k in states_.items():
    th = th_all[k]
    print(f"  {lab:>6s}: rung {k:2d} beta {b_all[k]:.3g}; " + ", ".join(f"{n} {S_all[k, j]:.3g}" for n, j in col_.items())
          + f"; log L {th[i_L]:.2f}, centre (y, x) ({th[i_yc]:.2f}, {th[i_xc]:.2f}) model px")

# %% [H1] images: full model, host only (AGN at its lower bound), AGN part = full - host
obs_ = prepared.observations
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
    good = np.asarray(o.mask, bool)
    reg_.append({"core": good & (r <= R_CORE), "ring": good & (r > R_CORE) & (r <= R_RING), "outer": good & (r > R_RING)})
# sanity: the images' chi2 difference against the target's V (V = ln L up to a constant: dV = -dchi2 / 2)
chi_tot = {lab: sum(float(np.sum(((np.asarray(o.flux) - m) / np.asarray(o.uncertainty))[np.asarray(o.mask, bool)] ** 2))
                    for o, m in zip(obs_, img_[lab]["full"])) for lab in states_}
try:
    import jax.numpy as jnp
    V_ = {lab: float(target["V_theta"](jnp.asarray(th_all[k], jnp.float32))) for lab, k in states_.items()}
    for lab in states_:
        if lab != "young":
            print(f"[H1] check {lab}: -dchi2/2 (young - {lab}) {-(chi_tot['young'] - chi_tot[lab]) / 2:.1f}, "
                  f"dV {V_['young'] - V_[lab]:.1f} (should agree up to float32)")
except Exception as e:                                     # the check is optional
    print(f"[H1] V check skipped ({type(e).__name__}: {e})")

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
    m_ = np.asarray(o.mask, bool) & (np.hypot(Y, X) <= R_AP)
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
img5_ = {}
for lab in states_:
    full5, A5 = [], []
    for b, o in enumerate(obs_):
        good = np.asarray(o.mask, bool)
        w = np.where(good, 1.0 / np.asarray(o.uncertainty) ** 2, 0.0)
        agn, host = img_[lab]["agn"][b], img_[lab]["host"][b]
        res_h = np.where(good, np.asarray(o.flux) - host, 0.0)
        den = float(np.sum(w * agn * agn))
        A = max(float(np.sum(w * res_h * agn)) / den, 0.0) if den > 0 else 1.0
        A5.append(A)
        full5.append(host + A * agn)
    img5_[lab] = full5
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
        res = run_jax_optimize(obs_, model, model.components, spatial_priors=model.spatial_priors,
                               freeze=FREEZE, **H6_OPT)
        th_o = np.asarray(res["theta_map"], np.float64)
        ims = pred_(th_o)
        opt_[lab] = {"theta": th_o, "lnp": float(res["physical_log_posterior"]), "images": ims,
                     "chi2_start": chi_tot[lab],
                     "chi2": sum(float(np.sum(((np.asarray(o.flux) - m) / np.asarray(o.uncertainty))[np.asarray(o.mask, bool)] ** 2))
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
