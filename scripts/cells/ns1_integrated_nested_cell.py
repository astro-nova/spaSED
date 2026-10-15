# === NS1 (AGN host; CPU or GPU minutes to ~1 h, no sampling of the scene): nested sampling on integrated photometry ===
# Design todo/hierarchical_weights_design.md, "Discovery probe" (user idea, 2026-10-15). Does a one-zone fit to the
# integrated photometry show L-like and H-like solutions? Nested sampling shrinks prior volume through likelihood
# contours, without temperature, so it is not subject to the ladder's persistence. Seeds only: its evidences are for a
# different likelihood and are never weights; it cannot see the residual branches (same b, different texture).
# Construction (same SpectralModel, emulator and 1-D priors as the resolved fit; notebook_setup_cell.py):
#   integrated data per band: the observed flux summed over the MODEL footprint, each pixel weighted by its area
#   overlap with it (the resolved fit uses partial overlap: DECam covers 6.86" against the model's 6.40"), variance
#   = sum f^2 sigma^2, plus a relative error floor ERR_FLOOR (the integrated S/N is far above the emulator's ~1% accuracy;
#   CLAUDE.md, Precision); masked fractions reported (the model predicts the whole footprint);
#   a 1x1 PixelGrid with the model footprint; 1x1 ImageObservations with a delta PSF and the footprint as pixel scale;
#   no spatial priors (the GMRF has no neighbours on one pixel; the radial AGN prior needs geometry: dropped);
#   the free parameters in theta order, all TopHat priors (asserted) -> prior transform lo + u (hi - lo).
# Sampler: dynesty (pure python; the legacy extra), multi-ellipsoid bounds, random-walk proposals; the likelihood is the
# JAX physical log likelihood of the 1x1 model (jitted). Calls are timed first and the run is projected.
# Output: equal-weight posterior samples; 1-D marginals of the key parameters; a Gaussian mixture (1-4 components,
# BIC) on the standardized key parameters; component weights and means in physical units, against the known
# configurations' galaxy-wide logzsol levels (CB1: L -1.71, M -1.65, H -0.12 / -0.06 dex).
# Reading (pre-stated): L-like and H-like both found if the selected mixture has components with logzsol means within
# 0.3 dex of -1.7 and of -0.1, each with weight >= 1%; otherwise report what is found. Lifting the modes to resolved
# starts and relaxing them at beta = 1 is the next (GPU) stage, not here.
# Needs the notebook setup (obs_list, sm, params, grid, emulator), dynesty (pip install dynesty). Saves ns1_agn_integrated.pkl.
import pickle, time, numpy as np, jax, jax.numpy as jnp
from spased.models.pixel_grid import PixelGrid
from spased.observation.image_observation import ImageObservation
from spased.likelihood.image_noise import image_noise
from spased.models.jax_scene_model import JaxSceneModel

assert TAG == "agn"
ERR_FLOOR, NLIVE, DLOGZ, SEED15, N_TIME = 0.02, 500, 0.1, 47, 200
KEY = ("logzsol", "logmass", "dust2", "log_lagn_5500", "dust1", "dust4", "tage", "tau")
OUT15 = "ns1_agn_integrated.pkl"
from dynesty import NestedSampler

# ---- integrated photometry over the MODEL footprint, and the one-zone scene ----
# The resolved fit uses partial overlap (e.g. DECam 26 x 0.2637" = 6.86" against the model's 6.40"): sum each band over
# the model footprint with each observed pixel weighted by its area-overlap fraction f (the scene's resampling rule;
# uniform flux within an edge pixel assumed): F = sum f d, var = sum f^2 sigma^2.
fp_y, fp_x = grid.n_y * grid.pixel_scale, grid.n_x * grid.pixel_scale
gcy, gcx = 0.0, 0.0                       # observation offsets are relative to the model grid's midpoint


def overlap_1d(n, s, c_obs, c_mod, width):
    """Fraction of each of n pixels (size s, centred at c_obs) inside [c_mod - width/2, c_mod + width/2]."""
    centres = c_obs + (np.arange(n) - (n - 1) / 2) * s
    lo_, hi_ = np.maximum(centres - s / 2, c_mod - width / 2), np.minimum(centres + s / 2, c_mod + width / 2)
    return np.clip(hi_ - lo_, 0, None) / s


obs_int, masked, outside = [], [], []
for obs in obs_list:
    noise = image_noise(obs, model.layout)
    w = np.asarray(noise.weight_image(obs), float)
    d = np.asarray(noise.flux_image(obs), float)
    good = w > 0
    ny_o, nx_o = d.shape
    oy, ox = obs.spatial_offset
    f = (overlap_1d(ny_o, obs.pixel_scale, oy, gcy, fp_y)[:, None] * overlap_1d(nx_o, obs.pixel_scale, ox, gcx, fp_x)[None, :])
    F = float(np.sum((f * d)[good]))
    sig = float(np.sqrt(np.sum((f ** 2 / np.where(good, w, 1.0))[good])))
    F_all = float(d[good].sum())
    masked.append(float(np.sum(f * ~good) / max(np.sum(f), 1e-30)))
    outside.append(1.0 - F / F_all if F_all != 0 else np.nan)
    obs_int.append(ImageObservation(flux=[[F]], uncertainty=[[sig]], mask=[[False]], filter_name=obs._filter,
                                    psf=[[1.0]], pixel_scale=fp_x, model_pixel_scale=fp_x, error_floor=ERR_FLOOR,
                                    name=f"integrated-{obs.filter_name}"))
    print(f"   {obs.filter_name:12s} F {F:.4e} maggies, S/N {F / sig:8.1f} (floor {ERR_FLOOR:.0%}); footprint coverage "
          f"{np.sum(f) * obs.pixel_scale ** 2 / (fp_x * fp_y):.3f}; flux outside the model footprint {outside[-1]:+.1%}; "
          f"masked {masked[-1]:.2%}")
if max(masked) > 0.01:
    print("   WARNING: > 1% of a band masked; the one-zone model predicts the whole footprint")
grid1 = PixelGrid(n_x=1, n_y=1, pixel_scale=fp_x, center=grid.center)
shared1, spatial1 = sm.scene_configs(params)
model1 = JaxSceneModel(shared1, spatial1, grid1)
lay1 = model1.layout
try:
    model1.emulator = model.emulator
    lp1, _, _ = model1.build_log_posterior_fn(obs_int, sm, spatial_priors=None)
    print("likelihood: the pilot's photometry emulator")
except Exception as e:                                                  # the per-run emulator may refuse the 1x1 layout
    print(f"emulator not usable on the one-zone layout ({type(e).__name__}: {e}); using the exact model")
    model1.emulator = None
    lp1, _, _ = model1.build_log_posterior_fn(obs_int, sm, spatial_priors=None)
loglike_j = jax.jit(lp1.physical.log_likelihood)
lo, hi = (np.asarray(x, float) for x in lay1.bounds())
for name in lay1.names:
    if lay1.is_free(name):
        cls = type(lay1.spec(name).prior).__name__
        assert "TopHat" in cls or "Tophat" in cls, f"{name}: prior {cls} needs its own unit transform"
assert np.all(np.isfinite(lo) & np.isfinite(hi)), "unbounded parameter"
ndim = len(lo)
names = []
for name in lay1.names:
    if lay1.is_free(name):
        s = lay1.theta_index[name]
        names += [name] * (s.stop - s.start)
print(f"one-zone model: {ndim} free parameters: {names}")


def loglike(th):
    v = float(loglike_j(jnp.asarray(th, jnp.float32)))
    return v if np.isfinite(v) else -1e300


ptform = lambda u: lo + u * (hi - lo)
rng15 = np.random.default_rng(SEED15)
loglike(ptform(rng15.random(ndim)))                                     # compile
t0 = time.time()
for _ in range(N_TIME):
    loglike(ptform(rng15.random(ndim)))
dt = (time.time() - t0) / N_TIME
print(f"likelihood {dt * 1e3:.2f} ms per call; ~1e5 calls {1e5 * dt / 60:.1f} min, ~1e6 calls {1e6 * dt / 60:.1f} min")

# ---- nested sampling ----
sampler = NestedSampler(loglike, ptform, ndim, nlive=NLIVE, bound="multi", sample="rwalk",
                        rstate=np.random.default_rng(SEED15))
t0 = time.time()
sampler.run_nested(dlogz=DLOGZ, print_progress=True)
res = sampler.results
print(f"\nnested sampling: {int(np.sum(res.ncall))} calls, {(time.time() - t0) / 60:.1f} min; ln Z {res.logz[-1]:.2f} "
      f"+- {res.logzerr[-1]:.2f} (integrated model; not a weight)")
post = res.samples_equal() if hasattr(res, "samples_equal") else res.samples[
    rng15.choice(len(res.samples), 4000, p=np.exp(res.logwt - res.logz[-1]) / np.exp(res.logwt - res.logz[-1]).sum())]

# ---- modes: 1-D marginals and a Gaussian mixture on the key parameters ----
kidx = [names.index(k) for k in KEY if k in names]
knames = [names[i] for i in kidx]
Xk = post[:, kidx]
print("\n=== 1-D marginals (5, 50, 95%) ===")
for j, n in enumerate(knames):
    q = np.percentile(Xk[:, j], [5, 50, 95])
    hist = np.histogram(Xk[:, j], bins=12)[0]
    print(f"   {n:14s} {q[0]:+8.3f} {q[1]:+8.3f} {q[2]:+8.3f}   histogram {hist.tolist()}")
mu_k, sd_k = Xk.mean(0), Xk.std(0) + 1e-12
Z = (Xk - mu_k) / sd_k


def gmm(Z, k, it=300, seed=0):
    """Full-covariance Gaussian mixture by EM; returns weights, means, covs, log likelihood."""
    r = np.random.default_rng(seed)
    n, p = Z.shape
    mu = Z[r.choice(n, k, replace=False)]
    cov = np.array([np.cov(Z.T) + 1e-3 * np.eye(p)] * k)
    wt = np.full(k, 1.0 / k)
    for _ in range(it):
        lg = np.empty((n, k))
        for c in range(k):
            L = np.linalg.cholesky(cov[c])
            y = np.linalg.solve(L, (Z - mu[c]).T)
            lg[:, c] = np.log(wt[c]) - 0.5 * np.sum(y ** 2, 0) - np.sum(np.log(np.diag(L))) - 0.5 * p * np.log(2 * np.pi)
        mx = lg.max(1, keepdims=True)
        resp = np.exp(lg - mx)
        ll = float(np.sum(mx[:, 0] + np.log(resp.sum(1))))
        resp /= resp.sum(1, keepdims=True)
        nk = resp.sum(0) + 1e-12
        wt = nk / n
        mu = (resp.T @ Z) / nk[:, None]
        for c in range(k):
            dz = Z - mu[c]
            cov[c] = (resp[:, c, None] * dz).T @ dz / nk[c] + 1e-6 * np.eye(p)
    return wt, mu, cov, ll


best = None
for k in (1, 2, 3, 4):
    wt, mu_c, cov_c, ll = max((gmm(Z, k, seed=s) for s in range(3)), key=lambda x: x[3])
    npar = k - 1 + k * Z.shape[1] + k * Z.shape[1] * (Z.shape[1] + 1) / 2
    bic = -2 * ll + npar * np.log(len(Z))
    print(f"   mixture k = {k}: BIC {bic:.1f}")
    if best is None or bic < best[0]:
        best = (bic, k, wt, mu_c)
_, kb, wt, mu_c = best
print(f"\n=== selected mixture: {kb} components ===")
comps_out = []
for c in np.argsort(-wt):
    m_phys = mu_c[c] * sd_k + mu_k
    comps_out.append(dict(weight=float(wt[c]), mean=dict(zip(knames, m_phys.tolist()))))
    print(f"   weight {wt[c]:.3f}: " + ", ".join(f"{n} {v:+.3f}" for n, v in zip(knames, m_phys)))
zs = [c["mean"].get("logzsol", np.nan) for c in comps_out if c["weight"] >= 0.01]
L_like = any(abs(z + 1.7) <= 0.3 for z in zs)
H_like = any(abs(z + 0.1) <= 0.3 for z in zs)
verdict = ("L-like and H-like both found" if L_like and H_like else
           f"found: L-like {L_like}, H-like {H_like} (see the components)")
print(f"\n=== reading (pre-stated) ===\n   {verdict}")
with open(OUT15, "wb") as f:
    pickle.dump(dict(post=post, names=names, logz=float(res.logz[-1]), logzerr=float(res.logzerr[-1]),
                     ncall=int(np.sum(res.ncall)), comps=comps_out, masked=masked, verdict=verdict,
                     settings=dict(ERR_FLOOR=ERR_FLOOR, NLIVE=NLIVE, DLOGZ=DLOGZ)), f)
print(f"saved {OUT15}")
