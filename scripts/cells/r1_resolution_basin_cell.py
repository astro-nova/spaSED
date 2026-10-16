# === R1 (AGN host, beta = 1; GPU minutes): do the benchmark basins survive in a coarse-resolution or a physical density? ===
# User's choice of next line (2026-10-15; review): the binned resolution ladder, with its cheapest decisive test, plus the
# bound-handling question in the same cell. The branch modes are the BENCHMARK (evaluation only; no method input).
# Densities, each tested for two basins from the same two starts (the fold check's L-branch mode at the L state's b and
# H-branch mode at the H state's b), in the FULL space (b free):
#   control:   the current sampler density (lambda = 1), in the pilot metric's z (reproduces CB3a-2 if the basins exist);
#   lambda:    pi_lambda = prior * exp(-chi2_binned / 2 - lambda * chi2_within / 2) in z, lambda in LAMBDAS at bin size
#              2 x each band's PSF FWHM, and lambda = 0 also at 1x and 4x. With the fixed inverse-variance weights the
#              split is exact: sum w r^2 = sum_B [W_B rbar_B^2 + sum_{i in B} w (r_i - rbar_B)^2]. Evaluated in the
#              likelihood's centred form (per-pixel deltas against the reference predictions, then bin sums), so float32
#              keeps the information; ln L_lambda = lambda ln L - (1 - lambda) chi2_binned_centred / 2.
#   physical:  the physical posterior in theta (no Jacobian) at lambda = 1, box-constrained L-BFGS-B in prior-scaled
#              coordinates (x = (theta - theta_ref) / prior scale), bounds a hair inside the prior bounds.
# Bins: square blocks of the band's observation pixels, side = round(k * FWHM / pixel scale) >= 1; FWHM from the PSF's
# half-maximum area on the model grid.
# Per density: full-space L-BFGS from each start; a convergence floor (re-solve from the first mode perturbed by 0.5 in
# z, 1e-3 prior scales in theta); the straight-segment profile between the two modes; restarts from the midpoint and (fresh
# memory) from each mode. Reported: separation, ln-density difference, dip below the lower endpoint, where the midpoint
# restart lands, iterations / seconds.
# Reading (pre-stated, per density): the two solves meet (separation < 3 x floor) or the segment rises monotonically
# (no dip > 0.1) with the midpoint restart reaching the higher mode -> MERGED; a dip > DIP_NAT -> SEPARATE basins on this
# path; otherwise ambiguous. INVALID if a restart moves more than the floor or a solve hits MAXITER (user, 2026-10-15;
# added after R1b, whose H solve moved 418 on restart). Then (review):
#   merged at lambda = 0 but separate in theta -> the resolution ladder is the line; merged in theta but separate at
#   lambda = 0 -> bound handling is the line; both merged -> resolution ladder first (smaller driver change); neither ->
#   both closed on this benchmark. Separate at lambda = 0 for EVERY bin size -> this ladder cannot cross this barrier.
#   Also reported: the smallest lambda at which the basins are separate.
# Context (R2 at the modes, free): the lambda = 1 modes' Delta ln L split into binned and within-bin at each bin size.
# Needs model (with the pilot's emulator), obs_list, sm, spatial_priors; pt_pilot_agn.pkl, c2c_agn_relax.pkl,
# cb3a_agn_route.pkl. Saves r1_agn_basins.pkl.
import pickle, time, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from tqdm.auto import tqdm
import spased.fitting.jax_pt as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.likelihood.image_noise import image_noise

assert TAG == "agn"
LAMBDAS, BIN_K, BIN_MAIN = (1.0, 0.3, 0.1, 0.0), (1.0, 2.0, 4.0), 2.0
MAXITER, GTOL, N_SEG, DIP_NAT, SEED10 = 3000, 1e-2, 41, 1.0, 41
FLOOR_STEP = {False: 0.5, True: 1e-3}   # z (unit scale) / prior-scaled theta (posterior widths down to ~1e-3)
OUT10 = "r1_agn_basins.pkl"
rng10 = np.random.default_rng(SEED10)

with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("cb3a_agn_route.pkl", "rb") as f:
    R6 = pickle.load(f)
assert getattr(model, "emulator", None) is not None, "set model.emulator (the pilot's emulator) first"
model.set_parameters(pt["theta_ref"])
lay = model.layout
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=_as_prior_set(spatial_priors), mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, _ = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
D10 = model.ndim
zL = np.asarray(R6["modes_z"]["forward"][0.0], float)                  # L-branch mode at the L state's b
zH = np.asarray(R6["modes_z"]["backward"][2.0], float)                 # H-branch mode at the H state's b

# ---- bins per band and the centred chi2 split ----
wp_fn = lambda z: lp.weighted_predictions(fwd0(z))                     # sqrt(w) * prediction per observation
wp_ref = [np.asarray(x, float) for x in jax.jit(wp_fn)(jnp.zeros(D10, jnp.float32))]
fwhm, cfg = [], {k: [] for k in BIN_K}
for o_, obs in enumerate(obs_list):
    noise = image_noise(obs, lay)
    w = np.asarray(noise.weight_image(obs), float)
    d = np.asarray(noise.flux_image(obs), float)
    psf = np.asarray(obs.psf, float)
    fw = 2.0 * np.sqrt(np.sum(psf >= 0.5 * psf.max()) / np.pi) * float(obs.model_pixel_scale)   # arcsec
    fwhm.append(fw)
    sw = np.sqrt(w)
    srr = wp_ref[o_] - sw * d                                           # sqrt(w) * r_ref
    ny, nx = w.shape
    for k in BIN_K:
        B = max(1, int(round(k * fw / float(obs.pixel_scale))))
        nby, nbx = -(-ny // B), -(-nx // B)
        ids = ((np.arange(ny)[:, None] // B) * nbx + (np.arange(nx)[None, :] // B)).reshape(-1)
        nseg = nby * nbx
        W = np.bincount(ids, weights=w.reshape(-1), minlength=nseg)
        S_ref = np.bincount(ids, weights=(sw * wp_ref[o_]).reshape(-1), minlength=nseg)
        Dsum = np.bincount(ids, weights=(w * d).reshape(-1), minlength=nseg)
        invW = np.where(W > 0, 1.0 / np.where(W > 0, W, 1.0), 0.0)
        rbar_ref = (S_ref - Dsum) * invW
        cfg[k].append(dict(B=B, ids=jnp.asarray(ids), nseg=int(nseg), invW=jnp.asarray(invW, jnp.float32),
                           rbar=jnp.asarray(rbar_ref, jnp.float32)))
    cfg.setdefault("_srr", []).append(jnp.asarray(srr.reshape(-1), jnp.float32))
    cfg.setdefault("_sw", []).append(jnp.asarray(sw.reshape(-1), jnp.float32))
wp_ref_j = [jnp.asarray(x.reshape(-1), jnp.float32) for x in wp_ref]
print("PSF FWHM (arcsec) per band: " + ", ".join(f"{f:.2f}" for f in fwhm))
for k in BIN_K:
    print(f"   bins at {k:g} x FWHM (obs pixels per side): {[c['B'] for c in cfg[k]]}")


def comps(z):
    """(sampler prior part, centred ln L, centred chi2_binned at each bin size) at metric point z."""
    a, _ = lp.log_prior_and_likelihood(fwd0(z))
    wp = wp_fn(z)
    lnl, binned = 0.0, [0.0] * len(BIN_K)
    for o_ in range(len(obs_list)):
        dl = wp[o_].reshape(-1) - wp_ref_j[o_]                           # sqrt(w) * (pred - pred_ref)
        lnl = lnl - jnp.sum(cfg["_srr"][o_] * dl + 0.5 * dl * dl)
        sdl = cfg["_sw"][o_] * dl                                         # w * (pred - pred_ref)
        for i, k in enumerate(BIN_K):
            c = cfg[k][o_]
            dS = jax.ops.segment_sum(sdl, c["ids"], num_segments=c["nseg"])
            binned[i] = binned[i] + jnp.sum(dS * (dS * c["invW"] + 2.0 * c["rbar"]))
    return a, lnl, jnp.stack(binned)


def lam_coef(lam, k):
    """Coefficients of (ln L, chi2_binned[k-index]) in ln L_lambda = lambda ln L - (1 - lambda) chi2_binned / 2."""
    cb = np.zeros(len(BIN_K))
    cb[BIN_K.index(k)] = -0.5 * (1.0 - lam)
    return jnp.asarray(lam, jnp.float32), jnp.asarray(cb, jnp.float32)


def dens_z(z, cl, cb):
    a, lnl, binned = comps(z)
    return a + cl * lnl + jnp.sum(cb * binned)


vg_z = jax.jit(jax.value_and_grad(dens_z))
comps_j = jax.jit(comps)
a0, l0, _ = comps_j(jnp.asarray(zL, jnp.float32))
a1, l1 = (float(x) for x in lp.log_prior_and_likelihood(fwd0(jnp.asarray(zL, jnp.float32))))
print(f"check: centred ln L from the split {float(l0):.3f} vs the sampler's {l1:.3f}")

# ---- physical density in prior-scaled theta, box-constrained ----
scale = np.asarray(lay.prior_scales(), float).reshape(-1)
th_ref = np.asarray(pt["theta_ref"], float)
lo_t, hi_t = (np.asarray(x, float) for x in lp.physical.bounds)
eps_b = 1e-6 * np.where(np.isfinite(hi_t - lo_t), hi_t - lo_t, 1.0)
x_lo, x_hi = (lo_t + eps_b - th_ref) / scale, (hi_t - eps_b - th_ref) / scale
vg_x = jax.jit(jax.value_and_grad(lambda x: lp.physical(jnp.asarray(th_ref, jnp.float32)
                                                         + jnp.asarray(scale, jnp.float32) * x)))
th_of = jax.jit(lambda z: con(fwd0(z)))


def solve(x0, dens, desc, box=False):
    """Maximize dens from x0 (full space); dens(x) -> (value, grad) as JAX arrays."""
    f0 = float(dens(jnp.asarray(x0, jnp.float32))[0])

    def obj(x):
        v, g = dens(jnp.asarray(x, jnp.float32))
        return -(float(v) - f0), -np.asarray(g, float)

    t0 = time.time()
    bounds = list(zip(x_lo, x_hi)) if box else None
    x0c = np.clip(x0, x_lo, x_hi) if box else x0
    with tqdm(total=MAXITER, desc=desc, leave=False) as bar:
        r = minimize(obj, x0c, jac=True, method="L-BFGS-B", bounds=bounds, callback=lambda x: bar.update(1),
                     options=dict(maxiter=MAXITER, gtol=GTOL, ftol=1e-10, maxcor=20))
    v, g = dens(jnp.asarray(r.x, jnp.float32))
    return dict(x=r.x, val=float(v), iters=int(r.nit), seconds=time.time() - t0, ok=bool(r.success),
                msg=str(r.message), grad_max=float(np.max(np.abs(np.asarray(g, float)))))


def basin_test(name, dens, x_starts, box=False):
    mA = solve(x_starts[0], dens, f"{name}: from L", box)
    mB = solve(x_starts[1], dens, f"{name}: from H", box)
    pert = mA["x"] + FLOOR_STEP[box] * rng10.standard_normal(len(mA["x"]))
    mF = solve(np.clip(pert, x_lo, x_hi) if box else pert, dens, f"{name}: floor", box)
    floor = float(np.linalg.norm(mF["x"] - mA["x"]))
    sep = float(np.linalg.norm(mA["x"] - mB["x"]))
    s = np.linspace(0.0, 1.0, N_SEG)
    f = np.array([float(dens(jnp.asarray((1 - si) * mA["x"] + si * mB["x"], jnp.float32))[0]) for si in s])
    dip = float(min(f[0], f[-1]) - f.min())
    rising = bool(np.all(np.diff(f) > -0.1) or np.all(np.diff(f) < 0.1))
    mM = solve(0.5 * (mA["x"] + mB["x"]), dens, f"{name}: midpoint", box)
    hi_mode = mA if mA["val"] >= mB["val"] else mB
    mid_to = {"L": float(np.linalg.norm(mM["x"] - mA["x"])), "H": float(np.linalg.norm(mM["x"] - mB["x"]))}
    rA = solve(mA["x"], dens, f"{name}: restart L", box)
    rB = solve(mB["x"], dens, f"{name}: restart H", box)
    merged = sep < 3 * max(floor, 1e-9) or (rising and dip <= 0.1 and np.linalg.norm(mM["x"] - hi_mode["x"]) < 3 * max(floor, 1e-9))
    # validity (user, 2026-10-15): a fresh-memory restart that moves more than the convergence floor invalidates a mode,
    # as does the iteration cap
    moves = (float(np.linalg.norm(rA["x"] - mA["x"])), float(np.linalg.norm(rB["x"] - mB["x"])))
    unstable = max(moves) > max(floor, 1e-9) or max(mA["iters"], mB["iters"]) >= MAXITER
    verdict = ("INVALID (unstable mode)" if unstable else "MERGED" if merged else
               "SEPARATE" if dip > DIP_NAT else "ambiguous")
    out = dict(name=name, sep=sep, floor=floor, dval=mA["val"] - mB["val"], dip=dip, rising=rising, mid_to=mid_to,
               mid_val=mM["val"], restart_moves=(float(np.linalg.norm(rA["x"] - mA["x"])),
                                                 float(np.linalg.norm(rB["x"] - mB["x"]))),
               iters=(mA["iters"], mB["iters"]), seconds=sum(m["seconds"] for m in (mA, mB, mF, mM, rA, rB)),
               verdict=verdict, modes=(mA["x"].astype(np.float32), mB["x"].astype(np.float32)),
               profile=f, ok=(mA["ok"], mB["ok"]), grad_max=(mA["grad_max"], mB["grad_max"]))
    print(f"   {name:24s} sep {sep:7.2f} (floor {floor:.2f}); ln density L - H {out['dval']:+8.2f}; dip {dip:6.2f}; "
          f"midpoint -> L {mid_to['L']:.1f} / H {mid_to['H']:.1f}; restarts move {out['restart_moves'][0]:.2f} / "
          f"{out['restart_moves'][1]:.2f}; it {mA['iters']}/{mB['iters']}; {out['seconds']:.0f} s -> {verdict}")
    return out


vg_z(jnp.asarray(zL, jnp.float32), *lam_coef(1.0, BIN_MAIN))[0].block_until_ready()
res10 = {"settings": dict(LAMBDAS=LAMBDAS, BIN_K=BIN_K, BIN_MAIN=BIN_MAIN, fwhm=fwhm,
                          bins={k: [c["B"] for c in cfg[k]] for k in BIN_K}), "tests": {}}
print("\n=== basin tests (full space; units: metric z for the sampler densities, prior scales for theta) ===")
runs = [("control (sampler, lambda 1)", 1.0, BIN_MAIN)]
runs += [(f"lambda {lam:g}, bins {BIN_MAIN:g}xFWHM", lam, BIN_MAIN) for lam in LAMBDAS if lam < 1.0]
runs += [(f"lambda 0, bins {k:g}xFWHM", 0.0, k) for k in BIN_K if k != BIN_MAIN]
for name, lam, k in runs:
    cl, cb = lam_coef(lam, k)
    res10["tests"][name] = basin_test(name, lambda z, cl=cl, cb=cb: vg_z(z, cl, cb), (zL, zH))
xL = (np.asarray(th_of(jnp.asarray(zL, jnp.float32)), float) - th_ref) / scale
xH = (np.asarray(th_of(jnp.asarray(zH, jnp.float32)), float) - th_ref) / scale
res10["tests"]["physical theta, lambda 1"] = basin_test("physical theta, lambda 1", vg_x, (xL, xH), box=True)
tT = res10["tests"]["physical theta, lambda 1"]
n_at_bound = [int(np.sum((m <= x_lo + 1e-6) | (m >= x_hi - 1e-6))) for m in tT["modes"]]
print(f"   physical modes: parameters at a bound L {n_at_bound[0]}, H {n_at_bound[1]} (of {D10})")
res10["theta_at_bound"] = n_at_bound

# ---- context (R2 at the lambda = 1 modes): Delta ln L, binned vs within, per bin size ----
mA, mB = res10["tests"]["control (sampler, lambda 1)"]["modes"]
_, lA, bA = comps_j(jnp.asarray(mA, jnp.float32))
_, lB, bB = comps_j(jnp.asarray(mB, jnp.float32))
dl_tot = float(lA - lB)
print(f"\ncontext: control modes L - H, Delta ln L {dl_tot:+.2f} = binned + within-bin:")
for i, k in enumerate(BIN_K):
    d_b = -0.5 * float(bA[i] - bB[i])
    print(f"   bins {k:g}xFWHM: binned {d_b:+.2f}, within {dl_tot - d_b:+.2f}")

# ---- reading (pre-stated) ----
v = {n: t["verdict"] for n, t in res10["tests"].items()}
lam0 = [n for n in v if n.startswith("lambda 0")]
sep_lams = sorted(lam for name, lam, k in runs if k == BIN_MAIN and v[name] == "SEPARATE")
r_lam0 = ("merged" if all(v[n] == "MERGED" for n in lam0) else "separate" if all(v[n] == "SEPARATE" for n in lam0)
          else "mixed")
r_theta = v["physical theta, lambda 1"]
print(f"\n=== reading (pre-stated) ===\n   verdicts: " + "; ".join(f"{n}: {x}" for n, x in v.items()))
print(f"   lambda = 0 across bin sizes: {r_lam0}; physical theta: {r_theta}; smallest lambda with separate basins "
      f"({BIN_MAIN:g}xFWHM): {sep_lams[0] if sep_lams else 'none'}")
if v["control (sampler, lambda 1)"] != "SEPARATE":
    print("   NOTE: the control did not reproduce separate basins; read the others with care")
reading = ("resolution ladder is the line" if r_lam0 == "merged" and r_theta == "SEPARATE" else
           "bound handling is the line" if r_lam0 == "separate" and r_theta == "MERGED" else
           "both merge: resolution ladder first" if r_lam0 == "merged" and r_theta == "MERGED" else
           "neither merges: both closed on this benchmark" if r_lam0 == "separate" and r_theta == "SEPARATE" else
           "mixed / ambiguous: see the per-density verdicts")
print(f"   -> {reading}")
res10["reading"] = reading
with open(OUT10, "wb") as f:
    pickle.dump(res10, f)
print(f"saved {OUT10}")
