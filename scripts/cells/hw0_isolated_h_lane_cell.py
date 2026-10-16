# === HW0 (AGN host, beta = 1; GPU minutes: a few fixed-b solves): is MS1's isolated H lane a separate basin? ===
# Milestone step 0 (todo/hierarchical_weights_design.md). MS1 put one C2c H lane in its own component (3 microstates, zero
# transitions to the other H chains): a real H sub-basin (possibly the fold check's second residual branch at H's b) or
# one lane that never revisited the others' region (lane-offset persistence). Two checks:
#   1. energy terms (CB3b's split + chi2 per band) of the lane's end state against the other H lanes' end states:
#      differences in units of the other H lanes' spread (median, sd). Can FLAG a candidate, cannot establish identity
#      (different residual maps can share energy terms).
#   2. the fixed-b basin diagnostic (the stronger check): the lane's own fixed-b mode and every other H lane's mode at the
#      SAME b (that lane's state shifted to the isolated lane's b, then solved); straight-segment dips (CB3a-2's barrier
#      test) between the isolated mode and each other mode, with the other-other pairs as the control (ruggedness among
#      ordinary H lanes).
# Reading (pre-stated): candidate separate basin if its dips to the other H modes exceed the 90th percentile of the
# control dips AND exceed DIP_NAT; same basin if its dips are within the control distribution; otherwise ambiguous.
# Needs the notebook setup; pt_pilot_agn.pkl, c2c_agn_relax.pkl, g0_agn_diag.pkl, ms1_agn_msm.pkl. Saves hw0_agn_hlane.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from tqdm.auto import tqdm
import spased.fitting.jax_pt as jpt
from spased.fitting.prior_draws import _as_prior_set
from spased.fitting.jax_sampling import radial_pattern_fields
from spased.likelihood.image_noise import image_noise

assert TAG == "agn"
LAG_MSM, N_MICRO, MAXITER, GTOL, N_SEG, DIP_NAT = 25, 150, 2000, 1e-2, 41, 1.0
OUT17 = "hw0_agn_hlane.pkl"
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    pt = pickle.load(f)
with open("c2c_agn_relax.pkl", "rb") as f:
    C = pickle.load(f)
with open("g0_agn_diag.pkl", "rb") as f:
    G0 = pickle.load(f)
with open("ms1_agn_msm.pkl", "rb") as f:
    M1 = pickle.load(f)
model.set_parameters(pt["theta_ref"])
lay, tix = model.layout, model.theta_index

# ---- find the isolated lane: MS1's components at lag 25, recomputed from its saved discrete trajectories ----
dtrajs, tsrc = M1["dtrajs"], M1["tsrc"]
Cn = np.zeros((N_MICRO, N_MICRO))
for d in dtrajs:
    np.add.at(Cn, (d[:-LAG_MSM], d[LAG_MSM:]), 1.0)
nc_, labc = connected_components(csr_matrix(Cn > 0), directed=True, connection="strong")
sets = sorted([np.flatnonzero(labc == k) for k in range(nc_) if Cn[np.ix_(labc == k, labc == k)].sum() > 0],
              key=len, reverse=True)
comp_of = np.full(N_MICRO, -1)
for k, s in enumerate(sets):
    comp_of[s] = k
maj = [int(np.bincount(np.clip(comp_of[d], 0, None), minlength=len(sets)).argmax()) for d in dtrajs]
iso = [k for k, m in enumerate(maj) if m >= 2 and tsrc[k] == "C2c"]
assert len(iso) >= 1, "no C2c trajectory in a third or later component"
assert all(s == "C2c" for s in tsrc[:64]), "MS1 trajectory order: C2c lanes first"
pops = dict(G0["pops"])
H_lanes = sorted(int(x) for x in np.asarray(pops["H"]))
iso_lane = iso[0]
others = [l for l in H_lanes if l != iso_lane]
print(f"components {[len(s) for s in sets]}; isolated C2c lane(s) {iso} (H lanes {H_lanes}); comparing lane {iso_lane} "
      f"with {len(others)} other H lanes")
X1 = np.asarray(C["state"]["theta"], float)[1:]

# ---- band, metric, block, solver and features (as W1b) ----
pc = pt["preconditioners"][int(np.asarray(C["band_of_slot"])[1])]
pset = _as_prior_set(spatial_priors)
lp, con, uncon = model.build_log_posterior_fn(
    obs_list, sm, spatial_priors=pset, mass_chol=pc.get("mass_chol"),
    shared_coupling=pc.get("shared_coupling"), coarse_correction=pc.get("coarse_correction"),
    amplitude_map=pc.get("amplitude_map"), u_ref="init")
sg0, U0, s0 = (np.asarray(C["state"]["metric"][k], np.float32)[1] for k in ("sig", "U", "s"))
fwd0, inv0 = jpt._metric_maps(jnp.asarray(sg0), jnp.asarray(U0), jnp.asarray(s0))
D17 = model.ndim
hats = [h for tag, h in radial_pattern_fields(model) if tag != "const"]
cols = []
for name in lay.shared_names:
    if name in tix:
        for j in range(tix[name].start, tix[name].stop):
            d = np.zeros(D17)
            d[j] = 1.0
            cols.append(d)
for name in lay.spatial_names:
    if name in tix:
        shape = lay.field_shape(name)
        n_comp = shape[2] if len(shape) == 3 else 1
        for c in range(n_comp):
            for h in hats:
                field = np.zeros(tuple(shape[:2]) + (n_comp,))
                field[..., c] = h
                d = np.zeros(D17)
                d[tix[name]] = field.reshape(-1)
                cols.append(d)
H = np.asarray(cols).T
A = np.linalg.solve(H.T @ H, H.T)
z_to_ub = lambda z: uncon.z_to_u(fwd0(z))
_, vjp_fn = jax.vjp(z_to_ub, jnp.zeros(D17, jnp.float32))
Ap = np.stack([np.asarray(vjp_fn(jnp.asarray(a, jnp.float32))[0], float) for a in A])
Gi = np.linalg.inv(Ap @ Ap.T)
P_N = lambda v: v - Ap.T @ (Gi @ (Ap @ v))
b_of = jax.jit(z_to_ub)
b_fn = lambda z: A @ np.asarray(b_of(jnp.asarray(z, jnp.float32)), float)
vg = jax.jit(jax.value_and_grad(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))
lnp_v = jax.jit(jax.vmap(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))
z_of = jax.jit(lambda th: inv0(uncon(th)))
shift_to = lambda z, b_old, b_new: z + Ap.T @ (Gi @ (b_new - b_old))
s_seg = np.linspace(0.0, 1.0, N_SEG)


def solve(z_start):
    f0 = float(vg(jnp.asarray(z_start, jnp.float32))[0])

    def obj(rho):
        v, g = vg(jnp.asarray(z_start + P_N(rho), jnp.float32))
        return -(float(v) - f0), -P_N(np.asarray(g, float))

    r = minimize(obj, np.zeros(D17), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=MAXITER, gtol=GTOL, ftol=1e-10, maxcor=20))
    return z_start + P_N(r.x)


def dip(za, zb):
    seg = (1 - s_seg)[:, None] * za[None] + s_seg[:, None] * zb[None]
    f = np.concatenate([np.asarray(lnp_v(jnp.asarray(seg[i:i + 8], jnp.float32)), float) for i in range(0, N_SEG, 8)])
    return float(min(f[0], f[-1]) - f.min())


lnp_1d = jax.jit(lay.build_log_prior())
priors = list(pset.priors) if pset is not None else []
obs_swd = []
for obs in obs_list:
    noise = image_noise(obs, lay)
    obs_swd.append(jnp.asarray((np.sqrt(np.asarray(noise.weight_image(obs), float))
                                * np.asarray(noise.flux_image(obs), float)).reshape(-1), jnp.float32))
wp_fn = jax.jit(lambda z: [x.reshape(-1) for x in lp.weighted_predictions(fwd0(z))])


def terms(th):
    z = z_of(jnp.asarray(th, jnp.float32))
    a, v = (float(x) for x in lp.log_prior_and_likelihood(fwd0(z)))
    th_j = jnp.asarray(th, jnp.float32)
    params = lay.unpack(th_j)
    out = {"lnL": v, "1-D priors": float(lnp_1d(th_j)), "log-Jacobian": a - float(lp.physical.log_prior(th_j))}
    for P in priors:
        smooth = getattr(P, "smoothing", None)
        if "GMRF" in type(P).__name__ and smooth:
            names = [n for n in lay.spatial_names if smooth.get(n, 0.0) != 0.0 and lay.is_free(n)]
            for n in names:
                only = {k: (val if k == n or k not in names else jnp.zeros_like(val)) for k, val in params.items()}
                out[f"GMRF {n}"] = float(P.log_prior(only, lay))
        else:
            out[type(P).__name__] = float(P.log_prior(params, lay))
    for o_, x in enumerate(wp_fn(z)):
        out[f"chi2 {obs_list[o_].filter_name}"] = float(jnp.sum((x - obs_swd[o_]) ** 2))
    return out


# ---- 1. energy terms ----
T_iso = terms(X1[iso_lane])
T_oth = [terms(X1[l]) for l in tqdm(others, desc="other H lanes: terms")]
print("\n=== 1. energy terms: isolated lane vs the other H lanes (z = (iso - median) / sd of the others) ===")
res17 = {"iso_lane": iso_lane, "others": others, "terms": {}}
for k in T_iso:
    v = np.array([t[k] for t in T_oth])
    z = (T_iso[k] - np.median(v)) / (v.std(ddof=1) + 1e-12)
    res17["terms"][k] = dict(iso=T_iso[k], median=float(np.median(v)), sd=float(v.std(ddof=1)), z=float(z))
    print(f"   {k:22s} iso {T_iso[k]:+12.2f}  others median {np.median(v):+12.2f} (sd {v.std(ddof=1):8.2f}; range "
          f"{v.min():+.1f}..{v.max():+.1f})  z {z:+6.1f}")

# ---- 2. the fixed-b basin diagnostic at the isolated lane's b ----
vg(jnp.asarray(np.zeros(D17), jnp.float32))[0].block_until_ready()
z_iso = np.asarray(z_of(jnp.asarray(X1[iso_lane], jnp.float32)), float)
b_iso = b_fn(z_iso)
m_iso = solve(z_iso)
modes = []
for l in tqdm(others, desc="other H lanes: modes at the isolated b"):
    z_l = np.asarray(z_of(jnp.asarray(X1[l], jnp.float32)), float)
    modes.append(solve(shift_to(z_l, b_fn(z_l), b_iso)))
d_iso = np.array([dip(m_iso, m) for m in tqdm(modes, desc="dips: isolated vs others")])
d_ctl = np.array([dip(modes[i], modes[j]) for i in range(len(modes)) for j in range(i + 1, len(modes))])
print(f"\n=== 2. fixed-b dips at the isolated lane's b (nats) ===\n   isolated vs others: {np.round(d_iso, 1).tolist()}\n"
      f"   control (other vs other, {len(d_ctl)} pairs): median {np.median(d_ctl):.1f}, 90% {np.percentile(d_ctl, 90):.1f}, "
      f"max {d_ctl.max():.1f}")
q90 = float(np.percentile(d_ctl, 90))
if np.all(d_iso > max(q90, DIP_NAT)):
    verdict = "candidate separate basin (all dips above the control's 90th percentile and DIP_NAT)"
elif np.median(d_iso) <= q90:
    verdict = "same basin as the other H lanes (dips within the control distribution)"
else:
    verdict = "ambiguous"
print(f"\n=== reading (pre-stated) ===\n   {verdict}")
res17.update(d_iso=d_iso, d_ctl=d_ctl, verdict=verdict)
with open(OUT17, "wb") as f:
    pickle.dump(res17, f)
print(f"saved {OUT17}")
