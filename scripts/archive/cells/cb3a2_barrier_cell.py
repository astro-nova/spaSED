# === CB3a-2 (AGN host, beta = 1; GPU ~1 min): are the forward and backward conditional modes distinct basins? ===
# Plan CB3a (design todo/collective_block_design.md). The route run (cb3a_agn_route.pkl) flagged a fold signature at 7 of 9
# checkpoints, but every solve stopped on float32's relative-reduction test (the gain per step below evaluation noise,
# not a proven mode), the forward branch is higher at EVERY checkpoint (+5 to +27 nats, also at H's own b), and the
# separations are in bulk-sd units while the slow axes have conditional variances of 50-100. So the signature does not
# yet separate a fold from incomplete convergence along flat or ill-conditioned directions.
# Tests per checkpoint (both modes share b, so the straight segment between them stays in the fixed-b subspace):
#   1. ln pi along z(s) = (1 - s) z_backward + s z_forward, s in [-0.2, 1.2]: the largest dip below the lower endpoint
#      inside [0, 1]; the separation in the segment's own curvature units (quadratic fits at each end); b drift.
#   2. restarts (fresh L-BFGS memory) from the backward mode and from the midpoint: ln pi reached and the distance to each
#      branch.
# Reading (pre-stated, per checkpoint):
#   - dip > DIP_NAT nats below the lower endpoint -> separate basins along this path (consistent with a fold; a straight
#     path does not prove two modes);
#   - ln pi rising (no dip > 0.1 nat) from backward to forward, or the backward restart climbing most of the gap -> the
#     backward point is not a mode: a convergence artefact, not a fold;
#   - otherwise ambiguous.
# Run AFTER the CB3a cell in the same session (uses lp, vg, parts, P_N, b_fn, b_at, solve, SD_Z, CHECK); it reads the
# modes from cb3a_agn_route.pkl. Saves cb3a2_agn_barrier.pkl.
import pickle, numpy as np, jax, jax.numpy as jnp
from tqdm.auto import tqdm

assert TAG == "agn"
for _v in ("lp", "fwd0", "vg", "parts", "P_N", "b_fn", "b_at", "solve", "SD_Z", "CHECK"):
    assert _v in globals(), f"run the CB3a cell first in this session ({_v} missing)"
N_SEG, DIP_NAT, BATCH7 = 41, 1.0, 8
OUT7 = "cb3a2_agn_barrier.pkl"
with open("cb3a_agn_route.pkl", "rb") as f:
    R6 = pickle.load(f)
MZ = R6["modes_z"]
lnp_b = jax.jit(jax.vmap(lambda z: sum(lp.log_prior_and_likelihood(fwd0(z)))))


def lnp_many(Zs):
    out = []
    for i in range(0, len(Zs), BATCH7):
        blk = Zs[i:i + BATCH7]
        k = len(blk)
        if k < BATCH7:
            blk = np.concatenate([blk, np.repeat(blk[-1:], BATCH7 - k, axis=0)])
        out.append(np.asarray(lnp_b(jnp.asarray(blk, jnp.float32)), float)[:k])
    return np.concatenate(out)


def own_units(s, f, end):
    """Separation in the segment's own curvature units from a quadratic fit near one end (s = 0 or 1)."""
    m = np.abs(s - end) <= 0.2
    c2 = np.polyfit(s[m] - end, f[m], 2)[0]
    return float(np.sqrt(max(-2 * c2, 0.0)))          # f ~ -0.5 (s/sd_s)^2 -> sd_s = 1/sqrt(-2 c2); 1 / sd_s


s = np.linspace(-0.2, 1.2, N_SEG)
res7 = {"settings": dict(N_SEG=N_SEG, DIP_NAT=DIP_NAT), "checks": []}
print(f"fold threshold of the route run {R6.get('fold_threshold')}; convergence floors {R6.get('floor')}")
for c in tqdm(CHECK, desc="checkpoints"):
    zf, zb = MZ["forward"].get(round(c, 6)), MZ["backward"].get(round(c, 6))
    if zf is None or zb is None:
        continue
    zf, zb = np.asarray(zf, float), np.asarray(zb, float)
    seg = (1 - s)[:, None] * zb[None] + s[:, None] * zf[None]
    f = lnp_many(seg)
    inside = (s >= 0) & (s <= 1)
    f0, f1 = f[np.argmin(np.abs(s))], f[np.argmin(np.abs(s - 1))]
    dip = float(min(f0, f1) - f[inside].min())
    rising = bool(np.all(np.diff(f[inside]) > -0.1))
    drift = float(max(np.max(np.abs(b_fn(seg[N_SEG // 2]) - b_fn(zf))), np.max(np.abs(b_fn(zb) - b_fn(zf)))))
    sep_bulk = float(np.linalg.norm(zf - zb) / SD_Z)
    own_f, own_b = own_units(s, f, 1.0), own_units(s, f, 0.0)
    bt = b_at(c)
    rb = solve(zb, bt, f"t = {c:.2f}: restart from backward")
    rm = solve(0.5 * (zb + zf), bt, f"t = {c:.2f}: restart from midpoint")
    d = lambda z, w: float(np.linalg.norm(z - w) / SD_Z)
    row = dict(t=c, dlnp=f1 - f0, dip=dip, rising=rising, sep_bulk=sep_bulk, own_at_forward=own_f, own_at_backward=own_b,
               drift=drift, restart_backward=dict(lnp=rb["lnp"], to_f=d(rb["z"], zf), to_b=d(rb["z"], zb)),
               restart_mid=dict(lnp=rm["lnp"], to_f=d(rm["z"], zf), to_b=d(rm["z"], zb)))
    lnp_f, lnp_b0 = float(f1), float(f0)
    frac = (rb["lnp"] - lnp_b0) / max(lnp_f - lnp_b0, 1e-9)
    verdict = ("separate basins on this path" if dip > DIP_NAT else
               "backward not a mode (convergence artefact)" if (rising and dip <= 0.1) or frac > 0.5 else "ambiguous")
    row.update(restart_backward_fraction=float(frac), verdict=verdict)
    res7["checks"].append(row)
    print(f"   t = {c:.2f}: ln pi forward - backward {f1 - f0:+.2f}; dip below the lower end {dip:.2f} nat; "
          f"monotone rise {rising}; separation {sep_bulk:.1f} bulk sd = {own_f:.1f} / {own_b:.1f} own sd (forward / "
          f"backward end); b drift {drift:.1e}\n"
          f"            restart from backward: climbs {frac:.2f} of the gap, then {row['restart_backward']['to_f']:.1f} "
          f"sd from forward / {row['restart_backward']['to_b']:.1f} from backward; from the midpoint: ln pi - forward "
          f"{rm['lnp'] - lnp_f:+.2f}, {row['restart_mid']['to_f']:.1f} / {row['restart_mid']['to_b']:.1f} sd "
          f"-> {verdict}")
v = [r["verdict"] for r in res7["checks"]]
print(f"\n=== reading (pre-stated, per checkpoint) ===\n   separate basins {v.count('separate basins on this path')}, "
      f"convergence artefact {v.count('backward not a mode (convergence artefact)')}, ambiguous {v.count('ambiguous')} "
      f"of {len(v)}")
with open(OUT7, "wb") as f_:
    pickle.dump(res7, f_)
print(f"saved {OUT7}")
