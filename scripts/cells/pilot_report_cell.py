# === Pilot report from the saved file (CPU only, minutes; any kernel, no GPU job) ===
# pt_report, plus: where the ladder's rejection sits, tours against ideal swaps (the L1/L2
# yardstick: the same ladder with independent swaps), origin memory per slot (replicas whose last
# end was the reference vs beta = 1), and the beta = 1 ESS by the ratio estimator N3 uses.
import os, pickle, numpy as np
import spased.fitting.jax_pt as jpt
from spased.fitting.jax_st import ratio_ess

PILOT = f"pt_pilot_{TAG}.pkl"
BURN = 0.2
rng = np.random.default_rng(0)
with open(PILOT, "rb") as f:
    res = pickle.load(f)
s = res["settings"]
print(f"{PILOT}: revision {s.get('driver_revision')}, kernel {s.get('local_kernel')}, metric "
      f"{s.get('metric')}, batch {s.get('batch_size')}, phase {res['state']['phase']}"
      + (", ladder capped" if res.get("ladder_capped") else ""))
for ref_file in (f"ref_{TAG}.pkl", f"ref_{TAG}_native.pkl"):
    if os.path.exists(ref_file):
        with open(ref_file, "rb") as f:
            ref = pickle.load(f)
        print(f"{ref_file}: {ref.get('n_distinct')} distinct optima, lnP "
              f"{np.round(ref.get('optima_lnp', []), 1).tolist()}; reference lnP {ref.get('lnp_ref', np.nan):.1f}")
        break
jpt.pt_report(res)

betas = np.asarray(res["betas"], float)
N = len(betas)
rej = np.asarray(res["rejection"], float)
V = np.asarray(res["V"], float)
ID = np.asarray(res["identity"])
T0 = int(BURN * len(V))
print(f"\nladder: {N} replicas, beta_1 {betas[1]:.3g}; Lambda {np.nansum(rej):.1f}, by beta decade:")
dec = np.floor(np.log10(np.maximum(betas[:-1], 1e-12)))
for d in np.unique(dec[1:]):
    m = dec == d
    print(f"   beta 1e{int(d)}-1e{int(d) + 1}: {m.sum()} pairs, rejection sum {np.nansum(rej[m]):.2f}, "
          f"max {np.nanmax(rej[m]):.2f}")
top = np.argsort(-np.nan_to_num(rej))[:5]
print("   highest pairs: " + ", ".join(f"{betas[k]:.3g}->{betas[k + 1]:.3g} {rej[k]:.2f}" for k in top))

# tours against ideal swaps (independent per-pair acceptance, same ladder and sweep count)
acc = 1.0 - np.nan_to_num(rej, nan=1.0)
n_sw = len(V)
def ideal_tours(seed):
    r = np.random.default_rng(seed)
    ident, last, tours = np.arange(N), np.full(N, -1), 0
    for t in range(n_sw):
        p = np.arange(t % 2, N - 1, 2)
        a = p[r.uniform(size=len(p)) < acc[p]]
        ident[a], ident[a + 1] = ident[a + 1].copy(), ident[a].copy()
        last[ident[0]] = 0
        tours += last[ident[-1]] == 0
        last[ident[-1]] = 1
    return tours
sim = np.array([ideal_tours(i) for i in range(20)])
print(f"\ntours: {res.get('tours')} in {n_sw} sweeps; ideal swaps: median {np.median(sim):.0f} "
      f"[{np.quantile(sim, 0.1):.0f}, {np.quantile(sim, 0.9):.0f}], P(0) {np.mean(sim == 0):.2f}")

# passages per slot (identity changes) against the ideal rate: where the walk slows
moves = (np.diff(ID, axis=0) != 0).mean(axis=0)
dslot = np.floor(np.log10(np.maximum(betas, 1e-12)))
print("   identity changes per sweep by slot (median per beta decade): "
      + ", ".join(f"1e{int(d)}: {np.median(moves[1:][dslot[1:] == d]):.2f}" for d in np.unique(dslot[1:])))

# origin memory: last end reference (0) vs beta = 1 (1), per slot, in slot sd units
last = np.full(N, -1)
LAB = np.empty_like(ID)
for t in range(len(ID)):
    last[ID[t, 0]] = 0
    last[ID[t, -1]] = 1
    LAB[t] = last[ID[t]]
Vb, Lb = V[T0:], LAB[T0:]
mem_V = np.full(N, np.nan)
for k in range(1, N):
    a, b = Vb[Lb[:, k] == 0, k], Vb[Lb[:, k] == 1, k]
    if len(a) >= 20 and len(b) >= 20:
        mem_V[k] = (a.mean() - b.mean()) / max(Vb[:, k].std(), 1e-12)
ok = np.isfinite(mem_V)
print(f"\norigin memory in V (reference-last minus beta=1-last, slot sd): {ok.sum()} slots with both "
      f"groups >= 20 samples" + (f"; largest |memory| {np.nanmax(np.abs(mem_V)):.2f} at beta "
                                 f"{betas[np.nanargmax(np.abs(mem_V))]:.3g}" if ok.any() else ""))
Ssum = np.asarray(res.get("summaries", []), float)
if Ssum.ndim == 3 and len(Ssum):
    sw = np.asarray(res["summary_sweeps"], int)
    keep = sw >= T0
    Ss, Ls = Ssum[keep], LAB[sw[keep]]
    names = list(res["summary_names"])
    rows = []
    for k in range(1, N):
        g0, g1 = Ls[:, k] == 0, Ls[:, k] == 1
        if g0.sum() >= 10 and g1.sum() >= 10:
            sd = np.maximum(Ss[:, k].std(axis=0), 1e-12)
            z = (Ss[g0, k].mean(0) - Ss[g1, k].mean(0)) / sd
            i = int(np.argmax(np.abs(z)))
            rows.append((k, z[i], names[i]))
    rows.sort(key=lambda r: -abs(r[1]))
    print("   in the summaries (largest per slot, slot sd): " + ", ".join(
        f"beta {betas[k]:.3g} {nm} {z:+.2f}" for k, z, nm in rows[:6]) if rows else
          "   in the summaries: no slot with both groups present")

# beta = 1 ESS by the ratio estimator over wall-time blocks (N3's estimator)
sec = np.asarray(res["seconds"], float)[T0:]
S1 = np.asarray(res["top_summaries"], float)[T0:]
t_end = np.cumsum(sec)
print(f"\nbeta = 1 ESS per hour by wall-time blocks ({t_end[-1] / 3600:.2f} h after burn-in):")
for B in (10, 20, 40):
    o = ratio_ess(t_end, np.ones(len(S1)), S1, S1 ** 2, B)
    e = o["ess"] / (t_end[-1] / 3600)
    i = int(np.nanargmin(e))
    print(f"   {B} blocks: min {np.nanmin(e):.1f} ({res['summary_names'][i]}), median {np.nanmedian(e):.1f}")
