# === A3d: is the bottleneck a two-state (first-order-like) transition in a galaxy-wide level? (CPU, numpy) ===
# A3a: at beta ~0.004-0.03 the origin memory lies along one galaxy-wide direction (the AGN host: dust2
# in every region) and does not decay within 160+ sweeps in the band. Two readings:
#   (a) two coexisting states of that level (bimodal at fixed beta, weights shifting with beta, few
#       transitions): a first-order-like transition, which local-update allocation cannot fix;
#   (b) one state that diffuses slowly (unimodal, shifted by origin).
# Order parameter: the band's memory direction from a3a (projected standardized summaries), and the
# raw mean of the summaries that lead it. Per slot across the band: a 1- vs 2-component Gaussian fit
# (BIC), component means / weights / separation, origin composition per component, the V gap
# between components (latent "heat"), and state switches along replica paths.
import pickle, numpy as np

PILOT = f"pt_pilot_{TAG}.pkl"
BURN, PAD = 0.2, 4                                        # extra slots on each side of the band
with open(PILOT, "rb") as f:
    res = pickle.load(f)
with open(f"a3a_{TAG}.pkl", "rb") as f:
    a3a = pickle.load(f)
betas = np.asarray(res["betas"], float)
N = len(betas)
ID = np.asarray(res["identity"])
V = np.asarray(res["V"], float)
n_sw = len(ID)
T0 = int(BURN * n_sw)
S_all = np.asarray(res["summaries"], float)
sw_all = np.asarray(res["summary_sweeps"], int)
keep = sw_all >= T0
S, sw = S_all[keep], sw_all[keep]
names = list(res["summary_names"])
last = np.full(N, -1)
LAB = np.empty_like(ID)
for t in range(n_sw):
    last[ID[t, 0]] = 0
    last[ID[t, -1]] = 1
    LAB[t] = last[ID[t]]
L = LAB[sw]

a, b = a3a["bands"][0]                                    # the main band (lowest beta)
lo, hi = max(1, a - PAD), min(N - 1, b + PAD)
slots = np.arange(lo, hi + 1)
mu, sd = S.mean(0), np.maximum(S.std(0), 1e-12)
Z = (S - mu) / sd
# memory direction pooled over the band (as a3a), and the summaries leading it
g0 = np.concatenate([Z[L[:, k] == 0, k] for k in range(a, b + 1)])
g1 = np.concatenate([Z[L[:, k] == 1, k] for k in range(a, b + 1)])
d = g0.mean(0) - g1.mean(0)
d /= np.linalg.norm(d)
lead = np.argsort(-np.abs(d))[:3]
print(f"band slots {a}-{b} (beta {betas[a]:.3g}-{betas[b]:.3g}), shown with {PAD} slots either side; "
      f"order parameter: projection on the memory direction (" + ", ".join(
          f"{names[i]} {d[i]:+.2f}" for i in lead) + f"); raw: mean of {', '.join(names[i] for i in lead)}")

def gmm2(x, iters=200):
    """1D two-component Gaussian mixture by EM; returns (w, m, s, loglik2, loglik1)."""
    x = np.asarray(x, float)
    n = len(x)
    ll1 = -0.5 * n * (np.log(2 * np.pi * x.var()) + 1)
    m = np.quantile(x, [0.25, 0.75])
    s = np.full(2, x.std() / 2 + 1e-9)
    w = np.array([0.5, 0.5])
    for _ in range(iters):
        lp = np.log(w) - np.log(s) - 0.5 * ((x[:, None] - m) / s) ** 2
        lse = np.logaddexp(lp[:, 0], lp[:, 1])
        r = np.exp(lp - lse[:, None])
        nk = r.sum(0) + 1e-12
        w = nk / n
        m = (r * x[:, None]).sum(0) / nk
        s = np.sqrt((r * (x[:, None] - m) ** 2).sum(0) / nk) + 1e-9
    ll2 = np.sum(lse) - 0.5 * n * np.log(2 * np.pi)
    o = np.argsort(m)
    return w[o], m[o], s[o], ll2, ll1, r[:, o]

raw_idx = lead
print(f"\n{'slot':>4} {'beta':>8} {'n':>4} {'dBIC':>7} {'w_low':>6} {'sep/sd':>7} {'low: ref-origin':>15} "
      f"{'high: ref-origin':>16} {'V gap':>8} {'raw low/high':>14}")
state = np.full((len(sw), N), -1)
for k in slots:
    x = Z[:, k] @ d
    w, m, s, ll2, ll1, r = gmm2(x)
    dbic = 2 * (ll2 - ll1) - 3 * np.log(len(x))           # > 10: strong evidence for two components
    sep = (m[1] - m[0]) / np.sqrt(0.5 * (s[0] ** 2 + s[1] ** 2))
    cls = r.argmax(1)
    state[:, k] = cls
    lab = L[:, k]
    frac = [np.mean(lab[(cls == c) & (lab >= 0)] == 0) if np.any((cls == c) & (lab >= 0)) else np.nan
            for c in (0, 1)]
    Vk = V[sw, k]
    vgap = Vk[cls == 1].mean() - Vk[cls == 0].mean() if np.all(np.bincount(cls, minlength=2) > 2) else np.nan
    raw = S[:, k][:, raw_idx].mean(1)
    rl = raw[cls == 0].mean() if np.any(cls == 0) else np.nan
    rh = raw[cls == 1].mean() if np.any(cls == 1) else np.nan
    flag = " *" if a <= k <= b else ""
    print(f"{k:4d} {betas[k]:8.3g} {len(x):4d} {dbic:7.1f} {w[0]:6.2f} {sep:7.2f} {frac[0]:15.2f} "
          f"{frac[1]:16.2f} {vgap:8.1f} {rl:6.2f}/{rh:5.2f}{flag}")

# switches of the two-state label along replica paths inside the band (records every few sweeps)
sw_rate = []
for r_id in range(N):
    seq = []
    for i, t in enumerate(sw):
        k = int(np.flatnonzero(ID[t] == r_id)[0])
        if a <= k <= b:
            seq.append((t, state[i, k]))
    if len(seq) > 1:
        tt, ss = np.array(seq).T
        cont = np.diff(tt) <= 2 * int(np.median(np.diff(sw)))   # consecutive records in the band
        sw_rate.append((np.sum((np.diff(ss) != 0) & cont), np.sum(np.diff(tt)[cont])))
if sw_rate:
    nsw, nt = np.sum(sw_rate, axis=0)
    print(f"\nstate switches inside the band along replica paths: {nsw} in {nt} replica-sweeps "
          f"({nt / max(nsw, 1):.0f} sweeps per switch; record spacing {int(np.median(np.diff(sw)))} sweeps)")
print("\nreading: dBIC > 10 with sep/sd > 2 and component weights moving with beta across the band, "
      "few switches, and components that sort by origin -> two coexisting states (first-order-like); "
      "dBIC small or sep/sd < 2 with a shifted mean -> one slowly diffusing state")
