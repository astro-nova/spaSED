# === A3a: bottleneck dwell and memory decay under the pilot's dynamics (CPU, numpy only, minutes) ===
# Would concentrating local updates where origin memory persists pay? From the pilot's production
# records:
#   1. memory bands: slots whose summaries differ by >= MEM_MIN slot sd between replicas whose last
#      end was the reference and those whose last end was beta = 1 (contiguous runs, padded 1 slot);
#   2. dwell: per band, sweeps a replica spends per passage (enter -> leave the band);
#   3. memory decay: the origin difference (projected on the band's memory direction, fitted on even
#      sweeps, measured on odd ones) against sweeps since the replica entered the band -> tau_dyn;
#   4. P1: f_up per slot (fraction of labelled replicas whose last end was the reference), with
#      block-bootstrap errors;
#   5. the extra local work per band needed for memory to relax within one passage, f = tau_dyn /
#      passage, and its cost under lockstep batches (lin: by slot share; bat: by batches touched).
import pickle, numpy as np

PILOT = f"pt_pilot_{TAG}.pkl"
BURN, MEM_MIN, MIN_N, BLOCK = 0.2, 0.7, 10, 100   # MEM_MIN above the max-over-summaries noise
AGE_BINS = (0, 5, 10, 20, 40, 80, 160, 10 ** 9)
rng = np.random.default_rng(0)
with open(PILOT, "rb") as f:
    res = pickle.load(f)
betas = np.asarray(res["betas"], float)
N = len(betas)
ID = np.asarray(res["identity"])                          # (n, N): replica at each slot
n_sw = len(ID)
T0 = int(BURN * n_sw)
S_all = np.asarray(res["summaries"], float)              # (n_tr, N, n_s), every trace_every sweeps
sw_all = np.asarray(res["summary_sweeps"], int)
names = list(res["summary_names"])
B = int(res["settings"].get("batch_size", 32))
s_sweep = float(np.median(np.asarray(res["seconds"], float)[T0:]))
print(f"{PILOT}: {N} slots, {n_sw} production sweeps ({T0} burn-in), summaries every "
      f"{int(np.median(np.diff(sw_all)))} sweeps, {s_sweep:.2f} s/sweep, batch {B}")

# labels: last end per replica (0 reference, 1 beta = 1, -1 none), slot of each replica
last = np.full(N, -1)
LAB = np.empty_like(ID)
SLOT = np.empty_like(ID)                                  # (n, replica) -> slot
for t in range(n_sw):
    last[ID[t, 0]] = 0
    last[ID[t, -1]] = 1
    LAB[t] = last[ID[t]]
    SLOT[t, ID[t]] = np.arange(N)

keep = sw_all >= T0
S, sw = S_all[keep], sw_all[keep]
L = LAB[sw]                                               # (n_tr, N) labels per slot
mu, sd = S.mean(0), np.maximum(S.std(0), 1e-12)
Z = (S - mu) / sd                                         # per slot standardized summaries

# 1. memory per slot and bands
mem = np.zeros(N)
for k in range(1, N):
    g0, g1 = L[:, k] == 0, L[:, k] == 1
    if g0.sum() >= MIN_N and g1.sum() >= MIN_N:
        mem[k] = np.max(np.abs(Z[g0, k].mean(0) - Z[g1, k].mean(0)))
hot = mem >= MEM_MIN
bands, k = [], 1
while k < N:
    if hot[k]:
        j = k
        while j + 1 < N and hot[j + 1]:
            j += 1
        bands.append((max(1, k - 1), min(N - 1, j + 1)))
        k = j + 1
    k += 1
merged = []                                              # merge bands that touch after padding
for a, b in bands:
    if merged and a <= merged[-1][1] + 1:
        merged[-1] = (merged[-1][0], b)
    else:
        merged.append((a, b))
dec = np.floor(np.log10(np.maximum(betas, 1e-12)))
print("origin memory per slot (max over summaries, slot sd), median / max per beta decade: "
      + ", ".join(f"1e{int(x)}: {np.median(mem[1:][dec[1:] == x]):.2f} / {mem[1:][dec[1:] == x].max():.2f}"
                  for x in np.unique(dec[1:])))
print(f"memory >= {MEM_MIN} slot sd at {hot.sum()} slots; bands: "
      + ", ".join(f"slots {a}-{b} (beta {betas[a]:.3g}-{betas[b]:.3g})" for a, b in merged))

rows = []
for a, b in merged:
    inband = (SLOT >= a) & (SLOT <= b)                    # (n, replica)
    # 2. passages
    lengths = []
    age = np.full(SLOT.shape, -1)
    for r in range(N):
        x = inband[:, r]
        t = 0
        while t < n_sw:
            if x[t]:
                u = t
                while u + 1 < n_sw and x[u + 1]:
                    u += 1
                age[t:u + 1, r] = np.arange(u - t + 1)
                if t >= T0 and u < n_sw - 1:              # complete passages after burn-in
                    lengths.append(u - t + 1)
                t = u + 1
            else:
                t += 1
    lengths = np.asarray(lengths)
    # 3. memory decay vs sweeps since entering the band (split: direction on even records)
    slots = np.arange(a, b + 1)
    even = (np.arange(len(sw)) % 2) == 0
    zs, labs, ages = [], [], []
    for kk in slots:
        reps = ID[sw, kk]
        zs.append(Z[:, kk])
        labs.append(L[:, kk])
        ages.append(age[sw, reps])
    zs, labs, ages = np.stack(zs, 1), np.stack(labs, 1), np.stack(ages, 1)  # (n_tr, n_slot, ...)
    ev0, ev1 = (labs == 0) & even[:, None], (labs == 1) & even[:, None]
    d = zs[ev0].mean(0) - zs[ev1].mean(0)
    d = d / max(np.linalg.norm(d), 1e-12)
    m = zs @ d                                            # (n_tr, n_slot) projected coordinate
    odd = ~even[:, None]
    decay = []
    for lo, hi in zip(AGE_BINS[:-1], AGE_BINS[1:]):
        sel = odd & (ages >= lo) & (ages < hi)
        a0, a1 = m[sel & (labs == 0)], m[sel & (labs == 1)]
        if len(a0) >= MIN_N and len(a1) >= MIN_N:
            decay.append((lo, hi, a0.mean() - a1.mean(), len(a0) + len(a1)))
    dd = np.array([(0.5 * (lo + min(hi, 2 * lo + 10)), x) for lo, hi, x, _ in decay if x > 0])
    tau = np.nan
    if len(dd) >= 3:
        slope = np.polyfit(dd[:, 0], np.log(dd[:, 1]), 1)[0]
        tau = -1.0 / slope if slope < 0 else np.inf
    top = np.argsort(-np.abs(d))[:3]
    print(f"\nband slots {a}-{b} (beta {betas[a]:.3g}-{betas[b]:.3g}), {b - a + 1} slots; memory "
          f"direction led by " + ", ".join(f"{names[i]} {d[i]:+.2f}" for i in top))
    if len(lengths):
        print(f"   passages: {len(lengths)}, sweeps per passage median {np.median(lengths):.0f}, mean "
              f"{lengths.mean():.0f}, 90% {np.quantile(lengths, 0.9):.0f}")
    print("   origin difference (projected, odd records) by sweeps since entering the band: "
          + ", ".join(f"[{lo},{hi if hi < 10 ** 8 else 'inf'}) {x:+.2f} (n {n})" for lo, hi, x, n in decay))
    print(f"   decay time under the pilot's dynamics: tau_dyn ~ {tau:.0f} sweeps")
    if len(lengths) and np.isfinite(tau):
        f_need = tau / np.median(lengths)
        share = (b - a + 1) / (N - 1)
        n_batches = int(np.ceil((N - 1) / B))
        touched = len(np.unique((slots - 1) // B))
        print(f"   memory relaxes within one passage with ~{f_need:.1f}x the local work at these slots; "
              f"extra cost ~{max(f_need - 1, 0) * share:.2f}x of a sweep (lin, slot share {share:.2f}) or "
              f"~{max(f_need - 1, 0) * touched / n_batches:.2f}x (bat, {touched} of {n_batches} batches)")
        rows.append((a, b, np.median(lengths), tau, f_need))

# 4. P1: f_up per slot with block-bootstrap errors
Lp = LAB[T0:]
lab_ok = Lp >= 0
fup = np.where(lab_ok.sum(0) > 0, (Lp == 0).sum(0) / np.maximum(lab_ok.sum(0), 1), np.nan)
nb = len(Lp) // BLOCK
boots = []
for _ in range(200):
    idx = (rng.integers(0, len(Lp) - BLOCK, nb)[:, None] + np.arange(BLOCK)).ravel()
    lb = Lp[idx]
    ok = lb >= 0
    boots.append(np.where(ok.sum(0) > 0, (lb == 0).sum(0) / np.maximum(ok.sum(0), 1), np.nan))
fsd = np.nanstd(np.asarray(boots), axis=0)
grad = np.abs(np.diff(fup))
kmax = np.argsort(-np.nan_to_num(grad))[:5]
print(f"\nP1 f_up (fraction of labelled replicas whose last end was the reference): slot 1 "
      f"{fup[1]:.2f}, beta = 1 {fup[-1]:.2f}; steepest drops between slots "
      + ", ".join(f"{k}-{k + 1} (beta {betas[k]:.3g}) {fup[k] - fup[k + 1]:+.2f}" for k in kmax)
      + f"; block-bootstrap sd median {np.nanmedian(fsd):.2f}")
with open(f"a3a_{TAG}.pkl", "wb") as f:
    pickle.dump({"betas": betas, "memory": mem, "bands": merged, "rows": rows, "f_up": fup,
                 "f_up_sd": fsd}, f)
print(f"saved a3a_{TAG}.pkl")
