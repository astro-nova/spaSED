# === N1: NRST against NRPT, barrier and budget from the pilot records (CPU, numpy only; after N2) ===
# Per-slot barriers from settled V (no Gaussian assumption): lambda_PT = 1/2 E|V - V'|,
# lambda_ST = 1/2 E|V - E V|. Finite-edge acceptances from the stored V: NRPT swaps between
# independent slot states; NRST level moves with N2's weights (BAR; bootstrap profiles = noise;
# each time half's profile = noise plus bias). Index processes simulated with idealized local moves
# (independent per-edge acceptance, the L2 yardstick) at equal wall time.
# Cost per sweep, from the measured s/sweep at the pilot's N and the recorded leapfrog counts:
#   lin: proportional to the chains' summed leapfrog steps (no lockstep waste);
#   bat: lockstep batches of B run one after another, each costing its slowest lane.
import os
os.environ["JAX_PLATFORMS"] = "cpu"
import pickle, numpy as np

assert TAG in ("agn", "tng")                    # TAG from the notebook
PILOT = f"pt_pilot_{TAG}.pkl"
PROD_H = 6.0
M_LIST = (8, 16, 32)
THIN = (1, 2, 3)
N_SEEDS = 8
BURN = 0.2
rng = np.random.default_rng(1)

with open(PILOT, "rb") as f:
    base = pickle.load(f)
with open(f"n2_{TAG}.pkl", "rb") as f:
    n2 = pickle.load(f)
betas = np.asarray(base["betas"], float)
N = len(betas)
assert np.allclose(n2["betas"], betas)
V_all = np.asarray(base["V"], float)
T0 = int(BURN * len(V_all))
V = V_all[T0:]
F_bar = n2["profile"]
F_boot = n2["boot"][max(n2["boot"])]
F_half = n2["halves"]
# measured s/sweep at the pilot's N: its own production (after burn-in), at its revision
S_PER_SWEEP = float(np.median(np.asarray(base["seconds"], float)[int(BURN * len(base["seconds"])):]))
print(f"pilot production: median {S_PER_SWEEP:.2f} s/sweep (revision {base['settings'].get('driver_revision')})")

# ---- per-slot barriers (the continuum ratio; finite edges are in the table's "sum rej") ----
def half_mean_abs_pair(x):
    x = np.sort(x[np.isfinite(x)])
    n = len(x)
    return np.sum(x * (2 * np.arange(n) - n + 1)) / (n * (n - 1))

lam_pt = np.array([half_mean_abs_pair(V[:, k]) for k in range(N)])
lam_st = np.array([0.5 * np.mean(np.abs(V[np.isfinite(V[:, k]), k] - V[np.isfinite(V[:, k]), k].mean()))
                   for k in range(N)])
r = lam_st / np.where(lam_pt > 0, lam_pt, np.nan)
print(f"{TAG}: lambda_ST / lambda_PT per slot: median {np.nanmedian(r):.2f}, range "
      f"{np.nanmin(r):.2f}-{np.nanmax(r):.2f} (Gaussian V: 0.71)")

def levels(m):
    return np.unique(np.r_[np.arange(0, N, m), N - 1])

def pt_accept(Lv, n_pair=600):
    acc = []
    for a, b in zip(Lv[:-1], Lv[1:]):
        va = V[rng.choice(len(V), min(len(V), n_pair), replace=False), a]
        vb = V[rng.choice(len(V), min(len(V), n_pair), replace=False), b]
        acc.append(np.mean(np.exp(np.minimum(0.0, (betas[b] - betas[a]) * (va[:, None] - vb[None, :])))))
    return np.array(acc)

def st_accept(Lv, F):
    up, dn = [], []
    for a, b in zip(Lv[:-1], Lv[1:]):
        db, dF = betas[b] - betas[a], F[b] - F[a]
        up.append(np.mean(np.exp(np.minimum(0.0, db * V[:, a] - dF))))
        dn.append(np.mean(np.exp(np.minimum(0.0, dF - db * V[:, b]))))
    return np.array(up), np.array(dn)

acc_check = pt_accept(levels(1))
print(f"check: NRPT acceptance from independent slot states vs the pilot's swap record, "
      f"max |difference| {np.nanmax(np.abs(acc_check - (1 - np.asarray(base['rejection'])))):.3f}")

# ---- cost per sweep ----
grp = list(base.get("groups") or [])
P_vals = [g[1] for sw in grp[T0:] for g in (sw or []) if len(g) > 1]
B = int(np.median(P_vals)) if P_vals else 16
nl = np.asarray(base["n_leapfrog"], float)[T0:][::10] if "n_leapfrog" in base else None
if nl is not None and nl.ndim != 2:
    nl = None
slots = np.arange(1, N)                          # slot 0 draws exactly (no leapfrog)

def work(row, lv):                               # (summed leapfrog, summed batch maxima)
    x = np.nan_to_num(row[lv])
    return x.sum(), sum(x[i:i + B].max() for i in range(0, len(x), B))

if nl is not None:
    ref_lin, ref_bat = np.mean([work(rw, slots) for rw in nl], axis=0)
def costs(n_chain, lv_fn):
    """s/sweep for n_chain chains at levels lv_fn() (redrawn per recorded sweep)."""
    if nl is None:                               # no per-slot leapfrog record: counts only
        return {"lin": S_PER_SWEEP * n_chain / N,
                "bat": S_PER_SWEEP * np.ceil(n_chain / B) / np.ceil(N / B)}
    w = np.mean([work(rw, lv_fn()) for rw in nl], axis=0)
    return {"lin": S_PER_SWEEP * w[0] / ref_lin, "bat": S_PER_SWEEP * w[1] / ref_bat}

def sim_pt(acc, n_sweeps):
    n, S = len(acc) + 1, N_SEEDS
    ident = np.tile(np.arange(n), (S, 1))
    last = np.full((S, n), -1)
    rows = np.arange(S)
    tours = [[] for _ in range(S)]
    for t in range(n_sweeps):
        p = np.arange(t % 2, n - 1, 2)
        a = rng.uniform(size=(S, len(p))) < acc[p]
        x, y = ident[:, p].copy(), ident[:, p + 1].copy()
        ident[:, p], ident[:, p + 1] = np.where(a, y, x), np.where(a, x, y)
        last[rows, ident[:, 0]] = 0
        is_tour = last[rows, ident[:, -1]] == 0
        last[rows, ident[:, -1]] = 1
        for s in np.flatnonzero(is_tour):
            tours[s].append(t)
    return tours, 1.0                            # one state per sweep at beta = 1

def sim_st(up, dn, M, n_sweeps):                 # up, dn: (S, n - 1)
    S, n = up.shape[0], up.shape[1] + 1
    lev = np.tile(np.round(np.linspace(0, n - 1, M)).astype(int), (S, 1))
    dirn = np.where(rng.uniform(size=(S, M)) < 0.5, 1, -1)
    last = np.full((S, M), -1)
    rows = np.arange(S)[:, None]
    tours = [[] for _ in range(S)]
    top = 0.0
    for t in range(n_sweeps):
        prop = lev + dirn
        edge = np.clip(np.where(dirn > 0, lev, lev - 1), 0, n - 2)
        p = np.where(dirn > 0, up[rows, edge], dn[rows, edge])
        acc = (prop >= 0) & (prop <= n - 1) & (rng.uniform(size=(S, M)) < p)
        lev = np.where(acc, prop, lev)
        dirn = np.where(acc, dirn, -dirn)
        last = np.where(lev == 0, 0, last)
        at_top = lev == n - 1
        is_tour = at_top & (last == 0)
        for s in np.flatnonzero(is_tour.any(1)):
            tours[s] += [t] * int(is_tour[s].sum())
        last = np.where(at_top, 1, last)
        top += at_top.sum() / S
    return tours, top / n_sweeps                 # mean chains at beta = 1 per sweep

def summarize(tours, top, cost):
    nb = int(PROD_H * 3600 / cost)
    cnt = [int(np.sum(np.asarray(tr) < nb)) for tr in tours]
    def t_k(k):
        v = [sorted(tr)[k - 1] * cost / 3600 if len(tr) >= k and sorted(tr)[k - 1] < nb else np.inf
             for tr in tours]
        return np.median(v)
    return {"tours": np.median(cnt), "tours_10": np.quantile(cnt, 0.1),
            "t1": t_k(1), "t10": t_k(10), "b1_per_h": top * 3600 / cost}

rows_out = []
for m in THIN:
    Lv = levels(m)
    n = len(Lv)
    acc = pt_accept(Lv)
    c = costs(n, lambda: Lv[Lv > 0])
    tours, top = sim_pt(acc, int(PROD_H * 3600 / min(c.values())))
    for cm, cv in c.items():
        rows_out.append(("NRPT", m, n, n, "-", cm, cv, float(np.sum(1 - acc)), summarize(tours, top, cv)))
    for M in M_LIST:
        # NRST chains sit at uniformly random levels (uniform occupancy), mixed within a batch
        c = costs(M, lambda: np.sort(rng.choice(Lv, M, replace=M > n)))
        n_sw = int(PROD_H * 3600 / min(c.values()))
        for wname in ("BAR", "boot", "halves"):
            if wname == "BAR":
                u, d = st_accept(Lv, F_bar)
                U, D = np.tile(u, (N_SEEDS, 1)), np.tile(d, (N_SEEDS, 1))
            else:
                if wname == "boot":                  # within-run noise
                    pick = rng.choice(len(F_boot), N_SEEDS, replace=False)
                    UD = [st_accept(Lv, F_boot[i]) for i in pick]
                else:                                # one half's weights (noise plus bias)
                    UD = [st_accept(Lv, F_half[s % 2]) for s in range(N_SEEDS)]
                U, D = np.array([x[0] for x in UD]), np.array([x[1] for x in UD])
            tours, top = sim_st(U, D, M, n_sw)
            for cm, cv in c.items():
                rows_out.append(("NRST", m, n, M, wname, cm, cv,
                                 float(np.mean(np.sum(1 - U, 1) + np.sum(1 - D, 1)) / 2),
                                 summarize(tours, top, cv)))
    print(f"thinning {m} done", flush=True)

print(f"\n{TAG}, {PROD_H:g} h production, idealized local moves, median over {N_SEEDS} seeds; "
      f"lockstep batch {B}; sum rej for NRST = mean of up and down")
print(f"{'driver':6} {'thin':>4} {'levels':>6} {'chains':>6} {'weights':>7} {'cost':>4} {'s/sweep':>7} "
      f"{'sum rej':>7} {'tours':>6} {'10%':>5} {'1st tour h':>10} {'10th h':>7} {'beta=1/h':>8}")
for drv, m, n, M, w, cm, cv, srej, s in rows_out:
    print(f"{drv:6} {m:4d} {n:6d} {M:6d} {w:>7} {cm:>4} {cv:7.2f} {srej:7.1f} {s['tours']:6.0f} "
          f"{s['tours_10']:5.0f} {s['t1']:10.2f} {s['t10']:7.2f} {s['b1_per_h']:8.0f}")
with open(f"n1_{TAG}.pkl", "wb") as f:
    pickle.dump({"lam_pt": lam_pt, "lam_st": lam_st, "rows": rows_out, "batch": B, "prod_h": PROD_H}, f)
print(f"saved n1_{TAG}.pkl")
