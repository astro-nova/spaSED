# === N3a diagnosis: why the level walk is slow and the validation fails (CPU, numpy, < 1 min) ===
# Run after the N3a cell, in the same notebook (uses `res`; else loads the checkpoint st_smoke_{TAG}.pkl).
# Separates three explanations of N3a's slow level walk (7-31 of 89 levels per chain) and failed validation:
#   (W) wrong weights: realized ln(up/down) per edge differs from the prediction at the frozen weights;
#   (R) unrelaxed carried states: realized acceptance below the prediction in BOTH directions, and V at
#       arrival shifted toward the level the chain came from (z < 0 arriving from below, > 0 from above);
#   (N) noise: the implied-occupancy range is within its chain-bootstrap spread (the validation's
#       standard error treats every attempt as independent).
# Predictions use the conversion's replica-exchange samples (pt_V), i.e. relaxed states.
import pickle, numpy as np

assert TAG == "tng"
SRC = f"st_screen_{TAG}.pkl"     # N3b checkpoint; f"st_smoke_{TAG}.pkl" for N3a
with open(SRC, "rb") as f:
    r = pickle.load(f)
print(f"source {SRC}")
betas = np.asarray(r["betas"], float)
K, M = len(betas), int(r["n_chains"])
c = np.asarray(r["c"], float)
pt_V = np.asarray(r["pt_V"], float)
rng = np.random.default_rng(0)

# ---- reconstruct (level before, proposed direction, acceptance prob, moved, phase) for every sweep
lev_prev = np.round(np.arange(M) * (K - 1) / max(M - 1, 1)).astype(int)
dir_prev = np.where(np.arange(M) % 2 == 0, 1, -1)
segs = [(rd["kind"], np.asarray(rd["trace"]["level"]), np.asarray(rd["trace"]["level_p"]),
         np.asarray(rd["trace"]["c"], float)) for rd in r["rounds"]]
n_prod = len(r.get("level", []))
if n_prod:
    segs.append(("production", np.asarray(r["level"]), np.asarray(r["level_p"]),
                 np.repeat(c[None], n_prod, 0)))
L0, D0, P, MV, PH, FR = [], [], [], [], [], []
bad = 0
for ph, (kind, lev_tr, p_tr, c_tr) in enumerate(segs):
    for t in range(len(lev_tr)):
        new = lev_tr[t].astype(int)
        moved = new != lev_prev
        bad += int(np.sum(moved & (np.sign(new - lev_prev) != dir_prev)))
        L0.append(lev_prev.copy()); D0.append(dir_prev.copy()); P.append(p_tr[t].astype(float))
        MV.append(moved); PH.append(ph); FR.append(np.allclose(c_tr[t], c))
        dir_prev = np.where(moved, dir_prev, -dir_prev)
        lev_prev = new
L0, D0, P, MV, PH, FR = map(np.asarray, (L0, D0, P, MV, PH, FR))
n_sw = len(L0)
assert bad == 0, f"direction reconstruction failed at {bad} moves"
if n_prod:
    assert np.array_equal(D0[-n_prod:], np.asarray(r["proposed"])), "production directions disagree"
print(f"{n_sw} sweeps reconstructed ({', '.join(k for k, *_ in segs)}); frozen at the final weights: "
      f"{FR.sum()} sweeps (last validation + production)")

# ---- (W) and (R): realized vs predicted acceptance per edge at the final weights
db = np.diff(betas)
dc = np.diff(c)
with np.errstate(over="ignore", invalid="ignore"):
    up_pred = np.array([np.mean(np.exp(np.minimum(0, db[e] * pt_V[:, e] - dc[e]))) for e in range(K - 1)])
    dn_pred = np.array([np.mean(np.exp(np.minimum(0, dc[e] - db[e] * pt_V[:, e + 1]))) for e in range(K - 1)])


def edge_means(mask_sw, chains=None):
    """per-edge mean acceptance prob up / down and attempt counts over sweeps mask_sw"""
    sel = np.zeros((n_sw, M), bool)
    sel[mask_sw] = True
    if chains is not None:
        cm = np.zeros(M, bool)
        np.add.at(cm, chains, True)
        sel &= cm[None]
    w = np.ones((n_sw, M)) if chains is None else np.zeros((n_sw, M))
    if chains is not None:
        np.add.at(w, (slice(None), chains), 1.0)      # bootstrap multiplicity
    up = sel & (D0 == 1) & (L0 < K - 1)
    dn = sel & (D0 == -1) & (L0 > 0)
    nu, su = np.zeros(K - 1), np.zeros(K - 1)
    nd, sd_ = np.zeros(K - 1), np.zeros(K - 1)
    np.add.at(nu, L0[up], w[up]); np.add.at(su, L0[up], (w * P)[up])
    np.add.at(nd, L0[dn] - 1, w[dn]); np.add.at(sd_, L0[dn] - 1, (w * P)[dn])
    with np.errstate(invalid="ignore", divide="ignore"):
        return su / nu, sd_ / nd, nu, nd


up_r, dn_r, nu, nd = edge_means(FR)
ok = (nu >= 3) & (nd >= 3) & (up_r > 0) & (dn_r > 0)
gm_loss = 0.5 * (np.log(up_r * dn_r) - np.log(up_pred * dn_pred))     # (R): < 0 = both directions lower
w_err = np.log(up_r / dn_r) - np.log(up_pred / dn_pred)               # (W): weight-error part
q = lambda x: np.round(np.quantile(x, [0.1, 0.5, 0.9]), 2).tolist()
print(f"\n(W/R) edges with >= 3 attempts both ways at the final weights: {ok.sum()}/{K - 1}")
print(f"  predicted acceptance (relaxed states) mean up {np.nanmean(up_pred):.2f} / down {np.nanmean(dn_pred):.2f}; "
      f"realized mean up {np.nanmean(up_r[ok]):.2f} / down {np.nanmean(dn_r[ok]):.2f}")
print(f"  ln(realized / predicted) geometric mean of both directions, q10/50/90: {q(gm_loss[ok])}  "
      f"(R: clearly < 0)")
print(f"  ln(up/down) realized minus predicted, q10/50/90: {q(w_err[ok])}; rms {np.sqrt(np.mean(w_err[ok] ** 2)):.2f}  "
      f"(W: a weight error shows as a spread well beyond noise)")
G = 8
grp = np.minimum((np.arange(K - 1) * G) // (K - 1), G - 1)
occ = np.bincount(L0[FR].ravel(), minlength=K) / max(FR.sum() * M, 1) * K    # x uniform, frozen sweeps
print("  by ladder group (hot -> cold): beta range | edges | median GM loss | median ln(up/dn) diff | "
      "occupancy x uniform (min over its levels)")
for g in range(G):
    s = ok & (grp == g)
    e = np.flatnonzero(grp == g)
    lv_g = np.arange(e[0], e[-1] + 2)
    if s.any():
        print(f"    {betas[e[0]]:.2e}-{betas[e[-1] + 1]:.2e} | {s.sum():2d} | {np.median(gm_loss[s]):+.2f} | "
              f"{np.median(w_err[s]):+.2f} | {occ[lv_g].mean():.2f} ({occ[lv_g].min():.2f})")
cum_w = np.concatenate([[0.0], np.cumsum(np.where(ok, w_err, 0.0))])
print(f"  cumulative weight error along the ladder (sum of ln(up/dn) diffs): range {np.ptp(cum_w):.1f} nats "
      f"(max at beta {betas[np.argmax(cum_w)]:.2e}, min at {betas[np.argmin(cum_w)]:.2e}); "
      f"production occupancy minimum {occ.min():.2f} x uniform at beta {betas[np.argmin(occ)]:.2e}")
print("  reading: if the occupancy minimum sits where the cumulative weight error drops, the weights "
      "(fixable) block the walk; if occupancy is near uniform there but GM loss is large, relaxation does")

# ---- (R) carried states: V at the level before the move vs that level's conversion samples (production)
if n_prod:
    Vp = np.asarray(r["V"], float)
    i0 = n_sw - n_prod
    mu_k, sd_k = pt_V.mean(0), pt_V.std(0)
    z, how, since = [], [], []
    arr_t = np.full(M, -1)
    for t in range(1, n_sw):
        arrived = MV[t - 1]
        arr_t = np.where(arrived, t, arr_t)
        if t < i0:
            continue
        k = L0[t]
        m = (k > 0) & (sd_k[k] > 0)
        z.append(np.where(m, (Vp[t - i0] - mu_k[k]) / np.where(m, sd_k[k], 1), np.nan))
        how.append(np.where(arrived, D0[t - 1], 0))          # +1 from below, -1 from above, 0 stayed
        since.append(np.where(arr_t >= 0, t - arr_t + 1, 999))   # 1 = first sweep after arriving
    z, how, since = (np.concatenate(a) for a in (z, how, since))
    print("\n(R) production: V (after local moves) standardized by the level's conversion samples")
    for h, lab in ((1, "arrived from below (hotter)"), (-1, "arrived from above (colder)"),
                   (0, "bounced / stayed")):
        s = (how == h) & np.isfinite(z)
        if s.sum() > 5:
            print(f"  {lab:28s}: n {s.sum():4d}, mean z {np.mean(z[s]):+.2f} +- {np.std(z[s]) / np.sqrt(s.sum()):.2f}, "
                  f"sd {np.std(z[s]):.2f}")
    for lo_, hi_ in ((1, 1), (2, 3), (4, 8), (9, 998)):
        s = (since >= lo_) & (since <= hi_) & np.isfinite(z)
        if s.sum() > 5:
            print(f"  {lo_}-{hi_} sweeps since the last level change: n {s.sum():4d}, mean |z| "
                  f"{np.mean(np.abs(z[s])):.2f} (relaxed ~0.80)")
    print("  reading: relaxed states give mean z ~ 0 in every row; (R) shows as z < 0 from below, > 0 from above")

# ---- level-walk speed: observed vs an ideal lifted walk (independent attempts) on the frozen segment
seg = np.flatnonzero(FR)
if len(seg) > 10:
    t0, T = seg[0], len(seg)
    obs_range = np.ptp(np.vstack([L0[seg], lev_prev]), axis=0)   # lev_prev: level after the last sweep
    obs_rev = np.mean(~MV[seg])

    def sim(pu, pd, reps=300 if T < 1000 else 60):
        rg, rv = [], []
        pu = np.nan_to_num(pu, nan=0.0); pd = np.nan_to_num(pd, nan=0.0)
        for _ in range(reps):
            lv, dr = L0[t0].copy(), D0[t0].copy()
            lo_, hi_ = lv.copy(), lv.copy()
            nrev = 0
            for _t in range(T):
                pr = lv + dr
                valid = (pr >= 0) & (pr < K)
                pacc = np.where(dr == 1, pu[np.clip(lv, 0, K - 2)], pd[np.clip(lv - 1, 0, K - 2)])
                mv = valid & (rng.uniform(size=M) < pacc)
                nrev += np.sum(~mv)
                lv = np.where(mv, pr, lv); dr = np.where(mv, dr, -dr)
                lo_, hi_ = np.minimum(lo_, lv), np.maximum(hi_, lv)
            rg.append(np.median(hi_ - lo_)); rv.append(nrev / (T * M))
        return np.median(rg), np.median(rv)

    rp, vp = sim(up_pred, dn_pred)
    rr, vr = sim(np.where(ok, up_r, up_pred), np.where(ok, dn_r, dn_pred))
    print(f"\nlevel walk over the frozen {T} sweeps: median levels covered per chain / reversal rate")
    print(f"  observed:                                   {np.median(obs_range):5.1f} / {obs_rev:.2f}")
    print(f"  ideal walk, predicted acceptance (relaxed): {rp:5.1f} / {vp:.2f}")
    print(f"  ideal walk, realized mean acceptance:       {rr:5.1f} / {vr:.2f}")
    print("  reading: observed << 'realized' => attempts by a chain are correlated (it keeps meeting the "
          "same rejection); 'realized' << 'predicted' => acceptance itself is lower (R or W)")

# ---- (N) the validation's implied occupancy: its reported SE vs a chain bootstrap
v = r["validation"]
last_val = max(i for i, (k, *_) in enumerate(segs) if k == "validate")
vm = PH == last_val


def implied(up, dn):
    t = np.isfinite(up) & np.isfinite(dn) & (up > 0) & (dn > 0)
    d = np.concatenate([[0.0], np.cumsum(np.where(t, np.log(up / dn), 0.0))])
    return d - (np.log(np.mean(np.exp(d - d.max()))) + d.max())


base = implied(*edge_means(vm)[:2])
boot = np.array([implied(*edge_means(vm, rng.integers(0, M, M))[:2]) for _ in range(300)])
bse = boot.std(0)
rse = np.asarray(v["log_occupancy_se"], float)
print(f"\n(N) last validation, implied log occupancy: range {base.min():+.2f} .. {base.max():+.2f} "
      f"(= {np.exp(base.min()):.2f} - {np.exp(base.max()):.2f} x uniform)")
print(f"  SE as the validation computes it (independent attempts): median {np.median(rse):.2f}, max {rse.max():.2f}")
print(f"  chain-bootstrap SE (16 chains resampled):                median {np.median(bse):.2f}, max {bse.max():.2f}")
out_r = np.sum(np.abs(base) - 2 * rse > np.log(2.0))
out_b = np.sum(np.abs(base) - 2 * bse > np.log(2.0))
print(f"  levels outside [0.5, 2] x uniform beyond 2 SE: {out_r} with the reported SE, {out_b} with the "
      f"bootstrap SE")
# ---- (W) at the weights themselves: the occupancy the frozen weights imply for relaxed states
# (predicted acceptance from the conversion's V samples at the final c) against the realized one.
# Agreement => the occupancy dip is set by the weights (fixable); a realized dip absent from the
# prediction => relaxation. Caveat: pt_V are the pilot's states, which carry origin memory themselves.
def implied_occ(up, dn):
    lo = np.concatenate([[0.0], np.cumsum(np.log(up / dn))])
    return lo - (np.log(np.mean(np.exp(lo - lo.max()))) + lo.max())


lp_pred = implied_occ(up_pred, dn_pred)
lp_real = implied_occ(np.where(ok, up_r, up_pred), np.where(ok, dn_r, dn_pred))
lo_obs = np.log(np.maximum(occ, 1e-3))
print(f"\n(W) log occupancy x uniform: implied by the frozen weights (relaxed states) range "
      f"{lp_pred.min():+.2f} .. {lp_pred.max():+.2f} (min at beta {betas[np.argmin(lp_pred)]:.2e}); "
      f"implied by realized acceptance {lp_real.min():+.2f} .. {lp_real.max():+.2f}; observed "
      f"{lo_obs.min():+.2f} .. {lo_obs.max():+.2f} (min at beta {betas[np.argmin(lo_obs)]:.2e})")
print(f"  correlation over levels: weights-implied vs observed {np.corrcoef(lp_pred, lo_obs)[0, 1]:.2f}, "
      f"realized-implied vs observed {np.corrcoef(lp_real, lo_obs)[0, 1]:.2f}")
print("  by ladder group (hot -> cold): beta range | implied by weights | observed (mean log occupancy)")
for g in range(G):
    e = np.flatnonzero(grp == g)
    lv_g = np.arange(e[0], e[-1] + 2)
    print(f"    {betas[e[0]]:.2e}-{betas[e[-1] + 1]:.2e} | {lp_pred[lv_g].mean():+.2f} | {lo_obs[lv_g].mean():+.2f}")
print("  a flat-occupancy weight correction would be c_k - (implied log occupancy)_k: "
      f"max |correction| {np.abs(lp_pred).max():.2f} nats")

OUT = SRC.replace(".pkl", "_diag.pkl")
with open(OUT, "wb") as f:
    pickle.dump({"source": SRC, "up_pred": up_pred, "dn_pred": dn_pred, "up_r": up_r, "dn_r": dn_r,
                 "nu": nu, "nd": nd, "gm_loss": gm_loss, "w_err": w_err, "occupancy": occ,
                 "implied": base, "boot_se": bse}, f)
print(f"saved {OUT}")
