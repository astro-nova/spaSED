# === A3f (CPU, seconds): the slow direction across dispersed chains at beta = 1, and where it changes on the ladder ===
# The generic rule (no parameter names, jax_umbrella.quench_direction): the generalized eigenvector of the
# between-chain covariance of the chain means vs the mean within-chain covariance, over all summary features
# (standardized by the within-chain sd, W shrunk toward its diagonal).
#   TAG "agn": A3b's 24 cold_real chains (pilot beta = 1 starts vs U1 starts), held out on cold_mock (another
#              run, other data, same starts). Is the beta = 1 configuration the front's order parameter?
#   TAG "tng": U2's restrained chains at beta = 1 (u_tng_scan.pkl), window means removed (the start-set
#              difference at a fixed CV), fitted on the first half of the late records and held out on the
#              second. Is there a slow direction at beta = 1 that U2's CV (tau[outer]) does not see?
#   1. the direction, its ratio (in-sample and held out) and the summaries carrying it; threshold A | B =
#      midpoint of the two start sets' mean projections.
#   2. ladder: per pilot slot, projection quantiles, fraction on the B side, median V per side, the two
#      leading summaries' medians (AGN: A3b's hot slots marked *).
#   3. switches: per replica, A <-> B changes between consecutive records (the state travels with the
#      replica), per 1000 replica-records by temperature range.
# Diagnostics and CV choice only; agreement or disagreement between chains does not establish regions.
import pickle, numpy as np
import spased.fitting.jax_umbrella as ju

BURN, SHRINK, MIN_N = 0.2, 0.1, 5
with open(f"pt_pilot_{TAG}.pkl", "rb") as f:
    res = pickle.load(f)
names = list(res["summary_names"])
betas = np.asarray(res["betas"], float); N = len(betas)
ID = np.asarray(res["identity"]); n_sw = len(ID); T0 = int(BURN * n_sw)
S_all = np.asarray(res["summaries"], float); sw_all = np.asarray(res["summary_sweeps"], int)
keep = sw_all >= T0
S, sw = S_all[keep], sw_all[keep]
V = np.asarray(res["V"], float)
SLOT = np.empty_like(ID)
SLOT[np.arange(n_sw)[:, None], ID] = np.arange(N)            # (sweep, replica) -> slot

# ---- 1. the slow direction ----
if TAG == "agn":
    with open("a3b_agn.pkl", "rb") as f:
        d = pickle.load(f)
    assert names == list(d["names"]), "summary features differ between the pilot and A3b"
    front = np.asarray(d["slots"])
    S_fit, strata = np.asarray(d["out"]["cold_real"]["S"], float), None
    toward = np.r_[np.zeros(12, bool), np.ones(12, bool)]      # cold starts: pilot beta = 1, then U1 states
    q = ju.quench_direction(S_fit, toward=toward, shrink=SHRINK)
    r_ho, top_ho = ju.ratio_along(d["out"]["cold_mock"]["S"], q["weights"], shrink=SHRINK)
    src, ho = "A3b cold_real (24 chains, late half)", "cold_mock"
    groups = ("pilot beta = 1 starts", "U1 starts")
else:
    with open(f"u_{TAG}_scan.pkl", "rb") as f:
        u2 = pickle.load(f)
    assert names == list(u2["summary_names"])
    front = np.array([], int)
    Su = np.asarray(u2["summaries"], float)[:, 1:]
    Su = Su[len(Su) // 2:]                                     # late half of the scan
    strata = np.asarray(u2["bias"]["window"])[1:]
    toward = np.asarray(u2["bias"]["group"])[1:] == 1
    h = len(Su) // 2
    q = ju.quench_direction(Su[:h], strata=strata, toward=toward, shrink=SHRINK, late=0.0)
    r_ho, top_ho = ju.ratio_along(Su[h:], q["weights"], strata=strata, shrink=SHRINK, late=0.0)
    S_fit = Su[:h]
    src, ho = f"U2's {Su.shape[1]} restrained chains (window means removed; records {h} of the late half)", \
        "the second half"
    groups = ("start set 0", "start set 1")
w = q["weights"]
print(f"direction from {src}: between/within ratio, top 4: "
      + ", ".join(f"{x:.1f}" for x in q["ratios"][:4]) + f" ({int(q['used'].sum())} features; in-sample)")
print(f"   held out on {ho}: ratio along it {r_ho:.1f} (that data's own top {top_ho:.1f})")
top = np.argsort(-np.abs(np.nan_to_num(q["corr"])))[:8]
print("   carried by (correlation of chain means with the projection): "
      + ", ".join(f"{names[j]} {q['corr'][j]:+.2f}" for j in top))
p_c = q["chain_proj"]
thr = 0.5 * (p_c[toward].mean() + p_c[~toward].mean())
print(f"   chain means: {groups[0]} {p_c[~toward].mean():+.1f} (range {p_c[~toward].min():+.1f} .. "
      f"{p_c[~toward].max():+.1f}), {groups[1]} {p_c[toward].mean():+.1f} ({p_c[toward].min():+.1f} .. "
      f"{p_c[toward].max():+.1f}); threshold A | B {thr:+.1f}")


def proj(X):
    return np.asarray(X, float) @ w


# ---- 2. along the ladder ----
P = proj(S)                                                   # (n_tr, N)
j1, j2 = top[0], top[1]
print(f"\npilot ladder (production after {BURN:.0%} burn-in, {len(sw)} records): projection quantiles "
      f"10/50/90, fraction on side B, median V by side, medians of {names[j1]} / {names[j2]}")
for k in range(N):
    pk = P[:, k]
    b = pk >= thr
    vk = V[sw, k]
    vA = f"{np.median(vk[~b]):8.1f}" if (~b).sum() >= MIN_N else "      --"
    vB = f"{np.median(vk[b]):8.1f}" if b.sum() >= MIN_N else "      --"
    print(f" {'*' if k in front else ' '}{k:3d} beta {betas[k]:.4g}: {np.percentile(pk, 10):+8.1f} "
          f"{np.median(pk):+8.1f} {np.percentile(pk, 90):+8.1f} | B {b.mean():4.2f} | V A {vA} B {vB} | "
          f"{np.median(S[:, k, j1]):+.3f} / {np.median(S[:, k, j2]):+.3f}")

# ---- 3. A <-> B switches per replica, by where they happen ----
C = np.take_along_axis(P, SLOT[sw], axis=1) >= thr            # (n_tr, replica): side of each replica's state
at = SLOT[sw]                                                 # slot of each replica at each record
sw_ch = C[1:] != C[:-1]
if len(front):
    where = np.where(at[1:] < front.min(), 0, np.where(at[1:] <= front.max(), 1, 2))
    labs = ("below the front (hotter)", "front slots", "above the front (colder)")
else:
    bb = betas[at[1:]]
    where = np.where(bb < 0.01, 0, np.where(bb < 0.1, 1, 2))
    labs = ("beta < 0.01", "beta 0.01 - 0.1", "beta >= 0.1")
stride = int(np.median(np.diff(sw)))
print(f"\nA <-> B switches per replica (records every {stride} sweeps):")
for g, lab in enumerate(labs):
    n_rec = int(np.sum(where == g)); n_s = int(np.sum(sw_ch & (where == g)))
    print(f"   {lab:26s}: {n_s:5d} switches in {n_rec:7d} replica-records "
          f"({1000 * n_s / max(n_rec, 1):.1f} per 1000)")
