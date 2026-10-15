# === K1a (CPU, seconds): does the name-free rule find the M / M' failure by itself? ===
# Plan K1 (review after C2c, 2026-10-15). All beta = 1 chains in configuration M: A3b's unrestrained cold
# chains whose majority configuration is M ("A3b M"), and C2c's continued lanes that ended in M after C2's
# round trips ("M'" arrivals; both arms, both repetitions). Every summary (shared and spatial) enters; nothing
# is prescribed. The rule: jax_umbrella.quench_direction (between- vs within-chain eigenvector).
#   Whole chains held out: split A = C2 repetition 1's lanes + every other A3b M chain, split B = repetition
#   2's lanes + the rest. Fit on one split, held-out ratio on the other (both ways). This tests
#   reproducibility across trajectories, not independent discovery: C2's starts came from A3b, and A3b's
#   starts share ancestry. Noise level of the held-out ratio from autocorrelation alone: ~tau / n with
#   pooled_tau's 1 + 2 sum rho convention (nominal); 2 tau / n is a conservative allowance. The thresholds
#   below are screening heuristics, not calibrated tests. Agreement: |cos| between the two splits' leading
#   directions (within-chain sd units), and, since nearby eigenvalues can swap single vectors, the principal
#   cosines between their leading 2-D subspaces. Also a time split over all chains (fit first half, held out
#   second half), the separation of the two populations along the direction, and the next direction.
# Reading (pre-registered, revised before the run after review, 2026-10-15):
#   reproducible: held out >= 3x the conservative level (2 tau / n) both ways, tau <= T / 10, and |cos| >= 0.7
#     or the smaller principal cosine of the 2-D subspaces >= 0.7 -> the rule detects the failure; its
#     direction (or subspace) is the basis of K1b.
#   unresolved: tau > T / 10 (too few independent blocks in these records), or strong held-out ratios with
#     neither the vectors nor the subspaces agreeing -> not established with these records (more records,
#     not another basis).
#   unsupported: tau resolved and held out < 3x the conservative level -> no reproducible residual direction
#     among these chains.
#   Diagnostics only: agreement or disagreement between chains does not establish distinct posterior regions
#   or their weights.
# Needs u4_agn_plan.pkl, a3b_agn.pkl (per-sweep summaries), c2_agn_roundtrip.pkl, c2c_agn_relax.pkl.
import pickle, numpy as np
import spased.fitting.jax_umbrella as ju

T, SETTLE = 500, 40            # records per chain wanted (capped by the runs); C2c sweeps skipped at its start
with open("u4_agn_plan.pkl", "rb") as f:
    P4 = pickle.load(f)
Wcv, cen, route = np.stack([P4["w1"], P4["w2"]], axis=1), np.asarray(P4["clusters"]), list(P4["route"])
M_ID = route[1]
nearest = lambda Z: np.argmin(((Z[..., None, :] - cen) ** 2).sum(-1), axis=-1)
with open("a3b_agn.pkl", "rb") as f:
    A3 = pickle.load(f)
names = list(A3["names"])
J = len(names)
Sa = np.asarray(A3["out"]["cold_real"]["S"], float)                 # (n, chains, J)
la = nearest(Sa[len(Sa) // 2:] @ Wcv)
maj = np.array([np.bincount(la[:, j], minlength=len(cen)).argmax() for j in range(la.shape[1])])
a_ch = np.flatnonzero(maj == M_ID)
with open("c2_agn_roundtrip.pkl", "rb") as f:
    D = pickle.load(f)
N = D["settings"]["N_LANE"]
end_c, rep_of = [], []
for r, rec in enumerate(D["reps"]):
    S_f = np.asarray(rec["free"][0], float)
    labs = nearest(S_f[len(S_f) // 2:] @ Wcv)
    end_c += [np.bincount(labs[:, i], minlength=len(cen)).argmax() for i in range(2 * N)]
    rep_of += [r] * (2 * N)
end_c, rep_of = np.array(end_c), np.array(rep_of)
with open("c2c_agn_relax.pkl", "rb") as f:
    Sc = np.asarray(pickle.load(f)["summaries"], float)[:, 1:]       # (n, 64 lanes, J)
p_ln = np.flatnonzero(end_c == M_ID)
T = min(T, len(Sc) - SETTLE, len(Sa) // 2)
S = np.concatenate([Sa[-T:, a_ch], Sc[-T:, p_ln]], axis=1)          # (T, chains, J)
is_a = np.r_[np.ones(len(a_ch), bool), np.zeros(len(p_ln), bool)]
split = np.r_[np.arange(len(a_ch)) % 2, rep_of[p_ln]]               # 0 = split A, 1 = split B
print(f"records available: A3b late half {len(Sa) // 2}, C2c after settling {len(Sc) - SETTLE}")
print(f"configuration M: {len(a_ch)} A3b M chains + {len(p_ln)} M' arrivals (C2c), {T} records each, "
      f"{J} summaries; split A {np.sum(split == 0)} chains, split B {np.sum(split == 1)}")
sd_w = np.sqrt(np.mean([np.var(S[:, i], axis=0) for i in range(S.shape[1])], axis=0))


def null_level(Sx, w):
    """(conservative 2 tau / n, tau) of the projection along w."""
    tau = float(ju.pooled_tau((Sx @ w)[..., None])[0])
    return 2 * tau / len(Sx), tau


def carriers(q, n=8):
    top = np.argsort(-np.abs(np.nan_to_num(q["corr"])))[:n]
    return ", ".join(f"{names[j]} {q['corr'][j]:+.2f}" for j in top)


# whole chains held out, both ways
fits, ho_ok, taus = {}, [], []
for k, lab in ((0, "A"), (1, "B")):
    fit, ho = split == k, split != k
    q = ju.quench_direction(S[:, fit], toward=is_a[fit], late=0.0)
    q_2 = ju.quench_direction(S[:, fit], late=0.0, exclude=q["weights"])
    r_ho, top_ho = ju.ratio_along(S[:, ho], q["weights"], late=0.0)
    nl, tau = null_level(S[:, ho], q["weights"])
    fits[lab] = (q, q_2)
    ho_ok.append(r_ho >= 3 * nl)
    taus.append(tau)
    print(f"fit on split {lab}: in-sample {np.round(q['ratios'][:3], 1).tolist()}; held out on the other "
          f"split {r_ho:.2f} (its own top {top_ho:.2f}; autocorrelation alone ~{nl / 2:.2f} nominal, "
          f"{nl:.2f} conservative; tau {tau:.0f} of {T} records)")
    print(f"   carried by {carriers(q)}")
vA, vB = fits["A"][0]["weights"] * sd_w, fits["B"][0]["weights"] * sd_w
cos = float(abs(vA @ vB) / (np.linalg.norm(vA) * np.linalg.norm(vB)))
QA = np.linalg.qr(np.stack([vA, fits["A"][1]["weights"] * sd_w], 1))[0]
QB = np.linalg.qr(np.stack([vB, fits["B"][1]["weights"] * sd_w], 1))[0]
pc = np.linalg.svd(QA.T @ QB, compute_uv=False)
print(f"agreement of the two splits (within-chain sd units): leading directions |cos| = {cos:.2f}; leading 2-D "
      f"subspaces, principal cosines {np.round(pc, 2).tolist()}")
agree = cos >= 0.7 or pc.min() >= 0.7
resolved = max(taus) <= T / 10
verdict = ("unresolved (tau > T / 10: too few independent blocks)" if not resolved
           else "reproducible" if all(ho_ok) and agree
           else "unresolved (held out strong, directions and subspaces disagree)" if all(ho_ok)
           else "unsupported (held out below 3x the conservative level)")
print(f"verdict (screening heuristics): {verdict}")

# all chains: time split, population separation, next direction
h = T // 2
q = ju.quench_direction(S[:h], toward=is_a, late=0.0)
r_t, _ = ju.ratio_along(S[h:], q["weights"], late=0.0)
nl, tau = null_level(S[h:], q["weights"])
proj = S[h:].mean(0) @ q["weights"]
print(f"\nall chains, fit on the first half, held out on the second: in-sample "
      f"{np.round(q['ratios'][:3], 1).tolist()}; held out {r_t:.2f} (autocorrelation alone ~{nl:.2f}, tau {tau:.0f})")
print(f"   carried by {carriers(q)}")
print(f"   chain means along it (within-chain sd units): A3b M {np.round(np.sort(proj[is_a]), 1).tolist()}; "
      f"M' median {np.median(proj[~is_a]):.1f} [{np.percentile(proj[~is_a], 10):.1f}, "
      f"{np.percentile(proj[~is_a], 90):.1f}]")
q2 = ju.quench_direction(S[:h], late=0.0, exclude=q["weights"])
r2, _ = ju.ratio_along(S[h:], q2["weights"], late=0.0)
nl2, tau2 = null_level(S[h:], q2["weights"])
proj2 = S[h:].mean(0) @ q2["weights"]
print(f"next direction (first excluded): in-sample {np.round(q2['ratios'][:2], 1).tolist()}; held out {r2:.2f} "
      f"(autocorrelation alone ~{nl2:.2f}, tau {tau2:.0f}); carried by {carriers(q2, 6)}")
print(f"   chain means along it: A3b M {np.round(np.sort(proj2[is_a]), 1).tolist()}; M' median "
      f"{np.median(proj2[~is_a]):.1f} [{np.percentile(proj2[~is_a], 10):.1f}, {np.percentile(proj2[~is_a], 90):.1f}]")
