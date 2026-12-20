# === G2a'' (AGN host, beta = 1; CPU minutes, no GPU): cross-fitted kappa along the slow modes ===
# Why (2026-10-15, after G2a'): G2a' read "A" (kappa(128) 26-45 along v1/v3), but its rule did not separate A from
# estimation noise of the fixed directions. With D ~ 2.4e4 and ~260 within-chain training dof, a sample PC v1 is
# v = a e + n: e the true slow axis, n high-dimensional noise in the bulk (squared overlap a^2 ~ 0.3-0.5 for a
# spike ~50-100x the bulk, BBP). The noise carries bulk curvature (~1), so a Gaussian e still gives Var(g.v) ~ 0.7
# and kappa ~ 30-40, and projecting out 128 stiff directions cannot remove noise spread over thousands (C').
# The same mechanism caps the draw+gradient estimator's eigenvalue near Var x / sqrt(kappa) ~ 8 (G2a: 4-6.4).
# Cross-fit: fit each direction separately on the two halves of the TRAINING chains (alternate chains), vA, vB
# (noises independent), and measure on the held-out EVALUATION states (chain-centred, all and A3b-only):
#   o = vA . vB ~ a_A a_B;  Cx = Cov(x.vA, x.vB) ~ a_A a_B lam;  Cg = Cov(g.vA, g.vB) ~ a_A a_B E[e^T H e];
#   kappa_e = Cx Cg / o^2 (the true axis' kappa: 1 for a Gaussian principal axis, >> 1 for A);
#   lam_x = Cx / o (extent), lam_g = o / Cg (the curvature-implied variance); Stein cross -Cov(g.vA, x.vB) ~ o.
#   90% intervals from a bootstrap over evaluation chains. Each half's PC is matched to the full-training
#   direction by maximum overlap among its top 10 (indices printed). Also reported: the BBP-predicted overlap.
# Reading (pre-stated, v1 and v3, both subsets must agree):
#   o < 0.15 -> undetermined (directions not reproducible at this n);
#   kappa_e 90% upper bound <= 3 -> C' (Gaussian-like slow axes hidden by estimation noise: the estimator needs
#     denoised candidates, e.g. more spaced states, cross-fitted or structured directions) -> design that next;
#   kappa_e 90% lower bound >= 10 -> A confirmed (linear metric adaptation closed for these modes);
#   otherwise ambiguous -> parked G1 analysis.
# Run after the G2a and G2a' cells in the same session (uses Z2, G2, grp, tr_m, ev_m, is_a2, dirs, centre2); saves
# their arrays to g2ap_agn_zg.npz (float32) once, for later reuse. Saves g2app_agn_crossfit.pkl.
# POST-RUN NOTE (2026-10-15): A for v1 and v3 in both subsets (kappa_e 31-76, 90% lower bounds 16-40; o 0.19 /
#   0.41 against BBP a^2 0.27-0.29, so the noise model was right in size). Denoised extent lam_x 51-99 against a
#   curvature-implied 1.2-1.7. Under-exploration cannot produce this: for a Gaussian principal axis kappa_e =
#   (Var_within / lam)^2 <= 1. Stein cross ~ o on all states; on A3b-only v3 it is 0.01 (o 0.41): A3b windows
#   under-explore v3, which lowers, not raises, a Gaussian kappa_e. v2, v4-v6: o <= 0.05, not reproducible.
import os, pickle, numpy as np

assert TAG == "agn"
for _v in ("Z2", "G2", "grp", "tr_m", "ev_m", "is_a2", "dirs", "centre2"):
    assert _v in globals(), f"run the G2a and G2a' cells first in this session ({_v} missing)"
N_BOOT, TOP_MATCH, SEED3 = 1000, 10, 19
ZG, OUT3 = "g2ap_agn_zg.npz", "g2app_agn_crossfit.pkl"
rng3 = np.random.default_rng(SEED3)
if not os.path.exists(ZG):
    np.savez(ZG, Z=Z2.astype(np.float32), G=G2.astype(np.float32), grp=grp, tr=tr_m, ev=ev_m, is_a=is_a2)
    print(f"saved {ZG}")
D3 = Z2.shape[1]

# training halves (alternate chains) and their within / pooled PCs
tr_ch = np.unique(grp[tr_m])
halves = [np.isin(grp, tr_ch[h::2]) & tr_m for h in (0, 1)]
pcs = []
for m in halves:
    pcs.append({how: np.linalg.svd(centre2(Z2[m], grp[m], how)[0], full_matrices=False)[2][:TOP_MATCH]
                for how in ("within", "pooled")})
n_half = [int(m.sum() - len(np.unique(grp[m]))) for m in halves]
targets = {dn: ("pooled" if dn.startswith("pooled") else "within") for dn in dirs
           if dn.startswith(("within-fit", "pooled-fit"))}


def matched(h, dn):
    P = pcs[h][targets[dn]]
    ov = P @ dirs[dn]
    j = int(np.argmax(np.abs(ov)))
    return P[j] * np.sign(ov[j]), j, float(abs(ov[j]))


prep = {}
for sn, msk in {"all": ev_m, "A3b-only": ev_m & is_a2}.items():
    Xc, dof = centre2(Z2[msk], grp[msk], "within")
    Gc, _ = centre2(G2[msk], grp[msk], "within")
    prep[sn] = (Xc, Gc, grp[msk], dof)


def cross(o, xA, xB, gA, gB, dof):
    """Cross-fitted quantities from per-state projections (x.vA, x.vB, g.vA, g.vB) and o = vA . vB."""
    cx, cg = float(xA @ xB / dof), float(gA @ gB / dof)
    return dict(o=o, cx=cx, cg=cg, kappa_e=cx * cg / o ** 2, lam_x=cx / o,
                lam_g=(o / cg if cg > 0 else np.inf), stein=float(-0.5 * (gA @ xB + gB @ xA) / dof))


res3 = {"settings": dict(N_BOOT=N_BOOT, TOP_MATCH=TOP_MATCH, n_half=n_half, D=D3), "dirs": {}}
print(f"training halves: {[len(np.unique(grp[m])) for m in halves]} chains, within dof {n_half}; D {D3}")
for sn, (Xc, Gc, g_ev, dof) in prep.items():
    print(f"\n=== {sn}: {len(g_ev)} evaluation states in {len(np.unique(g_ev))} chains ===")
    chains = np.unique(g_ev)
    rows_of = [np.flatnonzero(g_ev == c) for c in chains]
    res3["dirs"][sn] = {}
    for dn in targets:
        (vA, jA, oA), (vB, jB, oB) = matched(0, dn), matched(1, dn)
        o = float(vA @ vB)
        pr = (Xc @ vA, Xc @ vB, Gc @ vA, Gc @ vB)
        r = cross(o, *pr, dof)
        kb = []
        for _ in range(N_BOOT):
            pick = rng3.integers(0, len(chains), len(chains))
            rows = np.concatenate([rows_of[i] for i in pick])
            kb.append(cross(o, *(a[rows] for a in pr), len(rows) - len(pick))["kappa_e"])
        lo, hi = np.percentile(kb, [5, 95])
        # BBP overlap predicted for one half: spike ratio l = lam_x / bulk (bulk ~ median random Var x of G2a')
        bulk = float(np.median([d["var_x"] for d in res2["random"][sn]])) if "res2" in globals() else 1.85
        l, gam = r["lam_x"] / bulk, D3 / np.mean(n_half)
        a2 = (1 - gam / l ** 2) / (1 + gam / l) if l > np.sqrt(gam) else 0.0
        r.update(kappa_lo=float(lo), kappa_hi=float(hi), idx=(jA, jB), match=(oA, oB), a2_bbp=float(a2))
        res3["dirs"][sn][dn] = r
        print(f"   {dn:14s} PCs {jA}/{jB} (match {oA:.2f}/{oB:.2f}); o {r['o']:.3f} (BBP a^2 {a2:.2f}); "
              f"lam_x {r['lam_x']:.1f}, lam_g {r['lam_g']:.3g}; kappa_e {r['kappa_e']:.2f} (90% {lo:.2f}-{hi:.2f}); "
              f"Stein cross {r['stein']:.3f}")

# ---- reading (pre-stated) ----
SLOW3 = ("within-fit v1", "pooled-fit v3")


def read(sn):
    out = []
    for dn in SLOW3:
        r = res3["dirs"][sn][dn]
        if r["o"] < 0.15:
            out.append("undetermined")
        elif r["kappa_hi"] <= 3:
            out.append("C'")
        elif r["kappa_lo"] >= 10:
            out.append("A")
        else:
            out.append("ambiguous")
    return out[0] if out[0] == out[1] else "ambiguous"


cat3 = {sn: read(sn) for sn in prep}
c = cat3["all"] if cat3["all"] == cat3["A3b-only"] else "ambiguous"
verdict3 = {"C'": "C': Gaussian-like slow axes hidden by estimation noise -> design denoised metric candidates",
            "A": "A confirmed: linear metric adaptation closed for these modes",
            "undetermined": "undetermined: directions not reproducible at this n",
            "ambiguous": "ambiguous -> parked G1 analysis"}[c]
print(f"\n=== reading (pre-stated) ===\n   categories {cat3} -> {verdict3}")
res3.update(category=cat3, verdict=verdict3)
with open(OUT3, "wb") as f:
    pickle.dump(res3, f)
print(f"saved {OUT3}")
