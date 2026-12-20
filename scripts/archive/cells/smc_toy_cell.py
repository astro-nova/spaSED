# === SMC-T: waste-free tempered SMC (SB's configuration) on the toy of nbs/09 "Pipeline example" ===
# Append these cells to the END of nbs/09 (after "Recovery in numbers"); no existing cell changes. Needs the
# notebook's stages 1-5 run or read back (WORKDIR, prepared, config, model; stage 6's `fit` for [SMC-2]);
# [SMC-2] recomputes the NRPT posterior and the truth quantities itself.
# Waste-free SMC (spased.dev.jax_smc2.smc_run_wastefree, Dau & Chopin 2022) as SB on the AGN host: M = 256 seeds,
# systematic seed selection, chain length P = 20 up to beta 0.012 and P = 40 above (SB's schedule, no branching),
# adaptive temperatures at CESS 0.8 over all N = M x P states, exact prior draws at beta = 0. The population at
# beta = 1 (M x P equally weighted chain states, correlated along each chain) is the posterior sample. The moves
# borrow the frozen per-temperature settings (step size, metric, integration time, preconditioner band) of the
# pipeline's exploration ladder, stage 4-5's explore.pkl; SMC uses none of its states.
# Settings are frozen in the checkpoint: changing WF after a start needs a new SMC_CKPT. One GPU job at a time.
# Ground-rule caveats (CLAUDE.md, 2026-11-17): the P 20 -> 40 breakpoint at beta 0.012 is AGN-specific (SB), reused
# here only for comparability; the moves run through the NRPT driver with NRPT-tuned settings (mixed algorithms).
# This run is a baseline only; the standalone SMC needs its own self-adapting mutation layer and a clean run.

# %% [SMC-0] setup and step projection (CPU)
import contextlib, io, os, pickle, time
from scipy.special import logsumexp
from spased.dev import jax_smc2 as smc
from spased.dev.regional.production import run_production_ladder

ENGINE_DIR = os.path.join(WORKDIR, "restart", "engine")
SMC_CKPT = os.path.join(WORKDIR, "smc_wf_toy.pkl")
WF = dict(n_seeds=256, chain_length=((0.0, 20), (0.012, 40)), cess_target=0.8, beta_end=1.0,
          seed_scheme="systematic", seed=20261117)
SMC_CAP_H = 2.0                                   # wall-time cap per [SMC-1] call

with open(os.path.join(ENGINE_DIR, "explore.pkl"), "rb") as f:
    pilot = pickle.load(f)
with open(os.path.join(ENGINE_DIR, "pipeline_state.pkl"), "rb") as f:
    ENG = pickle.load(f)
print("driver reference:", pilot.get("reference"))
assert "q = prior" in str(pilot.get("reference", "")), \
    "the driver's reference is not the full prior: exact prior draws would not be the beta = 0 distribution"
theta_ref = np.asarray(ENG["init"]["theta_ref"], float)          # the pipeline's centring reference
lane_settings = {**config.sampling.production_settings(),          # the toy's production kernel settings
                 "exchange": False, "region": None, "trace_every": 1, "keep_every": 10 ** 9,
                 "keep_ladder_every": 1, "independence": False, "final_report": False}


def run_lanes(start, n, deadline):
    """Fixed-temperature lanes of the production driver keeping every sweep (the waste-free chains)."""
    tb = None if deadline is None else max(deadline - time.time(), 30.0)
    with contextlib.redirect_stdout(io.StringIO()):
        return run_production_ladder(prepared.observations, model, model.components, model.spatial_priors,
                                     preconditioners=pilot["preconditioners"], continue_from=start,
                                     num_sweeps=int(n), time_budget=tb, verbose=1, progress="transient",
                                     **lane_settings)


model.set_parameters(theta_ref)
move = smc.lane_chain_mutator(pilot, run_lanes)
init = smc.exact_prior_init(model, model.spatial_priors, smc.lane_evaluator(pilot, run_lanes))

# rough cost: step count from the ladder's V spread per slot (Gaussian approximation, as SMC0/S0; uncalibrated),
# particle-sweeps M (P - 1) per step, at the ladder's own seconds per replica-sweep
b_p, V_p = np.asarray(pilot["betas"], float), np.asarray(pilot["V"], float)
sig_p = V_p.std(0)
seg = [(b_p[k], b_p[k + 1], 0.5 * (sig_p[k] + sig_p[k + 1])) for k in range(1, len(b_p) - 1)]
c_cess = np.sqrt(-np.log(WF["cess_target"]))
n_lo = sum((min(b1, 0.012) - b0) * s for b0, b1, s in seg if b0 < 0.012) / c_cess
n_hi = sum((b1 - max(b0, 0.012)) * s for b0, b1, s in seg if b1 > 0.012) / c_cess
sec_rs = float(np.sum(pilot.get("seconds", [np.nan]))) / (len(V_p) * len(b_p))
h_proj = (n_lo * WF["n_seeds"] * 19 + n_hi * WF["n_seeds"] * 39) * sec_rs / 3600
print(f"ladder: {len(b_p)} slots, {sec_rs * 1e3:.1f} ms per replica-sweep; independence proposals for beta <= "
      f"{move.beta_independence:.3g}. Projected ~{n_lo:.0f} steps below beta 0.012 (P 20) + ~{n_hi:.0f} above (P 40) "
      f"(+ the first steps from 0) -> ~{h_proj:.1f} h (rough; the progress bar of [SMC-1] gives the real s/step). "
      f"Cap {SMC_CAP_H} h per call.")

# %% [SMC-1] run (GPU; rerun to continue from the checkpoint)
model.set_parameters(theta_ref)
st_wf = smc.smc_run_wastefree(init, move, checkpoint_path=SMC_CKPT, time_budget=3600 * SMC_CAP_H, verbose=1, **WF)
model.set_parameters(theta_ref)
print(f"waste-free SMC status {st_wf['status']}; beta {st_wf['beta']:.4g}; steps {st_wf['step']}; "
      f"log Z {st_wf['log_Z']:.3f}; {st_wf['seconds'] / 3600:.2f} h in completed steps")

# %% [SMC-2] waste-free SMC vs NRPT vs truth (CPU, plus 64 forward models for chi^2)
# Self-contained: needs only the notebook's setup/stage cells (model, prepared, fit, data, BANDS, TRUTH_SHARED,
# weighted_quantile) and [SMC-0]; recomputes the NRPT posterior and the truth quantities itself.
from spased.fitting.quantities import resolve_quantities, evaluate_quantities

out_nrpt = fit.export()
th = np.asarray(out_nrpt["theta"], float)
w = np.asarray(out_nrpt["weight"], float)
w = w / w.sum()
theta_true = model.layout.pack({"logmass": data["truth_logmass"], "dust2": data["truth_dust2"],
                                **{k: [v] for k, v in TRUTH_SHARED.items()}})
qs = [q for q in resolve_quantities(model, None, verbose=False)
      if not (q.name.startswith("mw_") and q.name[3:] in TRUTH_SHARED)]   # the shared values again
x_true = evaluate_quantities(model, qs, theta_true[None])[0]
obs_p = prepared.observations
good = [np.asarray(o.good, bool) for o in obs_p]


def chi2(images):
    return float(sum(np.sum((((np.asarray(m, float) - o.flux) / o.uncertainty) ** 2)[g])
                     for m, o, g in zip(images, obs_p, good)))


chi_truth = chi2([data[f"{b}_true"] for b in BANDS])
st_wf = smc.load_smc_checkpoint(SMC_CKPT)
assert st_wf["status"] == "done", f"SMC not finished: {st_wf['status']} at beta {st_wf['beta']:.4g}"
th_s = np.asarray(st_wf["theta"], float)
w_s = np.exp(np.asarray(st_wf["logW"], float) - logsumexp(st_wf["logW"]))      # equal after the last move
last = st_wf["records"][-1]
print(f"waste-free SMC: {st_wf['step']} steps, {st_wf['seconds'] / 3600:.2f} h, log Z {st_wf['log_Z']:.2f}; "
      f"final population {len(th_s)} states = {WF['n_seeds']} chains x {last['chain_length']}; "
      f"{last['n_distinct_seeds']} distinct seeds at the last selection; roots {last['n_roots']} "
      f"(largest {last['largest_family']:.2f})")


def posterior_rows(th_, w_):
    out_ = {k: weighted_quantile(th_[:, model.theta_index[k]].ravel(), [0.16, 0.5, 0.84], w_) for k in TRUTH_SHARED}
    Q_ = weighted_quantile(evaluate_quantities(model, qs, th_), [0.16, 0.5, 0.84], w_)
    out_.update({q.name: Q_[:, j] for j, q in enumerate(qs)})
    return out_


truths = {**TRUTH_SHARED, **{q.name: x_true[j] for j, q in enumerate(qs)}}
R_nrpt, R_smc = posterior_rows(th, w), posterior_rows(th_s, w_s)
zf = lambda t, q: (t - q[1]) / max(0.5 * (q[2] - q[0]), 1e-12)
print(f"{'':>16s}  {'truth':>8s}   {'NRPT median [16, 84]':>27s}  z      {'SMC median [16, 84]':>27s}  z      "
      "SMC - NRPT (NRPT half-widths)")
for k, t in truths.items():
    a, s = R_nrpt[k], R_smc[k]
    print(f"{k:>16s}  {t:8.3f}   {a[1]:8.3f} [{a[0]:8.3f}, {a[2]:8.3f}]  {zf(t, a):+.2f}   "
          f"{s[1]:8.3f} [{s[0]:8.3f}, {s[2]:8.3f}]  {zf(t, s):+.2f}   {(s[1] - a[1]) / (0.5 * (a[2] - a[0])):+.2f}")

for name in ("logmass", "dust2"):
    t = data[f"truth_{name}"].ravel()
    for lab, th_, w_ in (("NRPT", th, w), ("SMC", th_s, w_s)):
        P = weighted_quantile(th_[:, model.theta_index[name]], [0.16, 0.5, 0.84], w_)
        zp = (t - P[1]) / np.maximum(0.5 * (P[2] - P[0]), 1e-12)
        print(f"{name:>8s} {lab:>4s}: truth inside 16-84% in {np.mean((t >= P[0]) & (t <= P[2])):.2f} of the pixels; "
              f"pixel z mean {zp.mean():+.2f}, sd {zp.std():.2f}")

current = model.theta.copy()
pick_s = np.random.default_rng(1).choice(len(th_s), size=32, p=w_s)
chi_s = np.array([chi2(model.predict(th_s[i], obs_p)[0]) for i in pick_s])
pick_n = np.random.default_rng(0).choice(len(th), size=min(32, len(th)), p=w)
chi_draws = np.array([chi2(model.predict(th[i], obs_p)[0]) for i in pick_n])
model.set_parameters(current)
print(f"chi^2: SMC draws {chi_s.mean():.0f} (sd {chi_s.std():.0f}), NRPT draws {chi_draws.mean():.0f} "
      f"(sd {chi_draws.std():.0f}), true images {chi_truth:.0f}")
