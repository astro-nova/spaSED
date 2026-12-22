"""Reliability test 1 (todo/new_plan.md, user + reviewer 2026-12-18): four fresh end-to-end NRPT fits of mock v2 from
two dispersed starts x two independent seeds. Data, priors, model and sampler settings unchanged (arm A's procedure,
readiness "diagnostic"); A and B are excluded from the four-run validation.

Run on the server from this directory (GPU; one job at a time):

    python repeat_runs.py prepare               # stage 3 with two dispersed starts; prints their separation
    python repeat_runs.py run --cap-hours 2     # the four runs in order, resumable (run again to continue)
    python repeat_runs.py run --which 1         # one run only (0-3), e.g. to keep one run per process

Workdir: ``fitting_repeat/`` next to ``fitting/``. Stages 1-2 are copied from ``fitting/`` (same files, so the
emulator and the integrated fit are those of A and B and are reused, not rebuilt); stage 3 uses
``method="dynesty_dispersed"`` with ``initialization.n_seeds = 2`` (k-means representatives of the integrated
posterior, each lifted and amplitude-refined: the existing automatic mechanism, nothing chosen by hand) and the
fit's config seed 0. ``fitting/`` is not touched (a new stage-3 method there would archive A and B's start).

Runs (start index into the stage-3 starts, NRPT seed): (0, 1), (1, 3), (0, 2), (1, 4), interleaved so that a partial
campaign covers both starts. Each run's V is centred on its own start; ``repeat_runs.json`` records each start's
absolute chi^2 (the emulator's, as in the target) so that V goes on a common scale: chi^2 = chi^2_ref - 2 V.
Analysis: ``python reproducibility.py``.

Log SFH times (2026-12-22, todo/new_plan.md rung 3): the same starts and seeds with tage and tau sampled in log and warmup
rounds of at least 32 sweeps, against the four finished runs (linear). No new ``prepare``:

    python repeat_runs.py run --arm log --sweeps 8192 --cap-hours 4
    python reproducibility.py --arm log --sweeps 8192

Another dust prior (2026-12-22, todo/new_plan.md): the log runs again with dust2's prior and continuity width from
``fit_setup.DUST_PRIORS`` ("half-t") and nothing else changed. The log runs are not repeated:

    python repeat_runs.py run --arm log-half-t --sweeps 8192 --which 0 1        # one run from each start
    python reproducibility.py --arm log-half-t --against log --sweeps 8192      # figure and table

Another mock of the same scene (``--mock``: a folder with its own ``data/``; its fits are saved there). ``prepare`` also makes
stages 1-2 when the folder has none, with the settings of nbs/02 Fitting.ipynb:

    python repeat_runs.py prepare --mock ../mock_galaxy_dusty
    python repeat_runs.py run --mock ../mock_galaxy_dusty --arm log-half-t --sweeps 8192 --which 0 1
    python reproducibility.py --mock ../mock_galaxy_dusty --arm log-half-t --sweeps 8192
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
MOCK = HERE                                             # the mock's folder (--mock): data/, fitting/, fitting_repeat/
SRC = MOCK / "fitting"
WD = MOCK / "fitting_repeat"
RUNS = [(0, 1), (1, 3), (0, 2), (1, 4)]                 # (start index, NRPT seed)
SIDE = WD / "repeat_runs.json"
DUST_PRIOR = {"log-half-t": "half-t"}                   # arm: its dust prior (fit_setup.DUST_PRIORS)
ARMS = ["none", "capped", "retry", "log", *DUST_PRIOR]


def use_mock(folder):
    """Read the data of, and save the fits in, another mock's folder."""
    global MOCK, SRC, WD, SIDE
    MOCK = Path(folder).resolve()
    if not (MOCK / "data" / "summary.json").exists():
        raise SystemExit(f"no mock in {MOCK}: make its data/ first (generate_mock.py --outdir {MOCK / 'data'})")
    SRC, WD = MOCK / "fitting", MOCK / "fitting_repeat"
    SIDE = WD / "repeat_runs.json"


def load_observations():
    import fit_setup as fs
    obs = fs.load_observations(obs_dir=MOCK / "data" / "observations")
    obs.zred = fs.gm.ZRED
    return obs


def first_stages():
    """Stages 1-2 in ``fitting/`` as nbs/02 Fitting.ipynb makes them; read back when they are there."""
    import fit_setup as fs
    from spased import priors
    from spased.fitting import FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model, fit_integrated
    cfg = FitConfig(science=ScienceConfig(integrated_error_floor=fs.ERROR_FLOOR,
                                          integrated_prior_mapping={"logmass": priors.TopHat(mini=8, maxi=13)},
                                          report_quantities=["log_mass_formed", "mw_age", "tau", "logzsol", "dust2"],
                                          report_fields=["logmass", "tage", "dust2"]),
                    inference=InferenceConfig.load_default(seed=0),
                    execution=ExecutionConfig(workdir=str(SRC), max_call_minutes=120, max_total_hours=6))
    fit_integrated(prepare_model(load_observations(), model=fs.build_fit_model(), emulator="build", config=cfg))


def run_path(start, seed, arm="none"):
    return WD / f"nrpt_start{start}_seed{seed}{'' if arm == 'none' else '_' + arm}.pkl"


def settings(seed, arm="none", sweeps=4096):
    """Arm A's settings (nbs/02 Fitting.ipynb [N0]) with this run's seed; readiness records only. ``arm``
    (2026-12-18, todo/stiffness_remedy_design.md § 5.3): the step ceiling ("none" = test 1; "capped" / "retry",
    calibration_on_fail "warn": a failed validation is recorded and the run continues); "log": SFH times sampled in log
    (readiness is not available there), and the same settings for the arms in DUST_PRIOR. The other arms keep the warmup rounds of test 1 (2, 4, 8 ... sweeps)."""
    from spased.dev import nrpt_physical as nr
    extra = ({"min_round_sweeps": 2} if arm == "none" else
             {"coordinates": "declared", "readiness": "off", "min_round_sweeps": 32} if arm.startswith("log") else
             {"step_ceiling": arm, "calibration_on_fail": "warn", "min_round_sweeps": 2})
    extra = {"readiness": "diagnostic", **extra}
    return nr.NRPTSettings(n_rounds=10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2, batch_size=16,
                           resident=True, rungs_per_band=3, record_warmup=True, snapshot_every=128, keep_every=1,
                           n_production=int(sweeps), seed=int(seed), **extra)


def copy_stages():
    """Stages 1-2 (HDF5, restart pickles, emulator, resolved configs) from fitting/ into fitting_repeat/."""
    (WD / "restart").mkdir(parents=True, exist_ok=True)
    names = ["01_model.h5", "02_integrated.h5", "restart/01_model.result.pkl", "restart/02_integrated.result.pkl",
             "restart/emulator.pkl", "science.resolved.yaml", "inference.resolved.yaml", "execution.resolved.yaml"]
    for n in names:
        src, dst = SRC / n, WD / n
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
    tu = SRC / "restart" / "time_used.json"
    if tu.exists() and not (WD / "restart" / "time_used.json").exists():
        d = json.loads(tu.read_text())
        d["by_stage"] = {k: v for k, v in d.get("by_stage", {}).items() if k in ("1", "2")}
        (WD / "restart" / "time_used.json").write_text(json.dumps(d))


def prepare():
    from spased.fitting import load_result, initialize_model, FitConfig, InferenceConfig, ExecutionConfig
    from truth_check import make_predictor, chi2_bands
    if not (SRC / "restart" / "02_integrated.result.pkl").exists():
        print(f"no stages 1-2 in {SRC}: making them")
        first_stages()
    copy_stages()
    p_src, i_src = load_result(str(SRC), 1), load_result(str(SRC), 2)
    prepared, integrated = load_result(str(WD), 1), load_result(str(WD), 2)
    for a, b, k in ((p_src, prepared, 1), (i_src, integrated, 2)):
        assert a.inputs["fingerprint"] == b.inputs["fingerprint"], f"stage {k} differs after the copy"
    cfg0 = integrated.config
    cfg = FitConfig(science=cfg0.science,
                    inference=InferenceConfig.from_dict({"initialization": {"n_seeds": 2}}, seed=cfg0.seed,
                                                        source="repeat_runs.py: initialization.n_seeds = 2"),
                    execution=ExecutionConfig(workdir=str(WD), max_call_minutes=120, max_total_hours=6))
    init = initialize_model(prepared, integrated, method="dynesty_dispersed", refine="amplitudes", config=cfg)
    starts = np.asarray(init.starts, float)
    print(f"stage 3: {len(starts)} starts (requested 2); selection {init.selection}")
    model = prepared.model
    pe, imobs = make_predictor(model, load_observations(), 8)
    chi = chi2_bands(pe(starts), imobs).sum(1)
    th1, w1 = np.asarray(integrated.nested["samples"], float), np.asarray(integrated.weights, float)
    names1 = list(integrated.model1.layout.free_names)
    print("\none-zone posterior 16 / 50 / 84% (for scale): " + "; ".join(
        f"{n} " + "/".join(f"{v:.3g}" for v in _wq(th1[:, j], w1, (0.16, 0.5, 0.84))) for j, n in enumerate(names1)))
    print(f"{'start':>5s} {'lnP after':>10s} {'chi2':>9s} {'tau':>7s} {'logzsol':>8s} {'logmass sum':>12s} "
          f"{'tage mean':>10s} {'dust2 mean':>11s}")
    rec = {}
    for i, th in enumerate(starts):
        f = model.layout.unpack(th, xp=np)
        lm = np.log10(np.sum(10.0 ** np.asarray(f["logmass"], float)))
        print(f"{i:5d} {init.lnp_after[i]:10.1f} {chi[i]:9.1f} {float(np.ravel(f['tau'])[0]):7.3f} "
              f"{float(np.ravel(f['logzsol'])[0]):8.3f} {lm:12.3f} {np.mean(f['tage']):10.3f} {np.mean(f['dust2']):11.3f}")
        rec[str(i)] = {"chi2_ref": float(chi[i]), "sha": hashlib.sha1(np.asarray(th, np.float64).tobytes()).hexdigest()}
    SIDE.write_text(json.dumps({"starts": rec, "runs": [{"start": s, "seed": d} for s, d in RUNS],
                                "selection": {k: (v if isinstance(v, (int, float, str, list)) else str(v))
                                              for k, v in init.selection.items()}}, indent=1))
    print(f"\nwrote {SIDE}; inspect the separation before `python repeat_runs.py run`")


def _wq(x, w, qs):
    i = np.argsort(x)
    c = np.cumsum(w[i]) / w.sum()
    return [float(np.interp(q, c, x[i])) for q in qs]


def declare_coordinates(sps):
    """The sampling coordinates that today's model declares, on a spectral model saved before they existed."""
    import fit_setup as fs
    now = fs.build_fit_model().components
    for old, new in zip(sps.components, now.components):
        assert type(old) is type(new), "the saved model has other components than fit_setup.build_fit_model"
        kind = {p.name: p.coordinate for p in new.parameters}
        for p in old.parameters:
            object.__setattr__(p, "coordinate", kind.get(p.name, ""))
    assert dict(sps.sampling_coordinates()) == dict(now.sampling_coordinates()) != {}, "no log coordinates declared"


def set_dust_prior(model, name):
    """Give the saved model another dust2 prior and continuity width, in place: nothing else of it can change."""
    import dataclasses
    import fit_setup as fs
    from spased import priors
    cls, kw, width = fs.DUST_PRIORS[name]
    new, spec = getattr(priors, cls)(**kw), model.layout.spec("dust2")
    assert [float(v) for v in new.bounds()] == [float(v) for v in spec.prior.bounds()], "another range than the emulator's"
    model.layout._specs["dust2"] = dataclasses.replace(spec, prior=new)
    (cont,) = model.spatial_priors.priors
    model.spatial_priors = priors.SpatialPriorSet([priors.ContinuityPrior(pixel_sigma={**cont.pixel_sigma, "dust2": width})])
    print(f"[repeat] dust2 prior: {cls}({', '.join(f'{k}={v:g}' for k, v in kw.items())}), continuity width {width:g} "
          f"(was {type(spec.prior).__name__}, {float(np.ravel(cont.pixel_sigma['dust2'])[0]):g})")


def run(cap_hours, which, arm="none", seed_offset=0, sweeps=4096):
    from spased.fitting import load_result
    from spased.dev import smc_mutation as sm
    from spased.dev import nrpt_physical as nr
    side = json.loads(SIDE.read_text())
    prepared, init = load_result(str(WD), 1), load_result(str(WD), 3)
    if arm.startswith("log"):
        declare_coordinates(prepared.model.components)
    if arm in DUST_PRIOR:
        set_dust_prior(prepared.model, DUST_PRIOR[arm])
    starts = np.asarray(init.starts, float)
    for i, th in enumerate(starts):
        assert hashlib.sha1(th.tobytes()).hexdigest() == side["starts"][str(i)]["sha"], "stage 3 changed since prepare"
    from spased.utils.progress import tqdm
    t_end = time.time() + 3600 * float(cap_hours)
    todo = [(st_, sd + int(seed_offset)) for st_, sd in (RUNS if which is None else [RUNS[int(k)] for k in np.atleast_1d(which)])]
    hours = {}                                                    # finished runs' work hours (for the ETA)
    for start, seed in todo:
        path = run_path(start, seed, arm)
        if path.exists():
            s_ = nr.load_checkpoint(str(path))
            same = (s_.get("version") == nr.VERSION and nr._without_recording(nr._with_defaults(s_["settings"]))
                    == nr._without_recording(settings(seed, arm, sweeps).to_dict()))
            if not same:                                          # provenance (review 2026-12-20)
                print(f"[repeat] {path.name} was written by another driver version or with other settings "
                      f"({s_.get('version')}): not accepted as this arm's run; move it away to rerun")
                return 1
            if s_["status"] == "done" and len(s_["prod"]["V"]) >= int(sweeps):
                hours[(start, seed)] = s_["seconds"] / 3600
    bar = tqdm(total=len(todo), initial=len(hours), desc="[repeat] runs", unit="run", position=0, leave=True)

    def eta():
        if not hours:
            return "ETA after the first run"
        return f"~{np.mean(list(hours.values())) * (len(todo) - len(hours)):.1f} h left (mean {np.mean(list(hours.values())):.2f} h per run)"

    bar.set_postfix_str(eta())
    for start, seed in todo:
        path = run_path(start, seed, arm)
        if (start, seed) in hours:
            continue
        left = t_end - time.time()
        if left < 60:
            print("[repeat] the cap is spent; run again to continue")
            bar.close()
            return 1
        model = prepared.model
        model.set_parameters(starts[start])                       # V is centred on this run's start
        target = sm.scene_target(prepared.observations, model, model.components, model.spatial_priors,
                                 preconditioners="identity", slices=False)
        print(f"[repeat] start {start}, seed {seed}: {path.name}; {left / 3600:.2f} h left in this call")
        st = nr.run_nrpt(target, settings(seed, arm, sweeps), init_theta=starts[start].astype(np.float32),
                         checkpoint_path=str(path), time_budget=left)
        print(f"[repeat] start {start}, seed {seed}: status {st['status']}, phase {st['phase']}, "
              f"{st['seconds'] / 3600:.2f} h")
        if st["status"] not in ("done",):
            bar.close()
            return 1
        hours[(start, seed)] = st["seconds"] / 3600
        bar.update(1)
        bar.set_postfix_str(eta())
    bar.close()
    return 0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["prepare", "run"])
    p.add_argument("--cap-hours", type=float, default=2.0)
    p.add_argument("--which", type=int, nargs="+", default=None, choices=range(len(RUNS)), help="only these runs (0-3)")
    p.add_argument("--arm", default="none", choices=ARMS,
                   help="step ceiling (design § 5.3), log SFH times, or these with another dust prior; files get an _<arm> suffix")
    p.add_argument("--sweeps", type=int, default=4096, help="production sweeps per run; larger extends finished runs")
    p.add_argument("--seed-offset", type=int, default=0,
                   help="added to the NRPT seeds 1-4 (fresh seeds for § 5.3: 4 gives 5-8)")
    p.add_argument("--mock", type=Path, default=HERE, help="the mock's folder (default: this one)")
    a = p.parse_args()
    use_mock(a.mock)
    raise SystemExit(prepare() if a.action == "prepare" else run(a.cap_hours, a.which, a.arm, a.seed_offset, a.sweeps))


if __name__ == "__main__":
    main()
