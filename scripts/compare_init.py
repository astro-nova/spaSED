"""Today's initialization against the optimizer alone and the emulator look-up, on the mock galaxy or mock quasar. No MCMC.

    python scripts/compare_init.py galaxy          # or: quasar;  --only today|optimised|flat|lookup;  --plot

Question: does the look-up (spased/dev/emulator_init.py) give a better start than the optimizer we already have? Starts:

    today       dynesty's best integrated sample in every pixel, then the amplitude maps fitted (stage 3, refine="amplitudes")
    optimised   the same, then every parameter optimised (stage 3's default since 2026-12-22)
    flat        no dynesty: colours at the middle of their priors, amplitudes fitted, then every parameter optimised
    lookup      as flat, with the colours looked up in the emulator before the same optimisation

The truth only scores. Needs the mock's data (tests/mock_<name>/generate_mock.py). Each part is saved in
tests/mock_<name>/init_comparison/ and reused; figures: maps.png, residuals.png, summary.png. Wall times include compilation.
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("today", "optimised", "flat", "lookup")
LABELS = {"truth": "truth", "today": "today\n(dynesty + amplitudes)", "optimised": "today + optimise all",
          "flat": "flat + optimise all", "lookup_raw": "look-up alone", "lookup": "look-up + optimise all"}


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def galaxy():
    """(model, observations, stage-2 settings, stage-3 arguments, truth's values): tests/mock_galaxy/nbs/02 Fitting.ipynb."""
    from astropy.io import fits
    from spased import priors
    here = ROOT / "tests" / "mock_galaxy"
    sys.path.insert(0, str(here))
    fs = _module(here / "fit_setup.py", "mock_galaxy_fit_setup")
    obs = fs.load_observations()
    obs.zred = fs.gm.ZRED
    true = fs.gm.load_model()
    p = true.layout.unpack(true.theta, xp=np)
    science = dict(integrated_error_floor=fs.ERROR_FLOOR, integrated_prior_mapping={"logmass": priors.TopHat(mini=8, maxi=13)})
    return fs.build_fit_model(), obs, science, {}, p


def quasar():
    """As :func:`galaxy`, the set-up of tests/mock_quasar/nbs/02 Fitting (no image error floor, as there)."""
    from photutils.centroids import centroid_com
    from photutils.detection import find_peaks
    from spased import priors
    from spased.models import Model, PixelGrid, PointSource
    from spased.priors import ContinuityPrior
    from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, DustAttenuation, NebularContinuum, QSOGenAGN,
                                 IGMAbsorption, Screen, NebularLines)
    from spased.utils.cosmology import age_of_universe_yr
    gm = _module(ROOT / "tests" / "mock_quasar" / "generate_mock.py", "mock_quasar_generate_mock")
    obs = gm.load_observations()
    obs.zred = gm.ZRED
    T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
    comps = ModelComponents([SSPStars(basis="ssp", sfh=DelayedTauSFH()), NebularLines(), NebularContinuum(),
                             QSOGenAGN(channel="agn"),
                             DustAttenuation("calzetti", birth="dust1", screens={"agn": Screen("dust4", "temple21_qso")}),
                             IGMAbsorption()], param_ties={"gas_logz": "logzsol"})
    vis = obs.band("Euclid_VIS")
    img = np.asarray(vis["flux"], float)
    peak = find_peaks(img, npeaks=1, threshold=10 * np.std(img), centroid_func=centroid_com)[0]
    yc, xc = float(peak["y_centroid"]), float(peak["x_centroid"])
    tuniv = age_of_universe_yr(gm.ZRED) / 1e9
    params = {
        "shared": {"zred": {"init": gm.ZRED}, "logzsol": {"free": True, "init": 0.0, "prior": T(-1.5, 0.19)},
                   "tage": {"free": True, "init": 0.5, "prior": T(0.005, tuniv)},
                   "tau": {"free": True, "init": 0.5, "prior": T(0.1, 10)}, "dust1": {"init": 0.0},
                   "dust4": {"free": True, "init": 0.5, "prior": T(0, 5)},
                   "dust2": {"free": True, "init": 0.5, "prior": T(0, 5)},
                   "gas_logu": {"init": -2.0}, "igm_factor": {"init": 1.0}},
        "spatial": {"logmass": {"free": True, "init": 6.0, "prior": T(4, 12)}},
        "parametric": {"log_lagn_5500": {"model": PointSource(), "model_params": {
            "total": {"free": True, "init": 12.0, "prior": T(10, 14)},
            "yc": {"free": True, "init": yc, "prior": T(yc - 3, yc + 3)},
            "xc": {"free": True, "init": xc, "prior": T(xc - 3, xc + 3)}}}}}
    model = Model(comps, params, PixelGrid(n_x=img.shape[1], n_y=img.shape[0], pixel_scale=float(vis["pixel_scale"])),
                  spatial_priors=[ContinuityPrior(pixel_sigma={"logmass": 0.3})], verbose=False)
    true = gm.load_model()
    science = dict(integrated_error_floor=0.02, integrated_prior_mapping={"logmass": T(8, 13), "log_lagn_5500": T(10, 15)})
    stage3 = dict(refine_fields=["logmass"], custom_init_map={"log_lagn_5500_yc": yc, "log_lagn_5500_xc": xc})
    return model, obs, science, stage3, true.layout.unpack(true.theta, xp=np)


def prepare(name, out):
    from spased.fitting import FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model, load_result
    model, obs, science, stage3, truth = {"galaxy": galaxy, "quasar": quasar}[name]()
    cfg = FitConfig(science=ScienceConfig(**science), inference=InferenceConfig.load_default(),
                    execution=ExecutionConfig(workdir=str(out / "stages")))
    t = time.time()
    if (out / "stages" / "restart").exists() and (out / "emulator_seconds.json").exists():
        prepared = load_result(str(out / "stages"), 1)
    else:
        prepared = prepare_model(obs, model=model, emulator="build", config=cfg)
        (out / "emulator_seconds.json").write_text(json.dumps(time.time() - t))
    return prepared, cfg, stage3, truth


def run(arm, prepared, cfg, stage3, out):
    from spased.dev.emulator_init import clean_up, emulator_start, flat_start
    from spased.fitting import fit_integrated, initialize_model
    model, obs = prepared.model, prepared.observations
    t, sec, extra = time.time(), {}, {}

    def lap(k):
        nonlocal t
        sec[k], t = time.time() - t, time.time()
    if arm in ("today", "optimised"):
        integrated = fit_integrated(prepared, use_emulator=False, config=cfg)
        lap("dynesty")
        if sec["dynesty"] < 10 and (out / "dynesty_seconds.json").exists():      # read back: the time it took
            sec["dynesty"] = json.loads((out / "dynesty_seconds.json").read_text())
        (out / "dynesty_seconds.json").write_text(json.dumps(sec["dynesty"]))
        initial = initialize_model(prepared, integrated, method="dynesty_best_fit", config=cfg, rerun=True,
                                   refine="amplitudes" if arm == "today" else "all", **stage3)
        lap("amplitudes" if arm == "today" else "amplitudes + optimise")
        theta, msg = initial.best_start, initial.outcomes[initial.best_index]["message"]
    elif arm == "flat":
        theta, _ = flat_start(model, obs)
        lap("amplitudes")
        theta, msg = clean_up(model, obs, theta)
        lap("optimise")
    else:
        s = emulator_start(model, obs)
        theta, msg, sec, extra = s.theta, s.message, s.seconds, {"raw": s.lookup, "gap": s.search["gap"]}
    np.savez(out / f"{arm}.npz", theta=theta, seconds=json.dumps(sec), message=msg, **extra)
    print(f"[{arm}] " + ", ".join(f"{k} {v:.0f} s" for k, v in sec.items()) + f"; {msg}", flush=True)


def scores(prepared, theta):
    """chi^2 per band, integrated residual per band [sigma], log posterior, images."""
    import jax.numpy as jnp
    model, obs = prepared.model, prepared.observations
    images = [np.asarray(m, float) for m in model.predict(theta, obs)[0]]
    chi = [np.where(o.good, (m - o.flux) / o.uncertainty, 0.0) for m, o in zip(images, obs)]
    total = [np.sum((m - o.flux)[o.good]) / np.sqrt(np.sum(o.uncertainty[o.good] ** 2)) for m, o in zip(images, obs)]
    return np.array([np.sum(c ** 2) for c in chi]), np.array(total), chi


def plots(name, prepared, truth, out):
    import jax
    import jax.numpy as jnp
    import matplotlib.pyplot as plt
    model, obs, lay = prepared.model, prepared.observations, prepared.model.layout
    states, seconds = {}, {}
    p = {n: np.asarray(truth[n], float) for n in lay.free_names if n in truth}
    for n in lay.free_names:                                         # a value the truth holds in another form
        p[n] = np.broadcast_to(p[n] if p[n].size > 1 else p[n].reshape(-1)[0], lay.spec(n).shape)
    states["truth"] = lay.pack(p)
    for arm in ARMS:
        f = out / f"{arm}.npz"
        if f.exists():
            d = np.load(f)
            if "raw" in d.files:
                states["lookup_raw"] = d["raw"]
            states[arm], seconds[arm] = d["theta"], json.loads(str(d["seconds"]))
    lp, _, _ = model.build_log_posterior_fn(obs, model.components, spatial_priors=model.spatial_priors)
    lnp = jax.jit(lp.physical)
    lnpost = {k: float(lnp(jnp.asarray(v, jnp.float32))) + float(lp.physical.lnp_offset) for k, v in states.items()}
    res = {k: scores(prepared, v) for k, v in states.items()}
    n = np.array([o.ndof for o in obs])
    fields = {k: lay.unpack(v, xp=np) for k, v in states.items()}
    shared = [k for k in lay.free_names if not lay.spec(k).spatial]
    maps = [k for k in lay.free_names if lay.spec(k).spatial]

    print(f"\n{name}: {n.sum()} data" + (f"; emulator {json.loads((out / 'emulator_seconds.json').read_text()):.0f} s"))
    print(f"{'':28s}{'chi2':>9s}{'worst band [sigma]':>20s}{'log post.':>11s}{'time [s]':>10s}  shared")
    for k in states:
        t = sum(seconds.get(k, {}).values())
        print(f"{LABELS[k].replace(chr(10), ' '):28s}{res[k][0].sum():9.0f}{res[k][1][np.argmax(np.abs(res[k][1]))]:20.1f}"
              f"{lnpost[k]:11.0f}{t if k in seconds else np.nan:10.0f}  "
              + ", ".join(f"{s} {float(np.ravel(fields[k][s])[0]):.2f}" for s in shared))

    # maps: truth in the first row; the same colour range per map, from the truth
    fig, ax = plt.subplots(len(states), len(maps), squeeze=False, figsize=(3.1 * len(maps) + 1.3, 2.35 * len(states)),
                           layout="constrained")
    for j, m in enumerate(maps):
        t = fields["truth"][m]
        lo, hi = np.percentile(t, [1, 99.9])
        pad = 0.25 * (hi - lo)
        for i, k in enumerate(states):
            im = ax[i, j].imshow(fields[k][m], origin="lower", vmin=lo - pad, vmax=hi + pad, cmap="viridis")
            ax[i, j].set(xticks=[], yticks=[])
            rms = np.sqrt(np.mean((fields[k][m] - t) ** 2))
            if k != "truth":
                ax[i, j].text(0.03, 0.97, f"rms {rms:.2f}", transform=ax[i, j].transAxes, va="top", color="w", fontsize=9)
            if j == 0:
                ax[i, j].set_ylabel(LABELS[k] + f"\n$\\chi^2$ {res[k][0].sum():.0f} / {n.sum()}", fontsize=9)
        ax[0, j].set_title(f"{m}" + (f" [{lay.spec(m).units}]" if lay.spec(m).units else ""))
        fig.colorbar(im, ax=ax[:, j], shrink=0.5, extend="both")
    fig.suptitle(f"Mock {name}: starting maps")
    fig.savefig(out / "maps.png", dpi=130)

    # residual images
    show = [k for k in states if k != "truth"]
    fig, ax = plt.subplots(len(show), len(obs), squeeze=False, figsize=(1.55 * len(obs) + 1.4, 1.62 * len(show) + 0.5),
                           layout="constrained")
    for i, k in enumerate(show):
        for j, o in enumerate(obs):
            im = ax[i, j].imshow(-res[k][2][j], origin="lower", vmin=-5, vmax=5, cmap="RdBu_r")
            ax[i, j].set(xticks=[], yticks=[])
            if i == 0:
                ax[i, j].set_title(o.filter_name, fontsize=8)
        ax[i, 0].set_ylabel(LABELS[k], fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.6, label=r"(data $-$ model) / $\sigma$", extend="both")
    fig.suptitle(f"Mock {name}: residual images")
    fig.savefig(out / "residuals.png", dpi=130)

    # summary
    colour = dict(zip(["today", "optimised", "flat", "lookup_raw", "lookup"], ["0.45", "C0", "C2", "C1", "C3"]))
    fig, ax = plt.subplots(1, 4 if shared else 3, figsize=(17 if shared else 13, 4.2), layout="constrained")
    x = np.arange(len(obs))
    for q, k in enumerate(show):
        s = (q - (len(show) - 1) / 2) * 0.14
        ax[0].plot(x + s, res[k][0] / n, "o", color=colour[k], label=LABELS[k].replace("\n", " "))
        ax[1].plot(x + s, res[k][1], "o", color=colour[k])
    ax[0].plot(x, res["truth"][0] / n, "_", color="k", ms=14, label="truth")
    ax[0].axhline(1, color="0.8", lw=0.8, zorder=0)
    ax[0].set(yscale="log", ylabel=r"$\chi^2$ per datum")
    ax[0].legend(fontsize=7)
    ax[1].axhspan(-3, 3, color="0.92", zorder=0)
    ax[1].axhline(0, color="0.8", lw=0.8, zorder=0)
    ax[1].set(yscale="symlog", ylabel=r"integrated flux, (model $-$ data) / $\sigma$")
    for a in ax[:2]:
        a.set_xticks(x, [o.filter_name for o in obs], rotation=90, fontsize=8)
    steps = sorted({s for v in seconds.values() for s in v}, key=lambda s: ["dynesty", "flat start", "amplitudes", "look-up",
                                                                           "clean-up", "amplitudes + optimise", "optimise"].index(s))
    arms = [a for a in ARMS if a in seconds]
    left = np.zeros(len(arms))
    for c, s in enumerate(steps):
        w = np.array([seconds[a].get(s, 0.0) for a in arms])
        ax[2].barh(range(len(arms)), w, left=left, label=s, color=f"C{c + 4}")
        left += w
    ax[2].set_yticks(range(len(arms)), [LABELS[a] for a in arms], fontsize=8)
    ax[2].invert_yaxis()
    ax[2].set_xlabel("seconds (emulator not included)")
    ax[2].legend(fontsize=7)
    if shared:
        for i, sname in enumerate(shared):
            lo, hi = (float(np.ravel(b)[0]) for b in lay.field_bounds(sname))
            y = -i
            ax[3].plot([0, 1], [y, y], color="0.85", lw=4, zorder=0)
            ax[3].plot((float(np.ravel(fields["truth"][sname])[0]) - lo) / (hi - lo), y, "k|", ms=16, mew=2)
            for q, k in enumerate(show):
                ax[3].plot((float(np.ravel(fields[k][sname])[0]) - lo) / (hi - lo), y + 0.09 * (q - 2), "o", color=colour[k],
                           ms=5)
        ax[3].set_yticks(-np.arange(len(shared)), shared, fontsize=8)
        ax[3].set(xlabel="position within the prior (black: truth)", xlim=(-0.03, 1.03))
    fig.suptitle(f"Mock {name}: fit to the images, integrated flux, time and shared parameters")
    fig.savefig(out / "summary.png", dpi=130)
    print(f"figures in {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("mock", choices=["galaxy", "quasar"])
    ap.add_argument("--only", nargs="+", choices=ARMS, default=None, help="run these starts (default: the missing ones)")
    ap.add_argument("--plot", action="store_true", help="only make the figures of what is saved")
    a = ap.parse_args()
    out = ROOT / "tests" / f"mock_{a.mock}" / "init_comparison"
    out.mkdir(exist_ok=True)
    prepared, cfg, stage3, truth = prepare(a.mock, out)
    if not a.plot:
        for arm in a.only or [x for x in ARMS if not (out / f"{x}.npz").exists()]:
            run(arm, prepared, cfg, stage3, out)
    plots(a.mock, prepared, truth, out)


if __name__ == "__main__":
    main()
