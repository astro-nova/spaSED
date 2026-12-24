"""AGN host, the science fits: binned continuity SFH with the scattered quasar light as a free map, at the quasar itself, or none (GPU server, resumable).

    python scripts/agn_host_science.py --setup DIR --check                # first: a very short run of every step, all three models
    python scripts/agn_host_science.py --setup DIR                        # then: the three fits, one after the other; the same command continues them
    python scripts/agn_host_science.py --setup DIR --run 2                # all again, independently: another integrated fit, start and seed
    python scripts/agn_host_science.py --setup DIR --report               # figures and numbers of what is finished
    python scripts/agn_host_science.py --results FOLDER                   # results plots of a finished scripts/agn_host_light.py or agn_host_arms.py run

DIR: the working directory of the earlier fit (data/manda-agn/obj800993163492677125/pipeline_2agn), only read.
Output: tests/agn_host_science/<object>_<DIR's name>_<model>_ratios-<prior>[_run2]/; results in its figures/results_*.png and results.txt; every
finished fit together in tests/agn_host_science/compare.png.

MODELS (user, 2026-12-23 and 24)
  map      point-source quasar + a free map of scattered quasar light
  point    point-source quasar + scattered light at the quasar: a fraction 10**log_agn_f_scat of its light (AGNScatteredLight), log-uniform from
           1e-7 to 1 as in the earlier fits of this sample
  none     point-source quasar, no scattered light
All: DIR's age bins shared by the galaxy, scattered light behind dust2 only, Gaussian prior (1, 0.5) on dust2 and dust4.
  --ratios continuity  (default; user, 2026-12-24) Student t, scale 0.3, 2 degrees of freedom (Leja et al. 2019), cut at DIR's bounds: prefers a
                       constant SFR between bins
  --ratios saved       DIR's own prior on logsfr_ratios, uniform from -5 to 5: to see how much the prior matters

SAMPLER: that of the night of 2026-12-24 (arm light1 of scripts/agn_host_light.py: one ladder, summed light of 3 x 3 patches, one metric). The posterior is
the ladder's beta = 1 states without the first quarter. Development code: before using a result, check its round trips and that run 2 agrees.
In it: summed light and the lean kernel (patch_light), shared-parameter emulator look-up, warmup rounds of at least 32 sweeps, 100 reflections, stage 3 on
all parameters, dynesty side by side on the emulator. Left out: log SFH times (no tage or tau here), three metrics (no gain shown), chains without
swaps (they cannot move between two solutions, which this galaxy had; the ladder gives enough independent draws).
"""
import argparse
import copy
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agn_host_light  # noqa: F401  registers the arm light1
import agn_host_arms as aha
import numpy as np

ARM, FRACTION = "light1", "log_agn_f_scat"


def without_the_map(model, fraction):
    """``model`` without its free map of scattered light; with ``fraction``, a fraction of the point source instead, in the same channel (same dust screens)."""
    from spased import priors
    from spased.models import Model
    from spased.priors import ContinuityPrior
    from spased.priors.base import SpatialPriorSet
    from spased.spectral import AGNScatteredLight, ModelComponents
    lay, parts = model.layout, model.components
    has = lambda c, n: n in {p.name for p in getattr(c, "parameters", ())}
    quasar = [c for c in parts.components if has(c, aha.QUASAR)]
    old = [c for c in parts.components if has(c, aha.SCATTERED)]
    if len(quasar) != 1 or len(old) != 1:
        raise SystemExit("expected one point-source quasar and one map of scattered light in the set-up")
    new = []
    for c in parts.components:
        if c is old[0] and not fraction:
            continue
        n = AGNScatteredLight(source_channels=(quasar[0].channel,), channel=old[0].channel) if c is old[0] else copy.copy(c)
        n._consts = {}
        if not fraction and hasattr(c, "channel_screens"):
            n.channel_screens = {k: v for k, v in c.channel_screens.items() if k != old[0].channel}
        new.append(n)
    own = any(c.wavelength_grid() is not None for c in new)
    components = ModelComponents(new, ties=parts.ties, param_ties=parts.param_ties, wave=None if own else parts.wave,
                                 backend="jax" if "jax" in parts.xp.__name__ else "numpy")

    def entry(n):
        spec = lay.spec(n)
        return {"init": np.array(spec.init), "free": bool(spec.free), **({"prior": spec.prior} if spec.free else {})}
    params, made = {"shared": {}, "spatial": {}, "parametric": {}}, {aha.SCATTERED}
    for f in lay.derived_names:
        src = lay.derived_source(f)
        params["parametric"][f] = {"model": type(src)(), "model_params": {k: entry(n) for k, n in src.names.items()}}
        made |= {f, *src.names.values()}
    for n in lay.names:
        if n not in made:
            params["spatial" if lay.spec(n).spatial else "shared"][n] = entry(n)
    if fraction:
        params["shared"][FRACTION] = {"free": True, "init": -3.0, "prior": priors.TopHat(mini=-7.0, maxi=0.0)}
    smooth = []
    for p in SpatialPriorSet(model.spatial_priors).priors:
        if aha.SCATTERED not in p.parameter_names():
            smooth.append(p)
        elif isinstance(p, ContinuityPrior):
            left = {n: s for n, s in p.pixel_sigma.items() if n != aha.SCATTERED}
            smooth += [ContinuityPrior(pixel_sigma=left)] if left else []
        elif len(p.parameter_names()) > 1:
            raise SystemExit(f"{type(p).__name__} on {p.parameter_names()}: cannot take the scattered light out of it")
    return Model(components, params, model.pixel_grid, spatial_priors=smooth, verbose=False)


def continuity_ratios(model):
    """The Student-t prior of Leja et al. (2019) on ``logsfr_ratios``, inside the bounds it had."""
    from spased import priors
    from spased.models import Model
    lay = model.layout

    def entry(n):
        spec = lay.spec(n)
        e = {"init": np.array(spec.init), "free": bool(spec.free), **({"prior": spec.prior} if spec.free else {})}
        if n == "logsfr_ratios":
            lo, hi = (float(np.ravel(b)[0]) for b in spec.prior.bounds())
            e["prior"] = priors.ClippedStudentT(mean=0.0, scale=0.3, df=2, mini=lo, maxi=hi)
        return e
    params, made = {"shared": {}, "spatial": {}, "parametric": {}}, set()
    for f in lay.derived_names:
        src = lay.derived_source(f)
        params["parametric"][f] = {"model": type(src)(), "model_params": {k: entry(n) for k, n in src.names.items()}}
        made |= {f, *src.names.values()}
    for n in lay.names:
        if n not in made:
            params["spatial" if lay.spec(n).spatial else "shared"][n] = entry(n)
    return Model(model.components, params, model.pixel_grid, spatial_priors=model.spatial_priors, verbose=False)


def science_model(which, ratios):
    """The set-up's model -> this fit's: what agn_host_arms.py changes (dust prior, screens), then the scattered light and the ratios' prior."""
    base = aha.changed_model

    def change(model, dust, sfh):
        model = base(model, dust, sfh)
        if "logsfr_ratios" not in model.theta_index:
            raise SystemExit("the set-up has no free logsfr_ratios: not a binned SFH")
        if which != "map":
            model = without_the_map(model, fraction=which == "point")
        return continuity_ratios(model) if ratios == "continuity" else model
    return change


def check_model(model, which, ratios):
    names = set(model.theta_index)
    if (FRACTION in names, aha.SCATTERED in names) != (which == "point", which == "map"):
        raise SystemExit(f"this folder's model is not the model '{which}': use another --out")
    prior = model.layout.spec("logsfr_ratios").prior
    if ratios == "continuity" and type(prior).__name__ != "ClippedStudentT":
        raise SystemExit("this folder's model has another prior on logsfr_ratios: use another --out")
    print(f"model '{which}': {model.ndim} free values; prior on logsfr_ratios: {prior}")
    print("  shared: " + ", ".join(n for n in model.layout.free_names if not model.layout.spec(n).spatial)
          + "; maps: " + ", ".join(n for n in model.layout.free_names if model.layout.spec(n).spatial), flush=True)


def plot_sfh(model, thetas):
    """SFR in each age bin (stars formed, whole galaxy): median, 68% and 95% of the draws. None for an SFH without bins."""
    import matplotlib.pyplot as plt
    from spased.fitting.quantities import batch_fields
    stars = [c for c in model.components.components if getattr(c, "sfh", None) is not None]
    if len(stars) != 1 or "logsfr_ratios" not in model.theta_index:
        return None
    sfh = stars[0].sfh                                      # BinnedSFH (basis "ssp") holds its bins, else the stars do (basis "bins")
    rule, bins = (sfh.bins, sfh.edges({}, np)) if hasattr(sfh, "edges") else (sfh, stars[0].agebins)
    bins = np.asarray(bins, float)
    ratios = thetas[:, np.ravel(np.arange(model.ndim)[model.theta_index["logsfr_ratios"]])]
    share = np.asarray(rule.fractions({"logsfr_ratios": ratios}, bins, np), float)
    share = share / share.sum(1, keepdims=True)
    mass = np.sum(10.0 ** np.asarray(batch_fields(model, thetas)["logmass"], float).reshape(len(thetas), -1), 1)
    sfr = share * mass[:, None] / (10 ** bins[:, 1] - 10 ** bins[:, 0])
    q = np.quantile(sfr, [0.025, 0.16, 0.5, 0.84, 0.975], axis=0)
    edges = np.append(10 ** bins[:, 0], 10 ** bins[-1, 1]) / 1e9
    edges[0] = min(1e-3, edges[1] / 10)                                             # the youngest bin starts at 0: drawn from 1 Myr
    fig, ax = plt.subplots(figsize=(5.5, 3.8), layout="constrained")
    for lo, hi, a in ((0, 4, 0.15), (1, 3, 0.35)):
        ax.stairs(q[hi], edges, baseline=q[lo], fill=True, color="#257de0", alpha=a, lw=0)
    ax.stairs(q[2], edges, baseline=None, color="#257de0", lw=2)
    ax.set(xscale="log", yscale="log", xlabel="lookback time [Gyr]", ylabel="SFR [Msun / yr]", title="Star formation history: median, 68%, 95%")
    ax.spines[["top", "right"]].set_visible(False)
    return fig


def results(out, prepared, ladder, label, max_draws=2000):
    """The fit itself: maps, data / model / residual images, SEDs, corner plot, SFH; a table of the quantities in results.txt."""
    from photutils.aperture import CircularAperture
    from spased.dev import nrpt_physical as nr
    from spased.fitting.results import Result
    from spased.plotting.sed import plot_sed_breakdown
    st = nr.load_checkpoint(str(ladder))
    P = st.get("prod")
    if not P or len(P["cold"]) < 8:
        print(f"[results] {label}: no production states yet")
        return
    cold = P["cold"][len(P["cold"]) // 4:]
    cold = np.stack([cold[i] for i in np.unique(np.linspace(0, len(cold) - 1, min(max_draws, len(cold))).astype(int))]).astype(float)
    trips = nr.round_trips(np.stack(P["rep"]), len(st["betas"]))[0]
    title = f"{label}: {len(cold)} draws, {trips} round trips"

    class Draws(Result):
        def _states(self, state=None):
            return cold, None, "posterior", title
    model = prepared.model
    lay = model.layout
    res = Draws(prepared.workdir, prepared.config, prepared)
    fields = [n for n in lay.spatial_names if n in model.theta_index]
    figs = {"results_maps": res.plot_maps(fields=fields), "results_images": res.plot_thumbnails(), "results_sed": res.plot_sed(),
            "results_corner": res.plot_corner()}
    shared = [n for n in lay.free_names if not lay.spec(n).spatial]
    figs["results_corner_shared"] = res.plot_corner(parameters=shared)
    sfh = plot_sfh(model, cold)
    if sfh is not None:
        figs["results_sfh"] = sfh
    # the spectrum by component, at the quasar and 0.6 arcsec beside it, where the host and any extended scattered light show
    source, scale = lay.derived_source(aha.QUASAR), model.pixel_grid.pixel_scale
    seds = {"quasar": [], "beside": []}
    for i in np.linspace(0, len(cold) - 1, 24).astype(int):
        p = lay.unpack(cold[i], xp=np)
        y, x = (float(np.ravel(p[c])[0]) for c in source.center)
        scene = model.predict_scene(cold[i], prepared.observations, component_breakdown=True)
        seds["quasar"].append(scene.aperture_sed(CircularAperture((x, y), r=0.3 / scale)))
        seds["beside"].append(scene.aperture_sed(CircularAperture((x + 0.6 / scale, y), r=0.3 / scale)))
    for where, s in seds.items():
        figs[f"results_components_{where}"] = plot_sed_breakdown(s, rest_frame=False)
    aha.save_figures(out, **{k: f for k, f in figs.items() if f is not None})
    qs, X, *_ = res._quantity_values()
    rows = [(q.label, X[:, j]) for j, q in enumerate(qs)]
    for n in shared:
        v = cold[:, np.ravel(np.arange(model.ndim)[model.theta_index[n]])]
        rows += [(n if v.shape[1] == 1 else f"{n}[{k}]", v[:, k]) for k in range(v.shape[1])]
    text = [title, f"{'':44s}{'median':>10s}{'16%':>10s}{'84%':>10s}"]
    text += [f"{n[:43]:44s}" + "".join(f"{v:10.3f}" for v in np.quantile(x, [0.5, 0.16, 0.84])) for n, x in rows]
    (out / "results.txt").write_text("\n".join(text) + "\n")
    print("\n" + "\n".join(text), flush=True)
    np.savez(out / "results_draws.npz", trips=trips, **{n: x for n, x in rows})


def compare(folder, check):
    """Every finished fit in ``folder``: the same quantity's posterior in one panel. Printed: the gap between runs of one model, in posterior sd."""
    import matplotlib.pyplot as plt
    files = sorted(folder.glob("*/check/results_draws.npz" if check else "*/results_draws.npz"))
    if len(files) < 2:
        return
    fits = {(f.parent.parent if check else f.parent).name: dict(np.load(f)) for f in files}
    short = {k: k.split("pipeline_2agn_")[-1] for k in fits}
    names = list(dict.fromkeys(n for d in fits.values() for n in d if n != "trips"))
    fig, axes = plt.subplots(-(-len(names) // 5), 5, figsize=(15, 2.5 * -(-len(names) // 5)), layout="constrained", squeeze=False)
    for ax in axes.flat[len(names):]:
        ax.set_visible(False)
    for n, ax in zip(names, axes.flat):
        have = {k: d[n] for k, d in fits.items() if n in d}
        lo, hi = np.min([x.min() for x in have.values()]), np.max([x.max() for x in have.values()])
        for k, x in have.items():
            i = sorted({s.removesuffix("_run2") for s in short.values()}).index(short[k].removesuffix("_run2"))
            ax.hist(x, np.linspace(lo, hi + 1e-9, 40), density=True, histtype="step", lw=1.6, color=f"C{i}", ls="--" if k.endswith("_run2") else "-",
                    label=f"{short[k]} ({int(fits[k]['trips'])} round trips)")
        ax.set_title(n, fontsize=9)
        ax.set_yticks([])
        ax.spines[["top", "right", "left"]].set_visible(False)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, fontsize=8, frameon=False)
    fig.savefig(folder / ("compare_check.png" if check else "compare.png"), dpi=120)
    plt.close(fig)
    print(f"\nall fits together: {folder / ('compare_check.png' if check else 'compare.png')}")
    for k in fits:
        if k + "_run2" in fits:
            a, b = fits[k], fits[k + "_run2"]
            gap = {n: abs(a[n].mean() - b[n].mean()) / max(np.sqrt((a[n].var() + b[n].var()) / 2), 1e-12) for n in names if n in a and n in b}
            worst = max(gap, key=gap.get)
            print(f"  {short[k]}, run 1 against run 2: largest gap {gap[worst]:.2f} sd ({worst})" + ("" if gap[worst] < 0.5 else "   <-- they disagree"))


def run(a, which):
    from spased.dev import fast_emulator, nrpt_physical as nr, patch_light
    setup = a.setup.resolve()
    out = (a.out or aha.ROOT / "tests" / "agn_host_science") / (f"{setup.parent.name}_{setup.name}_{which}_ratios-{a.ratios}"
                                                                 + ("" if a.run == 1 else f"_run{a.run}"))
    base = aha.changed_model
    aha.changed_model = science_model(which, a.ratios)
    try:
        prepared, start = aha.stages(setup, out, a.allow_zero_offsets, "gauss", "saved", read_only=a.report, seed=a.run - 1)
    finally:
        aha.changed_model = base
    check_model(prepared.model, which, a.ratios)
    folder = out / "check" if a.check else out
    folder.mkdir(parents=True, exist_ok=True)
    path, sweeps = folder / f"ladder_{ARM}.pkl", 16 if a.check else a.sweeps
    if not a.report:
        print(f"\n=== model '{which}': up to {sweeps} production sweeps, {a.hours:g} h", flush=True)
        with fast_emulator.enabled(shared=True), patch_light.in_driver(prepared.observations, prepared.model, patch=3):
            nr.run_nrpt(aha.make_target(prepared, start), dataclasses.replace(aha.settings(ARM, sweeps, a.check, None), seed=a.run), init_theta=start.astype(np.float32),
                        checkpoint_path=str(path), time_budget=3600 * a.hours)
    if a.check:
        print("(--check: far too short for its numbers to mean anything)")
    if path.exists():
        aha.report(folder, prepared, start)
        results(folder, prepared, path, f"AGN host, scattered light: {which}")


def main():
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--setup", type=Path, help="the earlier fit's working directory (read only)")
    a.add_argument("--models", nargs="+", default=["map", "point", "none"], choices=("map", "point", "none"), help="run in this order")
    a.add_argument("--ratios", choices=("saved", "continuity"), default="continuity", help="prior on logsfr_ratios")
    a.add_argument("--run", type=int, default=1, choices=(1, 2), help="2: an independent repeat")
    a.add_argument("--hours", type=float, default=5.0, help="per model and call, warmup included")
    a.add_argument("--sweeps", type=int, default=12288, help="production sweeps; larger continues a finished fit")
    a.add_argument("--out", type=Path, default=None, help="parent folder of the fits")
    a.add_argument("--allow-zero-offsets", action="store_true")
    a.add_argument("--check", action="store_true")
    a.add_argument("--report", action="store_true")
    a.add_argument("--results", type=Path, metavar="FOLDER", help="only the results plots of a finished ladder in this folder")
    a = a.parse_args()
    if a.results:
        from spased.fitting import load_result
        stages = a.results / "stages" if (a.results / "stages").exists() else a.results.parent / "stages"
        prepared = load_result(str(stages), 1)
        ladder = next((f for f in (a.results / "ladder_light1.pkl", a.results / "ladder_log1.pkl") if f.exists()), None)
        if ladder is None:
            raise SystemExit(f"no ladder_light1.pkl or ladder_log1.pkl in {a.results}")
        results(a.results, prepared, ladder, f"{a.results.name}, {ladder.stem}")
        return
    if a.setup is None:
        raise SystemExit("give --setup DIR, or --results FOLDER")
    failed = []
    for which in a.models:
        try:
            run(a, which)
        except (Exception, SystemExit) as err:                    # the other model still gets its time
            if len(a.models) == 1:
                raise
            import traceback
            traceback.print_exc()
            failed.append(f"{which}: {err}")
    compare(a.out or aha.ROOT / "tests" / "agn_host_science", a.check)
    if failed:
        raise SystemExit("FAILED " + "; ".join(failed))


if __name__ == "__main__":
    main()
