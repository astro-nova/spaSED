"""AGN host, two ladders from scratch with log SFH times: one and three metrics per slot (GPU server, resumable).

    python scripts/agn_host_arms.py --setup DIR --check     # first: the set-up, stages 1-3 with figures, a very short run of every step
    python scripts/agn_host_arms.py --setup DIR --hours 6   # then: both ladders, at most this long EACH; same command to continue
    python scripts/agn_host_arms.py --setup DIR --report    # figures and numbers of what is finished (CPU, safe while it runs)

DIR: the working directory of an earlier fit (its stage 1 holds the model and the observations as they were fitted), e.g.
data/manda-agn/obj800993163492677125/pipeline_2agn: point-source quasar + a free map of scattered quasar light + stars with 3 age bins.
It is only read. Default output: tests/agn_host_arms/<object>_<DIR's name>_sfh-delayed_dust-gauss_scat-dust2/ (--out); figures in its figures/.

What differs from that fit (user, 2026-12-23)
  star formation    delayed tau (tage uniform from 0.005 Gyr to the age of the universe, tau uniform from 0.1 to 10 Gyr, as in the earlier
                    delayed-tau fits of this sample) instead of the age bins (--sfh saved: as in DIR)
  dust prior        dust2 (galaxy and quasar) and dust4 (the quasar's own screen, on top of dust2): Gaussian, mean 1 and sd 0.5, cut at the
                    old bounds, instead of uniform (--dust uniform: as before)
  scattered light   passes through the galaxy's dust (dust2), no longer unattenuated; not through dust4
  stage 2           dynesty on the emulator, a quarter of its live points moving side by side (its own parallel mode)
  stage 3           the present default: amplitudes, then every parameter optimised together
  sampler           the faster emulator in every ladder (same function), warmup rounds of at least 32 sweeps

WHAT EACH STEP ADDS (figures/gains.png)
  faster emulator   the same function, so it changes the time per sweep and nothing else: the same 16 chains on the frozen ladder, timed for two
                    sweeps with the standard emulator and with the faster one (cheaper gradient, shared parameters looked up once)
  log time          ladder lin1 -> log1: tage and tau sampled in their logarithm (same priors). lin1 is not run unless asked for (--arms lin1): the
                    linear runs of November made no round trip on this kind of model
  three metrics     ladder log1 -> log3: three metrics per slot instead of one
The ladders share start, seed, settings and target. Gains per sweep are the sampler's, gains per hour include its cost.

READING, fixed beforehand (the front test case, exact answer known, predicts 3.5x more round trips for log time and 1.4x more for three metrics)
  round trips      an arm with 0 has not connected the prior to beta = 1. One run per arm: the error bars are counting errors only
  beta = 1         do the arms agree (centres within 0.5 posterior sd)? They share a start, so agreement alone does not show
                   independence of it: read it with the share of beta = 1 states that came down from the prior
"""
import argparse
import contextlib
import copy
import functools
import json
import os
import sys
import time
from pathlib import Path

if "--report" in sys.argv:
    os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")                      # before JAX is imported
os.environ.setdefault("MPLBACKEND", "Agg")
import scipy.optimize, scipy.sparse.csgraph, scipy.cluster.vq, scipy.special             # noqa: E401,F401  before JAX (kernel crash otherwise)
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
ARMS = {"log1": (True, 1), "log3": (True, 3), "lin1": (False, 1)}             # (sample tage and tau in log, metrics per slot), in running order
DUST = {"gauss": (1.0, 0.5), "uniform": None}     # mean and sd of the prior on dust2 and dust4
COLOR = {"lin1": "#8a8a8a", "log1": "#257de0", "log3": "#f47230"}              # also the order of the steps
QUASAR, SCATTERED = "log_lagn_5500", "log_lagn_5500_scat"     # amplitudes: the point source, the map of scattered light


def label(arm, log=True):
    time_, k = ARMS[arm]
    return (("log time, " if time_ else "linear time, ") if log else "") + ("1 metric" if k == 1 else f"{k} metrics")


def log_times(model):
    """Declare ln tage and ln tau on a model saved before the library did (the SFH's own present declaration), if it has them."""
    for c in model.components.components:
        if getattr(c, "sfh", None) is None or "tage" not in model.theta_index:
            continue
        want = {p.name: p.coordinate for p in type(c.sfh)().parameters if p.coordinate}
        for owner in (c, c.sfh):
            for p in owner.parameters:
                if p.name in want:
                    object.__setattr__(p, "coordinate", want[p.name])
    got = dict(model.components.sampling_coordinates())
    if any(n in model.theta_index and got.get(n) != "log" for n in ("tage", "tau")):
        raise SystemExit(f"tage and tau are not declared in log: {got}")


def scattered_screens(components):
    """``(dust stage, channel of the scattered light, its screens)``; the channel is None for a model without scattered light."""
    dust = [c for c in components.components if hasattr(c, "channel_screens")]
    scat = [c.channel for c in components.components
            if type(c).__name__ == "AGNScatteredLight" or SCATTERED in {p.name for p in getattr(c, "parameters", ())} and hasattr(c, "channel")]
    if len(dust) != 1 or len(scat) > 1:
        raise SystemExit(f"expected one dust stage and at most one scattered component, found {len(dust)} and {scat}")
    return dust[0], scat[0] if scat else None, tuple(dust[0].channel_screens.get(scat[0], ("diffuse",))) if scat else None


def behind_dust2(components):
    """The spectral model with the scattered light behind the galaxy's own screen (dust2) only; the given one is not changed."""
    from spased.spectral import ModelComponents
    dust, channel, _ = scattered_screens(components)
    if channel is None:
        return components
    new = []
    for c in components.components:
        n = copy.copy(c)
        n._consts = {}
        if c is dust:
            n.channel_screens = {**c.channel_screens, channel: ("diffuse",)}
        new.append(n)
    own = any(c.wavelength_grid() is not None for c in new)
    return ModelComponents(new, ties=components.ties, param_ties=components.param_ties, wave=None if own else components.wave,
                           backend="jax" if "jax" in components.xp.__name__ else "numpy")


def delayed_tau(components):
    """``(components with a delayed-tau SFH, names of the SFH parameters it replaces)``; the stars keep their other settings."""
    from spased.spectral import DelayedTauSFH, ModelComponents, SSPStars
    stars = [c for c in components.components if getattr(c, "sfh", None) is not None]
    if len(stars) != 1:
        raise SystemExit(f"expected one stellar component with an SFH, found {len(stars)}")
    old = stars[0]
    if isinstance(old.sfh, DelayedTauSFH):
        return components, ()
    new = SSPStars(basis="ssp", sfh=DelayedTauSFH(), zinterp=old.zinterp, max_resolution=old.max_resolution, t_esc_yr=old.t_esc_yr,
                   name=old.name)
    comps = []
    for c in components.components:
        n = new if c is old else copy.copy(c)
        n._consts = {}
        comps.append(n)
    return (ModelComponents(comps, ties=components.ties, param_ties=components.param_ties,
                            backend="jax" if "jax" in components.xp.__name__ else "numpy"), tuple(p.name for p in old.sfh.parameters))


def changed_model(model, kind, sfh):
    """The saved model with the scattered light behind dust2, the chosen prior on dust2 and dust4 (inside their old bounds) and the chosen SFH."""
    from spased import priors
    from spased.models import Model
    from spased.utils.cosmology import age_of_universe_yr
    lay = model.layout
    components, replaced = delayed_tau(model.components) if sfh == "delayed" else (model.components, ())
    top = float(age_of_universe_yr(float(np.ravel(lay.spec("zred").init)[0]))) / 1e9
    times = {"tage": {"free": True, "init": 0.5 * top, "prior": priors.TopHat(mini=0.005, maxi=top)},
             "tau": {"free": True, "init": 1.0, "prior": priors.TopHat(mini=0.1, maxi=10.0)}}

    def entry(n):
        spec = lay.spec(n)
        e = {"init": np.array(spec.init), "free": bool(spec.free)}
        if spec.free:
            e["prior"] = spec.prior
            if n in ("dust2", "dust4") and DUST[kind] is not None:
                lo, hi = (float(np.ravel(v)[0]) for v in spec.prior.bounds())
                e["prior"] = priors.ClippedNormal(mean=DUST[kind][0], sigma=DUST[kind][1], mini=lo, maxi=hi)
        return e
    params, made = {"shared": {}, "spatial": {}, "parametric": {}}, set()
    for f in lay.derived_names:
        src = lay.derived_source(f)
        params["parametric"][f] = {"model": type(src)(), "model_params": {k: entry(n) for k, n in src.names.items()}}
        made |= {f, *src.names.values()}
    for n in lay.names:
        if n in replaced:
            params["shared"].update(times)
        elif n not in made:
            params["spatial" if lay.spec(n).spatial else "shared"][n] = entry(n)
    new = Model(behind_dust2(components), params, model.pixel_grid, spatial_priors=model.spatial_priors, verbose=False)
    want = [n for n in lay.free_names if n not in replaced]
    if [n for n in new.layout.free_names if not (replaced and n in times)] != want:
        raise SystemExit(f"the rebuilt model's parameters {new.layout.free_names} do not follow the saved model's {lay.free_names}")
    return new


def check_model(model, kind, sfh):
    """The model in use really has the chosen SFH, dust prior and screens (a folder made with others must not be continued)."""
    if sfh == "delayed" and not {"tage", "tau"} <= set(model.theta_index):
        raise SystemExit("this folder's model has no tage and tau: use another --out")
    for n in ("dust2", "dust4"):
        pr = model.layout.spec(n).prior
        have = (float(np.ravel(pr.params["mean"])[0]), float(np.ravel(pr.params["sigma"])[0])) if type(pr).__name__ == "ClippedNormal" else None
        if have != DUST[kind]:
            raise SystemExit(f"{n} has the prior {pr}, not the one asked for (--dust {kind}): use another --out")
        print(f"prior on {n}: {pr}")
    _, channel, screens = scattered_screens(model.components)
    if channel is not None and screens != ("diffuse",):
        raise SystemExit(f"the scattered light ({channel}) has the screens {screens}, not dust2 alone: use another --out")
    print("scattered light: " + ("none in this model" if channel is None else f"{channel}, behind dust2 only"))


def observation_set(old):
    """The saved bands as an ObservationSet (maggies; the uncertainty before the error floor, which is applied once)."""
    from spased.observation import ObservationSet
    out = ObservationSet()
    for o in old:
        out.add_band(name=getattr(o, "name", None) or o.filter_name, image=np.asarray(o.flux), uncertainty=np.asarray(o.input_uncertainty()),
                     mask=~np.asarray(o.good), psf=np.asarray(o.psf), filter=getattr(o, "_filter", None) or o.filter,
                     pixel_scale=o.pixel_scale, psf_supersampling=o.pixel_scale / o.model_pixel_scale, flux_unit="maggies",
                     error_floor=o.error_floor, spatial_offset=tuple(getattr(o, "spatial_offset", (0.0, 0.0))),
                     allow_partial_overlap=bool(getattr(o, "allow_partial_overlap", False)))
    return out


def save_figures(out, **figs):
    import matplotlib.pyplot as plt
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name, f in figs.items():
        f = f if hasattr(f, "savefig") else np.ravel(f)[0].figure               # a figure, or the axes drawn on it
        f.savefig(folder / f"{name}.png", dpi=120, bbox_inches="tight")
        plt.close(f)
    print(f"figures in {folder}: " + ", ".join(figs), flush=True)


def stage_figures(out, names, result):
    """A stage's own report: its figures to the figures folder, its tables to figures/stages.txt."""
    with open(out / "figures" / "stages.txt", "a") as f, contextlib.redirect_stdout(f):
        figs = result.report()
    names = list(names) if len(names) == len(figs) else [f"{names[0]}_{i}" for i in range(len(figs))]
    save_figures(out, **dict(zip(names, figs)))


def component_figures(out, prepared, theta):
    """The start's spectrum split into stars and quasar components, at the quasar and at the peak of the stellar mass (r = 0.3 arcsec)."""
    from photutils.aperture import CircularAperture
    from spased.plotting.sed import plot_sed_breakdown
    model, figs = prepared.model, {}
    p = {k: np.asarray(v, float) for k, v in model.layout.unpack(theta, xp=np).items()}
    mass = p["logmass"].reshape(model.layout.grid_shape)
    at = {"quasar": tuple(float(np.ravel(p[c])[0]) for c in model.layout.derived_source(QUASAR).center),
          "mass_peak": np.unravel_index(np.argmax(mass), mass.shape)}
    scene = model.predict_scene(theta, prepared.observations, component_breakdown=True)
    for where, (y, x) in at.items():
        sed = scene.aperture_sed(CircularAperture((float(x), float(y)), r=0.3 / model.pixel_grid.pixel_scale))
        figs[f"3_start_components_{where}"] = plot_sed_breakdown(sed, rest_frame=False)
    save_figures(out, **figs)


def look(old, obs, out):
    """What will be fitted: a table and thumbnails for the user to check. Returns the resampled bands without an offset."""
    import matplotlib.pyplot as plt
    print(f"{'band':12s}{'pixels':>10s}{'scale':>8s}{'offset y, x [arcsec]':>24s}{'floor':>7s}{'used':>7s}{'AB mag':>8s}{'S/N':>7s}")
    bad = []
    fig, ax = plt.subplots(2, len(old), figsize=(2.1 * len(old), 4.4), squeeze=False, layout="constrained")
    for j, o in enumerate(old):
        f, u, g = np.asarray(o.flux, float), np.asarray(o.uncertainty, float), np.asarray(o.good)
        off, name = tuple(float(v) for v in getattr(o, "spatial_offset", (0.0, 0.0))), getattr(o, "name", None) or o.filter_name
        tot = f[g].sum()
        if not np.isclose(o.pixel_scale, o.model_pixel_scale, rtol=1e-3) and off == (0.0, 0.0):
            bad.append(name)
        print(f"{name:12s}{f.shape[0]:>5d}x{f.shape[1]:<4d}{o.pixel_scale:8.3f}{off[0]:>14.3f},{off[1]:7.3f}{o.error_floor or 0:7.2f}{g.mean():7.0%}"
              f"{-2.5 * np.log10(tot) if tot > 0 else np.nan:8.2f}{tot / np.sqrt(np.sum(u[g] ** 2)):7.0f}")
        for p, z, t in ((ax[0, j], np.arcsinh(np.where(g, f / u, np.nan)), name), (ax[1, j], np.where(g, 0.0, 1.0), "masked")):
            p.imshow(z, origin="lower", cmap="inferno" if t == name else "Greys")
            p.set(title=t, xticks=[], yticks=[])
    save_figures(out, data=fig)
    return bad


def make_target(prepared, start):
    from spased.dev import smc_mutation as sm
    model = prepared.model
    model.set_parameters(start)
    return sm.scene_target(prepared.observations, model, model.components, model.spatial_priors, preconditioners="identity", slices=False,
                           verbose=0)


def against_old_run(prepared, setup):
    """The set-up's own model (before the changes) on the data as rebuilt here, against the ln L stored with its last run: equal up to a
    constant when the data, the emulator and the library's forward model are what they were. The new model must differ, so it cannot show this."""
    import jax
    import jax.numpy as jnp
    from types import SimpleNamespace
    from spased.dev import nrpt_physical as nr
    from spased.fitting import load_result
    f = setup / "nrpt_physical.pkl"
    if not f.exists():
        print("[target] no nrpt_physical.pkl in the set-up: not compared with the last run")
        return
    old = load_result(str(setup), 1).model
    P = nr.load_checkpoint(str(f)).get("prod") or {}
    if not P.get("cold") or np.shape(P["cold"][0]) != (old.ndim,):
        print("[target] the last run's states do not have this model's parameters: not compared")
        return
    at = P.get("cold_sweep") or list(range(len(P["cold"])))
    pick = np.linspace(0, len(P["cold"]) - 1, 8).astype(int)
    X = np.stack([P["cold"][i] for i in pick])
    bands = {o.filter_name: o for o in prepared.observations}       # now ordered by wavelength; the saved emulator keeps its own order
    order = list(bands) if old.emulator is None else list(old.emulator.band_names)
    if set(order) != set(bands):
        print(f"[target] NOT compared with the last run: it had the bands {order}, the data have {list(bands)}")
        return
    try:
        target = make_target(SimpleNamespace(model=old, observations=[bands[n] for n in order]), X[0])
        new = np.asarray(jax.jit(jax.vmap(target["V_theta"]))(jnp.asarray(X, jnp.float32)), float)
    except (ValueError, TypeError, AttributeError, KeyError) as err:
        print(f"[target] NOT compared with the last run: its saved model does not evaluate in the present library ({err})")
        return
    was = np.array([P["V"][at[i]][-1] for i in pick])
    d = new - was
    print(f"[target] the old model on this data, ln L against the last run's at 8 of its states: constant offset {d.mean():.1f}, scatter "
          f"{d.std():.2f} (its ln L varies by {was.std():.1f} between them)")
    if d.std() > 1.0:
        print("[target] WARNING: scatter above 1: the data, emulator or forward model changed since the last run. Find out before the long run")


def stages(setup, out, allow_zero, dust="gauss", sfh="delayed", read_only=False, seed=0):
    """Stage 1 rebuilt from the saved model and data, stages 2-3 redone, each with its figures. The stage functions compare the data, model and
    settings with what is saved and load only what matches; ``read_only`` (--report) loads what is there and changes nothing. Another ``seed``:
    another integrated fit, so another start."""
    from spased import priors
    from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model, fit_integrated, initialize_model,
                                integrated, load_result)
    wd = out / "stages"
    if read_only:
        prepared, initial = load_result(str(wd), 1), load_result(str(wd), 3)
        log_times(prepared.model)
        check_model(prepared.model, dust, sfh)
        return prepared, np.asarray(initial.best_start, float)
    old = load_result(str(setup), 1)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    (out / "figures" / "stages.txt").write_text("")
    obs = observation_set(old.observations)
    bad = look(list(old.observations), obs, out)
    if bad and not allow_zero:
        raise SystemExit(f"\nSTOP: {', '.join(bad)} are resampled to their native pixels but have no spatial_offset. In the runs of 2026-11-24 the "
                         "offsets (up to 0.1 arcsec) had been dropped by the notebook. Use the set-up made from the corrected data, or add "
                         "--allow-zero-offsets if zero is right for these bands.")
    if QUASAR not in old.model.layout.derived_names:
        raise SystemExit("the saved model has no parametric point source for the AGN: this script is for that model only")
    model = changed_model(old.model, dust, sfh)
    log_times(model)
    check_model(model, dust, sfh)
    lay, n_pix = model.layout, model.layout.n_pix
    source = lay.derived_source(QUASAR)
    # one-zone totals: from the per-pixel lower bound times the number of pixels (a smaller total could not be spread over the map); the
    # quasar keeps its own prior, and the scattered light is not brighter than the quasar's upper bound
    top = {"logmass": 13.0, SCATTERED: float(np.ravel(lay.spec(source.luminosity).prior.bounds()[1])[0])}
    totals = {n: priors.TopHat(mini=float(np.min(lay.spec(n).prior.bounds()[0])) + np.log10(n_pix), maxi=t) for n, t in top.items() if n in lay}
    cfg = FitConfig(science=ScienceConfig(integrated_error_floor=0.02, integrated_prior_mapping=totals),
                    inference=InferenceConfig.from_dict({}, seed=int(seed), source="agn_host_arms.py"),
                    execution=ExecutionConfig(workdir=str(wd), max_call_minutes=180, max_total_hours=6))
    prepared = prepare_model(obs, model=model, emulator="build", config=cfg)
    prepared.model.verbose = True                                   # stages 2-3 show their progress only then (also on a stage 1 read back)
    stage_figures(out, ["1_data", "1_integrated_photometry", "1_emulator"], prepared)
    one_at_a_time = integrated.run_nested
    integrated.run_nested = functools.partial(one_at_a_time, batch=int(cfg.inference["integrated"]["nlive"]) // 4)
    try:
        fit = fit_integrated(prepared, use_emulator=True)
    finally:
        integrated.run_nested = one_at_a_time
    stop = fit.nested["stop"]
    print(f"dynesty: {stop['ncall']} likelihood calls in {stop['seconds']:.0f} s ({stop['ncall'] / stop['seconds']:.0f} per second); "
          f"{fit.forward_model}")
    stage_figures(out, ["2_integrated_sed", "2_integrated_corner"], fit)
    centre = {n: float(np.ravel(model.params[n])[0]) for n in source.center}
    print(f"AGN centre before stage 3 [model pixels]: {centre}", flush=True)
    initial = initialize_model(prepared, fit, custom_init_map=centre, config=cfg)
    o = initial.outcomes[initial.best_index]
    print(f"stage 3: ln P {o['lnp_before']:.1f} -> {o['lnp_after']:.1f} ({o['message']})")
    stage_figures(out, ["3_start_maps", "3_start_images", "3_start_sed"], initial)
    start = np.asarray(initial.best_start, float)
    component_figures(out, prepared, start)
    log_times(prepared.model)
    return prepared, start


def lay_index(model, name):
    """The entries of parameter ``name`` in theta."""
    return np.arange(model.ndim)[model.theta_index[name]].ravel()


def settings(arm, sweeps, check, log):
    from spased.dev import nrpt_physical as nr
    return nr.NRPTSettings(n_rounds=2 if check else 10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2, batch_size=16, resident=True,
                           rungs_per_band=3, record_warmup=False, keep_every=1, snapshot_every=None if check else 128, n_production=int(sweeps),
                           seed=1, coordinates="declared" if log and ARMS[arm][0] else "physical", min_round_sweeps=4 if check else 32, n_metrics=ARMS[arm][1])


EMULATORS = {"standard": None, "faster": {"shared": True}}


def time_emulators(run_dir, prepared, start, st, sweeps=2):
    """Seconds per sweep of the same 16 chains, spread over the temperatures of the finished ladder ``st``, with each emulator. The chains
    differ only by rounding, so this ratio is all the emulator adds. The first sweep (compilation) is not counted."""
    from spased.dev import fast_emulator, nrpt_physical as nr
    f = run_dir / "emulator_timing.json"
    if f.exists():
        return
    rungs = np.linspace(1, len(st["betas"]) - 1, 16).round().astype(int)
    out = {}
    for name, how in EMULATORS.items():
        tmp = run_dir / "timing.pkl"
        tmp.unlink(missing_ok=True)
        with fast_emulator.standard() if how is None else fast_emulator.enabled(**how):
            target = make_target(prepared, start)
            run = functools.partial(nr.run_fixed_beta, target, st, rungs, np.asarray(st["theta"])[rungs], checkpoint_path=str(tmp), verbose=0,
                                    progress=False)
            first = run(1)["seconds"]
            fx = run(1 + sweeps)
        out[name] = {"s_per_sweep": (fx["seconds"] - first) / sweeps, "accept": float(np.mean(fx["rec"]["accp"]))}
        tmp.unlink(missing_ok=True)
        print(f"[emulator] {name}: {out[name]['s_per_sweep']:.3f} s per sweep of 16 chains, acceptance {out[name]['accept']:.2f}", flush=True)
    f.write_text(json.dumps(out))


def gains(out, runs, log):
    """What each step added: time per sweep (emulator), then round trips and independent draws per sweep and per hour (one ladder per step)."""
    import matplotlib.pyplot as plt
    from spased.dev import nrpt_physical as nr
    arms = [a for a in COLOR if a in runs]
    fig, ax = plt.subplots(1, 5, figsize=(19, 3.6), layout="constrained")
    f = out / "emulator_timing.json"
    if f.exists():
        t = json.loads(f.read_text())
        ms = [1e3 * v["s_per_sweep"] for v in t.values()]
        ax[0].barh(list(t), ms, color=["#c9c9c9", "#4a4a4a"])
        for i, m in enumerate(ms):
            ax[0].text(m, i, f" {m:.0f} ms" + (f" ({ms[0] / m:.1f}x)" if i else ""), va="center", fontsize=9)
        ax[0].margins(x=0.35)
        ax[0].invert_yaxis()
        print("\nWhat each step added\n  emulator, time per sweep: " + ", ".join(f"{k} {ms[0] / m:.1f}x" for k, m in zip(t, ms)))
    ax[0].set(title="Faster emulator: time per sweep", xlabel="ms, the same 16 chains")
    rows = {}
    for a in arms:
        P = runs[a]["prod"]
        n, hours = len(P["V"]), max(runs[a]["seconds"] - float(P["t0"]), 1e-9) / 3600
        X = np.stack(P["S"]).astype(float)[n // 4:, -1]
        draws = [len(x) / (2 * max(nr.tau_profile(x)["tau_max"], 0.5)) for x in X.T if len(x) >= 16 and x.std() > 0]
        trips = nr.round_trips(np.stack(P["rep"]), len(runs[a]["betas"]))[0]
        rows[a] = dict(trips=trips, n=n, hours=hours, draws=min(draws) * n / len(X) if draws else np.nan)
    for j, (what, title) in enumerate((("trips", "Round trips"), ("draws", "Independent draws at beta = 1, slowest quantity"))):
        for i, (per, unit) in enumerate((("n", "per 1,000 sweeps"), ("hours", "per hour"))):
            b = ax[1 + 2 * j + i]
            scale = {a: (1e3 if per == "n" else 1.0) / rows[a][per] for a in arms}
            err = [np.sqrt(rows[a][what]) * scale[a] for a in arms] if what == "trips" else None
            b.bar([label(a, log).replace(", ", "\n") for a in arms], [rows[a][what] * scale[a] for a in arms], yerr=err, color=[COLOR[a] for a in arms])
            b.set_title(f"{title}\n{unit}", fontsize=9)
            if what == "draws" and any(rows[a]["trips"] == 0 for a in arms):
                b.set_xlabel("without round trips these are draws of the start's region only", fontsize=7)
    for b in ax:
        b.spines[["top", "right"]].set_visible(False)
    for a, c in zip(arms, arms[1:]):
        line = f"  {label(a, log)} -> {label(c, log)}: "
        for what, name in (("trips", "round trips"), ("draws", "independent draws")):
            r = [(rows[c][what] / rows[c][per]) / (rows[a][what] / rows[a][per]) if rows[a][what] else np.nan for per in ("n", "hours")]
            line += (f"{name} x{r[0]:.1f} per sweep, x{r[1]:.1f} per hour; " if np.isfinite(r[0]) else f"{name} {rows[a][what]:.0f} -> {rows[c][what]:.0f}; ")
        print(line)
    save_figures(out, gains=fig)


def report(out, prepared, start):
    import matplotlib.pyplot as plt
    from spased.dev import nrpt_physical as nr
    runs = {}
    for arm in ARMS:
        f = out / f"ladder_{arm}.pkl"
        if f.exists():
            st = nr.load_checkpoint(str(f))
            if st.get("prod") and len(st["prod"]["V"]) >= 4:
                runs[arm] = st
            else:
                print(f"{label(arm)}: warmup, round {st['round']}, {len(st['betas'])} temperatures")
    if not runs:
        print("no production sweeps yet")
        return
    runs = {a: runs[a] for a in COLOR if a in runs}
    names = [n[5:] for n in nr.summary_names(make_target(prepared, start)) if n.startswith("mean ")]
    shown = "tage" if "tage" in names else "dust2"             # without an age: the dust that separated the last run's two solutions
    k, log = names.index(shown), "tage" in names
    fig = plt.figure(figsize=(15, 9), layout="constrained")
    grid = fig.add_gridspec(3, max(len(names), 4))
    cold, axes = {}, [fig.add_subplot(grid[0, :grid.ncols // 2]), fig.add_subplot(grid[0, grid.ncols // 2:]),
                      fig.add_subplot(grid[1, :grid.ncols // 2]), fig.add_subplot(grid[1, grid.ncols // 2:])]
    for arm, st in runs.items():
        P, b = st["prod"], np.asarray(st["betas"])
        n, N = len(P["V"]), len(b)
        S, rep = np.stack(P["S"]).astype(float), np.stack(P["rep"])
        trips = nr.round_trips(rep, N)[0]
        rej = 1 - np.nanmean(np.stack(P["swap"]).astype(float), 0)
        ideal = n / (2 + 2 * np.sum(rej / np.maximum(1 - rej, 1e-3)))
        prior = np.stack(P["origin"])[:, -1] != 0
        acc = np.stack(P["accp"]).mean(0)
        warm = float(P["t0"]) / 3600
        prod = max(st["seconds"] / 3600 - warm, 1e-9)
        print(f"{label(arm, log)}: {n} production sweeps, {N} temperatures, barrier {rej.sum():.1f}; {trips} round trips (ideal {ideal:.0f}), "
              f"{trips / prod:.1f} per hour; {warm:.2f} h warmup + {prod:.2f} h; worst swap rejection {rej.max():.2f} at beta {b[rej.argmax() + 1]:.2g}; "
              f"lowest acceptance {acc[1:].min():.2f} at beta {b[1 + acc[1:].argmin()]:.2g}, at beta = 1 {acc[-1]:.2f}, divergent there "
              f"{np.stack(P['ediv'])[:, -1].mean():.3f}; beta = 1 held by states from the prior {prior.mean():.0%} of the time")
        last, came = np.zeros(N, int), np.zeros((2, N))                              # where each replica was last: hot (1) or cold (-1) end
        for r in rep:
            last[r[0]], last[r[-1]] = 1, -1
            came += np.stack([last[r] == 1, last[r] != 0])
        c = dict(c=COLOR[arm], label=label(arm, log), marker="o", ms=3, lw=1.5)
        axes[0].plot(b[1:], (came[0] / np.maximum(came[1], 1))[1:], **c)
        axes[1].plot(b[1:], np.median(S[:, 1:, k], 0), **c)
        axes[1].fill_between(b[1:], *np.quantile(S[:, 1:, k], (0.16, 0.84), axis=0), color=COLOR[arm], alpha=0.15, lw=0)
        axes[2].plot(b[1:], acc[1:], **c)
        axes[3].plot(b[1:], rej, **c)
        cold[arm] = S[n // 4:, -1, :len(names)]
    for a, t, y in zip(axes, ("Where is the ladder blocked? (a step = a front)", f"{shown} along the ladder (median, 68%)", "Acceptance within each temperature",
                              "Swap rejection with the hotter neighbour"),
                       ("share coming from the hot end", "tage [Gyr]" if shown == "tage" else shown, "mean acceptance", "rejection")):
        a.set(xscale="log", xlabel="beta", title=t, ylabel=y)
        a.legend(fontsize=8, frameon=False)
    if shown == "tage":
        axes[1].set_yscale("log")
    for j, nm in enumerate(names):
        a = fig.add_subplot(grid[2, j])
        for arm, X in cold.items():
            a.hist(X[:, j], 30, density=True, histtype="step", lw=1.8, color=COLOR[arm])
        a.set_title(nm, fontsize=9)
        a.set_yticks([])
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    print("\nbeta = 1, first quarter dropped: mean +- sd (independent draws, from the correlation time)")
    for j, nm in enumerate(names):
        line, m = f"  {nm:22s}", {}
        for arm, X in cold.items():
            x = X[:, j]
            e = len(x) / (2 * max(nr.tau_profile(x)["tau_max"], 0.5)) if len(x) >= 16 and x.std() > 0 else np.nan
            line, m[arm] = line + f"{label(arm, log)}: {x.mean():9.3f} +- {x.std():.3f} ({e:4.0f})   ", (x.mean(), x.std())
        if len(m) > 1:
            c, sd = [v[0] for v in m.values()], np.sqrt(np.mean([v[1] ** 2 for v in m.values()]))
            gap = (max(c) - min(c)) / sd if sd > 0 else np.nan
            line += f"largest gap {gap:5.2f} sd" + ("" if gap < 0.5 else "   <-- apart")
        print(line)
    save_figures(out, arms=fig)
    gains(out, runs, log)


def main():
    from spased.dev import nrpt_physical as nr
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--setup", type=Path, required=True, help="the last fit's working directory (read only)")
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--arms", nargs="+", default=["log1", "log3"], choices=list(ARMS), help="ladders to run, each up to --hours")
    a.add_argument("--hours", type=float, default=6.0, help="per ladder and call, warmup included")
    a.add_argument("--sweeps", type=int, default=1024, help="production sweeps; larger continues a finished ladder")
    a.add_argument("--dust", choices=list(DUST), default="gauss", help="prior on dust2 and dust4")
    a.add_argument("--sfh", choices=("delayed", "saved"), default="delayed", help="delayed tau, or the SFH of the set-up")
    a.add_argument("--allow-zero-offsets", action="store_true")
    a.add_argument("--check", action="store_true")
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    out = a.out or ROOT / "tests" / "agn_host_arms" / f"{a.setup.resolve().parent.name}_{a.setup.resolve().name}_sfh-{a.sfh}_dust-{a.dust}_scat-dust2"
    prepared, start = stages(a.setup, out, a.allow_zero_offsets, a.dust, a.sfh, read_only=a.report)
    lay = prepared.model.layout
    at = lay.unpack(start, xp=np)
    print("start: " + ", ".join(f"{n} {np.round(np.ravel(at[n]), 3).tolist()}" for n in lay.free_names if not lay.spec(n).spatial)
          + "; maps: " + ", ".join(n for n in lay.free_names if lay.spec(n).spatial), flush=True)
    run_dir = out / "check" if a.check else out
    run_dir.mkdir(parents=True, exist_ok=True)
    if not a.report:
        from spased.dev import fast_emulator
        target = make_target(prepared, start)
        log = target["log_coordinates"]
        print(f"{prepared.model.ndim} parameters; sampled in log: {log['names'] if log else 'none'}")
        if a.check:
            against_old_run(prepared, a.setup)
            X = np.asarray(target["sample_reference"](np.random.default_rng(0), 2000), float)      # the ladder's hot end
            print("[prior] 2,000 exact draws: " + ", ".join(f"{n} {X[:, lay_index(prepared.model, n)].mean():.2f} +- {X[:, lay_index(prepared.model, n)].std():.2f}"
                                                            for n in ("dust2", "dust4")))
        for arm in ARMS:
            if arm not in a.arms or not (log or ARMS[arm][0]):              # nothing in log: lin1 would repeat log1
                continue
            path, sweeps = run_dir / f"ladder_{arm}.pkl", 16 if a.check else a.sweeps
            st = nr.load_checkpoint(str(path)) if path.exists() else None
            if st is None or st["status"] != "done" or len(st["prod"]["V"]) < sweeps:
                print(f"\n=== {label(arm, bool(log))}: up to {sweeps} production sweeps, {a.hours:g} h", flush=True)
                with fast_emulator.enabled(shared=True):                    # not around the timing below, which switches it itself
                    st = nr.run_nrpt(make_target(prepared, start), settings(arm, sweeps, a.check, log), init_theta=start.astype(np.float32),
                                     checkpoint_path=str(path), time_budget=3600 * a.hours)
                if a.check:
                    print(f"{st['seconds'] / max(st['gsweep'], 1):.2f} s per sweep at {len(st['betas'])} temperatures, compilation included")
            if arm == "log1" and st["status"] == "done":
                time_emulators(run_dir, prepared, start, st)
    print()
    if a.check:
        print("(--check: far too short for its numbers to mean anything)")
    report(run_dir, prepared, start)


if __name__ == "__main__":
    main()
