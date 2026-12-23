"""AGN host, two ladders from scratch: log age alone, and log age with three metrics per slot (GPU server, resumable).

    python scripts/agn_host_arms.py --setup DIR --check     # first: the set-up, the target and a very short run of every step
    python scripts/agn_host_arms.py --setup DIR --hours 6   # then: both ladders, at most this long EACH; same command to continue
    python scripts/agn_host_arms.py --setup DIR --report    # figure and numbers of what is finished (CPU, safe while it runs)

DIR: the working directory of the last AGN host fit (its stage 1 holds the model and the observations as they were fitted), e.g.
../data/manda-agn/obj697642907391534771/pipeline_qsogen. It is only read. Default output: tests/agn_host_arms/<object>_dust-gauss/ (--out).

What differs from that fit: tage and tau are sampled in their logarithm (a model saved in November does not know this: set here and checked);
dust2 (galaxy and AGN) and dust4 (the AGN's own screen, on top of dust2) have a Gaussian prior, mean 1 and sd 0.5, cut at the old bounds,
instead of a uniform one (user, 2026-12-23; --dust uniform: as before); the emulator and stages 2-3 are redone with the present library; warmup rounds have at least 32 sweeps. Both ladders share the start, seed,
settings and target; ``n_metrics`` (1 or 3) is the only difference. No third arm: temperatures placed by traffic gained nothing when learned
from a single run (todo/history.md, 2026-12-23).

READING, fixed beforehand (the front test case predicts about 1.4x more round trips for three metrics)
  round trips      an arm with 0 has not connected the prior to beta = 1; compare arms per hour and only when both have some
  beta = 1         do the two arms agree (centres within 0.5 posterior sd)? They share a start, so agreement alone does not show
                   independence of it: read it with the share of beta = 1 states that came down from the prior
"""
import argparse
import contextlib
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
ARMS = {"log": 1, "log3": 3}
LABEL = {"log": "log age", "log3": "log age, 3 metrics"}
DUST = {"gauss": (1.0, 0.5), "uniform": None}     # mean and sd of the prior on dust2 and dust4
COLOR = {"log": "#257de0", "log3": "#f47230"}


def log_times(model):
    """Declare ln tage and ln tau on a model saved before the library did (the SFH's own present declaration), and check it."""
    stars = [c for c in model.components.components if getattr(c, "sfh", None) is not None]
    if len(stars) != 1:
        raise SystemExit(f"expected one stellar component with an SFH, found {len(stars)}")
    want = {p.name: p.coordinate for p in type(stars[0].sfh)().parameters if p.coordinate}
    for owner in (stars[0], stars[0].sfh):
        for p in owner.parameters:
            if p.name in want:
                object.__setattr__(p, "coordinate", want[p.name])
    got = dict(model.components.sampling_coordinates())
    if {k: got.get(k) for k in ("tage", "tau")} != {"tage": "log", "tau": "log"}:
        raise SystemExit(f"tage and tau are not declared in log: {got}")


def dust_priors(model, kind):
    """The model rebuilt with the chosen prior on dust2 and dust4 (kept inside their old bounds); everything else as saved."""
    from spased import priors
    from spased.models import Model
    lay = model.layout
    if DUST[kind] is None:
        return model
    mean, sd = DUST[kind]

    def entry(n):
        spec = lay.spec(n)
        e = {"init": np.array(spec.init), "free": bool(spec.free)}
        if spec.free:
            e["prior"] = spec.prior
            if n in ("dust2", "dust4"):
                lo, hi = (float(np.ravel(v)[0]) for v in spec.prior.bounds())
                e["prior"] = priors.ClippedNormal(mean=mean, sigma=sd, mini=lo, maxi=hi)
        return e
    params, made = {"shared": {}, "spatial": {}, "parametric": {}}, set()
    for f in lay.derived_names:
        src = lay.derived_source(f)
        params["parametric"][f] = {"model": type(src)(), "model_params": {k: entry(n) for k, n in src.names.items()}}
        made |= {f, *src.names.values()}
    for n in lay.names:
        if n not in made:
            params["spatial" if lay.spec(n).spatial else "shared"][n] = entry(n)
    new = Model(model.components, params, model.pixel_grid, spatial_priors=model.spatial_priors, verbose=False)      # quiet while built; see stages()
    if list(new.layout.free_names) != list(lay.free_names) or new.ndim != lay.ndim:
        raise SystemExit("the rebuilt model does not have the saved model's parameters in the same order")
    return new


def check_dust(model, kind):
    """The model in use really has the chosen prior (a folder made with the other one must not be continued)."""
    for n in ("dust2", "dust4"):
        pr = model.layout.spec(n).prior
        have = (float(np.ravel(pr.params["mean"])[0]), float(np.ravel(pr.params["sigma"])[0])) if type(pr).__name__ == "ClippedNormal" else None
        if have != DUST[kind]:
            raise SystemExit(f"{n} has the prior {pr}, not the one asked for (--dust {kind}): use another --out")
        print(f"prior on {n}: {pr}")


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
    fig.savefig(out / "data.png", dpi=110)
    print(f"figure: {out / 'data.png'}")
    return bad


def make_target(prepared, start):
    from spased.dev import smc_mutation as sm
    model = prepared.model
    model.set_parameters(start)
    return sm.scene_target(prepared.observations, model, model.components, model.spatial_priors, preconditioners="identity", slices=False,
                           verbose=0)


def against_old_run(prepared, setup, target):
    """The new target against the ln L stored with the last run's states: equal up to a constant when model and data are the same."""
    import jax
    import jax.numpy as jnp
    from spased.dev import nrpt_physical as nr
    f = setup / "nrpt_physical.pkl"
    if not f.exists():
        print("[target] no nrpt_physical.pkl in the set-up: the target is not compared with the last run")
        return
    P = nr.load_checkpoint(str(f)).get("prod") or {}
    if not P.get("cold") or np.shape(P["cold"][0]) != (prepared.model.ndim,):
        print("[target] the last run's states do not have this model's parameters: not compared")
        return
    at = P.get("cold_sweep") or list(range(len(P["cold"])))
    pick = np.linspace(0, len(P["cold"]) - 1, 8).astype(int)
    X = np.stack([P["cold"][i] for i in pick])
    new = np.asarray(jax.jit(jax.vmap(target["V_theta"]))(jnp.asarray(X, jnp.float32)), float)
    d = new - np.array([P["V"][at[i]][-1] for i in pick])
    print(f"[target] ln L against the last run's at 8 of its states: constant offset {d.mean():.1f}, scatter {d.std():.2f} (its ln L varies by "
          f"{np.std([P['V'][at[i]][-1] for i in pick]):.1f} between them)")
    if d.std() > 1.0:
        print("[target] WARNING: scatter above 1: model, emulator or data differ from the last run's. Expected if either changed since; "
              "otherwise find out before the long run")


def stages(setup, out, allow_zero, dust="gauss"):
    """Stage 1 rebuilt from the saved model and data, stages 2-3 redone; read back when they exist. Stage 3's default: every parameter optimised."""
    from spased import priors
    from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model, fit_integrated, initialize_model,
                                load_result)
    wd = out / "stages"
    if (wd / "03_initialization.h5").exists():
        prepared, initial = load_result(str(wd), 1), load_result(str(wd), 3)
        log_times(prepared.model)
        check_dust(prepared.model, dust)
        return prepared, np.asarray(initial.best_start, float)
    old = load_result(str(setup), 1)
    model = old.model
    log_times(model)
    out.mkdir(parents=True, exist_ok=True)
    obs = observation_set(old.observations)
    bad = look(list(old.observations), obs, out)
    if bad and not allow_zero:
        raise SystemExit(f"\nSTOP: {', '.join(bad)} are resampled to their native pixels but have no spatial_offset. In the runs of 2026-11-24 the "
                         "offsets (up to 0.1 arcsec) had been dropped by the notebook. Use the set-up made from the corrected data, or add "
                         "--allow-zero-offsets if zero is right for these bands.")
    if "log_lagn_5500" not in model.layout.derived_names:
        raise SystemExit("the saved model has no parametric point source for the AGN: this script is for that model only")
    source = model.layout.derived_source("log_lagn_5500")
    model = dust_priors(model, dust)
    log_times(model)
    check_dust(model, dust)
    T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
    cfg = FitConfig(science=ScienceConfig(integrated_error_floor=0.02, integrated_prior_mapping={"logmass": T(7, 13), "log_lagn_5500": T(7, 15)}),
                    inference=InferenceConfig.from_dict({}, seed=0, source="agn_host_arms.py"),
                    execution=ExecutionConfig(workdir=str(wd), max_call_minutes=180, max_total_hours=6))
    prepared = prepare_model(obs, model=model, emulator="build", config=cfg)
    prepared.model.verbose = True                                   # stages 2-3 show their progress only then (also on a stage 1 read back)
    centre = {n: float(np.ravel(model.params[n])[0]) for n in source.center}
    print(f"AGN centre at the start [model pixels]: {centre}", flush=True)
    initial = initialize_model(prepared, fit_integrated(prepared), refine_fields=["logmass"], custom_init_map=centre, config=cfg)
    log_times(prepared.model)
    return prepared, np.asarray(initial.best_start, float)


def lay_index(model, name):
    """The entries of parameter ``name`` in theta."""
    return np.arange(model.ndim)[model.theta_index[name]].ravel()


def settings(arm, sweeps, check):
    from spased.dev import nrpt_physical as nr
    return nr.NRPTSettings(n_rounds=2 if check else 10, n_chains_initial=10, max_collisions=100, kind="m1", patch=2, batch_size=16, resident=True,
                           rungs_per_band=3, record_warmup=False, keep_every=1, snapshot_every=None if check else 128, n_production=int(sweeps),
                           seed=1, coordinates="declared", min_round_sweeps=4 if check else 32, n_metrics=ARMS[arm])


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
                print(f"{LABEL[arm]}: warmup, round {st['round']}, {len(st['betas'])} temperatures")
    if not runs:
        print("no production sweeps yet")
        return
    names = [n[5:] for n in nr.summary_names(make_target(prepared, start)) if n.startswith("mean ")]
    fig = plt.figure(figsize=(15, 9), layout="constrained")
    grid = fig.add_gridspec(3, max(len(names), 4))
    cold, axes = {}, [fig.add_subplot(grid[0, :grid.ncols // 2]), fig.add_subplot(grid[0, grid.ncols // 2:]),
                      fig.add_subplot(grid[1, :grid.ncols // 2]), fig.add_subplot(grid[1, grid.ncols // 2:])]
    for arm, st in runs.items():
        P, b = st["prod"], np.asarray(st["betas"])
        n, N, k = len(P["V"]), len(b), names.index("tage")
        S, rep = np.stack(P["S"]).astype(float), np.stack(P["rep"])
        trips = nr.round_trips(rep, N)[0]
        rej = 1 - np.nanmean(np.stack(P["swap"]).astype(float), 0)
        ideal = n / (2 + 2 * np.sum(rej / np.maximum(1 - rej, 1e-3)))
        prior = np.stack(P["origin"])[:, -1] != 0
        acc = np.stack(P["accp"]).mean(0)
        warm = float(P["t0"]) / 3600
        prod = max(st["seconds"] / 3600 - warm, 1e-9)
        print(f"{LABEL[arm]}: {n} production sweeps, {N} temperatures, barrier {rej.sum():.1f}; {trips} round trips (ideal {ideal:.0f}), "
              f"{trips / prod:.1f} per hour; {warm:.2f} h warmup + {prod:.2f} h; worst swap rejection {rej.max():.2f} at beta {b[rej.argmax() + 1]:.2g}; "
              f"lowest acceptance {acc[1:].min():.2f} at beta {b[1 + acc[1:].argmin()]:.2g}, at beta = 1 {acc[-1]:.2f}, divergent there "
              f"{np.stack(P['ediv'])[:, -1].mean():.3f}; beta = 1 held by states from the prior {prior.mean():.0%} of the time")
        last, came = np.zeros(N, int), np.zeros((2, N))                              # where each replica was last: hot (1) or cold (-1) end
        for r in rep:
            last[r[0]], last[r[-1]] = 1, -1
            came += np.stack([last[r] == 1, last[r] != 0])
        c = dict(c=COLOR[arm], label=LABEL[arm], marker="o", ms=3, lw=1.5)
        axes[0].plot(b[1:], (came[0] / np.maximum(came[1], 1))[1:], **c)
        axes[1].plot(b[1:], np.median(S[:, 1:, k], 0), **c)
        axes[1].fill_between(b[1:], *np.quantile(S[:, 1:, k], (0.16, 0.84), axis=0), color=COLOR[arm], alpha=0.15, lw=0)
        axes[2].plot(b[1:], acc[1:], **c)
        axes[3].plot(b[1:], rej, **c)
        cold[arm] = S[n // 4:, -1, :len(names)]
    for a, t, y in zip(axes, ("Where is the ladder blocked? (a step = a front)", "Age along the ladder (median, 68%)", "Acceptance within each temperature",
                              "Swap rejection with the hotter neighbour"),
                       ("share coming from the hot end", "tage [Gyr]", "mean acceptance", "rejection")):
        a.set(xscale="log", xlabel="beta", title=t, ylabel=y)
        a.legend(fontsize=8, frameon=False)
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
            line, m[arm] = line + f"{LABEL[arm]}: {x.mean():9.3f} +- {x.std():.3f} ({e:4.0f})   ", (x.mean(), x.std())
        if len(m) == 2:
            sd = np.sqrt(np.mean([v[1] ** 2 for v in m.values()]))
            gap = abs(m["log"][0] - m["log3"][0]) / sd if sd > 0 else np.nan
            line += f"gap {gap:5.2f} sd" + ("" if gap < 0.5 else "   <-- apart")
        print(line)
    fig.savefig(out / "arms.png", dpi=120)
    print(f"figure: {out / 'arms.png'}")


def main():
    from spased.dev import nrpt_physical as nr
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--setup", type=Path, required=True, help="the last fit's working directory (read only)")
    a.add_argument("--out", type=Path, default=None)
    a.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    a.add_argument("--hours", type=float, default=6.0, help="per ladder and call, warmup included")
    a.add_argument("--sweeps", type=int, default=1024, help="production sweeps; larger continues a finished ladder")
    a.add_argument("--dust", choices=list(DUST), default="gauss", help="prior on dust2 and dust4")
    a.add_argument("--allow-zero-offsets", action="store_true")
    a.add_argument("--check", action="store_true")
    a.add_argument("--report", action="store_true")
    a = a.parse_args()
    out = a.out or ROOT / "tests" / "agn_host_arms" / (a.setup.resolve().parent.name + ("" if a.dust == "uniform" else "_dust-" + a.dust))
    prepared, start = stages(a.setup, out, a.allow_zero_offsets, a.dust)
    lay = prepared.model.layout
    print("start: " + ", ".join(f"{n} {np.ravel(lay.unpack(start, xp=np)[n])[0]:.3f}" for n in lay.free_names if not lay.spec(n).spatial), flush=True)
    run_dir = out / "check" if a.check else out
    run_dir.mkdir(parents=True, exist_ok=True)
    if not a.report:
        from quasar_overnight import faster_gradient
        target = make_target(prepared, start)
        print(f"{prepared.model.ndim} parameters; sampled in log: {target['log_coordinates']['names']}")
        if a.check:
            against_old_run(prepared, a.setup, target)
            X = np.asarray(target["sample_reference"](np.random.default_rng(0), 2000), float)      # the ladder's hot end
            print("[prior] 2,000 exact draws: " + ", ".join(f"{n} {X[:, lay_index(prepared.model, n)].mean():.2f} +- {X[:, lay_index(prepared.model, n)].std():.2f}"
                                                            for n in ("dust2", "dust4")))
        probe = np.array(start)                                     # off the optimum, where the gradient is ~0 and rounding would look large
        probe[lay_index(prepared.model, "logmass")] += 0.02
        with faster_gradient(prepared, probe)():
            for arm in a.arms:
                path, sweeps = run_dir / f"ladder_{arm}.pkl", 16 if a.check else a.sweeps
                if path.exists():
                    st = nr.load_checkpoint(str(path))
                    if st["status"] == "done" and len(st["prod"]["V"]) >= sweeps:
                        continue
                print(f"\n=== {LABEL[arm]}: up to {sweeps} production sweeps, {a.hours:g} h", flush=True)
                st = nr.run_nrpt(make_target(prepared, start), settings(arm, sweeps, a.check), init_theta=start.astype(np.float32),
                                 checkpoint_path=str(path), time_budget=3600 * a.hours)
                if a.check:
                    print(f"{st['seconds'] / max(st['gsweep'], 1):.2f} s per sweep at {len(st['betas'])} temperatures, compilation included")
    print()
    if a.check:
        print("(--check: far too short for its numbers to mean anything)")
    report(run_dir, prepared, start)


if __name__ == "__main__":
    main()
