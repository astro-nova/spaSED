"""Reduced mock galaxy for the stiffness-remedy comparison (todo/stiffness_remedy_design.md § 5.2).
Regenerate the scene on a coarse grid with the same spectral model, bands and prior conventions.

Run on the server from the repository root (the generation needs JAX and the FSPS table):

    python scripts/stiffness/reduced_mock.py                                   # show native band scales and PSFs
    python scripts/stiffness/reduced_mock.py --generate --grid-n 3 --pixel-scale 0.6   # regenerate + print the scene
    python scripts/stiffness/reduced_mock.py --fit --grid-n 3 --pixel-scale 0.6        # stages 1-3 on that scene

For the 3 x 3 scene each 0.6" pixel sums 6 x 6 VIS, 3 x 3 LSST or 2 x 2 NISP pixels. The generator
integrates the PSFs over uniformly lit model pixels and sums independent noise variances. The fit and
both reference and comparison samplers use these same binned observations. Review the printed scene
before fitting. The mock's native-resolution observations are unchanged.

Data: tests/mock_galaxy/data_reduced_n{n}/ (generator --outdir); workdir: tests/mock_galaxy/fitting_reduced/ (the
science configuration of nbs/02 Fitting.ipynb cell [7], default inference configuration, seed 0).
"""
import argparse
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MOCK = ROOT / "tests" / "mock_galaxy"
sys.path.insert(0, str(MOCK))


def psf_fwhms(obs_set):
    """``{band: (half-maximum-area FWHM, second-moment major-axis FWHM)}`` in arcsec."""
    out = {}
    for b in obs_set.bands:
        psf = np.asarray(b["psf"], float)
        scale = float(b["pixel_scale"]) / float(b["psf_supersampling"])
        area = float(np.sum(psf >= 0.5 * psf.max())) * scale ** 2
        out[b["name"]] = (2.0 * math.sqrt(area / math.pi), float(b["psf_shape"]["fwhm_major"]))
    return out


def data_dir(n):
    return MOCK / f"data_reduced_n{int(n)}"


def load_obs(gm, fs, n):
    obs = gm.load_observations(obs_dir=data_dir(n) / "observations", error_floor=fs.ERROR_FLOOR)
    obs.zred = gm.ZRED
    return obs


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--grid-n", type=int, default=None)
    p.add_argument("--pixel-scale", type=float, default=None)
    p.add_argument("--generate", action="store_true", help="regenerate the reduced scene (generator --grid-n)")
    p.add_argument("--fit", action="store_true", help="stages 1-3 on the generated scene")
    p.add_argument("--workdir", default=str(MOCK / "fitting_reduced"))
    p.add_argument("--seed", type=int, default=None, help="noise seed for --generate (default: the mock's)")
    a = p.parse_args()
    os.environ.setdefault("MPLBACKEND", "Agg")
    import fit_setup as fs
    gm = fs.gm

    full = fs.load_observations()
    fw = psf_fwhms(full)
    footprint = gm.GRID_N * gm.MODEL_SCALE
    finest = min(b["pixel_scale"] for b in full.bands)
    print("PSF FWHM per band [arcsec]: half-maximum-area diameter (second-moment major axis)")
    for name, (f_hm, f_mom) in fw.items():
        print(f"  {name:12s} {f_hm:6.3f}  ({f_mom:6.3f})")
    print(f"Footprint {footprint:.3f} arcsec. Native observations require model pixels <= {finest:g} arcsec.")
    if a.grid_n is None or a.pixel_scale is None:
        if a.generate or a.fit:
            p.error("Provide both --grid-n and --pixel-scale")
        print("For the binned 3 x 3 reduced mock use --grid-n 3 --pixel-scale 0.6")
        return
    n, ps = int(a.grid_n), float(a.pixel_scale)
    if n <= 0 or not np.isfinite(ps) or ps <= 0:
        p.error("Grid size and pixel scale must be positive and finite")
    bin_obs = ps > finest * (1 + 1e-8)
    if bin_obs:
        for b in full.bands:
            gm.bin_factor(ps, b["pixel_scale"], b["name"])
    if abs(n * ps - footprint) > 1e-9:
        print(f"note: footprint {n * ps:g}\" differs from the mock's {footprint:g}\"")
    if a.generate:
        cmd = [sys.executable, str(MOCK / "generate_mock.py"), "--grid-n", str(n), "--pixel-scale", str(ps),
               "--outdir", str(data_dir(n))] + ([] if a.seed is None else ["--seed", str(a.seed)])
        if bin_obs:
            cmd.append("--bin-observations")
        print("running:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        from astropy.io import fits
        obs = load_obs(gm, fs, n)
        fw = psf_fwhms(obs)
        with fits.open(data_dir(n) / "truth.fits") as h:
            print(f"\nreduced scene {n} x {n} at {ps:g}\"/px; truth per model pixel:")
            for k in ("logmass", "tage", "dust2"):
                print(f"  {k:8s}\n" + "\n".join("    " + " ".join(f"{v:7.3f}" for v in row) for row in h[k.upper()].data))
        print("signal-to-noise per band (total flux / sqrt(sum of variances); peak pixel) and effective PSF FWHM in model pixels:")
        for b in obs.bands:
            f, u = np.asarray(b["flux"], float), np.asarray(b["uncertainty"], float)
            print(f"  {b['name']:12s} total {f.sum() / np.sqrt(np.sum(u ** 2)):8.1f}  peak {np.max(f / u):7.1f}  "
                  f"FWHM {fw[b['name']][0] / ps:5.2f} px")
        print("Review the binned scene and signal before the comparison (design § 5.2).")
    if not a.fit:
        return
    if not (data_dir(n) / "observations").exists():
        raise SystemExit(f"no generated scene in {data_dir(n)}: run with --generate first")
    from spased import priors
    from spased.fitting import (FitConfig, ScienceConfig, InferenceConfig, ExecutionConfig, prepare_model,
                                fit_integrated, initialize_model)
    obs = load_obs(gm, fs, n)
    for b in obs.bands:
        if bin_obs and (b["flux"].shape != (n, n) or not np.isclose(b["pixel_scale"], ps, rtol=1e-8, atol=0)):
            raise SystemExit(f"{b['name']}: expected {n} x {n} binned pixels at {ps:g} arcsec. Rerun --generate.")
    model = fs.build_fit_model(grid_n=n, pixel_scale=ps)
    print(f"model: {model.ndim} free values; prior bounds {fs.prior_bounds()}; continuity widths {fs.CONTINUITY}")
    T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
    config = FitConfig(                                          # = nbs/02 Fitting.ipynb cell [7]
        science=ScienceConfig(
            integrated_error_floor=fs.ERROR_FLOOR,
            integrated_prior_mapping={"logmass": T(8, 13)},
            report_quantities=["log_mass_formed", "mw_age", "tau", "logzsol", "dust2"],
            report_fields=["logmass", "tage", "dust2"]),
        inference=InferenceConfig.load_default(seed=0),
        execution=ExecutionConfig(workdir=a.workdir, max_call_minutes=120, max_total_hours=6))

    def report(res, label):
        try:
            res.report()
        except Exception as e:                                   # plotting problems must not stop the stages
            print(f"[{label}] report failed ({type(e).__name__}: {e}); the stage result is saved")

    prepared = prepare_model(obs, model=model, emulator="build", config=config)
    report(prepared, "stage 1")
    integrated = fit_integrated(prepared)
    report(integrated, "stage 2")
    initial = initialize_model(prepared, integrated, refine="amplitudes")
    report(initial, "stage 3")
    print(f"\nworkdir {a.workdir}: stages 1-3 done on the {n} x {n} scene; {prepared.model.ndim} free parameters. "
          f"Next: dynesty_reference.py --target funnel (validation), then --target reduced")


if __name__ == "__main__":
    main()
