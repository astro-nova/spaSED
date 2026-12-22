"""Mock observations of a small galaxy with spatially varying stellar age and dust (tests/mock_galaxy/description.md).

The scene: one Sersic galaxy at z = 1 on an 18 x 18 model grid of 0.1"/px, with maps of stellar mass (the Sersic
profile), the age of its delayed-tau star formation history (`tage`: an older centre) and diffuse dust (`dust2`: a
radial gradient plus one compact dusty clump). The SFH timescale `tau` and the metallicity are galaxy-wide. A small,
fast benchmark for the sampler (todo/12_17_plan.md), imaged like the mock quasar (tests/mock_quasar): Rubin LSST
(ugrizy) and Euclid (VIS + NISP Y, J, H), with its filters, PSFs, survey depths and noise model, whose helpers this
script imports from tests/mock_quasar/generate_mock.py.

The images are made with spaSED's own forward model on the model grid (the full spectral model: exact FSPS SSP basis
at full table resolution, nebular lines and continuum, Calzetti dust, IGM; no photometry emulator), so a fit with the
same components has no model mismatch. Noise per band, independent per pixel, as the mock quasar:
  image = Poisson(K f) / K + N(0, sigma_sky^2);  error map = sqrt(sigma_sky^2 + f / K), from the noiseless model f.

Outputs (default ./data/):
  observations/<band>.fits  one file per band: SCI (data), ERR (1-sigma error map), PSF and the noiseless MODEL, all
                            maggies per pixel. Load as an ObservationSet with `load_observations()` (this module).
  truth.fits                parameter maps LOGMASS, TAGE, DUST2 (shared values in the header) and the pre-PSF
                            model-grid images <band>_MODEL_GRID
  summary.json              configuration, model, per-band depths, noise, magnitudes and S/N diagnostics;
                            `load_model()` (this module) rebuilds the true scene model from it and truth.fits
  thumbnails.png            with --plot

Run on the GPU server (needs the FSPS SSP table in $SPASED_DATA):  python generate_mock.py [--seed N] [--plot]
Other noise realisations of the same truth:  python generate_mock.py --seed N --outdir data/seed_N
A dustier, more massive galaxy:  python generate_mock.py --dust-scale 4 --log-mass 10.8 --outdir ../mock_galaxy_dusty/data
For the reduced mock, --bin-observations integrates each native band onto the model grid. This assumes
uniform surface brightness inside each model pixel. The main mock retains its native sampling.
Without JAX or a GPU:  --describe rewrites description.md's generated block; --verify checks the inputs.
"""

import argparse
import importlib.util
import json
import math
import os
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
QUASAR_DIR = HERE.parent / "mock_quasar"


def _load_quasar_module():
    """tests/mock_quasar/generate_mock.py, loaded by path (both scripts are named generate_mock)."""
    spec = importlib.util.spec_from_file_location("mock_quasar_generate_mock", QUASAR_DIR / "generate_mock.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


qm = _load_quasar_module()

# =====================================================================================================================
# Configuration (user, 2026-12-17: a small mock with a Sersic profile and spatially varying SFH and dust; the values
# below are the agent's proposal, accepted with the design; change them here and regenerate the description)
# =====================================================================================================================

ZRED = 1.0                      # the 4000 A break between LSST r and i; rest-frame UV to ~0.9 micron
GRID_N = 18                     # 18 x 0.1" = 1.8": whole LSST (0.2") and NISP (0.3") pixels (checked)
MODEL_SCALE = 0.1               # arcsec / px

# Geometry conventions as the mock quasar: model-grid pixel coordinates, centres at integers, grid centre (N - 1) / 2;
# PA counter-clockwise from +y (axis 0) towards -x; r_e along the semi-major axis, q = b / a; offsets (dy, dx) in kpc.
# log_mass: total stellar mass formed by the whole galaxy; the part falling off the grid is lost.
GALAXY = dict(log_mass=10.3, n=2.0, re_kpc=2.0, q=0.6, pa_deg=40.0, dyx_kpc=(0.0, 0.0))

# Galaxy-wide: delayed-tau timescale (Gyr), metallicity, no birth-cloud dust (Calzetti tau_V = dust2 only).
SHARED = dict(tau=1.0, logzsol=-0.3, dust_ratio=0.0)

# tage map (Gyr): tage(r) = outer + (centre - outer) exp(-r / r_e), r the elliptical radius of the Sersic profile at
# the pixel centre. With tau = 1 Gyr the centre is well past its SFR peak and the outskirts still form stars.
# 2026-12-17 (user): r_e 3 -> 2 kpc and an older population (+1 Gyr: centre 4 -> 5, outer 1 -> 2 Gyr); the clump's
# offset scaled with r_e (-2.4, 2.4) -> (-1.6, 1.6) kpc so it keeps its place in the galaxy.
TAGE = dict(centre=5.0, outer=2.0)

# dust2 map (Calzetti tau_V): outer + (centre - outer) exp(-r / r_e), plus a circular Gaussian clump of peak
# clump_amp at clump_dyx_kpc with sd clump_sigma_kpc (about one model pixel: a compact feature, resolved in VIS only).
DUST2 = dict(centre=0.6, outer=0.1, clump_amp=0.8, clump_dyx_kpc=(-1.6, 1.6), clump_sigma_kpc=0.8)

NEBULAR_EXCLUDE = []            # e.g. ["Ly-alpha 1215"]
GAS_LOGU = -2.0                 # NebularLines / NebularContinuum default

DEFAULT_SEED = 20261217

# Wide priors of the truth model (generation only; a fit sets its own): they must contain the truth.
WIDE = dict(logmass=(-30.0, 30.0), tage=(1e-3, None), dust2=(0.0, 10.0))   # tage's upper bound: the age at ZRED


# =====================================================================================================================
# The truth maps (numpy / scipy only)
# =====================================================================================================================

def elliptical_radius(shape, yc, xc, q, pa_deg):
    """Elliptical radius (pixels, along the major axis) at the pixel centres, the Sersic convention of the mock
    quasar (`qm.sersic_pixel_fractions`)."""
    pa = math.radians(pa_deg)
    uy, ux = math.cos(pa), -math.sin(pa)
    yy, xx = np.meshgrid(np.arange(shape[0], dtype=float), np.arange(shape[1], dtype=float), indexing="ij")
    dy, dx = yy - yc, xx - xc
    a = dy * uy + dx * ux
    m = -dy * ux + dx * uy
    return np.sqrt(a * a + (m / q) ** 2)


def truth_maps(kpc_per_px):
    """The parameter maps on the model grid: logmass (log10 Msun per pixel, from the pixel-integrated Sersic light
    fractions), tage (Gyr) and dust2, with the geometry used. ``kpc_per_px`` from the cosmology."""
    c0 = 0.5 * (GRID_N - 1)
    g = GALAXY
    yc, xc = c0 + g["dyx_kpc"][0] / kpc_per_px, c0 + g["dyx_kpc"][1] / kpc_per_px
    re_px = g["re_kpc"] / kpc_per_px
    frac, sub = qm.sersic_pixel_fractions((GRID_N, GRID_N), yc, xc, g["n"], re_px, g["q"], g["pa_deg"])
    mass = 10.0 ** g["log_mass"] * frac
    if not np.all(mass > 0):
        raise ValueError("a pixel has no stellar mass (underflow); the per-pixel log mass would be -inf")
    r = elliptical_radius((GRID_N, GRID_N), yc, xc, g["q"], g["pa_deg"]) / re_px          # in units of r_e
    tage = TAGE["outer"] + (TAGE["centre"] - TAGE["outer"]) * np.exp(-r)
    cy, cx = c0 + DUST2["clump_dyx_kpc"][0] / kpc_per_px, c0 + DUST2["clump_dyx_kpc"][1] / kpc_per_px
    yy, xx = np.meshgrid(np.arange(GRID_N, dtype=float), np.arange(GRID_N, dtype=float), indexing="ij")
    s_px = DUST2["clump_sigma_kpc"] / kpc_per_px
    clump = DUST2["clump_amp"] * np.exp(-0.5 * ((yy - cy) ** 2 + (xx - cx) ** 2) / s_px ** 2)
    dust2 = DUST2["outer"] + (DUST2["centre"] - DUST2["outer"]) * np.exp(-r) + clump
    info = dict(yc_px=yc, xc_px=xc, re_px=re_px, subsampling=sub, fraction_on_grid=float(frac.sum()),
                clump_yx_px=[cy, cx], clump_sigma_px=s_px)
    return dict(logmass=np.log10(mass), tage=tage, dust2=dust2, mass=mass, info=info)


# =====================================================================================================================
# The generated part of description.md (numpy / astropy only: runs without JAX or a GPU)
# =====================================================================================================================

DESCRIPTION = HERE / "description.md"
_GEN_BEGIN = "<!-- generated by generate_mock.py --describe from its configuration: do not edit by hand -->"
_GEN_END = "<!-- end of the generated configuration -->"


def _age_of_universe_gyr(zred):
    """WMAP9 (astropy's; the definition behind spased.utils.cosmology)."""
    from astropy.cosmology import WMAP9
    return float(WMAP9.age(zred).to("Gyr").value)


def describe():
    """The mock's configuration and the numbers derived from it, as markdown (the generated block of
    description.md), computed from the module's constants so that the description cannot drift from the generator."""
    kpa = qm._kpc_per_arcsec(ZRED)
    kpp = kpa * MODEL_SCALE
    c0 = 0.5 * (GRID_N - 1)
    fov = GRID_N * MODEL_SCALE
    t_univ = _age_of_universe_gyr(ZRED)
    tm = truth_maps(kpp)
    info, mass = tm["info"], tm["mass"]
    w = mass / mass.sum()
    g = GALAXY
    lines = [_GEN_BEGIN, "", "### Scene (generated)", "",
             "| Item | Value |", "| --- | --- |",
             f"| Redshift | {ZRED:g} (age of the universe {t_univ:.2f} Gyr, WMAP9) |",
             f"| Angular scale (WMAP9) | {kpa:.3f} kpc/\" ({kpp * 1e3:.0f} pc per {MODEL_SCALE:g}\" pixel) |",
             f"| Model grid | {GRID_N} x {GRID_N} at {MODEL_SCALE:g}\"/px = {fov:.3g}\" ({fov * kpa:.1f} kpc); "
             f"centre ({c0:g}, {c0:g}) |"]
    for b in qm.band_list():
        lines.append(f"| {b['name']} footprint | {fov / b['pixel_scale']:.4g} x {fov / b['pixel_scale']:.4g} "
                     f"pixels of {b['pixel_scale']:g}\" |")
    lines += ["", "### Galaxy (generated)", "",
              "| log M formed | n | r_e [kpc] | r_e [px] | q | PA [deg] | centre (y, x) [px] | light on the grid | "
              "log M on the grid |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
              f"| {g['log_mass']:g} | {g['n']:g} | {g['re_kpc']:g} | {info['re_px']:.2f} | {g['q']:g} | "
              f"{g['pa_deg']:g} | ({info['yc_px']:.2f}, {info['xc_px']:.2f}) | "
              f"{100 * info['fraction_on_grid']:.2f}% | {np.log10(mass.sum()):.3f} |"]
    sfh_c = qm._delayed_tau_summary(float(tm["tage"].max()), SHARED["tau"])
    sfh_o = qm._delayed_tau_summary(float(tm["tage"].min()), SHARED["tau"])
    lines += ["", "### Stellar population and dust (generated)", "",
              "| Item | Value |", "| --- | --- |",
              f"| SFH | delayed-tau, SFR ~ t exp(-t/tau), tau = {SHARED['tau']:g} Gyr (galaxy-wide) |",
              f"| tage map | {TAGE['outer']:g} + ({TAGE['centre']:g} - {TAGE['outer']:g}) exp(-r / r_e); on the grid "
              f"{tm['tage'].min():.2f} .. {tm['tage'].max():.2f} Gyr, mass-weighted {np.sum(w * tm['tage']):.2f} Gyr |",
              f"| SFR / peak | {100 * sfh_c['sfr_over_peak']:.0f}% at the oldest pixel, "
              f"{100 * sfh_o['sfr_over_peak']:.0f}% at the youngest |",
              f"| Metallicity | log Z/Zsun = {SHARED['logzsol']:g} (galaxy-wide) |",
              f"| dust2 map (Calzetti tau_V) | {DUST2['outer']:g} + ({DUST2['centre']:g} - {DUST2['outer']:g}) "
              f"exp(-r / r_e) + clump; on the grid {tm['dust2'].min():.3f} .. {tm['dust2'].max():.3f}, "
              f"mass-weighted {np.sum(w * tm['dust2']):.3f} |",
              f"| Dust clump | peak +{DUST2['clump_amp']:g} at (y, x) = ({info['clump_yx_px'][0]:.2f}, "
              f"{info['clump_yx_px'][1]:.2f}) px, sd {DUST2['clump_sigma_kpc']:g} kpc = "
              f"{info['clump_sigma_px']:.2f} px |",
              f"| Birth-cloud dust | dust_ratio = {SHARED['dust_ratio']:g} |",
              f"| Nebular | gas_logu = {GAS_LOGU:g}, gas_logz tied to logzsol, excluded lines: "
              f"{NEBULAR_EXCLUDE or 'none'} |",
              "", "### Bands (generated)", "",
              "| Band | Pixel scale [\"] | PSF | Depth (AB) |", "| --- | --- | --- | --- |"]
    for b in qm.band_list():
        if b["survey"] == "LSST":
            depth = b["m5_visit"] + 1.25 * math.log10(b["n_visits"])
            psf = f"Moffat FWHM {qm.MOFFAT_FWHM:g}\", beta {qm.MOFFAT_BETA:g}"
            dtxt = f"{depth:.2f} (5 sigma point, {b['n_visits']} visits)"
        else:
            psf = f"empirical ({b['psf_file'].name}"
            psf += f", supersampled x{b['psf_supersampling']})" if b["psf_supersampling"] > 1 else ")"
            dtxt = f"{b['depth']:g} ({b['nsigma']:g} sigma {b['kind']})"
        lines.append(f"| {b['name']} | {b['pixel_scale']:g} | {psf} | {dtxt} |")
    lines += ["", _GEN_END]
    return "\n".join(lines)


def update_description(path=DESCRIPTION):
    """Rewrite the generated block of description.md from the current configuration."""
    path = Path(path)
    head, _, tail = qm._split_description(path.read_text())
    path.write_text(head + describe() + tail)
    return path


def description_is_current(path=DESCRIPTION):
    """True when description.md's generated block equals what the configuration gives now."""
    _, block, _ = qm._split_description(Path(path).read_text())
    return block == describe()


def bin_factor(scale, native, band):
    """Number of native pixels per output pixel along either axis."""
    ratio = scale / native
    if not np.isfinite(ratio) or ratio < 1 - 1e-9 or abs(ratio - round(ratio)) > 1e-9:
        raise ValueError(f"{band}: binning needs a positive integer multiple of {native:g} arcsec, got {scale:g}")
    return int(round(ratio))


def bin_band(band, scale):
    """Return the response and noise for aligned sums of native pixels.

    All mock PSFs have odd support on the fine (0.1 arcsec) grid. For a uniform input cell of width m
    fine pixels, a PSF displacement d sends fraction max(0, 1 - |j - d/m|) into output cell j in one
    dimension. Applying both axes integrates over the source and detector, including for even m.
    This keeps the full wings so the scene convolution still loses flux at the footprint boundary.
    """
    native = band["pixel_scale"]
    factor = bin_factor(scale, native, band["name"])
    m = bin_factor(scale, native / band["psf_supersampling"], band["name"])
    psf = band["psf"]

    def weights(n):
        if n % 2 == 0:
            raise ValueError(f"{band['name']}: need a centred odd PSF stamp for binning")
        r = n // 2
        reach = math.ceil(r / m)
        return np.maximum(0., 1. - np.abs(np.arange(-reach, reach + 1)[:, None] - np.arange(-r, r + 1) / m))

    response = weights(psf.shape[0]) @ psf @ weights(psf.shape[1]).T
    # Independent sky variances add for factor**2 pixels. Poisson counts add with unchanged electrons/maggie.
    return dict(band, pixel_scale=scale, psf=response / response.sum(), psf_supersampling=1,
                sigma_sky=band["sigma_sky"] * factor, native_pixel_scale=native, bin_factor=factor)


def check_configuration(bin_observations=False):
    """Errors in the configuration that need no model: the footprint in whole band pixels, tage within the age of
    the universe, a positive dust map."""
    if GRID_N <= 0 or not np.isfinite(MODEL_SCALE) or MODEL_SCALE <= 0:
        raise ValueError("Grid size and pixel scale must be positive and finite")
    fov = GRID_N * MODEL_SCALE
    for b in qm.band_list():
        if bin_observations:
            bin_factor(MODEL_SCALE, b["pixel_scale"], b["name"])
        elif MODEL_SCALE > b["pixel_scale"] * (1 + 1e-8):
            raise ValueError(f"{b['name']}: model pixels are coarser than the observation. "
                             "Use --bin-observations for aligned integer bins in a separate output directory.")
        ratio = fov / b["pixel_scale"]
        if abs(ratio - round(ratio)) > 1e-9:
            raise ValueError(f"{b['name']}: the {fov}\" footprint is not whole {b['pixel_scale']}\" pixels")
    tm = truth_maps(qm._kpc_per_arcsec(ZRED) * MODEL_SCALE)
    if tm["tage"].max() >= _age_of_universe_gyr(ZRED):
        raise ValueError("tage exceeds the age of the universe")
    if tm["dust2"].min() < 0:
        raise ValueError("negative dust2")
    return tm


# =====================================================================================================================
# Inputs: data/MANIFEST.json (the mock quasar's filter curves and PSF stamps, by path and sha256; the FSPS table)
# =====================================================================================================================

MANIFEST = DATA / "MANIFEST.json"


def verify_inputs(manifest=MANIFEST, verbose=True):
    """Check every input against ``data/MANIFEST.json`` (paths relative to this directory). Never downloads or builds
    anything. Returns ``{"ok": bool, "problems": [str]}``."""
    man = json.loads(Path(manifest).read_text())
    problems = []
    for e in man["files"]:
        p = (HERE / e["path"]).resolve()
        if not p.exists():
            problems.append(f"missing {e['path']} ({e.get('source', 'source not recorded')})")
        elif e.get("sha256") and qm._sha256(p) != e["sha256"]:
            problems.append(f"{e['path']}: sha256 differs from the manifest (a different file)")
    for e in man.get("built", []):
        p = Path(os.path.expanduser(e["path"].replace("$SPASED_DATA", os.environ.get("SPASED_DATA", "~/.spased"))))
        if not p.exists():
            problems.append(f"missing {e['name']} at {p}: build it with `{e['build']}`")
    if verbose:
        print("mock inputs: all present and matching" if not problems else "mock inputs: " + "; ".join(problems))
    return {"ok": not problems, "problems": problems}


# =====================================================================================================================
# Model and data loaders
# =====================================================================================================================

def build_model(zred, shared, gas_logu, nebular_exclude, grid_n, pixel_scale, logmass, tage, dust2):
    """The scene model of the mock: the truth's spectral components and parameters, the maps ``logmass`` (log10 Msun
    per pixel), ``tage`` (Gyr) and ``dust2`` free with wide priors, ``tau`` and ``logzsol`` fixed at the truth.
    ``model.theta`` is the truth."""
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.spectral import (ModelComponents, SSPStars, DelayedTauSFH, NebularLines, NebularContinuum,
                                 DustAttenuation, IGMAbsorption)
    from spased.utils.cosmology import age_of_universe_yr
    sm = ModelComponents(
        [SSPStars(basis="ssp", sfh=DelayedTauSFH()),                   # full table resolution
         NebularLines(exclude=list(nebular_exclude) or None),
         NebularContinuum(),
         DustAttenuation("calzetti", birth="ratio"),
         IGMAbsorption()],
        param_ties={"gas_logz": "logzsol"})
    T = lambda lo, hi: priors.TopHat(mini=lo, maxi=hi)
    t_univ = float(age_of_universe_yr(zred)) / 1e9
    field = lambda a: np.asarray(a, dtype=float)
    params = {
        "shared": {
            "zred": {"init": zred},
            "tau": {"init": shared["tau"]},
            "logzsol": {"init": shared["logzsol"]},
            "dust_ratio": {"init": shared["dust_ratio"]},
            "gas_logu": {"init": gas_logu},
            "igm_factor": {"init": 1.0},
        },
        "spatial": {
            "logmass": {"free": True, "init": field(logmass), "prior": T(*WIDE["logmass"])},
            "tage": {"free": True, "init": field(tage), "prior": T(WIDE["tage"][0], t_univ)},
            "dust2": {"free": True, "init": field(dust2), "prior": T(*WIDE["dust2"])},
        },
    }
    grid = PixelGrid(n_x=grid_n, n_y=grid_n, pixel_scale=pixel_scale)
    return Model(sm, params, grid, verbose=False)


def load_model(summary=DATA / "summary.json", truth=None):
    """The mock's true scene model from a run's ``summary.json`` and ``truth.fits`` (default: next to the summary).
    ``model.theta`` is the truth. Built in the current JAX precision."""
    from astropy.io import fits
    summary = Path(summary)
    c = json.loads(summary.read_text())["config"]
    truth = summary.parent / "truth.fits" if truth is None else Path(truth)
    with fits.open(truth) as h:
        maps = {k: np.asarray(h[k.upper()].data, dtype=float) for k in ("logmass", "tage", "dust2")}
    if c.get("x64"):
        import jax
        if not jax.config.jax_enable_x64:
            warnings.warn("the mock was made in float64 (--x64); this model is evaluated in float32")
    return build_model(c["zred"], c["shared"], c["gas_logu"], c["nebular_exclude"], c["grid"]["n"],
                       c["grid"]["pixel_scale"], maps["logmass"], maps["tage"], maps["dust2"])


def load_observations(obs_dir=DATA / "observations", bands=None, **band_kwargs):
    """ObservationSet from the per-band FITS files (extra kwargs go to add_band, e.g. error_floor=0.02). Every
    requested band must have its file (the mock quasar's loader, with its filter curves)."""
    return qm.load_observations(obs_dir=obs_dir, filter_dir=qm.DATA / "filters", bands=bands, **band_kwargs)


# =====================================================================================================================
# Main
# =====================================================================================================================

def main():
    global GRID_N, MODEL_SCALE, DUST2
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="noise realisation seed")
    ap.add_argument("--outdir", type=Path, default=DATA,
                    help="band files go to <outdir>/observations/, truth and summary to <outdir>")
    ap.add_argument("--x64", action="store_true", help="evaluate the forward model in float64")
    ap.add_argument("--plot", action="store_true", help="save the ObservationSet thumbnails")
    ap.add_argument("--describe", action="store_true",
                    help="only rewrite description.md's generated block (no JAX, no GPU) and stop")
    ap.add_argument("--verify", action="store_true", help="only check the inputs against data/MANIFEST.json")
    ap.add_argument("--grid-n", type=int, default=None,
                    help="a different model grid (e.g. the reduced scene of todo/stiffness_remedy_design.md § 5.2); needs "
                         "its own --outdir; the footprint grid-n x pixel-scale must be whole pixels of every band")
    ap.add_argument("--pixel-scale", type=float, default=None, help="model pixel scale [arcsec] with --grid-n")
    ap.add_argument("--bin-observations", action="store_true", help="sum native pixels onto the reduced model grid")
    ap.add_argument("--dust-scale", type=float, default=1.0,
                    help="multiply the whole dust2 map (gradient and clump) by this; needs its own --outdir")
    ap.add_argument("--log-mass", type=float, default=None,
                    help="log10 of the total stellar mass formed, instead of GALAXY's; needs its own --outdir")
    args = ap.parse_args()
    if args.log_mass is not None:
        if args.describe or Path(args.outdir).resolve() == DATA.resolve():
            raise SystemExit("--log-mass: give a separate --outdir (the main mock's data and description stay unchanged)")
        GALAXY["log_mass"] = float(args.log_mass)
        print(f"log mass {args.log_mass:g}")
    if args.dust_scale != 1.0:
        if args.describe or Path(args.outdir).resolve() == DATA.resolve():
            raise SystemExit("--dust-scale: give a separate --outdir (the main mock's data and description stay unchanged)")
        if not (np.isfinite(args.dust_scale) and args.dust_scale > 0):
            raise SystemExit("--dust-scale must be positive")
        DUST2 = {k: v * args.dust_scale if k in ("centre", "outer", "clump_amp") else v for k, v in DUST2.items()}
        print(f"dust2 map multiplied by {args.dust_scale:g}: {DUST2}")
    if args.grid_n is not None or args.pixel_scale is not None or args.bin_observations:
        if args.describe or Path(args.outdir).resolve() == DATA.resolve():
            raise SystemExit("--grid-n / --pixel-scale: give a separate --outdir (the main mock's data and description "
                             "stay unchanged)")
        GRID_N = int(args.grid_n) if args.grid_n is not None else GRID_N
        MODEL_SCALE = float(args.pixel_scale) if args.pixel_scale is not None else MODEL_SCALE
        print(f"model grid overridden: {GRID_N} x {GRID_N} at {MODEL_SCALE:g}\"/px ({GRID_N * MODEL_SCALE:g}\")")
    if args.describe:
        print(f"wrote {update_description()}")
        return
    if args.verify:
        raise SystemExit(0 if verify_inputs()["ok"] else 1)
    if not verify_inputs()["ok"]:
        raise SystemExit("inputs missing or different from data/MANIFEST.json (see above)")
    check_configuration(bin_observations=args.bin_observations)

    # scipy's compiled modules before JAX (the project's notebooks need this order)
    import scipy.optimize, scipy.signal, scipy.special  # noqa: F401
    import jax
    if args.x64:
        jax.config.update("jax_enable_x64", True)
    from astropy.io import fits
    from sedpy.observate import Filter
    from spased.observation import ObservationSet
    from spased.utils.cosmology import luminosity_distance_mpc, age_of_universe_yr

    args.outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    bands = qm.band_list()

    # ---------------------------------------------------------------- geometry and truth maps
    d_l = float(luminosity_distance_mpc(ZRED))
    kpc_per_arcsec = d_l / (1 + ZRED) ** 2 * 1e3 * math.pi / 648000.0      # angular-diameter distance
    t_univ = float(age_of_universe_yr(ZRED)) / 1e9
    print(f"z = {ZRED} (spaSED WMAP9): d_L = {d_l:.1f} Mpc, {kpc_per_arcsec:.3f} kpc/\", "
          f"age of the universe {t_univ:.2f} Gyr")
    kpc_per_px = kpc_per_arcsec * MODEL_SCALE
    tm = truth_maps(kpc_per_px)
    if tm["tage"].max() >= t_univ:
        raise ValueError("tage exceeds the age of the universe")
    if tm["logmass"].min() <= WIDE["logmass"][0]:
        raise ValueError("logmass below the script's wide prior")
    print(f"galaxy: centre ({tm['info']['yc_px']:.2f}, {tm['info']['xc_px']:.2f}) px, r_e {tm['info']['re_px']:.2f} px, "
          f"{100 * tm['info']['fraction_on_grid']:.2f}% of the light on the grid "
          f"(subsampling {tm['info']['subsampling']})")
    for k in ("logmass", "tage", "dust2"):
        print(f"{k:>8s} map: {tm[k].min():.3f} .. {tm[k].max():.3f}")

    # ---------------------------------------------------------------- PSFs and noise settings (as the mock quasar)
    vis_zp, vis_zp_info = qm.euclid_vis_zeropoint(bands)
    psf_info = {}
    for i, b in enumerate(bands):
        b["filter"] = Filter(b["name"], data=tuple(np.loadtxt(b["filter_file"], unpack=True)))
        if b["survey"] == "LSST":
            b["psf"] = qm.moffat_stamp(qm.MOFFAT_FWHM, qm.MOFFAT_BETA, b["pixel_scale"] / b["psf_supersampling"])
            b["depth"] = b["m5_visit"] + 1.25 * math.log10(b["n_visits"])
            b["nsigma"], b["kind"] = 5.0, "point"
            b["t_exp"] = b["n_visits"] * qm.LSST_VISIT_S
            psf_info[b["name"]] = dict(type="Moffat", fwhm=qm.MOFFAT_FWHM, beta=qm.MOFFAT_BETA,
                                       stamp=list(b["psf"].shape))
        else:
            b["psf"], psf_info[b["name"]] = qm.load_euclid_psf(b["psf_file"])
            if b["zp_1s"] is None:
                b["zp_1s"] = vis_zp
        b["sigma_sky"], b["depth_info"] = qm.sky_sigma(b, b["psf"])
        b["k_e_per_maggie"] = 10.0 ** (0.4 * b["zp_1s"]) * b["t_exp"]
        if args.bin_observations:
            bands[i] = b = bin_band(b, MODEL_SCALE)
            psf_info[b["name"]].update(native_pixel_scale=b["native_pixel_scale"], bin_factor=b["bin_factor"],
                                      effective_stamp=list(b["psf"].shape), source="uniform model pixel")
            print(f"{b['name']}: {b['bin_factor']} x {b['bin_factor']} native pixels per model pixel")
        b["shape"] = (int(round(GRID_N * MODEL_SCALE / b["pixel_scale"])),) * 2

    # ---------------------------------------------------------------- spectral model and scene
    model = build_model(ZRED, SHARED, GAS_LOGU, NEBULAR_EXCLUDE, GRID_N, MODEL_SCALE, tm["logmass"], tm["tage"],
                        tm["dust2"])
    print(model)
    placeholder = ObservationSet()
    for b in bands:
        placeholder.add_band(name=b["name"], image=np.zeros(b["shape"]), uncertainty=np.ones(b["shape"]),
                             psf=b["psf"], filter=b["filter"], pixel_scale=b["pixel_scale"],
                             psf_supersampling=b["psf_supersampling"], flux_unit="maggies")
    obs_list = placeholder.prepare(model.pixel_grid)
    theta = np.asarray(model.theta, dtype=float)
    total = [np.asarray(o, dtype=float) for o in model.predict(theta, obs_list)[0]]
    total_grid = [np.asarray(o, dtype=float) for o in model.predict_model_grid(theta, obs_list)[0]]
    order = [placeholder.names.index(b["name"]) for b in bands]   # the set orders bands by wavelength
    total, total_grid = ([x[i] for i in order] for x in (total, total_grid))

    # ---------------------------------------------------------------- noise
    obs = ObservationSet()
    summary = {}
    print(f"\n{'band':>10s} {'depth':>6s} {'sky sig':>9s} {'m_tot':>6s} {'SNR_opt':>8s} {'SNR_ap':>7s} "
          f"{'pix SNR max':>11s}")
    for b, f in zip(bands, total):
        k = b["k_e_per_maggie"]
        fp = np.clip(f, 0.0, None)
        image = rng.poisson(k * fp).astype(float) / k + rng.normal(0.0, b["sigma_sky"], size=f.shape)
        err = np.sqrt(b["sigma_sky"] ** 2 + fp / k)
        b["image"], b["err"] = image, err
        obs.add_band(name=b["name"], image=image, uncertainty=err, psf=b["psf"], filter=b["filter"],
                     pixel_scale=b["pixel_scale"], psf_supersampling=b["psf_supersampling"], flux_unit="maggies")
        snr_opt = float(np.sqrt(np.sum((f / err) ** 2)))
        snr_ap = float(f.sum() / np.sqrt(np.sum(err ** 2)))
        row = dict(depth_ab=b["depth"], depth_nsigma=b["nsigma"], depth_kind=b["kind"], **b["depth_info"],
                   zp_1e_per_s=b["zp_1s"], t_exp_s=b["t_exp"], sigma_sky_maggies=b["sigma_sky"],
                   k_e_per_maggie=k, mag_total=qm.maggies_to_ab(f.sum()), snr_total_matched=snr_opt,
                   snr_total_aperture_stamp=snr_ap, snr_pixel_max=float(np.max(f / err)),
                   poisson_variance_fraction_at_peak=float((fp / k / err ** 2).max()),
                   shape=list(f.shape), pixel_scale=b["pixel_scale"])
        summary[b["name"]] = row
        print(f"{b['name']:>10s} {b['depth']:6.2f} {b['sigma_sky']:9.2e} {row['mag_total']:6.2f} {snr_opt:8.0f} "
              f"{snr_ap:7.0f} {row['snr_pixel_max']:11.0f}")
    print("SNR_opt: matched-filter total S/N sqrt(sum (f/err)^2); SNR_ap: whole-stamp aperture S/N.")

    # ---------------------------------------------------------------- write
    config = dict(zred=ZRED, cosmology="WMAP9 (spased.utils.cosmology)", luminosity_distance_mpc=d_l,
                  kpc_per_arcsec=kpc_per_arcsec, age_of_universe_gyr=t_univ,
                  grid=dict(n=GRID_N, pixel_scale=MODEL_SCALE), galaxy=GALAXY, sersic=tm["info"], shared=SHARED,
                  tage=TAGE, dust2=DUST2, nebular_exclude=NEBULAR_EXCLUDE, gas_logu=GAS_LOGU,
                  moffat=dict(fwhm=qm.MOFFAT_FWHM, beta=qm.MOFFAT_BETA, truncation=qm.MOFFAT_TRUNCATION),
                  vis_zeropoint=dict(value=vis_zp, **vis_zp_info), psfs=psf_info, seed=args.seed,
                  x64=bool(args.x64),
                  components=("SSPStars(ssp, DelayedTauSFH, full resolution), NebularLines, NebularContinuum, "
                              "DustAttenuation(calzetti, birth=ratio), IGMAbsorption; gas_logz tied to logzsol"),
                  coordinates=("model pixels, centres at integers, grid centre (N-1)/2; PA counter-clockwise "
                               "from +y towards -x; r_e semi-major"))
    obs_dir = args.outdir / "observations"
    obs_dir.mkdir(parents=True, exist_ok=True)
    for k, b in enumerate(bands):
        hdr = fits.Header()
        hdr["BAND"], hdr["SURVEY"], hdr["BUNIT"] = b["name"], b["survey"], "maggies"
        hdr["FILTFILE"] = (b["filter_file"].name, "transmission curve in tests/mock_quasar/data/filters")
        hdr["PIXSCALE"] = (b["pixel_scale"], "arcsec/pixel")
        hdr["PSFSUPER"] = (b["psf_supersampling"], "PSF pixel scale = PIXSCALE / PSFSUPER")
        if args.bin_observations:
            hdr["NATPIX"] = (b["native_pixel_scale"], "native arcsec/pixel before binning")
            hdr["BINFAC"] = (b["bin_factor"], "native pixels per output pixel along each axis")
        hdr["ZRED"], hdr["SEED"] = ZRED, args.seed
        hdr["DEPTH"] = (b["depth"], f"AB, {b['nsigma']:g} sigma {b['kind']}")
        hdr["SKYSIG"] = (b["sigma_sky"], "maggies per pixel")
        hdr["EPERMAG"] = (b["k_e_per_maggie"], "electrons per maggie (Poisson term)")
        hdr["COMMENT"] = "SCI = data, ERR = 1-sigma error map, PSF; MODEL = noiseless truth"
        hdus = [fits.PrimaryHDU(header=hdr)]
        for ext, arr in (("SCI", b["image"]), ("ERR", b["err"]), ("PSF", b["psf"]), ("MODEL", total[k])):
            hdus.append(fits.ImageHDU(np.asarray(arr, dtype=np.float64), name=ext))
        fits.HDUList(hdus).writeto(obs_dir / f"{b['name']}.fits", overwrite=True)
    print(f"\nwrote {len(bands)} band files to {obs_dir}/")

    hdr = fits.Header()
    hdr["BUNIT"] = "maggies per model pixel (images)"
    hdr["PIXSCALE"] = (MODEL_SCALE, "arcsec/pixel of the model grid")
    for key in ("zred", "tau", "logzsol", "dust_ratio"):
        hdr[key.upper()[:8]] = float(np.ravel(model.params[key])[0])
    hdr["SEED"] = args.seed
    hdr["COMMENT"] = "maps LOGMASS (log10 Msun per pixel), TAGE (Gyr), DUST2; configuration: summary.json"
    hdus = [fits.PrimaryHDU(header=hdr)]
    for key in ("logmass", "tage", "dust2"):
        hdus.append(fits.ImageHDU(np.asarray(tm[key], dtype=np.float64), name=key.upper()))
    for k, b in enumerate(bands):
        hdus.append(fits.ImageHDU(np.asarray(total_grid[k], dtype=np.float64), name=f"{b['name']}_MODEL_GRID"))
    truth_path = args.outdir / "truth.fits"
    fits.HDUList(hdus).writeto(truth_path, overwrite=True)
    print(f"wrote {truth_path}")

    back = load_observations(obs_dir)
    if back.names != obs.names:
        raise RuntimeError(f"band files {back.names} differ from the bands {obs.names}")
    for b in bands:
        if not (np.array_equal(back.band(b["name"])["flux"], b["image"])
                and np.array_equal(back.band(b["name"])["uncertainty"], b["err"])):
            raise RuntimeError(f"{b['name']}: the FITS round trip changed the image or error map")

    (args.outdir / "summary.json").write_text(json.dumps(
        dict(config=config, model=repr(model), bands=summary,
             inputs={e["path"]: e.get("sha256") for e in json.loads(MANIFEST.read_text())["files"]}),
        indent=1, default=float))
    print(f"wrote {args.outdir / 'summary.json'}")
    if args.outdir == DATA:
        print(f"wrote {update_description()} (generated block)")
    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        fig = obs.plot_thumbnails()[0, 0].figure
        fig.savefig(args.outdir / "thumbnails.png", dpi=120, bbox_inches="tight")
        print(f"wrote {args.outdir / 'thumbnails.png'}")


if __name__ == "__main__":
    main()
