"""Regenerate the spectral-physics figures from the checked-out library.

Run with the library's Python dependencies plus matplotlib installed:
    MPLCONFIGDIR=/tmp/prospector2d-mpl python docs/figures/generate_spectral_figures.py

No FSPS runtime or neural-network weights are needed. Schematics are labeled
as such; quantitative curves use prospect.spectral with its shipped tables.
SVGs are committed so a Sphinx build does not run this script. PNG previews
go to a temporary directory for visual inspection, not into the documentation.
"""

from pathlib import Path
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "prospector2D"))
from prospect.spectral import (
    AGNDisk, AGNTorus, Derived, DustEmission, SpectralModel,
    continuity_ln_sfrs, zred_to_agebins,
)
from prospect.spectral.attenuation import curve_tau
from prospect.spectral.igm import madau95_tau
from prospect.sources.constants import lightspeed

OUT = ROOT / "docs" / "_static" / "figures"
PREVIEW = Path(tempfile.gettempdir()) / "prospector2d-figure-previews"
BLUE, ORANGE, GREEN, PURPLE = "#2369a1", "#bf5817", "#147c64", "#8054a5"
plt.rcParams.update({
    "font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "svg.fonttype": "none", "svg.hashsalt": "spectral-physics",
    "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, GREEN, PURPLE]),
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    fig.savefig(PREVIEW / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, label, color=BLUE, w=2.7, h=0.9):
    ax.add_patch(FancyBboxPatch((x-w/2, y-h/2), w, h,
                              boxstyle="round,pad=0.06", linewidth=1.5,
                              edgecolor=color, facecolor="white"))
    ax.text(x, y, label, ha="center", va="center", color=color, fontsize=11)


def arrow(ax, start, end, label=None, offset=(0, 0.16), color="#526071"):
    ax.annotate("", xy=end, xytext=start,
                arrowprops={"arrowstyle": "->", "color": color, "lw": 1.5})
    if label:
        x, y = (np.array(start) + np.array(end)) / 2 + offset
        ax.text(x, y, label, ha="center", va="center", fontsize=10,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})


def energy_flow():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set(xlim=(-0.1, 10.1), ylim=(-0.3, 5.2))
    ax.axis("off")
    box(ax, 1.5, 4.35, "Stars\nUV + optical + near-IR")
    box(ax, 1.5, 2.35, "Ionized gas\nlines + continuum", GREEN)
    box(ax, 5, 3.35, "Host dust\nattenuation", ORANGE)
    box(ax, 5, 0.9, "Host dust\nIR emission", ORANGE)
    box(ax, 8.5, 3.35, "Escaping galaxy light\ncontinuum + lines", PURPLE)
    box(ax, 8.5, 0.9, "IGM, then telescope\nfilters + PSF + pixels", PURPLE)
    arrow(ax, (1.5, 3.84), (1.5, 2.86), "ionizing photons", (0, 0))
    arrow(ax, (2.91, 4.1), (3.59, 3.65))
    arrow(ax, (2.91, 2.6), (3.59, 3.05))
    arrow(ax, (6.41, 3.35), (7.09, 3.35))
    arrow(ax, (5, 2.84), (5, 1.41), "absorbed energy", (0, 0))
    arrow(ax, (6.41, 1.1), (7.5, 2.84), "re-emitted", (0.1, -0.1))
    arrow(ax, (8.5, 2.84), (8.5, 1.41))
    ax.text(1.5, 0.8, "Optional AGN light:\ndisk, torus, narrow lines\n(see AGN diagram)",
            ha="center", va="center", fontsize=10)
    ax.set_title("Following the light through a galaxy (schematic)", pad=15)
    save(fig, "spectral_energy_flow")


def sfh():
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    agebins = zred_to_agebins(1.0, 7)
    edges = np.r_[1.0, 10**agebins[:, 1] / 1e6]
    histories = [(np.zeros(6), "all ratios = 0"),
                 (np.array([0.6, 0, 0, 0, 0, 0]), "first ratio = +0.6")]
    for ratios, label in histories:
        rates = np.exp(continuity_ln_sfrs(np.array([9.0]), ratios[None, :], agebins))[0]
        axes[0].stairs(rates, edges, label=label, linewidth=2, baseline=None)
    axes[0].set(xscale="log", xlabel="Lookback time (Myr)",
                ylabel=r"SFR ($M_\odot$ yr$^{-1}$)", title=r"Same formed mass: $10^9 M_\odot$, z = 1")
    axes[0].legend(fontsize=9)
    axes[1].broken_barh([(0, 30)], (2.2, 0.55), facecolors=BLUE)
    axes[1].broken_barh([(0, 10), (10, 10)], (1.2, 0.55), facecolors=[GREEN, "#73baa5"])
    axes[1].broken_barh([(0, 10)], (0.2, 0.55), facecolors=ORANGE)
    axes[1].set(xlim=(0, 35), ylim=(0, 3), xlabel="Lookback time (Myr)",
                yticks=[0.48, 1.48, 2.48],
                yticklabels=["birth-cloud screen", "nebular windows", "first SFH bin"],
                title="Three different age boundaries")
    axes[1].text(5, 1.47, "young", ha="center", va="center", color="white", fontsize=9)
    axes[1].text(15, 1.47, "old", ha="center", va="center", fontsize=9)
    axes[1].set_xticks([0, 10, 20, 30])
    save(fig, "stellar_sfh")


def agn_regions():
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.set(xlim=(0, 10), ylim=(0, 4.2)); ax.axis("off")
    box(ax, 1.55, 2.05, "Accretion disk\nhot inner, cool outer", BLUE, w=2.8)
    box(ax, 5.15, 3.25, "Dusty clouds\nabsorb and reradiate", ORANGE)
    box(ax, 5.15, 0.85, "Narrow-line gas\nphotoionized", GREEN)
    box(ax, 8.55, 3.25, "AGNTorus\nIR continuum", ORANGE, w=2.5)
    box(ax, 8.55, 0.85, "AGNLines\nfixed line ratios", GREEN, w=2.5)
    arrow(ax, (3.01, 2.4), (3.74, 3.0))
    arrow(ax, (3.01, 1.7), (3.74, 1.1))
    arrow(ax, (6.56, 3.25), (7.24, 3.25))
    arrow(ax, (6.56, 0.85), (7.24, 0.85))
    ax.text(1.55, 0.7, "AGNDisk\ndirect UV / optical light", ha="center", color=BLUE)
    ax.set_title("Physical origin of the three AGN components (schematic)", pad=16)
    save(fig, "agn_regions")


def agn_disk():
    wave = np.geomspace(1000, 3e4, 900)
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for template, alpha, label, style in [
        ("temple21", None, "shipped Temple continuum", "-"),
        ("powerlaw", -0.44, r"power law: $\alpha_\nu=-0.44$", "--"),
        ("powerlaw", 0.3, r"power law: $\alpha_\nu=+0.3$", ":"),
    ]:
        sm = SpectralModel([AGNDisk(template=template)], wave=wave)
        p = {"log_lagn_5500": 0.0}
        if alpha is not None:
            p["agn_alpha_nu"] = alpha
        lnu = sm.evaluate(p, n_pix=1).lnu[0]
        ax.loglog(wave / 1e4, lnu / (5500 / lightspeed), style, label=label, lw=2)
    ax.axvline(0.55, color="0.7", lw=1)
    ax.plot([0.55], [1], "ko", ms=4)
    ax.set(xlabel="Rest wavelength (micron)", ylabel=r"$L_\nu / L_\nu(5500\,\AA)$",
           title="AGN disk: changing the shape at fixed optical normalization")
    ax.legend(fontsize=10)
    save(fig, "agn_disk_shapes")


def torus():
    wave = np.geomspace(1e4, 1e7, 1000)
    sm = SpectralModel([AGNTorus()], wave=wave)
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for tau, style in zip([5, 20, 100], ["-", "--", ":"]):
        lnu = sm.evaluate({"log_ltorus": 0.0, "agn_tau": tau}, n_pix=1).lnu[0]
        ax.loglog(wave / 1e4, lightspeed / wave * lnu, style, lw=2,
                  label=f"agn_tau = {tau}")
    ax.set(xlim=(1, 300), ylim=(1e-4, 1), xlabel="Rest wavelength (micron)",
           ylabel=r"$\nu L_\nu / L_{\rm torus}$", title="Shipped torus templates at equal bolometric luminosity")
    ax.axvline(30, color="0.7", lw=1)
    ax.text(33, 0.3, "stock stellar grid\nends at 30 micron", fontsize=9)
    ax.legend(loc="lower left", fontsize=10)
    save(fig, "agn_torus_shapes")


def nebular():
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set(xlim=(0, 10), ylim=(0, 5.4)); ax.axis("off")
    box(ax, 1.7, 4.45, "Hot young stars\nionizing photons", BLUE, w=3.0)
    box(ax, 6.8, 4.45, "Ionized gas\nions + free electrons", GREEN, w=3.8)
    arrow(ax, (3.26, 4.45), (4.84, 4.45), "H: energy > 13.6 eV", (0, 0.65))
    box(ax, 2.55, 2.6, "Discrete transitions\nrecombination cascades\n+ collisionally excited lines", GREEN, w=4.2, h=1.1)
    box(ax, 7.5, 2.6, "Continuum processes\nfree-bound, free-free,\ntwo-photon", PURPLE, w=4.0, h=1.1)
    arrow(ax, (5.65, 3.94), (3.4, 3.21))
    arrow(ax, (7.5, 3.94), (7.5, 3.21))
    box(ax, 2.55, 0.75, "NebularLines\ne.g. H alpha, H beta, [O III]", GREEN, w=4.2)
    box(ax, 7.5, 0.75, "NebularContinuum\nsmooth light + recombination edges", PURPLE, w=4.0)
    arrow(ax, (2.55, 1.99), (2.55, 1.26))
    arrow(ax, (7.5, 1.99), (7.5, 1.26))
    ax.set_title("Why ionized gas produces both lines and continuum (schematic)", pad=14)
    save(fig, "nebular_processes")


def attenuation():
    wave = np.geomspace(1200, 3e4, 600)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for curve, slope, label, style in [
        ("kc13", -0.5, "KC13: index = -0.5", "-"),
        ("calzetti", 0, "Calzetti", "--"),
        ("power_law", -0.7, "power law: index = -0.7", ":"),
        ("reddy", 0, "Reddy", "-.")
    ]:
        t = np.exp(-curve_tau(curve, wave, np.array([0.5]), np.array([slope]), np)[0])
        axes[0].semilogx(wave / 1e4, t, style, label=label, lw=2)
    diffuse = curve_tau("kc13", wave, np.array([0.5]), np.array([0.0]), np)[0]
    birth = curve_tau("power_law", wave, np.array([0.5]), np.array([-1.0]), np)[0]
    axes[1].semilogx(wave / 1e4, np.exp(-diffuse), label="old: diffuse only", lw=2)
    axes[1].semilogx(wave / 1e4, np.exp(-diffuse-birth), "--", label="young: diffuse + birth", lw=2)
    for ax in axes:
        ax.set(xlabel="Rest wavelength (micron)", ylabel="Transmitted fraction",
               xlim=(0.12, 2.2), ylim=(0, 1.03))
        ax.legend(fontsize=9, loc="upper left")
    axes[0].set_title("Diffuse law: dust2 = 0.5")
    axes[1].set_title("Age-dependent dust: dust_ratio = 1")
    save(fig, "dust_transmission")


def dust_emission():
    wave = np.geomspace(1e4, 1e7, 1400)
    heating = Derived(
        lambda p, q, xp: {"L_absorbed": xp.ones(1),
                          "tau_diffuse": lambda w: xp.zeros((1, len(w)))},
        outputs_quantities=["L_absorbed", "tau_diffuse"], name="heating")
    sm = SpectralModel([heating, DustEmission()], wave=wave)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    variants = [
        [{"duste_umin": u} for u in [0.1, 1, 25]],
        [{"duste_qpah": 0.47}, {"duste_qpah": 4.58},
         {"duste_qpah": 4.58, "duste_gamma": 0.1}],
    ]
    labels = [["Umin = 0.1", "Umin = 1", "Umin = 25"],
              ["qPAH = 0.47%, gamma = 0.001", "qPAH = 4.58%, gamma = 0.001",
               "qPAH = 4.58%, gamma = 0.1"]]
    for ax, params, names in zip(axes, variants, labels):
        for p, label, style in zip(params, names, ["-", "--", ":"]):
            lnu = sm.evaluate(p, n_pix=1).lnu[0]
            ax.loglog(wave / 1e4, lightspeed / wave * lnu, style, label=label, lw=2)
        ax.set(xlim=(2, 500), ylim=(2e-4, 2), xlabel="Rest wavelength (micron)",
               ylabel=r"$\nu L_\nu / L_{\rm absorbed}$")
        ax.legend(fontsize=8, loc="lower center")
    axes[0].set_title("Stronger heating shifts the far-IR peak")
    axes[1].set_title("PAH abundance and warm-dust fraction")
    save(fig, "dust_emission_shapes")


def igm():
    wave = np.linspace(700, 1500, 1600)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for z, style in zip([1, 2, 4], ["-", "--", ":"]):
        trans = np.exp(-madau95_tau(wave, z))
        axes[0].plot(wave, trans, style, label=f"z = {z}", lw=2)
        axes[1].plot(wave * (1+z), trans, style, label=f"z = {z}", lw=2)
    axes[0].axvline(911.75, color="0.7", lw=1)
    axes[0].axvline(1215.67, color="0.7", lw=1)
    axes[0].text(920, 0.13, "Lyman\nlimit", fontsize=9)
    axes[0].text(1230, 0.48, "Ly alpha", fontsize=9)
    for ax in axes:
        ax.set(ylim=(0, 1.05), ylabel="Mean transmitted fraction")
        ax.legend(fontsize=9, loc="lower right")
    axes[0].set(xlabel="Rest wavelength (Angstrom)", title="Absorption blueward of Ly alpha")
    axes[1].set(xlabel="Observed wavelength (Angstrom)", title="The break moves with redshift")
    save(fig, "igm_transmission")


if __name__ == "__main__":
    for draw in (energy_flow, sfh, agn_regions, agn_disk, torus, nebular,
                 attenuation, dust_emission, igm):
        draw()
    print(f"Wrote figures to {OUT}; PNG previews to {PREVIEW}")
