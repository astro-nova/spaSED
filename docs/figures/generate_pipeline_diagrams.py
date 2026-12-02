"""Regenerate the screen paths and replica-exchange schematics with Matplotlib."""

from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "_static" / "figures"
BLUE, ORANGE, GREEN, PURPLE = "#2369a1", "#bf5817", "#147c64", "#8054a5"
GREY = "#526071"
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none", "svg.hashsalt": "spased-diagrams"})


def arrow(ax, x1, y1, x2, y2, **kwargs):
    props = {"arrowstyle": "->", "color": GREY, "lw": 1.5, **kwargs}
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=props)


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg", bbox_inches="tight", metadata={"Date": None})
    plt.close(fig)


def screens():
    fig, ax = plt.subplots(figsize=(9.4, 3.8))
    ax.set(xlim=(-3.3, 5.0), ylim=(-0.65, 4.0))
    ax.axis("off")
    ax.text(-3.25, 3.65, "Light leaving the source", weight="bold", color=GREY)
    ax.text(4.1, 3.65, "To observer", ha="center", weight="bold", color=GREY)
    paths = [
        ("Young stars and young gas", "Birth cloud", True),
        ("AGN disk and broad-line region", "Nuclear", True),
        ("Old stars and gas, unsplit stars, torus", None, True),
        ("Narrow lines and scattered AGN light", None, False),
    ]
    for i, (label, inner, diffuse) in enumerate(paths):
        y = 3 - i
        ax.text(-3.25, y, label, va="center", fontsize=10)
        arrow(ax, -0.22, y, 4.2, y)
        for x, screen, color in [(0.65, inner, ORANGE), (2.7, "Diffuse" if diffuse else None, GREEN)]:
            if screen:
                ax.add_patch(FancyBboxPatch((x - .65, y - .22), 1.3, .44,
                                            boxstyle="round,pad=0.04",
                                            ec=color, fc="white", lw=1.6, zorder=4))
                ax.text(x, y, screen, ha="center", va="center", color=color, zorder=5)
    save(fig, "dust_screens")


def tempering():
    fig, ax = plt.subplots(figsize=(8.0, 3.4))
    ax.set(xlim=(-1.2, 4.65), ylim=(-0.75, 2.1))
    ax.axis("off")
    for x, label in enumerate(("Reference", "1", "2", "3", "Posterior")):
        ax.text(x, 1.75, label, ha="center", weight="bold")
        for y in (0, 1):
            ax.plot(x, y, marker="o", ms=11, color=[GREEN, BLUE, BLUE, BLUE, PURPLE][x])
    ax.text(-1.16, 1, "Even sweep", va="center")
    ax.text(-1.16, 0, "Odd sweep", va="center")
    for y, starts in [(1, (0, 2)), (0, (1, 3))]:
        for x in starts:
            arrow(ax, x + .09, y, x + .91, y, arrowstyle="<->")
    ax.text(0, -.55, "β = 0", ha="center", color=GREEN)
    ax.text(2, -.55, "Increasing weight on the images →", ha="center", color=GREY)
    ax.text(4, -.55, "β = 1", ha="center", color=PURPLE)
    save(fig, "nrpt_swaps")


def point_source():
    # The NumPy profile can run on its own, without the JAX fitting environment.
    module = OUT.parents[2] / "spased" / "models" / "source_profiles.py"
    point = runpy.run_path(str(module))["PointSource"]()
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.6), layout="constrained")
    for ax, (yc, xc), title in zip(axes, [(2.0, 2.0), (2.2, 2.45)],
                                   ["At a pixel centre", "Between pixel centres"]):
        values = dict(zip(point.input_names(), (10.0, yc, xc)))
        fractions = point.fractions(values, (5, 5))
        im = ax.imshow(fractions, origin="lower", vmin=0, vmax=.6, cmap="Blues")
        ax.plot(xc, yc, "+", ms=12, mew=2, color=ORANGE)
        ax.set(title=title, xticks=range(5), yticks=range(5), xlabel="Model pixel x")
        ax.set_xticks(np.arange(.5, 4.5), minor=True)
        ax.set_yticks(np.arange(.5, 4.5), minor=True)
        ax.grid(which="minor", color="white", linewidth=.8)
    axes[0].set_ylabel("Model pixel y")
    fig.colorbar(im, ax=axes, shrink=.82, label="Fraction of source light")
    save(fig, "point_source_pixels")


if __name__ == "__main__":
    screens()
    tempering()
    point_source()
