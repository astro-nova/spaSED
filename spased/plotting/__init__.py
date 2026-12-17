"""Figures and tables of spaSED.

- :mod:`.observations`: :func:`plot_observations` (images in AB magnitude and S/N, PSF ellipses), :func:`plot_psfs`.
- :mod:`.images`: :func:`plot_maps` (parameter maps), :func:`plot_model_images` (data, intrinsic and observed model,
  residuals per band).
- :mod:`.sed`: every SED figure (:func:`~.sed.plot_sed`, :func:`~.sed.plot_sed_breakdown`,
  :func:`~.sed.plot_observed_sed`, :func:`~.sed.plot_sed_fit`).
- :mod:`.samples`: :func:`plot_corner`, :func:`plot_traces`, :func:`plot_pairs`, :func:`plot_stability`.
- :mod:`.diagnostics`: :func:`plot_emulator_histograms`, :func:`plot_ladder`, :func:`plot_rounds`.
- :mod:`.tables`: :func:`parameter_table`, :func:`model_summary`.

Every function returns its figure (or table) and never changes the objects it plots; ``show`` displays a table
or figure in Jupyter.
"""

from . import observations, images, sed, samples, diagnostics, tables
from ._common import show
from .observations import plot_observations, plot_psfs
from .images import plot_maps, plot_model_images
from .sed import plot_sed, plot_sed_breakdown, plot_observed_sed, plot_sed_fit
from .samples import plot_corner, plot_traces, plot_pairs, plot_stability
from .diagnostics import plot_emulator_histograms, plot_ladder, plot_rounds
from .tables import parameter_table, model_summary

__all__ = ["observations", "images", "sed", "samples", "diagnostics", "tables", "show",
           "plot_observations", "plot_psfs", "plot_maps", "plot_model_images",
           "plot_sed", "plot_sed_breakdown", "plot_observed_sed", "plot_sed_fit",
           "plot_corner", "plot_traces", "plot_pairs", "plot_stability",
           "plot_emulator_histograms", "plot_ladder", "plot_rounds", "parameter_table", "model_summary"]
