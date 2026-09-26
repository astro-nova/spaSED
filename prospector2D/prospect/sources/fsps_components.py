"""Physical-component decomposition of Prospector-alpha spectra with FSPS.

The speculator emulator only predicts the *total* spectrum, so component
spectra (age bins, dust absorption and emission, AGN, nebular) are recomputed
here with python-fsps at the same parameters. The FSPS model mirrors the
Prospector-alpha configuration the emulator was trained on (Alsing et al.
2020; Leja et al. 2019): Chabrier IMF, 7-bin continuity SFH scaled to the age
of the universe at ``zred`` (WMAP9), Kriek & Conroy dust with a birth-cloud
component, Draine & Li dust emission, nebular emission and an AGN torus.

Parameters are read in the emulator's conventions (see
``DEFAULT_PARAM_MAP`` in ``jax_speculator_basis.py``), including its
defaults for parameters absent from the model and its floors on ``fagn`` and
``agn_tau``. ``logsfr_ratios`` are log10 ratios of adjacent SFRs,
youngest bin first. They enter both the emulator and the Prospector mass
transform unchanged. Dividing them by ln(10) changes the SFH and therefore
the luminosity per unit formed mass.

Settings the emulator does not take as inputs (dust-emission parameters,
``gas_logu``, ``dust1_index``) are constructor arguments; comparing the FSPS
total with the emulator total (``JaxSceneModel.component_sed(..., sps=...)``)
checks that they match the training setup.
"""

import numpy as np

from .constants import to_cgs_at_10pc, jansky_cgs
from ..models.transforms import logsfr_ratios_to_masses

__all__ = ["ProspectorAlphaComponents", "continuity_agebins",
           "split_age_ranges"]

# Lsun/Hz -> maggies at 10 pc, the emulator's normalization.
_LSUN_HZ_TO_MAGGIES_10PC = to_cgs_at_10pc / (3631.0 * jansky_cgs)


def continuity_agebins(zred, nbins=7):
    """Prospector-alpha continuity age bins at redshift ``zred``.

    Bins are 0-30 Myr, 30-100 Myr, ``nbins - 3`` log-spaced bins up to
    0.85 t_univ, and 0.85 t_univ - t_univ, with t_univ the WMAP9 age of the
    universe at ``zred`` (as in ``templates.adjust_continuity_agebins``).

    Returns
    -------
    agebins : ndarray of shape ``(nbins, 2)``
        Lookback-time bin edges in log10(yr), youngest first.
    """
    from astropy.cosmology import WMAP9

    if nbins < 4:
        raise ValueError("nbins must be >= 4")
    tuniv = float(WMAP9.age(float(zred)).to("yr").value)
    agelims = ([0.0, 7.4772]
               + np.linspace(8.0, np.log10(0.85 * tuniv), nbins - 2).tolist()
               + [np.log10(tuniv)])
    return np.array([agelims[:-1], agelims[1:]]).T


def split_age_ranges(agebins, mass, age_ranges, min_width=1e6):
    """Divide a binned SFH among lookback-time ranges.

    The SFR is constant within each SFH bin, so a bin cut at an arbitrary age
    shares its mass in proportion to linear time. Every range becomes a
    tabular SFH on a common refined grid, zero outside the range.

    Parameters
    ----------
    agebins : ndarray of shape ``(nbins, 2)``
        SFH bin edges in log10(yr), youngest first and contiguous.
    mass : ndarray of shape ``(nbins,)``
        Mass formed in each bin.
    age_ranges : sequence of ``(lo, hi)``
        Lookback-time ranges in yr. They are clipped to the SFH (so
        ``(1e8, 14e9)`` ends at the age of the universe) and may leave gaps or
        overlap.
    min_width : float, optional
        Range edges within this many yr of an SFH edge snap onto it; FSPS
        rejects shorter bins.

    Returns
    -------
    fine_agebins : ndarray of shape ``(n_fine, 2)``
        Refined bin edges in log10(yr).
    range_masses : ndarray of shape ``(n_ranges, n_fine)``
        Mass formed in each refined bin, per range.
    ranges : ndarray of shape ``(n_ranges, 2)``
        The clipped and snapped ranges in yr.
    """
    edges = 10 ** np.asarray(agebins, dtype=float)
    parent = np.append(edges[:, 0], edges[-1, 1])
    ranges = np.array(age_ranges, dtype=float)
    if (ranges.ndim != 2 or ranges.shape[1] != 2 or len(ranges) == 0
            or not np.all(np.isfinite(ranges)) or np.any(ranges < 0)
            or np.any(ranges[:, 1] <= ranges[:, 0])):
        raise ValueError("age_ranges must be (lo, hi) lookback times in yr "
                         "with 0 <= lo < hi")
    ranges = np.clip(ranges, parent[0], parent[-1])
    if np.any(ranges[:, 1] <= ranges[:, 0]):
        raise ValueError(f"an age range lies outside the SFH, which spans "
                         f"{parent[0]:.3g}-{parent[-1]:.4g} yr")
    nearest = parent[np.argmin(np.abs(parent[None, None, :]
                                      - ranges[..., None]), axis=-1)]
    ranges = np.where(np.abs(nearest - ranges) < min_width, nearest, ranges)
    fine = np.unique(np.concatenate([parent, ranges.ravel()]))
    if np.min(np.diff(fine)) < min_width:
        raise ValueError("age range edges must be at least 1 Myr apart from "
                         "each other and from the SFH bin edges")
    lo, hi = fine[:-1], fine[1:]
    j = np.searchsorted(parent, lo, side="right") - 1
    fine_mass = (np.asarray(mass, dtype=float)[j] * (hi - lo)
                 / (parent[j + 1] - parent[j]))
    inside = ((lo[None, :] >= ranges[:, :1] * (1 - 1e-12))
              & (hi[None, :] <= ranges[:, 1:] * (1 + 1e-12)))
    fine_agebins = np.log10(np.column_stack([lo, hi]))
    return fine_agebins, np.where(inside, fine_mass[None, :], 0.0), ranges


class ProspectorAlphaComponents:
    """FSPS component spectra for Prospector-alpha emulator parameters.

    Parameters
    ----------
    nbins : int, optional
        Number of SFH bins (``len(logsfr_ratios) + 1``).
    duste_umin, duste_qpah, duste_gamma : float, optional
        Fixed Draine & Li dust-emission parameters.
    gas_logu : float, optional
        Fixed nebular ionization parameter.
    dust1_index, dust_tesc : float, optional
        Birth-cloud attenuation power-law index and the log age (yr) below
        which it applies.
    **fsps_params
        Further FSPS parameters, overriding the defaults above.

    Notes
    -----
    Each :meth:`components` call runs FSPS ``4 + n_age`` times, plus one for
    the nebular part (about 0.1-1 s each), where ``n_age`` is ``nbins`` or the
    number of requested age ranges; aperture decompositions scale with the
    pixel count.
    """

    def __init__(self, nbins=7, duste_umin=1.0, duste_qpah=4.0,
                 duste_gamma=1e-3, gas_logu=-2.0, dust1_index=-1.0,
                 dust_tesc=7.0, **fsps_params):
        try:
            import fsps  # noqa: F401
        except ImportError as err:
            raise ImportError("ProspectorAlphaComponents requires "
                              "python-fsps") from err
        from .galaxy_basis import FastStepBasis

        self.nbins = int(nbins)
        self.fixed_params = dict(
            imf_type=1, dust_type=4,
            add_dust_emission=True, duste_umin=duste_umin,
            duste_qpah=duste_qpah, duste_gamma=duste_gamma,
            add_neb_emission=True, add_neb_continuum=True,
            nebemlineinspec=True, gas_logu=gas_logu,
            dust1_index=dust1_index, dust_tesc=dust_tesc,
            add_igm_absorption=False,
        )
        self.fixed_params.update(fsps_params)
        # zred only sets the lookback time; FSPS must return rest frame.
        self.basis = FastStepBasis(
            zcontinuous=1, reserved_params=["tage", "sigma_smooth", "zred"],
            **self.fixed_params)

    @property
    def wavelengths(self):
        """Rest-frame wavelength grid in Angstroms."""
        return self.basis.wavelengths

    def fsps_params(self, params, zred):
        """Translate emulator-convention parameters to FSPS parameters.

        Parameters
        ----------
        params : dict
            One pixel's parameters (scalars, ``logsfr_ratios`` of length
            ``nbins - 1``), in the model's conventions.
        zred : float

        Returns
        -------
        fsps_params : dict
            Includes ``agebins`` and ``mass`` (per bin, summing to 1 Msun).
        """
        def scalar(name, default=0.0):
            return float(np.squeeze(params.get(name, default)))

        agebins = continuity_agebins(zred, self.nbins)
        log_ratios = np.atleast_1d(np.asarray(
            params.get("logsfr_ratios", np.zeros(self.nbins - 1)),
            dtype=float))
        if log_ratios.size == 1 and self.nbins > 2:
            log_ratios = np.full(self.nbins - 1, log_ratios[0])
        if log_ratios.size != self.nbins - 1:
            raise ValueError(f"expected {self.nbins - 1} logsfr_ratios, "
                             f"got {log_ratios.size}")
        # Both interfaces use log10(SFR_young / SFR_old). The logarithm
        # used for emulator output fluxes does not change this input unit.
        mass = logsfr_ratios_to_masses(logmass=0.0,
                                       logsfr_ratios=log_ratios,
                                       agebins=agebins)
        dust2 = max(scalar("dust2"), 0.0)
        # Birth-cloud dust: SpectralModel ``dust1`` or ``dust_ratio``, else
        # the legacy emulator map's ``dust1_fraction``.
        if "dust1" in params:
            dust1 = max(scalar("dust1"), 0.0)
        elif "dust_ratio" in params:
            dust1 = scalar("dust_ratio") * dust2
        else:
            dust1 = scalar("dust1_fraction") * dust2
        return {
            "agebins": agebins,
            "mass": mass,
            "logzsol": scalar("logzsol"),
            "gas_logz": scalar("gas_logz"),
            "dust2": dust2,
            "dust1": dust1,
            "dust_index": scalar("dust_index"),
            # Emulator floors (training minima), see DEFAULT_PARAM_MAP.
            "fagn": max(scalar("fagn"), 1e-5),
            "agn_tau": max(scalar("agn_tau"), 5.0),
        }

    def _spectrum(self, base, **overrides):
        """Rest-frame maggies at 10 pc for ``base`` with ``overrides``."""
        call = dict(base)
        call.update(add_dust_emission=True, add_neb_emission=True,
                    add_neb_continuum=True)
        call.update(overrides)
        mass = np.asarray(call["mass"], dtype=float)
        _, spec, _ = self.basis.get_galaxy_spectrum(**call)
        # FastStepBasis normalizes per Msun formed; restore this mass.
        return spec * mass.sum() * _LSUN_HZ_TO_MAGGIES_10PC

    def _age_components(self, base, age_ranges):
        if age_ranges is None:
            sfh_agebins = base["agebins"]
            range_masses = np.diag(base["mass"])
            agebins = base["agebins"]
        else:
            sfh_agebins, range_masses, ranges = split_age_ranges(
                base["agebins"], base["mass"], age_ranges)
            agebins = np.log10(ranges)
        spectra = np.zeros((len(range_masses), self.wavelengths.size))
        for i, masses in enumerate(range_masses):
            if masses.sum() > 0:
                spectra[i] = self._spectrum(base, fagn=0.0,
                                            add_dust_emission=False,
                                            agebins=sfh_agebins, mass=masses)
        return {"age_bins": spectra, "agebins": agebins,
                "mass": range_masses.sum(axis=1)}

    def age_components(self, params, zred, age_ranges=None):
        """Attenuated light of the stars formed in each age range.

        One FSPS call per range; the other components are not computed.
        Units and outputs as the age keys of :meth:`components`.

        Returns
        -------
        components : dict
            ``age_bins`` ``(n_age, n_wave)``, ``agebins`` (log10 yr) and
            ``mass`` (fraction of the mass formed in each range).
        """
        out = self._age_components(self.fsps_params(params, zred), age_ranges)
        self.basis.update(add_dust_emission=True, add_neb_emission=True,
                          add_neb_continuum=True)
        return out

    def components(self, params, zred, nebular=True, age_ranges=None,
                   age_bins=True):
        """Decompose one pixel's spectrum into physical components.

        All spectra are rest frame, in maggies at 10 pc per Msun formed (the
        emulator's units). By construction (FSPS is linear in the SFH):

        - ``total = attenuated + dust_emission + agn``
        - ``intrinsic - attenuated = dust_absorbed``
        - ``sum(age_bins) = attenuated`` when the age ranges tile the SFH

        Parameters
        ----------
        params : dict
            One pixel's parameters (see :meth:`fsps_params`).
        zred : float
        nebular : bool, optional
            Also compute the nebular (line + continuum) contribution.
        age_ranges : sequence of ``(lo, hi)``, optional
            Lookback-time ranges in yr for ``age_bins``, e.g.
            ``[(0, 1e8), (1e8, 14e9)]``; see :func:`split_age_ranges`. One
            FSPS call each. Default: the SFH bins themselves.
        age_bins : bool, optional
            Compute the age breakdown (``age_bins``, ``agebins``, ``mass``);
            ``False`` skips those FSPS calls and omits the keys.

        Returns
        -------
        components : dict
            ``total``; ``agn`` (torus emission); ``dust_emission``;
            ``attenuated`` (stars + nebular after dust, no dust emission or
            AGN); ``intrinsic`` (the same before dust); ``dust_absorbed``;
            ``nebular`` (attenuated; if requested); and, with ``age_bins``,
            ``age_bins`` (``(n_age, n_wave)``, attenuated light of stars
            formed in each age range, with their nebular emission);
            ``agebins`` (the age ranges, log10 yr); ``mass`` (fraction of the
            mass formed in each range).
        """
        base = self.fsps_params(params, zred)
        total = self._spectrum(base)
        no_agn = self._spectrum(base, fagn=0.0)
        attenuated = self._spectrum(base, fagn=0.0, add_dust_emission=False)
        intrinsic = self._spectrum(base, fagn=0.0, add_dust_emission=False,
                                   dust1=0.0, dust2=0.0)
        out = {
            "total": total,
            "agn": total - no_agn,
            "dust_emission": no_agn - attenuated,
            "attenuated": attenuated,
            "intrinsic": intrinsic,
            "dust_absorbed": intrinsic - attenuated,
        }
        if age_bins:
            out.update(self._age_components(base, age_ranges))
        if nebular:
            no_neb = self._spectrum(base, fagn=0.0, add_dust_emission=False,
                                    add_neb_emission=False,
                                    add_neb_continuum=False)
            out["nebular"] = attenuated - no_neb
        # Leave FSPS in the full-model state for any later direct use.
        self.basis.update(add_dust_emission=True, add_neb_emission=True,
                          add_neb_continuum=True)
        return out
