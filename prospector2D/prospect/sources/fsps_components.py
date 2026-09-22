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
``agn_tau``. Note that ``logsfr_ratios`` are **natural-log** SFR ratios there
(they fill the emulator's ln slot unchanged), and are converted accordingly.

Settings the emulator does not take as inputs (dust-emission parameters,
``gas_logu``, ``dust1_index``) are constructor arguments; comparing the FSPS
total with the emulator total (``JaxSceneModel.component_sed(..., sps=...)``)
checks that they match the training setup.
"""

import numpy as np

from .constants import to_cgs_at_10pc, jansky_cgs
from ..models.transforms import logsfr_ratios_to_masses

__all__ = ["ProspectorAlphaComponents", "continuity_agebins"]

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
    Each :meth:`components` call runs FSPS ``5 + nbins`` times (about
    0.1-1 s each), so aperture decompositions scale with the pixel count.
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
        ln_ratios = np.atleast_1d(np.asarray(
            params.get("logsfr_ratios", np.zeros(self.nbins - 1)),
            dtype=float))
        if ln_ratios.size == 1 and self.nbins > 2:
            ln_ratios = np.full(self.nbins - 1, ln_ratios[0])
        if ln_ratios.size != self.nbins - 1:
            raise ValueError(f"expected {self.nbins - 1} logsfr_ratios, "
                             f"got {ln_ratios.size}")
        mass = logsfr_ratios_to_masses(logmass=0.0,
                                       logsfr_ratios=ln_ratios / np.log(10),
                                       agebins=agebins)
        dust2 = max(scalar("dust2"), 0.0)
        return {
            "agebins": agebins,
            "mass": mass,
            "logzsol": scalar("logzsol"),
            "gas_logz": scalar("gas_logz"),
            "dust2": dust2,
            "dust1": scalar("dust1_fraction") * dust2,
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

    def components(self, params, zred, nebular=True):
        """Decompose one pixel's spectrum into physical components.

        All spectra are rest frame, in maggies at 10 pc per Msun formed (the
        emulator's units). By construction (FSPS is linear in the SFH):

        - ``total = attenuated + dust_emission + agn``
        - ``intrinsic - attenuated = dust_absorbed``
        - ``sum(age_bins) = attenuated``

        Parameters
        ----------
        params : dict
            One pixel's parameters (see :meth:`fsps_params`).
        zred : float
        nebular : bool, optional
            Also compute the nebular (line + continuum) contribution.

        Returns
        -------
        components : dict
            ``total``; ``agn`` (torus emission); ``dust_emission``;
            ``attenuated`` (stars + nebular after dust, no dust emission or
            AGN); ``intrinsic`` (the same before dust); ``dust_absorbed``;
            ``nebular`` (attenuated; if requested); ``age_bins``
            (``(nbins, n_wave)``, attenuated light of stars formed in each
            bin, with their nebular emission); ``agebins``; ``mass``
            (fraction formed per bin).
        """
        base = self.fsps_params(params, zred)
        total = self._spectrum(base)
        no_agn = self._spectrum(base, fagn=0.0)
        attenuated = self._spectrum(base, fagn=0.0, add_dust_emission=False)
        intrinsic = self._spectrum(base, fagn=0.0, add_dust_emission=False,
                                   dust1=0.0, dust2=0.0)
        age_bins = np.zeros((self.nbins, total.size))
        for i, m in enumerate(base["mass"]):
            if m > 0:
                one_bin = np.where(np.arange(self.nbins) == i, m, 0.0)
                age_bins[i] = self._spectrum(base, fagn=0.0,
                                             add_dust_emission=False,
                                             mass=one_bin)
        out = {
            "total": total,
            "agn": total - no_agn,
            "dust_emission": no_agn - attenuated,
            "attenuated": attenuated,
            "intrinsic": intrinsic,
            "dust_absorbed": intrinsic - attenuated,
            "age_bins": age_bins,
            "agebins": base["agebins"],
            "mass": base["mass"],
        }
        if nebular:
            no_neb = self._spectrum(base, fagn=0.0, add_dust_emission=False,
                                    add_neb_emission=False,
                                    add_neb_continuum=False)
            out["nebular"] = attenuated - no_neb
        # Leave FSPS in the full-model state for any later direct use.
        self.basis.update(add_dust_emission=True, add_neb_emission=True,
                          add_neb_continuum=True)
        return out
