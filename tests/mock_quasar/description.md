
# Mock quasar test suite

The purpose of this test suite is to demonstrate the recovery of joint quasar & host properties using spaSED. We construct a mock post-merger system of two galaxies, each modelled with simple Sersic profiles. After a merger, a quasar is triggered in one of the hosts. The system is imaged with a series of space- and ground-based instruments, which are modelled simultaneously. 

## The physical system

Galaxies: Sersic profiles ($n=1$ and $n=3$) viewed with some inclination, with overlapping light. The galaxies are located at $z=2$. Both have the same star formation history (a double power law that rose to a peak ~0.6 Gyr before $z=2$), so the overlapping light is a single per-pixel SED with the summed mass.

### Scene properties

* 60x60 pixel thumbnail with 0.1"/px resolution (6"). Changed from 50x50: 5" is not a whole number of NISP pixels (16.67 at 0.3"), and spaSED needs matching footprints. 6" is 30 LSST px and 20 NISP px, and keeps source 2's centre ~20 px inside the nearest edge.
* Imaged with Rubin LSST (ugrizy), 0.7" PSF FWHM (assume constant across bands). Moffat with beta = 4.765 (Trujillo et al. 2001).
* Imaged with Euclid (VIS + YJH), different pixel scale and PSFs. 
* Cosmology: WMAP9, the spaSED default (`spased.utils.cosmology`), for both the geometry and the luminosities. At z=2, 1" = 8.55 kpc, so at 0.1"/px 1 px = 855 pc. 
* Filters: Rubin ugrizy, Euclid VIS + YJH (provided in data/filters in the format `LSST.{filter}.dat` or `Euclid.{filter}.dat` where `filter` is either ugrizy or VIS/Y/J/H).
* PSFs and depths are given in a table below. Empirical PSFs are in `./data/psfs/Euclid.{filter}.PSF.fits` (all at 0.1"/px). Their centroids are ~1 px off the stamp centre in both axes, so the script recentres them by an integer shift (and clips the few tiny negative VIS values). The FWHMs in the table are from the PSF headers.
  

| Filter | Pixel scale ["] | PSF FWHM ["] | PSF type | Depth (AB) |
| --- | --- | --- | --- | --- |
| LSST u | 0.2 | 0.7 | Moffat | 25.89 (5σ point, 10 yr) |
| LSST g | 0.2 | 0.7 | Moffat | 27.35 (5σ point, 10 yr) |
| LSST r | 0.2 | 0.7 | Moffat | 27.35 (5σ point, 10 yr) |
| LSST i | 0.2 | 0.7 | Moffat | 26.96 (5σ point, 10 yr) |
| LSST z | 0.2 | 0.7 | Moffat | 26.32 (5σ point, 10 yr) |
| LSST y | 0.2 | 0.7 | Moffat | 25.31 (5σ point, 10 yr) |
| Euclid VIS | 0.1 | 0.21 | Empirical | 24.5 (10σ extended) |
| Euclid Y | 0.3 | 0.49 | Empirical (oversampled to 0.1")| 24.0 (5σ point) |
| Euclid J | 0.3 | 0.53 | Empirical (oversampled to 0.1")| 24.0 (5σ point) |
| Euclid H | 0.3 | 0.58 | Empirical (oversampled to 0.1") | 24.0 (5σ point) |

### Noise

The originally proposed total SNR of 1000 per band is too optimistic: roughly 10x what Euclid Wide gave for the first version of this system (log L(5500) = 12, the quasar at H ≈ 20.7 after dust with a total S/N of ~100; the host at ~22-23 mag in LSST g/r with a few hundred at most). That is closer to Euclid Deep. So the noise is set by survey depths instead (the current magnitudes and S/N per band are in `summary.json` and the script's printout):

* Sky: Gaussian, sigma per pixel set so that the band reaches its depth (background-limited). Point-source depths use the PSF-weighted S/N. The VIS depth is for the VIS requirement's extended source, a 0.3" FWHM galaxy in a 1.3" diameter aperture.
* Source: Poisson in electrons, using the band zeropoint (1 e-/s) and the total exposure time.
* Error map: sqrt(sky^2 + source variance), computed from the noiseless model. One noise realisation with a fixed seed.
* LSST: zeropoints and single-visit depths from SMTN-002. 10-year depth = single visit + 1.25 log10(N_visits), and exposure = N_visits x 30 s.
* Euclid: depths from the Euclid Wide Survey page. NISP zeropoints from Schirmer et al. (2022) Table 3. The VIS zeropoint (25.77) is derived from the VIS filter curve, calibrated on the NISP ones.
* **To check:** the LSST visit counts (56/80/184/184/160/160), and the Euclid Wide exposure times (VIS 4x566 s, NISP 4x87.2 s per band). Neither came from a primary source.
* The script prints the resulting total S/N per band and the maximum per-pixel S/N (for deciding on an `error_floor` in the fit).

### Conventions

* Pixel coordinates on the model grid, pixel centres at integers, image centre at (29.5, 29.5).
* PA counter-clockwise from +y towards -x (north through east, with north up and east left).
* Effective radius along the semi-major axis, q = b/a.
* Stellar mass = total mass formed by the whole galaxy. The light falling outside the thumbnail is lost (~0.02% of source 1, ~6% of source 2, whose $n=3$ wings are extended).

### Source 1 properties

* Position: centre of the thumbnail
* Stellar mass: log M = 10.0
* Sersic index: n=1
* Effective radius: 5 kpc (~5.8 px)
* Ellipticity: q=0.3
* PA: 30 deg 
* SFH: see below (same for both sources)
* Metallicity: solar
* Dust attenuation: tau = 0.3, no birth cloud dust, Calzetti
  
### Source 2 properties

* Position: Offset by (8, 2.5) kpc in (y, x), i.e. (9.4, 2.9) px, centre at (38.9, 32.4)
* Stellar mass: log M = 10.0
* Sersic index: n=3
* Effective radius: 6 kpc (~7.0 px)
* Ellipticity: q=0.5
* PA: 115 deg 
* SFH: see below (same for both sources)
* Metallicity: solar
* Dust attenuation: tau = 0.3, no birth cloud dust, Calzetti

### Star formation history (both sources)

* Double power law (`DoublePowerLawSFH`, the Bagpipes form of Carnall et al. 2018): SFR ∝ 1 / ((t/τ)^α + (t/τ)^-β), t = time since the Big Bang.
* τ = 3 Gyr, α = 5 (falling slope), β = 2.5 (rising slope).
* At z=2 (age of the universe 3.33 Gyr) the SFR peaked ~0.6 Gyr earlier and is still ~77% of the peak; mass-weighted age ~0.9 Gyr, half the mass formed in the last ~0.84 Gyr.

Both sources: nebular lines and continuum on (gas_logz tied to logzsol, gas_logu = -2 default). Ly-alpha is kept, as in FSPS; at z=2 it falls in LSST u. IGM absorption on.

### Quasar properties

* Position: image centre (spaSED `PointSource`)
* Temple quasar model: `QSOGenAGN` with default settings
* Dust attenuation (dust4): 1.0, with QSOGen's quasar curve (`temple21_qso`). The quasar also sees the host's dust2 = 0.3 (spaSED default).
* Quasar luminosity: log λL_λ(5500 Å) / L☉ = 13 (pre-line continuum; spaSED `log_lagn_5500`)
* Everything else is default
  
## To do 

* ~~Create mock observations of this system including flux maps and error maps (`generate_mock.py`). Mocks should live in `./data/observations/`.~~ Done, not yet run (needs the GPU server): `python generate_mock.py --plot`. Writes one FITS file per band, `data/observations/{band}.fits` (`LSST_u` … `LSST_y`, `Euclid_VIS`, `Euclid_Y/J/H`; extensions SCI, ERR, PSF and the noiseless MODEL / HOST / QSO; load all of them as an `ObservationSet` with `generate_mock.load_observations()`), `data/truth.fits` (parameter maps and pre-PSF model-grid images) and `data/summary.json`.
* ~~Use the full spectral library from spaSED~~ Exact FSPS SSP basis at full resolution, no photometry emulator. The mock is made with spaSED's own forward model, so a fit with the same components has no model mismatch.
* Check the unverified noise numbers above.
* We will then fit this data with spaSED and see how well recovery works. 
