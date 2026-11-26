Please read the description of the mock test I'm proposing here and create the mock observations. Feel free to ask me any clarifying questions before you start.
# Mock quasar test suite

The purpose of this test suite is to demonstrate the recovery of joint quasar & host properties using spaSED. We construct a mock post-merger system of two galaxies, each modelled with simple Sersic profiles. After a merger, a quasar is triggered in one of the hosts. The system is imaged with a series of space- and ground-based instruments, which are modelled simultaneously. 

## The physical system

Galaxies: both are $n=1$ Sersic profiles viewed with some inclination, with overlapping light. The galaxies are located at $z=2$. Both have young star formation histories (modeling a merger-induced starburst).

### Scene properties

* 50x50 pixel thumbnail with 0.1"/px resolution
* Imaged with Rubin LSST (ugrizy), 0.7" PSF FWHM (assume constant across bands)
* Imaged with Euclid (VIS + YJH), different pixel scale and PSFs. 
* At z=2, 1" = 8.4 kpc, so at 0.1"/px 1 px = 840 pc. 
* Filters: Rubin ugrizy, Euclid VIS + YJH (provided in data/filters in the format `LSST.{filter}.dat` or `Euclid.{filter}.dat` where `filter` is either ugrizy or VIS/Y/J/H).
* Total SNR (same order): 50x5, 70, 30, 30, 30. #### Check this - is it reasonable? I don't know. 
* PSFs: use 0.7" Moffat for Rubin; empirical PSFs for Euclid (provided in data/psf)
  
### Source 1 properties

* Position: centre of the thumbnail
* Sersic index: n=1
* Effective radius: 5 kpc (~6px)
* Ellipticity: q=0.3
* PA: 30 deg 
* SFH: delayed-tau with t_age=0.1 and tau=2 
* Metallicity: solar
* Dust attenuation: tau = 0.3, no birth cloud dust, Calzetti
  
### Source 2 properties

* Position: Offset by (15, 15) kpc
* Sersic index: n=2
* Effective radius: 3 kpc
* Ellipticity: q=0.5
* PA: 115 deg 
* SFH: delayed-tau with t_age=0.1 and tau=2 
* Metallicity: solar
* Dust attenuation: tau = 0.3, no birth cloud dust, Calzetti

### Quasar properties

* Position: image centre
* Temple quasar model (with default settings).
* Dust attenuation (dust4): 1.0
* Quasar luminosity: log L (5500A): 12
* Everything else is default
  
## To do 

* Create mock observations of this system including flux maps and error maps (`generate_mock.py`). Mocks should live in `./data/observations/`.
* Use the full spectral library from spaSED
* We will then fit this data with spaSED and see how well recovery works. 