"""The toy scene shared by the scene tests: a 3 x 3 grid, three bands, a smooth synthetic SSP table (written to a
temporary $SPASED_DATA) and the delayed-tau stellar model with Calzetti dust. Data are the model's own prediction
with 2% errors, so the truth is ``model.theta``."""
import numpy as np
import pytest


WAVE = np.logspace(2.5, 6, 400)
NODES = np.array([-1.0, -0.5, 0.0])
LOGAGE = np.linspace(5.5, 10.1, 40)


def make_toy_scene(tmp_path, monkeypatch, spatial, fixed=()):
    """``(model, observations, components)`` with ``spatial`` the spatial parameters (the rest shared) and
    ``fixed`` parameters held at their init."""
    pytest.importorskip("sedpy")
    from spased.spectral import data, DustAttenuation
    from spased.spectral.base import ModelComponents
    from spased.spectral.ssp import SSPStars
    from spased.spectral.sfh import DelayedTauSFH
    from spased import priors
    from spased.models import Model, PixelGrid
    from spased.observation.image_observation import ImageObservation
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    lw = np.log10(WAVE)[None, None, :]
    age = LOGAGE[None, :, None]
    lnu = ((1 + 0.2 * NODES)[:, None, None]
           * np.exp(-(lw - (3.4 + 0.12 * (age - 8.0)))**2 / 0.6)
           * 10**(-0.4 * (age - 8.0))) * 1e-3
    data.save_table(data.table_path("fsps_ssp", "smooth"),
                    dict(wave=WAVE, logzsol=NODES, logage=LOGAGE, lnu=lnu,
                         mass_surviving=np.full((3, 40), 0.8), lbol=np.ones((3, 40)),
                         log_qh=np.full((3, 40), 45.0)),
                    {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1})
    sm = ModelComponents([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()),
                        DustAttenuation("calzetti")])
    shared, spatial = sm.scene_configs(
        spatial=spatial,
        free={k: v for k, v in {"logmass": priors.TopHat(mini=6, maxi=12),
                                "tage": priors.TopHat(mini=0.1, maxi=8.0),
                                "tau": priors.TopHat(mini=0.1, maxi=10.0),
                                "logzsol": priors.TopHat(mini=-1.0, maxi=0.0),
                                "dust2": priors.TopHat(mini=0.0, maxi=2.0)}.items()
              if k not in fixed},
        init={"logmass": np.linspace(8.5, 9.5, 9), "tage": 3.0, "tau": 1.0,
              "logzsol": -0.5, "dust2": 0.3, "zred": 0.3})
    grid = PixelGrid(3, 3, 0.1)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    bands = ("sdss_g0", "sdss_r0", "sdss_i0")
    obs = [ImageObservation(np.full((3, 3), 1e-9), np.full((3, 3), 1e-10),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1) for f in bands]
    model = Model.from_configs(shared, spatial, grid, components=sm, verbose=False)
    pred, _ = model.predict(model.theta, obs, sps=sm)
    obs = [ImageObservation(np.asarray(p, dtype=float), 0.02 * np.asarray(p, dtype=float),
                            np.zeros((3, 3), bool), f, psf, 0.1, 0.1)
           for p, f in zip(pred, bands)]
    return model, obs, sm


