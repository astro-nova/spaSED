"""Parametric sources rendered as derived per-pixel maps (spased.models.source_profiles; design
todo/parametric_agn.md): quadratic B-spline deposition, the layout's derived fields, gradients in the centre, the
params' "parametric" section, the forward model against the same map given per pixel, and the one-zone model / lift
of a source's total."""
import numpy as np
import pytest

from spased.models.parameter_layout import ParameterLayout
from spased.models.source_profiles import PointSource, bspline2_weights, W_FLOOR, parametric_configs
from spased.priors import TopHat


def _shared(log_l=10.0, yc=3.3, xc=4.6, half=1.5):
    return {"log_lagn_5500_total": {"N": 1, "isfree": True, "init": np.array([log_l]),
                                    "prior": TopHat(mini=3.0, maxi=14.0)},
            "log_lagn_5500_yc": {"N": 1, "isfree": True, "init": np.array([yc]),
                                 "prior": TopHat(mini=yc - half, maxi=yc + half)},
            "log_lagn_5500_xc": {"N": 1, "isfree": True, "init": np.array([xc]),
                                 "prior": TopHat(mini=xc - half, maxi=xc + half)}}


def _spatial(field_free=False):
    out = {"logmass": {"N": 1, "isfree": True, "init": 8.0, "prior": TopHat(mini=6.0, maxi=12.0)},
           "log_lagn_5500": {"N": 1, "isfree": field_free, "init": 0.0}}
    if field_free:
        out["log_lagn_5500"]["prior"] = TopHat(mini=-50.0, maxi=20.0)
    return out


def _layout(grid=(8, 9), **kw):
    return ParameterLayout(_shared(**kw), _spatial(), grid, derived=[PointSource()])


# ---------------------------------------------------------------------------
# deposition
# ---------------------------------------------------------------------------

def test_bspline2_weights_conserve_flux_centroid_and_spread():
    """Per axis, for any position at least 1.5 px inside the grid: weights >= 0, sum 1, centroid exact, variance
    exactly 1/4 px^2 (position-independent), at most 3 nonzero."""
    c = np.array([3.0, 3.5, 3.25, 4.9, 2.01, 5.5 - 1e-9])
    w = bspline2_weights(c, 10)
    x = np.arange(10.0)
    assert np.all(w >= 0) and np.all(np.sum(w > 0, axis=1) <= 3)
    np.testing.assert_allclose(w.sum(1), 1.0, atol=1e-12)
    np.testing.assert_allclose(w @ x, c, atol=1e-12)
    np.testing.assert_allclose(w @ x ** 2 - c ** 2, 0.25, atol=1e-9)


def test_bspline2_weights_are_continuously_differentiable():
    """The second difference stays bounded (|B''| <= 2) across the support's breakpoints, pixel centres and
    half-pixels: a kink (bilinear) would make it grow like 1 / h."""
    h = 1e-4
    for c0 in (3.0, 3.5, 4.5, 2.5 + 1e-3):
        c = np.array([c0 - h, c0, c0 + h])
        w = bspline2_weights(c, 10)
        d2 = (w[2] - 2 * w[1] + w[0]) / h ** 2
        assert np.max(np.abs(d2)) <= 2.0 + 1e-3, (c0, np.max(np.abs(d2)))


# ---------------------------------------------------------------------------
# the layout's derived field
# ---------------------------------------------------------------------------

def test_point_source_field_sums_to_the_total_and_floors_elsewhere():
    lay = _layout()
    th = lay.initial_theta()
    f = lay.unpack(th, xp=np)["log_lagn_5500"]
    w = 10.0 ** (f - 10.0)
    on = w > 2 * W_FLOOR
    assert on.sum() == 9                                             # 3 x 3 pixels
    np.testing.assert_allclose(w[on].sum(), 1.0, rtol=1e-12)
    np.testing.assert_allclose(f[~on], 10.0 + np.log10(W_FLOOR))
    yy, xx = np.meshgrid(np.arange(8.0), np.arange(9.0), indexing="ij")
    np.testing.assert_allclose([np.sum(w[on] * yy[on]), np.sum(w[on] * xx[on])], [3.3, 4.6], atol=1e-12)
    # initial params carry the generated field; the field is not in theta
    np.testing.assert_allclose(lay.initial_params()["log_lagn_5500"], f)
    assert "log_lagn_5500" not in lay.theta_index and lay.derived_names == ("log_lagn_5500",)
    assert lay.derived_bounds("log_lagn_5500") == (3.0, 14.0)


def test_point_source_field_jax_matches_numpy():
    jnp = pytest.importorskip("jax.numpy")
    lay = _layout()
    th = lay.initial_theta()
    f_np = lay.unpack(th, xp=np)["log_lagn_5500"]
    f_j = np.asarray(lay.unpack(jnp.asarray(th, jnp.float32))["log_lagn_5500"], float)
    on = f_np > 0
    np.testing.assert_allclose(f_j[on], f_np[on], atol=2e-5)
    np.testing.assert_allclose(f_j[~on], f_np[~on], atol=1e-4)


def test_point_source_centroid_gradient_is_exact():
    """d(centroid)/d(centre) = 1 and the spread does not move with the centre (JAX gradients through the
    layout's unpack, float32)."""
    jax = pytest.importorskip("jax")
    jnp = jax.numpy
    lay = _layout()
    i_l, i_y, i_x = (lay.theta_index[n].start for n in ("log_lagn_5500_total", "log_lagn_5500_yc",
                                                         "log_lagn_5500_xc"))

    def moments(theta):
        f = lay.unpack(theta)["log_lagn_5500"]
        w = 10.0 ** (f - theta[i_l])
        xs = jnp.arange(9.0)[None, :]
        cx = jnp.sum(w * xs)
        return jnp.stack([cx, jnp.sum(w * (xs - theta[i_x]) ** 2)])

    for yc, xc in ((3.3, 4.6), (3.0, 4.0), (3.5, 4.5), (2.9, 5.2)):
        th = lay.initial_theta()
        th[i_y], th[i_x] = yc, xc
        J = np.asarray(jax.jacfwd(moments)(jnp.asarray(th, jnp.float32)), float)
        np.testing.assert_allclose(J[0, [i_l, i_y, i_x]], [0.0, 0.0, 1.0], atol=2e-4)
        np.testing.assert_allclose(J[1, [i_y, i_x]], [0.0, 0.0], atol=2e-3)


def test_point_source_validation():
    with pytest.raises(ValueError, match="configure it fixed"):
        ParameterLayout(_shared(), _spatial(field_free=True), (8, 9), derived=[PointSource()])
    sh = _shared()
    del sh["log_lagn_5500_xc"]
    with pytest.raises(ValueError, match="not in the model"):
        ParameterLayout(sh, _spatial(), (8, 9), derived=[PointSource()])
    with pytest.raises(ValueError, match="more than one source"):
        ParameterLayout(_shared(), _spatial(), (8, 9), derived=[PointSource(), PointSource()])
    # a fixed centre: the centre parameters stay in the layout, outside theta
    sh = _shared()
    for n in ("log_lagn_5500_yc", "log_lagn_5500_xc"):
        sh[n] = {"N": 1, "isfree": False, "init": sh[n]["init"]}
    lay = ParameterLayout(sh, _spatial(), (8, 9), derived=[PointSource()])
    assert lay.ndim == 1 + 72


def test_parametric_section_configs():
    """params["parametric"]: names <field>_<parameter>; free when a prior is given; a free parameter without init
    starts at its prior's midpoint; every profile parameter required, unknown ones refused; a model by name,
    class or instance."""
    mp = {"total": {"init": 11.0, "prior": TopHat(mini=3.0, maxi=14.0)},
          "yc": {"prior": TopHat(mini=10.0, maxi=40.0)},
          "xc": {"free": False, "init": 25.5}}
    for model in ("point", "PointSource", PointSource, PointSource()):
        srcs, ent = parametric_configs({"log_lagn_5500": {"model": model, "model_params": mp}})
        assert len(srcs) == 1 and isinstance(srcs[0], PointSource) and srcs[0].field == "log_lagn_5500"
        assert sorted(ent) == ["log_lagn_5500_total", "log_lagn_5500_xc", "log_lagn_5500_yc"]
    assert ent["log_lagn_5500_total"]["isfree"] and ent["log_lagn_5500_total"]["init"][0] == 11.0
    assert ent["log_lagn_5500_yc"]["isfree"] and ent["log_lagn_5500_yc"]["init"][0] == 25.0
    assert not ent["log_lagn_5500_xc"]["isfree"] and "prior" not in ent["log_lagn_5500_xc"]
    with pytest.raises(KeyError, match="missing"):
        parametric_configs({"log_lagn_5500": {"model": "point", "model_params": {"total": mp["total"]}}})
    with pytest.raises(KeyError, match="unknown"):
        parametric_configs({"log_lagn_5500": {"model": "point", "model_params": {**mp, "sigma": mp["yc"]}}})
    with pytest.raises(KeyError, match="unknown parametric model"):
        parametric_configs({"log_lagn_5500": {"model": "sersic9", "model_params": mp}})
    with pytest.raises(ValueError, match="needs an init"):
        parametric_configs({"log_lagn_5500": {"model": "point", "model_params": {**mp, "xc": {"free": False}}}})


# ---------------------------------------------------------------------------
# the scene model
# ---------------------------------------------------------------------------

def _agn_models(tmp_path, monkeypatch):
    """A 3 x 3 scene with stars and a power-law AGN: model A generates the AGN map from a point source at the
    grid centre (all 9 pixels lit), model B has the same map as a free per-pixel field."""
    pytest.importorskip("sedpy")
    from toy_scene import WAVE, LOGAGE, NODES
    from spased.spectral import data, DustAttenuation
    from spased.spectral.agn import AGNDisk
    from spased.spectral.base import ModelComponents
    from spased.spectral.ssp import SSPStars
    from spased.spectral.sfh import DelayedTauSFH
    from spased.models import Model, PixelGrid
    from spased.observation.image_observation import ImageObservation
    monkeypatch.setenv("SPASED_DATA", str(tmp_path))
    lw = np.log10(WAVE)[None, None, :]
    age = LOGAGE[None, :, None]
    lnu = ((1 + 0.2 * NODES)[:, None, None] * np.exp(-(lw - (3.4 + 0.12 * (age - 8.0))) ** 2 / 0.6)
           * 10 ** (-0.4 * (age - 8.0))) * 1e-15          # stars and the AGN of comparable brightness
    data.save_table(data.table_path("fsps_ssp", "smooth"),
                    dict(wave=WAVE, logzsol=NODES, logage=LOGAGE, lnu=lnu, mass_surviving=np.full((3, 40), 0.8),
                         lbol=np.ones((3, 40)), log_qh=np.full((3, 40), 45.0)),
                    {"schema": {"name": "fsps_ssp_grid", "version": 1}, "imf_type": 1})
    sm = ModelComponents([SSPStars("smooth", basis="ssp", sfh=DelayedTauSFH()), AGNDisk(template="powerlaw"),
                          DustAttenuation("calzetti")])
    grid = PixelGrid(3, 3, 0.1)
    T = TopHat
    params_a = {
        "shared": {"tage": {"init": 3.0}, "tau": {"init": 1.0}, "logzsol": {"init": -0.5}, "zred": {"init": 0.3}},
        "spatial": {"logmass": {"free": True, "init": np.linspace(8.5, 9.5, 9).reshape(3, 3),
                                "prior": T(mini=6, maxi=12)},
                    "dust2": {"free": True, "init": 0.3, "prior": T(mini=0.0, maxi=2.0)}},
        "parametric": {"log_lagn_5500": {"model": "point", "model_params": {
            "total": {"free": True, "init": 9.5, "prior": T(mini=3.0, maxi=14.0)},
            "yc": {"free": True, "init": 1.0, "prior": T(mini=0.6, maxi=1.4)},
            "xc": {"free": True, "init": 1.0, "prior": T(mini=0.6, maxi=1.4)}}}}}
    model_a = Model(sm, params_a, grid, verbose=False)
    agn_map = model_a.layout.unpack(model_a.theta, xp=np)["log_lagn_5500"]
    params_b = {"shared": params_a["shared"],
                "spatial": {**params_a["spatial"],
                            "log_lagn_5500": {"free": True, "init": agn_map, "prior": T(mini=-50.0, maxi=20.0)}}}
    model_b = Model(sm, params_b, grid, verbose=False)
    # the sectioned form refuses contradictions
    with pytest.raises(ValueError, match="contradicts its section"):
        Model(sm, {"shared": {"dust2": {"spatial": True, "init": 0.3}}}, grid, verbose=False)
    with pytest.raises(ValueError, match="generated by a parametric source"):
        Model(sm, {**params_a, "spatial": {**params_a["spatial"], "log_lagn_5500": {"init": 0.0}}}, grid,
              verbose=False)
    psf = np.zeros((3, 3))
    psf[1, 1] = 1.0
    obs = [ImageObservation(np.full((3, 3), 1e-9), np.full((3, 3), 1e-10), np.zeros((3, 3), bool), f, psf,
                            0.1, 0.1) for f in ("sdss_g0", "sdss_r0", "sdss_i0")]
    return model_a, model_b, obs, sm


def test_derived_map_predicts_the_same_images_as_the_map_per_pixel(tmp_path, monkeypatch):
    model_a, model_b, obs, sm = _agn_models(tmp_path, monkeypatch)
    pa, _ = model_a.predict(model_a.theta, obs, sps=sm)
    pb, _ = model_b.predict(model_b.theta, obs, sps=sm)
    for a, b in zip(pa, pb):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=2e-5)
    # the AGN contributes: a faint source changes the images
    th = model_a.theta.copy()
    th[model_a.theta_index["log_lagn_5500_total"]] = 3.0
    pf, _ = model_a.predict(th, obs, sps=sm)
    assert max(np.max(np.abs(np.asarray(a) - np.asarray(f)) / np.abs(np.asarray(a)))
               for a, f in zip(pa, pf)) > 1e-3
    # set_parameters refreshes the generated map
    model_a.set_parameters(th)
    np.testing.assert_allclose(np.log10(np.sum(10.0 ** model_a.params["log_lagn_5500"])), 3.0, atol=1e-9)


def test_one_zone_model_and_lift_map_the_source_total(tmp_path, monkeypatch):
    from spased.fitting.integrated import one_zone_model, lift
    model_a, _, _, sm = _agn_models(tmp_path, monkeypatch)
    model1, approx = one_zone_model(model_a, sm)
    lay1 = model1.layout
    assert lay1.is_free("log_lagn_5500") and "log_lagn_5500_yc" not in lay1 and "log_lagn_5500_total" not in lay1
    assert lay1.field_bounds("log_lagn_5500")[1].max() == 14.0 and "log_lagn_5500" in approx
    d = model1.theta.copy()
    d[model1.theta_index["log_lagn_5500"]] = 10.5
    th = lift(model_a, model1, d, sps=sm)
    got = model_a.layout.unpack(th, xp=np)
    np.testing.assert_allclose(got["log_lagn_5500_total"], 10.5)
    np.testing.assert_allclose(got["log_lagn_5500_yc"], 1.0)
    np.testing.assert_allclose(got["log_lagn_5500_xc"], 1.0)
    np.testing.assert_allclose(np.log10(np.sum(10.0 ** got["log_lagn_5500"])), 10.5, atol=1e-9)


def test_a_source_starts_at_its_configured_centre(tmp_path, monkeypatch):
    """A lifted start keeps the source's configured centre, whatever state the model holds by then; it is part of stage
    3's identity."""
    from types import SimpleNamespace
    from spased.fitting.integrated import one_zone_model
    from spased.fitting.stages import _configured_values
    model_a, _, _, sm = _agn_models(tmp_path, monkeypatch)
    integ = SimpleNamespace(model1=one_zone_model(model_a, sm)[0])
    moved = model_a.theta.copy()
    moved[model_a.theta_index["log_lagn_5500_xc"]] = 1.3
    model_a.set_parameters(moved)
    got = _configured_values(model_a, "dynesty_best_fit", integ, None)
    assert {k: float(v[0]) for k, v in got.items()} == {"log_lagn_5500_yc": 1.0, "log_lagn_5500_xc": 1.0}
    assert list(_configured_values(model_a, "dynesty_best_fit", integ, {"log_lagn_5500_yc": 1.1})) == ["log_lagn_5500_xc"]
    assert set(_configured_values(model_a, "configured", None, None)) == set(model_a.layout.free_names)
    assert _configured_values(model_a, "custom", None, None) == {}


def test_fit_amplitudes_refines_the_source_total_and_centre(tmp_path, monkeypatch):
    """Stage 3's refinement includes a parametric source's free parameters by default (review 2026-11-24): from
    a displaced, fainter start it recovers the total and centre that generated noise-free images."""
    from spased.fitting.integrated import fit_amplitudes
    from spased.observation.image_observation import ImageObservation
    model_a, _, obs, sm = _agn_models(tmp_path, monkeypatch)
    truth = model_a.theta.copy()
    pred, _ = model_a.predict(truth, obs, sps=sm)
    obs_t = [ImageObservation(np.asarray(p, float), 0.02 * np.asarray(p, float), np.zeros((3, 3), bool),
                              o.filter_name, np.asarray(o.psf), 0.1, 0.1) for p, o in zip(pred, obs)]
    ti = model_a.theta_index
    th0 = truth.copy()
    th0[ti["log_lagn_5500_total"]] = 9.0
    th0[ti["log_lagn_5500_xc"]] = 1.25
    th1, _, rec = fit_amplitudes(model_a, obs_t, sm, th0[None], maxiter=500, progress=False)
    assert {"log_lagn_5500_total", "log_lagn_5500_xc", "log_lagn_5500_yc", "logmass"} <= set(rec[0]["fields"])
    assert rec[0]["lnp_after"] > rec[0]["lnp_before"]
    np.testing.assert_allclose(th1[0][ti["log_lagn_5500_total"]], 9.5, atol=0.05)
    np.testing.assert_allclose(th1[0][ti["log_lagn_5500_xc"]], 1.0, atol=0.05)
    # fields= still restricts the refinement
    th2, _, rec2 = fit_amplitudes(model_a, obs_t, sm, th0[None], maxiter=5, progress=False, fields=["logmass"])
    assert rec2[0]["fields"] == ["logmass"]
    np.testing.assert_array_equal(th2[0][ti["log_lagn_5500_xc"]], th0[ti["log_lagn_5500_xc"]])


def test_one_zone_report_quantities_name_the_source_total(tmp_path, monkeypatch):
    """report_quantities on the integrated result: the source's total resolves to the one-zone field; its centre
    has no one-zone value and is skipped (it raised 'unknown quantity' before, 2026-11-24)."""
    from spased.fitting.integrated import one_zone_model
    from spased.fitting.quantities import resolve_quantities, batch_fields
    model_a, _, _, sm = _agn_models(tmp_path, monkeypatch)
    model1, _ = one_zone_model(model_a, sm)
    qs = resolve_quantities(model1, ["log_lagn_5500_total", "log_lagn_5500_xc"], verbose=False)
    assert [q.name for q in qs] == ["log_lagn_5500_total"]
    th = model1.theta.copy()
    th[model1.theta_index["log_lagn_5500"]] = 10.25
    np.testing.assert_allclose(qs[0].func(batch_fields(model1, th[None]), model1), [10.25], atol=1e-9)


def test_emulator_check_within_for_the_one_zone_model():
    """check_model(within=True) (the one-zone model on the scene's tables): boxes inside the built ones pass,
    amplitudes may have any box, a box reaching outside is refused; the default still requires equal boxes."""
    from spased.models.photometry_emulator import PhotometryEmulator
    emu = PhotometryEmulator([], [], 0.0, covered={"dust2": (0.0, 2.0), "logmass": (4.0, 12.0)})

    def lay(d2, lm):
        return ParameterLayout({}, {"dust2": {"N": 1, "isfree": True, "init": 0.5, "prior": TopHat(mini=d2[0], maxi=d2[1])},
                                    "logmass": {"N": 1, "isfree": True, "init": 9.0,
                                                "prior": TopHat(mini=lm[0], maxi=lm[1])}}, (1, 1))
    ok = lay((0.0, 1.0), (7.0, 13.0))
    emu.check_model(ok, ok.theta_index, within=True)
    with pytest.raises(ValueError, match="changed since"):
        emu.check_model(ok, ok.theta_index)
    out = lay((0.0, 3.0), (7.0, 12.0))
    with pytest.raises(ValueError, match="not inside"):
        emu.check_model(out, out.theta_index, within=True)


def test_one_zone_prior_mapping_for_the_source(tmp_path, monkeypatch):
    """integrated_prior_mapping may name the source's field or its total (the same one-zone parameter)."""
    from spased.fitting.integrated import one_zone_model
    model_a, _, _, sm = _agn_models(tmp_path, monkeypatch)
    for key in ("log_lagn_5500", "log_lagn_5500_total"):
        model1, approx = one_zone_model(model_a, sm, prior_mapping={key: TopHat(mini=10.0, maxi=14.0)})
        lo, hi = model1.layout.field_bounds("log_lagn_5500")
        assert (lo.min(), hi.max()) == (10.0, 14.0)
        assert approx["log_lagn_5500"]["source"] == "integrated_prior_mapping"
        assert 10.0 <= model1.theta[model1.theta_index["log_lagn_5500"]][0] <= 14.0
    with pytest.raises(ValueError, match="not both"):
        one_zone_model(model_a, sm, prior_mapping={"log_lagn_5500": TopHat(mini=10.0, maxi=14.0),
                                                   "log_lagn_5500_total": TopHat(mini=10.0, maxi=14.0)})


def test_one_zone_model_accepts_the_scene_emulator_with_a_narrower_box(tmp_path, monkeypatch):
    """The one-zone model's own emulator check (prepare_obs -> _checked_emulator) uses the containment rule: a
    narrower integrated_prior_mapping box (logmass T(7, 12) against the per-pixel 6-12 here) passed stage 2's
    check but was refused there (2026-11-24)."""
    from types import SimpleNamespace
    from spased.fitting.integrated import one_zone_model
    from spased.models.photometry_emulator import PhotometryEmulator
    model_a, _, obs, sm = _agn_models(tmp_path, monkeypatch)
    lo, hi = model_a.layout.bounds()
    covered = {n: (float(lo[i].min()), float(hi[i].max())) for n, i in model_a.theta_index.items()}
    covered["log_lagn_5500"] = model_a.layout.derived_bounds("log_lagn_5500")
    bands = [o.filter_name for o in obs]
    emu = PhotometryEmulator([], bands, 0.3, covered=covered)
    model1, _ = one_zone_model(model_a, sm, prior_mapping={"logmass": TopHat(mini=7.0, maxi=12.0),
                                                           "log_lagn_5500": TopHat(mini=10.0, maxi=14.0)})
    model1.emulator = emu
    assert model1._checked_emulator([SimpleNamespace(filter_name=b) for b in bands], 0.3, False) is emu

