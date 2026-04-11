"""Tests for the Sersic fitting and logmass initialization utilities."""

import numpy as np
import pytest

from prospect.models.initialization import (
    sersic_2d, fit_sersic_2d, initialize_logmass_from_image
)
from prospect.models.pixel_grid import PixelGrid


class TestSersic2D:
    """Tests for the 2D Sersic profile function."""

    def test_peak_at_center(self):
        """Sersic profile should peak at the center."""
        yy, xx = np.mgrid[:51, :51]
        img = sersic_2d((yy, xx), I_e=1.0, r_e=10.0, n=1.0,
                        x0=25.0, y0=25.0, ellip=0.0, theta=0.0)
        assert img[25, 25] == img.max()

    def test_circular_symmetry(self):
        """A circular (ellip=0) Sersic should be radially symmetric."""
        yy, xx = np.mgrid[:51, :51]
        img = sersic_2d((yy, xx), I_e=1.0, r_e=10.0, n=1.0,
                        x0=25.0, y0=25.0, ellip=0.0, theta=0.0)
        # Check pixels at equal radius
        assert np.isclose(img[25, 35], img[35, 25], rtol=1e-10)
        assert np.isclose(img[25, 15], img[15, 25], rtol=1e-10)

    def test_n4_more_concentrated(self):
        """n=4 (de Vaucouleurs) should be more concentrated than n=1."""
        yy, xx = np.mgrid[:51, :51]
        img_n1 = sersic_2d((yy, xx), I_e=1.0, r_e=10.0, n=1.0,
                           x0=25.0, y0=25.0, ellip=0.0, theta=0.0)
        img_n4 = sersic_2d((yy, xx), I_e=1.0, r_e=10.0, n=4.0,
                           x0=25.0, y0=25.0, ellip=0.0, theta=0.0)
        # n=4 should have higher central peak relative to outskirts
        ratio_n1 = img_n1[25, 25] / img_n1[25, 45]
        ratio_n4 = img_n4[25, 25] / img_n4[25, 45]
        assert ratio_n4 > ratio_n1

    def test_positive_everywhere(self):
        """Sersic profile should be positive everywhere."""
        yy, xx = np.mgrid[:51, :51]
        img = sersic_2d((yy, xx), I_e=1.0, r_e=10.0, n=2.0,
                        x0=25.0, y0=25.0, ellip=0.3, theta=0.5)
        assert np.all(img > 0)


class TestFitSersic2D:
    """Tests for the 2D Sersic fitting routine."""

    def test_recover_known_profile(self):
        """Fit should recover parameters of a noise-free Sersic."""
        yy, xx = np.mgrid[:101, :101]
        true = dict(I_e=10.0, r_e=15.0, n=2.0,
                    x0=50.0, y0=50.0, ellip=0.3, theta=0.5)
        image = sersic_2d((yy, xx), **true)

        best, model = fit_sersic_2d(image)

        assert np.isclose(best['r_e'], true['r_e'], rtol=0.1)
        assert np.isclose(best['n'], true['n'], rtol=0.2)
        assert np.isclose(best['x0'], true['x0'], atol=2.0)
        assert np.isclose(best['y0'], true['y0'], atol=2.0)

    def test_with_noise(self):
        """Fit should be reasonable even with moderate noise."""
        np.random.seed(42)
        yy, xx = np.mgrid[:101, :101]
        true_img = sersic_2d((yy, xx), I_e=10.0, r_e=15.0, n=1.5,
                             x0=50.0, y0=50.0, ellip=0.1, theta=0.0)
        noisy = true_img + np.random.normal(0, 0.5, true_img.shape)

        best, model = fit_sersic_2d(noisy)

        # With noise, relax tolerances
        assert np.isclose(best['r_e'], 15.0, rtol=0.3)
        assert np.isclose(best['n'], 1.5, rtol=0.5)

    def test_with_mask(self):
        """Fit should ignore masked pixels."""
        yy, xx = np.mgrid[:101, :101]
        image = sersic_2d((yy, xx), I_e=10.0, r_e=15.0, n=1.0,
                          x0=50.0, y0=50.0, ellip=0.0, theta=0.0)
        # Mask a quadrant
        mask = np.ones_like(image, dtype=bool)
        mask[:50, :50] = False

        best, model = fit_sersic_2d(image, mask=mask)
        # Should still find roughly the right center
        assert np.isclose(best['x0'], 50.0, atol=5.0)
        assert np.isclose(best['y0'], 50.0, atol=5.0)


class TestInitializeLogmass:
    """Tests for the full logmass initialization pipeline."""

    def _make_mock_observation(self, image, pixel_scale=0.1,
                               model_pixel_scale=0.05):
        """Create a minimal mock ImageObservation-like object."""

        class MockObs:
            pass

        obs = MockObs()
        obs.flux = image
        obs.uncertainty = np.ones_like(image) * 0.01
        obs.mask = np.ones_like(image, dtype=bool)  # all good (internal convention)
        obs.pixel_scale = pixel_scale
        return obs

    def test_total_mass_conserved(self):
        """Total mass should match the requested total_logmass."""
        yy, xx = np.mgrid[:54, :54]
        image = sersic_2d((yy, xx), I_e=10.0, r_e=10.0, n=1.0,
                          x0=27.0, y0=27.0, ellip=0.0, theta=0.0)

        obs = self._make_mock_observation(image, pixel_scale=0.1)
        grid = PixelGrid(n_x=100, n_y=100, pixel_scale=0.05)

        total_logmass = 10.5
        logmass_map, logmass_flat, sparams = initialize_logmass_from_image(
            obs, grid, total_logmass, logmass_floor=3.0)

        # Total mass in the map should be close to requested
        # (slightly higher due to floor)
        total_recovered = np.log10(np.sum(10.0**logmass_map))
        assert total_recovered >= total_logmass
        # But not wildly more (floor shouldn't dominate)
        assert total_recovered < total_logmass + 0.5

    def test_output_shapes(self):
        """Output should have correct shapes."""
        yy, xx = np.mgrid[:54, :54]
        image = sersic_2d((yy, xx), I_e=10.0, r_e=10.0, n=1.0,
                          x0=27.0, y0=27.0, ellip=0.0, theta=0.0)

        obs = self._make_mock_observation(image, pixel_scale=0.1)
        grid = PixelGrid(n_x=100, n_y=100, pixel_scale=0.05)

        logmass_map, logmass_flat, _ = initialize_logmass_from_image(
            obs, grid, 10.0)

        assert logmass_map.shape == (100, 100)
        assert logmass_flat.shape == (10000,)

    def test_center_has_more_mass(self):
        """Central pixels should have more mass than edges."""
        yy, xx = np.mgrid[:54, :54]
        image = sersic_2d((yy, xx), I_e=10.0, r_e=10.0, n=2.0,
                          x0=27.0, y0=27.0, ellip=0.0, theta=0.0)

        obs = self._make_mock_observation(image, pixel_scale=0.1)
        grid = PixelGrid(n_x=100, n_y=100, pixel_scale=0.05)

        logmass_map, _, _ = initialize_logmass_from_image(
            obs, grid, 10.0, logmass_floor=3.0)

        assert logmass_map[50, 50] > logmass_map[0, 0]

    def test_floor_applied(self):
        """No pixel should be below the logmass floor."""
        yy, xx = np.mgrid[:54, :54]
        image = sersic_2d((yy, xx), I_e=10.0, r_e=5.0, n=4.0,
                          x0=27.0, y0=27.0, ellip=0.0, theta=0.0)

        obs = self._make_mock_observation(image, pixel_scale=0.1)
        grid = PixelGrid(n_x=100, n_y=100, pixel_scale=0.05)

        floor = 6.0
        logmass_map, _, _ = initialize_logmass_from_image(
            obs, grid, 10.0, logmass_floor=floor)

        assert np.all(logmass_map >= floor)
