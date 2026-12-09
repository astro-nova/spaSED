"""native_cutouts' source maps (spased.dev.utils.native_resampling, user 2026-11-24): ``segmask`` (other sources,
the target not in it) is masked in the cutout; ``segmap`` (all detected sources, e.g. a photutils
SegmentationImage) only leaves the noise estimate's sky."""
import numpy as np
import pytest

from spased.dev.utils.native_resampling import native_cutouts, _seg_array


def _band(n=11):
    return {"sci": np.ones((n, n)), "unc": np.ones((n, n)), "mask": np.zeros((n, n), bool),
            "pxscale": 0.1, "psf": np.ones((3, 3)) / 9, "psf_pxscale": 0.1, "zp": 23.9}


def test_segmask_is_masked_in_the_cutout_and_segmap_is_not():
    segmask = np.zeros((11, 11), bool)
    segmask[1:3, 2:4] = True                  # a neighbour
    segmap = np.zeros((11, 11), int)
    segmap[4:7, 4:7] = 1                      # the target
    segmap[1:3, 2:4] = 3                      # the neighbour
    cut = (slice(1, 10), slice(1, 10))
    out = native_cutouts({"VIS": _band()}, cut, native_scale={}, segmask=segmask, segmap=segmap,
                         verbose=False)
    np.testing.assert_array_equal(out["VIS"]["mask"], segmask[cut])
    only_map = native_cutouts({"VIS": _band()}, cut, native_scale={}, segmap=segmap, verbose=False)
    assert not only_map["VIS"]["mask"].any()
    # per-band dicts; a wrong shape is refused
    per = native_cutouts({"VIS": _band()}, cut, native_scale={}, segmask={"VIS": segmask}, verbose=False)
    np.testing.assert_array_equal(per["VIS"]["mask"], segmask[cut])
    with pytest.raises(ValueError, match="segmask shape"):
        native_cutouts({"VIS": _band()}, cut, native_scale={}, segmask=segmask[:5], verbose=False)


def test_a_segmentation_image_object_is_read_as_its_labels():
    """A photutils SegmentationImage (duck-typed: a .data label array); an ndarray's own .data buffer is not
    mistaken for it."""
    class Seg:
        def __init__(self, data):
            self.data = data
    lab = np.arange(9).reshape(3, 3)
    np.testing.assert_array_equal(_seg_array(Seg(lab)), lab)
    assert _seg_array(lab) is lab and _seg_array(None) is None


def _on_native_grid(rng, n_fine, ratio, phase):
    """A fine-grid image whose pixels are copies (flux / ratio^2) of independent native pixels with edges at
    (phase + k) * ratio fine pixels: a known native grid."""
    iy = np.floor(np.arange(n_fine) / ratio - phase[0]).astype(int)
    ix = np.floor(np.arange(n_fine) / ratio - phase[1]).astype(int)
    nat = rng.normal(size=(iy.max() - iy.min() + 1, ix.max() - ix.min() + 1))
    sci = nat[iy - iy.min()][:, ix - ix.min()] / ratio ** 2
    return {"sci": sci, "unc": np.full(sci.shape, 1.0 / ratio), "mask": np.zeros(sci.shape, bool),
            "pxscale": 0.1, "psf": np.ones((3, 3)) / 9, "psf_pxscale": 0.1, "zp": 23.9}


def test_a_phase_group_shares_the_known_native_phase():
    """Two bands drawn on one native grid (phase 1/3, 2/3 native px): the group gets one phase, equal to the
    truth; the cutouts of both bands get the same spatial_offset; a group member without a native scale or a band
    in two groups is refused."""
    rng = np.random.default_rng(1)
    truth = (1.0 / 3.0, 2.0 / 3.0)
    obsdict = {"NIR_Y": _on_native_grid(rng, 90, 3.0, truth), "NIR_J": _on_native_grid(rng, 90, 3.0, truth)}
    cut = (slice(0, 90), slice(0, 90))
    out, diag = native_cutouts(obsdict, cut, native_scale={"NIR": 0.3}, verbose=False, return_diagnostics=True,
                               phase_groups={"NIR": ["NIR_Y", "NIR_J"]})
    assert diag["NIR_Y"]["phase"] == diag["NIR_J"]["phase"]
    np.testing.assert_allclose(diag["NIR_Y"]["phase"], truth, atol=0.05)
    assert out["NIR_Y"]["spatial_offset"] == out["NIR_J"]["spatial_offset"]
    for f in obsdict:                                     # each band's own estimate is reported
        np.testing.assert_allclose(diag[f]["phase_own"], truth, atol=0.05)
    with pytest.raises(ValueError, match="no native scale"):
        native_cutouts(obsdict, cut, native_scale={}, verbose=False, phase_groups={"NIR": ["NIR_Y"]})
    with pytest.raises(ValueError, match="two phase groups"):
        native_cutouts(obsdict, cut, native_scale={"NIR": 0.3}, verbose=False,
                       phase_groups={"a": ["NIR_Y"], "b": ["NIR_Y", "NIR_J"]})
