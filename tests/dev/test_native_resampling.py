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
