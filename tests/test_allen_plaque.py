"""Tests for Allen grid helpers and 2D plaque detection on SYNTHETIC data."""

import nrrd
import numpy as np
import pytest
from scipy import ndimage as ndi

from neuro3d import allen, part2, plaque2d


def test_sparse_components_match_dense_labeling():
    """SYNTHETIC sparse volume: sparse 26-connected components == scipy.ndimage.label."""
    rng = np.random.default_rng(0)
    vol = rng.random((20, 22, 24)) > 0.93
    dense, n = ndi.label(vol, structure=np.ones((3, 3, 3)))
    coords = np.argwhere(vol).astype(np.int32)
    lab = allen.sparse_components(coords, vol.shape)
    assert lab.max() + 1 == n
    # same partition: each dense component maps to exactly one sparse label
    pairs = {(int(d), int(s)) for d, s in zip(dense[vol], lab, strict=True)}
    assert len(pairs) == n


def test_streaming_reader_matches_pynrrd(tmp_path):
    """SYNTHETIC gzip NRRD read slab-by-slab gives the same supra-threshold voxels."""
    rng = np.random.default_rng(1)
    data = (rng.random((30, 20, 25)) * (rng.random((30, 20, 25)) > 0.9)).astype(np.float64)
    p = tmp_path / "synthetic.nrrd"
    nrrd.write(str(p), data, {"encoding": "gzip"})
    coords, vals, shape = allen.nonzero_coords_streaming(p, threshold=0.2, slab=7)
    assert shape == data.shape
    expected = np.argwhere(data > 0.2)
    got = coords[np.lexsort(coords.T[::-1])]
    np.testing.assert_array_equal(got, expected)
    assert vals.min() > 0.2


def test_drop_masked_objects():
    lab = np.zeros((10, 10), np.int32)
    lab[0:2, 0:2] = 1
    lab[5:9, 5:9] = 2
    mask = np.zeros_like(lab, bool)
    mask[5:9, 5:8] = True  # 75% of object 2
    out = part2.drop_masked_objects(lab, mask)
    assert set(np.unique(out)) == {0, 1}


def test_artifact_mask_flags_haze_only():
    """SYNTHETIC: flat volume with a large bright corner haze (larger than the filter)."""
    img = np.full((48, 48, 48), 100.0)
    img[:24, :24, :24] = 250.0
    m = part2.artifact_mask(img, ratio=1.5, dilate_vox=1)
    assert m[:10, :10, :10].all() and not m[34:, 34:, 34:].any()


def test_plaque2d_detects_synthetic_disks():
    """SYNTHETIC section: bright disks on a noisy background inside 'tissue'."""
    rng = np.random.default_rng(2)
    blue = rng.normal(100, 5, (300, 300)).astype(np.float32)
    yy, xx = np.indices(blue.shape)
    truth = np.zeros(blue.shape, bool)
    for cy, cx in [(50, 50), (150, 200), (220, 80), (100, 250)]:
        d = (yy - cy) ** 2 + (xx - cx) ** 2 <= 36
        blue[d] += 200
        truth |= d
    tissue = np.ones_like(truth)
    lab = plaque2d.detect(blue, tissue, bg_sigma_px=20, z_thresh=6, min_area_px=10)
    assert lab.max() == 4
    ag = plaque2d.agreement(lab, truth.astype(np.uint8), tissue, [0.5], 10)
    assert ag["per_threshold"][0]["f1"] == pytest.approx(1.0)
