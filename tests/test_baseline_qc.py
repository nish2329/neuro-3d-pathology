"""Tests for QC preprocessing and the classical baseline on SYNTHETIC volumes."""

import numpy as np

from neuro3d import baseline, qc
from neuro3d.metrics import match


def test_baseline_recovers_synthetic_blobs(blobs):
    img, lab = blobs
    z = (img - np.median(img)) / (np.median(np.abs(img - np.median(img))) * 1.4826)
    p = baseline.BaselineParams(log_sigma_vox=(2.0, 1.0, 1.0), min_distance_vox=(3, 2, 2),
                                seed_threshold=1.0, fg_threshold=3.0, min_size_vox=5)
    pred = baseline.segment(z, p)
    r = match(lab, pred, [0.3])[0]
    assert r.f1 > 0.8, r


def test_remove_small():
    lab = np.zeros((10, 10), np.int32)
    lab[0, 0] = 1
    lab[2:6, 2:6] = 2
    out = baseline.remove_small(lab, 3)
    assert set(np.unique(out)) == {0, 2}


def test_select_uses_only_training_volumes():
    grid = baseline.param_grid()[:3]
    scores = {"a": np.array([0.9, 0.1, 0.1]), "b": np.array([0.8, 0.2, 0.1]),
              "test": np.array([0.0, 0.0, 1.0])}
    p, s = baseline.select(grid, scores, ["a", "b"])
    assert p == grid[0] and abs(s - 0.85) < 1e-9


def test_destripe_removes_stripes():
    """SYNTHETIC: constant-along-axis-0 stripes on a flat background."""
    rng = np.random.default_rng(0)
    stripes = np.sin(np.arange(64) / 2.0)[None, None, :] * 5
    img = 100 + np.broadcast_to(stripes, (32, 16, 64)) + rng.normal(0, 0.1, (32, 16, 64))
    out = qc.destripe(img, stripe_axis=0, sigma_px=8)
    assert out.std(axis=2).mean() < 0.3 * img.std(axis=2).mean()


def test_flat_field_normalises_gradient():
    """SYNTHETIC: linear illumination gradient is divided out."""
    grad = np.linspace(1, 3, 64)[None, None, :] * np.ones((16, 32, 64))
    out = qc.flat_field(100 * grad, sigma_vox=(4, 8, 8))
    inner = out[4:-4, 8:-8, 16:-16]
    assert inner.std() / inner.mean() < 0.05


def test_intensity_summary_keys():
    s = qc.intensity_summary(np.arange(1000, dtype=np.uint16))
    assert {"median", "p99", "robust_sd", "snr_p99"} <= set(s)
