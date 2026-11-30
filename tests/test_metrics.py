"""Tests for IoU matching metrics on SYNTHETIC label volumes."""

import numpy as np
import pytest

from neuro3d.metrics import iou_matrix, match, semantic_scores


def test_identical_labels_perfect(blobs):
    _, lab = blobs
    for r in match(lab, lab, [0.1, 0.5, 0.9]):
        assert r.f1 == pytest.approx(1.0)
        assert r.tp == lab.max()


def test_permuted_ids_still_perfect(blobs):
    _, lab = blobs
    perm = np.random.default_rng(1).permutation(lab.max()) + 1
    relabeled = np.where(lab > 0, perm[np.maximum(lab - 1, 0)], 0)
    assert match(lab, relabeled, [0.5])[0].f1 == pytest.approx(1.0)


def test_empty_prediction():
    gt = np.zeros((5, 5, 5), np.int32)
    gt[1:3, 1:3, 1:3] = 1
    r = match(gt, np.zeros_like(gt), [0.5])[0]
    assert (r.tp, r.fn, r.fp, r.f1) == (0, 1, 0, 0.0)


def test_known_iou():
    gt = np.zeros((1, 1, 10), np.int32)
    pr = np.zeros_like(gt)
    gt[..., 0:4] = 1
    pr[..., 2:6] = 1  # intersection 2, union 6
    assert iou_matrix(gt, pr)[0, 0] == pytest.approx(2 / 6)
    assert match(gt, pr, [0.3])[0].tp == 1
    assert match(gt, pr, [0.4])[0].tp == 0


def test_one_to_one_assignment():
    """Two predictions overlapping one GT object: only one can be a TP."""
    gt = np.zeros((1, 1, 10), np.int32)
    gt[..., 0:4] = 1
    pr = np.zeros_like(gt)
    pr[..., 0:2] = 1
    pr[..., 2:4] = 2
    r = match(gt, pr, [0.1])[0]
    assert (r.tp, r.fp, r.fn) == (1, 1, 0)


def test_agrees_with_stardist_reference(blobs):
    """Cross-check against StarDist's matching on a SYNTHETIC shifted prediction."""
    stardist_matching = pytest.importorskip("stardist.matching")
    _, lab = blobs
    pred = np.roll(lab, 1, axis=0)
    for t in (0.1, 0.3, 0.5, 0.7):
        mine = match(lab, pred, [t])[0]
        ref = stardist_matching.matching(lab, pred, thresh=t)
        assert mine.tp == ref.tp and mine.f1 == pytest.approx(ref.f1)


def test_semantic_scores():
    a = np.zeros((4, 4), np.int32)
    b = np.zeros_like(a)
    a[:2] = 1
    b[1:3] = 1
    s = semantic_scores(a, b)
    assert s["dice"] == pytest.approx(0.5)
    assert s["iou"] == pytest.approx(1 / 3)
