"""Instance-segmentation metrics against ground truth.

Matching protocol: a predicted object and a ground-truth object are paired by a
one-to-one optimal assignment (Hungarian) that maximises IoU; a pair counts as a
true positive only if its IoU >= threshold. Unpaired predictions are false
positives, unpaired ground-truth objects are false negatives.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class MatchResult:
    """Detection metrics at one IoU threshold."""

    threshold: float
    n_true: int
    n_pred: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_matched_iou: float

    def to_dict(self) -> dict:
        return asdict(self)


def _relabel(x: np.ndarray) -> tuple[np.ndarray, int]:
    """Map arbitrary label ids to 1..N (0 stays background)."""
    ids, inv = np.unique(x, return_inverse=True)
    inv = inv.reshape(x.shape)
    if ids[0] != 0:  # no background present
        return inv + 1, len(ids)
    return inv, len(ids) - 1


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU between every ground-truth object (rows) and predicted object (cols)."""
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch {gt.shape} vs {pred.shape}")
    g, ng = _relabel(gt)
    p, npred = _relabel(pred)
    # contingency table via a single bincount over joint ids
    joint = np.bincount(
        g.ravel().astype(np.int64) * (npred + 1) + p.ravel(),
        minlength=(ng + 1) * (npred + 1),
    ).reshape(ng + 1, npred + 1)
    inter = joint[1:, 1:].astype(np.float64)
    area_g = joint[1:, :].sum(1, keepdims=True)
    area_p = joint[:, 1:].sum(0, keepdims=True)
    union = area_g + area_p - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match(gt: np.ndarray, pred: np.ndarray, thresholds: list[float]) -> list[MatchResult]:
    """Precision/recall/F1 at each IoU threshold (one assignment per threshold)."""
    iou = iou_matrix(gt, pred)
    ng, npred = iou.shape
    out = []
    for t in thresholds:
        if ng and npred:
            # Only pairs above threshold are eligible; maximise the number of them,
            # breaking ties by IoU (same convention as StarDist's matching).
            eligible = iou >= t
            cost = -(eligible.astype(float) + iou * eligible / (2 * max(ng, npred)))
            r, c = linear_sum_assignment(cost)
            keep = eligible[r, c]
            tp = int(keep.sum())
            miou = float(iou[r[keep], c[keep]].mean()) if tp else 0.0
        else:
            tp, miou = 0, 0.0
        fp, fn = npred - tp, ng - tp
        prec = tp / npred if npred else 0.0
        rec = tp / ng if ng else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
        out.append(MatchResult(t, ng, npred, tp, fp, fn, prec, rec, f1, miou))
    return out


def semantic_scores(gt: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Foreground Dice and IoU (ignores instance identity)."""
    a, b = gt > 0, pred > 0
    inter = np.logical_and(a, b).sum()
    s = a.sum() + b.sum()
    union = np.logical_or(a, b).sum()
    return {
        "dice": float(2 * inter / s) if s else 1.0,
        "iou": float(inter / union) if union else 1.0,
    }
