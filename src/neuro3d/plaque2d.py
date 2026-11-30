"""Own plaque detection on raw Allen STP sections, compared with Allen's detections.

Modality: serial two-photon tomography of non-cleared tissue; methoxy-X04 signal
is in the blue channel (index 2) — verified by its ~20x contrast inside vs.
outside Allen's plaque mask on a test section, vs ~4x for red/green.

Allen's per-section ``*_plaque.jp2`` mask is an automated REFERENCE output, not
ground truth: all comparisons are "agreement with Allen's detections".

Parameters are fixed in config before any comparison is run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import label

from . import metrics


def read_section(path: Path, step: int) -> np.ndarray:
    """Decode a JPEG2000 section at reduced resolution (``step`` = power of 2)."""
    import glymur

    return glymur.Jp2k(str(path))[::step, ::step]


def tissue_mask(raw: np.ndarray, edge_px: int) -> tuple[np.ndarray, np.ndarray]:
    """Tissue (from red+green autofluorescence) and its interior (edge band removed)."""
    af = ndi.gaussian_filter(raw[..., 0].astype(np.float32) + raw[..., 1], 8)
    t = threshold_otsu(af[::4, ::4])
    tissue = ndi.binary_fill_holes(ndi.binary_opening(af > t, iterations=3))
    interior = ndi.binary_erosion(tissue, iterations=edge_px)
    return tissue, interior


def detect(blue: np.ndarray, tissue: np.ndarray, bg_sigma_px: float, z_thresh: float,
           min_area_px: int) -> np.ndarray:
    """Label image of detected plaques.

    background = Gaussian-smoothed blue channel; robust z = (x - bg) / (1.4826 MAD)
    computed over tissue; plaques = connected regions with z > ``z_thresh``.
    """
    x = blue.astype(np.float32)
    bg = ndi.gaussian_filter(x, bg_sigma_px)
    r = x - bg
    vals = r[tissue][:: 50]
    mad = 1.4826 * np.median(np.abs(vals - np.median(vals))) + 1e-6
    z = (r - np.median(vals)) / mad
    fg = (z > z_thresh) & tissue
    fg = ndi.binary_fill_holes(ndi.binary_opening(fg))
    lab = label(fg, connectivity=2)
    sizes = np.bincount(lab.ravel())
    small = sizes < min_area_px
    small[0] = False
    lab[small[lab]] = 0
    return label(lab > 0, connectivity=2)


def agreement(mine: np.ndarray, allen_mask: np.ndarray, interior: np.ndarray,
              thresholds: list[float], min_area_px: int) -> dict:
    """Object- and pixel-level agreement with Allen's detections inside ``interior``.

    Objects are kept only if at least half of their pixels lie in ``interior``
    (a centroid rule would keep Allen's ring-shaped tissue-outline detection,
    whose centroid is mid-brain). Allen's mask gets the same minimum-area filter
    so both sides are treated alike.
    """
    ref = label(allen_mask > 0, connectivity=2)
    sizes = np.bincount(ref.ravel())
    small = sizes < min_area_px
    small[0] = False
    ref[small[ref]] = 0
    ref = label(ref > 0, connectivity=2)  # consecutive ids after filtering

    def keep_interior(lab: np.ndarray) -> np.ndarray:
        n = int(lab.max())
        if n == 0:
            return lab
        tot = np.bincount(lab.ravel(), minlength=n + 1)
        inside = np.bincount(lab[interior], minlength=n + 1)
        ok = inside >= 0.5 * tot
        ok[0] = False
        out = lab.copy()
        out[~ok[lab]] = 0
        return label(out > 0, connectivity=2)

    a, b = keep_interior(ref), keep_interior(mine)
    res = metrics.match(a, b, thresholds)
    return {
        "n_allen_objects": int(a.max()),
        "n_my_objects": int(b.max()),
        "per_threshold": [r.to_dict() for r in res],
        "pixel": metrics.semantic_scores(a, b),
        "_labels": (a, b),
    }
