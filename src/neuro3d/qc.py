"""Image quality control and preprocessing for light-sheet volumes.

- intensity summaries / histograms
- background (flat-field) correction: divide by a heavily smoothed copy
- destriping: remove stripe artefacts that are constant along ``stripe_axis``
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def intensity_summary(img: np.ndarray) -> dict[str, float]:
    """Robust intensity statistics used in the QC report."""
    p = np.percentile(img, [1, 50, 99, 99.9])
    bg = p[1]
    mad = np.median(np.abs(img - bg)) * 1.4826
    return {
        "p1": float(p[0]),
        "median": float(p[1]),
        "p99": float(p[2]),
        "p99_9": float(p[3]),
        "robust_sd": float(mad),
        "snr_p99": float((p[2] - bg) / mad) if mad > 0 else float("nan"),
        "saturated_fraction": float((img >= np.iinfo(np.uint16).max).mean())
        if img.dtype == np.uint16
        else 0.0,
    }


def flat_field(img: np.ndarray, sigma_vox: tuple[float, float, float]) -> np.ndarray:
    """Divide by a smoothed background estimate; output is ~1 in background.

    The background is estimated from a grey-opened image so bright cells do not
    inflate it.
    """
    x = img.astype(np.float32)
    size = tuple(max(3, int(2 * s) | 1) for s in np.asarray(sigma_vox) / 4)
    opened = ndi.grey_opening(x, size=size)
    bg = ndi.gaussian_filter(opened, sigma_vox)
    return x / np.maximum(bg, 1e-3)


def destripe(img: np.ndarray, stripe_axis: int = 0, sigma_px: float = 15.0) -> np.ndarray:
    """Remove stripes that run along ``stripe_axis``.

    The high-pass residual is median-projected along the stripe axis (robust to
    cells, which occupy a small fraction of that axis) and subtracted.
    """
    x = img.astype(np.float32)
    low = ndi.gaussian_filter(x, sigma_px)
    resid = x - low
    stripes = np.median(resid, axis=stripe_axis, keepdims=True)
    return x - stripes


def preprocess(img: np.ndarray, cfg: dict) -> np.ndarray:
    """Config-driven preprocessing: flat-field, optional destripe, then z-score."""
    vs = np.asarray(cfg["zenodo"]["voxel_size_um"], dtype=float)
    sigma = tuple(cfg["qc"]["background_sigma_um"] / vs)
    x = flat_field(np.asarray(img), sigma)
    if cfg["qc"]["destripe"]:
        x = destripe(x, stripe_axis=0, sigma_px=cfg["qc"]["destripe_sigma_px"])
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-6
    return ((x - med) / mad).astype(np.float32)
