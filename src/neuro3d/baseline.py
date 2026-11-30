"""Classical 3D detection baseline: LoG seeds + marker-controlled watershed.

1. anisotropic Laplacian-of-Gaussian (negated, scale-normalised) enhances blobs
2. local maxima of the LoG response above ``seed_threshold`` become seeds
3. foreground = lightly smoothed (z-scored) intensity above ``fg_threshold``
4. watershed on the inverted smoothed image from the seeds, inside foreground
5. objects smaller than ``min_size_vox`` are removed

Parameters are tuned by grid search on training volumes only (see ``tune``).
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from .metrics import match


@dataclass(frozen=True)
class BaselineParams:
    """Tunable parameters of the classical baseline (voxel units, axis order Z,Y,X)."""

    log_sigma_vox: tuple[float, float, float] = (3.0, 1.0, 1.0)
    min_distance_vox: tuple[int, int, int] = (4, 2, 2)
    seed_threshold: float = 1.0
    fg_threshold: float = 2.0
    smooth_sigma_vox: tuple[float, float, float] = (1.0, 0.5, 0.5)
    min_size_vox: int = 20

    def to_dict(self) -> dict:
        return asdict(self)


def log_response(img: np.ndarray, sigma_vox: tuple[float, float, float]) -> np.ndarray:
    """Scale-normalised, negated LoG: bright blobs give positive peaks."""
    s = np.asarray(sigma_vox, dtype=float)
    resp = -ndi.gaussian_laplace(img.astype(np.float32), s) * float(np.mean(s) ** 2)
    return resp.astype(np.float32)


def remove_small(lab: np.ndarray, min_size: int) -> np.ndarray:
    """Zero out labels with fewer than ``min_size`` voxels."""
    if min_size <= 1 or lab.max() == 0:
        return lab
    sizes = np.bincount(lab.ravel())
    small = sizes < min_size
    small[0] = False
    out = lab.copy()
    out[small[lab]] = 0
    return out


def segment(
    img: np.ndarray,
    p: BaselineParams = BaselineParams(),
    resp: np.ndarray | None = None,
    smooth: np.ndarray | None = None,
) -> np.ndarray:
    """Return an int32 instance-label volume for a preprocessed (z-scored) image.

    ``resp`` / ``smooth`` may be passed in precomputed (used by the grid search).
    """
    if resp is None:
        resp = log_response(img, p.log_sigma_vox)
    if smooth is None:
        smooth = ndi.gaussian_filter(img.astype(np.float32), p.smooth_sigma_vox)
    fg = smooth > p.fg_threshold

    fp = np.ones(tuple(2 * int(d) + 1 for d in p.min_distance_vox), bool)
    peaks = peak_local_max(
        resp,
        footprint=fp,
        threshold_abs=p.seed_threshold,
        labels=fg.astype(np.int32),
        exclude_border=False,
    )
    markers = np.zeros(img.shape, np.int32)
    if len(peaks):
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1, dtype=np.int32)
    lab = watershed(-smooth, markers, mask=fg)
    return remove_small(lab.astype(np.int32), p.min_size_vox)


def param_grid() -> list[BaselineParams]:
    """Small, fixed grid searched on training volumes."""
    grid = []
    for sz, sxy, seed, fg in itertools.product(
        (2.0, 3.0, 4.0), (0.75, 1.0, 1.5), (0.5, 1.0, 2.0), (1.0, 1.5, 2.0, 3.0)
    ):
        grid.append(
            BaselineParams(
                log_sigma_vox=(sz, sxy, sxy),
                min_distance_vox=(int(round(sz + 1)), 2, 2),
                seed_threshold=seed,
                fg_threshold=fg,
            )
        )
    return grid


def score_grid(
    images: dict[str, np.ndarray], labels: dict[str, np.ndarray], thresholds: list[float]
) -> tuple[list[BaselineParams], dict[str, np.ndarray]]:
    """Mean-over-IoU-thresholds F1 for every grid point on every volume.

    Returns the grid and ``{volume: scores[len(grid)]}``. Selection for a fold
    must only look at that fold's *training* volumes (see ``select``).
    """
    grid = param_grid()
    scores: dict[str, np.ndarray] = {}
    for name, x in images.items():
        smooth = ndi.gaussian_filter(x.astype(np.float32), BaselineParams().smooth_sigma_vox)
        cache: dict[tuple, np.ndarray] = {}
        s = np.zeros(len(grid))
        for i, p in enumerate(grid):
            if p.log_sigma_vox not in cache:
                cache[p.log_sigma_vox] = log_response(x, p.log_sigma_vox)
            lab = segment(x, p, resp=cache[p.log_sigma_vox], smooth=smooth)
            s[i] = np.mean([r.f1 for r in match(labels[name], lab, thresholds)])
        scores[name] = s
    return grid, scores


def select(
    grid: list[BaselineParams], scores: dict[str, np.ndarray], train_volumes: list[str]
) -> tuple[BaselineParams, float]:
    """Best grid point by mean score over the given training volumes only."""
    m = np.mean([scores[v] for v in train_volumes], axis=0)
    i = int(np.argmax(m))
    return grid[i], float(m[i])
