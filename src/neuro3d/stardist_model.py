"""StarDist-3D training and inference for the mesoSPIM crops (CPU-friendly).

Design choices (all fixed before looking at held-out volumes):
- inputs use the same preprocessing as the baseline (``qc.preprocess``), then
  percentile normalisation;
- XY is upsampled by ``upsample_xy`` so cells (~3-4 px wide natively) span ~7 px;
- ray anisotropy is estimated from training labels (``calculate_extents``);
- each training volume contributes a held-out Z-slab as validation data, used for
  early model selection and for StarDist's probability/NMS threshold optimisation;
- predictions are resampled back to the native grid (nearest neighbour) so that
  baseline and StarDist are scored on identical voxels.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from skimage.transform import resize

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def upsample(x: np.ndarray, f: int, order: int) -> np.ndarray:
    """Upsample axes 1 and 2 (Y, X) by integer factor ``f``."""
    if f == 1:
        return x
    shape = (x.shape[0], x.shape[1] * f, x.shape[2] * f)
    out = resize(x, shape, order=order, preserve_range=True, anti_aliasing=False)
    return out.astype(x.dtype)


def downsample_labels(lab: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Nearest-neighbour resample of a label volume back to ``shape``."""
    return resize(lab, shape, order=0, preserve_range=True, anti_aliasing=False).astype(np.int32)


def normalize(x: np.ndarray) -> np.ndarray:
    from csbdeep.utils import normalize as _n

    return _n(x, 1, 99.8, axis=(0, 1, 2)).astype(np.float32)


def split_val(
    x: np.ndarray, y: np.ndarray, frac: float, min_z: int
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Hold out the last ``frac`` of Z (at least ``min_z`` slices) as validation."""
    nz = max(min_z, int(round(x.shape[0] * frac)))
    return (x[:-nz], y[:-nz]), (x[-nz:], y[-nz:])


def train(
    train_pairs: list[tuple[np.ndarray, np.ndarray]],
    cfg: dict,
    name: str,
    basedir: Path,
    seed: int,
):
    """Train a StarDist3D model on (preprocessed image, labels) pairs at native resolution."""
    import tensorflow as tf
    from csbdeep.utils import Path as _P  # noqa: F401  (ensures csbdeep is importable)
    from stardist import Rays_GoldenSpiral, calculate_extents, fill_label_holes
    from stardist.models import Config3D, StarDist3D

    sc = cfg["stardist"]
    f = sc["upsample_xy"]
    tf.random.set_seed(seed)
    np.random.seed(seed)

    X, Y, Xv, Yv = [], [], [], []
    pz = sc["patch_size"][0]
    for img, lab in train_pairs:
        xi = normalize(upsample(img, f, order=1))
        yi = fill_label_holes(upsample(lab, f, order=0))
        (xt, yt), (xv, yv) = split_val(xi, yi, sc["val_fraction"], min_z=pz)
        X.append(xt)
        Y.append(yt)
        Xv.append(xv)
        Yv.append(yv)

    extents = calculate_extents(Y)
    anisotropy = tuple(np.max(extents) / extents)
    rays = Rays_GoldenSpiral(sc["n_rays"], anisotropy=anisotropy)
    conf = Config3D(
        rays=rays,
        grid=tuple(sc["grid"]),
        anisotropy=anisotropy,
        use_gpu=False,
        n_channel_in=1,
        train_patch_size=tuple(sc["patch_size"]),
        train_batch_size=sc["train_batch_size"],
        train_epochs=sc["epochs"],
        train_steps_per_epoch=sc["steps_per_epoch"],
        unet_n_depth=sc["unet_n_depth"],
        unet_n_filter_base=sc["unet_n_filter_base"],
    )
    model = StarDist3D(conf, name=name, basedir=str(basedir))
    model.train(X, Y, validation_data=(Xv, Yv), augmenter=_augment, seed=seed)
    model.optimize_thresholds(Xv, Yv)
    return model, {"anisotropy": [float(a) for a in anisotropy], "extents": extents.tolist()}


def _augment(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flips in Y/X, 90-degree rotation in the YX plane, and intensity jitter."""
    if np.random.rand() < 0.5:
        x, y = x[:, ::-1], y[:, ::-1]
    if np.random.rand() < 0.5:
        x, y = x[:, :, ::-1], y[:, :, ::-1]
    if x.shape[1] == x.shape[2] and np.random.rand() < 0.5:
        x, y = np.swapaxes(x, 1, 2), np.swapaxes(y, 1, 2)
    x = x * np.random.uniform(0.8, 1.2) + np.random.uniform(-0.1, 0.1)
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def predict(model, img: np.ndarray, cfg: dict) -> np.ndarray:
    """Instance labels at native resolution for one preprocessed volume."""
    f = cfg["stardist"]["upsample_xy"]
    x = normalize(upsample(img, f, order=1))
    lab, _ = model.predict_instances(x, n_tiles=model._guess_n_tiles(x), show_tile_progress=False)
    return downsample_labels(lab, img.shape)
