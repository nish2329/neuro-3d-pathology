"""Shared fixtures. ALL data in tests/ is SYNTHETIC (generated here), never real data."""

from __future__ import annotations

import numpy as np
import pytest


def synthetic_blobs(shape=(40, 48, 48), radii=(4, 2, 2), n=12, seed=0, noise=0.05):
    """SYNTHETIC volume of anisotropic ellipsoids + Gaussian noise, with instance labels."""
    rng = np.random.default_rng(seed)
    zz, yy, xx = np.indices(shape)
    img = np.zeros(shape, np.float32)
    lab = np.zeros(shape, np.int32)
    placed = 0
    for _ in range(n * 20):
        c = [rng.integers(r + 1, s - r - 1) for s, r in zip(shape, radii, strict=True)]
        d = (((zz - c[0]) / radii[0]) ** 2 + ((yy - c[1]) / radii[1]) ** 2
             + ((xx - c[2]) / radii[2]) ** 2)
        m = d <= 1
        if (lab[d <= 2.5] > 0).any():
            continue
        placed += 1
        lab[m] = placed
        img += np.exp(-d).astype(np.float32)
        if placed == n:
            break
    img += rng.normal(0, noise, shape).astype(np.float32)
    return img, lab


@pytest.fixture
def blobs():
    return synthetic_blobs()
