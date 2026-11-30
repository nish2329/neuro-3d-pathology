"""Loading the CellSeg3D mesoSPIM ground-truth dataset (Zenodo 11095111).

Modality: CLARITY-cleared whole mouse brain, TPH2-tdTomato, mesoSPIM light-sheet.
Axis order is (Z, Y, X). The TIFFs carry no physical scale; the voxel size
(5.0, 10.52, 10.52) um is inferred from the upstream IDR record (idr0066).
"""

from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

import dask.array as da
import numpy as np
import tifffile
import zarr

from .utils import download, log, repo_path

ZIP_NAME = "DATASET_WITH_GT.zip"
ROOT_IN_ZIP = "DATASET_WITH_GT"


@dataclass(frozen=True)
class Volume:
    """One annotated crop: image (lazy dask array) + instance labels."""

    name: str
    image: da.Array
    labels: np.ndarray
    voxel_size_um: tuple[float, float, float]

    @property
    def n_objects(self) -> int:
        ids = np.unique(self.labels)
        return int((ids > 0).sum())


def fetch(cfg: dict, data_dir: Path | None = None) -> Path:
    """Download (if needed, MD5-verified) and extract the Zenodo zip. Returns the dataset dir."""
    data_dir = Path(data_dir or repo_path(cfg["paths"]["data"], "raw", "zenodo"))
    zpath = download(cfg["zenodo"]["url"], data_dir / ZIP_NAME, md5=cfg["zenodo"]["md5"])
    out = data_dir / "extracted"
    if not (out / ROOT_IN_ZIP / "visual.tif").exists():
        log.info("extracting %s", zpath)
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():  # guard against path traversal
                if Path(member).is_absolute() or ".." in Path(member).parts:
                    raise ValueError(f"unsafe path in zip: {member}")
            z.extractall(out)
    return out / ROOT_IN_ZIP


def _paths(root: Path, name: str) -> tuple[Path, Path]:
    if name == "visual":
        return root / "visual.tif", root / "labels" / "visual_gt_new_label.tif"
    return root / f"{name}image.tif", root / "labels" / f"{name}labels_new_label.tif"


def load_volume(root: Path, name: str, voxel_size_um: tuple[float, float, float]) -> Volume:
    """Load one crop. The image is opened lazily (tifffile -> zarr store -> dask)."""
    ip, lp = _paths(root, name)
    store = tifffile.imread(ip, aszarr=True)
    image = da.from_zarr(zarr.open(store, mode="r"))
    labels = tifffile.imread(lp).astype(np.int32)
    if image.shape != labels.shape:
        raise ValueError(f"{name}: image {image.shape} != labels {labels.shape}")
    return Volume(name, image, labels, tuple(voxel_size_um))


def load_all(cfg: dict, root: Path | None = None) -> dict[str, Volume]:
    """Load every crop listed in the config (training volumes + stress-test volume)."""
    root = root or fetch(cfg)
    vs = tuple(cfg["zenodo"]["voxel_size_um"])
    names = list(cfg["zenodo"]["volumes"]) + [cfg["zenodo"]["stress_test_volume"]]
    return {n: load_volume(root, n, vs) for n in names}
