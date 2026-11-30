"""Shared utilities: config loading, logging, seeding, checksummed downloads."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

log = logging.getLogger("neuro3d")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure a single, consistent log format for scripts and notebooks."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,  # TensorFlow may install a root handler first
    )
    return log


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the YAML config (defaults to ``config/default.yaml``)."""
    path = Path(path) if path else REPO_ROOT / "config" / "default.yaml"
    with open(path) as fh:
        return yaml.safe_load(fh)


def repo_path(*parts: str) -> Path:
    """Absolute path inside the repository."""
    return REPO_ROOT.joinpath(*parts)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if imported) TensorFlow for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf  # noqa: PLC0415

        tf.random.set_seed(seed)
    except ImportError:  # pragma: no cover
        pass


def file_hash(path: str | Path, algo: str = "sha256", chunk: int = 1 << 20) -> str:
    """Hex digest of a file."""
    h = hashlib.new(algo)
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(
    url: str,
    dest: str | Path,
    md5: str | None = None,
    sha256: str | None = None,
    expected_size: int | None = None,
    timeout: int = 120,
) -> Path:
    """Download ``url`` to ``dest`` unless an identical file already exists.

    The file is verified against whichever of ``md5`` / ``sha256`` / ``expected_size``
    is given; a mismatch raises ``ValueError`` and removes the partial file.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    def _ok(p: Path) -> bool:
        if expected_size is not None and p.stat().st_size != expected_size:
            return False
        if md5 and file_hash(p, "md5") != md5:
            return False
        if sha256 and file_hash(p, "sha256") != sha256:
            return False
        return True

    if dest.exists() and _ok(dest):
        log.debug("cached: %s", dest)
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    log.info("downloading %s", url)
    with requests.get(url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for block in r.iter_content(1 << 20):
                fh.write(block)
    if not _ok(tmp):
        tmp.unlink(missing_ok=True)
        raise ValueError(f"checksum/size mismatch for {url}")
    tmp.replace(dest)
    return dest


def save_json(obj: Any, path: str | Path) -> None:
    """Write JSON with stable formatting (used for every saved metric)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, sort_keys=True, default=float)
