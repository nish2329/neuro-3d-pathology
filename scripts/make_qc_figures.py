"""Part 1 QC figure: per-brain plaque-density projections and the periventricular band.

Reads only downloaded grids + the atlas; documents why edge exclusion and the
cross-brain consistency rule exist (see docs/qc_findings.md).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from neuro3d import allen
from neuro3d import figures as F
from neuro3d.utils import load_config, repo_path


def main() -> None:
    cfg = load_config()
    F.style()
    s = allen.subset(cfg)
    atlas = allen.load_atlas(cfg)
    ann, ids = allen.compact_annotation(atlas)
    st = atlas.structures
    dtn = st["DTN"]["id"]
    dtn_idx = [k for k, i in enumerate(ids) if i and int(i) in st
               and dtn in st[int(i)]["structure_id_path"]]
    ap = int(np.median(np.argwhere(np.isin(ann, dtn_idx))[:, 0]))

    fig = plt.figure(figsize=(14, 8.5))
    gs = fig.add_gridspec(3, 6, height_ratios=[1, 1, 1.25], hspace=0.35, wspace=0.05)
    for i, (isid, line) in enumerate(zip(s.image_series_id, s.line, strict=True)):
        ax = fig.add_subplot(gs[i // 6 if i < 6 else 1, i % 6])
        p = allen.read_grid(allen.local_grid(cfg, isid, "plaque/projection_density_25.nrrd"))
        ax.imshow(p.max(2).T, vmax=0.3, cmap="magma")
        ax.set_title(f"{line}\n{isid}", fontsize=7, loc="left")
        ax.set_axis_off()
    for j, isid in enumerate([864038682, 701806685]):
        ax = fig.add_subplot(gs[2, 3 * j:3 * j + 3])
        p = allen.read_grid(allen.local_grid(cfg, isid, "plaque/projection_density_25.nrrd"))
        ax.imshow(p[ap], vmax=0.2, cmap="magma")
        ax.contour(np.isin(ann[ap], dtn_idx), [0.5], colors=["#00b894"], linewidths=1)
        ax.contour(ann[ap] == 0, [0.5], colors="white", linewidths=0.4)
        ax.set_title(f"APP/PS1/rTg4510 {isid}, coronal 25 um slice {ap}: "
                     "aqua = dorsal tegmental nucleus (DTN)", fontsize=8, loc="left")
        ax.set_axis_off()
    fig.suptitle("Part 1 QC: sagittal max projections of Allen plaque density (top two rows) "
                 "and a periventricular band in one brain (bottom)", x=0.01, ha="left",
                 fontsize=11)
    fig.savefig(repo_path(cfg["paths"]["figures"], "part1_qc_artifacts.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
