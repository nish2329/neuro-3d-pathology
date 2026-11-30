"""README multi-panel figure: raw crop, segmentation overlay, regional density chart.

All inputs are saved data/results (Zenodo crop + fold predictions; Part 1 tables).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile

from neuro3d import figures as F
from neuro3d import zenodo
from neuro3d.utils import load_config, repo_path


def main() -> None:
    cfg = load_config()
    F.style()
    test = cfg["zenodo"]["volumes"][-1]
    v = zenodo.load_all(cfg)[test]
    img = np.asarray(v.image.compute()).astype(np.float32)
    pred = tifffile.imread(repo_path(cfg["paths"]["data"], "derived", "part2", "predictions",
                                     f"fold_{test}", f"stardist_{test}.tif"))
    z = img.shape[0] // 2
    ranked = pd.read_csv(repo_path(cfg["paths"]["results"], "part1",
                                   "ranked_regions_by_line.csv"))

    fig = plt.figure(figsize=(15, 4.6))
    gs_img = fig.add_gridspec(1, 2, left=0.0, right=0.47, wspace=0.08)
    gs_bar = fig.add_gridspec(1, 1, left=0.68, right=1.0)
    ax = fig.add_subplot(gs_img[0])
    lo, hi = np.percentile(img[z], [1, 99.8])
    ax.imshow(img[z], cmap="gray", vmin=lo, vmax=hi)
    ax.set_title(f"a  Raw light-sheet crop ({test}, z={z})\nCLARITY-cleared, mesoSPIM",
                 loc="left", fontsize=9)
    ax.set_axis_off()
    ax = fig.add_subplot(gs_img[1])
    F.overlay(ax, img[z], [(v.labels[z], "#00b894"), (pred[z], F.METHOD_COLOR["stardist"])],
              "b  Held-out segmentation: aqua = ground truth,\nblue = StarDist-3D")

    ax = fig.add_subplot(gs_bar[0])
    g = ranked[(ranked.line == "APP/PS1") & (ranked["rank"] <= 10)].sort_values("rank",
                                                                               ascending=False)
    y = np.arange(len(g))
    ax.barh(y, g.interior_plaque_volume_fraction_pct_mean, height=0.6,
            color=F.LINE_COLOR["APP/PS1"])
    ax.errorbar(g.interior_plaque_volume_fraction_pct_mean, y,
                xerr=[g.interior_plaque_volume_fraction_pct_mean
                      - g.interior_plaque_volume_fraction_pct_min,
                      g.interior_plaque_volume_fraction_pct_max
                      - g.interior_plaque_volume_fraction_pct_mean],
                fmt="none", ecolor=F.TEXT2, elinewidth=1, capsize=2)
    ax.set_yticks(y, g.region_name.str.slice(0, 34))
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Interior plaque volume fraction (%)\nbar = mean, whisker = min–max")
    n = int(g.n_brains.max())
    ax.set_title(f"c  Highest-burden regions, APP/PS1\n(n={n} brains, Allen STP detections)",
                 loc="left", fontsize=9)
    out = repo_path(cfg["paths"]["figures"], "readme_panel.png")
    fig.savefig(out)
    plt.close(fig)


if __name__ == "__main__":
    main()
