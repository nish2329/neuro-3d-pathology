"""Part 1 figures from saved results. brainrender needs a display: run via
``xvfb-run -a python scripts/make_figures_part1.py`` on headless machines."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import pandas as pd

from neuro3d import figures as F
from neuro3d import viz_brain as vb
from neuro3d.utils import load_config, repo_path, setup_logging


def main() -> None:
    setup_logging()
    cfg = load_config()
    res = repo_path(cfg["paths"]["results"], "part1")
    figdir = repo_path(cfg["paths"]["figures"])
    figdir.mkdir(parents=True, exist_ok=True)
    tidy = pd.read_csv(res / "regional_plaque_by_brain.csv")
    ranked = pd.read_csv(res / "ranked_regions_by_line.csv")

    # 1) brainrender: top-25 consistent regions per line on a shared scale
    tmp = repo_path(cfg["paths"]["data"], "derived", "brainrender")
    tmp.mkdir(parents=True, exist_ok=True)
    pngs = {}
    for line in F.LINE_ORDER:
        pngs[line] = vb.render_line(ranked, line, tmp / f"{line.replace('/', '_')}.png")
    ns = tidy.groupby("line").image_series_id.nunique().to_dict()
    F.compose_brainrender(pngs, ns, figdir / "part1_brainrender_plaque_density.png",
                          vb.CMAP, vb.NORM)

    # 2) major-division dot plot
    F.style()
    fig, ax = plt.subplots(figsize=(6.6, 4.8))
    F.major_division_dotplot(tidy, ax)
    fig.savefig(figdir / "part1_major_divisions.png")
    plt.close(fig)

    # 3) own detection vs Allen detections on raw sections
    ag = json.loads((res / "plaque_agreement" / "agreement_with_allen.json").read_text())
    z = cfg["plaque2d"]["z_thresh"]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.4))
    for ax, (isid, s) in zip(axs, cfg["plaque2d"]["sections"].items(), strict=True):
        rec = ag[str(isid)][f"z{z:g}"]
        f1 = next(r["f1"] for r in rec["per_threshold"] if r["threshold"] == 0.1)
        F.agreement_panel(repo_path(cfg["paths"]["data"], "derived", "plaque2d", f"{isid}.npz"),
                          ax, f"{s['line']} section {s['section'][-4:]}\n"
                              f"F1 vs Allen (IoU>=0.1, whole section) = {f1:.2f}")
    fig.suptitle("Methoxy-X04 (STP, blue channel, 2.8 um/px crop): orange = Allen detections "
                 "(reference), blue = this pipeline", x=0.01, ha="left", fontsize=10)
    fig.savefig(figdir / "part1_detection_agreement.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
