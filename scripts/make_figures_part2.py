"""Part 2 figures from saved fold results and predictions (no training here).

Failure cases are chosen by a fixed rule (largest unmatched objects at IoU 0.5),
not hand-picked.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

from neuro3d import figures as F
from neuro3d import metrics, zenodo
from neuro3d.utils import load_config, repo_path, save_json, setup_logging

GT_COLOR = F.SLOTS[2]  # aqua


def unmatched(gt: np.ndarray, pred: np.ndarray, t: float = 0.5):
    """Ids of GT objects with no prediction at IoU>=t (FN) and predictions with no GT (FP)."""
    from scipy.optimize import linear_sum_assignment

    g_ids = np.unique(gt)[1:]
    p_ids = np.unique(pred)[1:]
    iou = metrics.iou_matrix(gt, pred)
    el = iou >= t
    r, c = linear_sum_assignment(-(el + iou * el / (2 * max(iou.shape))))
    ok = el[r, c]
    fn = np.setdiff1d(np.arange(len(g_ids)), r[ok])
    fp = np.setdiff1d(np.arange(len(p_ids)), c[ok])
    return g_ids[fn], p_ids[fp]


def main() -> None:
    setup_logging()
    cfg = load_config()
    res = repo_path(cfg["paths"]["results"], "part2")
    pred_dir = repo_path(cfg["paths"]["data"], "derived", "part2", "predictions")
    figdir = repo_path(cfg["paths"]["figures"])
    figdir.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(res / "metrics_summary.csv")
    vols = zenodo.load_all(cfg)
    an = cfg["zenodo"]["voxel_size_um"][0] / cfg["zenodo"]["voxel_size_um"][2]

    # 1) F1 vs IoU
    F.style()
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=True)
    nf = int(summary[summary.split == "held_out"].n_folds.max())
    F.f1_vs_iou(summary, "held_out", axs[0], f"Held-out somatosensory volumes ({nf} folds)")
    F.f1_vs_iou(summary, "stress_cropped", axs[1],
                "Visual-cortex stress test (artifact haze excluded)")
    fig.savefig(figdir / "part2_f1_vs_iou.png")
    plt.close(fig)

    # 2) example overlays (fold c5 held-out volume, mid slices)
    test = cfg["zenodo"]["volumes"][-1]
    v = vols[test]
    img = np.asarray(v.image.compute()).astype(np.float32)
    base = tifffile.imread(pred_dir / f"fold_{test}" / f"baseline_{test}.tif")
    sd = tifffile.imread(pred_dir / f"fold_{test}" / f"stardist_{test}.tif")
    z = img.shape[0] // 2
    y = img.shape[1] // 2
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6),
                            gridspec_kw={"height_ratios": [1, 1.2]})
    for j, (lab, col, name) in enumerate([(v.labels, GT_COLOR, "Ground truth"),
                                          (base, F.METHOD_COLOR["baseline"], "Baseline"),
                                          (sd, F.METHOD_COLOR["stardist"], "StarDist-3D")]):
        F.overlay(axs[0, j], img[z], [(lab[z], col)], f"{name}: XY slice z={z}")
        F.overlay(axs[1, j], img[:, y, :], [(lab[:, y, :], col)],
                  f"{name}: ZX slice y={y} (physical aspect)", aspect=an)
    fig.suptitle(f"Held-out volume {test} (never seen in training/tuning). Voxel "
                 f"(Z,Y,X) = {tuple(cfg['zenodo']['voxel_size_um'])} um, inferred from IDR",
                 x=0.01, ha="left", fontsize=10)
    fig.savefig(figdir / "part2_example_overlays.png")
    plt.close(fig)

    # 3) failure cases: largest missed GT cells (FN) and largest spurious detections (FP)
    rows, cases = [], []
    for fold in cfg["zenodo"]["volumes"]:
        p = pred_dir / f"fold_{fold}" / f"stardist_{fold}.tif"
        if not p.exists():
            continue
        pr = tifffile.imread(p)
        gt = vols[fold].labels
        fn, fp = unmatched(gt, pr)
        rows.append({"fold": fold, "n_fn": len(fn), "n_fp": len(fp)})
        for kind, ids, lab in (("missed GT (FN)", fn, gt), ("spurious (FP)", fp, pr)):
            if len(ids) == 0:
                continue
            sizes = ndi.sum(np.ones_like(lab), lab, ids)
            for i in ids[np.argsort(sizes)[::-1][:2]]:
                cases.append((fold, kind, int(i), lab))
    save_json(rows, res / "failure_case_counts.json")
    cases = cases[:8]
    if cases:
        fig, axs = plt.subplots(2, 4, figsize=(11, 5.6))
        for ax, (fold, kind, i, lab) in zip(axs.ravel(), cases, strict=False):
            im = np.asarray(vols[fold].image.compute()).astype(np.float32)
            gt = vols[fold].labels
            pr = tifffile.imread(pred_dir / f"fold_{fold}" / f"stardist_{fold}.tif")
            cz, cy, cx = (int(round(c)) for c in ndi.center_of_mass(lab == i))
            sl = (cz, slice(max(cy - 15, 0), cy + 15), slice(max(cx - 15, 0), cx + 15))
            F.overlay(ax, im[sl], [(gt[sl], GT_COLOR), (pr[sl], F.METHOD_COLOR["stardist"])],
                      f"{fold}: {kind}, z={cz}")
        for ax in axs.ravel()[len(cases):]:
            ax.set_axis_off()
        fig.suptitle("StarDist failure cases at IoU 0.5 (largest unmatched objects; "
                     "aqua = ground truth, blue = StarDist)", x=0.01, ha="left", fontsize=10)
        fig.savefig(figdir / "part2_failure_cases.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
