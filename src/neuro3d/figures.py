"""Static figures (matplotlib). Every value plotted is read from results/ files.

Palette (validated reference instance): categorical slots in fixed order, one per
entity, never re-assigned by rank. Lines: APP/PS1, hAPP-J20, Tg2576,
APP/PS1/rTg4510 -> slots 1-4. Methods: baseline -> slot 2 (orange),
StarDist -> slot 1 (blue).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
LINE_ORDER = ["APP/PS1", "hAPP-J20", "Tg2576", "APP/PS1/rTg4510"]
LINE_COLOR = dict(zip(LINE_ORDER, SLOTS, strict=True))
METHOD_COLOR = {"stardist": SLOTS[0], "baseline": SLOTS[1]}
METHOD_LABEL = {"stardist": "StarDist-3D (learned)", "baseline": "LoG + watershed (classical)"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style() -> None:
    mpl.rcParams.update({
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT, "axes.titleweight": "normal",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# Part 1
# ---------------------------------------------------------------------------
def major_division_dotplot(tidy: pd.DataFrame, ax=None):
    """Interior plaque volume fraction per major division: per-brain dots + line means."""
    style()
    d = tidy[tidy.level == "major"]
    divs = (d[d.line == "APP/PS1"].groupby("acronym")["interior_plaque_volume_fraction_pct"]
            .mean().sort_values().index.tolist())
    ax = ax or plt.subplots(figsize=(6.4, 4.6))[1]
    offs = np.linspace(-0.27, 0.27, len(LINE_ORDER))
    floor = 1e-4
    for k, line in enumerate(LINE_ORDER):
        g = d[d.line == line]
        n = g.image_series_id.nunique()
        for i, div in enumerate(divs):
            v = np.maximum(g[g.acronym == div]["interior_plaque_volume_fraction_pct"].to_numpy(),
                           floor)
            y = i + offs[k]
            ax.scatter(v, np.full_like(v, y), s=12, color=LINE_COLOR[line], alpha=0.55,
                       linewidths=0, zorder=2)
            ax.plot([v.mean()] * 2, [y - 0.11, y + 0.11], color=LINE_COLOR[line], lw=2,
                    solid_capstyle="round", zorder=3)
        ax.scatter([], [], color=LINE_COLOR[line], s=20, label=f"{line} (n={n})")
    ax.set_xscale("log")
    ax.set_yticks(range(len(divs)), divs)
    ax.set_xlabel("Interior plaque volume fraction (%), Allen detections, log scale")
    ax.set_xlim(floor * 0.8, 3)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8, handletextpad=0.2)
    ax.set_title("Plaque burden by major brain division (dots = brains, bar = mean)",
                 loc="left")
    ax.annotate(f"Values < {floor}% drawn at {floor}%. Interior = >50 um from brain surface "
                "and ventricles.", xy=(0, -0.16), xycoords="axes fraction", fontsize=7,
                color=TEXT2)
    return ax


def compose_brainrender(pngs: dict[str, Path], ns: dict[str, int], out: Path,
                        cmap, norm) -> Path:
    """Tile per-line brainrender PNGs with titles and one shared colour bar."""
    style()
    fig = plt.figure(figsize=(12, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.05], wspace=0.02, hspace=0.08)
    for i, line in enumerate(LINE_ORDER):
        ax = fig.add_subplot(gs[i // 2, i % 2])
        img = plt.imread(pngs[line])
        nz = np.where((img[..., :3] < 0.98).any(2))
        if len(nz[0]):  # crop white margins
            pad = 10
            img = img[max(nz[0].min() - pad, 0):nz[0].max() + pad,
                      max(nz[1].min() - pad, 0):nz[1].max() + pad]
        ax.imshow(img)
        ax.set_axis_off()
        ax.set_title(f"{line}  (n={ns[line]} brains, ~12 mo, female)", loc="left", fontsize=11)
    cax = fig.add_subplot(gs[:, 2])
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("Mean interior plaque volume fraction (%)")
    fig.suptitle("Top-25 regions per line by amyloid plaque burden (Allen STP data, CCFv3)",
                 x=0.06, ha="left", fontsize=13)
    fig.text(0.06, 0.03, "Right hemisphere. Only regions consistent across brains are shown "
             "(max/min <= 5). Allen automated detections, not ground truth.",
             fontsize=8, color=TEXT2)
    fig.savefig(out)
    plt.close(fig)
    return out


def agreement_panel(npz: Path, ax, title: str, crop: tuple[int, int, int] | None = None):
    """Raw methoxy-X04 crop with Allen (reference) vs own detection outlines."""
    d = np.load(npz)
    b, mine, allen = d["blue"], d["mine"], d["allen"]
    if crop is None:  # densest 400 px window of Allen detections
        from scipy import ndimage as ndi
        dens = ndi.uniform_filter(allen.astype(np.float32), 400)
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        crop = (max(cy - 200, 0), max(cx - 200, 0), 400)
    y, x, s = crop
    sl = (slice(y, y + s), slice(x, x + s))
    v = b[sl].astype(float)
    ax.imshow(np.clip(v / np.percentile(v, 99.7), 0, 1), cmap="gray")
    ax.contour(allen[sl], [0.5], colors=[SLOTS[1]], linewidths=0.8)
    ax.contour(mine[sl], [0.5], colors=[SLOTS[0]], linewidths=0.8)
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_axis_off()
    return crop


# ---------------------------------------------------------------------------
# Part 2
# ---------------------------------------------------------------------------
def f1_vs_iou(summary: pd.DataFrame, split: str, ax, title: str):
    """Mean F1 across folds vs IoU threshold with min-max band, per method."""
    style()
    for m in ("baseline", "stardist"):
        g = summary[(summary.split == split) & (summary.method == m)].sort_values("threshold")
        if g.empty:
            continue
        ax.fill_between(g.threshold, g.f1_min, g.f1_max, color=METHOD_COLOR[m], alpha=0.15,
                        linewidth=0)
        ax.plot(g.threshold, g.f1, color=METHOD_COLOR[m], lw=2, marker="o", ms=4,
                label=f"{METHOD_LABEL[m]}")
    ax.set_xlabel("IoU matching threshold")
    ax.set_ylabel("F1 (mean over folds; band = min-max)")
    ax.set_ylim(0, 1)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8, loc="lower left")


def overlay(ax, img2d: np.ndarray, labels: list[tuple[np.ndarray, str]], title: str,
            aspect: float = 1.0):
    """Grey image with instance-boundary outlines in the given colours."""
    from skimage.segmentation import find_boundaries
    lo, hi = np.percentile(img2d, [1, 99.8])
    rgb = np.dstack([np.clip((img2d - lo) / (hi - lo + 1e-9), 0, 1)] * 3)
    for lab, col in labels:
        rgb[find_boundaries(lab, mode="inner")] = mpl.colors.to_rgb(col)
    ax.imshow(rgb, aspect=aspect, interpolation="nearest")
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_axis_off()


def load_fold_jsons(d: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(d.glob("fold_*.json"))]
