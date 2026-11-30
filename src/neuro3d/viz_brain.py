"""3D brain figures with brainrender (run under Xvfb on headless machines).

Each line's top-25 consistently ranked regions (Allen summary structures, right
hemisphere) are coloured by mean INTERIOR plaque volume fraction on a shared log
scale (single-hue blue ramp). Values come from
``results/part1/ranked_regions_by_line.csv`` — nothing is computed here.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd

# single-hue sequential ramp (light -> dark blue), reference palette steps 100..700
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
CMAP = mpl.colors.LinearSegmentedColormap.from_list("plaque_blue", BLUE_RAMP)
VMIN, VMAX = 0.01, 2.0  # % plaque volume fraction (log scale)
NORM = mpl.colors.LogNorm(vmin=VMIN, vmax=VMAX)


def region_colors(ranked: pd.DataFrame, line: str, top_n: int = 25) -> dict[str, str]:
    """acronym -> hex colour for the ``top_n`` consistently ranked regions of ``line``.

    ``ranked`` is ``results/part1/ranked_regions_by_line.csv``; only regions that pass
    the cross-brain consistency rule carry a rank.
    """
    d = ranked[(ranked.line == line) & ranked["rank"].notna() & (ranked["rank"] <= top_n)]
    out = {}
    for _, r in d.iterrows():
        v = r["interior_plaque_volume_fraction_pct_mean"]
        if np.isfinite(v) and v >= VMIN:
            out[r["acronym"]] = mpl.colors.to_hex(CMAP(NORM(min(v, VMAX))))
    return out


def _scene(colors: dict[str, str], alpha: float = 0.95, hemisphere: str = "right"):
    import vedo
    from brainrender import Scene, settings

    settings.OFFSCREEN = True
    settings.SHOW_AXES = False
    settings.SHADER_STYLE = "plastic"
    settings.ROOT_ALPHA = 0.12
    vedo.settings.use_depth_peeling = False  # depth peeling renders blank under Mesa/Xvfb
    scene = Scene(atlas_name="allen_mouse_25um", title=None)
    for acr, col in colors.items():
        try:
            scene.add_brain_region(acr, color=col, alpha=alpha, silhouette=False,
                                   hemisphere=hemisphere)
        except Exception:  # noqa: BLE001  (mesh missing for a structure)
            continue
    return scene


def render_line(ranked: pd.DataFrame, line: str, path: Path, camera: str = "three_quarters",
                zoom: float = 1.6) -> Path:
    """Render one line's coloured atlas to ``path`` (PNG)."""
    scene = _scene(region_colors(ranked, line))
    scene.render(interactive=False, camera=camera, zoom=zoom)
    scene.screenshot(name=str(path), scale=1)
    scene.close()
    return path


def rotation_frames(ranked: pd.DataFrame, line: str, n_frames: int, size: int,
                    zoom: float = 1.5):
    """Yield RGB frames (size x size) of a full 360-degree azimuth rotation."""
    scene = _scene(region_colors(ranked, line))
    scene.render(interactive=False, camera="three_quarters", zoom=zoom)
    plotter = scene.plotter
    plotter.window.SetSize(size, size)
    step = 360.0 / n_frames
    for _ in range(n_frames):
        plotter.render()
        yield np.asarray(plotter.screenshot(asarray=True))[..., :3]
        plotter.camera.Azimuth(step)
    scene.close()
