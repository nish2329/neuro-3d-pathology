"""~10 s silent rotating-brain animation (1080x1080 MP4 + GIF) with text labels only.

Run headless via ``xvfb-run -a python scripts/make_animation.py [--line APP/PS1]``.
Colours come from results/part1/ranked_regions_by_line.csv (same scale as the figure).
"""

from __future__ import annotations

import argparse

import imageio.v2 as imageio
import matplotlib as mpl
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from neuro3d import viz_brain as vb
from neuro3d.utils import load_config, repo_path, setup_logging

SIZE, FPS, SECONDS = 1080, 30, 10
TEXT, TEXT2 = (25, 25, 25), (102, 102, 102)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = ["DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            continue
    return ImageFont.load_default()


def overlay(frame: np.ndarray, line: str, n: int) -> np.ndarray:
    im = Image.fromarray(frame).convert("RGB")
    d = ImageDraw.Draw(im)
    d.text((48, 40), "Amyloid plaque burden in the mouse brain", font=_font(40, True), fill=TEXT)
    d.text((48, 96), f"{line} model  ·  ~12 months  ·  n = {n} brains  ·  top 25 regions",
           font=_font(26), fill=TEXT2)
    # colour bar (log scale, same as the static figure)
    x0, y0, w, h = 48, SIZE - 150, 420, 18
    for i in range(w):
        v = 10 ** (np.log10(vb.VMIN) + i / (w - 1) * (np.log10(vb.VMAX) - np.log10(vb.VMIN)))
        c = tuple(int(255 * t) for t in mpl.colors.to_rgb(vb.CMAP(vb.NORM(v))))
        d.line([(x0 + i, y0), (x0 + i, y0 + h)], fill=c)
    f = _font(20)
    d.text((x0, y0 + h + 6), f"{vb.VMIN:g}%", font=f, fill=TEXT2)
    d.text((x0 + w - 40, y0 + h + 6), f"{vb.VMAX:g}%", font=f, fill=TEXT2)
    d.text((x0, y0 - 30), "plaque volume fraction (log scale)", font=f, fill=TEXT2)
    d.text((48, SIZE - 64), "Data: Allen Institute, Mouse Connectivity in Aging & AD "
           "(serial two-photon, methoxy-X04; automated detections)", font=_font(18), fill=TEXT2)
    d.text((48, SIZE - 38), "Atlas: Allen CCFv3 via BrainGlobe · rendered with brainrender",
           font=_font(18), fill=TEXT2)
    return np.asarray(im)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--line", default="APP/PS1")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config()
    res = repo_path(cfg["paths"]["results"], "part1")
    ranked = pd.read_csv(res / "ranked_regions_by_line.csv")
    n = pd.read_csv(res / "brain_totals.csv").query("line == @args.line").shape[0]
    out = repo_path(cfg["paths"]["figures"])
    out.mkdir(parents=True, exist_ok=True)
    stem = f"rotating_brain_{args.line.replace('/', '_')}"
    n_frames = FPS * SECONDS
    mp4 = imageio.get_writer(out / f"{stem}.mp4", fps=FPS, codec="libx264", quality=8,
                             macro_block_size=8, pixelformat="yuv420p",
                             ffmpeg_params=["-an"])  # -an: no audio track (silent)
    gif_frames = []
    for i, fr in enumerate(vb.rotation_frames(ranked, args.line, n_frames, SIZE)):
        if fr.shape[:2] != (SIZE, SIZE):
            fr = np.asarray(Image.fromarray(fr).resize((SIZE, SIZE)))
        fr = overlay(fr, args.line, n)
        mp4.append_data(fr)
        if i % 2 == 0:
            gif_frames.append(Image.fromarray(fr).quantize(colors=128, method=2))
    mp4.close()
    gif_frames[0].save(out / f"{stem}.gif", save_all=True, append_images=gif_frames[1:],
                       duration=int(1000 * 2 / FPS), loop=0, optimize=True)


if __name__ == "__main__":
    main()
