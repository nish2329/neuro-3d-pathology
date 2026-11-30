"""Own 2D plaque detection on 3 raw Allen STP sections; agreement with Allen's detections.

Downloads ~1.4 GB (three ~465 MB raw JPEG2000 sections + their plaque masks).
Allen's detections are a reference output, not ground truth.
"""

from __future__ import annotations

import argparse
import gc

import numpy as np
import pandas as pd

from neuro3d import plaque2d
from neuro3d.utils import download, load_config, log, repo_path, save_json, setup_logging

URL = "https://api.brain-map.org/api/v2/well_known_file_download/{}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    pc = cfg["plaque2d"]
    px = pc["pixel_um"]
    edge_px = int(round(pc["edge_um"] / px))
    min_area = int(round(pc["min_area_um2"] / px**2))
    out = repo_path(cfg["paths"]["results"], "part1", "plaque_agreement")
    crops = repo_path(cfg["paths"]["data"], "derived", "plaque2d")
    rows, records = [], {}
    for isid, s in pc["sections"].items():
        d = repo_path(cfg["paths"]["data"], "raw", "allen_sections", str(isid))
        raw_p = download(URL.format(s["raw"]), d / f"{s['section']}.jp2",
                         expected_size=pc["raw_sizes_bytes"][isid])
        mask_p = download(URL.format(s["mask"]), d / f"{s['section']}_plaque.jp2")
        log.info("decoding %s", raw_p.name)
        raw = plaque2d.read_section(raw_p, pc["step"])
        allen = plaque2d.read_section(mask_p, pc["step"])
        tissue, interior = plaque2d.tissue_mask(raw, edge_px)
        blue = raw[..., 2].copy()
        del raw
        gc.collect()
        rec = {"line": s["line"], "section": s["section"],
               "interior_area_mm2": float(interior.sum() * (px / 1000) ** 2)}
        for z in sorted({pc["z_thresh"], *pc["z_sensitivity"]}):
            mine = plaque2d.detect(blue, tissue, pc["bg_sigma_um"] / px, z, min_area)
            ag = plaque2d.agreement(mine, allen, interior, pc["iou_thresholds"], min_area)
            a, b = ag.pop("_labels")
            rec[f"z{z:g}"] = ag
            for r in ag["per_threshold"]:
                rows.append({"image_series_id": isid, "line": s["line"], "z_thresh": z,
                             "primary": z == pc["z_thresh"], **r,
                             "pixel_dice": ag["pixel"]["dice"]})
            if z == pc["z_thresh"]:  # keep small crops for figures
                crops.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(crops / f"{isid}.npz", blue=blue[::2, ::2],
                                    mine=b[::2, ::2] > 0, allen=a[::2, ::2] > 0,
                                    interior=interior[::2, ::2])
        records[str(isid)] = rec
        del blue, allen, tissue, interior
        gc.collect()
    df = pd.DataFrame(rows)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "agreement_with_allen.csv", index=False)
    save_json(records, out / "agreement_with_allen.json")
    print(df[df.primary].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
