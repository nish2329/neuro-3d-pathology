"""Build the README results block from saved results files (single source of truth).

Writes results/summary.json and results/summary.md and, with --write-readme,
replaces the text between the RESULTS markers in README.md. tests/test_readme.py
fails if README's block differs from what this script generates.
"""

from __future__ import annotations

import argparse
import json

import pandas as pd

from neuro3d.utils import load_config, repo_path, save_json

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
LINES = ["APP/PS1", "hAPP-J20", "Tg2576", "APP/PS1/rTg4510"]


def part1(res) -> tuple[dict, list[str]]:
    tot = pd.read_csv(res / "brain_totals.csv")
    ranked = pd.read_csv(res / "ranked_regions_by_line.csv")
    s: dict = {"brain_wide": {}, "top_regions": {}}
    md = ["### Part 1 — plaque burden by region (Allen STP data, 11 brains)", "",
          "Brain-wide interior plaque volume fraction (Allen detections, edge-excluded):", "",
          "| Line | n | Mean % | Range % | Approx. objects (t=0.5) | Range at t=0.25 / 0.75 |",
          "|---|---|---|---|---|---|"]
    for line in LINES:
        g = tot[tot.line == line]
        v = g.interior_plaque_volume_fraction_pct_brain
        c = g.n_objects_total
        s["brain_wide"][line] = {
            "n": int(len(g)), "mean_pct": round(float(v.mean()), 3),
            "min_pct": round(float(v.min()), 3), "max_pct": round(float(v.max()), 3),
            "approx_objects_mean": int(round(c.mean())),
            "approx_objects_t0.25_mean": int(round(g["n_objects_total_t0.25"].mean())),
            "approx_objects_t0.75_mean": int(round(g["n_objects_total_t0.75"].mean())),
        }
        b = s["brain_wide"][line]
        md.append(f"| {line} | {b['n']} | {b['mean_pct']:.3f} | {b['min_pct']:.3f}–"
                  f"{b['max_pct']:.3f} | {b['approx_objects_mean']:,} | "
                  f"{b['approx_objects_t0.25_mean']:,} / {b['approx_objects_t0.75_mean']:,} |")
    ref = s["brain_wide"]["APP/PS1"]["mean_pct"]
    s["ratio_vs_app_ps1"] = {ln: round(ref / s["brain_wide"][ln]["mean_pct"], 1) for ln in LINES}
    md += ["", "Top 5 regions per line (consistent across brains, interior plaque volume "
           "fraction, mean [min–max] %):", ""]
    for line in LINES:
        g = ranked[(ranked.line == line) & (ranked["rank"] <= 5)].sort_values("rank")
        items = [f"{r.acronym} {r.interior_plaque_volume_fraction_pct_mean:.2f} "
                 f"[{r.interior_plaque_volume_fraction_pct_min:.2f}–"
                 f"{r.interior_plaque_volume_fraction_pct_max:.2f}]" for r in g.itertuples()]
        s["top_regions"][line] = [r.acronym for r in g.itertuples()]
        md.append(f"- **{line}**: " + "; ".join(items))
    qc = tot[["image_series_id", "line", "qc_large_component_voxel_pct",
              "fraction_of_signal_outside_brain_pct"]]
    flagged = qc[qc.qc_large_component_voxel_pct > 1.0]
    s["qc_flagged_brains"] = flagged.to_dict("records")
    md += ["", "QC flags (> 1 % of plaque-positive 10 µm voxels in giant components): " + (
        "; ".join(f"{r.line} {r.image_series_id} ({r.qc_large_component_voxel_pct:.1f} %)"
                  for r in flagged.itertuples()) or "none")]

    ag = pd.read_csv(res / "plaque_agreement" / "agreement_with_allen.csv")
    ag = ag[ag.primary]
    md += ["", "Own detection on raw STP sections — **agreement with Allen's detections** "
           "(reference, not ground truth), 1 section per brain:", "",
           "| Line | Allen objects | Own objects | P / R / F1 @ IoU 0.1 | F1 @ IoU 0.5 | Pixel Dice |",
           "|---|---|---|---|---|---|"]
    s["agreement"] = {}
    for line in LINES[:3]:
        a = ag[(ag.line == line) & (ag.threshold == 0.1)].iloc[0]
        b = ag[(ag.line == line) & (ag.threshold == 0.5)].iloc[0]
        s["agreement"][line] = {"n_allen": int(a.n_true), "n_own": int(a.n_pred),
                                "precision_iou0.1": round(a.precision, 3),
                                "recall_iou0.1": round(a.recall, 3),
                                "f1_iou0.1": round(a.f1, 3), "f1_iou0.5": round(b.f1, 3),
                                "pixel_dice": round(a.pixel_dice, 3)}
        md.append(f"| {line} | {int(a.n_true):,} | {int(a.n_pred):,} | {a.precision:.2f} / "
                  f"{a.recall:.2f} / {a.f1:.2f} | {b.f1:.2f} | {a.pixel_dice:.2f} |")
    return s, md


def part2(res) -> tuple[dict, list[str]]:
    p = res / "metrics_summary.csv"
    if not p.exists():
        return {}, ["### Part 2 — not yet run"]
    m = pd.read_csv(p)
    folds = sorted({json.loads(f.read_text())["test_volume"] for f in res.glob("fold_*.json")})
    s: dict = {"folds": folds}
    md = ["### Part 2 — 3D cell segmentation in cleared tissue (Zenodo, held-out GT)", "",
          f"Leave-one-volume-out over {len(folds)} somatosensory volumes "
          f"({', '.join(folds)}); mean over folds [min–max].", "",
          "| Split | Method | Precision @0.5 | Recall @0.5 | F1 @0.5 | F1 @0.3 | "
          "Mean F1 (IoU 0.1–0.9) | Foreground Dice |",
          "|---|---|---|---|---|---|---|---|"]
    long = pd.read_csv(res / "metrics_long.csv")
    names = {"held_out": "Held-out somatosensory", "stress_full": "Visual cortex (full)",
             "stress_cropped": "Visual cortex (haze excluded)"}
    for split in ("held_out", "stress_full", "stress_cropped"):
        for meth in ("baseline", "stardist"):
            g = m[(m.split == split) & (m.method == meth)].set_index("threshold")
            if g.empty:
                continue
            lg = long[(long.split == split) & (long.method == meth)]
            mf = lg.groupby("fold").f1.mean()
            dice = lg.groupby("fold").dice.first()
            key = f"{split}/{meth}"
            s[key] = {"precision@0.5": round(g.at[0.5, "precision"], 3),
                      "recall@0.5": round(g.at[0.5, "recall"], 3),
                      "f1@0.5": round(g.at[0.5, "f1"], 3),
                      "f1@0.5_min": round(g.at[0.5, "f1_min"], 3),
                      "f1@0.5_max": round(g.at[0.5, "f1_max"], 3),
                      "f1@0.3": round(g.at[0.3, "f1"], 3),
                      "mean_f1": round(float(mf.mean()), 3),
                      "dice": round(float(dice.mean()), 3)}
            r = s[key]
            label = "StarDist-3D" if meth == "stardist" else "LoG + watershed"
            md.append(f"| {names[split]} | {label} | {r['precision@0.5']:.2f} | "
                      f"{r['recall@0.5']:.2f} | {r['f1@0.5']:.2f} [{r['f1@0.5_min']:.2f}–"
                      f"{r['f1@0.5_max']:.2f}] | {r['f1@0.3']:.2f} | {r['mean_f1']:.2f} | "
                      f"{r['dice']:.2f} |")
    return s, md


def build(cfg) -> tuple[dict, str]:
    r = repo_path(cfg["paths"]["results"])
    s1, md1 = part1(r / "part1")
    s2, md2 = part2(r / "part2")
    md = "\n".join(["_Generated by `scripts/summarize_results.py` from `results/`; "
                    "do not edit by hand._", "", *md2, "", *md1])
    return {"part1": s1, "part2": s2}, md


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-readme", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    summary, md = build(cfg)
    save_json(summary, repo_path("results", "summary.json"))
    repo_path("results", "summary.md").write_text(md + "\n")
    if args.write_readme:
        p = repo_path("README.md")
        t = p.read_text()
        a, b = t.index(START) + len(START), t.index(END)
        p.write_text(t[:a] + "\n" + md + "\n" + t[b:])
    print(md)


if __name__ == "__main__":
    main()
