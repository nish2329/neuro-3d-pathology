"""Part 2 pipeline: QC -> baseline -> StarDist-3D -> leave-one-volume-out evaluation.

Protocol
--------
Folds: each of the 5 somatosensory volumes (c1..c5) is held out once. For a fold,
the baseline's parameters are selected on the 4 training volumes only and the
StarDist model is trained on the 4 training volumes only (with a Z-slab of each
held back for validation). The held-out volume is scored once, at the end.

Stress test: the visual-cortex volume (different region, imaging artifacts) is
never used for training or tuning. It is scored with every fold's model and the
mean and range are reported, both on the full volume and with artifact slices
excluded by an image-only rule (bright-haze mask; objects mostly inside it are dropped
from both ground truth and predictions).

Every fold writes its own JSON, so a restarted run resumes where it stopped.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from . import baseline, metrics, qc, zenodo
from .utils import log, repo_path, save_json, set_seed


def artifact_mask(img: np.ndarray, ratio: float, dilate_vox: int = 4) -> np.ndarray:
    """Voxel mask of large-scale bright haze (image-only rule, never looks at labels).

    The volume is 2x downsampled, median-filtered (size 9) and divided by the
    volume median; regions above ``ratio`` are flagged, upsampled and dilated.
    """
    from scipy import ndimage as ndi

    small = ndi.median_filter(img[::2, ::2, ::2].astype(np.float32), size=9)
    m = small / np.median(img) > ratio
    m = np.repeat(np.repeat(np.repeat(m, 2, 0), 2, 1), 2, 2)[: img.shape[0], : img.shape[1],
                                                             : img.shape[2]]
    return ndi.binary_dilation(m, iterations=dilate_vox) if m.any() else m


def drop_masked_objects(lab: np.ndarray, mask: np.ndarray, frac: float = 0.5) -> np.ndarray:
    """Remove objects with more than ``frac`` of their voxels inside ``mask``."""
    if not mask.any() or lab.max() == 0:
        return lab
    tot = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    inside = np.bincount(lab[mask], minlength=lab.max() + 1)
    bad = inside > frac * np.maximum(tot, 1)
    bad[0] = False
    out = lab.copy()
    out[bad[lab]] = 0
    return out


def score(gt: np.ndarray, pred: np.ndarray, thresholds: list[float]) -> dict:
    res = metrics.match(gt, pred, thresholds)
    return {
        "per_threshold": [r.to_dict() for r in res],
        "mean_f1": float(np.mean([r.f1 for r in res])),
        "semantic": metrics.semantic_scores(gt, pred),
    }


def _save_labels(lab: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, lab.astype(np.int32), compression="zlib")


def run(cfg: dict, quick: bool = False, folds: list[str] | None = None) -> pd.DataFrame:
    """Run (or resume) the full Part 2 evaluation. Returns a tidy metrics table."""
    from . import stardist_model as sm

    set_seed(cfg["seed"])
    thr = cfg["evaluation"]["iou_thresholds"]
    tag = "demo/part2" if quick else "part2"
    out = repo_path(cfg["paths"]["results"], tag)
    pred_dir = repo_path(cfg["paths"]["data"], "derived", tag, "predictions")
    model_dir = repo_path(cfg["paths"]["data"], "derived", tag, "models")
    if quick:  # the demo never reuses or mixes with full-run outputs
        import shutil
        shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)

    vols = zenodo.load_all(cfg)
    train_names = list(cfg["zenodo"]["volumes"])
    stress = cfg["zenodo"]["stress_test_volume"]
    folds = folds or train_names

    # --- QC + preprocessing (identical for both methods) -------------------
    raw = {n: np.asarray(v.image.compute()) for n, v in vols.items()}
    pre = {n: qc.preprocess(raw[n], cfg) for n in vols}
    qc_rows = [{"volume": n, **qc.intensity_summary(raw[n]), "n_gt": vols[n].n_objects}
               for n in vols]
    pd.DataFrame(qc_rows).to_csv(out / "qc_summary.csv", index=False)
    art = artifact_mask(raw[stress], cfg["evaluation"]["artifact_ratio"])
    gt_stress_crop = drop_masked_objects(vols[stress].labels, art)
    save_json({"artifact_voxel_fraction": float(art.mean()),
               "gt_objects_full": vols[stress].n_objects,
               "gt_objects_after_crop": int(len(np.unique(gt_stress_crop)) - 1),
               "rule": "objects >50% inside bright-haze mask removed from GT and predictions"},
              out / "visual_artifact_crop.json")
    for n in train_names:  # sanity: rule should flag nothing in the clean volumes
        if artifact_mask(raw[n], cfg["evaluation"]["artifact_ratio"]).any():
            log.warning("artifact rule flags voxels in clean volume %s", n)

    # --- baseline grid scores (selection per fold uses training volumes only) --
    grid_path = out / "baseline_grid_scores.csv"
    if grid_path.exists():
        g = pd.read_csv(grid_path)
        grid = baseline.param_grid()
        bscores = {c: g[c].to_numpy() for c in g.columns if c in vols}
    else:
        t0 = time.time()
        grid, bscores = baseline.score_grid(
            {n: pre[n] for n in train_names}, {n: vols[n].labels for n in train_names}, thr
        )
        g = pd.DataFrame([p.to_dict() for p in grid])
        for n, s in bscores.items():
            g[n] = s
        g.to_csv(grid_path, index=False)
        log.info("baseline grid scored in %.0fs", time.time() - t0)

    for test in folds:
        fpath = out / f"fold_{test}.json"
        if fpath.exists():
            log.info("fold %s already done, skipping", test)
            continue
        train = [n for n in train_names if n != test]
        log.info("fold test=%s train=%s", test, train)
        rec: dict = {"test_volume": test, "train_volumes": train}

        # baseline
        p, tr_score = baseline.select(grid, bscores, train)
        rec["baseline_params"] = p.to_dict()
        rec["baseline_train_mean_f1"] = tr_score
        for name in (test, stress):
            lab = baseline.segment(pre[name], p)
            _save_labels(lab, pred_dir / f"fold_{test}" / f"baseline_{name}.tif")
            rec[f"baseline_{name}"] = score(vols[name].labels, lab, thr)
            if name == stress:
                rec[f"baseline_{name}_cropped"] = score(
                    gt_stress_crop, drop_masked_objects(lab, art), thr)

        # StarDist (trained on training volumes only)
        t0 = time.time()
        model, info = sm.train(
            [(pre[n], vols[n].labels) for n in train], cfg, f"fold_{test}", model_dir,
            seed=cfg["seed"],
        )
        rec["stardist_train_seconds"] = time.time() - t0
        rec["stardist_info"] = info
        rec["stardist_thresholds"] = dict(model.thresholds._asdict())
        for name in (test, stress):
            lab = sm.predict(model, pre[name], cfg)
            _save_labels(lab, pred_dir / f"fold_{test}" / f"stardist_{name}.tif")
            rec[f"stardist_{name}"] = score(vols[name].labels, lab, thr)
            if name == stress:
                rec[f"stardist_{name}_cropped"] = score(
                    gt_stress_crop, drop_masked_objects(lab, art), thr)
        save_json(rec, fpath)
        log.info("fold %s done: baseline F1@0.5=%.3f stardist F1@0.5=%.3f", test,
                 _f1_at(rec[f"baseline_{test}"], 0.5), _f1_at(rec[f"stardist_{test}"], 0.5))

    return summarize(cfg, out)


def _f1_at(s: dict, t: float) -> float:
    return next(r["f1"] for r in s["per_threshold"] if abs(r["threshold"] - t) < 1e-9)


def summarize(cfg: dict, out: Path) -> pd.DataFrame:
    """Collect fold JSONs into tidy CSVs (per fold x method x threshold)."""
    import json

    stress = cfg["zenodo"]["stress_test_volume"]
    rows = []
    for f in sorted(out.glob("fold_*.json")):
        rec = json.loads(f.read_text())
        test = rec["test_volume"]
        for method in ("baseline", "stardist"):
            for key, split in ((test, "held_out"), (stress, "stress_full"),
                               (f"{stress}_cropped", "stress_cropped")):
                s = rec.get(f"{method}_{key}")
                if s is None:
                    continue
                for r in s["per_threshold"]:
                    rows.append({"fold": test, "method": method, "split": split,
                                 "volume": key, **r,
                                 "dice": s["semantic"]["dice"], "fg_iou": s["semantic"]["iou"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df.to_csv(out / "metrics_long.csv", index=False)
    agg = (df.groupby(["split", "method", "threshold"])
             .agg(precision=("precision", "mean"), recall=("recall", "mean"),
                  f1=("f1", "mean"), f1_min=("f1", "min"), f1_max=("f1", "max"),
                  dice=("dice", "mean"), n_folds=("fold", "nunique"))
             .reset_index())
    agg.to_csv(out / "metrics_summary.csv", index=False)
    return agg
