"""Allen Mouse Connectivity in Aging & AD: plaque grids registered to CCFv3.

Modality: serial two-photon (STP) tomography of NON-cleared fixed brains;
plaques labelled in vivo with methoxy-X04. The plaque grids are Allen's automated
detections resampled to CCFv3 — a reference output, not ground truth.

Grid semantics (interpretation, see DATA_DECISION.md): ``plaque/projection_density``
holds, per CCF voxel, the fraction of the voxel volume covered by detected plaque;
``plaque/data_mask`` marks the fraction of the voxel with valid imaging data.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import download, file_hash, log, repo_path

CHECKSUMS = "config/allen_checksums.json"


# ---------------------------------------------------------------------------
# Downloads
# ---------------------------------------------------------------------------
def subset(cfg: dict) -> pd.DataFrame:
    """The approved brain subset (one row per image series).

    ``cfg["allen"]["max_brains_per_line"]`` (optional) limits it, e.g. for the demo.
    """
    df = pd.read_csv(repo_path(cfg["allen"]["subset_csv"]))
    df = df.rename(columns={"Mouse line": "line", "isid": "image_series_id",
                            "Age at inj": "age_days"})
    k = cfg["allen"].get("max_brains_per_line")
    return df.groupby("line", sort=False).head(k) if k else df


def grid_url(cfg: dict, isid: int, rel: str) -> str:
    return f"{cfg['allen']['s3_base']}/image_series_{isid}/grid/{rel}"


def local_grid(cfg: dict, isid: int, rel: str) -> Path:
    return repo_path(cfg["paths"]["data"], "raw", "allen", str(isid), rel)


def fetch(cfg: dict, include_10um: bool = True) -> list[Path]:
    """Download the subset's grids; verify against recorded SHA-256 (record on first run)."""
    ck_path = repo_path(CHECKSUMS)
    sums: dict[str, str] = json.loads(ck_path.read_text()) if ck_path.exists() else {}
    rels = list(cfg["allen"]["grid_files_25"]) + (
        list(cfg["allen"]["grid_files_10"]) if include_10um else [])
    paths = []
    for isid in subset(cfg).image_series_id:
        for rel in rels:
            key = f"{isid}/{rel}"
            p = download(grid_url(cfg, isid, rel), local_grid(cfg, isid, rel),
                         sha256=sums.get(key))
            if key not in sums:
                sums[key] = file_hash(p)
            paths.append(p)
    ck_path.write_text(json.dumps(sums, indent=1, sort_keys=True) + "\n")
    log.info("allen: %d files, %.1f MB", len(paths), sum(p.stat().st_size for p in paths) / 1e6)
    return paths


# ---------------------------------------------------------------------------
# Reading grids
# ---------------------------------------------------------------------------
def read_grid(path: Path, dtype=np.float32) -> np.ndarray:
    """Read a (25/100 um) NRRD grid into memory as ``dtype``."""
    import nrrd

    data, _ = nrrd.read(str(path))
    return data.astype(dtype, copy=False)


def nonzero_coords_streaming(
    path: Path, threshold: float = 0.0, slab: int = 40
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...]]:
    """Coordinates (and values) of voxels > ``threshold`` in a gzip NRRD, read slab by slab.

    The 10 um grids are ~1.2e9 voxels (float64 ~9.6 GB), too large for a laptop
    in one piece; plaques are sparse, so we keep only supra-threshold coordinates.
    Returns (N x 3 int32 coordinates in (axis0, axis1, axis2) order, values, shape).
    """
    import nrrd

    with open(path, "rb") as fh:
        header = nrrd.read_header(fh)
        if header.get("encoding") != "gzip":
            raise ValueError("expected gzip-encoded NRRD")
        sizes = tuple(int(s) for s in header["sizes"])  # fastest axis first (Fortran order)
        dt = nrrd.reader._determine_datatype(header)
        gz = gzip.GzipFile(fileobj=fh)
        nx, ny, nz = sizes
        per_plane = nx * ny * dt.itemsize
        out, vals = [], []
        for z0 in range(0, nz, slab):
            k = min(slab, nz - z0)
            buf = gz.read(per_plane * k)
            a = np.frombuffer(buf, dtype=dt).reshape((k, ny, nx))  # (z, y, x) C-order view
            zz, yy, xx = np.nonzero(a > threshold)
            out.append(np.stack([xx, yy, zz + z0], 1).astype(np.int32))
            vals.append(a[zz, yy, xx].astype(np.float32))
    return np.concatenate(out), np.concatenate(vals), sizes


def sparse_components(coords: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    """26-connected components of a sparse voxel set. Returns a label per coordinate."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(coords)
    if n == 0:
        return np.zeros(0, np.int64)
    s = np.asarray(shape, np.int64)
    lin = (coords[:, 0].astype(np.int64) * s[1] + coords[:, 1]) * s[2] + coords[:, 2]
    order = np.argsort(lin)
    lin_sorted = lin[order]
    rows, cols = [], []
    offsets = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
               if (a, b, c) > (0, 0, 0)]  # 13 forward neighbours
    for a, b, c in offsets:
        nb = coords.astype(np.int64) + (a, b, c)
        ok = np.all((nb >= 0) & (nb < s), axis=1)
        nl = (nb[:, 0] * s[1] + nb[:, 1]) * s[2] + nb[:, 2]
        pos = np.searchsorted(lin_sorted, nl)
        pos = np.clip(pos, 0, n - 1)
        hit = ok & (lin_sorted[pos] == nl)
        rows.append(np.flatnonzero(hit))
        cols.append(order[pos[hit]])
    r = np.concatenate(rows)
    c = np.concatenate(cols)
    g = coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    return lab


# ---------------------------------------------------------------------------
# Regional quantification
# ---------------------------------------------------------------------------
VOXEL_MM3_25 = 0.025**3
GREY_MATTER_ID = 8  # "Basic cell groups and regions"
MAJOR_DIVISIONS = ["Isocortex", "OLF", "HPF", "CTXsp", "STR", "PAL", "TH", "HY", "MB", "P",
                   "MY", "CB"]


def load_atlas(cfg: dict):
    """BrainGlobe Allen mouse atlas at 25 um (same CCFv3 grid as the Allen 25 um grids)."""
    from brainglobe_atlasapi import BrainGlobeAtlas

    return BrainGlobeAtlas(cfg["allen"]["atlas"], brainglobe_dir=repo_path("data", "atlas"),
                           check_latest=False)


def compact_annotation(atlas) -> tuple[np.ndarray, np.ndarray]:
    """Annotation remapped to compact indices (uint16) plus the original id per index.

    Allen structure ids go up to ~6e8, so a lookup table indexed by raw id would
    need gigabytes; the compact form keeps everything well under laptop memory.
    """
    ids, inv = np.unique(atlas.annotation, return_inverse=True)
    if len(ids) > np.iinfo(np.uint16).max:
        raise ValueError("too many structure ids for uint16")
    return inv.reshape(atlas.annotation.shape).astype(np.uint16), ids


def region_lut(atlas, summary: pd.DataFrame, ids: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Map every compact annotation index to one region row (or -1).

    Regions = Allen summary structures under grey matter, plus the 12 major
    divisions. ``ids`` are the raw structure ids of the compact annotation
    (``compact_annotation``). Returns (luts[2, len(ids)], regions); luts[0] is the
    summary level, luts[1] the major-division level.
    """
    s = atlas.structures
    grey = summary[summary.structure_id_path.str.contains(f"/{GREY_MATTER_ID}/")].copy()
    grey["level"] = "summary"
    major = pd.DataFrame([{"id": s[a]["id"], "acronym": a, "name": s[a]["name"],
                           "level": "major"} for a in MAJOR_DIVISIONS])
    regions = pd.concat([grey[["id", "acronym", "name", "level"]], major], ignore_index=True)
    idx = {int(r.id): i for i, r in regions.iterrows()}
    luts = np.full((2, len(ids)), -1, np.int32)
    for k, sid in enumerate(ids):
        if sid == 0 or int(sid) not in s:
            continue
        for anc in s[int(sid)]["structure_id_path"][::-1]:  # deepest ancestor first
            i = idx.get(int(anc))
            if i is None:
                continue
            lvl = 0 if regions.at[i, "level"] == "summary" else 1
            if luts[lvl, k] < 0:
                luts[lvl, k] = i
    return luts, regions


VENTRICLE_ID = 73  # "ventricular systems"


def edge_zone(atlas, ann: np.ndarray, ids: np.ndarray, width_vox: int) -> np.ndarray:
    """Tissue voxels within ``width_vox`` of non-tissue (outside brain or ventricles).

    Automated plaque detection produces false positives at bright tissue edges
    (Whitesell et al.); the interior metric excludes this zone.
    """
    from scipy import ndimage as ndi

    s = atlas.structures
    vent = np.array([k for k, sid in enumerate(ids)
                     if sid != 0 and int(sid) in s
                     and VENTRICLE_ID in s[int(sid)]["structure_id_path"]], dtype=np.int64)
    non_tissue = (ann == 0) | np.isin(ann, vent)
    grown = ndi.binary_dilation(non_tissue, iterations=width_vox)
    return grown & ~non_tissue


def quantify_brain(cfg: dict, isid: int, annotation: np.ndarray, luts: np.ndarray,
                   n_regions: int, with_counts: bool = True,
                   edge: np.ndarray | None = None) -> dict:
    """Per-region valid volume, plaque volume and (optional) approximate object counts.

    ``annotation`` is the compact annotation (index 0 = outside the brain).
    """
    pdg = read_grid(local_grid(cfg, isid, "plaque/projection_density_25.nrrd"))
    dm = read_grid(local_grid(cfg, isid, "plaque/data_mask_25.nrrd"))
    valid = (dm >= cfg["allen"]["min_valid_fraction"]) & (annotation > 0)
    out: dict = {"isid": isid}
    if edge is None:
        edge = np.zeros(annotation.shape, bool)
    for lvl, lut in zip(("summary", "major"), luts, strict=True):
        reg = lut[annotation]
        for sfx, base in (("", valid), ("_interior", valid & ~edge)):
            m = base & (reg >= 0)
            out[f"valid_vox{sfx}_{lvl}"] = np.bincount(reg[m], minlength=n_regions)
            out[f"plaque_vox{sfx}_{lvl}"] = np.bincount(reg[m], weights=pdg[m],
                                                        minlength=n_regions)
    out["plaque_vol_total_mm3"] = float(pdg[valid].sum() * VOXEL_MM3_25)
    out["plaque_vol_interior_mm3"] = float(pdg[valid & ~edge].sum() * VOXEL_MM3_25)
    out["valid_vol_interior_mm3"] = float((valid & ~edge).sum() * VOXEL_MM3_25)
    out["plaque_vol_outside_brain_mm3"] = float(pdg[annotation == 0].sum() * VOXEL_MM3_25)
    out["valid_vol_total_mm3"] = float(valid.sum() * VOXEL_MM3_25)

    if with_counts:
        # Approximate object counts: 26-connected components of the 10 um density
        # thresholded at t (primary t = count_threshold; others = sensitivity).
        # The 10 um grid is a registered, resampled density, so these are NOT
        # Allen's plaque counts; they are labelled "approximate" everywhere.
        ts = sorted({cfg["allen"]["count_threshold"], *cfg["allen"]["count_sensitivity"]})
        coords, vals, shape = nonzero_coords_streaming(
            local_grid(cfg, isid, "plaque/projection_density_10.nrrd"), threshold=min(ts))
        for t in ts:
            c = coords[vals > t]
            lab = sparse_components(c, shape)
            n_obj = int(lab.max()) + 1 if len(lab) else 0
            size = np.bincount(lab, minlength=n_obj)
            cen = np.stack([np.bincount(lab, weights=c[:, d], minlength=n_obj)
                            for d in range(3)], 1) / np.maximum(size, 1)[:, None]
            i25 = np.clip(np.floor((cen + 0.5) * 10 / 25).astype(int), 0,
                          np.array(annotation.shape) - 1)
            ok = valid[tuple(i25.T)] & (size >= cfg["allen"]["count_min_voxels"])
            key = "" if t == cfg["allen"]["count_threshold"] else f"_t{t:g}"
            out[f"n_objects_total{key}"] = int(ok.sum())
            if not key:
                out["object_size_vox10_median"] = float(np.median(size[ok])) if ok.any() else 0.0
                # QC: share of supra-threshold voxels in very large connected objects.
                # Plaques are small and punctate; bands/sheets (e.g. along ventricles)
                # form giant components and indicate likely detection artifacts.
                big = size > cfg["allen"]["large_component_vox"]
                out["qc_large_component_voxel_pct"] = (
                    100 * float(size[big].sum()) / max(int(size.sum()), 1))
                out["qc_n_large_components"] = int(big.sum())
            ann_c = annotation[tuple(i25.T)]
            interior = ~edge[tuple(i25.T)]
            for lvl, lut in zip(("summary", "major"), luts, strict=True):
                reg = lut[ann_c]
                sel = ok & (reg >= 0)
                out[f"count{key}_{lvl}"] = np.bincount(reg[sel], minlength=n_regions)
                if not key:
                    out[f"count_interior_{lvl}"] = np.bincount(reg[sel & interior],
                                                               minlength=n_regions)
    return out


def tidy_table(cfg: dict, results: list[dict], regions: pd.DataFrame) -> pd.DataFrame:
    """One row per (brain, region): volumes, plaque volume fraction, counts, density."""
    meta = subset(cfg).set_index("image_series_id")
    rows = []
    for r in results:
        m = meta.loc[r["isid"]]
        for lvl in ("summary", "major"):
            sel = regions.index[regions.level == lvl]
            for i in sel:
                vv = r[f"valid_vox_{lvl}"][i] * VOXEL_MM3_25
                pv = r[f"plaque_vox_{lvl}"][i] * VOXEL_MM3_25
                vvi = r[f"valid_vox_interior_{lvl}"][i] * VOXEL_MM3_25
                pvi = r[f"plaque_vox_interior_{lvl}"][i] * VOXEL_MM3_25
                cnti = r.get(f"count_interior_{lvl}", np.full(len(regions), np.nan))[i]
                cnt = r.get(f"count_{lvl}", np.full(len(regions), np.nan))[i]
                sens = {f"approx_plaque_count_t{t:g}": r[f"count_t{t:g}_{lvl}"][i]
                        for t in cfg["allen"]["count_sensitivity"]
                        if f"count_t{t:g}_{lvl}" in r}
                rows.append({
                    "image_series_id": r["isid"], "line": m["line"], "sex": m["sex"],
                    "age_days": m["age_days"], "injection_site": m["Source Area (Inj. 1)"],
                    "level": lvl, "acronym": regions.at[i, "acronym"],
                    "region_name": regions.at[i, "name"], "structure_id": regions.at[i, "id"],
                    "valid_volume_mm3": vv, "plaque_volume_mm3": pv,
                    "plaque_volume_fraction_pct": 100 * pv / vv if vv > 0 else np.nan,
                    "approx_plaque_count": cnt,
                    "approx_plaques_per_mm3": cnt / vv if vv > 0 else np.nan,
                    "interior_valid_volume_mm3": vvi, "interior_plaque_volume_mm3": pvi,
                    "interior_plaque_volume_fraction_pct": 100 * pvi / vvi if vvi > 0 else np.nan,
                    "interior_approx_plaque_count": cnti,
                    "interior_approx_plaques_per_mm3": cnti / vvi if vvi > 0 else np.nan,
                    "edge_volume_fraction": 1 - vvi / vv if vv > 0 else np.nan,
                    **sens,
                })
    return pd.DataFrame(rows)


def by_line(df: pd.DataFrame) -> pd.DataFrame:
    """Mean / SD / min / max across brains for each line x region."""
    metrics_ = ["interior_plaque_volume_fraction_pct", "interior_approx_plaques_per_mm3",
                "plaque_volume_fraction_pct", "approx_plaques_per_mm3", "plaque_volume_mm3"]
    g = df.groupby(["line", "level", "acronym", "region_name"])
    agg = g[metrics_].agg(["mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_brains"] = g["image_series_id"].nunique()
    agg["valid_volume_mm3_mean"] = g["valid_volume_mm3"].mean()
    agg["interior_valid_volume_mm3_mean"] = g["interior_valid_volume_mm3"].mean()
    agg["edge_volume_fraction"] = g["edge_volume_fraction"].mean()
    return agg.reset_index()


def run(cfg: dict, with_counts: bool = True, tag: str = "part1") -> dict[str, pd.DataFrame]:
    """Full Part 1: download subset, quantify every brain, write tidy CSVs to results/<tag>."""
    fetch(cfg, include_10um=with_counts)
    out = repo_path(cfg["paths"]["results"], tag)
    out.mkdir(parents=True, exist_ok=True)
    atlas = load_atlas(cfg)
    ann, ids = compact_annotation(atlas)
    summary = pd.read_csv(repo_path("config", "allen_summary_structures.csv"))
    luts, regions = region_lut(atlas, summary, ids)
    edge = edge_zone(atlas, ann, ids, cfg["allen"]["edge_width_vox"])

    results, totals = [], []
    meta = subset(cfg).set_index("image_series_id")
    for isid in meta.index:
        log.info("quantifying %s (%s)", isid, meta.at[isid, "line"])
        r = quantify_brain(cfg, int(isid), ann, luts, len(regions), with_counts=with_counts,
                           edge=edge)
        results.append(r)
        totals.append({"image_series_id": isid, "line": meta.at[isid, "line"],
                       "age_days": meta.at[isid, "age_days"],
                       **{k: v for k, v in r.items() if not isinstance(v, np.ndarray)}})
    tidy = tidy_table(cfg, results, regions)
    tidy.to_csv(out / "regional_plaque_by_brain.csv", index=False)
    lines = by_line(tidy)
    lines.to_csv(out / "regional_plaque_by_line.csv", index=False)
    tot = pd.DataFrame(totals).drop(columns=["isid"])
    tot["plaque_volume_fraction_pct_brain"] = 100 * tot.plaque_vol_total_mm3 / tot.valid_vol_total_mm3
    tot["interior_plaque_volume_fraction_pct_brain"] = (
        100 * tot.plaque_vol_interior_mm3 / tot.valid_vol_interior_mm3)
    tot["fraction_of_signal_outside_brain_pct"] = 100 * tot.plaque_vol_outside_brain_mm3 / (
        tot.plaque_vol_total_mm3 + tot.plaque_vol_outside_brain_mm3)
    tot.to_csv(out / "brain_totals.csv", index=False)

    # rank summary-level regions per line by mean INTERIOR plaque volume fraction,
    # requiring enough interior (non-edge) volume for the estimate to mean something
    min_vol = cfg["allen"]["min_region_volume_mm3"]
    rk = lines[(lines.level == "summary")
               & (lines.interior_valid_volume_mm3_mean >= min_vol)].copy()
    # consistency flag: a region is ranked only if every brain of the line shows
    # burden there and the highest brain is <= max_ratio x the lowest. This keeps a
    # single-brain artifact (e.g. a periventricular band) from creating a "top region".
    lo = rk["interior_plaque_volume_fraction_pct_min"]
    hi = rk["interior_plaque_volume_fraction_pct_max"]
    rk["consistent_across_brains"] = (lo > 0) & (hi <= cfg["allen"]["consistency_max_ratio"] * lo)
    rk["rank"] = (rk[rk.consistent_across_brains]
                  .groupby("line")["interior_plaque_volume_fraction_pct_mean"]
                  .rank(ascending=False, method="first"))
    rk = rk.sort_values(["line", "rank", "interior_plaque_volume_fraction_pct_mean"],
                        ascending=[True, True, False])
    rk.to_csv(out / "ranked_regions_by_line.csv", index=False)
    return {"tidy": tidy, "by_line": lines, "totals": tot, "ranked": rk}
