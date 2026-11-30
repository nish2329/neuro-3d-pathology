# Methods

All parameters live in `config/default.yaml`; seeds are fixed (`seed: 0`). This file
describes *how* things are computed. Every number reported anywhere comes from
files in `results/`.

---

## Part 2 — 3D cell segmentation in cleared tissue (Zenodo 11095111)

### Data
- 6 annotated crops from one CLARITY-cleared TPH2-tdTomato mouse brain imaged on a
  mesoSPIM light-sheet microscope (0.63× zoom): 5 somatosensory (`c1`–`c5`), 1 visual
  cortex (`visual`, contains imaging artifacts). 2,632 instance-labelled cells.
- Axis order (Z, Y, X). **Voxel size (5.0, 10.52, 10.52) µm is inferred** from the
  upstream IDR record (idr0066, `ExpC_TPH2_whole_brain`); the crop TIFFs store no scale.
  Cells are ~6× longer along axis 0 than along Y/X in voxel units (~3× in µm under the
  inferred size), consistent with low-NA light-sheet axial blur, but this was not
  independently confirmed. Segmentation metrics are unit-free and unaffected.
- Volumes are opened lazily (`tifffile` → zarr store → `dask`).

### QC and preprocessing (identical for both methods)
1. Robust intensity summary per volume (`results/part2/qc_summary.csv`).
2. Flat-field: divide by a Gaussian-smoothed (σ = 100 µm per axis) grey-opened copy.
3. Destriping: stripes run along axis 0 (seen in ZX views); the high-pass residual is
   median-projected along axis 0 and subtracted.
4. Robust z-score (median / 1.4826·MAD).

### Classical baseline
LoG seeds + marker-controlled watershed:
anisotropic scale-normalised LoG → local maxima above `seed_threshold` (anisotropic
footprint) → watershed of the inverted lightly smoothed image inside
`smoothed > fg_threshold` → drop objects < 20 voxels.
A fixed 108-point grid (LoG σ_z ∈ {2,3,4}, σ_xy ∈ {0.75,1,1.5}, seed ∈ {0.5,1,2},
fg ∈ {1,1.5,2,3}) is scored on every somatosensory volume once
(`results/part2/baseline_grid_scores.csv`); **each fold selects the grid point with the
best mean score on its 4 training volumes only** (objective: F1 averaged over IoU
thresholds 0.1–0.9).

### Learned model: StarDist-3D (CPU)
- Inputs: preprocessed volume, XY upsampled 2× (linear; labels nearest) so cells span
  ~7 px, percentile-normalised (1–99.8).
- 64 rays (golden spiral) with anisotropy estimated from training labels, U-Net depth 2,
  16 base filters, grid (1,1,1), patch (48,64,64), batch 4, 40 epochs × 25 steps,
  flips / YX-rotation / intensity-jitter augmentation.
- Validation: the last 15 % of Z (≥ 48 slices) of each training volume. Probability and
  NMS thresholds are optimised on this validation data only.
- Predictions are resampled back to the native grid (nearest neighbour) so both methods
  are scored on identical voxels.

### Validation protocol
- **Leave-one-volume-out over c1–c5** (5 folds). The held-out volume is never used for
  training, tuning, threshold optimisation or early stopping.
- **Stress test:** `visual` is never used for training/tuning; every fold's model is
  applied to it and the mean and min–max are reported. A second score excludes a
  bright-haze artifact region (image-only rule: 2× downsampled, median-filtered
  intensity / volume median > 1.5, dilated 4 voxels; objects > 50 % inside are dropped
  from both GT and predictions). The rule flags no voxels in c1–c5.
- **Matching:** one-to-one Hungarian assignment maximising the number of pairs with
  IoU ≥ t (ties broken by IoU). TP = matched pairs; precision = TP / predictions;
  recall = TP / GT; F1 = 2TP / (2TP + FP + FN). Reported for t = 0.1 … 0.9; headline
  t = 0.5. Implementation verified to equal `stardist.matching` exactly on real
  predictions and in `tests/test_metrics.py`.
- Foreground Dice / IoU (semantic, instance-agnostic) are also reported.

### Known failure modes (Part 2)
- Cells are only ~3–4 voxels wide in XY at 10.5 µm sampling, so a one-voxel boundary
  shift changes IoU a lot; F1 drops steeply above IoU ≈ 0.5 for both methods.
- Touching cells elongated along Z are merged/split differently by the two methods.
- The `visual` label file has 550 objects vs 485 in the paper's Table 2 (unexplained).
- One brain, one label type, one annotator group: no claim of generalisation beyond
  this dataset.

---

## Part 1 — Plaque burden by region (Allen, STP, non-cleared tissue)

### Data and subset
- Serial two-photon tomography of fixed, **non-cleared** brains; plaques labelled in vivo
  with methoxy-X04. Allen's automated detections resampled to CCFv3 are a **reference
  output, not ground truth**.
- 11 female brains aged 355–396 days: APP/PS1 ×3, hAPP-J20 ×3, Tg2576 ×3,
  APP/PS1×rTg4510 ×2 (`config/allen_subset.csv`; selection rules in `DATA_DECISION.md`).
  rTg4510 alone has no plaque data.
- Per brain: `plaque/projection_density_25.nrrd`, `plaque/data_mask_25.nrrd`,
  `plaque/projection_density_10.nrrd` (SHA-256 recorded in `config/allen_checksums.json`).

### Region assignment
BrainGlobe `allen_mouse_25um` (CCFv3, same 528×320×456 grid). The annotation is remapped
to compact indices (uint16) to keep memory ~1 GB. Regions = 315 Allen summary
structures under grey matter (structure set 167587189, fetched from the Allen API) plus
12 major divisions. Alignment check: ~98–99 % of plaque signal lies inside the atlas
brain mask; left/right plaque volume ratio 0.95–1.04.

### Metrics
- Valid voxel = `data_mask ≥ 0.5` and inside the annotated brain.
- Plaque volume = Σ projection_density × (25 µm)³ over valid voxels in the region.
- Plaque volume fraction (%) = plaque volume / valid volume × 100.
- **Interior (primary) metric:** voxels within 50 µm (2 voxels) of the brain surface or a
  ventricle are excluded, because automated detection produces false positives at
  bright tissue edges (Allen's own per-section masks trace the whole tissue outline).
- **Approximate object counts:** 26-connected components of 10 µm voxels with density
  > 0.5 (sensitivity at 0.25 and 0.75 also saved), assigned to regions by centroid. The
  10 µm grid is a registered, resampled density (non-zero in nearly every 10 µm AP
  plane although sections are 100 µm apart), so these are **not** Allen's plaque counts;
  they vary by roughly ±50 % across thresholds. 10 µm grids are streamed slab-by-slab
  and kept sparse (full float64 volume would be ~9.6 GB).
- **QC per brain:** % of supra-threshold 10 µm voxels in very large components
  (> 1,000 voxels) — bands/sheets (e.g. along ventricles) rather than punctate plaques.

### Ranking
Summary-level regions with ≥ 0.1 mm³ interior volume, ranked by line-mean interior
plaque volume fraction, **only if consistent across brains** (every brain > 0 and
max ≤ 5 × min). This rule was added after visual QC showed one APP/PS1×rTg4510 brain
with a periventricular band that, unfiltered, put brainstem nuclei at the top of that
line's ranking; it is applied identically to all lines and the unfiltered values remain
in `results/part1/`.

### Own detection vs Allen's detections (raw sections)
- One hippocampal-level section (section 71 of 140) from one brain each of APP/PS1,
  hAPP-J20, Tg2576. Raw 3-channel JPEG2000 (~465 MB each) decoded at 1.4 µm/px.
  Methoxy-X04 is the blue channel (~20× contrast inside vs outside Allen's mask on a
  test section, vs ~4× for red/green).
- Detection (parameters fixed before comparison): blue − Gaussian background
  (σ = 50 µm); robust z over tissue; z > 6; opening + hole filling; ≥ 20 µm².
  z = 4 and 8 reported as sensitivity, not selected.
- Tissue mask from red+green autofluorescence (Otsu); comparison restricted to tissue
  > 50 µm from the section edge; an object counts if ≥ 50 % of it is interior.
- Allen's per-section `*_plaque.jp2` mask (> 0) gets the same minimum-area filter.
  Object matching uses the Part 2 IoU-matching code; reported as **agreement with
  Allen's detections**, not accuracy.

### Known failure modes (Part 1)
- Edge/ventricle false positives (Allen) and registration offsets at ventricles.
- Methoxy-X04 is reported to underestimate plaque load relative to antibody labelling,
  more so in hAPP-J20 (Whitesell et al.; from a search summary, full text not read).
- Methoxy-X04 can also bind fibrillar tau; the APP/PS1×rTg4510 cross may include
  non-plaque signal.
- Every brain also received an AAV tracer injection at varying sites.
- n = 2–3 brains per line: descriptive comparisons only, no hypothesis tests.
