# Project report

What was built, what worked, what did not, which assumptions were made, and what a
reviewer should double-check. All numbers are from files in `results/` (via
`results/summary.json` unless another file is named).

## What was delivered

| Item | Where |
|---|---|
| Part 1 regional plaque tables (by brain, by line, ranked, brain totals) | `results/part1/*.csv` |
| Own plaque detection vs Allen's detections on 3 raw sections | `results/part1/plaque_agreement/` |
| Part 2 leave-one-volume-out metrics (5 folds + visual-cortex stress test) | `results/part2/` |
| brainrender figure, 10 s 1080×1080 silent MP4 + GIF, README panel, QC figures | `results/figures/` |
| Package, scripts, synthetic-data tests (19 passing), walkthrough notebook | `src/`, `scripts/`, `tests/`, `notebooks/` |
| Provenance, data decision, methods, QC notes | `DATA_PROVENANCE.md`, `DATA_DECISION.md`, `METHODS.md`, `docs/qc_findings.md` |

Compute: everything ran on a 4-core CPU machine with ~15 GB RAM, no GPU. StarDist
training took 2,874–3,215 s per fold (15,205 s total; `stardist_train_seconds` in
`results/part2/fold_*.json`).

## What worked

**Part 2 — segmentation against human 3D ground truth (held out).**
Mean over 5 folds [min–max], IoU 0.5:

| Method | Precision | Recall | F1 | Mean F1 (IoU 0.1–0.9) | Foreground Dice |
|---|---|---|---|---|---|
| LoG + watershed | 0.65 | 0.76 | 0.70 [0.60–0.85] | 0.54 | 0.75 |
| StarDist-3D | 0.84 | 0.87 | 0.85 [0.81–0.89] | 0.58 | 0.76 |

- StarDist had higher F1 @0.5 than the baseline on every one of the 5 held-out volumes
  (per fold: c1 0.81 vs 0.63, c2 0.89 vs 0.70, c3 0.85 vs 0.60, c4 0.86 vs 0.72,
  c5 0.87 vs 0.85). The larger gain is in precision (0.65 → 0.84) than recall (0.76 → 0.87).
- The baseline's hyperparameters were chosen on training volumes only; 4 of 5 folds
  picked the same grid point, so selection was stable.
- The tuning-free evaluation protocol (held-out volume never used for training,
  threshold optimisation or early stopping) held throughout.

**Part 1 — regional plaque burden (Allen automated detections, STP, non-cleared).**
Brain-wide interior plaque volume fraction, mean [range]: APP/PS1 0.488 % [0.455–0.543]
(n=3); APP/PS1/rTg4510 0.305 % [0.292–0.318] (n=2); hAPP-J20 0.022 % [0.016–0.029]
(n=3); Tg2576 0.014 % [0.010–0.019] (n=3). Within each line the brains are tightly
clustered, while lines differ by more than an order of magnitude.
hAPP-J20's top consistent regions are hippocampal (CA2, DG, CA1) plus RSPv and AD.

**Agreement of my own detector with Allen's detections** (one section per brain,
IoU 0.1): F1 0.76 (APP/PS1), 0.69 (hAPP-J20), 0.61 (Tg2576); pixel Dice 0.64 / 0.73 /
0.59. This is agreement with a reference, not accuracy.

## What did not work (or only partly)

- **High-IoU segmentation.** At IoU 0.7, held-out F1 falls to 0.18 (baseline) and 0.09
  (StarDist), and to ≤ 0.02 at 0.8; StarDist's advantage is confined to IoU ≤ 0.6. Cells are ~3–4 voxels wide in XY, so a one-voxel boundary
  shift dominates IoU. Mean F1 across IoU 0.1–0.9 is therefore modest (0.54 / 0.58).
- **Visual-cortex stress test.** Neither method transfers well: F1 @0.5 is 0.56
  (baseline) and 0.61 [0.54–0.69] (StarDist) with precision ≈ 0.42–0.51. Excluding
  the bright-haze region changes these by ≤ 0.03, so the haze is not the main cause.
  At IoU ≥ 0.6 the baseline scores higher than StarDist on this volume.
- **Failure cases (StarDist, IoU 0.5).** 264 missed and 356 spurious objects in total
  across the 5 held-out volumes (`results/part2/failure_case_counts.json`). In the 8 inspected
  examples (`part2_failure_cases.png`, largest unmatched objects of folds c1–c2) the
  errors are dim cells, touching cells merged or split, and predictions that overlap a
  GT cell but fall below IoU 0.5. This is a qualitative look, not a categorised count.
- **Allen edge artifacts.** Allen's detections include tissue-edge and
  periventricular false positives. Without the 50 µm edge exclusion and the
  cross-brain consistency rule, the APP/PS1/rTg4510 ranking was led by brainstem
  nuclei driven by one brain's periventricular band. Two brains remain QC-flagged
  (Tg2576 614434909, 13.8 % of plaque voxels in giant components; APP/PS1/rTg4510
  864038682, 4.1 %) and are kept in the averages.
- **Approximate counts** from the resampled 10 µm grid swing by roughly ±50 % across
  thresholds 0.25–0.75 (e.g. APP/PS1 58,007 / 37,225 / 18,165). They are not Allen's
  counts and should not be quoted as plaque numbers.
- **Detection agreement at strict IoU** is low for APP/PS1 (F1 0.31 @0.5): my masks and
  Allen's disagree on plaque boundaries in dense regions even when they find the same
  plaques.

## Assumptions

1. Zenodo voxel size (Z, Y, X) = (5.0, 10.52, 10.52) µm, inferred from the upstream IDR
   record; the TIFFs store no scale. Segmentation metrics do not depend on it.
2. Allen `plaque/projection_density` = fraction of each grid voxel covered by detected
   plaque; `data_mask ≥ 0.5` = imaged. Taken from the file semantics of the connectivity
   grids; not confirmed against Allen documentation for the plaque variant.
3. Methoxy-X04 is in the blue channel of the raw sections (chosen empirically: ~20×
   inside/outside contrast against Allen's mask vs ~4× for red/green).
4. The edge-zone width (50 µm), consistency rule (all brains > 0, max ≤ 5 × min) and
   large-component QC threshold (> 1,000 voxels) were set after visual QC, not
   pre-registered. They are applied identically to all lines and the unfiltered values
   are saved.
5. The 2D detector's parameters (z > 6 etc.) were fixed before comparison; z = 4 and 8
   are reported as sensitivity, not selected.

## What to double-check

- **Voxel size**: cells come out ~3× longer along Z than in XY in µm under the inferred
  size. Either strong axial blur or a wrong Z spacing; confirm with the dataset authors.
- **Visual label count**: 550 objects in the label file vs 485 in the paper's Table 2.
- **Literature I could not read in full** (full-text access was blocked from this
  environment): Whitesell et al. 2019 methods, the exact title of Whitesell et al. 2021,
  and the claim that methoxy-X04 underestimates plaque load (taken from a search
  summary). Verify citations before publishing.
- **Allen manifest note** for series 475882459: an unverified claim that its manifest
  rows are wrong. It does not affect this project (only ADDENDUM S3 grids are used; see
  `DATA_DECISION.md`).
- **Laptop runtime** was not measured; all runs used the 4-core cloud machine above.
- n = 2–3 brains per line, one age, females only: no statistical claims are made.
