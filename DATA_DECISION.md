# Phase 0: data decision

Status: **awaiting approval**. No pipeline code written yet.
All numbers below come from files I downloaded and inspected on 2026-11-30, unless marked *unverified*.

## Bottom line

| Dataset | Usable? | Notes |
|---|---|---|
| Allen AD plaque data (STP, non-cleared) | **Yes, for plaque volume fraction and plaque volume per region** | Per-region plaque **counts** are not in the released grids. rTg4510 on its own has **no plaque data**. |
| Zenodo CellSeg3D mesoSPIM GT (cleared, light-sheet) | **Yes** | No train/test split is shipped. Voxel size is not in the files (I inferred it from the upstream IDR record). One label count disagrees with the paper. |

Neither dataset blocks the project. Four decisions need your OK; see the bottom of this file.

---

## 1. Allen: Mouse Mesoscale Connectivity in Aging and Alzheimer's Disease

### What the files contain

- **Data Manifest (xlsx):** 332,241 rows across 607 image series. Of these, 307,012 rows are raw `Jpeg2000Image` section files, and the rest are per-series grid volumes and deformation fields. Download links point to `api.brain-map.org/api/v2/well_known_file_download/<id>`.
  - Series 475882459 accounts for 24,577 rows. A search-engine summary of the portal page says the "MouseAlz…" rows for this series are wrong and should be replaced by the ADDENDUM. I did **not** find that sentence in the page text I downloaded, so treat it as *unverified*. It doesn't affect us, because we only use ADDENDUM S3 grid files.
- **Data Manifest ADDENDUM (csv):** 27,315 rows covering 606 series. Every row is a `grid/*.nrrd` file on S3, and the total is about 260 GB, mostly 10 µm grids.
  - There are 45 file types, each at 10, 25 and 100 µm: axon projection density/energy, injection density/fraction/energy, data masks, dystrophic-neurite grids, and **plaque** grids (`grid/plaque/{projection_density,data_mask,injection_density,injection_fraction}_{10,25,100}.nrrd`).
  - Only **363 of 607** plaque rows have an actual file. The other 244 rows have `is_file=False`.
- **Experiment Details (xlsx):** 610 rows × 59 columns, one row per brain. Columns include line, genotype, sex, age at injection (days), age group, injection site, `image_series_id`, and QC flags for axons, structures and plaques. Plaque QC: 272 Pass, 56 Fail, 282 blank (wild-type and non-amyloid lines). Methoxy-X04 dose: "3.3 mg/kg 24 hours before perfusion", 270 rows.
- **Data Summary (xlsx):** experiment counts per injected source region and line. Not needed for plaques.

### Grid format (checked on one probe brain, series 519736193)

- The files are gzip NRRD with 25 µm voxel spacing. The 25 µm grid is 528 × 320 × 456 (the standard CCFv3 25 µm shape) in float64; the 100 µm grid is float32.
- In `plaque/projection_density_25`, values range from 0 to 0.65, with 22,076 non-zero voxels in this brain. That fits *the fraction of each voxel's volume covered by Allen-detected plaque*, the standard Allen connectivity-grid definition. **This is my interpretation and not yet confirmed by Allen documentation.**
  - Under it, plaque volume per region = Σ(density × voxel volume), and plaque volume fraction = that sum ÷ valid region volume.
- `plaque/data_mask_25` is mostly 0 or 1 and marks valid imaged tissue. I'll use it to exclude voxels with no data.
- `plaque/injection_fraction_25` is non-zero (43,027 voxels), and `plaque/injection_density_25` is all zeros. **I don't know what the plaque "injection" grids mean**, so I won't use them. Item for you to double-check.
- **No per-region plaque count files exist** in the manifest or ADDENDUM. The Allen API returned no structure-unionize rows for this series.
  - Whitesell 2018 reports plaque counts, but I couldn't read that paper's Methods: PMC served a CAPTCHA, and the web fetcher couldn't reach it. Its count definition is *unverified*.
  - **Proposal:** report plaque volume fraction and plaque volume as the primary metrics. Optionally, report an *approximate* plaque object count from 3D connected components on the 10 µm grid, clearly labelled as an approximation rather than Allen's count.

### Raw images (for the optional "own detection" step)

- 140 coronal sections per brain at 100 µm spacing. Each section is 0.35 µm/px, about 40,000 × 30,000 px, 3 channels, 16-bit (from the Allen API, `SectionDataSet` 519736193).
- 560 JP2 files per brain. The one I measured was **468,565,219 bytes**. If they're all similar, that's about **260 GB per brain**. Never downloading full brains.
- The Allen image service, which would normally serve crops and downsampled images, returns only a 1.3 KB placeholder GIF for this series. **No cheap crop API.**
- HTTP byte-range requests do work on the JP2 files. So the minimum unit for own-detection is one whole ~470 MB JP2 per section. I also don't yet know which of the 4 files per section holds the methoxy-X04 channel.

### Brains per line (plaque QC = Pass, and a plaque 25 µm grid exists)

| Line | n (all ages) | Age groups available | Sex at 12–15 mo |
|---|---|---|---|
| APP/PS1 (pure line) | 169 | 4, 6, 9, 12–15, 18, 24 mo | 8 F / 118 M |
| hAPP-J20 | 35 | 4, 6, 9, 12–15, 18, 24 mo | 5 F / 13 M |
| Tg2576 | 11 | 9, 12–15, 18 mo | 5 F / 0 M |
| APP/PS1 × rTg4510 | 9 | 6, 9, 12–15 mo | 2 F / 3 M |
| **rTg4510 alone** | **0** | — | plaque QC blank: tau model, no amyloid plaques |
| APP/PS1 × Cre lines | 36 | mostly 12–15 mo | — (excluded: genetic background differs) |

The Tg2576 brains in this dataset are all female, so sex would confound any cross-line comparison unless I restrict every line to females.

### Proposed subset: 11 brains, 134.2 MB total

Inclusion rules: female, age group 12–15 mo, plaque QC = Pass, plain transgenic genotype (no Cre or GCaMP), days post-injection > 0. One Tg2576 brain lists −11 days post-injection, which looks like a data-entry error, so it's excluded. Within each line I picked the brains closest to 369 days old. All 22 file URLs returned HTTP 200.

| Line | image_series_id | Age (days) | AAV injection site |
|---|---|---|---|
| APP/PS1 | 505271446, 937592295, 687260497 | 370, 361, 396 | ACA, VISpor, ENTm |
| hAPP-J20 | 649481611, 649182282, 1039927088 | 370, 372, 373 | ACA, ENTm, ACAv |
| Tg2576 | 613914647, 614434909, 657043416 | 369, 369, 369 | ORBm, ORBm, ACA |
| APP/PS1 × rTg4510 | 864038682, 701806685 | 365, 355 | ENTm, RSPv |

- Files per brain: `plaque/projection_density_25.nrrd` and `plaque/data_mask_25.nrrd`. That's 22 files, **134.2 MB** (3.2–25 MB per brain). Full list: `config/allen_subset_files_proposed.csv`.
- Optional extra: 10 µm plaque density for approximate object counts. 11 files, **613.7 MB**.
- The age comparison uses a single age (~12 months) only. Other ages could be added later, a few MB per brain.

### Risks (Allen)

1. **Small n.** 2–3 brains per line supports a descriptive comparison only, with no inferential statistics. I'll state n everywhere.
2. **Reference output, not ground truth.** Allen's plaque detections are automated. Whitesell 2018 reports that methoxy-X04 *underestimates* plaque density compared with antibody (6E10) labelling, with a larger underestimate in hAPP-J20. This comes from a search summary of the paper, *unverified in full text*. Cross-line differences partly reflect labelling and detection, not only pathology.
3. **AAV tracer injections.** Every brain also received an EGFP AAV injection at varying sites. The injection site could locally affect plaque detection. I'll flag the injection region in outputs.
4. **Edge false positives.** A search summary of the paper says the automated detection produces false positives at bright tissue edges. I'll check for this visually in Part 1.
5. **Terms.** The data are licensed for noncommercial use only, with citation required. A public GitHub portfolio is fine. Raw data won't be redistributed; only derived tables and figures, with citation.

---

## 2. Zenodo: CellSeg3D mesoSPIM ground truth (record 11095111)

### Contents (zip verified: MD5 matches Zenodo; 221.2 MB uncompressed)

| Volume | Shape (axis0, axis1, axis2) | Image dtype / range | Labelled objects (unique IDs) | Paper Table 2 count |
|---|---|---|---|---|
| c1 (somatosensory) | 199 × 106 × 147 | uint16, 210–3786 | 343 | 343 ✓ |
| c2 | 299 × 78 × 111 | uint16, 195–2700 | 365 | 365 ✓ |
| c3 | 299 × 105 × 147 | uint16, 237–2830 | 631 | 631 ✓ |
| c4 | 249 × 93 × 114 | uint16, 210–3786 | 396 | 396 ✓ |
| c5 | 249 × 86 × 94 | uint16, 222–2824 | 347 | 347 ✓ |
| visual (V1, has artifacts) | 329 × 127 × 214 | uint16, 117–2691 | **550** | **485 ✗** |
| **Total** | | | **2,632** | 2,567 (Table 2 sum); the paper text says "2632" |

- **Format:** single-page-series TIFFs (`c*image.tif`, `visual.tif`) and int64 instance-label TIFFs (`labels/*_new_label.tif`). The labels are true instance IDs: touching cells share a connected component but keep distinct IDs. Almost no IDs are split into fragments (0–1 per volume).
- **"Stats" mismatch:** the 11.0 GB figure on the Zenodo page isn't the dataset's size. Zenodo's record stats show 448 downloads, and 448 × 30.6 MB ≈ 13.7 GB, so the "11.0 GB" was almost certainly Zenodo's cumulative *download data volume* at the time you looked. The dataset itself is 30.6 MB zipped.
- **Voxel size:** the TIFF tags carry none (resolution 1/1, no unit). The paper says only "mesoSPIM … zoom of 0.63X". The upstream IDR record for this exact sample (idr0066, `ExpC_TPH2_whole_brain`) gives **X = Y = 10.52 µm and Z = 5.0 µm**.
  - Ground-truth cells are about 6× more elongated along axis 0 than along axes 1 and 2. Median per-axis SD is 5.72 / 0.92 / 0.96 voxels.
  - So axis 0 is Z, and the voxel size is (Z, Y, X) = (5.0, 10.52, 10.52) µm. **This is inferred, not stated in the dataset.** In physical units the cells are still ~3× longer in Z, consistent with the axial blur of a low-magnification light-sheet.
  - A caveat on the paper's 5.26 × 5.26 × 5 µm figure: it belongs to a *different* c-FOS brain used to pretrain WNet3D, not to this ground truth.
- **Splits:** none are shipped. The paper trained on 64-voxel cubes cut from the training volumes and evaluated on held-out whole volumes. Its "first subset" trains on all five somatosensory volumes and holds out `visual`. It describes "3 held-out images" overall, but the text I read doesn't name the other two.
- **Modality:** CLARITY-cleared (aqueous) tissue, mesoSPIM light-sheet.

### Risks (Zenodo)

1. **Objects near the sampling limit.** Cells are about 3–4 voxels across in XY. Small boundary errors will move IoU a lot, so I'll report F1 across IoU thresholds 0.1–0.9, as the paper does, not at a single threshold.
2. **Label-count mismatch in `visual`** (550 vs 485). Possibly an updated label file, or extra partial cells at the borders. I'll report `visual` separately and never mix it into the main held-out score.
3. **Artifacts in `visual`.** The paper cropped out artifact regions before evaluating. I'll report `visual` both with and without such a crop and describe the crop explicitly.
4. **"Nuclei" vs cells.** Zenodo calls the objects "nuclei". The paper describes TPH2-tdTomato-labelled neurons, and tdTomato is normally cytoplasmic. I'll call them "labelled cells (annotated as nuclei by the dataset authors)".
5. **Tiny data.** 2,082 cells in the somatosensory volumes. That's enough for StarDist-3D fine-tuning on CPU, but the variance across splits will be real.

---

## Decisions I need from you

1. **Allen subset.** Approve the 11 female brains at ~12 months (134.2 MB). That means swapping your planned "rTg4510" line for **APP/PS1 × rTg4510**, because rTg4510 alone has no plaques.
2. **Plaque counts.** (a) Report volume fraction and volume only; or (b) also add *approximate* object counts from the 10 µm grids, labelled as such (+613.7 MB). I recommend **(b)**.
3. **Optional own detection on raw STP images.** Each section is one ~470 MB JP2 (no crop API). I propose **1 section from each of 3 brains, about 1.4 GB**, decoded at reduced resolution, and compared against Allen's detections as a reference. Or skip it.
4. **Zenodo split.** I recommend **leave-one-volume-out over c1–c5** (5 folds, train on 4 volumes, test on 1) for both baseline and learned model, plus `visual` as a separate out-of-region stress test. The simpler alternative is a single split: train c1–c3, validate c4, test c5 + visual.
