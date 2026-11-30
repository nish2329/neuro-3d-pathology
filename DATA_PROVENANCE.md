# Data provenance

Every dataset used by this project is public. Nothing here is lab or private data.
Raw data are **not** committed; download scripts fetch them into `data/` (gitignored) and verify checksums.

Accessed: 2026-11-30.

---

## 1. Allen Institute — Mouse Mesoscale Connectivity in Aging and Alzheimer's Disease

| Field | Value |
|---|---|
| Dataset page | https://brain-map.org/our-research/connectivity/mouse-mesoscale-connectivity-in-aging-and-alzheimers-disease (older URL: https://portal.brain-map.org/connectivity/mouse-aging-and-alzheimers) |
| Modality | Serial two-photon (STP) tomography of **non-cleared**, fixed whole mouse brains. Plaques labelled in vivo with methoxy-X04 (3.3 mg/kg, 24 h before perfusion, per Experiment Details). Not cleared tissue, not light-sheet. |
| Registration | Allen CCFv3; gridded volumes at 10, 25, 100 µm |
| Terms | Allen Institute Terms of Use, https://alleninstitute.org/legal/terms-of-use — summary quoted from the page: *"Your use of Content must be noncommercial: Your use of the Content, including creation of derivative works of the services, data, and tools, must be for research or other noncommercial purposes unless it is otherwise stated in these Terms or agreed to in writing by the Allen Institute."* Content must be cited per the Citation Policy, https://alleninstitute.org/legal/citation-policy |
| License | No open (CC) license; Allen Terms of Use apply. Raw files are not redistributed in this repository. |

### Files used

| File | URL | SHA-256 |
|---|---|---|
| Data Manifest (xlsx, 332,241 rows) | https://allen-brain-map-cms-802451596237-us-west-2.s3.amazonaws.com/legacy%20files/20210325_mouse_alzheimers_file_manifest.xlsx | `7774ad9172e65d9cd1f89c083585673a491755e91eee832e9cd0a228ce30e7bd` |
| Data Manifest ADDENDUM (csv, 27,315 rows; S3 grid files) | https://allen-mesoscale-connectivity.s3.us-west-2.amazonaws.com/mouse_ad_connectivity/s3_file_manifest.csv | `00c50f2d6b25f8c2bd16686fa650d880659ecae997695d464c80a151aa22e726` |
| Data Summary (xlsx) | https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68efceef3dd147bad08540c0_dataset_summary.xlsx | `a395329c4d5ef82209a97ebe3eb227541bb669f5cf2a6010db2c41d94dc27573` |
| Experiment Details (xlsx, 610 rows × 59 cols) | https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/68efceef8dba9536e38ef595_experiment_details.xlsx | `3ab7002f77aff4fd11ffc3447ea2114c12c929a9e1cc60b9cab1354daa3f2106` |
| Per-brain plaque grids (NRRD) | `https://allen-mesoscale-connectivity.s3.us-west-2.amazonaws.com/mouse_ad_connectivity/image_series_<id>/grid/plaque/{projection_density,data_mask}_25.nrrd` | sizes listed in `config/allen_subset_files_proposed.csv`; S3 publishes no checksums, so SHA-256 is recorded at first download |

### Required citations

- Whitesell JD, et al. (2019). Whole brain imaging reveals distinct spatial patterns of amyloid beta deposition in three mouse models of Alzheimer's disease. *J Comp Neurol* 527(13). https://doi.org/10.1002/cne.24555 (PMC8026112; online 2018)
- Whitesell JD, et al. (2021). *Neuron*. https://doi.org/10.1016/j.neuron.2020.11.011 — **title and author list not yet verified** (PMC/doi pages were blocked from this environment); fill in from the DOI before publishing.
- Dataset citation per Allen Citation Policy, e.g. "Allen Institute for Brain Science. Mouse Mesoscale Connectivity in Aging and Alzheimer's Disease [dataset]. Available from brain-map.org." — **check the exact wording on the Citation Policy page.**

---

## 2. CellSeg3D mesoSPIM 3D ground-truth dataset (Zenodo)

| Field | Value |
|---|---|
| Record | https://zenodo.org/records/11095111 — "3D ground truth annotations of cleared whole mouse brain nuclei imaged with a mesoSPIM system", v1, 2024-04-30 |
| DOI | 10.5281/zenodo.11095111 |
| License | CC-BY-4.0 |
| File | `DATASET_WITH_GT.zip`, 30,597,955 bytes, MD5 `fbcaf6d4e65b99eac7caa082f6798542` (matches Zenodo; verified), SHA-256 `6d8e8d778e479000161fdfea70201a6ded95b3958a703f69def63e69bbddf9d6` |
| Download | https://zenodo.org/api/records/11095111/files/DATASET_WITH_GT.zip/content |
| Modality | CLARITY-cleared (aqueous, hydrogel-based) whole mouse brain, TPH2-tdTomato, mesoSPIM light-sheet, 0.63× zoom, 561 nm excitation (paper Methods) |
| Data card | Achard C, Kousi T, Frey M, Vidal M, Paychère Y, Hofmann C, Iqbal A, Hausmann SB, Pagès S, Mathis MW (2025). CellSeg3D, Self-supervised 3D cell segmentation for fluorescence microscopy. *eLife* 13:RP99848. https://doi.org/10.7554/eLife.99848 (PMC12187128) — "Dataset Card" section. (Citation taken from the article's citation metadata.) |

### Upstream raw source (the crops were cut from this volume)

| Field | Value |
|---|---|
| IDR study | idr0066-voigt-mesospim, experiment C, image `ExpC_TPH2_whole_brain.tif` (IDR image 8343612), https://idr.openmicroscopy.org/webclient/?show=project-853 |
| Data DOI | 10.17867/10000127c |
| License | CC BY 4.0 |
| Physical size (IDR metadata) | X = Y = 10.520 µm, Z = 5.0 µm; 2056 × 2227 × 2107 voxels |
| Citation | Voigt FF, et al. (2019). The mesoSPIM initiative: open-source light-sheet microscopes for imaging cleared tissue. *Nat Methods* 16, 1105–1108. https://doi.org/10.1038/s41592-019-0554-0 |

---

## 3. BrainGlobe Allen mouse atlas (planned, Part 1)

| Field | Value |
|---|---|
| Atlas | `allen_mouse_25um` via `brainglobe-atlasapi` (hosted at gin.g-node.org/brainglobe/atlases — host reachable, not yet downloaded) |
| Underlying data | Allen Mouse Brain CCFv3 (Wang et al. 2020, *Cell* 181:936, https://doi.org/10.1016/j.cell.2020.04.007); Allen Terms of Use apply |
| Citation | Claudi F, et al. (2020). BrainGlobe Atlas API. *JOSS* 5(54), 2668. https://doi.org/10.21105/joss.02668 |
