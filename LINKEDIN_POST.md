# LinkedIn post (draft)

Every number below comes from `results/` in the repository. Check before posting.

---

I built an open, reproducible pipeline for mapping neurodegeneration pathology in 3D
mouse brain data, using only public datasets, on a 4-core CPU with no GPU.

**Part 1: where amyloid plaques sit, region by region.** I took the Allen Institute's
public serial two-photon data (non-cleared brains, plaques labelled with methoxy-X04)
for 11 female mice at about 12 months, across four Alzheimer's-model lines, and
summarised the automated plaque detections over 315 atlas regions in CCFv3.

- Brain-wide plaque volume fraction ranged from 0.014 % (Tg2576) to 0.488 % (APP/PS1).
  The brains within each line clustered tightly.
- In hAPP-J20, the highest-burden regions that were consistent across brains were
  hippocampal (CA2, dentate gyrus, CA1).
- Quality control mattered. Edge and ventricle artifacts in the automated detections
  were enough to put brainstem nuclei at the top of one line's ranking until I excluded
  a 50 µm edge band and required regions to agree across brains.
- I also wrote my own plaque detector and compared it with the reference detections on
  raw sections, with object-level F1 between 0.61 and 0.76. That is agreement with a
  reference, not accuracy.

**Part 2: 3D cell segmentation in cleared tissue.** On a public CLARITY-cleared,
light-sheet dataset with human 3D annotations, I compared a classical pipeline (LoG
seeds plus watershed) with StarDist-3D. I used leave-one-volume-out validation, so
the test volume was never used for training or tuning.

- At IoU 0.5, StarDist-3D reached F1 0.85 against 0.70 for the classical method, and
  it scored higher on all 5 held-out volumes.
- On a harder visual-cortex volume both methods dropped, to F1 0.61 and 0.56.
- Above IoU 0.6 both methods collapse, because the cells are only 3 to 4 voxels wide.

Small n (2 to 3 brains per line), so all of this is descriptive. Everything is in the
repo: code, provenance, checksums, tests and a full write-up of the limitations.

[link to repo]

#neuroscience #bioimageanalysis #python #alzheimers #opensource
