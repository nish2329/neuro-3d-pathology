# Resume bullets

Numbers are taken from `results/`. Anything that was not measured is marked **[X]**.
Fill it in only after measuring it.

- Built an open, reproducible Python pipeline (uv-locked environment, YAML config,
  fixed seeds, 19 pytest tests on synthetic data, one-command demo). It maps amyloid
  plaque burden across 315 CCFv3 brain regions in 11 public whole-brain mouse datasets
  from 4 Alzheimer's-model lines.
- Validated 3D cell segmentation in cleared-tissue light-sheet data against human 3D
  ground truth (2,632 cells) using leave-one-volume-out evaluation. StarDist-3D reached
  F1 0.85 at IoU 0.5, against 0.70 for a tuned classical LoG + watershed baseline, and
  outperformed it on 5 of 5 held-out volumes.
- Designed image-QC steps (flat-field, destriping, edge-zone exclusion, a cross-brain
  consistency rule, large-component artifact flags). These kept periventricular artifacts
  from dominating regional rankings and flagged 2 of 11 brains for review.
- Implemented my own 2D plaque detector on raw serial two-photon sections. Its
  object-level agreement with the reference automated detections was F1 0.61–0.76 at
  IoU 0.1, with pixel Dice 0.59–0.73.
- Ran the whole pipeline on a 4-core CPU with no GPU, using streamed, sparse processing
  of 10 µm atlas grids instead of loading full volumes. Peak memory: **[X] GB**.
  Laptop runtime: **[X]**.
- Produced publication-style figures, a 3D brainrender visualisation and a 10 s
  rotating-brain animation, with a README whose results table is generated from the
  saved outputs and checked by a test.
