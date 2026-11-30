"""Part 2 entrypoint: cleared-tissue 3D cell segmentation (Zenodo 11095111).

Usage:
    python scripts/run_part2.py                 # full leave-one-volume-out run
    python scripts/run_part2.py --quick         # tiny demo (1 fold, 2 epochs) -> results/demo/part2
    python scripts/run_part2.py --folds c1 c2   # subset of folds
"""

from __future__ import annotations

import argparse
import copy
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from neuro3d import part2  # noqa: E402
from neuro3d.utils import load_config, setup_logging  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--quick", action="store_true", help="fast demo settings (not reported)")
    ap.add_argument("--folds", nargs="*", default=None)
    args = ap.parse_args()

    setup_logging()
    cfg = load_config(args.config)
    folds = args.folds
    if args.quick:
        cfg = copy.deepcopy(cfg)
        cfg["stardist"].update(epochs=2, steps_per_epoch=5)
        folds = folds or [cfg["zenodo"]["volumes"][-1]]
    summary = part2.run(cfg, quick=args.quick, folds=folds)
    if not summary.empty:
        print(summary[summary.threshold.isin([0.1, 0.5])].to_string(index=False))


if __name__ == "__main__":
    main()
