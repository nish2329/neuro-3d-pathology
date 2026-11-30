"""Part 1 entrypoint: Allen plaque burden by CCFv3 region (STP, non-cleared tissue).

Usage:
    python scripts/run_part1.py               # volume metrics + approximate counts
    python scripts/run_part1.py --no-counts   # 25 um volume metrics only (134 MB download)
"""

from __future__ import annotations

import argparse

from neuro3d import allen
from neuro3d.utils import load_config, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-counts", action="store_true")
    args = ap.parse_args()
    setup_logging()
    res = allen.run(load_config(args.config), with_counts=not args.no_counts)
    cols = ["line", "rank", "acronym", "interior_plaque_volume_fraction_pct_mean",
            "interior_plaque_volume_fraction_pct_min", "interior_plaque_volume_fraction_pct_max",
            "plaque_volume_fraction_pct_mean", "edge_volume_fraction", "n_brains"]
    print(res["ranked"][res["ranked"]["rank"] <= 5][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
