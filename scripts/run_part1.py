"""Part 1 entrypoint: Allen plaque burden by CCFv3 region (STP, non-cleared tissue).

Usage:
    python scripts/run_part1.py               # volume metrics + approximate counts
    python scripts/run_part1.py --no-counts   # 25 um volume metrics only (134 MB download)
    python scripts/run_part1.py --demo        # 1 brain per line, 25 um only -> results/demo
"""

from __future__ import annotations

import argparse

from neuro3d import allen
from neuro3d.utils import load_config, setup_logging


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--no-counts", action="store_true")
    ap.add_argument("--demo", action="store_true",
                    help="1 brain per line, no counts, output to results/demo/part1")
    args = ap.parse_args()
    setup_logging()
    cfg = load_config(args.config)
    if args.demo:
        cfg["allen"]["max_brains_per_line"] = 1
    res = allen.run(cfg, with_counts=not (args.no_counts or args.demo),
                    tag="demo/part1" if args.demo else "part1")
    cols = ["line", "rank", "acronym", "interior_plaque_volume_fraction_pct_mean",
            "interior_plaque_volume_fraction_pct_min", "interior_plaque_volume_fraction_pct_max",
            "plaque_volume_fraction_pct_mean", "edge_volume_fraction", "n_brains"]
    print(res["ranked"][res["ranked"]["rank"] <= 5][cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
