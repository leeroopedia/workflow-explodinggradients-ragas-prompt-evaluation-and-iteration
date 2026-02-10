#!/usr/bin/env python3
"""Compare results from multiple prompt evaluation experiments.

Loads experiment result CSVs, aligns them by sample ID, and produces
a side-by-side comparison table with accuracy summaries.

Usage:
    python scripts/compare.py --inputs experiments/baseline.csv experiments/improved.csv
    python scripts/compare.py --inputs experiments/baseline.csv experiments/improved.csv \
                              --output comparison_report.csv
    python scripts/compare.py --help
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.experiment.comparison import compare_experiments

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--inputs", nargs="+", required=True,
        help="Experiment result CSV files to compare (minimum 2)",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output CSV path (auto-generated if not specified)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="experiments",
        help="Directory for output files (default: experiments)",
    )
    args = parser.parse_args()

    # Validate inputs exist
    for path in args.inputs:
        if not os.path.exists(path):
            logger.error("Input file not found: %s", path)
            sys.exit(1)

    output_path = compare_experiments(
        csv_paths=args.inputs,
        output_path=args.output,
        output_dir=args.output_dir,
    )
    print(f"Comparison saved to: {output_path}")


if __name__ == "__main__":
    main()
