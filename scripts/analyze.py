#!/usr/bin/env python3
"""Analyze experiment results to identify failure patterns.

Reads an experiment result CSV and produces a failure analysis report,
highlighting common error patterns to guide prompt improvement.

Usage:
    python scripts/analyze.py --results experiments/20240101-120000-baseline_v1.csv
    python scripts/analyze.py --results experiments/baseline.csv --score-col labels_score
    python scripts/analyze.py --help
"""

import argparse
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def analyze_results(results_path: str, score_columns: list) -> None:
    """Analyze experiment results and print failure report.

    Args:
        results_path: Path to experiment result CSV.
        score_columns: Score column names to analyze.
    """
    df = pd.read_csv(results_path)
    total = len(df)

    print(f"\n{'=' * 60}")
    print(f"FAILURE ANALYSIS: {os.path.basename(results_path)}")
    print(f"Total samples: {total}")
    print(f"{'=' * 60}")

    for col in score_columns:
        if col not in df.columns:
            logger.warning("Score column '%s' not found in results", col)
            continue

        failures = df[df[col] != "correct"]
        correct = total - len(failures)

        print(f"\n--- {col} ---")
        print(f"  Accuracy: {correct}/{total} ({correct/max(1,total):.1%})")
        print(f"  Failures: {len(failures)}/{total}")

        if len(failures) == 0:
            print("  No failures found.")
            continue

        # Show failure details
        reason_col = col.replace("_score", "_reason")
        if reason_col not in df.columns:
            reason_col = "reason"

        print(f"\n  Failed samples:")
        for _, row in failures.iterrows():
            sample_id = row.get("id", "?")
            text = str(row.get("text", ""))[:80]
            reason = str(row.get(reason_col, "N/A"))[:100] if reason_col in df.columns else "N/A"
            print(f"    [{sample_id}] {text}...")
            print(f"         Reason: {reason}")

        # Reason distribution
        if reason_col in df.columns:
            print(f"\n  Failure reason patterns:")
            reasons = failures[reason_col].value_counts().head(5)
            for reason, count in reasons.items():
                print(f"    ({count}x) {str(reason)[:80]}")

    print(f"\n{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--results", type=str, required=True,
        help="Path to experiment results CSV",
    )
    parser.add_argument(
        "--score-cols", nargs="+", default=None,
        help="Score columns to analyze (auto-detected if not specified)",
    )
    args = parser.parse_args()

    if not os.path.exists(args.results):
        logger.error("Results file not found: %s", args.results)
        sys.exit(1)

    # Auto-detect score columns
    if args.score_cols is None:
        df = pd.read_csv(args.results, nrows=1)
        score_cols = [c for c in df.columns if c.endswith("_score") or c == "score"]
        if not score_cols:
            logger.error("No score columns found. Specify with --score-cols")
            sys.exit(1)
    else:
        score_cols = args.score_cols

    analyze_results(args.results, score_cols)


if __name__ == "__main__":
    main()
