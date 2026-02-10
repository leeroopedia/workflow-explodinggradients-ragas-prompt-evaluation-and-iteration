"""Experiment comparison utilities.

Provides functions to load and compare results from multiple experiment
runs, producing side-by-side comparison tables for A/B analysis.
"""

import datetime
import logging
import os
from typing import Dict, List, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def compare_experiments(
    csv_paths: List[str],
    score_columns: Optional[List[str]] = None,
    output_path: Optional[str] = None,
    output_dir: str = "experiments",
) -> str:
    """Compare multiple experiment result CSVs side-by-side.

    Loads experiment CSVs, aligns rows by 'id' column, and produces
    a combined comparison table with per-experiment scores.

    Args:
        csv_paths: Paths to experiment result CSV files.
        score_columns: Column names to include in comparison.
            Defaults to columns ending in '_score'.
        output_path: Output CSV path. Auto-generated if None.
        output_dir: Directory for auto-generated output files.

    Returns:
        Path to the comparison CSV file.

    Raises:
        ValueError: If fewer than 2 CSV paths provided or CSVs are incompatible.
    """
    if len(csv_paths) < 2:
        raise ValueError("At least two experiment CSVs are required for comparison")

    dataframes = []
    experiment_names = []

    for path in csv_paths:
        df = pd.read_csv(path)
        if "id" not in df.columns:
            raise ValueError(f"Missing 'id' column in {path}")
        if "experiment_name" not in df.columns:
            raise ValueError(f"Missing 'experiment_name' column in {path}")

        exp_name = str(df["experiment_name"].iloc[0])
        experiment_names.append(exp_name)
        dataframes.append(df)
        logger.info("Loaded experiment '%s' from %s (%d rows)", exp_name, path, len(df))

    # Validate ID consistency
    id_sets = [set(df["id"].astype(str)) for df in dataframes]
    base_ids = id_sets[0]
    for i, ids in enumerate(id_sets[1:], 1):
        if ids != base_ids:
            missing = list(base_ids - ids)[:5]
            extra = list(ids - base_ids)[:5]
            raise ValueError(
                f"ID mismatch between experiments. "
                f"Missing in '{experiment_names[i]}': {missing}. "
                f"Extra: {extra}"
            )

    # Detect score columns from first dataframe if not specified
    if score_columns is None:
        score_columns = [c for c in dataframes[0].columns if c.endswith("_score") or c == "score"]

    # Identify canonical columns (shared context)
    skip_cols = {"id", "response", "experiment_name"} | set(score_columns)
    canonical_cols = [
        c for c in dataframes[0].columns
        if c not in skip_cols and not c.endswith("_reason")
    ]

    # Build combined DataFrame
    base_df = dataframes[0]
    combined = base_df[["id"] + canonical_cols].copy()
    combined["id"] = combined["id"].astype(str)

    for df, exp_name in zip(dataframes, experiment_names):
        df = df.copy()
        df["id"] = df["id"].astype(str)
        df = df.set_index("id")

        combined[f"{exp_name}_response"] = combined["id"].map(df["response"])
        for col in score_columns:
            if col in df.columns:
                combined[f"{exp_name}_{col}"] = combined["id"].map(df[col])

    # Sort by id
    combined = combined.sort_values("id").reset_index(drop=True)

    # Determine output path
    os.makedirs(output_dir, exist_ok=True)
    if output_path is None:
        run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = os.path.join(output_dir, f"{run_id}-comparison.csv")
    elif not os.path.isabs(output_path):
        output_path = os.path.join(output_dir, output_path)

    combined.to_csv(output_path, index=False)
    logger.info("Comparison saved to %s", output_path)

    # Print accuracy summary
    _print_summary(dataframes, experiment_names, score_columns)

    return output_path


def _print_summary(
    dataframes: List[pd.DataFrame],
    experiment_names: List[str],
    score_columns: List[str],
) -> None:
    """Print a summary of accuracy across experiments."""
    print("\n" + "=" * 60)
    print("EXPERIMENT COMPARISON SUMMARY")
    print("=" * 60)

    summaries: Dict[str, Dict[str, float]] = {}

    for df, name in zip(dataframes, experiment_names):
        summaries[name] = {}
        for col in score_columns:
            if col in df.columns:
                accuracy = (df[col] == "correct").mean()
                summaries[name][col] = accuracy
                print(f"  {name} | {col}: {accuracy:.1%}")

    # Print deltas if exactly 2 experiments
    if len(experiment_names) == 2:
        base_name, improved_name = experiment_names
        print(f"\n  Improvement ({base_name} -> {improved_name}):")
        for col in score_columns:
            if col in summaries[base_name] and col in summaries[improved_name]:
                delta = summaries[improved_name][col] - summaries[base_name][col]
                arrow = "+" if delta >= 0 else ""
                print(f"    {col}: {arrow}{delta:.1%}")

    print("=" * 60 + "\n")
