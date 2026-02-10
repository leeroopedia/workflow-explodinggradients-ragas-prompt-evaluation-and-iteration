"""Dataset loading utilities for prompt evaluation.

Provides functions to load evaluation datasets from CSV files or
Python dictionaries into Ragas Dataset objects.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from ragas import Dataset

logger = logging.getLogger(__name__)


def load_dataset_from_csv(
    csv_path: str,
    dataset_name: str = "eval_dataset",
    backend: str = "local/csv",
    root_dir: str = ".",
    required_columns: Optional[List[str]] = None,
) -> Dataset:
    """Load an evaluation dataset from a CSV file.

    Args:
        csv_path: Path to the CSV file.
        dataset_name: Name for the Ragas Dataset.
        backend: Storage backend for the dataset.
        root_dir: Root directory for local backends.
        required_columns: Columns that must exist in the CSV.

    Returns:
        A Ragas Dataset instance populated with CSV rows.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        ValueError: If required columns are missing.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    logger.info("Loaded %d rows from %s", len(df), csv_path)

    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns in dataset: {missing}")

    dataset = Dataset(name=dataset_name, backend=backend, root_dir=root_dir)
    for _, row in df.iterrows():
        dataset.append(row.to_dict())

    dataset.save()
    logger.info("Dataset '%s' created with %d samples", dataset_name, len(dataset))
    return dataset


def create_dataset_from_dicts(
    data: List[Dict[str, Any]],
    dataset_name: str = "eval_dataset",
    backend: str = "local/csv",
    root_dir: str = ".",
) -> Dataset:
    """Create a Ragas Dataset from a list of dictionaries.

    Args:
        data: List of row dictionaries.
        dataset_name: Name for the Ragas Dataset.
        backend: Storage backend for the dataset.
        root_dir: Root directory for local backends.

    Returns:
        A Ragas Dataset instance populated with the given data.
    """
    dataset = Dataset(name=dataset_name, backend=backend, root_dir=root_dir)
    for row in data:
        dataset.append(row)

    dataset.save()
    logger.info("Dataset '%s' created with %d samples", dataset_name, len(dataset))
    return dataset
