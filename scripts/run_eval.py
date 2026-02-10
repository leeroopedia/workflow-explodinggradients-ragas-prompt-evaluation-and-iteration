#!/usr/bin/env python3
"""Run a prompt evaluation experiment.

Evaluates an LLM prompt against a labeled dataset and scores results
using configured metrics. Supports both simple classification and
structured JSON output evaluation.

Usage:
    python scripts/run_eval.py --prompt prompts/support_triage_v1.txt \
                               --dataset datasets/support_triage.csv \
                               --name baseline_v1

    python scripts/run_eval.py --help
"""

import argparse
import asyncio
import datetime
import json
import logging
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from ragas import Dataset, experiment
from ragas.metrics import MetricResult, discrete_metric

from src.prompts.runner import PromptRunner

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


# --- Metrics ---

@discrete_metric(name="labels_exact_match", allowed_values=["correct", "incorrect"])
def labels_exact_match(prediction: str, expected_labels: str) -> MetricResult:
    """Check if predicted labels match expected labels (order-independent)."""
    try:
        parsed = json.loads(prediction)
        predicted_set = set(parsed.get("labels", []))
        expected_set = set(expected_labels.split(";")) if expected_labels else set()
        if predicted_set == expected_set:
            return MetricResult(
                value="correct",
                reason=f"Correctly predicted labels: {sorted(predicted_set)}",
            )
        return MetricResult(
            value="incorrect",
            reason=f"Expected: {sorted(expected_set)}; Got: {sorted(predicted_set)}",
        )
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return MetricResult(value="incorrect", reason=f"Parse error: {e}")


@discrete_metric(name="priority_accuracy", allowed_values=["correct", "incorrect"])
def priority_accuracy(prediction: str, expected_priority: str) -> MetricResult:
    """Check if predicted priority matches expected priority."""
    try:
        parsed = json.loads(prediction)
        predicted = parsed.get("priority")
        if predicted == expected_priority:
            return MetricResult(
                value="correct",
                reason=f"Correctly predicted priority: {expected_priority}",
            )
        return MetricResult(
            value="incorrect",
            reason=f"Expected: {expected_priority}; Got: {predicted}",
        )
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return MetricResult(value="incorrect", reason=f"Parse error: {e}")


@discrete_metric(name="exact_match", allowed_values=["correct", "incorrect"])
def exact_match(prediction: str, expected: str) -> MetricResult:
    """Simple exact match metric for single-value classification."""
    if prediction.strip().lower() == expected.strip().lower():
        return MetricResult(value="correct", reason="Exact match")
    return MetricResult(
        value="incorrect",
        reason=f"Expected '{expected}', got '{prediction}'",
    )


# --- Experiment ---

def build_experiment_fn(runner: PromptRunner, metric_names: list):
    """Build the experiment function based on configured metrics."""

    @experiment()
    async def eval_experiment(row, prompt_file: str, experiment_name: str):
        user_text = row.get("text", "")
        response = await runner.run(user_input=user_text, prompt_file=prompt_file)

        result = {
            "id": row.get("id", ""),
            "text": user_text,
            "response": response,
            "experiment_name": experiment_name,
        }

        # Apply metrics based on available columns
        if "labels" in row and "labels_exact_match" in metric_names:
            score = labels_exact_match.score(
                prediction=response, expected_labels=row["labels"]
            )
            result["expected_labels"] = row["labels"]
            result["labels_score"] = score.value
            result["labels_reason"] = score.reason

        if "priority" in row and "priority_accuracy" in metric_names:
            score = priority_accuracy.score(
                prediction=response, expected_priority=row["priority"]
            )
            result["expected_priority"] = row["priority"]
            result["priority_score"] = score.value
            result["priority_reason"] = score.reason

        if "label" in row and "exact_match" in metric_names:
            score = exact_match.score(prediction=response, expected=row["label"])
            result["expected"] = row["label"]
            result["score"] = score.value
            result["reason"] = score.reason

        return result

    return eval_experiment


def load_dataset(csv_path: str) -> Dataset:
    """Load evaluation dataset from CSV."""
    df = pd.read_csv(csv_path)
    logger.info("Loaded %d rows from %s", len(df), csv_path)

    dataset = Dataset(name="eval_dataset", backend="local/csv", root_dir=".")
    for _, row in df.iterrows():
        dataset.append(row.to_dict())
    dataset.save()
    return dataset


def detect_metrics(csv_path: str) -> list:
    """Auto-detect which metrics to use based on dataset columns."""
    df = pd.read_csv(csv_path, nrows=1)
    metrics = []
    if "labels" in df.columns:
        metrics.append("labels_exact_match")
    if "priority" in df.columns:
        metrics.append("priority_accuracy")
    if "label" in df.columns:
        metrics.append("exact_match")
    if not metrics:
        logger.warning("No recognized label columns found. Using exact_match as default.")
        metrics.append("exact_match")
    return metrics


async def run(args: argparse.Namespace) -> None:
    """Execute the evaluation experiment."""
    if "OPENAI_API_KEY" not in os.environ:
        logger.error("OPENAI_API_KEY environment variable is required")
        sys.exit(1)

    # Detect response format from prompt content
    prompt_text = open(args.prompt).read()
    response_format = None
    if "json" in prompt_text.lower():
        response_format = {"type": "json_object"}
        logger.info("Detected JSON output format in prompt")

    runner = PromptRunner(
        model=args.model,
        response_format=response_format,
    )

    dataset = load_dataset(args.dataset)
    metric_names = detect_metrics(args.dataset)
    logger.info("Using metrics: %s", metric_names)

    experiment_fn = build_experiment_fn(runner, metric_names)

    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    prompt_label = os.path.splitext(os.path.basename(args.prompt))[0]
    name = args.name or prompt_label

    os.makedirs(args.output_dir, exist_ok=True)

    logger.info("Starting experiment '%s'...", name)
    results = await experiment_fn.arun(
        dataset,
        name=f"{run_id}-{name}",
        prompt_file=args.prompt,
        experiment_name=name,
    )

    logger.info("Experiment '%s' completed: %d results", name, len(results))

    # Print accuracy summary
    print(f"\n{'=' * 50}")
    print(f"RESULTS: {name}")
    print(f"{'=' * 50}")

    for metric_name in metric_names:
        col = {
            "labels_exact_match": "labels_score",
            "priority_accuracy": "priority_score",
            "exact_match": "score",
        }.get(metric_name, "score")

        correct = sum(1 for r in results if r.get(col) == "correct")
        total = len(results)
        print(f"  {metric_name}: {correct}/{total} ({correct/max(1,total):.1%})")

    print(f"{'=' * 50}\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--prompt", type=str, required=True,
        help="Path to the prompt template file",
    )
    parser.add_argument(
        "--dataset", type=str, required=True,
        help="Path to the evaluation dataset CSV",
    )
    parser.add_argument(
        "--name", type=str, default=None,
        help="Experiment name (defaults to prompt filename)",
    )
    parser.add_argument(
        "--model", type=str, default="gpt-4o",
        help="LLM model to use (default: gpt-4o)",
    )
    parser.add_argument(
        "--output-dir", type=str, default="experiments",
        help="Directory for experiment results (default: experiments)",
    )
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
