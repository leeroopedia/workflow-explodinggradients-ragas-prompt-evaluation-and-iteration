"""Classification metrics for prompt evaluation.

Provides metrics that compare predicted outputs against expected labels,
including exact match for both single-label and multi-label classification.
"""

import json
import logging
from typing import Optional

from ragas.metrics import MetricResult, discrete_metric

logger = logging.getLogger(__name__)


@discrete_metric(name="exact_match", allowed_values=["correct", "incorrect"])
def exact_match_metric(prediction: str, expected: str) -> MetricResult:
    """Check if prediction exactly matches the expected value.

    Args:
        prediction: The model's predicted output.
        expected: The expected/ground-truth value.

    Returns:
        MetricResult with value "correct" or "incorrect".
    """
    if prediction.strip().lower() == expected.strip().lower():
        return MetricResult(value="correct", reason="Exact match")
    return MetricResult(
        value="incorrect",
        reason=f"Expected '{expected}', got '{prediction}'",
    )


@discrete_metric(name="labels_exact_match", allowed_values=["correct", "incorrect"])
def labels_exact_match(prediction: str, expected_labels: str) -> MetricResult:
    """Check if predicted labels match expected labels (order-independent).

    Expects the prediction to be a JSON string with a "labels" key containing
    a list of label strings. Expected labels are semicolon-separated.

    Args:
        prediction: JSON string with {"labels": [...]}.
        expected_labels: Semicolon-separated expected labels.

    Returns:
        MetricResult with value "correct" or "incorrect".
    """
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
        return MetricResult(
            value="incorrect",
            reason=f"Failed to parse labels from response: {e}",
        )


@discrete_metric(name="priority_accuracy", allowed_values=["correct", "incorrect"])
def priority_accuracy(prediction: str, expected_priority: str) -> MetricResult:
    """Check if the predicted priority matches the expected priority.

    Expects the prediction to be a JSON string with a "priority" key.

    Args:
        prediction: JSON string with {"priority": "..."}.
        expected_priority: Expected priority value (e.g., "P0", "P1", "P2").

    Returns:
        MetricResult with value "correct" or "incorrect".
    """
    try:
        parsed = json.loads(prediction)
        predicted_priority = parsed.get("priority")

        if predicted_priority == expected_priority:
            return MetricResult(
                value="correct",
                reason=f"Correctly predicted priority: {expected_priority}",
            )
        return MetricResult(
            value="incorrect",
            reason=f"Expected: {expected_priority}; Got: {predicted_priority}",
        )
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        return MetricResult(
            value="incorrect",
            reason=f"Failed to parse priority from response: {e}",
        )
