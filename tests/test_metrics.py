"""Tests for evaluation metrics."""

import json
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.metrics.classification import (
    exact_match_metric,
    labels_exact_match,
    priority_accuracy,
)


def test_exact_match_correct():
    result = exact_match_metric.score(prediction="positive", expected="positive")
    assert result.value == "correct"


def test_exact_match_incorrect():
    result = exact_match_metric.score(prediction="positive", expected="negative")
    assert result.value == "incorrect"


def test_exact_match_case_insensitive():
    result = exact_match_metric.score(prediction="Positive", expected="positive")
    assert result.value == "correct"


def test_labels_exact_match_correct():
    prediction = json.dumps({"labels": ["Billing", "RefundCancel"]})
    result = labels_exact_match.score(
        prediction=prediction, expected_labels="Billing;RefundCancel"
    )
    assert result.value == "correct"


def test_labels_exact_match_order_independent():
    prediction = json.dumps({"labels": ["RefundCancel", "Billing"]})
    result = labels_exact_match.score(
        prediction=prediction, expected_labels="Billing;RefundCancel"
    )
    assert result.value == "correct"


def test_labels_exact_match_incorrect():
    prediction = json.dumps({"labels": ["Billing"]})
    result = labels_exact_match.score(
        prediction=prediction, expected_labels="Billing;RefundCancel"
    )
    assert result.value == "incorrect"


def test_labels_exact_match_invalid_json():
    result = labels_exact_match.score(
        prediction="not json", expected_labels="Billing"
    )
    assert result.value == "incorrect"


def test_priority_accuracy_correct():
    prediction = json.dumps({"labels": ["Billing"], "priority": "P1"})
    result = priority_accuracy.score(
        prediction=prediction, expected_priority="P1"
    )
    assert result.value == "correct"


def test_priority_accuracy_incorrect():
    prediction = json.dumps({"labels": ["Billing"], "priority": "P0"})
    result = priority_accuracy.score(
        prediction=prediction, expected_priority="P1"
    )
    assert result.value == "incorrect"
