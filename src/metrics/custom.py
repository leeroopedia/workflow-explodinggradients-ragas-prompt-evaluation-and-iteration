"""Utilities for creating custom evaluation metrics.

Provides factory functions for building discrete metrics using either
rule-based logic or LLM-as-judge evaluation patterns.
"""

import logging
from typing import Callable, List, Optional

from ragas.metrics import MetricResult, discrete_metric
from ragas.metrics.discrete import DiscreteMetric
from ragas.llms.base import llm_factory

logger = logging.getLogger(__name__)


def create_discrete_metric(
    name: str,
    scoring_fn: Callable[..., MetricResult],
    allowed_values: Optional[List[str]] = None,
):
    """Create a discrete metric from a scoring function.

    Args:
        name: Name of the metric.
        scoring_fn: Function that takes keyword arguments and returns MetricResult.
        allowed_values: Valid output values. Defaults to ["pass", "fail"].

    Returns:
        A decorated metric function with .score() method.
    """
    if allowed_values is None:
        allowed_values = ["pass", "fail"]

    decorator = discrete_metric(name=name, allowed_values=allowed_values)
    return decorator(scoring_fn)


def create_llm_judge_metric(
    name: str,
    prompt_template: str,
    model: str = "gpt-4o",
    provider: str = "openai",
    allowed_values: Optional[List[str]] = None,
) -> DiscreteMetric:
    """Create an LLM-as-judge metric using DiscreteMetric.

    Args:
        name: Name of the metric.
        prompt_template: Prompt template with {placeholder} variables.
        model: LLM model name.
        provider: LLM provider (e.g., "openai").
        allowed_values: Valid output values. Defaults to ["pass", "fail"].

    Returns:
        A DiscreteMetric instance that uses an LLM for scoring.
    """
    if allowed_values is None:
        allowed_values = ["pass", "fail"]

    metric = DiscreteMetric(
        name=name,
        prompt=prompt_template,
        allowed_values=allowed_values,
    )
    logger.info("Created LLM judge metric '%s' with model '%s'", name, model)
    return metric
