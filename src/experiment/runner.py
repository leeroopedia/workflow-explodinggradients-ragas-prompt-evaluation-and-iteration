"""Experiment runner for prompt evaluation.

Wraps the Ragas @experiment decorator with standard patterns for prompt
evaluation workflows, including metric scoring and result collection.
"""

import datetime
import json
import logging
import os
from typing import Any, Callable, Dict, List, Optional

from ragas import Dataset, experiment
from ragas.metrics import MetricResult

from src.prompts.runner import PromptRunner

logger = logging.getLogger(__name__)


async def run_experiment(
    dataset: Dataset,
    prompt_runner: PromptRunner,
    metrics: List[Any],
    prompt_file: str,
    experiment_name: Optional[str] = None,
    user_input_field: str = "text",
    output_dir: str = "experiments",
) -> Any:
    """Run a prompt evaluation experiment.

    Processes each row of the dataset through the prompt and scores
    the result with the provided metrics.

    Args:
        dataset: Ragas Dataset with evaluation samples.
        prompt_runner: Configured PromptRunner instance.
        metrics: List of metric instances with .score() methods.
        prompt_file: Path to the prompt template file.
        experiment_name: Name for this experiment run.
        user_input_field: Column name for the input text in each row.
        output_dir: Directory to save experiment results.

    Returns:
        The completed Ragas Experiment instance.
    """
    os.makedirs(output_dir, exist_ok=True)
    run_id = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    prompt_label = os.path.splitext(os.path.basename(prompt_file))[0]
    name = experiment_name or prompt_label

    @experiment()
    async def _eval_experiment(row, **kwargs):
        prompt_file_path = kwargs.get("prompt_file_path", prompt_file)
        exp_name = kwargs.get("exp_name", name)

        # Get LLM response
        user_text = row[user_input_field]
        response = await prompt_runner.run(user_input=user_text, prompt_file=prompt_file_path)

        # Score with all metrics
        result = {
            **row,
            "response": response,
            "experiment_name": exp_name,
        }
        for metric in metrics:
            score = _apply_metric(metric, response, row)
            result[metric.name] = score.value
            result[f"{metric.name}_reason"] = score.reason

        return result

    logger.info("Starting experiment '%s' with %d samples", name, len(dataset))
    results = await _eval_experiment.arun(
        dataset,
        name=f"{run_id}-{name}",
        prompt_file_path=prompt_file,
        exp_name=name,
    )
    logger.info("Experiment '%s' completed: %d results", name, len(results))
    return results


def _apply_metric(metric: Any, response: str, row: Dict[str, Any]) -> MetricResult:
    """Apply a metric to a response, mapping row fields to metric parameters.

    The metric's score() method is called with all row fields plus the
    'prediction' field set to the LLM response.

    Args:
        metric: A metric instance with a .score() method.
        response: The LLM response string.
        row: The dataset row dictionary.

    Returns:
        The MetricResult from the metric.
    """
    kwargs = {"prediction": response}
    kwargs.update(row)
    try:
        return metric.score(**kwargs)
    except TypeError:
        # If metric doesn't accept all kwargs, try with just prediction
        return metric.score(prediction=response)
