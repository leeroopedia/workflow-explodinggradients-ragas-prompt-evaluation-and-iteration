# Prompt Evaluation and Iteration

> Systematically evaluate and improve LLM prompts using experiments, custom metrics, and A/B comparison — powered by [Ragas](https://github.com/explodinggradients/ragas).

## Overview

### What is this?

A structured workflow for measuring how well your LLM prompts perform and iteratively improving them. You define a labeled evaluation dataset and quality metrics, run your prompt through the dataset, analyze failures, revise the prompt, and compare the new version against the baseline — all with tracked, reproducible experiment results.

### Why use this?

Prompt engineering is often done by gut feeling: tweak wording, test a few examples manually, and hope for the best. This workflow replaces guesswork with data. It gives you concrete accuracy numbers, highlights which samples your prompt gets wrong and why, and quantifies whether your changes actually helped.

### When to use this?

- You have an LLM prompt in production (or heading there) and need to know how good it is
- You're migrating between LLM providers and want to verify prompt quality is preserved
- Model updates have degraded your prompt's performance and you need to fix it
- You want to systematically improve a classification, triage, or generation prompt

**Example use cases:**
- Evaluating a customer support ticket triage prompt (labels + priority classification)
- Measuring sentiment classification accuracy across prompt versions
- Comparing zero-shot vs. few-shot prompt strategies with concrete metrics
- Tracking prompt quality over time as models are updated

---

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI API key (or compatible provider)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-explodinggradients-ragas-prompt-evaluation-and-iteration.git
cd workflow-explodinggradients-ragas-prompt-evaluation-and-iteration
pip install -r requirements.txt
```

### Set your API key

```bash
export OPENAI_API_KEY="your-api-key-here"
```

### Run a baseline evaluation

```bash
python scripts/run_eval.py \
    --prompt prompts/support_triage_v1.txt \
    --dataset datasets/support_triage.csv \
    --name baseline_v1
```

### Run the improved prompt

```bash
python scripts/run_eval.py \
    --prompt prompts/support_triage_v2_fewshot.txt \
    --dataset datasets/support_triage.csv \
    --name improved_v2
```

### Compare results

```bash
python scripts/compare.py \
    --inputs experiments/*-baseline_v1.csv experiments/*-improved_v2.csv
```

---

## Project Structure

```
workflow-explodinggradients-ragas-prompt-evaluation-and-iteration/
├── README.md
├── requirements.txt
├── .gitignore
├── config/                        # Configuration files
│   ├── default.yaml               # Default evaluation settings
│   └── support_triage.yaml        # Support triage example config
├── datasets/                      # Evaluation datasets
│   ├── support_triage.csv         # Customer support triage dataset (20 samples)
│   └── sentiment.csv              # Sentiment classification dataset (9 samples)
├── prompts/                       # Prompt template versions
│   ├── sentiment_v1.txt           # Sentiment classification prompt
│   ├── support_triage_v1.txt      # Baseline triage prompt (zero-shot)
│   └── support_triage_v2_fewshot.txt  # Improved triage prompt (few-shot + guidelines)
├── src/                           # Core library code
│   ├── __init__.py
│   ├── data/                      # Dataset loading and management
│   │   ├── __init__.py
│   │   └── loader.py              # CSV and dict-based dataset loaders
│   ├── metrics/                   # Evaluation metrics
│   │   ├── __init__.py
│   │   ├── classification.py      # Exact match, label match, priority accuracy
│   │   └── custom.py              # Metric factory for custom/LLM-judge metrics
│   ├── prompts/                   # Prompt loading and execution
│   │   ├── __init__.py
│   │   ├── loader.py              # Prompt file I/O
│   │   └── runner.py              # LLM API execution (PromptRunner class)
│   └── experiment/                # Experiment orchestration
│       ├── __init__.py
│       ├── runner.py              # Experiment execution with Ragas @experiment
│       └── comparison.py          # Multi-experiment comparison and reporting
├── scripts/                       # CLI entry points
│   ├── run_eval.py                # Run a single prompt evaluation experiment
│   ├── compare.py                 # Compare multiple experiment results
│   └── analyze.py                 # Analyze failures in experiment results
└── tests/                         # Unit tests
    ├── __init__.py
    ├── test_metrics.py            # Metric correctness tests
    └── test_prompts.py            # Prompt loader tests
```

**Why this structure?** This is an evaluation/benchmarking workflow, so the repository is organized around the evaluation pipeline stages: data loading, metric definition, prompt management, and experiment orchestration. Prompt versions live in their own directory for easy versioning and comparison. Scripts provide clear CLI entry points for each stage of the workflow.

---

## Configuration

Configuration files in `config/` define evaluation settings in YAML format.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `llm.model` | LLM model to use for prompt execution | `gpt-4o` |
| `llm.provider` | LLM provider | `openai` |
| `llm.response_format` | Response format constraint (e.g., `{"type": "json_object"}`) | `null` |
| `dataset.name` | Name for the Ragas dataset | `eval_dataset` |
| `dataset.backend` | Storage backend | `local/csv` |
| `dataset.input_field` | Column name for input text | `text` |
| `experiment.output_dir` | Directory for experiment results | `experiments` |

---

## Detailed Usage

### Step-by-Step Guide

#### Step 1: Prepare Your Evaluation Dataset

Create a CSV file with labeled examples. For classification tasks, include ground truth labels:

```csv
id,text,label
1,"I loved the movie!","positive"
2,"Terrible experience.","negative"
```

For structured output (e.g., multi-label + priority), use semicolons for multi-label fields:

```csv
id,text,labels,priority
1,"Cancel my subscription and refund last month","Billing;RefundCancel","P1"
```

#### Step 2: Write Your Prompt

Create a prompt template as a `.txt` file in the `prompts/` directory:

```text
You are a helpful assistant. Classify the following text as positive or negative.
Respond with only "positive" or "negative".
```

#### Step 3: Run Baseline Experiment

```bash
python scripts/run_eval.py \
    --prompt prompts/your_prompt_v1.txt \
    --dataset datasets/your_data.csv \
    --name baseline
```

The script auto-detects which metrics to use based on your dataset columns:
- `label` column → exact match metric
- `labels` column → multi-label exact match metric
- `priority` column → priority accuracy metric

#### Step 4: Analyze Failures

```bash
python scripts/analyze.py --results experiments/*-baseline.csv
```

This shows which samples failed and why, helping you identify patterns for improvement.

#### Step 5: Improve and Re-evaluate

Based on the analysis, create an improved prompt (e.g., add few-shot examples, clarify instructions). Then run again:

```bash
python scripts/run_eval.py \
    --prompt prompts/your_prompt_v2.txt \
    --dataset datasets/your_data.csv \
    --name improved
```

#### Step 6: Compare Versions

```bash
python scripts/compare.py \
    --inputs experiments/*-baseline.csv experiments/*-improved.csv
```

This produces a side-by-side comparison CSV and prints accuracy deltas.

### Advanced Options

```bash
# Use a different model
python scripts/run_eval.py --prompt prompts/v1.txt --dataset data.csv --model gpt-4o-mini

# Custom output directory
python scripts/run_eval.py --prompt prompts/v1.txt --dataset data.csv --output-dir results/

# Named comparison output
python scripts/compare.py --inputs exp1.csv exp2.csv --output my_comparison.csv

# Analyze specific score columns
python scripts/analyze.py --results exp.csv --score-cols labels_score priority_score
```

### Environment Variables

| Variable | Description | Required |
|----------|-------------|----------|
| `OPENAI_API_KEY` | OpenAI API key for LLM calls | Yes |

---

## Workflow Diagram

```
┌─────────────────────────┐
│  Prepare Eval Dataset   │
│  (datasets/*.csv)       │
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│  Define Eval Metrics     │
│  (src/metrics/)          │
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│  Run Baseline Experiment │
│  (scripts/run_eval.py)   │
└───────────┬─────────────┘
            │
┌───────────▼─────────────┐
│  Analyze Failures        │◄────┐
│  (scripts/analyze.py)    │     │
└───────────┬─────────────┘     │
            │                    │
┌───────────▼─────────────┐     │
│  Improve Prompt          │     │
│  (prompts/v2.txt)        │     │
└───────────┬─────────────┘     │
            │                    │
┌───────────▼─────────────┐     │
│  Run Comparison          │     │
│  (scripts/compare.py)    │─────┘
└───────────┬─────────────┘  (if quality
            │                 target not met)
┌───────────▼─────────────┐
│  Deploy Improved Prompt  │
└─────────────────────────┘
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Adding Custom Metrics

Create a new metric in `src/metrics/` using the Ragas `@discrete_metric` decorator:

```python
from ragas.metrics import MetricResult, discrete_metric

@discrete_metric(name="my_metric", allowed_values=["pass", "fail"])
def my_metric(prediction: str, expected: str) -> MetricResult:
    if prediction == expected:
        return MetricResult(value="pass", reason="Match")
    return MetricResult(value="fail", reason="Mismatch")
```

---

## References

- [Ragas](https://github.com/explodinggradients/ragas) — Evaluation toolkit for LLM applications
- [Ragas Documentation](https://docs.ragas.io) — Full API reference
- [Iterate Prompt Guide](https://docs.ragas.io/en/latest/howtos/applications/iterate_prompt) — Official prompt iteration tutorial

---

## License

MIT
