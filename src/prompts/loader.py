"""Prompt file loading and discovery utilities."""

import logging
from pathlib import Path
from typing import List

logger = logging.getLogger(__name__)


def load_prompt(prompt_path: str) -> str:
    """Load a prompt template from a text file.

    Args:
        prompt_path: Path to the prompt text file.

    Returns:
        The prompt text content.

    Raises:
        FileNotFoundError: If the prompt file does not exist.
    """
    path = Path(prompt_path)
    if not path.exists():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")

    text = path.read_text().strip()
    logger.info("Loaded prompt from %s (%d chars)", prompt_path, len(text))
    return text


def list_prompts(prompts_dir: str = "prompts") -> List[Path]:
    """List all prompt files in a directory.

    Args:
        prompts_dir: Directory containing prompt text files.

    Returns:
        Sorted list of prompt file paths.
    """
    directory = Path(prompts_dir)
    if not directory.exists():
        logger.warning("Prompts directory not found: %s", prompts_dir)
        return []

    files = sorted(directory.glob("*.txt"))
    logger.info("Found %d prompt files in %s", len(files), prompts_dir)
    return files
