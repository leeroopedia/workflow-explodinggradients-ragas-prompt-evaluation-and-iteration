"""Prompt execution against LLM APIs.

Provides a PromptRunner class that sends prompts to an LLM and collects
responses, supporting both sync and async execution patterns.
"""

import logging
import os
from typing import Optional

from openai import AsyncOpenAI

from src.prompts.loader import load_prompt

logger = logging.getLogger(__name__)


class PromptRunner:
    """Executes prompts against an LLM API.

    Supports loading prompt templates from files and sending them
    with user input to an OpenAI-compatible API.

    Args:
        model: The LLM model to use (e.g., "gpt-4o").
        api_key: OpenAI API key. If None, reads from OPENAI_API_KEY env var.
        response_format: Optional response format (e.g., {"type": "json_object"}).
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        response_format: Optional[dict] = None,
    ):
        self.model = model
        self.response_format = response_format
        resolved_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "OpenAI API key is required. Set OPENAI_API_KEY environment variable "
                "or pass api_key parameter."
            )
        self.client = AsyncOpenAI(api_key=resolved_key)

    async def run(
        self,
        user_input: str,
        system_prompt: Optional[str] = None,
        prompt_file: Optional[str] = None,
    ) -> str:
        """Execute a prompt with user input against the LLM.

        Provide either a system_prompt string or a prompt_file path. If both
        are given, system_prompt takes precedence.

        Args:
            user_input: The user message to send to the LLM.
            system_prompt: Direct system prompt text.
            prompt_file: Path to a file containing the system prompt.

        Returns:
            The LLM response text.

        Raises:
            ValueError: If neither system_prompt nor prompt_file is provided.
        """
        if system_prompt is None and prompt_file is None:
            raise ValueError("Provide either system_prompt or prompt_file")

        if system_prompt is None:
            system_prompt = load_prompt(prompt_file)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input},
        ]

        kwargs = {"model": self.model, "messages": messages}
        if self.response_format:
            kwargs["response_format"] = self.response_format

        response = await self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content
        result = content.strip() if content else ""

        logger.debug("LLM response (%d chars): %s...", len(result), result[:100])
        return result
