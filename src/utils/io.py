"""IO helpers: streaming JSON writer and async API completion client."""

import json
import asyncio
import logging
from typing import Dict, TextIO

import openai

logger = logging.getLogger(__name__)


class StreamingJSONWriter:
    """Write JSON arrays incrementally without holding the full list in memory.

    Usage::

        with open("output.json", "w") as f:
            writer = StreamingJSONWriter(f)
            writer.write_item({"key": "value"})
            writer.close()
    """

    def __init__(self, file: TextIO) -> None:
        self.file = file
        self.is_first = True
        self.file.write("[\n")

    def write_item(self, item: Dict) -> None:
        """Append a single JSON object to the array."""
        if not self.is_first:
            self.file.write(",\n")
        json.dump(item, self.file, indent=2)
        self.is_first = False
        self.file.flush()

    def close(self) -> None:
        """Finalize the JSON array."""
        self.file.write("\n]")
        self.file.flush()


async def get_api_completion(
    client: openai.AsyncOpenAI,
    system_prompt: str,
    user_prompt: str,
    model: str,
    temperature: float = 0.0,
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> str:
    """Call the chat completion API with exponential-backoff retries.

    Args:
        client: Async OpenAI client.
        system_prompt: System message content.
        user_prompt: User message content.
        model: Model identifier (e.g., ``"gpt-4.1-mini"``).
        temperature: Sampling temperature.
        max_retries: Number of retry attempts.
        retry_delay: Base delay between retries (doubled each attempt).

    Returns:
        The assistant's response text, or ``"0.0"`` on persistent failure.
    """
    for attempt in range(max_retries):
        try:
            response = await client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=temperature,
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            if attempt == max_retries - 1:
                logger.error("API call failed after %d attempts: %s", max_retries, e)
                return "0.0"
            await asyncio.sleep(retry_delay * (2**attempt))

    return "0.0"
