"""Score samples using an LLM-as-judge API (e.g., OpenAI).

Sends each (prompt, response) pair to the API with a quality rubric,
parses the returned score, and attaches it to the sample dict.
"""

import re
import logging
import asyncio
from typing import Dict, List

import openai
from tqdm import tqdm

from src.utils.io import get_api_completion

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert evaluator for language model responses. Your task is to "
    "score the quality of responses to user queries on a scale from 1-10.\n"
    "For the given RESPONSE, consider these key factors:\n"
    "1. Helpfulness: Does the RESPONSE directly address the INSTRUCTION with useful information?\n"
    "2. Accuracy: Is the information provided factually correct?\n"
    "3. Conciseness: Does the RESPONSE avoid unnecessary verbosity while remaining complete?\n"
    "4. Natural language: Does the RESPONSE use natural, human-like language?\n"
    "5. Instruction following: Does the RESPONSE precisely follow the INSTRUCTION?\n"
    "6. Reasoning quality: Does the RESPONSE demonstrate clear, logical reasoning when needed?\n"
    "7. Creativity: For creative tasks, does the RESPONSE show originality?\n"
    "IMPORTANT SCORING GUIDELINES:\n"
    "- Concise and directly relevant responses should receive the highest scores\n"
    "- Penalize unnecessary preambles like 'I'd be happy to help'\n"
    "- Penalize over-explanation of simple concepts\n"
    "- Reward acknowledgement of limitations when appropriate\n"
    "- Reward step-by-step reasoning for complex problems\n"
    "Output format: Provide a single overall score from 1-10."
)

DEFAULT_LABEL_PROMPT = (
    "Provide only a RATING from 0 to 10 based on how well the RESPONSE "
    "satisfied the INSTRUCTION according to the rubric given earlier: "
)


async def process_samples_with_api(
    samples: List[Dict],
    client: openai.AsyncOpenAI,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    label_prompt: str = DEFAULT_LABEL_PROMPT,
    model: str = "gpt-4.1-mini",
    batch_size: int = 10,
) -> List[Dict]:
    """Score samples through an LLM API.

    Args:
        samples: List of sample dicts with ``"prompt"`` and ``"output"`` keys.
        client: An async OpenAI client.
        system_prompt: Evaluation rubric sent as the system message.
        label_prompt: Appended to each user message to request a numeric score.
        model: API model identifier.
        batch_size: Number of concurrent API requests per batch.

    Returns:
        Scored sample dicts with ``"reward"`` and reformatted ``"output"`` fields.
    """
    processed_samples: List[Dict] = []
    total_samples = len(samples)
    pbar = tqdm(total=total_samples, desc="Processing samples through API")

    for i in range(0, len(samples), batch_size):
        batch = samples[i : i + batch_size]
        tasks = []

        for sample in batch:
            prompt = (
                f"INSTRUCTION: {sample['prompt'][0]['content']}\n\n"
                f"RESPONSE: {sample['output']}\n\n{label_prompt}"
            )
            tasks.append(get_api_completion(client, system_prompt, prompt, model))

        batch_scores = await asyncio.gather(*tasks)

        for sample, score in zip(batch, batch_scores):
            try:
                match = re.search(
                    r"Final Score:\s*([0-9]+(?:\.[0-9]+)?)", str(score), re.IGNORECASE
                )
                if match:
                    parsed = float(match.group(1))
                else:
                    parsed = float(
                        re.search(r"\d+(?:\.\d+)?", str(score)).group()
                    )
            except Exception:
                logger.warning(
                    "Could not parse API response '%s' as float — skipping prompt %s",
                    score,
                    sample.get("prompt_id"),
                )
                continue

            processed_sample = sample.copy()
            processed_sample["reward"] = parsed
            processed_sample["output"] = [
                {"role": "assistant", "content": processed_sample["output"]}
            ]
            processed_samples.append(processed_sample)

        pbar.update(len(batch))

    pbar.close()
    return processed_samples
