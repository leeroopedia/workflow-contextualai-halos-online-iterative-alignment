"""Generate responses from the current policy using vLLM.

This module loads a model checkpoint into vLLM with tensor parallelism and
generates multiple responses per prompt for downstream labeling and training.
"""

import re
import sys
import logging
from pathlib import Path
from typing import List, Optional

from vllm import LLM, SamplingParams
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    destroy_distributed_environment,
)
from transformers import AutoTokenizer

from src.utils.io import StreamingJSONWriter

logger = logging.getLogger(__name__)


def sample_from_policy(
    model_path: str,
    output_file: str,
    datasets: List[str],
    *,
    gpu_count: int = 1,
    temperature: float = 0.7,
    top_p: float = 0.95,
    max_tokens: int = 2048,
    max_prompt_length: int = 512,
    num_samples_per_prompt: int = 4,
    stop_token: str = "<|im_end|>",
    mode: str = "train",
    split: str = "train",
    num_prompts: Optional[int] = None,
    num_skip: int = 0,
    batch_size: int = 1000,
    num_epochs: int = 1,
    seed: int = 0,
    chat_template_path: str = "config/template.jinja",
) -> int:
    """Generate model samples using vLLM and write them to a JSON file.

    Args:
        model_path: Local path to the model checkpoint.
        output_file: Path for the output JSON file.
        datasets: Dataset name(s) for prompt sourcing.
        gpu_count: Number of GPUs for tensor parallel inference.
        temperature: Sampling temperature.
        top_p: Nucleus sampling threshold.
        max_tokens: Maximum tokens to generate per sample.
        max_prompt_length: Maximum prompt length in tokens.
        num_samples_per_prompt: How many responses to generate per prompt.
        stop_token: Token string that terminates generation.
        mode: ``"train"`` keeps full prompt structure; ``"alpacaeval"`` flattens to instruction.
        split: Dataset split to use.
        num_prompts: Total number of prompts to sample (``None`` = all).
        num_skip: Number of prompts to skip from the beginning.
        batch_size: Processing batch size for the dataloader.
        num_epochs: Number of passes through the data.
        seed: Random seed for reproducibility.
        chat_template_path: Path to the Jinja2 chat template file.

    Returns:
        Number of prompts processed. Returns 0 if no prompts were available.
    """
    # Lazy import to avoid hard dependency at module level when only
    # the labeling or training entrypoints are used.
    from src.data.loaders import get_alpacaeval  # noqa: F401

    logger.info("Loading model and tokenizer from %s", model_path)
    llm = LLM(model=model_path, tensor_parallel_size=gpu_count)
    tokenizer = AutoTokenizer.from_pretrained(model_path)

    template_file = Path(chat_template_path)
    if template_file.exists():
        tokenizer.chat_template = template_file.read_text()

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    sampling_params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        stop=[stop_token],
        n=num_samples_per_prompt,
    )

    # Use the SFTDataLoader from the HALOs framework to iterate over prompts.
    # In a standalone deployment, this import chain requires the original
    # HALOs 'train' package to be installed (see README).
    try:
        from train.dataloader import SFTDataLoader
    except ImportError:
        logger.error(
            "Could not import SFTDataLoader from 'train.dataloader'. "
            "Make sure the HALOs repository is on PYTHONPATH."
        )
        raise

    dataloader = SFTDataLoader(
        dataset_names=datasets,
        tokenizer=tokenizer,
        split=split,
        max_prompt_length=max_prompt_length,
        n_epochs=num_epochs,
        seed=seed,
        microbatch_size=(num_prompts if num_prompts else batch_size),
        n_examples=num_prompts,
        num_skip=num_skip,
    )

    prompt_idx = 0

    with open(output_file, "w") as f:
        writer = StreamingJSONWriter(f)

        for batch in dataloader:
            responses = llm.generate(batch["prompt_text"], sampling_params)

            for prompt, response, dataset_name in zip(
                batch["prompt"], responses, batch["dataset_name"]
            ):
                for sample_idx, sample in enumerate(response.outputs):
                    output = {
                        "output": re.sub(
                            r"<?\|(im_start|im_end)\|>?", "", sample.text.strip()
                        ),
                        "generator": model_path,
                        "dataset": f"{dataset_name}_{split}",
                        "prompt_id": prompt_idx,
                        "sample_id": sample_idx,
                        "type": "sample",
                    }

                    if mode == "alpacaeval":
                        output["instruction"] = prompt[0]["content"]
                    else:
                        output["prompt"] = prompt

                    writer.write_item(output)

                prompt_idx += 1

        writer.close()

    destroy_model_parallel()
    destroy_distributed_environment()

    if prompt_idx == 0:
        logger.warning("No prompts were processed — exiting with code 1.")
    else:
        logger.info("Sampled %d prompts successfully.", prompt_idx)

    return prompt_idx
