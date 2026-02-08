"""Dataset loading functions for online alignment.

Provides loaders for:
- AlpacaEval prompts (evaluation sampling)
- Sampled model outputs (produced by the sampling step)
- Labeled feedback data (produced by the labeling step)
"""

import json
import logging
from collections import defaultdict
from typing import Optional

import datasets

from .dataset import Dataset, Example

logger = logging.getLogger(__name__)


def get_alpacaeval(split: str) -> Dataset:
    """Load the AlpacaEval dataset for evaluation prompts.

    Args:
        split: Must be ``"test"``; AlpacaEval only has an eval split.

    Returns:
        A :class:`Dataset` of 805 instruction prompts.

    Raises:
        ValueError: If *split* is not ``"test"``.
    """
    if split == "test":
        split = "eval"
    else:
        raise ValueError("alpacaeval is only available for the test/eval split")

    logger.info("Loading AlpacaEval dataset from HuggingFace...")
    hf_dataset = datasets.load_dataset("tatsu-lab/alpaca_eval", split=split)
    data = Dataset("alpacaeval")

    for row in hf_dataset:
        conversation = [{"role": "user", "content": row["instruction"]}]
        data[row["instruction"]].prompt = conversation
        data[row["instruction"]].generations.append(
            [{"role": "assistant", "content": row["output"]}]
        )
        data[row["instruction"]].dataset_name = row["dataset"]
        data[row["instruction"]].original_prompt = row["instruction"]
        data[row["instruction"]].sft_index = 0

    return data


def get_sampled_data(samples_path: str, split: str) -> Dataset:
    """Load model-generated samples (output of the sampling step).

    Args:
        samples_path: Path to the JSON file produced by ``scripts/sample.py``.
        split: Only include samples whose ``"split"`` field matches.

    Returns:
        A :class:`Dataset` keyed by ``"{prompt_id} {sample_id}"``.
    """
    logger.info("Loading samples from %s ...", samples_path)

    with open(samples_path, "r") as f:
        sample_data = json.load(f)

    data = Dataset("samples")

    for sample in sample_data:
        if sample.get("split", split) != split:
            continue

        prompt_key = f"{sample['prompt_id']} {sample['sample_id']}"
        data[prompt_key].prompt = sample["prompt"]
        data[prompt_key].generations.append(
            [{"role": "assistant", "content": sample["output"]}]
        )
        data[prompt_key].dataset_name = sample["dataset"]
        data[prompt_key].sft_index = 0
        data[prompt_key].prompt_id = sample["prompt_id"]

    return data


def get_feedback(feedback_path: str, split: str) -> Dataset:
    """Load labeled feedback data (output of the labeling step).

    Supports both binary feedback (per-sample desirable/undesirable labels)
    and pairwise feedback (chosen/rejected pairs).

    Args:
        feedback_path: Path to the JSON feedback file from ``scripts/label.py``.
        split: Only include items whose ``"split"`` field matches.

    Returns:
        A :class:`Dataset` keyed by prompt ID.

    Raises:
        ValueError: If the file is empty or has an unknown feedback type.
    """
    logger.info("Loading feedback dataset from %s ...", feedback_path)

    with open(feedback_path, "r") as f:
        feedback_data = json.load(f)

    if not feedback_data:
        raise ValueError(f"No feedback data found in {feedback_path}")

    data = Dataset("feedback")

    grouped_samples: dict = defaultdict(list)
    for item in feedback_data:
        grouped_samples[item["prompt_id"]].append(item)

    for prompt_id, samples in grouped_samples.items():
        if not samples:
            continue

        feedback_type = samples[0].get("type")
        if not feedback_type:
            raise ValueError("Feedback type not specified in data")

        if samples[0].get("split", split) != split:
            continue

        example = Example()

        if feedback_type == "binary_feedback":
            for sample in samples:
                example.prompt = sample["prompt"]
                example.generations.append(sample["output"])
                example.desirable.append(bool(sample["label"]))
                example.scores.append(sample["reward"])
                example.dataset_name = feedback_type

            desirable_indices = [i for i, d in enumerate(example.desirable) if d]
            if desirable_indices:
                example.sft_index = desirable_indices[0]
            else:
                example.sft_index = max(
                    range(len(example.scores)), key=lambda i: example.scores[i]
                )

        elif feedback_type == "pairwise_feedback":
            output_to_idx: dict = {}

            for pair in samples:
                example.prompt = pair["prompt"]
                example.dataset_name = feedback_type

                if pair["output_A"][0]["content"] not in output_to_idx:
                    output_to_idx[pair["output_A"][0]["content"]] = len(
                        example.generations
                    )
                    example.generations.append(pair["output_A"])
                    example.scores.append(pair["reward_A"])

                if pair["output_B"][0]["content"] not in output_to_idx:
                    output_to_idx[pair["output_B"][0]["content"]] = len(
                        example.generations
                    )
                    example.generations.append(pair["output_B"])
                    example.scores.append(pair["reward_B"])

                if pair["label"] == 1:
                    example.pairs.append(
                        (
                            output_to_idx[pair["output_A"][0]["content"]],
                            output_to_idx[pair["output_B"][0]["content"]],
                        )
                    )
                else:
                    example.pairs.append(
                        (
                            output_to_idx[pair["output_B"][0]["content"]],
                            output_to_idx[pair["output_A"][0]["content"]],
                        )
                    )

            example.sft_index = max(
                range(len(example.scores)), key=lambda i: example.scores[i]
            )
        else:
            for sample in samples:
                example.prompt = sample["prompt"]
                example.generations.append(sample["output"])
                example.scores.append(sample["reward"])
                example.dataset_name = feedback_type

        data[prompt_id] = example

    return data
