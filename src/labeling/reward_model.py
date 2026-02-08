"""Score samples using a local reward model.

Supports Bradley-Terry reward models and ArmoRM. The reward model runs
distributed inference via HuggingFace Accelerate and returns a scalar reward
for each (prompt, response) pair.
"""

import re
import logging
from typing import Dict, List

import torch
from accelerate import Accelerator
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from tqdm import trange

logger = logging.getLogger(__name__)


def process_batch_with_reward_model(
    samples: List[Dict],
    reward_model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    accelerator: Accelerator,
    reward_model_path: str = "",
    max_length: int = 2048,
) -> List[Dict]:
    """Score a list of samples through a reward model.

    Each sample is tokenized as a full conversation (prompt + assistant response)
    and passed through the reward model to obtain a scalar score. Inference is
    sharded across processes managed by the *accelerator*.

    Args:
        samples: List of sample dicts, each with ``"prompt"`` and ``"output"`` keys.
        reward_model: Loaded reward model.
        tokenizer: Corresponding tokenizer.
        accelerator: HuggingFace Accelerator for distributed inference.
        reward_model_path: Original model path (used to detect ArmoRM).
        max_length: Maximum token length for the reward model input.

    Returns:
        List of sample dicts with added ``"reward"`` and reformatted ``"output"`` fields.
    """
    processed_samples: List[Dict] = []
    chop = lambda txt: re.sub(r"([.!?])[^.!?]*\Z", r"\1", txt.strip())

    for i in trange(len(samples), disable=(not accelerator.is_main_process)):
        if i % accelerator.num_processes != accelerator.process_index:
            continue

        input_ids = tokenizer.apply_chat_template(
            samples[i]["prompt"]
            + [{"role": "assistant", "content": chop(samples[i]["output"])}],
            return_tensors="pt",
            max_length=max_length,
        ).to(accelerator.device)

        with torch.no_grad():
            outputs = reward_model(input_ids=input_ids)
            if "ArmoRM" in reward_model_path:
                reward_scores = outputs.score
            else:
                reward_scores = outputs.logits[:, 1]

        processed_sample = samples[i].copy()
        processed_sample["reward"] = reward_scores[0].item()
        processed_sample["output"] = [
            {"role": "assistant", "content": processed_sample["output"]}
        ]
        processed_samples.append(processed_sample)

    return processed_samples
