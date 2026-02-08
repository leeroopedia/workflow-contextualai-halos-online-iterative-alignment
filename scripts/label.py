#!/usr/bin/env python3
"""Label sampled responses with reward scores and convert to feedback.

This is Step 3 of the online iterative alignment loop. It takes the JSON
output from the sampling step and scores each response using either a local
reward model or an LLM-as-judge API, then converts scores into pairwise or
binary feedback for training.

Usage with a reward model (distributed via Accelerate):
    accelerate launch --config_file accelerate_config/fsdp_4gpu.yaml \
        scripts/label.py samples.json feedback.json \
        --reward_model_path /path/to/reward_model \
        --feedback_type pairwise

Usage with an API:
    python scripts/label.py samples.json feedback.json \
        --api_type openai --api_key YOUR_KEY \
        --feedback_type binary
"""

import argparse
import asyncio
import gc
import json
import logging
import os
from typing import List, Dict

import torch
from accelerate import Accelerator
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.labeling.reward_model import process_batch_with_reward_model
from src.labeling.api_labeler import process_samples_with_api
from src.labeling.feedback import convert_to_pairwise_feedback, convert_to_binary_feedback
from src.utils.io import StreamingJSONWriter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


async def run(args: argparse.Namespace) -> None:
    accelerator = Accelerator()

    with open(args.samples_path, "r") as f:
        samples: List[Dict] = json.load(f)

    if args.api_type:
        # --- API-based labeling ---
        import openai

        logger.info("Processing %d samples with %s API", len(samples), args.api_type)

        if args.api_type == "openai":
            if not args.api_key:
                raise ValueError("--api_key is required when using --api_type openai")
            client = openai.AsyncOpenAI(api_key=args.api_key)
        else:
            raise ValueError(f"Unsupported API type: {args.api_type}")

        processed_samples = await process_samples_with_api(
            samples, client, args.system_prompt, args.label_prompt,
            args.api_model, args.batch_size,
        )
        logger.info("Labelled %d samples via API", len(processed_samples))
    else:
        # --- Local reward model labeling ---
        if accelerator.is_main_process:
            logger.info("Loading reward model from %s", args.reward_model_path)

        reward_model = AutoModelForSequenceClassification.from_pretrained(
            args.reward_model_path, trust_remote_code=True
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.reward_model_path, trust_remote_code=True
        )
        reward_model, tokenizer, samples = accelerator.prepare(
            reward_model, tokenizer, samples
        )

        processed_samples = process_batch_with_reward_model(
            samples, reward_model, tokenizer, accelerator,
            reward_model_path=args.reward_model_path,
        )

        # Gather results across processes
        json.dump(processed_samples, open(f"temp_{accelerator.process_index}.json", "w"))
        accelerator.wait_for_everyone()
        processed_samples = []

        if accelerator.is_main_process:
            for i in range(accelerator.num_processes):
                processed_samples.extend(json.load(open(f"temp_{i}.json")))
                os.remove(f"temp_{i}.json")
            logger.info("Labelled %d samples with reward model", len(processed_samples))

    # Write feedback
    if accelerator.is_main_process:
        logger.info("Writing feedback to %s", args.output_path)
        with open(args.output_path, "w") as f:
            writer = StreamingJSONWriter(f)

            if args.feedback_type == "binary":
                feedback = convert_to_binary_feedback(
                    processed_samples, threshold=args.threshold
                )
            elif args.feedback_type == "pairwise":
                feedback = convert_to_pairwise_feedback(
                    processed_samples, args.seed,
                    mode=args.feedback_mode, threshold=args.threshold,
                )
            else:
                feedback = processed_samples
                for x in feedback:
                    x["type"] = "scalar_feedback"

            for item in feedback:
                writer.write_item(item)

            writer.close()

    # Cleanup
    accelerator.end_training()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()
    torch.cuda.empty_cache()
    accelerator.free_memory()
    gc.collect()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("samples_path", type=str, help="Path to samples JSON")
    parser.add_argument("output_path", type=str, help="Path to write feedback JSON")

    labeling_group = parser.add_mutually_exclusive_group(required=True)
    labeling_group.add_argument("--reward_model_path", type=str, help="Path to reward model")
    labeling_group.add_argument("--api_type", type=str, choices=["openai"], help="API type")

    parser.add_argument("--api_key", type=str, help="API key")
    parser.add_argument("--api_model", type=str, default="gpt-4.1-mini", help="API model")
    parser.add_argument(
        "--system_prompt", type=str,
        default="You are an expert evaluator. Score the quality of the response from 1-10.",
        help="System prompt for API labeling",
    )
    parser.add_argument(
        "--label_prompt", type=str,
        default="Provide only a RATING from 0 to 10: ",
        help="Label prompt appended to each evaluation",
    )
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--feedback_type", type=str, choices=["binary", "pairwise"], default=None)
    parser.add_argument("--feedback_mode", type=str, choices=["random", "max", "min"], default="max")
    parser.add_argument("--threshold", type=str, default="median", help="Reward threshold")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")

    args = parser.parse_args()

    if args.api_type and not args.api_key:
        parser.error("--api_key is required when using --api_type")

    asyncio.run(run(args))


if __name__ == "__main__":
    main()
