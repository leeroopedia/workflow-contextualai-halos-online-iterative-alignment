#!/usr/bin/env python3
"""Sample responses from the current policy model using vLLM.

This is Step 2 of the online iterative alignment loop. It loads the model
with tensor parallelism and generates multiple responses per prompt, writing
them to a JSON file for downstream labeling.

Usage:
    python scripts/sample.py /path/to/checkpoint --output_file samples.json \
        --gpu_count 4 --datasets alpacaeval --num_samples_per_prompt 4

    python scripts/sample.py /path/to/checkpoint --output_file samples.json \
        --mode train --datasets ultrafeedback_armorm --num_prompts 512 --num_skip 0
"""

import argparse
import logging
import sys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "model_path", type=str, help="Path to the model checkpoint or HuggingFace repo"
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["alpacaeval"],
        help="Dataset name(s) for prompts (space-separated)",
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="outputs.json",
        help="Path to save the output JSON file",
    )
    parser.add_argument("--gpu_count", type=int, default=1, help="Number of GPUs for tensor parallel")
    parser.add_argument("--temperature", type=float, default=0.7, help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.95, help="Nucleus sampling threshold")
    parser.add_argument("--max_tokens", type=int, default=2048, help="Max tokens to generate")
    parser.add_argument("--max_prompt_length", type=int, default=512, help="Max prompt length in tokens")
    parser.add_argument("--batch_size", type=int, default=1000, help="Dataloader batch size")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--split", type=str, default="test", help="Dataset split (train/test)")
    parser.add_argument("--num_samples_per_prompt", type=int, default=1, help="Samples per prompt")
    parser.add_argument("--stop_token", type=str, default="<|im_end|>", help="Stop token")
    parser.add_argument("--mode", type=str, default="alpacaeval", help="Output mode (alpacaeval/train)")
    parser.add_argument("--num_prompts", type=int, default=None, help="Total prompts to sample")
    parser.add_argument("--num_skip", type=int, default=0, help="Prompts to skip at start")
    parser.add_argument("--num_epochs", type=int, default=1, help="Data passes")

    args = parser.parse_args()

    from src.sampling.sampler import sample_from_policy

    num_processed = sample_from_policy(
        model_path=args.model_path,
        output_file=args.output_file,
        datasets=args.datasets,
        gpu_count=args.gpu_count,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        max_prompt_length=args.max_prompt_length,
        num_samples_per_prompt=args.num_samples_per_prompt,
        stop_token=args.stop_token,
        mode=args.mode,
        split=args.split,
        num_prompts=args.num_prompts,
        num_skip=args.num_skip,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        seed=args.seed,
    )

    sys.exit(0 if num_processed > 0 else 1)


if __name__ == "__main__":
    main()
