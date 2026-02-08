#!/usr/bin/env python3
"""Run the full online iterative alignment loop.

This is the main entry point that orchestrates the iterative cycle:
    1. Sample from the current policy (vLLM)
    2. Label samples with a reward model or API
    3. Train on the labeled feedback
    4. Repeat for N rounds

Usage:
    python scripts/run_online_alignment.py --config config/default.yaml

    python scripts/run_online_alignment.py \
        --sft_checkpoint /models/llama3-8B-sft/FINAL \
        --reward_model_path /models/llama3-8B-reward/FINAL \
        --model_name meta-llama/Meta-Llama-3-8B \
        --method dpo --total_prompts 2048 --prompts_per_round 512

See config/default.yaml for all available parameters.
"""

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_sampling(
    model_path: str,
    output_file: str,
    gpu_count: int,
    datasets: str,
    num_samples_per_prompt: int,
    num_prompts: int,
    num_skip: int,
) -> int:
    """Run the sampling step and return the exit code."""
    cmd = [
        sys.executable, "-m", "train.sample",
        model_path,
        "--output_file", output_file,
        "--gpu_count", str(gpu_count),
        "--datasets", datasets,
        "--mode", "train",
        "--num_samples_per_prompt", str(num_samples_per_prompt),
        "--num_prompts", str(num_prompts),
        "--num_skip", str(num_skip),
        "--batch_size", str(num_prompts),
    ]
    logger.info("Sampling: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    return result.returncode


def run_labeling(
    samples_file: str,
    data_file: str,
    reward_model_path: str,
    feedback_type: str,
    accelerate_config: str,
    batch_size: int = 16,
    threshold: str = "0",
    feedback_mode: str = "max",
) -> int:
    """Run the labeling step and return the exit code."""
    cmd = [
        "accelerate", "launch",
        "--config_file", accelerate_config,
        "-m", "train.label",
        samples_file, data_file,
        "--reward_model_path", reward_model_path,
        "--feedback_type", feedback_type,
        "--batch_size", str(batch_size),
        "--threshold", threshold,
        "--feedback_mode", feedback_mode,
    ]
    logger.info("Labeling: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    return result.returncode


def run_training(
    accelerate_config: str,
    loss: str,
    model_arch: str,
    exp_name: str,
    data_file: str,
    test_datasets: str,
    cache_dir: str,
    model_name: str,
    lr: float,
    beta: float,
    batch_size: int,
    grad_accum: int,
    eval_batch_size: int,
    load_from: str = "",
    from_checkpoint: str = "",
    extra_args: str = "",
) -> int:
    """Run a single training round and return the exit code."""
    cmd = [
        "accelerate", "launch",
        "--config_file", accelerate_config,
        "launch.py",
        f"loss={loss}",
        f"model={model_arch}",
        f"exp_name={exp_name}",
        f"train_datasets=[{data_file}]",
        f"test_datasets=[{test_datasets}]",
        f"++cache_dir={cache_dir}",
        f"++model.name_or_path={model_name}",
        f"++lr={lr}",
        f"++loss.beta={beta}",
        f"++model.batch_size={batch_size}",
        f"++model.gradient_accumulation_steps={grad_accum}",
        f"++model.eval_batch_size={eval_batch_size}",
        "++online=true",
    ]

    if load_from:
        cmd.append(f"++model.load_from={load_from}")
    if from_checkpoint:
        cmd.append(f"++model.from_checkpoint={from_checkpoint}")
    if extra_args:
        cmd.extend(extra_args.split())

    logger.info("Training: %s", " ".join(cmd))
    result = subprocess.run(cmd)
    return result.returncode


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    parser.add_argument("--sft_checkpoint", type=str, required=True, help="Path to SFT model checkpoint")
    parser.add_argument("--reward_model_path", type=str, required=True, help="Path to reward model")
    parser.add_argument("--model_name", type=str, default="meta-llama/Meta-Llama-3-8B", help="Base model HF ID")
    parser.add_argument("--model_arch", type=str, default="llama", help="Model architecture config name")
    parser.add_argument("--method", type=str, default="dpo", choices=["dpo", "kto", "grpo"], help="Alignment method")
    parser.add_argument("--total_prompts", type=int, default=2048, help="Total prompts across all rounds")
    parser.add_argument("--prompts_per_round", type=int, default=512, help="Prompts per round")
    parser.add_argument("--dataset", type=str, default="alpacaeval", help="Prompt source dataset")
    parser.add_argument("--test_dataset", type=str, default="ultrafeedback_armorm", help="Eval dataset")
    parser.add_argument("--gpu_count", type=int, default=4, help="GPUs for vLLM sampling")
    parser.add_argument("--num_samples_per_prompt", type=int, default=4, help="Samples per prompt")
    parser.add_argument("--feedback_type", type=str, default="pairwise", help="Feedback type")
    parser.add_argument("--feedback_mode", type=str, default="max", help="Pairing mode for pairwise")
    parser.add_argument("--threshold", type=str, default="0", help="Pair filtering threshold")
    parser.add_argument("--lr", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--beta", type=float, default=0.1, help="KL penalty weight")
    parser.add_argument("--batch_size", type=int, default=16, help="Training batch size")
    parser.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation steps")
    parser.add_argument("--eval_batch_size", type=int, default=16, help="Eval batch size")
    parser.add_argument("--output_dir", type=str, default=".cache/online_alignment", help="Root output directory")
    parser.add_argument("--accelerate_config", type=str, default="accelerate_config/fsdp_4gpu.yaml", help="Accelerate config")
    parser.add_argument("--cleanup_old_checkpoints", action="store_true", help="Delete old round checkpoints")
    parser.add_argument("--extra_train_args", type=str, default="", help="Extra Hydra overrides for training")

    args = parser.parse_args()

    num_rounds = args.total_prompts // args.prompts_per_round
    os.makedirs(args.output_dir, exist_ok=True)

    current_ckpt = args.sft_checkpoint
    cumulative_prompts = 0

    logger.info("=" * 60)
    logger.info("Online Iterative Alignment")
    logger.info("  Method:        %s", args.method)
    logger.info("  Total prompts: %d", args.total_prompts)
    logger.info("  Per round:     %d", args.prompts_per_round)
    logger.info("  Num rounds:    %d", num_rounds)
    logger.info("  SFT ckpt:      %s", args.sft_checkpoint)
    logger.info("  Reward model:  %s", args.reward_model_path)
    logger.info("=" * 60)

    for round_num in range(1, num_rounds + 1):
        logger.info("--- Round %d / %d ---", round_num, num_rounds)

        samples_file = os.path.join(args.output_dir, f"R{round_num}_samples.json")
        data_file = os.path.join(args.output_dir, f"R{round_num}_data.json")
        exp_name = f"{args.model_arch}-{args.method}-R{round_num}"

        # Step 2: Sample from policy
        exit_code = run_sampling(
            model_path=current_ckpt,
            output_file=samples_file,
            gpu_count=args.gpu_count,
            datasets=args.dataset,
            num_samples_per_prompt=args.num_samples_per_prompt,
            num_prompts=args.prompts_per_round,
            num_skip=cumulative_prompts,
        )

        if exit_code != 0:
            logger.warning("Sampling returned no data — ending early at round %d.", round_num)
            break

        # Verify samples exist
        try:
            with open(samples_file) as f:
                num_samples = len(json.load(f))
            if num_samples == 0:
                logger.warning("Empty samples file — ending early.")
                break
        except (json.JSONDecodeError, FileNotFoundError):
            logger.error("Could not read samples file %s", samples_file)
            break

        cumulative_prompts += args.prompts_per_round

        # Step 3: Label samples
        exit_code = run_labeling(
            samples_file=samples_file,
            data_file=data_file,
            reward_model_path=args.reward_model_path,
            feedback_type=args.feedback_type,
            accelerate_config=args.accelerate_config,
            batch_size=16,
            threshold=args.threshold,
            feedback_mode=args.feedback_mode,
        )

        if exit_code != 0:
            logger.error("Labeling failed at round %d.", round_num)
            break

        # Step 4: Train on feedback
        if round_num == 1:
            load_from = current_ckpt
            from_checkpoint = ""
        else:
            load_from = args.sft_checkpoint  # reference stays at SFT
            from_checkpoint = current_ckpt  # resume optimizer from previous round

        exit_code = run_training(
            accelerate_config=args.accelerate_config,
            loss=args.method,
            model_arch=args.model_arch,
            exp_name=exp_name,
            data_file=data_file,
            test_datasets=args.test_dataset,
            cache_dir=args.output_dir,
            model_name=args.model_name,
            lr=args.lr,
            beta=args.beta,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            load_from=load_from,
            from_checkpoint=from_checkpoint,
            extra_args=args.extra_train_args,
        )

        if exit_code != 0:
            logger.error("Training failed at round %d.", round_num)
            break

        new_ckpt = os.path.join(args.output_dir, exp_name, "FINAL")

        # Step 5: Cleanup old checkpoint
        if args.cleanup_old_checkpoints and current_ckpt != args.sft_checkpoint:
            old_dir = str(Path(current_ckpt).parent)
            logger.info("Cleaning up old checkpoint: %s", old_dir)
            shutil.rmtree(old_dir, ignore_errors=True)

        current_ckpt = new_ckpt
        logger.info("Round %d complete. New checkpoint: %s", round_num, current_ckpt)

    logger.info("=" * 60)
    logger.info("Online alignment complete. Final checkpoint: %s", current_ckpt)
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
