"""Thin wrapper around the HALOs training entry point for a single online round.

In the iterative loop, each round calls ``run_training_round`` which constructs
the correct Hydra overrides and invokes the HALOs ``launch.py`` via subprocess.
This design keeps the online orchestrator decoupled from the training internals.
"""

import logging
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


def build_training_command(
    accelerate_config: str,
    loss: str,
    model_arch: str,
    exp_name: str,
    data_file: str,
    test_datasets: List[str],
    cache_dir: str,
    model_name_or_path: str,
    learning_rate: float,
    beta: float,
    batch_size: int = 16,
    gradient_accumulation_steps: int = 1,
    eval_batch_size: int = 16,
    online: bool = True,
    load_from: Optional[str] = None,
    from_checkpoint: Optional[str] = None,
    extra_overrides: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Build the shell command for a single training round.

    Returns the command as a list of string tokens suitable for
    :func:`subprocess.run`.

    Args:
        accelerate_config: Path to the Accelerate FSDP YAML config.
        loss: Loss name (``"dpo"``, ``"kto"``, ``"grpo"``).
        model_arch: Model architecture config name (e.g., ``"llama"``).
        exp_name: Experiment name used for W&B and the output directory.
        data_file: Path to the labeled feedback JSON for this round.
        test_datasets: Evaluation dataset names.
        cache_dir: Root directory for checkpoints.
        model_name_or_path: HuggingFace model ID for the base model.
        learning_rate: Learning rate.
        beta: KL penalty weight.
        batch_size: Per-step batch size.
        gradient_accumulation_steps: Gradient accumulation steps.
        eval_batch_size: Evaluation batch size.
        online: Whether to set ``online=true`` in the config.
        load_from: Path for the reference model (usually the SFT checkpoint).
        from_checkpoint: Path to resume optimizer/scheduler state from.
        extra_overrides: Additional Hydra overrides as key-value pairs.

    Returns:
        Command tokens as a list of strings.
    """
    test_ds_str = "[" + ",".join(test_datasets) + "]"

    cmd = [
        "accelerate",
        "launch",
        "--config_file",
        accelerate_config,
        "launch.py",
        f"loss={loss}",
        f"model={model_arch}",
        f"exp_name={exp_name}",
        f"train_datasets=[{data_file}]",
        f"test_datasets={test_ds_str}",
        f"++cache_dir={cache_dir}",
        f"++model.name_or_path={model_name_or_path}",
        f"++lr={learning_rate}",
        f"++loss.beta={beta}",
        f"++model.batch_size={batch_size}",
        f"++model.gradient_accumulation_steps={gradient_accumulation_steps}",
        f"++model.eval_batch_size={eval_batch_size}",
        f"++online={str(online).lower()}",
    ]

    if load_from:
        cmd.append(f"++model.load_from={load_from}")
    if from_checkpoint:
        cmd.append(f"++model.from_checkpoint={from_checkpoint}")

    if extra_overrides:
        for k, v in extra_overrides.items():
            cmd.append(f"++{k}={v}")

    return cmd


def run_training_round(
    round_num: int,
    cmd: List[str],
) -> None:
    """Execute a single training round as a subprocess.

    Args:
        round_num: Current round number (for logging).
        cmd: Command tokens produced by :func:`build_training_command`.

    Raises:
        subprocess.CalledProcessError: If the training process exits non-zero.
    """
    logger.info("Round %d — launching training: %s", round_num, " ".join(cmd))
    result = subprocess.run(cmd, check=True)
    logger.info("Round %d — training completed (exit code %d).", round_num, result.returncode)
