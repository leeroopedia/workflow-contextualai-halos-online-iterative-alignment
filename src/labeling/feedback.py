"""Convert scored samples into training-ready feedback formats.

Provides two converters:
- ``convert_to_pairwise_feedback``: creates (chosen, rejected) pairs from
  reward-scored samples sharing the same prompt.
- ``convert_to_binary_feedback``: labels each sample as desirable/undesirable
  based on a reward threshold.
"""

import random
import logging
from math import inf, isclose
from typing import Dict, List, Union
from collections import defaultdict

import numpy as np

logger = logging.getLogger(__name__)


def _create_pairwise_feedback_item(
    prompt_id: int, sample_a: Dict, sample_b: Dict
) -> Dict:
    """Build a single pairwise feedback item with randomized position."""
    if random.random() < 0.5:
        sample_a, sample_b = sample_b, sample_a

    return {
        "prompt_id": prompt_id,
        "prompt": sample_a["prompt"],
        "output_A": sample_a["output"],
        "output_B": sample_b["output"],
        "label": int(sample_a["reward"] > sample_b["reward"]),
        "reward_A": sample_a["reward"],
        "reward_B": sample_b["reward"],
        "reward_difference": abs(float(sample_a["reward"]) - float(sample_b["reward"])),
        "type": "pairwise_feedback",
    }


def convert_to_pairwise_feedback(
    samples: List[Dict],
    seed: int = 0,
    mode: str = "max",
    threshold: Union[str, float] = 0,
) -> List[Dict]:
    """Convert reward-scored samples into pairwise preference feedback.

    Samples sharing the same ``prompt_id`` are grouped, and pairs are formed
    according to *mode*:

    - ``"random"``: random adjacent pairs after shuffling.
    - ``"max"``: the highest and lowest scoring samples are paired.
    - ``"min"``: pairs with the smallest reward difference that still exceeds
      *threshold*.

    Args:
        samples: Scored sample dicts (must include ``"prompt_id"`` and ``"reward"``).
        seed: Random seed for reproducibility.
        mode: Pairing strategy (``"random"``, ``"max"``, or ``"min"``).
        threshold: Minimum reward difference to include a pair.

    Returns:
        List of pairwise feedback dicts.
    """
    random.seed(seed)

    grouped: dict = defaultdict(list)
    for sample in samples:
        grouped[sample["prompt_id"]].append(sample)

    feedback: List[Dict] = []

    for prompt_id, group in grouped.items():
        if len(group) < 2:
            continue

        if mode == "random":
            random.shuffle(group)
            for i in range(0, len(group) - 1, 2):
                a, b = group[i], group[i + 1]
                if abs(float(a["reward"]) - float(b["reward"])) <= float(threshold):
                    continue
                feedback.append(_create_pairwise_feedback_item(prompt_id, a, b))

        elif mode == "max":
            group.sort(key=lambda x: x["reward"], reverse=True)
            a, b = group[0], group[-1]
            if abs(float(a["reward"]) - float(b["reward"])) > float(threshold):
                feedback.append(_create_pairwise_feedback_item(prompt_id, a, b))

        elif mode == "min":
            group.sort(key=lambda x: x["reward"], reverse=True)
            if abs(float(group[0]["reward"]) - float(group[-1]["reward"])) <= float(threshold):
                continue

            start, best_diff, eps = 0, inf, 1e-12
            best_pairs = []

            for end in range(len(group)):
                while (
                    start < len(group)
                    and abs(float(group[end]["reward"]) - float(group[start]["reward"]))
                    + eps
                    >= float(threshold)
                ):
                    diff = abs(
                        float(group[end]["reward"]) - float(group[start]["reward"])
                    )
                    if diff < best_diff:
                        best_diff = diff
                        best_pairs = [(group[start], group[end])]
                    elif isclose(diff, best_diff, abs_tol=eps):
                        best_pairs.append((group[start], group[end]))
                    start += 1

            for a, b in best_pairs:
                feedback.append(_create_pairwise_feedback_item(prompt_id, a, b))

        else:
            raise ValueError(f"Invalid pairing mode: {mode}")

    logger.info("Created %d pairwise feedback items.", len(feedback))
    return feedback


def convert_to_binary_feedback(
    samples: List[Dict], threshold: Union[str, float] = "median"
) -> List[Dict]:
    """Convert reward-scored samples into binary (desirable/undesirable) feedback.

    Args:
        samples: Scored sample dicts with ``"reward"`` fields.
        threshold: Determines the desirability cutoff. Accepts ``"mean"``,
            ``"median"``, or a numeric string/value.

    Returns:
        List of binary feedback dicts with ``"label"`` 1 (desirable) or 0.
    """
    rewards = [s["reward"] for s in samples]

    if threshold == "mean":
        cutoff = float(np.mean(rewards))
    elif threshold == "median":
        cutoff = float(np.median(rewards))
    else:
        cutoff = float(threshold)

    feedback: List[Dict] = []
    for sample in samples:
        feedback.append(
            {
                "prompt_id": sample["prompt_id"],
                "prompt": sample["prompt"],
                "output": sample["output"],
                "label": 1 if sample["reward"] >= cutoff else 0,
                "reward": sample["reward"],
                "type": "binary_feedback",
            }
        )

    logger.info(
        "Created %d binary feedback items (threshold=%.4f, %d desirable).",
        len(feedback),
        cutoff,
        sum(1 for f in feedback if f["label"] == 1),
    )
    return feedback
