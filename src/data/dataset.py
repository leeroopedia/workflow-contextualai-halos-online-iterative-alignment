"""Core data structures for preference and SFT datasets.

Defines the Example dataclass (a single prompt with its generations and feedback)
and the Dataset container (a collection of Examples indexed by prompt key).
"""

import re
import hashlib
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class Example:
    """A single example in a preference or SFT dataset.

    Each Example holds a prompt (list of conversation turns), one or more
    generated responses, and optional feedback in the form of scores, preference
    pairs, or binary desirability labels.

    Attributes:
        prompt: List of turns, each a dict with ``"role"`` and ``"content"`` keys.
        prompt_id: Deterministic hash of the prompt content (set automatically).
        generations: List of responses, each a list of turns.
        sft_index: Index into ``generations`` for the SFT target response.
        scores: Scalar reward for each generation.
        pairs: Preference pairs ``(preferred_idx, dispreferred_idx)`` into ``generations``.
        desirable: Whether each generation is desirable (for binary feedback).
        dataset_name: Name of the originating dataset.
        original_prompt: Unformatted prompt text (useful for evaluation datasets).
    """

    prompt: List = field(default_factory=list)
    prompt_id: int = -1
    generations: List = field(default_factory=list)
    sft_index: int = -1
    scores: List[float] = field(default_factory=list)
    pairs: List[Tuple[int, int]] = field(default_factory=list)
    desirable: List[bool] = field(default_factory=list)
    dataset_name: str = ""
    original_prompt: str = ""

    def __setattr__(self, name: str, value: object) -> None:
        """Auto-compute prompt_id as a SHA-256 hash when prompt is set."""
        if name == "prompt" and value is not None:
            content = ""
            for turn in value:
                if "role" not in turn:
                    raise ValueError("Every turn in an example must have a 'role' field")
                if "content" not in turn:
                    raise ValueError("Every turn in an example must have a 'content' field")
                content += turn["content"]
            self.prompt_id = hashlib.sha256(content.encode()).hexdigest()
        super().__setattr__(name, value)

    def __getitem__(self, key: str) -> object:
        if hasattr(self, key):
            return getattr(self, key)
        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{key}'")

    def num_generations(self) -> int:
        return len(self.generations)

    def remove_extra_spaces(self) -> None:
        """Collapse consecutive whitespace in prompt and generation text."""

        def clean(text: str) -> str:
            return re.sub(r"[ \t]{2,}", " ", text)

        for turn in self.prompt:
            turn["content"] = clean(turn["content"])
        for gen in self.generations:
            for turn in gen:
                turn["content"] = clean(turn["content"])


class Dataset:
    """A keyed collection of :class:`Example` instances.

    Args:
        name: Human-readable name for this dataset.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.data: Dict[str, Example] = defaultdict(Example)

    def __setitem__(self, key: str, value: Example) -> None:
        if not isinstance(value, Example):
            raise ValueError("value must be an Example")
        self.data[key] = value

    def __getitem__(self, key: str) -> Example:
        return self.data[key]

    def __len__(self) -> int:
        return len(self.data)

    def __iter__(self):
        return iter(self.data)
