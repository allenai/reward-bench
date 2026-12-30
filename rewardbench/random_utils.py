"""Deterministic helpers for generative evaluation."""

from collections import Counter

import numpy as np


def generate_shuffle_positions(num_examples: int, seed: int) -> list[int]:
    """Return one deterministic answer position for each evaluation example."""
    if num_examples < 0:
        raise ValueError("num_examples must be non-negative")

    return np.random.default_rng(seed).integers(0, 4, size=num_examples).tolist()


def majority_vote(votes: list[str]) -> str:
    """Return the most common verdict of an ensemble, or "error" (scored as a tie) if the top count is shared."""
    (winner, count), *others = Counter(votes).most_common()
    return "error" if others and others[0][1] == count else winner
