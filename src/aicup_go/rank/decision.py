"""Choose a level from 10-level probabilities by expected score.

The official score gives 1 for the exact level and 1/e for a neighbouring level, so the most
probable level is not always the best answer. Predicting level y scores, in expectation,
p_y + e^-1 (p_{y-1} + p_{y+1}) (a missing neighbour at either end counts 0).
"""

from __future__ import annotations

import math

import numpy as np

E1 = math.exp(-1)


def expected_scores(p: np.ndarray) -> np.ndarray:
    """Expected official score of predicting each level, for rows of probabilities."""
    p = np.asarray(p, dtype=np.float64)
    s = p.copy()
    s[..., 1:] += E1 * p[..., :-1]
    s[..., :-1] += E1 * p[..., 1:]
    return s


def choose_level(p: np.ndarray) -> np.ndarray:
    """Index of the level with the highest expected score; ties go to the weaker level."""
    return np.argmax(expected_scores(p), axis=-1)
