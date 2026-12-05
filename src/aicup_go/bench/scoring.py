"""Official scoring rules.

``player``: the correct player at Top-5 position r scores exp(-(r - 1)); outside Top-5 scores 0.
``rank``: exact level scores 1, one level off scores 1/e, otherwise 0.
Both final scores are the mean over questions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

LEVELS = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
LEVEL_INDEX = {level: i for i, level in enumerate(LEVELS)}
TOP_K = 5


def player_question_score(answer: str, top5: Sequence[str]) -> float:
    """Score one ``player`` question. ``top5`` must hold 5 distinct player ids."""
    if len(top5) != TOP_K or len(set(top5)) != TOP_K:
        raise ValueError(f"top5 must contain {TOP_K} distinct ids, got {list(top5)!r}")
    for rank, player in enumerate(top5):
        if player == answer:
            return math.exp(-rank)
    return 0.0


def rank_question_score(answer: str, pred: str, a_1d_adjacent: bool = True) -> float:
    """Score one ``rank`` question.

    "One level apart" follows the order of ``LEVELS``, so A and 1D are adjacent;
    ``a_1d_adjacent=False`` scores that pair 0 instead (for sensitivity checks).
    """
    i = LEVEL_INDEX[answer]
    j = LEVEL_INDEX[pred]
    if i == j:
        return 1.0
    if abs(i - j) == 1:
        if not a_1d_adjacent and {answer, pred} == {"A", "1D"}:
            return 0.0
        return math.exp(-1)
    return 0.0


def _check_keys(answers: Mapping[str, object], preds: Mapping[str, object]) -> None:
    missing = answers.keys() - preds.keys()
    extra = preds.keys() - answers.keys()
    if missing or extra:
        raise ValueError(f"question ids differ: {len(missing)} missing, {len(extra)} extra")


def player_scores(answers: Mapping[str, str],
                  preds: Mapping[str, Sequence[str]]) -> dict[str, float]:
    """Per-question ``player`` scores keyed by question id."""
    _check_keys(answers, preds)
    return {qid: player_question_score(answers[qid], preds[qid]) for qid in answers}


def rank_scores(answers: Mapping[str, str], preds: Mapping[str, str],
                a_1d_adjacent: bool = True) -> dict[str, float]:
    """Per-question ``rank`` scores keyed by question id."""
    _check_keys(answers, preds)
    return {qid: rank_question_score(answers[qid], preds[qid], a_1d_adjacent) for qid in answers}


def mean_score(scores: Mapping[str, float]) -> float:
    if not scores:
        raise ValueError("no questions")
    return sum(scores.values()) / len(scores)


def player_random_expectation(n_candidates: int = 400) -> float:
    """Expected ``player`` score when the Top-5 is 5 distinct candidates drawn uniformly."""
    return sum(math.exp(-r) for r in range(TOP_K)) / n_candidates


def rank_uniform_expectation(a_1d_adjacent: bool = True) -> float:
    """Expected ``rank`` score when both the answer and the prediction are uniform over levels."""
    total = sum(rank_question_score(a, p, a_1d_adjacent) for a in LEVELS for p in LEVELS)
    return total / len(LEVELS) ** 2
