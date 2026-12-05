"""Expected-score level choice matches the official scoring rule."""

from __future__ import annotations

import numpy as np

from aicup_go.bench.scoring import LEVELS, rank_question_score
from aicup_go.rank.decision import choose_level, expected_scores


def test_middle_level_can_beat_the_most_probable():
    # B 5%, A 30%, 1D 28%, 2D 25%, 3D 5%, the rest spread over D, C, 4D-6D
    p = np.array([0.014, 0.014, 0.05, 0.30, 0.28, 0.25, 0.05, 0.014, 0.014, 0.014])
    assert int(np.argmax(p)) == LEVELS.index("A")
    assert int(choose_level(p)) == LEVELS.index("1D")
    s = expected_scores(p)
    assert abs(s[LEVELS.index("A")] - (0.30 + np.exp(-1) * (0.05 + 0.28))) < 1e-12


def test_expected_score_equals_the_average_official_score():
    rng = np.random.default_rng(0)
    for _ in range(20):
        p = rng.dirichlet(np.ones(len(LEVELS)))
        s = expected_scores(p)
        for y, pred in enumerate(LEVELS):
            direct = sum(p[t] * rank_question_score(truth, pred) for t, truth in enumerate(LEVELS))
            assert abs(s[y] - direct) < 1e-12


def test_one_hot_keeps_its_level_and_rows_are_independent():
    p = np.eye(len(LEVELS))
    assert (choose_level(p) == np.arange(len(LEVELS))).all()
