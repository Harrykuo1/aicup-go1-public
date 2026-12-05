import math
import random

import pytest

from aicup_go.bench.scoring import (
    LEVELS,
    mean_score,
    player_question_score,
    player_random_expectation,
    player_scores,
    rank_question_score,
    rank_scores,
    rank_uniform_expectation,
)

TOP5 = ["p1", "p2", "p3", "p4", "p5"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("p1", 1.0), ("p2", 0.368), ("p3", 0.135), ("p4", 0.050), ("p5", 0.018), ("p6", 0.0)],
)
def test_player_table_from_competition_page(answer, expected):
    assert player_question_score(answer, TOP5) == pytest.approx(expected, abs=5e-4)


def test_player_rejects_bad_top5():
    with pytest.raises(ValueError):
        player_question_score("p1", ["p1", "p1", "p2", "p3", "p4"])
    with pytest.raises(ValueError):
        player_question_score("p1", ["p1", "p2", "p3", "p4"])


@pytest.mark.parametrize(
    ("answer", "pred", "expected"),
    [
        ("3D", "3D", 1.0),
        ("3D", "2D", math.exp(-1)),
        ("3D", "4D", math.exp(-1)),
        ("3D", "5D", 0.0),
        ("D", "C", math.exp(-1)),  # weakest end
        ("6D", "5D", math.exp(-1)),  # strongest end
        ("D", "6D", 0.0),
        ("A", "1D", math.exp(-1)),  # adjacency assumed by default
    ],
)
def test_rank_cases(answer, pred, expected):
    assert rank_question_score(answer, pred) == pytest.approx(expected)


def test_rank_a_1d_switch():
    assert rank_question_score("A", "1D", a_1d_adjacent=False) == 0.0
    assert rank_question_score("1D", "A", a_1d_adjacent=False) == 0.0
    assert rank_question_score("B", "A", a_1d_adjacent=False) == pytest.approx(math.exp(-1))


def test_rank_rejects_unknown_level():
    with pytest.raises(KeyError):
        rank_question_score("7D", "3D")


def test_theoretical_values():
    assert player_random_expectation() == pytest.approx(0.0039282936, abs=1e-9)
    assert rank_uniform_expectation() == pytest.approx(0.1 + 0.18 / math.e)
    assert rank_uniform_expectation() == pytest.approx(0.1662182994, abs=1e-9)
    assert rank_uniform_expectation(a_1d_adjacent=False) == pytest.approx(0.1 + 0.16 / math.e)


def test_random_player_strategy_matches_theory():
    rng = random.Random(0)
    candidates = [f"p{i}" for i in range(400)]
    answers, preds = {}, {}
    for q in range(200_000):
        answers[q] = rng.choice(candidates)
        preds[q] = rng.sample(candidates, 5)
    score = mean_score(player_scores(answers, preds))
    # The standard error is about 0.00012 at this sample size.
    assert score == pytest.approx(player_random_expectation(), abs=0.0006)


def test_random_rank_strategy_matches_theory():
    rng = random.Random(1)
    answers = {q: rng.choice(LEVELS) for q in range(200_000)}
    preds = {q: rng.choice(LEVELS) for q in range(200_000)}
    score = mean_score(rank_scores(answers, preds))
    # The standard error is about 0.0007 at this sample size.
    assert score == pytest.approx(rank_uniform_expectation(), abs=0.004)


def test_oracle_scores_one():
    answers = {f"q{i}": f"p{i}" for i in range(10)}
    preds = {q: [a, "x1", "x2", "x3", "x4"] for q, a in answers.items()}
    assert mean_score(player_scores(answers, preds)) == 1.0
    levels = {f"q{i}": LEVELS[i] for i in range(10)}
    assert mean_score(rank_scores(levels, levels)) == 1.0


def test_question_ids_must_match():
    with pytest.raises(ValueError):
        rank_scores({"q1": "D"}, {"q2": "D"})
