"""Each game's usual orientation: every turned copy of a game goes to the same board, and
a game played as the habit says stays as it is."""

from __future__ import annotations

import numpy as np

from aicup_go.common.moves import game_points
from aicup_go.common.orientation import Habit, build_habit, usual_symmetry
from aicup_go.common.symmetry import apply_symmetry


def _sgf(points: np.ndarray) -> str:
    moves = "".join(f";{'BW'[i % 2]}[{chr(97 + p % 19)}{chr(97 + p // 19)}]" if p < 361
                    else f";{'BW'[i % 2]}[]" for i, p in enumerate(points))
    return f"(;SZ[19]{moves})"


def test_every_turned_copy_goes_to_one_board():
    rng = np.random.default_rng(0)
    habit = build_habit([_sgf(rng.integers(0, 361, 12)) for _ in range(50)], plies=6)
    first = build_habit([_sgf(rng.integers(0, 361, 12)) for _ in range(50)], plies=1)
    games = [rng.integers(0, 361, 10) for _ in range(30)]
    games.append(np.array([180, 180, 0, 360]))  # the centre and a diagonal: ties
    games.append(np.array([60, 361, 300]))  # a pass
    games.append(np.array([3 * 19 + 15, 15 * 19 + 3, 60, 70]))  # 4-4 points: a tie on move 1
    games.append(np.array([180, 361, 60, 70]))  # the centre, a pass, then moves off any line
    for h in (habit, first):
        for g in games:
            target = apply_symmetry(g, usual_symmetry(g, h))
            for t in range(8):
                turned = apply_symmetry(g, t)
                assert np.array_equal(apply_symmetry(turned, usual_symmetry(turned, h)), target)


def test_a_game_played_as_the_habit_says_is_kept():
    usual = "(;SZ[19];B[qd];W[dp];B[pq];W[dd])"
    habit = build_habit([usual] * 20, plies=4)
    points = game_points(usual)[1]
    assert usual_symmetry(points, habit) == 0
    for t in range(1, 8):
        turned = apply_symmetry(points, t)
        assert np.array_equal(apply_symmetry(turned, usual_symmetry(turned, habit)), points)


def test_habit_round_trip(tmp_path):
    habit = build_habit(["(;SZ[19];B[qd];W[dp])"], plies=2)
    habit.save(tmp_path / "habit.npz")
    assert np.array_equal(Habit.load(tmp_path / "habit.npz").logp, habit.logp)
    assert usual_symmetry(np.array([], dtype=np.int16), habit) == 0
