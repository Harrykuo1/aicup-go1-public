import csv
import random
from pathlib import Path

import pytest
from sgfmill import boards, sgf

from aicup_go.common.board import BLACK, EMPTY, WHITE, Board, IllegalMoveError, replay
from aicup_go.common.sgf import parse_sgf

FIXTURES = Path(__file__).parent / "fixtures"


def p(x, y, size=19):
    return y * size + x


def test_corner_capture():
    b = Board(9)
    b.play(BLACK, p(0, 0, 9))
    b.play(WHITE, p(1, 0, 9))
    r = b.play(WHITE, p(0, 1, 9))
    assert r.captured == (p(0, 0, 9),)
    assert b.stones[p(0, 0, 9)] == EMPTY


def test_multi_stone_and_two_group_capture():
    b = Board(5)
    # Two separate black stones at (1,0) and (0,1); white fills around them.
    for pt in [(1, 0), (0, 1)]:
        b.play(BLACK, p(*pt, 5))
    for pt in [(2, 0), (1, 1), (0, 2)]:
        b.play(WHITE, p(*pt, 5))
    r = b.play(WHITE, p(0, 0, 5))
    assert sorted(r.captured) == sorted([p(1, 0, 5), p(0, 1, 5)])
    assert r.suicide == ()


def test_suicide_removes_own_group():
    b = Board(5)
    for pt in [(1, 0), (0, 1)]:
        b.play(WHITE, p(*pt, 5))
    r = b.play(BLACK, p(0, 0, 5))
    assert r.suicide == (p(0, 0, 5),)
    assert b.stones[p(0, 0, 5)] == EMPTY


def test_ko_detection_and_violation():
    # Standard ko shape around (1,1)/(2,1) on a 5x5 board.
    b = Board(5)
    for pt in [(1, 0), (0, 1), (1, 2)]:
        b.play(BLACK, p(*pt, 5))
    for pt in [(2, 0), (3, 1), (2, 2), (1, 1)]:
        b.play(WHITE, p(*pt, 5))
    r = b.play(BLACK, p(2, 1, 5))  # captures the white stone at (1,1)
    assert r.captured == (p(1, 1, 5),)
    assert r.ko == p(1, 1, 5)
    r2 = b.play(WHITE, p(1, 1, 5))  # immediate retake
    assert r2.ko_violation
    assert r2.captured == (p(2, 1, 5),)


def test_pass_clears_ko():
    b = Board(5)
    b.ko = 7
    b.play(BLACK, None)
    assert b.ko is None


def test_occupied_point_raises():
    b = Board(5)
    b.play(BLACK, 0)
    with pytest.raises(IllegalMoveError):
        b.play(WHITE, 0)


def test_snapback():
    # . . W B .     White group has liberties (0,0) and (1,0).
    # W W W B .     Black throws in at (1,0), white captures it at (0,0),
    # B B B . .     then black retakes at (1,0) and captures five stones: not a ko.
    b = Board(5)
    for pt in [(2, 0), (0, 1), (1, 1), (2, 1)]:
        b.play(WHITE, p(*pt, 5))
    for pt in [(3, 0), (3, 1), (0, 2), (1, 2), (2, 2)]:
        b.play(BLACK, p(*pt, 5))
    assert b.play(BLACK, p(1, 0, 5)).captured == ()
    r = b.play(WHITE, p(0, 0, 5))
    assert r.captured == (p(1, 0, 5),)
    assert r.ko is None
    r2 = b.play(BLACK, p(1, 0, 5))
    assert sorted(r2.captured) == sorted(p(*pt, 5) for pt in [(0, 0), (2, 0), (0, 1), (1, 1),
                                                                (2, 1)])
    assert not r2.ko_violation


# --- differential tests against sgfmill -------------------------------------------------

def to_sgfmill(point, size):
    y, x = divmod(point, size)
    return size - 1 - y, x


def assert_same(ours: Board, theirs: boards.Board):
    size = ours.size
    for point in range(size * size):
        row, col = to_sgfmill(point, size)
        expected = {None: EMPTY, "b": BLACK, "w": WHITE}[theirs.get(row, col)]
        assert ours.stones[point] == expected, f"mismatch at {point}"


@pytest.mark.parametrize("size", [5, 9, 19])
@pytest.mark.parametrize("seed", range(20))
def test_random_games_match_sgfmill(size, seed):
    rng = random.Random(seed * 1000 + size)
    ours = Board(size)
    theirs = boards.Board(size)
    color = BLACK
    for _ in range(size * size * 3):
        empties = [q for q in range(size * size) if ours.stones[q] == EMPTY]
        if not empties or rng.random() < 0.02:
            point = None
        else:
            point = rng.choice(empties)
        result = ours.play(color, point)
        if point is not None:
            ko = theirs.play(*to_sgfmill(point, size), "b" if color == BLACK else "w")
            expected_ko = None if ko is None else (size - 1 - ko[0]) * size + ko[1]
            assert result.ko == expected_ko
        assert_same(ours, theirs)
        color = BLACK + WHITE - color


def sample_games():
    with open(FIXTURES / "sample_train_A.csv", newline="") as f:
        return list(csv.DictReader(f))


def test_sample_games_match_sgfmill():
    rows = sample_games()
    assert len(rows) == 20
    for row in rows:
        text = row["sgf_content"]
        game = parse_sgf(text)
        their_game = sgf.Sgf_game.from_string(text)
        their_moves = [n.get_move() for n in their_game.get_main_sequence()]
        their_moves = [m for m in their_moves if m[0] is not None]
        assert len(their_moves) == len(game.moves)
        theirs = boards.Board(19)
        for (color, point), (their_color, their_point) in zip(game.moves, their_moves):
            assert color.lower() == their_color
            assert (point is None) == (their_point is None)
            if point is not None:
                assert to_sgfmill(point, 19) == their_point
                theirs.play(*their_point, their_color)
        ours, stats = replay(game)
        assert_same(ours, theirs)
        assert stats.anomalies == ()
