"""Move windows with rule planes and a local crop."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from aicup_go.common.board import BLACK, WHITE, Board
from aicup_go.common.rules import (
    CENTRE,
    RULE_PLANES,
    crop_at,
    ladder_capturable,
    ladder_captured,
    liberty_planes,
    packed_windows_job,
    rule_windows,
    rule_windows_job,
    unpack,
)
from aicup_go.common.windows import PLANES, SIZE, style_windows

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def games():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return [(r["sgf_content"], r["color"]) for r in csv.DictReader(f)]


def test_the_first_planes_are_the_style_windows():
    for sgf, color in games()[:5]:
        full, local, ply = rule_windows(sgf, color, 0, 60, rules=True, crop=11)
        base = style_windows(sgf, color, 0, 60)
        assert full.shape == (len(base), PLANES + RULE_PLANES, SIZE, SIZE)
        np.testing.assert_array_equal(full[:, :PLANES], base)
        assert local.shape == (len(base), PLANES + RULE_PLANES + 1, 11, 11)
        assert len(ply) == len(base) and np.all(ply % 2 == (0 if color == "B" else 1))
    full, local, _ = rule_windows(sgf, color, 0, 60, rules=False, crop=0)
    np.testing.assert_array_equal(full, base)
    assert local is None
    picked, _, ply = rule_windows(sgf, color, 0, 60, picks={1, 4}, rules=False)
    np.testing.assert_array_equal(picked, base[[1, 4]])
    assert list(ply) == [int(np.flatnonzero(np.arange(60) % 2 == (color == "W"))[i])
                         for i in (1, 4)]


def test_liberty_buckets_and_ko():
    b = Board(SIZE)
    # a black stone in atari: white on three sides (point 20 = row 1, column 1)
    b.play(BLACK, 20)
    for q in (1, 19, 21):
        b.play(WHITE, q)
    planes = liberty_planes(b, BLACK)
    assert planes[0, SIZE - 1 - 1, 1] == 1  # own, 1 liberty
    assert planes[0].sum() == 1 and planes[1:3].sum() == 0
    assert planes[3:6].sum() == 3  # three white stones, each with some liberties
    b.ko = 5
    assert liberty_planes(b, BLACK)[6, SIZE - 1, 5] == 1


def test_crop_is_centred_on_the_move_and_marks_the_board():
    planes = np.zeros((1, SIZE, SIZE), dtype=np.uint8)
    planes[0, SIZE - 1, 0] = 7  # point 0 (row 0 from the top in board terms)
    c = crop_at(planes, 0, 5)
    assert c.shape == (2, 5, 5) and c[0, 2, 2] == 7 and c[0].sum() == 7
    # a corner: the board is the 3 x 3 block of rows 0-2, columns 2-4 of the window
    assert c[1].sum() == 9 and c[1, :3, 2:].all()
    assert c[1, 3:].sum() == 0 and c[1, :, :2].sum() == 0
    assert crop_at(planes, 361, 5).shape == (2, 5, 5)  # a pass: centred on the centre
    assert crop_at(np.ones((1, SIZE, SIZE), np.uint8), CENTRE, 5)[1].sum() == 25


def test_white_corner_and_centre_crops_differ():
    """White's colour plane is all zeros, so without the on-board plane a white move on the 3-3
    point with nothing near would look exactly like one on the centre point."""
    corner = "(;SZ[19];B[pd];W[cc])"  # white 3-3 in the top-left corner
    centre = "(;SZ[19];B[pd];W[jj])"
    a = rule_windows(corner, "W", 0, 60, rules=True, crop=11)[1]
    b = rule_windows(centre, "W", 0, 60, rules=True, crop=11)[1]
    assert not np.array_equal(a, b)
    np.testing.assert_array_equal(a[:, :-1], b[:, :-1])  # the same without the board plane


def test_ladder_capture_respects_the_ko_of_the_side_to_move():
    """White to move may not retake the ko, so it cannot start the ladder there; the only other
    atari lets black connect out."""
    b = Board(SIZE)
    for x, y in ((3, 3), (4, 2), (4, 4)):
        b.play(BLACK, p(x, y))
    for x, y in ((2, 3), (3, 2), (2, 4), (5, 2), (5, 4), (6, 3), (4, 3)):
        b.play(WHITE, p(x, y))
    res = b.play(BLACK, p(5, 3))  # captures white (4, 3): a ko
    assert res.captured == (p(4, 3),) and b.ko == p(4, 3)
    assert sorted(b.group(p(3, 3))[1]) == [p(4, 3), p(3, 4)]
    assert not ladder_capturable(b, p(3, 3))
    assert liberty_planes(b, WHITE)[9, SIZE - 1 - 3, 3] == 0
    free = b.copy()
    free.ko = None  # without the ko, the atari at (4, 3) starts a working ladder
    assert ladder_capturable(free, p(3, 3))


def p(x: int, y: int) -> int:
    return y * SIZE + x


def ladder_board(breaker: bool) -> Board:
    """Black at (3, 3) in atari (liberty (3, 4)); running leads down-right in a ladder.
    ``breaker``: a black stone on the ladder's path."""
    b = Board(SIZE)
    b.play(BLACK, p(3, 3))
    for x, y in ((2, 3), (3, 2), (4, 3), (2, 4)):
        b.play(WHITE, p(x, y))
    if breaker:
        b.play(BLACK, p(10, 10))
    return b


def test_ladder_works_without_a_breaker_and_fails_with_one():
    assert ladder_captured(ladder_board(False), p(3, 3))
    assert not ladder_captured(ladder_board(True), p(3, 3))
    # escape by capturing: white (3, 2), next to the black stone, is itself in atari at (2, 2)
    b = ladder_board(False)
    b.play(BLACK, p(3, 1))
    b.play(BLACK, p(4, 2))
    assert len(b.group(p(3, 2))[1]) == 1 and len(b.group(p(3, 3))[1]) == 1
    assert not ladder_captured(b, p(3, 3))


def test_ladder_capturable_from_two_liberties():
    b = Board(SIZE)
    b.play(BLACK, p(3, 3))
    for x, y in ((2, 3), (3, 2), (2, 4)):
        b.play(WHITE, p(x, y))
    assert ladder_capturable(b, p(3, 3))
    b.play(BLACK, p(10, 10))
    assert not ladder_capturable(b, p(3, 3))
    planes = liberty_planes(b, WHITE)  # white to move: black's stone is laddered? no breaker gone
    assert planes[9].sum() == 0
    b.stones[p(10, 10)] = 0
    planes = liberty_planes(b, WHITE)
    assert planes[9, SIZE - 1 - 3, 3] == 1 and planes[9].sum() == 1
    planes = liberty_planes(b, BLACK)  # black to move: the same stone, seen from its owner
    assert planes[8, SIZE - 1 - 3, 3] == 1


def test_own_atari_that_cannot_escape_is_marked():
    planes = liberty_planes(ladder_board(False), BLACK)
    assert planes[7, SIZE - 1 - 3, 3] == 1 and planes[7].sum() == 1
    assert liberty_planes(ladder_board(True), BLACK)[7].sum() == 0


def test_packed_windows_round_trip():
    sgf, color = games()[2]
    job = (sgf, color, 0, 60, True, 11)
    full, local, ply = rule_windows_job(job)
    pf, pl, pp = packed_windows_job(job)
    np.testing.assert_array_equal(unpack(pf), full)
    np.testing.assert_array_equal(unpack(pl), local)
    np.testing.assert_array_equal(pp, ply)
    assert unpack(None) is None
