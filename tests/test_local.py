"""Local patterns from a board replay."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from aicup_go.common.local import NO_ANCHOR, game_local, local_features
from aicup_go.common.moves import PASS, REL_NONE, game_points
from aicup_go.common.symmetry import apply_symmetry

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def to_sgf(colors, points) -> str:
    def xy(p):
        return "" if p == PASS else chr(97 + p % 19) + chr(97 + p // 19)
    return "(;SZ[19]" + "".join(f";{'BW'[c]}[{xy(p)}]" for c, p in zip(colors, points)) + ")"


def pt(x: int, y: int) -> int:
    return y * 19 + x


def test_window_codes_and_offsets():
    sgf = to_sgf([0, 1, 0], [pt(3, 3), pt(4, 3), pt(4, 4)])
    f = game_local(sgf, "B")
    assert list(f["ply"]) == [0, 2]
    assert f["coarse"][0] == NO_ANCHOR and f["offset"][0] == REL_NONE
    # 3x3 window around the white stone at (4,3): own stone to its left (cell 3), the white
    # stone itself in the centre (cell 4)
    assert f["coarse"][1] == 1 * 4**3 + 2 * 4**4
    assert f["offset"][1] == (1 + 4) * 9 + 4  # one line below the anchor
    # corner anchor: cells off the board are 3
    corner = game_local(to_sgf([0, 1, 0], [pt(9, 9), pt(0, 0), pt(1, 1)]), "B")
    cells = [(corner["coarse"][1] // 4**k) % 4 for k in range(9)]
    assert cells == [3, 3, 3, 3, 2, 0, 3, 0, 0]


def test_white_view_matches_black_view_with_colours_swapped():
    b = game_local(to_sgf([0, 1, 0, 1], [pt(3, 3), pt(4, 3), pt(4, 4), pt(5, 5)]), "B")
    w = game_local(to_sgf([0, 1, 0, 1, 0], [pt(10, 10), pt(3, 3), pt(4, 3), pt(4, 4), PASS]),
                   "W")
    assert b["coarse"][1] == w["coarse"][1] and b["mid"][1] == w["mid"][1]
    assert b["bucket"][1] + 1 == w["bucket"][1]  # colour bit


def test_same_position_same_hash_after_a_capture():
    # Black captures the white stone at (1,0); both games then reach the same position.
    a = to_sgf([0, 1, 0, 1, 0, 1, 0], [pt(0, 0), pt(1, 0), pt(2, 0), pt(9, 9), pt(1, 1), PASS,
                                       pt(5, 5)])
    b = to_sgf([0, 1, 0, 1, 0], [pt(0, 0), pt(9, 9), pt(2, 0), PASS, pt(1, 1)])
    fa, fb = game_local(a, "B"), game_local(b, "B")
    # a: before black's move at ply 6; b: after black's third move there is no further move,
    # so compare with a replay that adds the same move
    fb2 = game_local(b[:-1] + ";W[];B[ff])", "B")
    assert fa["fine"][-1] == fb2["fine"][-1]
    assert fa["fine"][0] == fb["fine"][0]  # empty board


def test_canonical_orientation_ignores_rotation():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        sgf = next(csv.DictReader(f))["sgf_content"]
    colors, points = game_points(sgf)
    base = game_local(sgf, "B", orient="canonical")
    for s in (1, 5):
        turned = game_local(to_sgf(colors, apply_symmetry(points, s)), "B", orient="canonical")
        for k in ("fine", "mid", "coarse", "point", "offset"):
            assert (turned[k] == base[k]).all(), k


def test_skip_and_many_games():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    games = [(r["sgf_content"], r["color"]) for r in rows[:5]]
    many = local_features(games, skip_first=30, processes=1)
    one = [game_local(s, c, skip_first=30) for s, c in games]
    assert (many["mid"] == np.concatenate([o["mid"] for o in one])).all()
    assert many["ply"].min() >= 30
    assert (np.bincount(many["game"]) == [len(o["ply"]) for o in one]).all()
