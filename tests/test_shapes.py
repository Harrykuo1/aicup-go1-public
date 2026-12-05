"""Local shapes: symmetry, nesting, edges and the opponent anchor."""

from __future__ import annotations

import random

import numpy as np
import pytest

from aicup_go.common.shapes import SIZES, TYPES, game_shapes, shape_table, window_perms
from aicup_go.common.symmetry import TABLES


def sgf_of(points: list[int | None]) -> str:
    """Alternating black / white moves; ``None`` is a pass."""
    moves = []
    for i, p in enumerate(points):
        xy = "" if p is None else chr(97 + p % 19) + chr(97 + p // 19)
        moves.append(f";{'BW'[i % 2]}[{xy}]")
    return "(;SZ[19]" + "".join(moves) + ")"


def random_game(seed: int, n: int = 120) -> list[int]:
    rng = random.Random(seed)
    return rng.sample(range(361), n)


def turned(points: list[int | None], g: int) -> list[int | None]:
    return [None if p is None else int(TABLES[g][p]) for p in points]


@pytest.mark.parametrize("color", ["B", "W"])
def test_canonical_shapes_ignore_the_board_orientation(color):
    pts = random_game(1)
    base = game_shapes(sgf_of(pts), color)
    raw = game_shapes(sgf_of(pts), color, orient="raw")
    raw_changed = False
    for g in range(1, 8):
        other = game_shapes(sgf_of(turned(pts, g)), color)
        for name in TYPES:
            assert np.array_equal(base[name], other[name]), (g, name)
        assert np.array_equal(base["edge"], other["edge"])
        raw_g = game_shapes(sgf_of(turned(pts, g)), color, orient="raw")
        raw_changed |= any(not np.array_equal(raw[f"k{k}"], raw_g[f"k{k}"]) for k in SIZES)
    assert raw_changed


def test_window_symmetries_form_a_group():
    for k in (3, 5, 7):
        perms = window_perms(k)
        assert np.array_equal(perms[0], np.arange(k * k))
        for g in range(8):
            for h in range(8):
                composed = perms[g][perms[h]]
                assert any(np.array_equal(composed, perms[j]) for j in range(8))


def test_a_shape_determines_every_smaller_shape():
    tab = shape_table([(sgf_of(random_game(s)), c) for s in range(6) for c in "BW"],
                      processes=1)
    for big, small in zip(SIZES[1:], SIZES[:-1]):
        seen: dict[int, int] = {}
        for b, s in zip(tab[f"k{big}"].tolist(), tab[f"k{small}"].tolist()):
            assert seen.setdefault(b, s) == s


def test_edges_and_the_opponent_anchor():
    # black: corner (0), then next to the edge; white passes once, so black's third move has no
    # opponent anchor
    pts = [0, 180, 20, None, 60, 300]
    out = game_shapes(sgf_of(pts), "B")
    assert out["ply"].tolist() == [0, 2, 4]
    assert out["point"].tolist() == [0, 20, 60]
    assert out["edge"].tolist() == [0, 1, 3]
    sentinel = out["opp3"][0]  # the first move has no previous opponent move
    assert out["opp3"][2] == sentinel and out["opp3"][1] != sentinel
    white = game_shapes(sgf_of(pts), "W")
    assert white["ply"].tolist() == [1, 5]  # the pass is not a move


def test_table_is_ordered_and_deterministic():
    games = [(sgf_of(random_game(s, 60)), "BW"[s % 2]) for s in range(4)]
    a = shape_table(games, processes=1)
    b = shape_table(games, processes=2)
    for name in a:
        assert np.array_equal(a[name], b[name])
    assert a["game"].tolist() == sorted(a["game"].tolist())
    one = game_shapes(*games[2])
    rows = a["game"] == 2
    for name in TYPES:
        assert np.array_equal(a[name][rows], one[name])
