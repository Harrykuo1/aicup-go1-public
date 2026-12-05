"""Board symmetries form a group and the canonical orientation ignores them."""

from __future__ import annotations

import numpy as np

from aicup_go.common.symmetry import NPTS, TABLES, apply_symmetry, canonical


def test_tables_are_permutations_forming_a_group():
    assert (TABLES[0] == np.arange(NPTS)).all()
    rows = {t.tobytes() for t in TABLES}
    assert len(rows) == 8
    for t in TABLES:
        assert sorted(t) == list(range(NPTS))
        for u in TABLES:
            assert t[u].tobytes() in rows  # closed under composition


def test_known_images():
    # "pd" (x=15, y=3) is the upper-right star point; its eight images are the four star
    # points, each reached twice.
    pd = 3 * 19 + 15
    images = {int(apply_symmetry(np.array(pd), s)) for s in range(8)}
    assert images == {3 * 19 + 3, 3 * 19 + 15, 15 * 19 + 3, 15 * 19 + 15}
    assert int(apply_symmetry(np.array(180), 5)) == 180  # tengen is fixed


def test_off_board_values_are_kept():
    pts = np.array([-1, 361, 0, 360])
    out = apply_symmetry(pts, 3)
    assert out[0] == -1 and out[1] == 361
    assert out[2] == 360 and out[3] == 0


def test_canonical_is_invariant():
    rng = np.random.default_rng(0)
    moves = rng.integers(0, NPTS, size=(200, 8)).astype(np.int16)
    moves[:20, 5:] = -1  # short games
    moves[20:30] = moves[20:30, :1]  # rows whose first moves tie across symmetries
    base, sym = canonical(moves)
    assert (apply_symmetry(moves, sym) == base).all()
    for s in range(8):
        again, _ = canonical(apply_symmetry(moves, s))
        assert (again == base).all()
    per_row = rng.integers(0, 8, size=len(moves))
    again, _ = canonical(apply_symmetry(moves, per_row))
    assert (again == base).all()
