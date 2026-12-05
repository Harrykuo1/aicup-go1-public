"""The eight symmetries of the board (rotations and reflections) and a canonical orientation.

Points are flat indices ``y * size + x``; values outside the board (``-1`` padding, ``361`` for a
pass) are left unchanged. ``canonical`` turns each row of moves into its lexicographically
smallest variant, so every symmetric copy of a row gets the same canonical row and a feature
computed from canonical rows ignores the board's orientation.
"""

from __future__ import annotations

import numpy as np

SIZE = 19
NPTS = SIZE * SIZE


def symmetry_tables(size: int = SIZE) -> np.ndarray:
    """``(8, size * size)`` int16 array; row ``s`` maps a point to its image under symmetry
    ``s``. Row 0 is the identity."""
    y, x = np.divmod(np.arange(size * size), size)
    r = size - 1
    images = [(x, y), (r - x, y), (x, r - y), (r - x, r - y),
              (y, x), (r - y, x), (y, r - x), (r - y, r - x)]
    return np.stack([yy * size + xx for xx, yy in images]).astype(np.int16)


TABLES = symmetry_tables()


def apply_symmetry(points: np.ndarray, s: int | np.ndarray) -> np.ndarray:
    """Image of ``points`` under symmetry ``s`` (one index, or one per row of a 2-D array)."""
    points = np.asarray(points)
    on_board = (points >= 0) & (points < NPTS)
    safe = np.where(on_board, points, 0)
    s = np.asarray(s)
    if s.ndim:
        s = s.reshape((-1,) + (1,) * (points.ndim - 1))
    return np.where(on_board, TABLES[s, safe], points).astype(points.dtype)


def canonical(moves: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``moves`` (``(n, k)``) in their canonical orientation, and the symmetry used
    per row (the lowest index among ties)."""
    moves = np.asarray(moves)
    n, k = moves.shape
    alive = np.ones((n, 8), dtype=bool)
    big = np.iinfo(np.int32).max
    for j in range(k):
        if not (alive.sum(axis=1) > 1).any():
            break
        col = moves[:, j].astype(np.int32)
        vals = np.stack([apply_symmetry(col, s) for s in range(8)], axis=1)
        vals = np.where(alive, vals, big)
        alive &= vals == vals.min(axis=1, keepdims=True)
    sym = alive.argmax(axis=1)
    return apply_symmetry(moves, sym), sym
