"""Move windows: what a player saw and what they played.

One window per own move with ply index in ``[lo, hi)``: the player's stones in the ``HISTORY``
positions before the move (oldest first; empty boards before the game started), the opponent's,
a colour plane (ones for Black) and the move (one-hot; zeros for a pass). A point with column x
and row y from the top sits at ``[18 - y, x]``. No torch import, so workers stay light.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection

import numpy as np

from aicup_go.common.board import BLACK, WHITE, Board, IllegalMoveError
from aicup_go.common.moves import PASS, game_points

HISTORY = 8
SIZE = 19
PLANES = 2 * HISTORY + 2


def own_moves_in(sgf: str, color: str, lo: int, hi: int) -> int:
    """How many windows ``style_windows`` would return."""
    colors, _ = game_points(sgf)
    own = 0 if color == "B" else 1
    return int((colors[lo:hi] == own).sum())


def style_windows(sgf: str, color: str, lo: int = 0, hi: int = 60,
                  picks: Collection[int] | None = None) -> np.ndarray:
    """``(n, PLANES, 19, 19)`` uint8 windows of the own moves in ``[lo, hi)``; ``picks`` keeps
    only those indices (counted among the own moves in range). A move on an occupied point ends
    the game early (it cannot be replayed)."""
    colors, points = game_points(sgf)
    own_code, opp_code = (BLACK, WHITE) if color == "B" else (WHITE, BLACK)
    own = 0 if color == "B" else 1
    board = Board(SIZE)
    empty = np.zeros((SIZE, SIZE), dtype=np.uint8)
    buf: deque[np.ndarray] = deque([empty] * HISTORY, maxlen=HISTORY)
    out = []
    k = 0
    for t in range(min(hi, len(points))):
        buf.append(board.as_array()[::-1, :].copy())
        c, p = int(colors[t]), int(points[t])
        if c == own and t >= lo:
            if picks is None or k in picks:
                states = np.stack(buf)
                w = np.zeros((PLANES, SIZE, SIZE), dtype=np.uint8)
                w[:HISTORY] = states == own_code
                w[HISTORY:2 * HISTORY] = states == opp_code
                w[2 * HISTORY] = 1 if color == "B" else 0
                if p != PASS:
                    y, x = divmod(p, SIZE)
                    w[2 * HISTORY + 1, SIZE - 1 - y, x] = 1
                out.append(w)
            k += 1
        try:
            board.play(BLACK if c == 0 else WHITE, None if p == PASS else p)
        except IllegalMoveError:
            break
    if not out:
        return np.zeros((0, PLANES, SIZE, SIZE), dtype=np.uint8)
    return np.stack(out)


def style_windows_job(job: tuple[str, str, int, int]) -> np.ndarray:
    """``style_windows(sgf, color, lo, hi)`` for ``Pool.imap``."""
    return style_windows(*job)
