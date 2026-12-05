"""Local patterns of a player's own moves, from a board replay.

Per own move at ply >= ``skip_first``: ``fine`` (a Zobrist hash of the whole board), ``mid`` /
``coarse`` (the 5x5 / 3x3 window around the opponent's previous move, base-4 cells, ``NO_ANCHOR``
without one), ``bucket`` (move-number bucket x 2 + colour) and the actions ``point`` and
``offset`` (relative to the opponent's previous move). Windows are read from the player's side,
after the board is turned by the game's orientation mode (``aicup_go.common.moves``).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cache
from multiprocessing import Pool

import numpy as np

from aicup_go.common.board import BLACK, WHITE, Board
from aicup_go.common.moves import NPTS, PASS, offset_code, oriented_points

SIZE = 19
OFF = 3  # off-board cell value (0 empty, 1 black, 2 white)
NO_ANCHOR = -1
PLY_EDGES = np.array([30, 60, 100, 150])
FIELDS = ("game", "ply", "bucket", "fine", "mid", "coarse", "point", "offset")
# own-perspective codes: 0 empty, 1 own, 2 opponent, 3 off-board
_VIEW = {BLACK: np.array([0, 1, 2, 3], dtype=np.int64),
         WHITE: np.array([0, 2, 1, 3], dtype=np.int64)}


@cache
def windows(half: int) -> np.ndarray:
    """``(362, (2*half+1)**2)`` indices into a 362-cell board (cell 361 is off-board) of the
    window centred on each point; row 361 (no anchor) is unused."""
    out = np.full((NPTS + 1, (2 * half + 1) ** 2), NPTS, dtype=np.int64)
    for p in range(NPTS):
        y, x = divmod(p, SIZE)
        k = 0
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < SIZE and 0 <= xx < SIZE:
                    out[p, k] = yy * SIZE + xx
                k += 1
    return out


@cache
def _zobrist() -> list[list[int]]:
    rng = np.random.default_rng(20260926)
    keys = rng.integers(0, 2**63, size=(3, NPTS), dtype=np.int64)
    return [[int(v) for v in row] for row in keys]


def _pow4(n: int) -> np.ndarray:
    return 4 ** np.arange(n, dtype=np.int64)


def game_local(sgf: str, color: str, orient: str = "raw", skip_first: int = 0,
               max_ply: int | None = None) -> dict[str, np.ndarray]:
    """Features of the own moves of one game (``FIELDS`` except ``game``)."""
    own = BLACK if color == "B" else WHITE
    colors, points = oriented_points(sgf, 0 if own == BLACK else 1, orient)
    board = Board(SIZE)
    grid = np.zeros(NPTS + 1, dtype=np.uint8)
    grid[NPTS] = OFF
    zob = _zobrist()
    h = 0
    snaps, hashes, plies, anchors, moves = [], [], [], [], []
    last_opp = PASS
    for ply, (c, p) in enumerate(zip(colors, points)):
        stone = WHITE if c else BLACK
        p = int(p)
        if stone == own and ply >= skip_first and (max_ply is None or ply < max_ply):
            snaps.append(grid.copy())
            hashes.append(h)
            plies.append(ply)
            anchors.append(last_opp)
            moves.append(p)
        if p == PASS:
            board.play(stone, None)
        else:
            res = board.play(stone, p)
            grid[p] = stone
            h ^= zob[stone][p]
            opp = BLACK + WHITE - stone
            for q in res.captured:
                grid[q] = 0
                h ^= zob[opp][q]
            for q in res.suicide:
                grid[q] = 0
                h ^= zob[stone][q]
        if stone != own:
            last_opp = p
    n = len(plies)
    out = {"ply": np.array(plies, dtype=np.int16),
           "fine": np.array(hashes, dtype=np.int64),
           "point": np.array(moves, dtype=np.int16)}
    anchor = np.array(anchors, dtype=np.int64)
    has = anchor < NPTS
    view = _VIEW[own]
    for name, half in (("mid", 2), ("coarse", 1)):
        code = np.full(n, NO_ANCHOR, dtype=np.int64)
        if n and has.any():
            snap = np.stack(snaps)[has]
            cells = view[np.take_along_axis(snap, windows(half)[anchor[has]], axis=1)]
            code[has] = cells @ _pow4(cells.shape[1])
        out[name] = code
    out["offset"] = offset_code(out["point"], anchor, has).astype(np.int16)
    bucket = np.searchsorted(PLY_EDGES, out["ply"], side="right")
    out["bucket"] = (bucket * 2 + (own == WHITE)).astype(np.int8)
    return out


def _chunk(args) -> dict[str, np.ndarray]:
    games, first, orient, skip_first, max_ply = args
    parts = []
    for i, (sgf, color) in enumerate(games):
        f = game_local(sgf, color, orient, skip_first, max_ply)
        f["game"] = np.full(len(f["ply"]), first + i, dtype=np.int64)
        parts.append(f)
    return {k: np.concatenate([f[k] for f in parts]) if parts else np.zeros(0, dtype=np.int64)
            for k in FIELDS}


def local_features(games: Sequence[tuple[str, str]], orient: str = "raw", skip_first: int = 0,
                   max_ply: int | None = None, processes: int | None = None
                   ) -> dict[str, np.ndarray]:
    """``game_local`` for many ``(sgf, colour)`` games, concatenated; ``game`` is the index into
    ``games``. Rows are in game order, then move order."""
    games = list(games)
    processes = processes or min(16, os.cpu_count() or 1)
    step = max(1, -(-len(games) // (processes * 8)))
    jobs = [(games[i:i + step], i, orient, skip_first, max_ply)
            for i in range(0, len(games), step)]
    if processes <= 1 or len(games) < 2000:
        parts = [_chunk(j) for j in jobs]
    else:
        with Pool(processes) as pool:
            parts = pool.map(_chunk, jobs)
    if not parts:
        return {k: np.zeros(0, dtype=np.int64) for k in FIELDS}
    return {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
