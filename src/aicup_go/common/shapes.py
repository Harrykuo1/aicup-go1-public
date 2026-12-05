"""Local shapes of a player's own moves.

For every own move (not a pass): the k x k windows centred on the move (k in ``SIZES``) and on
the opponent's previous move (``opp3``, ``opp5``), read from the mover's side (0 empty, 1 own,
2 opponent, 3 off the board), each as a 64-bit hash. ``orient="canonical"`` merges the 8
symmetric versions of a window; ``"raw"`` keeps the orientation. ``edge`` is the move's distance
to the nearest edge. Occupied points are skipped as in ``aicup_go.common.board.replay``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from functools import cache
from multiprocessing import Pool

import numpy as np

from aicup_go.common.board import BLACK, WHITE, Board, IllegalMoveError
from aicup_go.common.local import windows
from aicup_go.common.moves import NPTS, PASS, game_points
from aicup_go.common.repro import derive_seed

SEED = 20261001
SIZES = (3, 5, 7, 9, 11)
OPP_SIZES = (3, 5)
TYPES = tuple(f"k{k}" for k in SIZES) + tuple(f"opp{k}" for k in OPP_SIZES)
ORIENTS = ("canonical", "raw")
FIELDS = ("game", "ply", "point", "edge", *TYPES)
OFF = 3
SIDE = 19
# own-perspective codes: 0 empty, 1 own, 2 opponent, 3 off-board
_VIEW = {BLACK: np.array([0, 1, 2, 3], dtype=np.int64),
         WHITE: np.array([0, 2, 1, 3], dtype=np.int64)}
# the 8 symmetries of the square acting on (dy, dx); the first is the identity
_MATS = ((1, 0, 0, 1), (1, 0, 0, -1), (-1, 0, 0, 1), (-1, 0, 0, -1),
         (0, 1, 1, 0), (0, 1, -1, 0), (0, -1, 1, 0), (0, -1, -1, 0))


def window_perms(k: int) -> np.ndarray:
    """``(8, k*k)``: for each symmetry g, the window index of g(cell) for every cell, cells in
    the order of ``aicup_go.common.local.windows``."""
    h = k // 2
    cells = [(dy, dx) for dy in range(-h, h + 1) for dx in range(-h, h + 1)]
    index = {c: i for i, c in enumerate(cells)}
    return np.array([[index[(a * dy + b * dx, c * dy + d * dx)] for dy, dx in cells]
                     for a, b, c, d in _MATS], dtype=np.int64)


@cache
def _tables(k: int) -> np.ndarray:
    """``(k*k*4, 8)`` uint64: row ``cell*4 + code``, column g holds the key of (g(cell), code).
    The hash of a window turned by g is the sum of its rows in column g."""
    rng = np.random.default_rng(derive_seed(SEED, "shape-keys", k))
    base = np.frombuffer(rng.bytes(8 * k * k * 4), dtype=np.uint64).reshape(k * k, 4)
    perm = window_perms(k)
    tab = np.empty((k * k * 4, 8), dtype=np.uint64)
    for g in range(8):
        tab[:, g] = base[perm[g]].reshape(-1)
    return tab


@cache
def _sentinel() -> np.int64:
    rng = np.random.default_rng(derive_seed(SEED, "shape-sentinel"))
    return np.frombuffer(rng.bytes(8), dtype=np.int64)[0]


def _hash(codes: np.ndarray, centres: np.ndarray, k: int, orient: str) -> np.ndarray:
    """Hashes of the k x k windows of ``codes`` (``(n, 362)``) around ``centres``."""
    cells = np.take_along_axis(codes, windows(k // 2)[centres], axis=1)
    rows = cells + 4 * np.arange(k * k, dtype=np.int64)
    tab = _tables(k)
    with np.errstate(over="ignore"):
        if orient == "raw":
            h = tab[rows, 0].sum(axis=1, dtype=np.uint64)
        else:
            h = tab[rows].sum(axis=1, dtype=np.uint64).min(axis=1)
    return h.view(np.int64)


def game_shapes(sgf: str, color: str, orient: str = "canonical") -> dict[str, np.ndarray]:
    """Shapes of the own moves of one game: ``FIELDS`` except ``game``."""
    if orient not in ORIENTS:
        raise ValueError(f"orient must be one of {ORIENTS}")
    own = BLACK if color == "B" else WHITE
    colors, points = game_points(sgf)
    board = Board(SIDE)
    grid = np.zeros(NPTS + 1, dtype=np.uint8)
    grid[NPTS] = OFF
    snaps, plies, moves, anchors = [], [], [], []
    last_opp = PASS
    for ply, (c, p) in enumerate(zip(colors.tolist(), points.tolist())):
        stone = WHITE if c else BLACK
        if p == PASS:
            board.play(stone, None)
        else:
            if stone == own and grid[p] == 0:
                snaps.append(grid.copy())
                plies.append(ply)
                moves.append(p)
                anchors.append(last_opp)
            try:
                res = board.play(stone, p)
            except IllegalMoveError:
                continue
            grid[p] = stone
            for q in res.captured:
                grid[q] = 0
            for q in res.suicide:
                grid[q] = 0
        if stone != own:
            last_opp = p
    n = len(plies)
    mv = np.asarray(moves, dtype=np.int64)
    y, x = np.divmod(mv, SIDE)
    out = {"ply": np.asarray(plies, dtype=np.int16), "point": mv.astype(np.int16),
           "edge": np.minimum(np.minimum(y, x), np.minimum(SIDE - 1 - y, SIDE - 1 - x)
                              ).astype(np.int8)}
    if not n:
        for name in TYPES:
            out[name] = np.zeros(0, dtype=np.int64)
        return out
    codes = _VIEW[own][np.stack(snaps)]
    anchor = np.asarray(anchors, dtype=np.int64)
    has = anchor < NPTS
    for k in SIZES:
        out[f"k{k}"] = _hash(codes, mv, k, orient)
    for k in OPP_SIZES:
        col = np.full(n, _sentinel(), dtype=np.int64)
        if has.any():
            col[has] = _hash(codes[has], anchor[has], k, orient)
        out[f"opp{k}"] = col
    return out


def _chunk(args) -> dict[str, np.ndarray]:
    games, first, orient = args
    parts = []
    for i, (sgf, color) in enumerate(games):
        f = game_shapes(sgf, color, orient)
        f["game"] = np.full(len(f["ply"]), first + i, dtype=np.int64)
        parts.append(f)
    if not parts:
        return _empty()
    return {k: np.concatenate([f[k] for f in parts]) for k in FIELDS}


def _empty() -> dict[str, np.ndarray]:
    dtypes = {"ply": np.int16, "point": np.int16, "edge": np.int8}
    return {k: np.zeros(0, dtype=dtypes.get(k, np.int64)) for k in FIELDS}


def shape_table(games: Sequence[tuple[str, str]], orient: str = "canonical",
                processes: int | None = None) -> dict[str, np.ndarray]:
    """``game_shapes`` for many ``(sgf, colour)`` games, concatenated; ``game`` indexes
    ``games``. Rows are in game order, then move order."""
    games = list(games)
    processes = processes or min(16, os.cpu_count() or 1)
    step = max(1, -(-len(games) // (processes * 8)))
    jobs = [(games[i:i + step], i, orient) for i in range(0, len(games), step)]
    if processes <= 1 or len(games) < 500:
        parts = [_chunk(j) for j in jobs]
    else:
        with Pool(processes) as pool:
            parts = pool.map(_chunk, jobs)
    if not parts:
        return _empty()
    return {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
