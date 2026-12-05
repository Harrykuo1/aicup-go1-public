"""Move sequences of whole games as point arrays, and a per-game board orientation.

Points are flat indices ``y * 19 + x`` (``PASS`` for a pass), read by a regular expression that
is much faster than the full parser (``readings_differ`` reports records the two read differently).
Orientation modes: ``raw`` (as recorded), ``canonical`` (the symmetry that makes the player's own
moves lexicographically smallest, ``symmetry.canonical``) and ``random`` (a symmetry picked from
a hash of the SGF text, so it does not depend on file or row order).
"""

from __future__ import annotations

import hashlib
import re

import numpy as np

from aicup_go.common.symmetry import apply_symmetry, canonical

PASS = 361
NPTS = 361
ORIENTATIONS = ("raw", "canonical", "random")
# Offsets between two points: within +-REL_SPAN lines on both axes, else "far"; "none" when
# there is no reference point (first move, pass).
REL_SPAN = 4
REL_FAR = (2 * REL_SPAN + 1) ** 2  # 81
REL_NONE = REL_FAR + 1
REL_CODES = REL_NONE + 1  # 83
_MOVE = re.compile(r";\s*([BW])\s*\[([a-t]{2})?\]")


def game_points(sgf: str) -> tuple[np.ndarray, np.ndarray]:
    """``(colors, points)``: 0 for black and 1 for white, and the point of every move."""
    moves = _MOVE.findall(sgf)
    colors = np.fromiter((c == "W" for c, _ in moves), dtype=np.int8, count=len(moves))
    points = np.fromiter(
        ((ord(xy[1]) - 97) * 19 + ord(xy[0]) - 97 if xy and xy != "tt" else PASS
         for _, xy in moves), dtype=np.int16, count=len(moves))
    return colors, points


def readings_differ(sgf: str) -> str | None:
    """Where the fast reading (``game_points``) and the full parser (``common.sgf``) disagree on
    a record, or ``None``. Some components read records with the parser and others with the
    expression, so a record the two read differently would reach them as different games:
    set-up stones, a first move in the root node, extra properties before a move, variations."""
    from aicup_go.common.sgf import SGFError, parse_sgf

    try:
        game = parse_sgf(sgf)
    except SGFError as exc:
        return f"the parser refuses it: {exc}"
    if game.size != 19:
        return f"board size {game.size}"
    if game.setup:
        return f"set-up stones {sorted(game.setup)}"
    colors, points = game_points(sgf)
    full = [(c, PASS if p is None else p) for c, p in game.moves]
    fast = [("BW"[c], int(p)) for c, p in zip(colors, points)]
    if fast != full:
        k = next((i for i, (a, b) in enumerate(zip(fast, full)) if a != b), min(len(fast), len(full)))
        return f"{len(fast)} moves read fast, {len(full)} by the parser; first difference at move {k + 1}"
    return None


def offset_code(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Code of point ``a`` relative to point ``b`` (``REL_NONE`` where ``valid`` is false or
    either point is a pass)."""
    ya, xa = np.divmod(np.asarray(a, dtype=np.int32), 19)
    yb, xb = np.divmod(np.asarray(b, dtype=np.int32), 19)
    dy, dx = ya - yb, xa - xb
    near = (np.abs(dx) <= REL_SPAN) & (np.abs(dy) <= REL_SPAN)
    code = np.where(near, (dy + REL_SPAN) * (2 * REL_SPAN + 1) + dx + REL_SPAN, REL_FAR)
    return np.where(valid & (np.asarray(a) < NPTS) & (np.asarray(b) < NPTS), code, REL_NONE)


def game_symmetry(sgf: str, colors: np.ndarray, points: np.ndarray, own: int,
                  mode: str) -> int:
    """The symmetry applied to one game under an orientation mode."""
    if mode == "raw":
        return 0
    if mode == "random":
        return hashlib.blake2b(sgf.encode(), digest_size=8).digest()[0] % 8
    if mode == "canonical":
        own_moves = points[colors == own]
        own_moves = own_moves[own_moves != PASS]
        if len(own_moves) == 0:
            return 0
        return int(canonical(own_moves[None, :])[1][0])
    raise ValueError(f"unknown orientation {mode!r}; choose from {ORIENTATIONS}")


def oriented_points(sgf: str, own: int, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """``game_points`` with the game's board turned by its orientation mode."""
    colors, points = game_points(sgf)
    s = game_symmetry(sgf, colors, points, own, mode)
    return colors, (apply_symmetry(points, s) if s else points)
