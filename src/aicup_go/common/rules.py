"""Move windows with Go-rule planes and a local crop, for ``aicup_go.player.seqstyle``.

``rule_windows`` replays a game once and returns, for every own move in ``[lo, hi)``, the 18
planes of ``windows.style_windows``; with ``rules`` 10 more planes from the Go rules (liberties
1/2/3+ of both sides, the simple-ko point, three ladder planes); with ``crop`` the ``crop x crop``
window around the move plus an on-board plane. It imports no torch, so data-loading workers stay
light.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Collection

import numpy as np

from aicup_go.common.board import BLACK, EMPTY, WHITE, Board, IllegalMoveError
from aicup_go.common.moves import PASS, game_points
from aicup_go.common.windows import HISTORY, PLANES, SIZE

RULE_PLANES = 10
LADDER_DEPTH = 120  # levels of the search, each an escape and an atari (two plies)
LADDER_NODES = 100_000  # board copies per question; beyond it the group counts as escaping
CENTRE = (SIZE // 2) * SIZE + SIZE // 2


def _legal_play(board: Board, color: int, point: int) -> bool:
    """Play ``color`` at ``point`` on ``board`` if legal under simple ko and without
    self-capture (the replay board allows both); returns whether it was played."""
    if board.stones[point] != EMPTY or point == board.ko:
        return False
    res = board.play(color, point)
    return not res.suicide


def ladder_captured(board: Board, point: int, depth: int = 0,
                    budget: list[int] | None = None) -> bool:
    """The group at ``point`` has one liberty and its owner is to move. True if every escape
    fails: running at the liberty, or capturing an adjacent attacker group in atari, leaves it
    with one liberty, or with two liberties and an atari that again cannot be escaped. The
    search stops (the group counts as escaping) beyond ``LADDER_DEPTH`` levels or after
    ``LADDER_NODES`` board copies (``budget`` is shared by the whole search)."""
    budget = [LADDER_NODES] if budget is None else budget
    if depth > LADDER_DEPTH or budget[0] <= 0:
        return False
    defender = board.stones[point]
    attacker = BLACK + WHITE - defender
    members, libs = board.group(point)
    options = set(libs)
    nbrs = board._nbrs
    for m in members:
        for q in nbrs[m]:
            if board.stones[q] == attacker:
                _, libs_q = board.group(q)
                if len(libs_q) == 1:
                    options |= libs_q
    for move in sorted(options):
        b = board.copy()
        budget[0] -= 1
        if not _legal_play(b, defender, move):
            continue
        _, libs2 = b.group(point)
        if len(libs2) >= 3:
            return False
        if len(libs2) <= 1:
            continue
        caught = False
        for atari in sorted(libs2):
            b2 = b.copy()
            budget[0] -= 1
            if not _legal_play(b2, attacker, atari):
                continue
            if b2.stones[point] == EMPTY:  # captured outright
                caught = True
                break
            if len(b2.group(point)[1]) == 1 and ladder_captured(b2, point, depth + 1, budget):
                caught = True
                break
        if not caught:
            return False
    return True


def ladder_capturable(board: Board, point: int) -> bool:
    """The group at ``point`` has two liberties and the other side is to move: True if an atari
    on one of them leads to a ladder the group cannot escape. ``board.ko`` binds the attacker
    (the side to move); a caller asking about a side that is not to move clears it first."""
    defender = board.stones[point]
    attacker = BLACK + WHITE - defender
    _, libs = board.group(point)
    budget = [LADDER_NODES]
    for atari in sorted(libs):
        b = board.copy()
        if not _legal_play(b, attacker, atari):
            continue
        if b.stones[point] == EMPTY or (len(b.group(point)[1]) == 1
                                        and ladder_captured(b, point, budget=budget)):
            return True
    return False


def liberty_planes(board: Board, own_code: int) -> np.ndarray:
    """``(10, 19, 19)``: own stones in groups with 1, 2, 3+ liberties, the same for the
    opponent, the simple-ko point (``board.ko``), own stones in atari that cannot escape, own
    stones with two liberties that the opponent could ladder, opponent stones with two liberties
    that the player could ladder; in the windows' orientation (row y at 18 - y). The player
    (``own_code``) is to move."""
    out = np.zeros((RULE_PLANES, SIZE, SIZE), dtype=np.uint8)
    stones = board.stones
    seen = bytearray(SIZE * SIZE)
    for p in range(SIZE * SIZE):
        c = stones[p]
        if c == EMPTY or seen[p]:
            continue
        members, libs = board.group(p)
        own = c == own_code
        bucket = min(len(libs), 3) - 1
        planes = [(0 if own else 3) + bucket]
        if own and len(libs) == 1 and ladder_captured(board, p):
            planes.append(7)
        elif len(libs) == 2:
            if own:
                b = board.copy()
                b.ko = None
                if ladder_capturable(b, p):
                    planes.append(8)
            elif ladder_capturable(board, p):
                planes.append(9)
        for q in members:
            seen[q] = 1
            y, x = divmod(q, SIZE)
            for plane in planes:
                out[plane, SIZE - 1 - y, x] = 1
    if board.ko is not None:
        y, x = divmod(board.ko, SIZE)
        out[6, SIZE - 1 - y, x] = 1
    return out


def crop_at(planes: np.ndarray, point: int, size: int) -> np.ndarray:
    """``(C + 1, size, size)`` window of ``planes`` centred on ``point`` (zeros off the board),
    plus a last plane that is 1 on the board and 0 off it (without it a white window, whose
    colour plane is all zeros, could not tell the edge from empty points)."""
    half = size // 2
    y, x = divmod(CENTRE if point == PASS else point, SIZE)
    row, col = SIZE - 1 - y, x
    padded = np.zeros((planes.shape[0] + 1, SIZE + 2 * half, SIZE + 2 * half),
                      dtype=planes.dtype)
    padded[:-1, half:half + SIZE, half:half + SIZE] = planes
    padded[-1, half:half + SIZE, half:half + SIZE] = 1
    return padded[:, row:row + size, col:col + size]


def rule_windows(sgf: str, color: str, lo: int = 0, hi: int = 60,
                 picks: Collection[int] | None = None, rules: bool = True, crop: int = 0
                 ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """``(full, local, ply)``: ``(n, C, 19, 19)`` uint8 windows (C = 18, or 28 with ``rules``)
    of the own moves in ``[lo, hi)`` (``picks`` as in ``style_windows``), their ``crop``
    windows ``(n, C + 1, crop, crop)`` with the on-board plane last (None when ``crop`` is 0)
    and their ply indices. A move on an occupied point ends the game early, as in
    ``style_windows``."""
    colors, points = game_points(sgf)
    own_code, opp_code = (BLACK, WHITE) if color == "B" else (WHITE, BLACK)
    own = 0 if color == "B" else 1
    channels = PLANES + (RULE_PLANES if rules else 0)
    board = Board(SIZE)
    empty = np.zeros((SIZE, SIZE), dtype=np.uint8)
    buf: deque[np.ndarray] = deque([empty] * HISTORY, maxlen=HISTORY)
    full, local, ply = [], [], []
    k = 0
    for t in range(min(hi, len(points))):
        buf.append(board.as_array()[::-1, :].copy())
        c, p = int(colors[t]), int(points[t])
        if c == own and t >= lo:
            if picks is None or k in picks:
                states = np.stack(buf)
                w = np.zeros((channels, SIZE, SIZE), dtype=np.uint8)
                w[:HISTORY] = states == own_code
                w[HISTORY:2 * HISTORY] = states == opp_code
                w[2 * HISTORY] = 1 if color == "B" else 0
                if p != PASS:
                    y, x = divmod(p, SIZE)
                    w[2 * HISTORY + 1, SIZE - 1 - y, x] = 1
                if rules:
                    w[PLANES:] = liberty_planes(board, own_code)
                full.append(w)
                ply.append(t)
                if crop:
                    local.append(crop_at(w, p, crop))
            k += 1
        try:
            board.play(BLACK if c == 0 else WHITE, None if p == PASS else p)
        except IllegalMoveError:
            break
    if not full:
        f = np.zeros((0, channels, SIZE, SIZE), dtype=np.uint8)
        return (f, (np.zeros((0, channels + 1, crop, crop), dtype=np.uint8) if crop else None),
                np.zeros(0, dtype=np.int64))
    return np.stack(full), (np.stack(local) if crop else None), np.array(ply, dtype=np.int64)


def rule_windows_job(job: tuple) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """``rule_windows(sgf, color, lo, hi, None, rules, crop)`` for ``Pool.imap``."""
    sgf, color, lo, hi, rules, crop = job
    return rule_windows(sgf, color, lo, hi, rules=rules, crop=crop)


def pack(x: np.ndarray | None) -> tuple | None:
    """A 0/1 uint8 array as bits (eight times smaller to send between processes)."""
    return None if x is None else (np.packbits(x, axis=None), x.shape)


def unpack(packed: tuple | None) -> np.ndarray | None:
    if packed is None:
        return None
    bits, shape = packed
    return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape)


def packed_windows_job(job: tuple) -> tuple:
    """``rule_windows_job`` with the windows packed (every plane is 0/1); ``unpack`` them."""
    full, local, ply = rule_windows_job(job)
    return pack(full), pack(local), ply
