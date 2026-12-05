"""Go board for replaying game records: captures, self-capture and simple ko.

Conventions follow sgfmill so the two can be compared move by move: self-capture is allowed
(the suicided group is removed), and the simple ko point is reported but not enforced.
Points are flat indices ``y * size + x`` (see ``aicup_go.common.sgf``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache

import numpy as np

from aicup_go.common.sgf import Game

EMPTY, BLACK, WHITE = 0, 1, 2
COLOR_CODE = {"B": BLACK, "W": WHITE}


class IllegalMoveError(ValueError):
    """The move is on an occupied point, so it cannot be applied."""


@cache
def neighbors(size: int) -> tuple[tuple[int, ...], ...]:
    table = []
    for point in range(size * size):
        y, x = divmod(point, size)
        adj = []
        if y > 0:
            adj.append(point - size)
        if y < size - 1:
            adj.append(point + size)
        if x > 0:
            adj.append(point - 1)
        if x < size - 1:
            adj.append(point + 1)
        table.append(tuple(adj))
    return tuple(table)


@dataclass(frozen=True)
class MoveResult:
    captured: tuple[int, ...] = ()  # opponent stones removed by the move
    suicide: tuple[int, ...] = ()  # own stones removed by a self-capture
    ko_violation: bool = False  # the move immediately retook a simple ko
    ko: int | None = None  # point the opponent may not play next under simple ko


class Board:
    __slots__ = ("_nbrs", "ko", "size", "stones")

    def __init__(self, size: int = 19) -> None:
        self.size = size
        self.stones = bytearray(size * size)
        self.ko: int | None = None
        self._nbrs = neighbors(size)

    def copy(self) -> Board:
        other = Board(self.size)
        other.stones[:] = self.stones
        other.ko = self.ko
        return other

    def as_array(self) -> np.ndarray:
        """Board as a (size, size) uint8 array indexed [y, x]; 0 empty, 1 black, 2 white."""
        return np.frombuffer(bytes(self.stones), dtype=np.uint8).reshape(self.size, self.size)

    def group(self, point: int) -> tuple[list[int], set[int]]:
        """Stones of the group containing ``point`` and the group's liberties."""
        stones = self.stones
        color = stones[point]
        nbrs = self._nbrs
        members = [point]
        seen = {point}
        liberties: set[int] = set()
        i = 0
        while i < len(members):
            for q in nbrs[members[i]]:
                c = stones[q]
                if c == EMPTY:
                    liberties.add(q)
                elif c == color and q not in seen:
                    seen.add(q)
                    members.append(q)
            i += 1
        return members, liberties

    def _has_liberty(self, point: int) -> bool:
        stones = self.stones
        color = stones[point]
        nbrs = self._nbrs
        stack = [point]
        seen = {point}
        while stack:
            for q in nbrs[stack.pop()]:
                c = stones[q]
                if c == EMPTY:
                    return True
                if c == color and q not in seen:
                    seen.add(q)
                    stack.append(q)
        return False

    def _remove(self, members: Iterable[int]) -> None:
        stones = self.stones
        for q in members:
            stones[q] = EMPTY

    def setup(self, black: Iterable[int] = (), white: Iterable[int] = (),
              empty: Iterable[int] = ()) -> bool:
        """Apply SGF AB/AW/AE setup, then remove groups without liberties (like sgfmill).

        Returns whether the position was legal as specified.
        """
        for point in black:
            self.stones[point] = BLACK
        for point in white:
            self.stones[point] = WHITE
        for point in empty:
            self.stones[point] = EMPTY
        legal = True
        for point in range(self.size * self.size):
            if self.stones[point] != EMPTY and not self._has_liberty(point):
                members, _ = self.group(point)
                self._remove(members)
                legal = False
        self.ko = None
        return legal

    def play(self, color: int, point: int | None) -> MoveResult:
        """Play ``color`` (BLACK or WHITE) at ``point``; ``None`` is a pass."""
        if point is None:
            self.ko = None
            return MoveResult()
        stones = self.stones
        if stones[point] != EMPTY:
            raise IllegalMoveError(f"point {point} is occupied")
        ko_violation = point == self.ko
        stones[point] = color
        opponent = BLACK + WHITE - color
        captured: list[int] = []
        for q in self._nbrs[point]:
            if stones[q] == opponent and not self._has_liberty(q):
                members, _ = self.group(q)
                self._remove(members)
                captured.extend(members)
        suicide: tuple[int, ...] = ()
        ko = None
        members, liberties = self.group(point)
        if not liberties:
            self._remove(members)
            suicide = tuple(members)
        elif len(captured) == 1 and len(members) == 1 and liberties == {captured[0]}:
            ko = captured[0]
        self.ko = ko
        return MoveResult(tuple(captured), suicide, ko_violation, ko)


@dataclass(frozen=True)
class ReplayStats:
    n_moves: int
    n_passes: int
    n_captured: int
    # (move index, kind) with kind in: "occupied" (move skipped), "suicide", "ko",
    # "order" (same color twice in a row, or the first move is not black).
    anomalies: tuple[tuple[int, str], ...]


MoveCallback = Callable[[int, int, int | None, MoveResult, Board], None]


def replay(game: Game, on_move: MoveCallback | None = None) -> tuple[Board, ReplayStats]:
    """Replay a game's main line and report anomalies instead of failing on them."""
    board = Board(game.size)
    if game.setup:
        board.setup(game.setup.get("AB", ()), game.setup.get("AW", ()), game.setup.get("AE", ()))
    anomalies: list[tuple[int, str]] = []
    n_passes = 0
    n_captured = 0
    previous = None
    for index, (color_name, point) in enumerate(game.moves):
        color = COLOR_CODE[color_name]
        if color == previous or (previous is None and color != BLACK and not game.setup):
            anomalies.append((index, "order"))
        previous = color
        if point is None:
            n_passes += 1
        try:
            result = board.play(color, point)
        except IllegalMoveError:
            anomalies.append((index, "occupied"))
            continue
        n_captured += len(result.captured)
        if result.suicide:
            anomalies.append((index, "suicide"))
        if result.ko_violation:
            anomalies.append((index, "ko"))
        if on_move is not None:
            on_move(index, color, point, result, board)
    stats = ReplayStats(len(game.moves), n_passes, n_captured, tuple(anomalies))
    return board, stats
