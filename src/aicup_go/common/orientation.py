"""Each game's usual orientation: the symmetry that turns a game to the board its opening is most
often played on in the training games (82% put Black's first stone in the top-right).

``Habit`` holds, for each of the first ``plies`` moves, how often each point is played at that
move in a sample of training games (add-one smoothing). ``usual_symmetry`` picks the variant whose
first move is the most usual, ties broken by the following moves and then by
``symmetry.canonical``'s order, so every orientation of a game is turned to the same board.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aicup_go.common.moves import game_points
from aicup_go.common.symmetry import NPTS, TABLES, apply_symmetry

_MOVE = re.compile(r"(;\s*[BW]\s*\[)([a-s]{2})(\])")
_SETUP = re.compile(r"(?<![A-Z])(AB|AW|AE)\s*\[")


@dataclass(frozen=True)
class Habit:
    logp: np.ndarray  # (plies, NPTS + 1): log-probability of each point at each move

    @property
    def plies(self) -> int:
        return len(self.logp)

    def save(self, path: str | Path) -> None:
        np.savez(path, logp=self.logp)

    @classmethod
    def load(cls, path: str | Path) -> Habit:
        return cls(np.load(path)["logp"])


def _cols(points: np.ndarray) -> np.ndarray:
    return np.where((points >= 0) & (points < NPTS), points, NPTS)


def build_habit(sgfs: Iterable[str], plies: int) -> Habit:
    counts = np.ones((plies, NPTS + 1))
    for sgf in sgfs:
        p = game_points(sgf)[1][:plies]
        counts[np.arange(len(p)), _cols(p)] += 1
    return Habit(np.log(counts / counts.sum(axis=1, keepdims=True)))


def usual_symmetry(points: np.ndarray, habit: Habit) -> int:
    """The symmetry (an index of ``symmetry.TABLES``) that turns a game whose moves are
    ``points`` to its usual orientation."""
    p = np.asarray(points)
    if not len(p):
        return 0
    variants = np.stack([apply_symmetry(p, s) for s in range(8)])
    k = min(habit.plies, len(p))
    score = habit.logp[np.arange(k), _cols(variants[:, :k])]
    return min(range(8), key=lambda s: (tuple((-score[s]).tolist()), tuple(variants[s].tolist()),
                                        s))


def turn_sgf(sgf: str, s: int) -> str:
    """The record with every move turned by symmetry ``s`` (passes kept). The official records
    hold only ``SZ``, ``B`` and ``W``; set-up stones would not be turned, so they are refused."""
    if _SETUP.search(sgf):
        raise ValueError("records with set-up stones (AB / AW / AE) are not turned")
    if s == 0:
        return sgf

    def one(m: re.Match) -> str:
        x, y = ord(m[2][0]) - 97, ord(m[2][1]) - 97
        t = int(TABLES[s, y * 19 + x])
        return f"{m[1]}{chr(97 + t % 19)}{chr(97 + t // 19)}{m[3]}"
    return _MOVE.sub(one, sgf)

