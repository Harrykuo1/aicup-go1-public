"""The handicap field as a `player` member (``hd``).

Whether a player's games carry ``HD[1]`` (or more) is a habit, so per pool each candidate gets
the share of its reference games in each category (0, 1, 2 or more) per colour, shrunk toward its
both-colour share (``a1``) and that toward the pool's (``a2``). A question's score is the sum of
its games' log probabilities under the candidate's shares.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Sequence

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput

HD = re.compile(r"HD\[(\d+)\]")


def hd_of(sgf: str) -> int:
    m = HD.search(sgf)
    return int(m.group(1)) if m else 0


def category(h: int) -> int:
    return 0 if h <= 0 else (1 if h == 1 else 2)


def hd_scores(cands: Sequence[str], cand_games: dict[str, list[tuple[int, str]]],
              q_games: Sequence[Sequence[tuple[int, str]]], a1: float = 2.0, a2: float = 4.0
              ) -> np.ndarray:
    """``cand_games[c]`` = [(category, colour)], ``q_games[q]`` = [(category, colour)] ->
    ``(questions, candidates)`` log likelihoods."""
    pool = Counter(k for gs in cand_games.values() for k, _ in gs)
    p0 = np.array([pool[k] + 1 for k in range(3)], float)
    p0 /= p0.sum()
    logp = {}
    for c in cands:
        gs = cand_games[c]
        both = np.array([sum(1 for k, _ in gs if k == j) for j in range(3)], float)
        pc = (both + a2 * p0) / (len(gs) + a2)
        for col in "BW":
            n = np.array([sum(1 for k, cl in gs if k == j and cl == col) for j in range(3)], float)
            logp[(c, col)] = np.log((n + a1 * pc) / (n.sum() + a1))
    return np.array([[sum(logp[(c, col)][k] for k, col in qg) for c in cands] for qg in q_games])


def canon_lookup(path: str) -> Callable[[str], int]:
    """A record's HD from ``submit.canon``'s ``canon.json`` (keyed by the HD-free record text);
    a record it does not list had no HD (0)."""
    import json
    from pathlib import Path

    from aicup_go.submit.canon import game_key

    table = json.loads(Path(path).read_text(encoding="utf-8"))["hd"]
    return lambda sgf: int(table.get(game_key(sgf), 0))


class HDPoolMember:
    """Bench predictor (method ``hd``). ``hd`` reads a game's handicap from its SGF."""

    task = "player"

    def __init__(self, a1: float = 2.0, a2: float = 4.0,
                 hd: Callable[[str], int] = hd_of) -> None:
        self.a1, self.a2, self.hd = float(a1), float(a2), hd
        self.name = "hd"

    def params(self) -> dict[str, object]:
        return {"a1": self.a1, "a2": self.a2}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            cg: dict[str, list[tuple[int, str]]] = {c: [] for c in cands}
            for g in sorted(games, key=lambda g: (g.player_id, g.game_id)):
                cg[g.player_id].append((category(self.hd(g.sgf)), g.color))
            qs = inp.questions[pool]
            qg = [[(category(self.hd(s)), c) for s, c in zip(q.sgfs, q.colors)] for q in qs]
            out[pool] = (cands, [q.question_id for q in qs],
                         hd_scores(cands, cg, qg, self.a1, self.a2))
        return out
