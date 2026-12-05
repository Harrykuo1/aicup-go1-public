"""B0-rank baselines: naive Bayes on the first own moves. Nothing is trained by gradient;
tables are counted from the role's training games only.

- ``B0RankLevel`` (``nb_rank``): one table per (colour, level).
- ``B0RankPlayer`` (``nn_player``): one table per (colour, training player with at least
  ``min_games`` games of that colour); predicts the level of the most similar player.
"""

from __future__ import annotations

import os

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.scoring import LEVEL_INDEX, LEVELS
from aicup_go.common.features import log_profile, opening_counts, opening_matrix, per_index_prior

COLORS = ("B", "W")


def _training_moves(corpus, mask, k: int) -> tuple[np.ndarray, np.ndarray]:
    rows = np.flatnonzero(mask)
    moves = opening_matrix([corpus.sgf[r] for r in rows], [corpus.color[r] for r in rows], k,
                           processes=min(16, os.cpu_count() or 1))
    return rows, moves


def _question_counts(inp: EpisodeInput, k: int) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
    out = {}
    for pool, qs in inp.questions.items():
        colors = [q.colors[0] for q in qs]
        c = np.stack([opening_counts(opening_matrix(q.sgfs, q.colors, k), k) for q in qs])
        out[pool] = ([q.question_id for q in qs], colors, c)
    return out


class B0RankLevel:
    task = "rank"
    needs_training_data = True

    def __init__(self, k: int = 12, alpha: float = 20.0) -> None:
        self.k, self.alpha = k, alpha
        self.name = f"b0-rank-level-k{k}"
        self.lp: dict[str, np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"k": self.k, "alpha": self.alpha}

    def fit(self, corpus, mask) -> None:
        rows, moves = _training_moves(corpus, mask, self.k)
        level = np.array([LEVEL_INDEX[corpus.level[r]] for r in rows])
        color = np.array([corpus.color[r] for r in rows])
        for col in COLORS:
            c = np.stack([opening_counts(moves[(color == col) & (level == i)], self.k)
                          for i in range(len(LEVELS))])
            self.lp[col] = log_profile(c, per_index_prior(c.sum(0), self.k), self.k, self.alpha)

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and a (questions x 10 levels) score matrix."""
        out = {}
        for pool, (qids, colors, c) in _question_counts(inp, self.k).items():
            out[pool] = (qids, np.stack([c[i] @ self.lp[colors[i]].T for i in range(len(qids))]))
        return out


class B0RankPlayer:
    task = "rank"
    needs_training_data = True

    def __init__(self, k: int = 12, alpha: float = 20.0, min_games: int = 20) -> None:
        self.k, self.alpha, self.min_games = k, alpha, min_games
        self.name = f"b0-rank-player-k{k}"
        self.lp: dict[str, np.ndarray] = {}
        self.level_of: dict[str, np.ndarray] = {}

    def params(self) -> dict[str, object]:
        return {"k": self.k, "alpha": self.alpha, "min_games": self.min_games}

    def fit(self, corpus, mask) -> None:
        rows, moves = _training_moves(corpus, mask, self.k)
        pids = np.array([corpus.player_id[r] for r in rows])
        color = np.array([corpus.color[r] for r in rows])
        for col in COLORS:
            sel = color == col
            uniq, inverse, n = np.unique(pids[sel], return_inverse=True, return_counts=True)
            keep = np.flatnonzero(n >= self.min_games)
            m = moves[sel]
            flat = (inverse[:, None] * (self.k * 361) + np.arange(self.k)[None, :] * 361 + m)
            c = np.bincount(flat[m >= 0], minlength=len(uniq) * self.k * 361).reshape(
                len(uniq), self.k * 361).astype(np.float64)
            glob = per_index_prior(c.sum(0), self.k)
            self.lp[col] = log_profile(c[keep], glob, self.k, self.alpha)
            lvl = {p: LEVEL_INDEX[corpus.level[r]] for p, r in zip(pids[sel], rows[sel])}
            self.level_of[col] = np.array([lvl[p] for p in uniq[keep]])

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        """Per pool: question ids and (questions x 10) scores; a level's score is its best
        player's log-likelihood."""
        out = {}
        for pool, (qids, colors, c) in _question_counts(inp, self.k).items():
            scores = np.full((len(qids), len(LEVELS)), -np.inf)
            for i, col in enumerate(colors):
                s = self.lp[col] @ c[i]
                np.maximum.at(scores[i], self.level_of[col], s)
            out[pool] = (qids, scores)
        return out
