"""B0-player: naive Bayes match of the first own moves. Nothing is trained.

Each candidate's 100 reference games give a smoothed table of (move index, point) for the first
``k`` own moves; a question is scored by the log-likelihood of its games under each candidate.
Smoothing pulls every candidate toward the whole pool's table.
"""

from __future__ import annotations

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.features import log_profile, opening_counts, opening_matrix, per_index_prior


class B0Player:
    task = "player"

    def __init__(self, k: int = 8, alpha: float = 20.0) -> None:
        self.k = k
        self.alpha = alpha
        self.name = f"b0-player-k{k}"

    def params(self) -> dict[str, object]:
        return {"k": self.k, "alpha": self.alpha}

    def fit(self, corpus, mask) -> None:  # no training
        return None

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        """Per pool: candidate ids, question ids, and a (questions x candidates) score matrix."""
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            moves = opening_matrix([g.sgf for g in games], [g.color for g in games], self.k)
            owner = np.array([col[g.player_id] for g in games])
            c_ref = np.stack([opening_counts(moves[owner == i], self.k)
                              for i in range(len(cands))])
            lp = log_profile(c_ref, per_index_prior(c_ref.sum(0), self.k), self.k, self.alpha)
            qs = inp.questions[pool]
            c_q = np.stack([opening_counts(opening_matrix(q.sgfs, q.colors, self.k), self.k)
                            for q in qs])
            out[pool] = (cands, [q.question_id for q in qs], c_q @ lp.T)
        return out
