"""Several `player` methods combined.

Every member scores the candidates of each question; each member's scores are standardised
across the question's candidates (z-scores, population SD; a question whose scores are all equal
gets zeros) and the z-scores are added with fixed weights.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput


def zscore_rows(s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    sd = s.std(axis=1, keepdims=True)
    return np.where(sd > 0, (s - s.mean(axis=1, keepdims=True)) / np.where(sd > 0, sd, 1.0), 0.0)


def combine(scores: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    return sum(w * zscore_rows(s) for s, w in zip(scores, weights))


class ScoreFusion:
    task = "player"

    def __init__(self, members: Sequence[object], weights: Sequence[float],
                 names: Sequence[str]) -> None:
        if len(members) != len(weights) or len(members) < 2:
            raise ValueError("a fusion needs at least two members, one weight each")
        self.members, self.weights, self.names = list(members), list(weights), list(names)
        self.name = "fusion-player"

    @property
    def needs_training_data(self) -> bool:
        return any(getattr(m, "needs_training_data", False) for m in self.members)

    def fit(self, corpus, mask) -> None:
        for m in self.members:
            if getattr(m, "needs_training_data", False):
                m.fit(corpus, mask)

    def params(self) -> dict[str, object]:
        return {"weights": self.weights,
                "members": [{"method": n, **m.params()} for n, m in zip(self.names, self.members)]}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        results = [m.predict(inp) for m in self.members]
        out = {}
        for pool in results[0]:
            cands, qids, _ = results[0][pool]
            for r in results[1:]:
                if list(r[pool][0]) != list(cands) or list(r[pool][1]) != list(qids):
                    raise ValueError("fusion members disagree on candidates or questions")
            for n, r in zip(self.names, results):  # z-scores would silently zero a NaN
                if not np.isfinite(np.asarray(r[pool][2], dtype=np.float64)).all():
                    raise ValueError(f"fusion member {n}: non-finite scores in pool {pool}")
            out[pool] = (cands, qids, combine([r[pool][2] for r in results], self.weights))
        return out
