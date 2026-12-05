"""Several `rank` methods combined: a log-linear mix of their level probabilities,
log p = sum_i w_i * log p_i (+ a constant), renormalised over the ten levels.

Each member's probabilities are floored before the log, at 1e-12 unless ``floors`` gives one per
member. The expected-score choice (``rank.decision``) is applied to the saved probabilities.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput


def combine(probs: Sequence[np.ndarray], weights: Sequence[float],
            floors: Sequence[float] | None = None) -> np.ndarray:
    floors = [1e-12] * len(probs) if floors is None else floors
    logp = sum(w * np.log(np.clip(np.asarray(p, dtype=np.float64), f, None))
               for p, w, f in zip(probs, weights, floors))
    logp = logp - logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


class LogLinearFusion:
    task = "rank"

    def __init__(self, members: Sequence[object], weights: Sequence[float],
                 names: Sequence[str], floors: Sequence[float] | None = None) -> None:
        if len(members) != len(weights) or len(members) < 2:
            raise ValueError("a fusion needs at least two members, one weight each")
        if floors is not None and (len(floors) != len(members) or min(floors) <= 0):
            raise ValueError("floors: one positive floor per member")
        self.members, self.weights, self.names = list(members), list(weights), list(names)
        self.floors = None if floors is None else [float(f) for f in floors]
        self.name = "fusion-rank"

    @property
    def needs_training_data(self) -> bool:
        return any(getattr(m, "needs_training_data", False) for m in self.members)

    def fit(self, corpus, mask) -> None:
        for m in self.members:
            if getattr(m, "needs_training_data", False):
                m.fit(corpus, mask)

    def params(self) -> dict[str, object]:
        out: dict[str, object] = {"weights": self.weights}
        if self.floors is not None:
            out["floors"] = self.floors
        out["members"] = [{"method": n, **m.params()} for n, m in zip(self.names, self.members)]
        return out

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], np.ndarray]]:
        results = [m.predict(inp) for m in self.members]
        out = {}
        for pool in results[0]:
            qids = list(results[0][pool][0])
            for r in results[1:]:
                if list(r[pool][0]) != qids:
                    raise ValueError("fusion members disagree on questions")
            for n, r in zip(self.names, results):  # no member may pass NaN on
                if not np.isfinite(np.asarray(r[pool][1], dtype=np.float64)).all():
                    raise ValueError(f"fusion member {n}: non-finite scores in pool {pool}")
            out[pool] = (qids, combine([r[pool][1] for r in results], self.weights,
                                       self.floors))
        return out
