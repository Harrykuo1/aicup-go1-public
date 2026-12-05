"""A pool's first answers decided together, behind a label-free switch; and pool score
normalisation (``snorm_scores``).

If every candidate answers exactly one question, the first answers can be a one-to-one assignment
that maximises the total score (Hungarian algorithm, Kuhn 1955); answers 2-5 keep the member's
order. ``mode="auto"`` assigns only when the pool's ``distinct_first`` and ``mutual_best`` reach
0.97 and 0.92 (one-question-per-candidate pools give 0.98-1.00 and 0.94-0.97).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from aicup_go.bench.evaluate import EpisodeInput

MODES = ("auto", "on", "off")
# A top-k standard deviation is never taken below this share of the pool's median one (on that
# side); it stops a candidate whose top-k scores are all equal from being divided by ~0.
SNORM_FLOOR = 0.01


def switch_statistics(s: np.ndarray) -> dict[str, float]:
    """``s``: (questions, candidates) scores of one pool."""
    first = np.argmax(s, axis=1)
    best_q = np.argmax(s, axis=0)
    return {"distinct_first": len(set(first.tolist())) / len(first),
            "mutual_best": float(np.mean(best_q[first] == np.arange(len(first))))}


def snorm_scores(s: np.ndarray, k: int | None = 10) -> np.ndarray:
    """Pool score normalisation that does not force one question per candidate.

    Each score is standardised twice and the two are averaged (symmetric s-norm, as in speaker
    verification; with ``k`` the adaptive version that uses only the ``k`` largest scores):
    against the question's own top-``k`` scores (its row), and against the candidate's top-``k``
    scores over the pool's questions (its column). A candidate who clearly matches one question
    is marked down on the others. The row part keeps a question's order; the column part is what
    changes it. Unlike ``assigned_scores``, no candidate is forced to answer any number of
    questions. ``k=None`` uses every score. Each standard deviation is floored at
    ``SNORM_FLOOR`` times the median one of its side."""
    if k is not None and k < 1:
        raise ValueError("k: None or at least 1")
    s = np.asarray(s, dtype=np.float64)
    if s.ndim != 2:
        raise ValueError("scores: a (questions, candidates) matrix")
    if s.size == 0:
        return s.copy()
    if not np.isfinite(s).all():
        raise ValueError("scores: not finite")

    def side(top: np.ndarray, axis: int) -> np.ndarray:
        sd = top.std(axis=axis, keepdims=True)
        pos = sd[sd > 0]
        scale = float(np.median(pos)) if pos.size else (float(s.std()) or 1.0)
        return (s - top.mean(axis=axis, keepdims=True)) / (np.maximum(sd, SNORM_FLOOR * scale)
                                                            + 1e-9)

    if k is None:
        return 0.5 * (side(s, 1) + side(s, 0))
    k_r, k_c = min(k, s.shape[1]), min(k, s.shape[0])
    rows = -np.sort(-s, axis=1)[:, :k_r]
    cols = -np.sort(-s, axis=0)[:k_c, :]
    return 0.5 * (side(rows, 1) + side(cols, 0))


def assigned_scores(s: np.ndarray) -> np.ndarray:
    """Scores whose first answers are the one-to-one assignment with the largest total score;
    every other score is unchanged, so answers 2-5 keep the member's order."""
    rows, cols = linear_sum_assignment(-s)
    out = np.array(s, dtype=np.float64, copy=True)
    top = out.max(axis=1)
    out[rows, cols] = top[rows] + np.abs(top[rows]) + 1.0
    return out


class AssignPlayer:
    """Bench method ``assign-player``: ``{"members": [one player method], "mode": ...}``."""

    task = "player"

    def __init__(self, member, member_name: str, mode: str = "auto",
                 min_distinct: float = 0.97, min_mutual: float = 0.92) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.member, self.member_name = member, member_name
        self.mode, self.min_distinct, self.min_mutual = mode, min_distinct, min_mutual
        self.name = "assign-player"
        self.decisions: dict[str, dict] = {}

    @property
    def needs_training_data(self) -> bool:
        return getattr(self.member, "needs_training_data", False)

    def fit(self, corpus, mask) -> None:
        self.member.fit(corpus, mask)

    def params(self) -> dict[str, object]:
        return {"mode": self.mode, "min_distinct": self.min_distinct,
                "min_mutual": self.min_mutual,
                "member": {"method": self.member_name, **self.member.params()}}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        out = {}
        for pool, (cands, qids, s) in self.member.predict(inp).items():
            stats = switch_statistics(s)
            on = self.mode == "on" or (self.mode == "auto"
                                       and stats["distinct_first"] >= self.min_distinct
                                       and stats["mutual_best"] >= self.min_mutual)
            self.decisions[pool] = {**{k: round(v, 4) for k, v in stats.items()},
                                    "assigned": on}
            print(f"assignment {pool}: {self.decisions[pool]}", flush=True)
            out[pool] = (cands, qids, assigned_scores(s) if on else s)
        return out


class SnormPlayer:
    """Bench and upload method ``snorm-player``: one `player` method (usually a
    ``fusion-player``) whose every pool's (questions x candidates) score matrix is replaced by
    ``snorm_scores`` with ``k``. The whole pool must be scored at once: a pool split into batches
    would normalise against the wrong neighbours."""

    task = "player"

    def __init__(self, member, member_name: str, k: int = 10) -> None:
        if member.task != "player":
            raise ValueError("snorm-player wraps a player method")
        self.member, self.member_name, self.k = member, member_name, int(k)
        self.name = "snorm-player"

    @property
    def needs_training_data(self) -> bool:
        return getattr(self.member, "needs_training_data", False)

    def fit(self, corpus, mask) -> None:
        self.member.fit(corpus, mask)

    def params(self) -> dict[str, object]:
        return {"k": self.k, "member": {"method": self.member_name, **self.member.params()}}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        return {pool: (cands, qids, snorm_scores(s, self.k))
                for pool, (cands, qids, s) in self.member.predict(inp).items()}

