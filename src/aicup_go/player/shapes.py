"""Local shapes as tokens, read by counting (`player`).

Every own move becomes the hash of its k x k window (``common.shapes``), optionally with its edge
distance. A question's score for a candidate is the summed log-likelihood ratio of its tokens,
log((n_ct + a p_t) / (N_c + a)) - log(p_t), against the pool's model; several sizes are combined
by ``"sum"`` or ``"backoff"``, and ``burst`` damps tokens repeated within one game.
"""

from __future__ import annotations

import hashlib

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.repro import derive_seed
from aicup_go.common.shapes import SEED, SIZES, shape_table

COMBINES = ("sum", "backoff")
OOVS = ("drop", "keep")
EDGE_CAP = 9


def _edge_keys() -> np.ndarray:
    rng = np.random.default_rng(derive_seed(SEED, "edge-keys"))
    return np.frombuffer(rng.bytes(8 * (EDGE_CAP + 1)), dtype=np.int64).copy()


EDGE_KEYS = _edge_keys()


def burst_weights(tokens: np.ndarray, beta: float) -> np.ndarray:
    """Per move of one game: ``r**beta - (r-1)**beta`` for the r-th move with its token."""
    if len(tokens) == 0:
        return np.zeros(0)
    order = np.argsort(tokens, kind="stable")
    st = tokens[order]
    starts = np.concatenate([[0], np.flatnonzero(st[1:] != st[:-1]) + 1])
    run = np.repeat(np.arange(len(starts)), np.diff(np.append(starts, len(st))))
    r = (np.arange(len(st)) - starts[run] + 1).astype(np.float64)
    out = np.empty(len(st))
    out[order] = r ** beta - (r - 1) ** beta
    return out


class LocalShapePlayer:
    """Bench method for local-shape tokens. A token no candidate of the pool used is dropped
    (``oov="drop"``) or kept (``"keep"``: it adds ``log(a) - log(N_c + a)``). ``"backoff"``: each
    query move uses the largest size whose shape appears at least ``backoff_m`` times in the pool.
    ``burst``: within one query game the r-th move with the same token counts
    ``r**burst - (r-1)**burst`` (a shape repeated inside one game is mostly the position's doing;
    Madsen, Kauchak and Elkan 2005)."""

    task = "player"

    def __init__(self, sizes: tuple[int, ...] | list[int] = (3, 5, 7, 9), combine: str = "sum",
                 a: float | list[float] = 20.0, oov: str = "drop", min_ply: int = 0,
                 max_ply: int | None = None, edge: bool = True, orient: str = "canonical",
                 backoff_m: int = 10, weights: list[float] | None = None,
                 shuffle_refs: bool = False, processes: int | None = None,
                 burst: float = 1.0) -> None:
        self.sizes = tuple(int(k) for k in sizes)
        if not self.sizes or any(k not in SIZES for k in self.sizes):
            raise ValueError(f"sizes must be among {SIZES}")
        if combine not in COMBINES:
            raise ValueError(f"combine must be one of {COMBINES}")
        if oov not in OOVS:
            raise ValueError(f"oov must be one of {OOVS}")
        a_list = [float(a)] * len(self.sizes) if np.isscalar(a) else [float(x) for x in a]
        if len(a_list) != len(self.sizes) or min(a_list) <= 0:
            raise ValueError("a: one positive value, or one per size")
        if weights is not None and len(weights) != len(self.sizes):
            raise ValueError("weights: one per size")
        self.combine, self.a, self.oov = combine, a_list, oov
        self.min_ply, self.max_ply = int(min_ply), None if max_ply is None else int(max_ply)
        self.edge, self.orient, self.backoff_m = bool(edge), orient, int(backoff_m)
        self.weights = [1.0] * len(self.sizes) if weights is None else [float(w) for w in weights]
        self.shuffle_refs, self.processes = shuffle_refs, processes
        if not 0 < burst <= 1:
            raise ValueError("burst must be in (0, 1]")
        self.burst = float(burst)
        self.name = "shapes"
        self._cache: dict[bytes, dict[str, np.ndarray]] = {}

    def params(self) -> dict[str, object]:
        return {"sizes": list(self.sizes), "combine": self.combine, "a": self.a, "oov": self.oov,
                "min_ply": self.min_ply, "max_ply": self.max_ply, "edge": self.edge,
                "orient": self.orient, "backoff_m": self.backoff_m, "weights": self.weights,
                "shuffle_refs": self.shuffle_refs, "burst": self.burst}

    def fit(self, corpus, mask) -> None:  # nothing is trained
        return None

    # ---- tokens ----------------------------------------------------------------------------

    def _tokens(self, games: list[tuple[str, str]]) -> list[dict[str, np.ndarray]]:
        """Per game: the kept moves' tokens of every size (``k{size}``), cached by content."""
        keys = [hashlib.blake2b(s.encode(), digest_size=16).digest() + c.encode()
                for s, c in games]
        todo = {k: g for k, g in zip(keys, games) if k not in self._cache}
        if todo:
            order = list(todo)
            tab = shape_table([todo[k] for k in order], self.orient, self.processes)
            keep = tab["ply"] >= self.min_ply
            if self.max_ply is not None:
                keep &= tab["ply"] < self.max_ply
            game = tab["game"][keep]
            bounds = np.searchsorted(game, np.arange(len(order) + 1))
            edge = EDGE_KEYS[np.minimum(tab["edge"][keep], EDGE_CAP)] if self.edge else 0
            cols = {}
            with np.errstate(over="ignore"):
                for k in self.sizes:
                    cols[k] = tab[f"k{k}"][keep] + edge
            for i, key in enumerate(order):
                lo, hi = bounds[i], bounds[i + 1]
                self._cache[key] = {k: cols[k][lo:hi] for k in self.sizes}
        return [self._cache[k] for k in keys]

    # ---- scoring ---------------------------------------------------------------------------

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        """Per pool: candidate ids, question ids, and a (questions x candidates) score matrix."""
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            owner = np.array([col[g.player_id] for g in games])
            if self.shuffle_refs:  # negative control: break the link between games and people
                owner = np.random.default_rng(0).permutation(owner)
            ref_tokens = self._tokens([(g.sgf, g.color) for g in games])
            lens = np.array([len(t[self.sizes[0]]) for t in ref_tokens])
            ref_owner = np.repeat(owner, lens)
            models = [self._model(np.concatenate([t[k] for t in ref_tokens]), ref_owner,
                                  len(cands)) for k in self.sizes]
            qs = inp.questions[pool]
            scores = np.zeros((len(qs), len(cands)))
            for i, q in enumerate(qs):
                scores[i] = self._question(models, self._tokens(list(zip(q.sgfs, q.colors))),
                                           len(cands))
            out[pool] = (cands, [q.question_id for q in qs], scores)
        return out

    def _question(self, models: list[dict[str, np.ndarray]], toks: list[dict[str, np.ndarray]],
                  n_cand: int) -> np.ndarray:
        """One question's scores from its games' tokens (per game, per size)."""
        per_size = [np.concatenate([t[k] for t in toks]) for k in self.sizes]
        move_w = None
        burst = getattr(self, "burst", 1.0)  # a subclass may have no burst
        if burst != 1.0:
            move_w = [np.concatenate([burst_weights(t[k], burst) for t in toks])
                      for k in self.sizes]
        return self._score(models, per_size, n_cand, move_w)

    @staticmethod
    def _model(tokens: np.ndarray, owner: np.ndarray, n_cand: int) -> dict[str, np.ndarray]:
        vocab, inv = np.unique(tokens, return_inverse=True)
        pairs, pair_counts = np.unique(inv.astype(np.int64) * n_cand + owner, return_counts=True)
        pool = np.bincount(inv, minlength=len(vocab)).astype(np.float64)
        return {"vocab": vocab, "pairs": pairs, "pair_counts": pair_counts.astype(np.float64),
                "p": pool / max(pool.sum(), 1.0), "pool": pool,
                "n_c": np.bincount(owner, minlength=n_cand).astype(np.float64)}

    def _terms(self, m: dict[str, np.ndarray], tokens: np.ndarray, a: float, n_cand: int
               ) -> tuple[np.ndarray, np.ndarray]:
        """``(n_cand, len(tokens))`` per-move log-likelihood ratios (0 for dropped tokens) and
        whether each token is in the pool's vocabulary."""
        vocab = m["vocab"]
        idx = np.minimum(np.searchsorted(vocab, tokens), max(len(vocab) - 1, 0))
        known = vocab[idx] == tokens if len(vocab) else np.zeros(len(tokens), dtype=bool)
        terms = np.zeros((n_cand, len(tokens)))
        log_den = np.log(m["n_c"] + a)
        if known.any():
            ut, back = np.unique(idx[known], return_inverse=True)
            lo = np.searchsorted(m["pairs"], ut * n_cand)
            hi = np.searchsorted(m["pairs"], (ut + 1) * n_cand)
            lens = hi - lo
            starts = np.repeat(lo - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens) \
                + np.arange(lens.sum())
            cols = np.repeat(np.arange(len(ut)), lens)
            counts = np.zeros((n_cand, len(ut)))
            counts[m["pairs"][starts] - ut[cols] * n_cand, cols] = m["pair_counts"][starts]
            p = m["p"][ut]
            per_token = np.log(counts + a * p) - log_den[:, None] - np.log(p)
            terms[:, known] = per_token[:, back]
        if self.oov == "keep" and (~known).any():
            terms[:, ~known] = (np.log(a) - log_den)[:, None]
        return terms, known

    def _score(self, models: list[dict[str, np.ndarray]], tokens: list[np.ndarray],
               n_cand: int, move_w: list[np.ndarray] | None = None) -> np.ndarray:
        if move_w is None:
            move_w = [None] * len(tokens)
        if self.combine == "sum":
            return sum(w * (self._terms(m, t, a, n_cand)[0] if mw is None
                            else self._terms(m, t, a, n_cand)[0] * mw).sum(axis=1)
                       for m, t, a, w, mw in zip(models, tokens, self.a, self.weights, move_w))
        # backoff: each move uses the largest size whose shape is common enough in the pool
        n = len(tokens[0])
        chosen = np.zeros((n_cand, n))
        done = np.zeros(n, dtype=bool)
        for j in range(len(self.sizes) - 1, -1, -1):
            m, t = models[j], tokens[j]
            if len(m["vocab"]):
                idx = np.minimum(np.searchsorted(m["vocab"], t), len(m["vocab"]) - 1)
                common = (m["vocab"][idx] == t) & (m["pool"][idx] >= self.backoff_m)
            else:
                common = np.zeros(n, dtype=bool)
            use = ~done & (common if j else np.ones(n, dtype=bool))
            if use.any():
                chosen[:, use] = self._terms(m, t[use], self.a[j], n_cand)[0]
                if move_w[j] is not None:
                    chosen[:, use] *= move_w[j][use]
                done |= use
        return chosen.sum(axis=1)
