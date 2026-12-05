"""A variable-order Markov model of each candidate's own moves (as in authorship attribution).

Streams: ``abs`` (the point, with the move index as context; ``abs_context="opp"`` adds the
opponent's previous move) and ``rel`` (offsets from the opponent's and the player's previous
moves, with a move-number bucket). Each candidate's model backs off order k to k-1 and order 0 to
the pool's model (PPM-style Dirichlet smoothing); a question scores a candidate by the summed
log-likelihood ratio against the pool model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.counts import CountTable
from aicup_go.common.moves import (
    NPTS,
    ORIENTATIONS,
    PASS,
    REL_CODES,
    offset_code,
    oriented_points,
)

PLY_EDGES = np.array([30, 60, 100, 150])
ABS_BUCKETS = 17
ABS_CONTEXTS = ("index", "opp")
MAX_ORDER = 3


@dataclass(frozen=True)
class Stream:
    n_sym: int  # symbols that can be predicted (the uniform floor of the pool model)
    start: int  # context filler before the first symbol

    @property
    def vocab(self) -> int:
        return max(self.n_sym, self.start) + 1


STREAMS = {"abs": Stream(NPTS, NPTS + 1), "rel": Stream(REL_CODES * REL_CODES,
                                                         REL_CODES * REL_CODES)}


def game_streams(colors: np.ndarray, points: np.ndarray, own: int, k_abs: int | None,
                 skip_first: int, abs_context: str = "index"
                 ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Per stream: ``(bucket, symbol)`` arrays of one game's own moves, in order. Moves before
    ply ``skip_first`` (0-based, both colours counted) are dropped."""
    plies = np.flatnonzero(colors == own)
    idx = np.arange(len(plies))
    keep = plies >= skip_first
    keep_abs = keep & (idx < k_abs) if k_abs is not None else keep
    mine = points[plies]
    prev, prev2 = np.maximum(plies - 1, 0), np.maximum(plies - 2, 0)
    opp_ok = (plies >= 1) & (colors[prev] != own)
    own_ok = (plies >= 2) & (colors[prev2] == own)
    bucket = np.minimum(idx, ABS_BUCKETS - 1).astype(np.int64)
    if abs_context == "opp":  # the opponent's previous point; PASS stands for "none"
        bucket = bucket * (NPTS + 1) + np.where(opp_ok, points[prev], PASS).astype(np.int64)
    out = {"abs": (bucket[keep_abs], mine[keep_abs])}
    rel = (offset_code(mine, points[prev], opp_ok) * REL_CODES
           + offset_code(mine, points[prev2], own_ok))
    out["rel"] = (np.searchsorted(PLY_EDGES, plies, side="right")[keep], rel[keep])
    return out


def context_keys(bucket: np.ndarray, sym: np.ndarray, stream: Stream,
                 order: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Context ids and (context, symbol) ids for orders 0..order of one symbol sequence.
    The order-k context is the bucket and the k previous symbols."""
    sym = sym.astype(np.int64)
    h = bucket.astype(np.int64)
    ctxs, keys = [h], [h * stream.vocab + sym]
    for k in range(1, order + 1):
        prev = np.concatenate([np.full(k, stream.start, dtype=np.int64), sym])[:len(sym)]
        h = h * stream.vocab + prev
        ctxs.append(h)
        keys.append(h * stream.vocab + sym)
    return ctxs, keys


class NgramPlayer:
    task = "player"

    def __init__(self, streams: tuple[str, ...] | list[str] = ("abs", "rel"), order: int = 2,
                 k_abs: int | None = 8, skip_first: int = 0, orient: str = "raw",
                 alphas: tuple[float, ...] | list[float] = (20.0, 10.0, 10.0),
                 rel_weight: float = 1.0, shuffle_refs: bool = False,
                 abs_context: str = "index") -> None:
        if not streams or set(streams) - set(STREAMS):
            raise ValueError(f"streams must be a subset of {sorted(STREAMS)}")
        if orient not in ORIENTATIONS:
            raise ValueError(f"orient must be one of {ORIENTATIONS}")
        if abs_context not in ABS_CONTEXTS:
            raise ValueError(f"abs_context must be one of {ABS_CONTEXTS}")
        if not 0 <= order <= MAX_ORDER or len(alphas) <= order:
            raise ValueError(f"order must be 0..{MAX_ORDER} with one alpha per order")
        self.streams = tuple(streams)
        self.order = order
        self.k_abs = k_abs
        self.skip_first = skip_first
        self.orient = orient
        self.alphas = tuple(float(a) for a in alphas[:order + 1])
        self.rel_weight = float(rel_weight)
        self.shuffle_refs = shuffle_refs
        self.abs_context = abs_context
        self.name = "pd"

    def params(self) -> dict[str, object]:
        return {"streams": list(self.streams), "order": self.order, "k_abs": self.k_abs,
                "skip_first": self.skip_first, "orient": self.orient,
                "alphas": list(self.alphas), "rel_weight": self.rel_weight,
                "shuffle_refs": self.shuffle_refs, "abs_context": self.abs_context}

    def fit(self, corpus, mask) -> None:  # nothing is trained
        return None

    def _encode(self, games: list[tuple[str, str]], owner: np.ndarray) -> dict[str, tuple]:
        """Per stream: context ids and key ids for each order, and the owner of each symbol."""
        parts = {s: ([[] for _ in range(self.order + 1)], [[] for _ in range(self.order + 1)],
                     []) for s in self.streams}
        for (sgf, color), o in zip(games, owner):
            own = 0 if color == "B" else 1
            colors, points = oriented_points(sgf, own, self.orient)
            per = game_streams(colors, points, own, self.k_abs, self.skip_first,
                               self.abs_context)
            for s in self.streams:
                bucket, sym = per[s]
                c, k = context_keys(bucket, sym, STREAMS[s], self.order)
                for i in range(self.order + 1):
                    parts[s][0][i].append(c[i])
                    parts[s][1][i].append(k[i])
                parts[s][2].append(np.full(len(sym), o, dtype=np.int64))
        empty = np.zeros(0, dtype=np.int64)
        return {s: ([np.concatenate(x) if x else empty for x in c],
                    [np.concatenate(x) if x else empty for x in k],
                    np.concatenate(o) if o else empty)
                for s, (c, k, o) in parts.items()}

    def predict(self, inp: EpisodeInput) -> dict[str, tuple[list[str], list[str], np.ndarray]]:
        """Per pool: candidate ids, question ids, and a (questions x candidates) score matrix."""
        out = {}
        for pool, games in inp.candidates.items():
            cands = sorted({g.player_id for g in games})
            col = {c: i for i, c in enumerate(cands)}
            owner = np.array([col[g.player_id] for g in games])
            if self.shuffle_refs:  # negative control: break the link between games and people
                owner = np.random.default_rng(0).permutation(owner)
            n = len(cands)
            qs = inp.questions[pool]
            q_games = [(s, c) for q in qs for s, c in zip(q.sgfs, q.colors)]
            q_owner = np.repeat(np.arange(len(qs)), [len(q.sgfs) for q in qs])
            ref = self._encode([(g.sgf, g.color) for g in games], owner)
            qry = self._encode(q_games, q_owner)
            scores = np.zeros((len(qs), n))
            for s in self.streams:
                w = self.rel_weight if s == "rel" else 1.0
                ctxs, keys, own = ref[s]
                tables = [(CountTable.build(ctxs[k], own, n), CountTable.build(keys[k], own, n))
                          for k in range(self.order + 1)]
                q_ctxs, q_keys, q_own = qry[s]
                bounds = np.searchsorted(q_own, np.arange(len(qs) + 1))
                for qi in range(len(qs)):
                    lo, hi = bounds[qi], bounds[qi + 1]
                    scores[qi] += w * self._score([c[lo:hi] for c in q_ctxs],
                                                  [k[lo:hi] for k in q_keys], tables, STREAMS[s])
            out[pool] = (cands, [q.question_id for q in qs], scores)
        return out

    def _score(self, ctxs: list[np.ndarray], keys: list[np.ndarray], tables,
               stream: Stream) -> np.ndarray:
        """Summed log-likelihood ratio (candidate model / pool model) of one question."""
        p_cand = p_pool = None
        for k, ((t_ctx, t_key), h, key) in enumerate(zip(tables, ctxs, keys)):
            n_ctx, tot_ctx = t_ctx.lookup(h)
            n_key, tot_key = t_key.lookup(key)
            a = self.alphas[k]
            if k == 0:  # as B0: the pool's empirical distribution, floored by a uniform share
                emp = np.divide(tot_key, tot_ctx, out=np.zeros(len(h)), where=tot_ctx > 0)
                p_pool = 0.99 * emp + 0.01 / stream.n_sym
                p_cand = (n_key + a * p_pool[:, None]) / (n_ctx + a)
            else:
                p_cand = (n_key + a * p_cand) / (n_ctx + a)
                p_pool = (tot_key + a * p_pool) / (tot_ctx + a)
        return (np.log(p_cand) - np.log(p_pool)[:, None]).sum(axis=0)
