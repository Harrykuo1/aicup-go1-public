"""Order as counted words ("skip-gram order tokens").

Each own move's local shape is paired with the shape of the own move ``g`` moves later; the pair
(shape i, shape j, g) is one word, counted per candidate and scored as ``player.shapes`` does, so
a plain counting reader sees the order. ``shuffle=True`` pairs the moves after a fixed shuffle
per game: the same bag of shapes without the order (the control).
"""

from __future__ import annotations

import hashlib

import numpy as np

from aicup_go.player.shapes import LocalShapePlayer

MIX = np.int64(1_000_003)


def pair_tokens(t: np.ndarray, gaps: tuple[int, ...]) -> np.ndarray:
    """The words (t[i], t[i + g], g) of one game, one per pair, for every gap ``g``."""
    out = []
    with np.errstate(over="ignore"):
        for g in gaps:
            if len(t) > g:
                out.append((t[:-g] * MIX + t[g:]) * np.int64(31) + np.int64(g))
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


class OrderPairPlayer(LocalShapePlayer):
    def __init__(self, sizes: tuple[int, ...] | list[int] = (3, 5), gaps: tuple[int, ...] | list[int]
                 = (1, 2), shuffle: bool = False, a: float | list[float] = 1.0,
                 edge: bool = False, processes: int | None = None) -> None:
        super().__init__(sizes=sizes, combine="sum", a=a, oov="drop", edge=edge,
                         processes=processes)
        self.gaps = tuple(int(g) for g in gaps)
        if not self.gaps or min(self.gaps) < 1:
            raise ValueError("gaps: positive integers")
        self.shuffle = bool(shuffle)
        self.name = "order-pairs"
        self._pair_cache: dict[bytes, dict[int, np.ndarray]] = {}

    def params(self) -> dict[str, object]:
        return {**super().params(), "gaps": list(self.gaps), "shuffle": self.shuffle}

    def _tokens(self, games: list[tuple[str, str]]) -> list[dict[int, np.ndarray]]:
        shapes = super()._tokens(games)
        out = []
        for (sgf, colour), toks in zip(games, shapes):
            key = hashlib.blake2b(sgf.encode(), digest_size=16).digest() + colour.encode()
            if key not in self._pair_cache:
                perm = None
                if self.shuffle:
                    seed = int.from_bytes(key[:8], "little")
                    n = len(toks[self.sizes[0]])
                    perm = np.random.default_rng(seed).permutation(n)
                self._pair_cache[key] = {
                    k: pair_tokens(toks[k] if perm is None else toks[k][perm], self.gaps)
                    for k in self.sizes}
            out.append(self._pair_cache[key])
        return out


class ResponsePairPlayer(LocalShapePlayer):
    """The reply as a word. For every own move, the shape around the opponent's previous
    move (``opp3`` / ``opp5`` of the shape table, from the player's side) paired with the shape
    of the own move (``k3`` / ``k5``): how this player answers what was just played. Counted and
    scored as the local shapes. ``shuffle=True`` pairs each opponent shape with a random own move
    of the same game (same bags, no answer)."""

    def __init__(self, sizes: tuple[int, ...] | list[int] = (3, 5), shuffle: bool = False,
                 a: float | list[float] = 1.0, processes: int | None = None) -> None:
        super().__init__(sizes=sizes, combine="sum", a=a, oov="drop", edge=False,
                         processes=processes)
        if any(k not in (3, 5) for k in self.sizes):
            raise ValueError("sizes: 3 and 5 (the opponent shapes the table has)")
        self.shuffle = bool(shuffle)
        self.name = "response-pairs"
        self._resp_cache: dict[bytes, dict[int, np.ndarray]] = {}

    def params(self) -> dict[str, object]:
        return {**super().params(), "shuffle": self.shuffle}

    def _tokens(self, games: list[tuple[str, str]]) -> list[dict[int, np.ndarray]]:
        from aicup_go.common.shapes import shape_table

        keys = [hashlib.blake2b(s.encode(), digest_size=16).digest() + c.encode()
                for s, c in games]
        todo = {k: g for k, g in zip(keys, games) if k not in self._resp_cache}
        if todo:
            order = list(todo)
            tab = shape_table([todo[k] for k in order], self.orient, self.processes)
            bounds = np.searchsorted(tab["game"], np.arange(len(order) + 1))
            for i, key in enumerate(order):
                lo, hi = bounds[i], bounds[i + 1]
                perm = None
                if self.shuffle:
                    perm = np.random.default_rng(int.from_bytes(key[:8], "little")
                                                 ).permutation(hi - lo)
                words = {}
                with np.errstate(over="ignore"):
                    for k in self.sizes:
                        own = tab[f"k{k}"][lo:hi]
                        if perm is not None:
                            own = own[perm]
                        words[k] = (tab[f"opp{k}"][lo:hi] * MIX + own) * np.int64(31) + np.int64(7)
                self._resp_cache[key] = words
        return [self._resp_cache[k] for k in keys]


GEO_EDGES = np.array([2, 4, 7, 11])  # Chebyshev distance buckets: 0-1, 2-3, 4-6, 7-10, 11+


class GeoPairPlayer(LocalShapePlayer):
    """The order words with geometry. Each own move's local shape is paired
    with the shape of the own move ``g`` moves later, and the word also carries how far apart
    the two moves are (Chebyshev distance on the board, in ``GEO_EDGES`` buckets; unchanged by
    rotation and reflection). ``geo=False`` is the plain order word on the same table, the
    control that isolates the distance."""

    def __init__(self, sizes: tuple[int, ...] | list[int] = (3, 5, 7), gaps: tuple[int, ...]
                 | list[int] = (1, 2, 3), geo: bool = True, a: float | list[float] = 1.0,
                 processes: int | None = None) -> None:
        super().__init__(sizes=sizes, combine="sum", a=a, oov="drop", edge=False,
                         processes=processes)
        self.gaps = tuple(int(g) for g in gaps)
        if not self.gaps or min(self.gaps) < 1:
            raise ValueError("gaps: positive integers")
        self.geo = bool(geo)
        self.name = "geo-pairs"
        self._geo_cache: dict[bytes, dict[int, np.ndarray]] = {}

    def params(self) -> dict[str, object]:
        return {**super().params(), "gaps": list(self.gaps), "geo": self.geo}

    def _tokens(self, games: list[tuple[str, str]]) -> list[dict[int, np.ndarray]]:
        from aicup_go.common.shapes import SIDE, shape_table

        keys = [hashlib.blake2b(s.encode(), digest_size=16).digest() + c.encode()
                for s, c in games]
        todo = {k: g for k, g in zip(keys, games) if k not in self._geo_cache}
        if todo:
            order = list(todo)
            tab = shape_table([todo[k] for k in order], self.orient, self.processes)
            bounds = np.searchsorted(tab["game"], np.arange(len(order) + 1))
            for i, key in enumerate(order):
                lo, hi = bounds[i], bounds[i + 1]
                y, x = np.divmod(tab["point"][lo:hi].astype(np.int64), SIDE)
                words = {}
                with np.errstate(over="ignore"):
                    for k in self.sizes:
                        t = tab[f"k{k}"][lo:hi]
                        out = []
                        for g in self.gaps:
                            if len(t) <= g:
                                continue
                            w = (t[:-g] * MIX + t[g:]) * np.int64(31) + np.int64(g)
                            if self.geo:
                                d = np.maximum(np.abs(y[g:] - y[:-g]), np.abs(x[g:] - x[:-g]))
                                w = w * np.int64(7) + np.searchsorted(GEO_EDGES, d,
                                                                      side="right")
                            out.append(w)
                        words[k] = np.concatenate(out) if out else np.zeros(0, dtype=np.int64)
                self._geo_cache[key] = words
        return [self._geo_cache[k] for k in keys]


class TriplePlayer(LocalShapePlayer):
    """Three consecutive own moves' local shapes, unordered, as one word. ``span`` > 1 also
    takes moves ``i, i+span, i+2*span``."""

    def __init__(self, sizes: tuple[int, ...] | list[int] = (3, 5), spans: tuple[int, ...]
                 | list[int] = (1,), a: float | list[float] = 1.0,
                 processes: int | None = None) -> None:
        super().__init__(sizes=sizes, combine="sum", a=a, oov="drop", edge=False,
                         processes=processes)
        self.spans = tuple(int(g) for g in spans)
        if not self.spans or min(self.spans) < 1:
            raise ValueError("spans: positive integers")
        self.name = "triple-words"
        self._tri_cache: dict[bytes, dict[int, np.ndarray]] = {}

    def params(self) -> dict[str, object]:
        return {**super().params(), "spans": list(self.spans)}

    def _tokens(self, games: list[tuple[str, str]]) -> list[dict[int, np.ndarray]]:
        shapes = super()._tokens(games)
        out = []
        for (sgf, colour), toks in zip(games, shapes):
            key = hashlib.blake2b(sgf.encode(), digest_size=16).digest() + colour.encode()
            if key not in self._tri_cache:
                words = {}
                with np.errstate(over="ignore"):
                    for k in self.sizes:
                        t = toks[k]
                        parts = []
                        for g in self.spans:
                            if len(t) <= 2 * g:
                                continue
                            tri = np.sort(np.stack([t[:-2 * g], t[g:-g], t[2 * g:]]), axis=0)
                            parts.append(((tri[0] * MIX + tri[1]) * MIX + tri[2]) * np.int64(31)
                                         + np.int64(g))
                        words[k] = (np.concatenate(parts) if parts
                                    else np.zeros(0, dtype=np.int64))
                self._tri_cache[key] = words
            out.append(self._tri_cache[key])
        return out

