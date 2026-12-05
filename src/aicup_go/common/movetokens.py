"""Per-move token tables: the input of the token-sequence models (``aicup_go.player.tokseq``).

One row per move that is not a pass, in game order (with ``opp`` also the opponent's moves,
``side`` 1), each read from its mover's side. Fields (``FIELDS``), each an id: local shapes
``k3`` ... ``k11``, ``opp3``, ``opp5`` (canonical, in a vocabulary from training games); named
patterns ``event``, ``resp``; rhythm ``I``, ``R``, ``T``; ``edge``; ``phase`` (ply // 32, at most
8); ``point``; ``side``. Id 0 is padding and 1 is "none"; a field's values start at 2.
"""

from __future__ import annotations

import multiprocessing
from collections.abc import Sequence

import numpy as np

from aicup_go.common.moves import game_points
from aicup_go.common.shapes import game_shapes
from aicup_go.player import events, rhythm

SHAPE_FIELDS = ("k3", "k5", "k7", "k9", "k11", "opp3", "opp5")
FIELDS = (*SHAPE_FIELDS, "event", "resp", "I", "R", "T", "edge", "phase", "point", "side")
COL = {f: i for i, f in enumerate(FIELDS)}
GROUPS = {"shapes": SHAPE_FIELDS, "events": ("event", "resp"), "rhythm": ("I", "R", "T"),
          "pos": ("edge", "phase"), "abs": ("point",)}
PAD, NONE = 0, 1
PHASE_PLIES, PHASES = 32, 9
FIXED_SIZES = {"event": 2 + events.V, "resp": 2 + events.V, "I": 2 + rhythm.V,
               "R": 2 + rhythm.V, "T": 2 + rhythm.V, "edge": 2 + 10, "phase": 2 + PHASES,
               "point": 2 + 361, "side": 4}

Vocab = dict[str, np.ndarray]  # shape field -> its kept hashes, most frequent first


def fields_of(groups: str, opp: bool) -> tuple[str, ...]:
    """The fields of a comma-separated list of ``GROUPS`` (plus ``side`` with ``opp``)."""
    names = [g for g in groups.split(",") if g]
    if not names or any(g not in GROUPS for g in names):
        raise ValueError(f"fields: a comma-separated list of {sorted(GROUPS)}")
    keep = {f for g in names for f in GROUPS[g]} | ({"side"} if opp else set())
    return tuple(f for f in FIELDS if f in keep)


def sizes_of(vocab: Vocab) -> dict[str, int]:
    """Embedding sizes of every field."""
    return {**{f: 2 + len(vocab[f]) for f in SHAPE_FIELDS}, **FIXED_SIZES}


def _side(sgf: str, color: str, side: int, colors, points) -> tuple[np.ndarray, np.ndarray,
                                                                      dict[str, np.ndarray]]:
    """``(ply, ids, hashes)`` of the moves of ``color``: ids of the fixed fields, raw shape
    hashes."""
    s = game_shapes(sgf, color)
    ply = s["ply"].astype(np.int64)
    n = len(ply)
    ids = np.full((n, len(FIELDS)), NONE, dtype=np.int64)
    at = {int(p): i for i, p in enumerate(ply)}
    moves, _ = rhythm.move_tokens(sgf, color)
    for t, i_tok, r_tok, t_tok, _kind in moves:
        i = at.get(t)
        if i is not None:
            ids[i, COL["I"]] = 2 + rhythm.TOK[i_tok]
            ids[i, COL["R"]] = 2 + rhythm.TOK[r_tok]
            ids[i, COL["T"]] = 2 + rhythm.TOK[t_tok]
    for t, tok in events.extract_events(colors, points, 0 if color == "B" else 1):
        i = at.get(t)
        if i is not None:
            ids[i, COL["resp" if tok.startswith("RESP:") else "event"]] = 2 + events.TOK[tok]
    ids[:, COL["edge"]] = 2 + s["edge"]
    ids[:, COL["phase"]] = 2 + np.minimum(ply // PHASE_PLIES, PHASES - 1)
    ids[:, COL["point"]] = 2 + s["point"]
    ids[:, COL["side"]] = 2 + side
    return ply, ids, {f: s[f] for f in SHAPE_FIELDS}


def raw_table(sgf: str, color: str, opp: bool) -> tuple[np.ndarray, np.ndarray,
                                                         dict[str, np.ndarray]]:
    """``(ply, ids, hashes)`` of one game, rows in ply order: ``ids`` ``(n, len(FIELDS))`` with
    the shape columns still unset (``NONE``), ``hashes`` the shapes' raw hashes per field."""
    colors, points = game_points(sgf)
    parts = [_side(sgf, color, 0, colors, points)]
    if opp:
        parts.append(_side(sgf, "W" if color == "B" else "B", 1, colors, points))
    ply = np.concatenate([p[0] for p in parts])
    order = np.argsort(ply, kind="stable")
    ids = np.concatenate([p[1] for p in parts])[order]
    hashes = {f: np.concatenate([p[2][f] for p in parts])[order] for f in SHAPE_FIELDS}
    return ply[order].astype(np.int16), ids, hashes


def build_vocab(hashes: Sequence[dict[str, np.ndarray]], min_count: int, cap: int) -> Vocab:
    """Per shape field, the hashes seen at least ``min_count`` times, most frequent first (ties
    by hash), at most ``cap``."""
    out = {}
    for f in SHAPE_FIELDS:
        allh = np.concatenate([h[f] for h in hashes]) if hashes else np.zeros(0, np.int64)
        keys, counts = np.unique(allh, return_counts=True)
        keep = counts >= min_count
        keys, counts = keys[keep], counts[keep]
        order = np.lexsort((keys, -counts))[:cap]
        out[f] = keys[order].astype(np.int64)
    return out


class Encoder:
    """Shape hashes -> ids with a vocabulary (sorted keys for ``searchsorted``)."""

    def __init__(self, vocab: Vocab) -> None:
        self.lookup = {}
        for f in SHAPE_FIELDS:
            v = np.asarray(vocab[f], dtype=np.int64)
            order = np.argsort(v, kind="stable")
            self.lookup[f] = (v[order], (order + 2).astype(np.int64))

    def table(self, sgf: str, color: str, opp: bool) -> tuple[np.ndarray, np.ndarray]:
        """``(ply int16 (n,), ids uint16 (n, len(FIELDS)))`` of one game."""
        ply, ids, hashes = raw_table(sgf, color, opp)
        for f in SHAPE_FIELDS:
            keys, rank = self.lookup[f]
            h = hashes[f]
            if len(keys) and len(h):
                pos = np.minimum(np.searchsorted(keys, h), len(keys) - 1)
                ids[:, COL[f]] = np.where(keys[pos] == h, rank[pos], NONE)
        return ply, ids.astype(np.uint16)


_ENCODER: Encoder | None = None


def _init(vocab: Vocab) -> None:
    global _ENCODER
    _ENCODER = Encoder(vocab)


def _table_job(job: tuple[str, str, bool]) -> tuple[np.ndarray, np.ndarray]:
    return _ENCODER.table(*job)


def _hash_job(job: tuple[str, str, bool]) -> dict[str, np.ndarray]:
    return raw_table(*job)[2]


def _pool(processes: int, vocab: Vocab | None = None):
    # forkserver: forking a process that already runs CUDA threads can deadlock
    ctx = multiprocessing.get_context("forkserver")
    return ctx.Pool(processes, initializer=None if vocab is None else _init,
                    initargs=() if vocab is None else (vocab,))


def shape_hashes(games: Sequence[tuple[str, str]], opp: bool, processes: int
                 ) -> list[dict[str, np.ndarray]]:
    """The raw shape hashes of ``games`` (for ``build_vocab``)."""
    jobs = [(s, c, opp) for s, c in games]
    if processes <= 1:
        return [_hash_job(j) for j in jobs]
    with _pool(processes) as pool:
        return list(pool.imap(_hash_job, jobs, chunksize=64))


def tables(games: Sequence[tuple[str, str]], vocab: Vocab, opp: bool, processes: int):
    """``(ply, ids)`` of every game, in order (an iterator)."""
    jobs = [(s, c, opp) for s, c in games]
    if processes <= 1:
        enc = Encoder(vocab)
        for j in jobs:
            yield enc.table(*j)
        return
    with _pool(processes, vocab) as pool:
        yield from pool.imap(_table_job, jobs, chunksize=64)
