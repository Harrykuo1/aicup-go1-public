"""Cheap per-game features for the no-training baselines.

``opening_moves`` keeps the first ``k`` moves of one colour as flat points ``y * 19 + x`` (as in
``aicup_go.common.sgf``). It reads the move properties with a regular expression instead of the
full parser, which is about ten times faster; ``tests/test_features.py`` checks it against the
parser. Passes are skipped (the training data has none).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from multiprocessing import Pool

import numpy as np

NPTS = 361
_MOVE = re.compile(r";\s*([BW])\s*\[([a-s])([a-s])\]")


def opening_moves(sgf: str, color: str, k: int) -> list[int]:
    out = []
    for c, x, y in _MOVE.findall(sgf):
        if c == color:
            out.append((ord(y) - 97) * 19 + (ord(x) - 97))
            if len(out) == k:
                break
    return out


def _chunk(args: tuple[Sequence[str], Sequence[str], int]) -> np.ndarray:
    sgfs, colors, k = args
    out = np.full((len(sgfs), k), -1, dtype=np.int16)
    for i, (s, c) in enumerate(zip(sgfs, colors)):
        m = opening_moves(s, c, k)
        out[i, :len(m)] = m
    return out


def opening_matrix(sgfs: Sequence[str], colors: Sequence[str], k: int,
                   processes: int = 1) -> np.ndarray:
    """``(n, k)`` int16 array of opening moves; games with fewer moves are padded with -1."""
    if processes <= 1 or len(sgfs) < 20_000:
        return _chunk((sgfs, colors, k))
    step = -(-len(sgfs) // (processes * 4))
    parts = [(sgfs[i:i + step], colors[i:i + step], k) for i in range(0, len(sgfs), step)]
    with Pool(processes) as pool:
        return np.concatenate(pool.map(_chunk, parts))


def opening_counts(moves: np.ndarray, k: int) -> np.ndarray:
    """``(k * 361,)`` counts of (move index, point) over the rows of ``moves``."""
    moves = moves[:, :k]
    idx = np.arange(k)[None, :] * NPTS + moves
    return np.bincount(idx[moves >= 0], minlength=k * NPTS).astype(np.float64)


def log_profile(c: np.ndarray, prior: np.ndarray, k: int, alpha: float) -> np.ndarray:
    """Smoothed per-move-index log-probabilities; ``c`` is ``(n, k*361)``, ``prior`` ``(k*361,)``
    with one distribution per move index."""
    c = c.reshape(len(c), k, NPTS)
    p = 0.99 * prior.reshape(k, NPTS) + 0.01 / NPTS  # keep unseen points above zero
    tot = c.sum(axis=2, keepdims=True)
    return np.log((c + alpha * p) / (tot + alpha)).reshape(len(c), k * NPTS)


def per_index_prior(c: np.ndarray, k: int) -> np.ndarray:
    """Normalise a ``(k*361,)`` count vector to one distribution per move index."""
    c = c.reshape(k, NPTS)
    return (c / np.maximum(c.sum(axis=1, keepdims=True), 1e-12)).ravel()
