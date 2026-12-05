"""The fast opening-move reader agrees with the full SGF parser."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np

from aicup_go.common.features import (
    log_profile,
    opening_counts,
    opening_matrix,
    opening_moves,
    per_index_prior,
)
from aicup_go.common.sgf import parse_sgf

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def parser_opening(sgf: str, color: str, k: int) -> list[int]:
    return [p for c, p in parse_sgf(sgf).moves if c == color and p is not None][:k]


def test_matches_parser_on_sample_games():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for color in "BW":
            for k in (1, 8, 16):
                assert opening_moves(row["sgf_content"], color, k) == \
                    parser_opening(row["sgf_content"], color, k)


def test_matches_parser_with_passes_and_spaces():
    rng = random.Random(0)
    for _ in range(50):
        moves = []
        for i in range(30):
            pt = "" if rng.random() < 0.1 else f"{chr(97 + rng.randrange(19))}{chr(97 + rng.randrange(19))}"
            moves.append(f";{'BW'[i % 2]}[{pt}]" if rng.random() < 0.5 else f"; {'BW'[i % 2]} [{pt}]")
        sgf = "(;SZ[19]" + "".join(moves) + ")"
        for color in "BW":
            assert opening_moves(sgf, color, 8) == parser_opening(sgf, color, 8)


def test_matrix_pads_short_games_and_counts():
    m = opening_matrix(["(;SZ[19];B[aa];W[bb];B[cc])"], ["B"], 3)
    assert m.tolist() == [[0, 2 * 19 + 2, -1]]
    c = opening_counts(m, 3)
    assert c.sum() == 2 and c[0] == 1 and c[361 + 40] == 1


def test_log_profile_is_normalised_per_index():
    rng = np.random.default_rng(0)
    c = rng.integers(0, 5, size=(3, 2 * 361)).astype(float)
    lp = log_profile(c, per_index_prior(c.sum(0), 2), 2, 20.0)
    probs = np.exp(lp).reshape(3, 2, 361).sum(axis=2)
    assert np.allclose(probs, 1.0)
