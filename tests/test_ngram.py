"""Move arrays, orientation, and the P-D n-gram reference point."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.moves import (
    PASS,
    REL_CODES,
    REL_FAR,
    REL_NONE,
    game_points,
    game_symmetry,
    oriented_points,
)
from aicup_go.common.sgf import parse_sgf
from aicup_go.common.symmetry import apply_symmetry
from aicup_go.player.b0 import B0Player
from aicup_go.player.ngram import NgramPlayer, game_streams
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def sample_games() -> list[dict[str, str]]:
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_sgf(colors, points) -> str:
    def xy(p):
        return "" if p == PASS else chr(97 + p % 19) + chr(97 + p // 19)
    return "(;SZ[19]" + "".join(f";{'BW'[c]}[{xy(p)}]" for c, p in zip(colors, points)) + ")"


def test_game_points_match_the_parser():
    for row in sample_games():
        colors, points = game_points(row["sgf_content"])
        moves = parse_sgf(row["sgf_content"]).moves
        assert [("B", "W")[c] for c in colors] == [c for c, _ in moves]
        assert [int(p) for p in points] == [PASS if p is None else p for _, p in moves]
    colors, points = game_points("(;SZ[19];B[pd];W[];B[tt];W[dp])")
    assert list(points) == [3 * 19 + 15, PASS, PASS, 15 * 19 + 3]


def test_canonical_orientation_ignores_board_rotation():
    sgf = sample_games()[0]["sgf_content"]
    colors, points = game_points(sgf)
    _, base = oriented_points(sgf, 0, "canonical")
    for s in range(8):
        turned = to_sgf(colors, apply_symmetry(points, s))
        _, again = oriented_points(turned, 0, "canonical")
        assert (again == base).all()
    assert game_symmetry(sgf, colors, points, 0, "random") == \
        game_symmetry(sgf, colors, points, 0, "random")


def test_relative_codes_and_skip():
    # B at (x=3,y=3), W at (4,3), B at (4,4): the second black move is one line below the
    # white stone (dx=0, dy=+1) and at (dx=+1, dy=+1) from black's previous move.
    colors = np.array([0, 1, 0], dtype=np.int8)
    points = np.array([3 * 19 + 3, 3 * 19 + 4, 4 * 19 + 4], dtype=np.int16)
    streams = game_streams(colors, points, 0, None, 0)
    rel = streams["rel"][1]
    assert rel[0] == REL_NONE * REL_CODES + REL_NONE
    assert rel[1] == ((1 + 4) * 9 + 4) * REL_CODES + (1 + 4) * 9 + 5
    assert list(streams["abs"][0]) == [0, 1]
    far = np.array([0, 1, 0], dtype=np.int8), np.array([0, 360, 2], dtype=np.int16)
    assert game_streams(*far, 0, None, 0)["rel"][1][1] // REL_CODES == REL_FAR
    skipped = game_streams(colors, points, 0, None, 2)
    assert len(skipped["abs"][1]) == 1 and len(skipped["rel"][1]) == 1


def toy_input() -> EpisodeInput:
    rows = sample_games()
    cands = [CandidateGame(f"g{i}", f"pub_p_{i % 4}", r["sgf_content"], "B")
             for i, r in enumerate(rows[:16])]
    qs = [Question(f"pub_q_{j}", tuple(r["sgf_content"] for r in rows[j:j + 3]), ("B",) * 3)
          for j in range(0, 12, 3)]
    return EpisodeInput({"pub": qs}, {"pub": cands})


def test_order_zero_abs_ranks_like_b0():
    inp = toy_input()
    _, _, s_b0 = B0Player(k=8).predict(inp)["pub"]
    _, _, s_ng = NgramPlayer(streams=("abs",), order=0, k_abs=8).predict(inp)["pub"]
    diff = s_ng - s_b0  # the pool model only shifts every candidate of a question equally
    assert np.allclose(diff, diff[:, :1], atol=1e-9)


def test_scores_are_finite_and_shuffle_changes_them():
    inp = toy_input()
    _, _, s = NgramPlayer().predict(inp)["pub"]
    assert np.isfinite(s).all()
    _, _, s_shuf = NgramPlayer(shuffle_refs=True).predict(inp)["pub"]
    assert not np.allclose(s, s_shuf)


def test_canonical_breaks_ties_with_later_moves():
    # black's first 8 moves on the main diagonal (fixed by the transpose symmetry), then an
    # asymmetric move: the game and its transpose must get the same canonical orientation
    diag = [i * 19 + i for i in (2, 4, 6, 8, 10, 12, 14, 16)]
    white = [i * 19 + (18 - i) for i in (1, 3, 5, 7, 9, 11, 13, 15)]
    black = diag + [3 * 19 + 14]
    colors, points = [], []
    for k in range(len(black)):
        colors.append(0)
        points.append(black[k])
        if k < len(white):
            colors.append(1)
            points.append(white[k])
    sgf = to_sgf(colors, points)
    _, base = oriented_points(sgf, 0, "canonical")
    turned = to_sgf(colors, apply_symmetry(np.array(points), 4))  # transpose
    _, again = oriented_points(turned, 0, "canonical")
    assert (again == base).all()


def test_opponent_context_keys_on_the_previous_opponent_move():
    # black's 2nd move is the same point in both games, after different white moves
    colors = np.array([0, 1, 0, 1], dtype=np.int8)
    a = np.array([60, 72, 300, 10], dtype=np.int16)
    b = np.array([60, 288, 300, 10], dtype=np.int16)
    plain_a = game_streams(colors, a, 0, 8, 0)["abs"]
    plain_b = game_streams(colors, b, 0, 8, 0)["abs"]
    assert (plain_a[0] == plain_b[0]).all() and (plain_a[1] == plain_b[1]).all()
    opp_a = game_streams(colors, a, 0, 8, 0, "opp")["abs"]
    opp_b = game_streams(colors, b, 0, 8, 0, "opp")["abs"]
    assert (opp_a[1] == plain_a[1]).all()  # the symbols do not change
    assert opp_a[0][0] == opp_b[0][0] == PASS  # first move: no opponent move before it
    assert opp_a[0][1] == 1 * 362 + 72 and opp_b[0][1] == 1 * 362 + 288


def test_opponent_context_scores_are_finite_and_differ():
    inp = toy_input()
    _, _, s = NgramPlayer(rel_weight=0.1).predict(inp)["pub"]
    _, _, s_opp = NgramPlayer(rel_weight=0.1, abs_context="opp").predict(inp)["pub"]
    assert np.isfinite(s_opp).all() and not np.allclose(s, s_opp)
    assert NgramPlayer(abs_context="opp").params()["abs_context"] == "opp"
