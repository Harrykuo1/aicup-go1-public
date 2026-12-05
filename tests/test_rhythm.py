"""Interaction and rhythm fingerprints, and the move-order control."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.moves import PASS, game_points
from aicup_go.common.symmetry import apply_symmetry
from aicup_go.player.rhythm import FAMILIES, TOK, RhythmPlayer, game_tokens, tokens_job
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"


def rows():
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_sgf(colors, points) -> str:
    moves = []
    for c, p in zip(colors, points):
        y, x = divmod(int(p), 19)
        moves.append(f";{'BW'[int(c)]}[{'' if p == PASS else chr(97 + x) + chr(97 + y)}]")
    return "(;SZ[19]" + "".join(moves) + ")"


def p(x: int, y: int) -> int:
    return y * 19 + x


def test_tokens_do_not_depend_on_the_board_orientation():
    for r in rows()[:6]:
        colors, points = game_points(r["sgf_content"])
        base = game_tokens(r["sgf_content"], r["color"], FAMILIES)
        assert all(t in TOK for t in base)
        for s in range(1, 8):
            turned = to_sgf(colors, apply_symmetry(points, s))
            assert game_tokens(turned, r["color"], FAMILIES) == base


def test_atari_and_the_answer():
    # black (3, 3); white touches it three times; the third leaves it in atari; black runs
    moves = [(0, p(3, 3)), (1, p(2, 3)), (0, p(15, 15)), (1, p(3, 2)), (0, p(15, 3)),
             (1, p(4, 3)), (0, p(3, 4))]
    sgf = to_sgf([c for c, _ in moves], [q for _, q in moves])
    toks = game_tokens(sgf, "B", ("I",))
    assert toks[0] == "I:none:quiet:-"
    assert toks[1] == "I:contact:quiet:9" and toks[2] == "I:two:quiet:9"
    assert toks[3] == "I:atari:save:1"
    assert game_tokens(sgf, "B", ("E",)) == ["E:own:0"]


def test_min_ply_and_the_order_control():
    sgf, color = rows()[0]["sgf_content"], rows()[0]["color"]
    full = game_tokens(sgf, color, ("I",))
    late = game_tokens(sgf, color, ("I",), min_ply=30)
    assert len(late) == len(full) - 15 and late == full[15:]
    real = game_tokens(sgf, color, ("O",))
    mixed = game_tokens(sgf, color, ("O",), shuffle_order=True)
    assert len(real) == len(mixed) and real != mixed
    firsts = Counter(t.split(">")[0] for t in real)
    assert sum(firsts.values()) == len(real)
    assert tokens_job((sgf, color, ("O",), 0, True)).dtype == np.int16


def test_player_scores_and_negative_control():
    rs = rows()
    cands = [CandidateGame(f"g{i}", f"p{i % 4}", r["sgf_content"], r["color"])
             for i, r in enumerate(rs)]
    q = Question("pub_q_0", (rs[0]["sgf_content"], rs[4]["sgf_content"]),
                 (rs[0]["color"], rs[4]["color"]))
    inp = EpisodeInput({"pub": [q]}, {"pub": cands})
    c, qids, s = RhythmPlayer(processes=1).predict(inp)["pub"]
    assert c == ["p0", "p1", "p2", "p3"] and qids == ["pub_q_0"] and s.shape == (1, 4)
    assert int(np.argmax(s[0])) == 0  # both query games are p0's reference games
    _, _, s2 = RhythmPlayer(processes=1, shuffle_refs=True).predict(inp)["pub"]
    assert not np.allclose(s, s2)
