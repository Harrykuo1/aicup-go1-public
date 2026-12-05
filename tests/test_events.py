"""Named corner events and the bag-of-events identification method."""

from __future__ import annotations

import numpy as np
import pytest

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.common.symmetry import apply_symmetry
from aicup_go.player.events import (
    F1_MASK,
    TOK,
    VOCAB,
    EventBagPlayer,
    extract_events,
    game_event_ids,
)
from aicup_go.submit.formats import CandidateGame, Question

ROTATIONS = (3, 5, 6)  # 180 and 90 degree turns (aicup_go.common.symmetry)
MIRRORS = (1, 2, 4, 7)


def pt(sgf_xy: str) -> int:
    return (ord(sgf_xy[1]) - 97) * 19 + ord(sgf_xy[0]) - 97


def random_game(seed: int, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    points = rng.choice(361, size=n, replace=False).astype(np.int16)
    return (np.arange(n) % 2).astype(np.int8), points


def swap_chirality(tok: str) -> str:
    if tok.startswith("OPEN:") and tok[-1] in "ab":
        return tok[:-1] + ("b" if tok[-1] == "a" else "a")
    return tok


def test_vocabulary_is_unique():
    assert len(VOCAB) == len(set(VOCAB)) == len(TOK)


def test_opening_points_and_an_approach():
    colors = np.array([0, 1, 0], dtype=np.int8)
    points = np.array([pt("dd"), pt("fc"), pt("cp")], dtype=np.int16)
    black = [t for _, t in extract_events(colors, points, 0)]
    white = [t for _, t in extract_events(colors, points, 1)]
    assert black[0] == "OPEN:44"
    assert white == ["APPR:44:knight:low"]  # a small knight approach to the 4-4 point
    # the two komoku of a corner are told apart, and a mirror swaps them
    assert extract_events(np.array([0], np.int8), np.array([pt("cd")], np.int16), 0)[0][1] \
        == "OPEN:34b"
    assert extract_events(np.array([0], np.int8), np.array([pt("dc")], np.int16), 0)[0][1] \
        == "OPEN:34a"


@pytest.mark.parametrize("seed", range(20))
def test_events_ignore_rotations_and_mirrors_only_swap_komoku(seed):
    colors, points = random_game(seed)
    for own in (0, 1):
        base = extract_events(colors, points, own)
        for s in ROTATIONS:
            assert extract_events(colors, apply_symmetry(points, s), own) == base
        for s in MIRRORS:
            got = extract_events(colors, apply_symmetry(points, s), own)
            assert got == [(i, swap_chirality(t)) for i, t in base]


def test_f1_view_keeps_the_named_corner_events():
    colors, points = random_game(0)
    sgf = "(;SZ[19]" + "".join(
        f";{'BW'[c]}[{chr(97 + p % 19)}{chr(97 + p // 19)}]" for c, p in zip(colors, points)) + ")"
    ids = game_event_ids(sgf, "B")
    every = game_event_ids(sgf, "B", view="all")
    assert F1_MASK[ids].all() and set(ids) <= set(every)


def toy_input() -> EpisodeInput:
    games, questions = [], []
    for k in range(4):
        cand_games = []
        for j in range(6):
            colors, points = random_game(100 * k + j)
            sgf = "(;SZ[19]" + "".join(f";{'BW'[c]}[{chr(97 + p % 19)}{chr(97 + p // 19)}]"
                                       for c, p in zip(colors, points)) + ")"
            cand_games.append(sgf)
        games += [CandidateGame(f"g{k}{j}", f"p{k}", s, "B") for j, s in enumerate(cand_games[:5])]
        questions.append(Question(f"pub_q_{k}", (cand_games[5],), ("B",)))
    return EpisodeInput({"pub": questions}, {"pub": games})


def test_bag_scores_are_finite_and_shuffle_changes_them():
    inp = toy_input()
    cands, qids, s = EventBagPlayer().predict(inp)["pub"]
    assert cands == ["p0", "p1", "p2", "p3"] and len(qids) == 4
    assert s.shape == (4, 4) and np.isfinite(s).all()
    _, _, s_shuf = EventBagPlayer(shuffle_refs=True).predict(inp)["pub"]
    assert not np.allclose(s, s_shuf)
