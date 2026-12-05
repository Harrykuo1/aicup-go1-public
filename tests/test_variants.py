"""bench-v1.1 scoring-time variants V1 (rotation) and V3 (shorter questions)."""

from __future__ import annotations

import csv
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.bench.variants import (
    TURNED,
    USUAL_HABIT_SHA256,
    VARIANTS,
    apply_variant,
    describe,
    family,
    query_rotation_of,
    rotate_sgf,
    rotation_of,
    shorten,
    to_usual,
)
from aicup_go.common.board import replay
from aicup_go.common.moves import game_points, game_symmetry
from aicup_go.common.orientation import build_habit
from aicup_go.common.sgf import parse_sgf
from aicup_go.common.symmetry import TABLES
from aicup_go.player.ngram import NgramPlayer
from aicup_go.submit.formats import CandidateGame, Question

FIXTURE = Path(__file__).parent / "fixtures" / "sample_train_A.csv"
SRC = Path(__file__).parents[1] / "src" / "aicup_go"


def sample_sgfs() -> list[str]:
    with open(FIXTURE, newline="", encoding="utf-8") as f:
        return [r["sgf_content"] for r in csv.DictReader(f)]


def inverse(s: int) -> int:
    ident = np.arange(361)
    return next(t for t in range(8) if (TABLES[t][TABLES[s]] == ident).all())


def test_rotation_round_trips_and_keeps_games_legal():
    for sgf in sample_sgfs()[:5]:
        before = replay(parse_sgf(sgf))[1]
        for s in range(8):
            turned = rotate_sgf(sgf, s)
            assert rotate_sgf(turned, inverse(s)) == sgf
            stats = replay(parse_sgf(turned))[1]
            assert stats.anomalies == () and stats.n_captured == before.n_captured
            assert game_points(turned)[0].tolist() == game_points(sgf)[0].tolist()
    assert rotate_sgf("(;SZ[19];B[];W[tt];B[aa])", 1) == "(;SZ[19];B[];W[tt];B[sa])"
    with pytest.raises(ValueError):
        rotate_sgf("(;SZ[19]AB[dd];W[pp])", 1)


def test_rotation_is_keyed_and_not_the_ngram_random_orientation():
    sgfs = sample_sgfs()
    ours = [rotation_of(s) for s in sgfs]
    assert ours == [rotation_of(s) for s in sgfs]
    theirs = [game_symmetry(s, *game_points(s), 0, "random") for s in sgfs]
    assert ours != theirs


def toy_input() -> EpisodeInput:
    sgfs = sample_sgfs()
    cands = [CandidateGame(f"pub_g_{i:06d}", f"pub_p_{i % 4:04d}", s, "B")
             for i, s in enumerate(sgfs[:16])]
    qs = [Question(f"pub_q_{j:04d}", tuple(sgfs[j:j + 3]), ("B",) * 3) for j in range(0, 12, 3)]
    return EpisodeInput({"pub": qs}, {"pub": cands})


def test_canonical_method_is_unchanged_by_v1():
    inp = toy_input()
    m = NgramPlayer(orient="canonical")
    before = m.predict(inp)["pub"][2]
    after = m.predict(apply_variant(inp, "v1-rotate"))["pub"][2]
    assert np.allclose(before, after, rtol=0, atol=1e-9)
    raw = NgramPlayer(orient="raw")
    assert not np.allclose(raw.predict(inp)["pub"][2],
                           raw.predict(apply_variant(inp, "v1-rotate"))["pub"][2])


def test_mirror_query_mirrors_only_the_queries():
    inp = toy_input()
    shown = apply_variant(inp, "v1-mirror-query")
    assert shown.candidates is inp.candidates
    for q, m in zip(inp.questions["pub"], shown.questions["pub"], strict=True):
        assert (m.question_id, m.colors) == (q.question_id, q.colors)
        assert m.sgfs == tuple(rotate_sgf(s, 1) for s in q.sgfs) and m.sgfs != q.sgfs
    assert rotate_sgf("(;SZ[19];B[ab];W[sa])", 1) == "(;SZ[19];B[sb];W[aa])"
    m = NgramPlayer(orient="canonical")
    assert np.allclose(m.predict(inp)["pub"][2], m.predict(shown)["pub"][2], rtol=0, atol=1e-9)
    raw = NgramPlayer(orient="raw")
    assert not np.allclose(raw.predict(inp)["pub"][2], raw.predict(shown)["pub"][2])


def test_shorten_is_nested_order_free_and_keeps_short_questions():
    sgfs = sample_sgfs()
    q = Question("pub_q_0001", tuple(sgfs[:7]), ("B",) * 7)
    one, five = shorten(q, 1), shorten(q, 5)
    assert len(one.sgfs) == 1 and len(five.sgfs) == 5 and set(one.sgfs) <= set(five.sgfs)
    for perm in itertools.islice(itertools.permutations(range(7)), 20):
        shuffled = Question(q.question_id, tuple(q.sgfs[i] for i in perm), q.colors)
        assert set(shorten(shuffled, 5).sgfs) == set(five.sgfs)
    short = Question("pub_q_0002", tuple(sgfs[:3]), ("B",) * 3)
    assert shorten(short, 5) is short
    shown = apply_variant(EpisodeInput({"pub": [q]}, {}), "v3-k5")
    assert len(shown.questions["pub"][0].sgfs) == 5


def test_games_ladder_and_shortened_v2_are_nested():
    sgfs = sample_sgfs()
    inp = EpisodeInput({"pub": [Question("pub_q_0001", tuple(sgfs[:7]), ("B",) * 7)]}, {})
    kept = {k: set(apply_variant(inp, f"v3-k{k}").questions["pub"][0].sgfs) for k in (1, 2, 3, 5)}
    assert [len(kept[k]) for k in (1, 2, 3, 5)] == [1, 2, 3, 5]
    assert kept[1] <= kept[2] <= kept[3] <= kept[5]
    for k in (1, 3):
        assert family(f"v2-k{k}") == "v2"
        assert set(apply_variant(inp, f"v2-k{k}").questions["pub"][0].sgfs) == kept[k]
    assert (family("v2"), family("dose"), family("v3-k2"), family("standard")) == ("v2", "dose", "", "")


def test_one_game_draws_are_disjoint_and_start_with_v3_k1():
    sgfs = sample_sgfs()
    inp = EpisodeInput({"pub": [Question("pub_q_0001", tuple(sgfs[:7]), ("B",) * 7)]}, {})
    games = [apply_variant(inp, v).questions["pub"][0].sgfs
             for v in ("v3-k1", "v3-k1-d2", "v3-k1-d3", "v3-k1-d4")]
    assert all(len(g) == 1 for g in games) and len({g[0] for g in games}) == 4
    five = set(apply_variant(inp, "v3-k5").questions["pub"][0].sgfs)
    assert {g[0] for g in games} <= five
    with pytest.raises(ValueError):
        apply_variant(EpisodeInput({"pub": [Question("pub_q_0002", tuple(sgfs[:3]), ("B",) * 3)]},
                                   {}), "v3-k1-d4")


def test_methods_never_import_the_variants():
    pattern = re.compile(r"bench\.variants|from aicup_go\.bench import variants")
    for folder in ("player", "rank", "models", "common"):
        for path in (SRC / folder).glob("*.py"):
            assert not pattern.search(path.read_text(encoding="utf-8")), path


def test_variants_never_share_an_input_fingerprint():
    from aicup_go.bench.run import inputs_fingerprint

    files = {"dev/player_cold/ep1/player_identification_test_public.csv": "abc"}
    prints = {v: inputs_fingerprint(files, v) for v in VARIANTS}
    assert len(set(prints.values())) == len(prints)
    # the standard fingerprint is the one v1.0 runs already carry
    import hashlib
    import json
    assert prints["standard"] == hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def test_rotate_query_turns_every_query_game_and_no_candidate():
    inp = toy_input()
    for v, first in (("v1-rotate-query", "standard"), ("v2-rotate-query", "v2")):
        assert family(v) == family(first)
        shown = apply_variant(inp, v)
        assert shown.candidates is inp.candidates
        for q, m in zip(inp.questions["pub"], shown.questions["pub"], strict=True):
            assert (m.question_id, m.colors) == (q.question_id, q.colors)
            for a, b in zip(q.sgfs, m.sgfs, strict=True):
                assert 1 <= query_rotation_of(a) <= 7 and b == rotate_sgf(a, query_rotation_of(a))


def test_usual_variants_turn_the_named_side_and_undo_any_turning():
    inp = toy_input()
    habit = build_habit(sample_sgfs(), 4)
    both = apply_variant(inp, "v1-usual", habit)
    queries = apply_variant(inp, "v1-usual-query", habit)
    assert queries.candidates is inp.candidates
    for q, b, o in zip(inp.questions["pub"], both.questions["pub"], queries.questions["pub"],
                       strict=True):
        assert b.sgfs == o.sgfs == tuple(to_usual(s, habit) for s in q.sgfs)
    assert [g.sgf for g in both.candidates["pub"]] == [to_usual(g.sgf, habit)
                                                      for g in inp.candidates["pub"]]
    # the fallback sees the same boards however the official files were turned
    for turned in ("v1-rotate", "v1-mirror-query", "v1-rotate-query"):
        assert apply_variant(inp, turned).questions != inp.questions
        again = apply_variant(apply_variant(inp, turned), "v1-usual", habit)
        assert again.questions == both.questions and again.candidates == both.candidates


def test_usual_variants_shorten_first_and_bind_the_habit():
    sgfs = sample_sgfs()
    habit = build_habit(sgfs, 4)
    inp = EpisodeInput({"pub": [Question("pub_q_0001", tuple(sgfs[:7]), ("B",) * 7)]}, {})
    for k in (5, 1):
        got = apply_variant(inp, f"v3-k{k}-usual", habit).questions["pub"][0].sgfs
        kept = apply_variant(inp, f"v3-k{k}").questions["pub"][0].sgfs
        assert got == tuple(to_usual(s, habit) for s in kept)
    assert (family("v2-usual"), family("v2-usual-query"), family("v3-k5-usual")) == ("v2", "v2", "")
    for v, (_, what) in TURNED.items():
        assert ("habit_sha256" in describe(v)) == (what != "rotate-query")
    assert describe("v1-usual")["habit_sha256"] == USUAL_HABIT_SHA256
    assert "habit_sha256" not in describe("v1-rotate")
