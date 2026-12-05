"""KataGo wrapper without the engine: coordinates, queries, response handling, cache."""

from __future__ import annotations

import numpy as np
import pytest

from aicup_go.katago.assets import NETS, UPLOAD_NETS
from aicup_go.katago.cache import PositionCache, compare, game_key, sample_rows, save_positions
from aicup_go.katago.engine import FIELDS, Collector, gtp_move, position_row, query

SGF = "(;SZ[19];B[pd];W[dp];B[];W[aa])"  # the pass is written as an empty move


def test_gtp_coordinates():
    assert gtp_move(3 * 19 + 15) == "Q16"  # SGF "pd": x = p (15), y = d (3)
    assert gtp_move(0) == "A19"
    assert gtp_move(360) == "T1"
    assert gtp_move(8) == "J19"  # no letter I
    assert gtp_move(361) == "pass"


def test_query_asks_for_every_position():
    q = query("7", np.array([0, 1, 0]), np.array([3 * 19 + 15, 15 * 19 + 3, 361]))
    assert q["moves"] == [["B", "Q16"], ["W", "D4"], ["B", "pass"]]
    assert q["analyzeTurns"] == [0, 1, 2, 3]
    assert q["maxVisits"] == 1 and q["includePolicy"]


def response(qid, turn, policy):
    info = {"rawWinrate": 0.4, "rawLead": -1.5, "rawScoreSelfplayStdev": 20.0,
            "rawStWrError": -0.5, "rawStScoreError": -1.0}
    return {"id": qid, "turnNumber": turn, "rootInfo": info, "policy": policy}


def policy_with(probs):
    p = [0.0] * 362
    p[5] = -1.0  # illegal
    for point, v in probs.items():
        p[point] = v
    return p


def test_position_row():
    p = policy_with({10: 0.5, 20: 0.3, 30: 0.2})
    row = dict(zip(FIELDS, position_row(response("0", 0, p), 20)))
    assert row["p_move"] == pytest.approx(0.3) and row["move_rank"] == 1
    assert row["top_move"] == 10 and row["p_top"] == pytest.approx(0.5)
    want = -(0.5 * np.log(0.5) + 0.3 * np.log(0.3) + 0.2 * np.log(0.2))
    assert row["entropy"] == pytest.approx(want)
    assert row["winrate"] == 0.4 and row["lead"] == -1.5
    last = dict(zip(FIELDS, position_row(response("0", 0, p), None)))
    assert np.isnan(last["p_move"]) and last["move_rank"] == -1
    tie = dict(zip(FIELDS, position_row(response("0", 0, policy_with({1: 0.5, 2: 0.5})), 2)))
    assert tie["move_rank"] == 0  # only strictly better moves count


def test_collector_assembles_games_in_any_order():
    c = Collector()
    c.add("0", "k0", np.array([10, 20]))
    c.add("1", "k1", np.array([30]))
    p = policy_with({10: 0.6, 20: 0.3, 30: 0.1})
    assert c.take({"id": "0", "warning": "something"}) is None
    assert c.take(response("0", 2, p)) is None
    assert c.take(response("1", 0, p)) is None
    assert c.take({"id": "1", "error": "Illegal move"}) == ("k1", None, "Illegal move")
    assert c.take(response("0", 0, p)) is None
    key, arrays, err = c.take(response("0", 1, p))
    assert key == "k0" and err == ""
    assert set(arrays) == set(FIELDS) and len(arrays["winrate"]) == 3
    assert arrays["p_move"][0] == pytest.approx(0.6) and arrays["move_rank"][1] == 1
    assert np.isnan(arrays["p_move"][2])
    assert all(arrays[f].dtype == dt for f, dt in FIELDS.items())
    assert c.warnings == ["0: something"] and not c.games
    with pytest.raises(RuntimeError):
        c.take(response("9", 0, p))


def test_collector_drops_unreadable_games_only():
    c = Collector()
    c.add("0", "k0", np.array([10]))
    c.add("1", "k1", np.array([10]))
    p = policy_with({10: 1.0})
    key, arrays, err = c.take({"id": "0", "turnNumber": 0, "policy": p})  # no rootInfo
    assert key == "k0" and arrays is None and "unreadable" in err
    assert c.take(response("0", 1, p)) is None  # the rest of a dropped game is ignored
    assert c.take(response("1", 0, p)) is None
    assert c.take(response("1", 1, p))[0] == "k1"


def test_cache_round_trip(tmp_path):
    games = {game_key(SGF): {f: np.arange(5).astype(dt) for f, dt in FIELDS.items()},
             game_key("x"): {f: np.arange(2).astype(dt) for f, dt in FIELDS.items()}}
    assert save_positions(tmp_path / "p.npz", games) == 7
    cache = PositionCache(tmp_path / "p.npz")
    assert len(cache) == 2 and cache.game("not analysed") is None
    assert np.array_equal(cache.game(SGF)["top_move"], np.arange(5))
    assert compare(games, games)["identical"]
    other = {k: {f: v + 1 for f, v in a.items()} for k, a in games.items()}
    diff = compare(games, other)
    assert not diff["identical"] and diff["max_abs_diff"]["winrate"] == 1.0


def test_sample_rows_is_deterministic_and_bounded():
    rows = {f"p{i}": list(range(i * 100, i * 100 + 5 + i)) for i in range(10)}
    a = sample_rows(rows, 4, 3, np.random.default_rng(1))
    b = sample_rows(dict(reversed(list(rows.items()))), 4, 3, np.random.default_rng(1))
    assert a == b and len(a) == 12
    owners = {r // 100 for r in a}
    assert len(owners) == 4
    assert len(sample_rows(rows, 50, 50, np.random.default_rng(0))) == sum(map(len, rows.values()))


def test_upload_nets_are_registered():
    assert set(UPLOAD_NETS) <= set(NETS)
    assert all(len(n.sha256) == 64 and n.urls for n in NETS.values())


def test_episode_games_takes_questions_and_candidate_references(tmp_path):
    from aicup_go.bench.evaluate import Episode
    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.katago.cache import episode_games
    from aicup_go.submit.formats import (
        POOLS,
        CandidateGame,
        Question,
        write_candidates,
        write_questions,
    )
    ref, other = "(;SZ[19];B[aa])", "(;SZ[19];B[bb])"
    for pool in POOLS:
        write_questions(tmp_path / player_test_file(pool),
                        [Question(f"{pool}_q_1", (SGF,), ("B",))])
        write_candidates(tmp_path / candidates_file(pool),
                         [CandidateGame(f"{pool}_g_1", "p_1", ref, "B"),
                          CandidateGame(f"{pool}_g_2", "p_2", other if pool == "priv" else SGF,
                                        "B")])
    games = episode_games([Episode("dev", "player", "cold", 1, tmp_path)])
    assert games == sorted(games)
    assert {sgf for _, sgf in games} == {SGF, ref, other}
    assert all(key == game_key(sgf) for key, sgf in games)


def test_file_games_collects_distinct_games(tmp_path):
    import argparse

    from aicup_go.katago.cache import file_games
    from aicup_go.submit.formats import Question, write_questions
    a, b = tmp_path / "pub.csv", tmp_path / "priv.csv"
    write_questions(a, [Question("pub_q_1", (SGF, "(;SZ[19];B[aa])"), ("B", "W"))])
    write_questions(b, [Question("priv_q_1", (SGF,), ("W",))])
    games, meta, inputs = file_games(argparse.Namespace(files=[str(a), str(b)]))
    assert len(games) == 2 and games == sorted(games)
    assert set(inputs["files"]) == {str(a), str(b)} and len(meta) == 2


def test_query_options_for_the_d0023_checks():
    """The defaults stay as every cache was built; komi and history only when asked."""
    import numpy as np

    from aicup_go.katago.engine import KOMI
    colors, points = np.array([0, 1]), np.array([60, 300])
    plain = query("0", colors, points)
    assert plain["komi"] == KOMI and "overrideSettings" not in plain
    q = query("0", colors, points, komi=0.0, history=True)
    assert q["komi"] == 0.0 and q["overrideSettings"] == {"ignorePreRootHistory": False}
    assert {k: v for k, v in q.items() if k not in ("komi", "overrideSettings")} == \
        {k: v for k, v in plain.items() if k != "komi"}
