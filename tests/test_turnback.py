"""Turned-back copies of test files: a whole-file turn is undone exactly, games turned
one by one go to the same boards, and the records stay valid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from aicup_go.common.moves import game_points
from aicup_go.common.orientation import build_habit, turn_sgf
from aicup_go.common.symmetry import apply_symmetry
from aicup_go.submit.formats import (
    CandidateGame,
    Question,
    read_candidates,
    read_questions,
    write_candidates,
    write_questions,
)
from aicup_go.submit.turnback import main, turn_file

GAMES = ["(;SZ[19];B[qd];W[dp];B[pq];W[dd];B[fq])", "(;SZ[19];B[qd];W[dd];B[pq];W[dp];B[])",
         "(;SZ[19];B[qd];W[pp];B[dc];W[dp];B[tt])", "(;SZ[19];B[qd];W[dp];B[dd];W[pq];B[cn])"]


def test_turn_sgf_turns_the_moves_and_keeps_passes():
    for sgf in GAMES:
        p = game_points(sgf)[1]
        for s in range(8):
            assert np.array_equal(game_points(turn_sgf(sgf, s))[1], apply_symmetry(p, s))
    assert turn_sgf("(;SZ[19];B[];W[tt])", 5) == "(;SZ[19];B[];W[tt])"
    with pytest.raises(ValueError):
        turn_sgf("(;SZ[19]AB[dd];W[pp])", 1)


def _habit():
    return build_habit(GAMES * 5, plies=4)


def test_a_whole_file_turn_is_undone(tmp_path):
    qs = [Question(f"pub_q_{i:04d}", (g, g), ("B", "B")) for i, g in enumerate(GAMES)]
    turned = [Question(q.question_id, tuple(turn_sgf(x, 6) for x in q.sgfs), q.colors) for q in qs]
    write_questions(tmp_path / "q.csv", turned)
    (tmp_path / "out").mkdir()
    info = turn_file(tmp_path / "q.csv", tmp_path / "out" / "q.csv", "file", _habit())
    assert info["symmetry"] == 5 and info["share"] == 1.0  # quarter turns: 5 undoes 6
    assert read_questions(tmp_path / "out" / "q.csv") == qs


def test_games_turned_one_by_one_go_to_the_same_boards(tmp_path):
    rng = np.random.default_rng(0)
    cands = [CandidateGame(f"g{i}", "pub_p_0001", g, "B") for i, g in enumerate(GAMES)]
    mixed = [CandidateGame(c.game_id, c.player_id, turn_sgf(c.sgf, int(rng.integers(8))), c.color)
             for c in cands]
    write_candidates(tmp_path / "a.csv", cands)
    write_candidates(tmp_path / "b.csv", mixed)
    for name in ("a.csv", "b.csv"):
        turn_file(tmp_path / name, tmp_path / f"out_{name}", "games", _habit())
    assert read_candidates(tmp_path / "out_a.csv") == read_candidates(tmp_path / "out_b.csv")
    assert read_candidates(tmp_path / "out_a.csv") == cands  # each game is already usual


def test_file_mode_refuses_a_file_turned_game_by_game(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    qs = [Question(f"pub_q_{i:04d}", (turn_sgf(GAMES[0], i % 8),), ("B",)) for i in range(16)]
    write_questions(tmp_path / "q.csv", qs)
    build_habit(GAMES * 5, plies=4).save(tmp_path / "h.npz")
    with pytest.raises(SystemExit):
        main(["turn", "--task", "rank", "--mode", "file", "--habit", str(tmp_path / "h.npz"),
              "--out", str(tmp_path / "out"), "--allow-dirty", str(tmp_path / "q.csv")])
    assert not (tmp_path / "out" / "q.csv").exists()  # nothing is published from a failed call
    assert main(["turn", "--task", "rank", "--mode", "games", "--habit", str(tmp_path / "h.npz"),
                 "--out", str(tmp_path / "out"), "--allow-dirty", str(tmp_path / "q.csv")]) == 0
    rec = json.loads((tmp_path / "out" / "turnback.json").read_text())
    assert rec["files"][0]["turned games"] == 14  # two of the sixteen were already usual
    assert rec["files"][0]["kind"] == "questions"
    # 在 git 裡執行時記下 commit（從壓縮檔解開、沒有 .git 時沒有 commit 可記）
    assert rec["git"][0]["commit"] or not (Path(__file__).resolve().parents[1] / ".git").exists()
    assert {q.sgfs for q in read_questions(tmp_path / "out" / "q.csv")} == {(GAMES[0],)}


def _player_pool(tmp_path, pool, turn):
    qs = [Question(f"{pool}_q_{i:04d}", (turn(g),), ("B",)) for i, g in enumerate(GAMES)]
    cs = [CandidateGame(f"{pool}_g_{i}", f"{pool}_p_000{i}", turn(g), "B")
          for i, g in enumerate(GAMES)]
    write_questions(tmp_path / f"q_{pool}.csv", qs)
    write_candidates(tmp_path / f"c_{pool}.csv", cs)
    return qs, cs


def test_player_queries_and_candidates_are_turned_together(tmp_path, monkeypatch):
    # turning only the queries would leave them on other boards than the candidates
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _habit().save(tmp_path / "h.npz")
    rng = np.random.default_rng(1)
    _player_pool(tmp_path, "pub", lambda g: turn_sgf(g, int(rng.integers(8))))
    base = ["turn", "--task", "player", "--mode", "games", "--habit", str(tmp_path / "h.npz"),
            "--out", str(tmp_path / "out"), "--allow-dirty"]
    with pytest.raises(SystemExit, match="together"):
        main(base + [str(tmp_path / "q_pub.csv")])  # a lone player file is refused
    assert main(base + [str(tmp_path / "q_pub.csv"), str(tmp_path / "c_pub.csv")]) == 0
    q = read_questions(tmp_path / "out" / "q_pub.csv")
    c = read_candidates(tmp_path / "out" / "c_pub.csv")
    assert [x.sgfs[0] for x in q] == [g.sgf for g in c] == GAMES  # the same boards again


def test_records_the_two_readers_disagree_on_are_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    _habit().save(tmp_path / "h.npz")
    # the first move in the root node: the fast reading misses it, the parser does not
    write_questions(tmp_path / "q.csv", [Question("pub_q_0001", ("(;SZ[19]B[qd];W[dp];B[pq])",),
                                                  ("B",))])
    with pytest.raises(SystemExit, match="two readers"):
        main(["turn", "--task", "rank", "--mode", "games", "--habit", str(tmp_path / "h.npz"),
              "--out", str(tmp_path / "out"), "--allow-dirty", str(tmp_path / "q.csv")])


def test_file_kinds_come_from_column_names(tmp_path):
    from aicup_go.submit.turnback import file_kind
    (tmp_path / "c.csv").write_text("player_id,game_id,color,sgf_content\n", encoding="utf-8")
    (tmp_path / "x.csv").write_text("a,b\n", encoding="utf-8")
    assert file_kind(tmp_path / "c.csv") == "candidates"
    with pytest.raises(SystemExit):
        file_kind(tmp_path / "x.csv")
