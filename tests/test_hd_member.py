"""The HD (handicap habit) member: the handicap field, the per-candidate shares and the pool fit."""

from __future__ import annotations

import numpy as np

from aicup_go.bench.evaluate import EpisodeInput
from aicup_go.player.hd_member import HDPoolMember, category, hd_of, hd_scores
from aicup_go.submit.formats import CandidateGame, Question


def test_field_and_categories():
    assert hd_of("(;SZ[19]HD[1];B[pd])") == 1 and hd_of("(;SZ[19];B[pd])") == 0
    assert [category(h) for h in (-1, 0, 1, 2, 5)] == [0, 0, 1, 2, 2]


def test_a_handicap_habit_points_to_its_player():
    cg = {"a": [(1, "B")] * 5 + [(1, "W")] * 5, "b": [(0, "B")] * 5 + [(0, "W")] * 5}
    s = hd_scores(["a", "b"], cg, [[(1, "B")], [(0, "W"), (0, "B")]])
    assert s.shape == (2, 2) and s[0, 0] > s[0, 1] and s[1, 1] > s[1, 0]
    assert np.all(s < 0)


def test_member_reads_the_sgf_inside_each_pool():
    g = [CandidateGame(f"g{i}", "p0" if i < 3 else "p1",
                       "(;SZ[19]HD[1];B[pd])" if i < 3 else "(;SZ[19]HD[0];B[pd])", "B")
         for i in range(6)]
    q = Question("pub_q_0", ("(;SZ[19]HD[1];B[dd])",), ("B",))
    cands, qids, s = HDPoolMember().predict(EpisodeInput({"pub": [q]}, {"pub": g}))["pub"]
    assert cands == ["p0", "p1"] and qids == ["pub_q_0"] and s[0, 0] > s[0, 1]


def test_canon_lookup_gives_the_raw_files_scores(tmp_path, monkeypatch):
    """At upload the members read ``submit.canon``'s HD-free copies; the HD member gets each
    record's value back from ``canon.json`` and scores as on the raw files."""
    import json

    from test_make import toy_player_files

    from aicup_go.bench.layout import candidates_file, player_test_file
    from aicup_go.player.hd_member import canon_lookup
    from aicup_go.submit.canon import main as canon_main
    from aicup_go.submit.formats import read_candidates, read_questions, write_candidates

    monkeypatch.setenv("PYTHONHASHSEED", "0")
    toy_player_files(tmp_path)
    raw = tmp_path / "hd"
    raw.mkdir()
    for p in ("pub", "priv"):
        cs = read_candidates(tmp_path / candidates_file(p))
        write_candidates(raw / candidates_file(p), [
            CandidateGame(g.game_id, g.player_id,
                          g.sgf.replace("(;SZ[19]", f"(;SZ[19]HD[{i % 3}]", 1), g.color)
            for i, g in enumerate(cs)])
        (raw / player_test_file(p)).write_bytes((tmp_path / player_test_file(p)).read_bytes())
    files = [str(raw / f(p)) for p in ("pub", "priv") for f in (player_test_file, candidates_file)]
    out = tmp_path / "canon"
    assert canon_main(["--out", str(out), "--allow-dirty", *files]) == 0
    assert json.loads((out / "canon.json").read_text(encoding="utf-8"))["records with HD"] > 0

    def inp(d):
        return EpisodeInput({p: read_questions(d / player_test_file(p)) for p in ("pub", "priv")},
                            {p: read_candidates(d / candidates_file(p)) for p in ("pub", "priv")})

    a = HDPoolMember().predict(inp(raw))
    b = HDPoolMember(hd=canon_lookup(str(out / "canon.json"))).predict(inp(out))
    none = HDPoolMember().predict(inp(out))
    for p in ("pub", "priv"):
        assert a[p][0] == b[p][0] and a[p][1] == b[p][1]
        assert np.array_equal(a[p][2], b[p][2])
        assert not np.array_equal(a[p][2], none[p][2])
    from aicup_go.submit.make import main as make_main

    assert make_main(["--task", "player", "--version", "v0.0.1", "--method", "hd",
                      "--params", json.dumps({"canon": str(out / "canon.json")}),
                      "--test-dir", str(out), "--out-root", str(tmp_path / "o"), "--rehearsal",
                      "--allow-dirty"]) == 0
