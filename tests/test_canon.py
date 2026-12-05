"""Taking ``HD[n]`` out of the test files: only the root property goes, nothing else
changes, the values are kept, and ``submit.make`` refuses records that still hold it."""

from __future__ import annotations

import json

import pytest
from test_make import toy_player_files

from aicup_go.bench.layout import candidates_file, player_test_file
from aicup_go.submit.canon import main, strip_hd
from aicup_go.submit.formats import (
    CandidateGame,
    read_candidates,
    read_questions,
    write_candidates,
)
from aicup_go.submit.make import main as make_main


def test_strip_hd_takes_only_the_root_property():
    assert strip_hd("(;SZ[19]HD[2];B[pp];W[dd])") == ("(;SZ[19];B[pp];W[dd])", 2)
    assert strip_hd("(;HD[0]SZ[19];B[pd])") == ("(;SZ[19];B[pd])", 0)
    assert strip_hd("(;SZ[19];B[pd];W[dp])") == ("(;SZ[19];B[pd];W[dp])", None)
    assert strip_hd("(;SZ[19]XHD[1];B[pd])") == ("(;SZ[19]XHD[1];B[pd])", None)
    for bad in ("(;SZ[19]HD[1]HD[2];B[pd])", "(;SZ[19];B[pd]HD[1])", "(;SZ[19]HD[x];B[pd])"):
        with pytest.raises(ValueError):
            strip_hd(bad)


def with_hd(sgf: str, n: int) -> str:
    return sgf.replace("(;SZ[19]", f"(;SZ[19]HD[{n}]", 1)


def test_canon_files_and_make_refuses_hd(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    toy_player_files(tmp_path)
    plain = {p: (read_questions(tmp_path / player_test_file(p)),
                 read_candidates(tmp_path / candidates_file(p))) for p in ("pub", "priv")}
    hd_dir = tmp_path / "hd"
    hd_dir.mkdir()
    for p, (qs, cs) in plain.items():  # the candidates get HD[i % 3]; queries copied as they are
        write_candidates(hd_dir / candidates_file(p),
                         [CandidateGame(g.game_id, g.player_id, with_hd(g.sgf, i % 3), g.color)
                          for i, g in enumerate(cs)])
        (hd_dir / player_test_file(p)).write_bytes((tmp_path / player_test_file(p)).read_bytes())
    files = [str(hd_dir / f(p)) for p in ("pub", "priv") for f in (player_test_file, candidates_file)]
    with pytest.raises(SystemExit, match="submit.canon"):
        make_main(["--task", "player", "--version", "v0.0.1", "--method", "b0-player",
                   "--test-dir", str(hd_dir), "--out-root", str(tmp_path / "o"), "--rehearsal",
                   "--allow-dirty"])
    out = tmp_path / "canon"
    assert main(["--out", str(out), "--allow-dirty", *files]) == 0
    for p, (qs, cs) in plain.items():
        assert read_questions(out / player_test_file(p)) == qs
        assert read_candidates(out / candidates_file(p)) == cs
    rec = json.loads((out / "canon.json").read_text(encoding="utf-8"))
    pub = next(f for f in rec["files"] if f["file"] == candidates_file("pub"))
    assert pub["HD values"] == {"0": 5, "1": 5, "2": 5}
    assert rec["records with HD"] == len(rec["hd"]) and set(rec["hd"].values()) == {0, 1, 2}
    assert make_main(["--task", "player", "--version", "v0.0.1", "--method", "b0-player",
                      "--test-dir", str(out), "--out-root", str(tmp_path / "o"), "--rehearsal",
                      "--allow-dirty"]) == 0
    with pytest.raises(SystemExit, match="already holds"):
        main(["--out", str(out), "--allow-dirty", *files])


def test_to_training_undoes_the_qa_conventions():
    from aicup_go.submit.canon import to_training
    # a record as the training data carries it, with extra root properties
    assert to_training("(;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd])") == (
        "(;SZ[19];B[pp];W[dd])", {"hd": 2, "swapped": False, "dropped": ["CA", "RE"]})
    # the same game with the handicap stones placed and the real colours (White moves first)
    assert to_training("(;HA[2]AB[pd][dp]PL[W]RE[W+R];W[pp];B[dd])") == (
        "(;SZ[19];B[pp];W[dd])", {"hd": 2, "swapped": True, "dropped": ["AB", "HA", "PL", "RE"]})
    assert to_training("(;SZ[19]HD[0]KM[6.5];B[pd];W[dp])")[0] == "(;SZ[19];B[pd];W[dp])"
    for bad in ("(;HA[2]AB[pd][dd]PL[W];W[pp];B[dp])",  # stones off the handicap points
                "(;SZ[19]HD[0];W[pd];B[dp])",            # W first without handicap
                "(;SZ[19]HD[2]AW[pd];B[pp])",            # white set-up stones
                "(;SZ[13]HD[0];B[dd])"):                 # another board size
        with pytest.raises(ValueError):
            to_training(bad)
